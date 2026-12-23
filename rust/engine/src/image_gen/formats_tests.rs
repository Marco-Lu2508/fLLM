use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use fllm_checkpoint::safetensors;
use fllm_checkpoint::{quantize_row, QType};
use half::{bf16, f16};
use serde_json::json;

use crate::backend::QuantType;
use crate::image_gen::flux::FluxTransformer;
use crate::image_gen::formats::{
    detect_family, peek_file_header, ImageFamily, TensorFormat, UnifiedTensorStore, DIFFUSION_PREFIX,
};
use crate::image_gen::loader::tensor_to_f32;
use crate::image_gen::ops::WeightMatrix;
use crate::image_gen::z_image::ZImageTransformer;
use crate::image_gen::WeightQuant;
use crate::kv_format::f32_to_e4m3;
use crate::lowbit::fp8_e4m3_to_f32;

fn testdata(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join(name)
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "fllm_formats_test_{tag}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

pub(crate) fn write_safetensors(
    path: &Path,
    tensors: &[(String, String, Vec<u64>, Vec<u8>)],
) {
    let mut header = serde_json::Map::new();
    let mut offset = 0u64;
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let end = offset + bytes.len() as u64;
        header.insert(
            name.clone(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        data.extend_from_slice(bytes);
        offset = end;
    }
    let hdr_bytes = serde_json::to_vec(&header).unwrap();
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + data.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&data);
    fs::write(path, out).unwrap();
}

pub(crate) fn write_gguf(
    path: &Path,
    arch: &str,
    tensors: &[(String, Vec<u64>, u32, Vec<u8>)], // (name, py_shape, ggml_type_id, raw_bytes)
) {
    // Use gguf::write_to for F32/F16/BF16/Q8_0, or emit standard GGUF v3 header directly for any ggml type_id.
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&1u64.to_le_bytes()); // 1 metadata KV: general.architecture
    let put_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    put_str(&mut hdr, "general.architecture");
    hdr.extend_from_slice(&8u32.to_le_bytes()); // string
    put_str(&mut hdr, arch);

    let mut rel = 0u64;
    for (name, py_shape, tid, raw) in tensors {
        put_str(&mut hdr, name);
        hdr.extend_from_slice(&(py_shape.len() as u32).to_le_bytes());
        // GGUF stores dimensions reversed relative to row-major PyTorch/safetensors shapes.
        for &d in py_shape.iter().rev() {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&tid.to_le_bytes());
        hdr.extend_from_slice(&rel.to_le_bytes());
        rel = rel.checked_add(raw.len() as u64).unwrap();
        rel = (rel + 31) & !31;
    }
    while hdr.len() % 32 != 0 {
        hdr.push(0);
    }
    let mut out = hdr;
    for (_, _, _, raw) in tensors {
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(raw);
    }
    fs::write(path, out).unwrap();
}

pub(super) fn load_st_f32_map(dir: &Path) -> BTreeMap<String, (Vec<u64>, Vec<f32>)> {
    let mut map = BTreeMap::new();
    for entry in fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            for t in safetensors::read_file(&p).unwrap() {
                let vals = tensor_to_f32(&t).unwrap();
                map.insert(t.name, (t.shape, vals));
            }
        }
    }
    map
}

pub(super) fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn quantize_matrix_rows(qtype: QType, data: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(rows * qtype.row_bytes(cols));
    for r in 0..rows {
        quantize_row(qtype, &data[r * cols..(r + 1) * cols], &mut raw);
    }
    raw
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch: {} vs {}", a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Converts a diffusers Z-Image transformer map to ComfyUI / `lumina2` keys (fused `qkv`,
/// `out`, `q_norm`/`k_norm`, `x_embedder`, `final_layer`).
pub(super) fn convert_z_image_to_comfy(
    src: &BTreeMap<String, (Vec<u64>, Vec<f32>)>,
    prefix: &str,
) -> Vec<(String, Vec<u64>, Vec<f32>)> {
    let mut out = Vec::new();
    let mut skip = std::collections::HashSet::new();
    for k in src.keys() {
        if k.ends_with(".attention.to_k.weight") || k.ends_with(".attention.to_v.weight") {
            skip.insert(k.as_str());
        }
    }
    for (k, (shape, vals)) in src {
        if skip.contains(k.as_str()) {
            continue;
        }
        if let Some(stem) = k.strip_suffix(".attention.to_q.weight") {
            let kk = format!("{stem}.attention.to_k.weight");
            let vk = format!("{stem}.attention.to_v.weight");
            let (_, kvals) = &src[&kk];
            let (_, vvals) = &src[&vk];
            let mut fused = Vec::with_capacity(vals.len() + kvals.len() + vvals.len());
            fused.extend_from_slice(vals);
            fused.extend_from_slice(kvals);
            fused.extend_from_slice(vvals);
            out.push((
                format!("{prefix}{stem}.attention.qkv.weight"),
                vec![shape[0] * 3, shape[1]],
                fused,
            ));
            continue;
        }
        let mapped = if let Some(rest) = k.strip_prefix("all_x_embedder.") {
            let suffix = rest.split_once('.').unwrap().1;
            format!("x_embedder.{suffix}")
        } else if let Some(rest) = k.strip_prefix("all_final_layer.") {
            let suffix = rest.split_once('.').unwrap().1;
            format!("final_layer.{suffix}")
        } else if let Some(stem) = k.strip_suffix(".attention.to_out.0.weight") {
            format!("{stem}.attention.out.weight")
        } else if let Some(stem) = k.strip_suffix(".attention.norm_q.weight") {
            format!("{stem}.attention.q_norm.weight")
        } else if let Some(stem) = k.strip_suffix(".attention.norm_k.weight") {
            format!("{stem}.attention.k_norm.weight")
        } else {
            k.clone()
        };
        out.push((format!("{prefix}{mapped}"), shape.clone(), vals.clone()));
    }
    out
}

/// Converts a diffusers FLUX transformer map to original BFL/ComfyUI/`city96` keys
/// (fused `qkv`, fused `linear1`, and swapped `[shift, scale]` in `final_layer.adaLN_modulation.1`).
pub(super) fn convert_flux_to_bfl(
    src: &BTreeMap<String, (Vec<u64>, Vec<f32>)>,
    prefix: &str,
) -> Vec<(String, Vec<u64>, Vec<f32>)> {
    let mut out = Vec::new();
    let mut skip = std::collections::HashSet::new();

    // Find double & single block counts
    let mut n_double = 0usize;
    while src.contains_key(&format!("transformer_blocks.{n_double}.attn.to_q.weight")) {
        n_double += 1;
    }
    let mut n_single = 0usize;
    while src.contains_key(&format!("single_transformer_blocks.{n_single}.attn.to_q.weight")) {
        n_single += 1;
    }

    for i in 0..n_double {
        let dp = format!("transformer_blocks.{i}");
        let bp = format!("double_blocks.{i}");
        for (kind, qs, ks, vs) in [
            ("img_attn", "to_q", "to_k", "to_v"),
            ("txt_attn", "add_q_proj", "add_k_proj", "add_v_proj"),
        ] {
            for ext in ["weight", "bias"] {
                let kq = format!("{dp}.attn.{qs}.{ext}");
                let kk = format!("{dp}.attn.{ks}.{ext}");
                let kv = format!("{dp}.attn.{vs}.{ext}");
                let (sq, vq) = &src[&kq];
                let (_, vk) = &src[&kk];
                let (_, vv) = &src[&kv];
                let mut fused = Vec::with_capacity(vq.len() + vk.len() + vv.len());
                fused.extend_from_slice(vq);
                fused.extend_from_slice(vk);
                fused.extend_from_slice(vv);
                let mut fshape = sq.clone();
                fshape[0] *= 3;
                out.push((format!("{prefix}{bp}.{kind}.qkv.{ext}"), fshape, fused));
                skip.insert(kq);
                skip.insert(kk);
                skip.insert(kv);
            }
        }
    }

    for i in 0..n_single {
        let dp = format!("single_transformer_blocks.{i}");
        let bp = format!("single_blocks.{i}");
        for ext in ["weight", "bias"] {
            let kq = format!("{dp}.attn.to_q.{ext}");
            let kk = format!("{dp}.attn.to_k.{ext}");
            let kv = format!("{dp}.attn.to_v.{ext}");
            let km = format!("{dp}.proj_mlp.{ext}");
            let (sq, vq) = &src[&kq];
            let (_, vk) = &src[&kk];
            let (_, vv) = &src[&kv];
            let (sm, vm) = &src[&km];
            let mut fused = Vec::with_capacity(vq.len() + vk.len() + vv.len() + vm.len());
            fused.extend_from_slice(vq);
            fused.extend_from_slice(vk);
            fused.extend_from_slice(vv);
            fused.extend_from_slice(vm);
            let mut fshape = sq.clone();
            fshape[0] = sq[0] * 3 + sm[0];
            out.push((format!("{prefix}{bp}.linear1.{ext}"), fshape, fused));
            skip.insert(kq);
            skip.insert(kk);
            skip.insert(kv);
            skip.insert(km);
        }
    }

    for (k, (shape, vals)) in src {
        if skip.contains(k.as_str()) {
            continue;
        }
        if k == "norm_out.linear.weight" || k == "norm_out.linear.bias" {
            let ext = k.rsplit_once('.').unwrap().1;
            let mid = vals.len() / 2;
            let mut swapped = Vec::with_capacity(vals.len());
            swapped.extend_from_slice(&vals[mid..]);
            swapped.extend_from_slice(&vals[..mid]);
            out.push((
                format!("{prefix}final_layer.adaLN_modulation.1.{ext}"),
                shape.clone(),
                swapped,
            ));
            continue;
        }
        let mapped = if let Some(rest) = k.strip_prefix("x_embedder.") {
            format!("img_in.{rest}")
        } else if let Some(rest) = k.strip_prefix("context_embedder.") {
            format!("txt_in.{rest}")
        } else if let Some(rest) = k.strip_prefix("time_text_embed.timestep_embedder.linear_1.") {
            format!("time_in.in_layer.{rest}")
        } else if let Some(rest) = k.strip_prefix("time_text_embed.timestep_embedder.linear_2.") {
            format!("time_in.out_layer.{rest}")
        } else if let Some(rest) = k.strip_prefix("time_text_embed.guidance_embedder.linear_1.") {
            format!("guidance_in.in_layer.{rest}")
        } else if let Some(rest) = k.strip_prefix("time_text_embed.guidance_embedder.linear_2.") {
            format!("guidance_in.out_layer.{rest}")
        } else if let Some(rest) = k.strip_prefix("time_text_embed.text_embedder.linear_1.") {
            format!("vector_in.in_layer.{rest}")
        } else if let Some(rest) = k.strip_prefix("time_text_embed.text_embedder.linear_2.") {
            format!("vector_in.out_layer.{rest}")
        } else if let Some(rest) = k.strip_prefix("proj_out.") {
            format!("final_layer.linear.{rest}")
        } else if let Some(rest) = k.strip_prefix("transformer_blocks.") {
            let (idx, tail) = rest.split_once('.').unwrap();
            let btail = match tail {
                t if t.starts_with("norm1.linear.") => t.replacen("norm1.linear.", "img_mod.lin.", 1),
                t if t.starts_with("norm1_context.linear.") => t.replacen("norm1_context.linear.", "txt_mod.lin.", 1),
                t if t.starts_with("attn.to_out.0.") => t.replacen("attn.to_out.0.", "img_attn.proj.", 1),
                t if t.starts_with("attn.to_add_out.") => t.replacen("attn.to_add_out.", "txt_attn.proj.", 1),
                "attn.norm_q.weight" => "img_attn.norm.query_norm.scale".to_owned(),
                "attn.norm_k.weight" => "img_attn.norm.key_norm.scale".to_owned(),
                "attn.norm_added_q.weight" => "txt_attn.norm.query_norm.scale".to_owned(),
                "attn.norm_added_k.weight" => "txt_attn.norm.key_norm.scale".to_owned(),
                t if t.starts_with("ff.net.0.proj.") => t.replacen("ff.net.0.proj.", "img_mlp.0.", 1),
                t if t.starts_with("ff.net.2.") => t.replacen("ff.net.2.", "img_mlp.2.", 1),
                t if t.starts_with("ff_context.net.0.proj.") => t.replacen("ff_context.net.0.proj.", "txt_mlp.0.", 1),
                t if t.starts_with("ff_context.net.2.") => t.replacen("ff_context.net.2.", "txt_mlp.2.", 1),
                other => panic!("unmapped double key {k} ({other})"),
            };
            format!("double_blocks.{idx}.{btail}")
        } else if let Some(rest) = k.strip_prefix("single_transformer_blocks.") {
            let (idx, tail) = rest.split_once('.').unwrap();
            let btail = match tail {
                t if t.starts_with("norm.linear.") => t.replacen("norm.linear.", "modulation.lin.", 1),
                t if t.starts_with("proj_out.") => t.replacen("proj_out.", "linear2.", 1),
                "attn.norm_q.weight" => "norm.query_norm.scale".to_owned(),
                "attn.norm_k.weight" => "norm.key_norm.scale".to_owned(),
                other => panic!("unmapped single key {k} ({other})"),
            };
            format!("single_blocks.{idx}.{btail}")
        } else {
            panic!("unmapped flux key {k}");
        };
        out.push((format!("{prefix}{mapped}"), shape.clone(), vals.clone()));
    }
    out
}

#[test]
fn weight_matrix_slice_and_swap_preserve_quant_bytes() {
    let rows = 8usize;
    let cols = 256usize;
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.013).sin() * 0.5)
        .collect();

    for (qtype, quant) in [
        (QuantType::F32, WeightQuant::F32),
        (QuantType::BF16, WeightQuant::BF16),
        (QuantType::Q8_0, WeightQuant::Q8_0),
        (QuantType::Q4_K, WeightQuant::Q4K),
    ] {
        let w = WeightMatrix::from_f32("fused", data.clone(), rows, cols, quant);
        assert_eq!(w.backend_quant_type(), qtype);

        let top = w.slice_rows("top", 0, 4).unwrap();
        let bot = w.slice_rows("bot", 4, 4).unwrap();
        assert_eq!(top.backend_quant_type(), qtype);
        assert_eq!(bot.backend_quant_type(), qtype);

        let swapped = w.swap_row_halves("swapped").unwrap();
        assert_eq!(swapped.backend_quant_type(), qtype);

        let mut r_orig = vec![0.0f32; cols];
        let mut r_slice = vec![0.0f32; cols];
        let mut r_swap = vec![0.0f32; cols];
        for r in 0..4 {
            w.row_f32(r, &mut r_orig).unwrap();
            top.row_f32(r, &mut r_slice).unwrap();
            swapped.row_f32(r + 4, &mut r_swap).unwrap();
            assert_eq!(r_orig, r_slice);
            assert_eq!(r_orig, r_swap);

            w.row_f32(r + 4, &mut r_orig).unwrap();
            bot.row_f32(r, &mut r_slice).unwrap();
            swapped.row_f32(r, &mut r_swap).unwrap();
            assert_eq!(r_orig, r_slice);
            assert_eq!(r_orig, r_swap);
        }
    }

    // Native F16 check
    let f16_bits: Vec<u16> = data.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    let w16 = WeightMatrix::from_f16_bits("f16", f16_bits.clone(), rows, cols);
    assert_eq!(w16.backend_quant_type(), QuantType::F16);
    let s16 = w16.slice_rows("s16", 2, 3).unwrap();
    assert_eq!(s16.backend_quant_type(), QuantType::F16);
    let mut r1 = vec![0.0f32; cols];
    let mut r2 = vec![0.0f32; cols];
    w16.row_f32(3, &mut r1).unwrap();
    s16.row_f32(1, &mut r2).unwrap();
    assert_eq!(r1, r2);
}

#[test]
fn z_image_single_file_comfy_st_and_gguf_match_diffusers() {
    let dir = testdata("z_image_tiny");
    let tr_dir = dir.join("transformer");
    let ref_tr = ZImageTransformer::load(&tr_dir, WeightQuant::F32).unwrap();
    let ref_map = load_st_f32_map(&tr_dir);
    let tmp = temp_dir("z_image");

    let cfg = &ref_tr.config;
    let latents: Vec<f32> = (0..cfg.in_channels * 4 * 4).map(|i| (i as f32 * 0.07).sin() * 0.3).collect();
    let cap_feats: Vec<f32> = (0..5 * cfg.cap_feat_dim).map(|i| (i as f32 * 0.05).cos() * 0.2).collect();
    let tracker = std::sync::Mutex::new(crate::image_gen::ops::DeviceTracker::new("cpu"));
    let ref_out = ref_tr
        .forward_single(&latents, 4, 4, 0.5, &cap_feats, 5, None, &tracker)
        .unwrap();

    // 1. ComfyUI single safetensors (with misleading filename and model.diffusion_model. prefix)
    let comfy_entries = convert_z_image_to_comfy(&ref_map, DIFFUSION_PREFIX);
    let st_entries: Vec<_> = comfy_entries
        .iter()
        .map(|(k, s, v)| (k.clone(), "F32".to_owned(), s.clone(), f32_to_bytes(v)))
        .collect();
    let st_path = tmp.join("opaque_weights.bin");
    write_safetensors(&st_path, &st_entries);
    let (hdr_shapes, _) = peek_file_header(&st_path).unwrap();
    assert_eq!(detect_family(&hdr_shapes).unwrap(), (ImageFamily::ZImage, TensorFormat::ZImageComfy));
    let st_tr = ZImageTransformer::load_single_file(&st_path, WeightQuant::F32, Some(cfg)).unwrap();
    let st_out = st_tr
        .forward_single(&latents, 4, 4, 0.5, &cap_feats, 5, None, &tracker)
        .unwrap();
    assert!(
        max_abs_diff(&ref_out, &st_out) < 1e-6,
        "ComfyUI ST mismatch: {}",
        max_abs_diff(&ref_out, &st_out)
    );

    // 2. GGUF F32 (lumina2, no prefix)
    let comfy_plain = convert_z_image_to_comfy(&ref_map, "");
    let gguf_f32_entries: Vec<_> = comfy_plain
        .iter()
        .map(|(k, s, v)| (k.clone(), s.clone(), 0u32, f32_to_bytes(v)))
        .collect();
    let gguf_f32_path = tmp.join("z_image_f32.gguf");
    write_gguf(&gguf_f32_path, "lumina2", &gguf_f32_entries);
    let (ghdr, gmeta) = peek_file_header(&gguf_f32_path).unwrap();
    assert_eq!(gmeta.get("general.architecture").map(String::as_str), Some("lumina2"));
    assert_eq!(detect_family(&ghdr).unwrap(), (ImageFamily::ZImage, TensorFormat::ZImageComfy));
    let gg_tr = ZImageTransformer::load_single_file(&gguf_f32_path, WeightQuant::F32, Some(cfg)).unwrap();
    let gg_out = gg_tr
        .forward_single(&latents, 4, 4, 0.5, &cap_feats, 5, None, &tracker)
        .unwrap();
    assert!(
        max_abs_diff(&ref_out, &gg_out) < 1e-6,
        "GGUF F32 mismatch: {}",
        max_abs_diff(&ref_out, &gg_out)
    );

    // 3. GGUF Q8_0 (native quantized weights preserved, NOT converted to FP32!)
    let q_ref_tr = ZImageTransformer::load(&tr_dir, WeightQuant::Q8_0).unwrap();
    let q_ref_out = q_ref_tr
        .forward_single(&latents, 4, 4, 0.5, &cap_feats, 5, None, &tracker)
        .unwrap();
    let gguf_q8_entries: Vec<_> = comfy_plain
        .iter()
        .map(|(k, s, v)| {
            if s.len() == 2 && (s[1] as usize).is_multiple_of(32) && !k.ends_with("_token") {
                let raw = quantize_matrix_rows(QType::Q8_0, v, s[0] as usize, s[1] as usize);
                (k.clone(), s.clone(), 8u32, raw)
            } else {
                (k.clone(), s.clone(), 0u32, f32_to_bytes(v))
            }
        })
        .collect();
    let gguf_q8_path = tmp.join("z_image_q8_0.gguf");
    write_gguf(&gguf_q8_path, "lumina2", &gguf_q8_entries);
    let gg_q8_tr = ZImageTransformer::load_single_file(&gguf_q8_path, WeightQuant::F32, Some(cfg)).unwrap();
    let gg_q8_out = gg_q8_tr
        .forward_single(&latents, 4, 4, 0.5, &cap_feats, 5, None, &tracker)
        .unwrap();
    assert!(
        max_abs_diff(&q_ref_out, &gg_q8_out) < 1e-5,
        "GGUF Q8_0 mismatch vs quantized diffusers: {}",
        max_abs_diff(&q_ref_out, &gg_q8_out)
    );

    // Verify zero-dequantization preservation inside UnifiedTensorStore
    let mut store = UnifiedTensorStore::open_file(&gguf_q8_path, "transformer").unwrap();
    let w_qkv = store
        .take_weight_matrix("layers.0.attention.qkv.weight", 3 * cfg.dim, cfg.dim, WeightQuant::F32, true)
        .unwrap();
    assert_eq!(w_qkv.backend_quant_type(), QuantType::Q8_0);

    // 4. Scaled FP8 safetensors (with weight_scale, input_scale, comfy_quant, scaled_fp8 sentinel)
    let mut fp8_entries = Vec::new();
    fp8_entries.push(("scaled_fp8".to_owned(), "F8_E4M3".to_owned(), vec![0], Vec::new()));
    let mut fp8_ref_entries = Vec::new();
    for (k, s, v) in &comfy_plain {
        if s.len() == 2 && k.ends_with(".weight") && !k.ends_with("_token") {
            let max_abs = v.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-6);
            let scale = max_abs / 224.0;
            let qbytes: Vec<u8> = v.iter().map(|&x| f32_to_e4m3(x / scale)).collect();
            let deq_bf16: Vec<u8> = qbytes
                .iter()
                .flat_map(|&b| bf16::from_f32(fp8_e4m3_to_f32(b) * scale).to_le_bytes())
                .collect();
            let stem = k.strip_suffix(".weight").unwrap();
            fp8_entries.push((k.clone(), "F8_E4M3".to_owned(), s.clone(), qbytes));
            fp8_entries.push((
                format!("{stem}.weight_scale"),
                "F32".to_owned(),
                vec![],
                scale.to_le_bytes().to_vec(),
            ));
            fp8_entries.push((
                format!("{stem}.input_scale"),
                "F32".to_owned(),
                vec![],
                1.0f32.to_le_bytes().to_vec(),
            ));
            fp8_entries.push((
                format!("{stem}.comfy_quant"),
                "U8".to_owned(),
                vec![4],
                b"{}\0\0".to_vec(),
            ));
            fp8_ref_entries.push((k.clone(), "BF16".to_owned(), s.clone(), deq_bf16));
        } else {
            fp8_entries.push((k.clone(), "F32".to_owned(), s.clone(), f32_to_bytes(v)));
            fp8_ref_entries.push((k.clone(), "F32".to_owned(), s.clone(), f32_to_bytes(v)));
        }
    }
    let fp8_path = tmp.join("z_image_fp8_scaled.safetensors");
    let fp8_ref_path = tmp.join("z_image_fp8_ref_bf16.safetensors");
    write_safetensors(&fp8_path, &fp8_entries);
    write_safetensors(&fp8_ref_path, &fp8_ref_entries);
    let fp8_tr = ZImageTransformer::load_single_file(&fp8_path, WeightQuant::BF16, Some(cfg)).unwrap();
    let fp8_ref_tr = ZImageTransformer::load_single_file(&fp8_ref_path, WeightQuant::BF16, Some(cfg)).unwrap();
    let fp8_out = fp8_tr
        .forward_single(&latents, 4, 4, 0.5, &cap_feats, 5, None, &tracker)
        .unwrap();
    let fp8_ref_out = fp8_ref_tr
        .forward_single(&latents, 4, 4, 0.5, &cap_feats, 5, None, &tracker)
        .unwrap();
    assert!(max_abs_diff(&fp8_out, &fp8_ref_out) < 1e-6);

    // 5. Negative tests: missing tensor and unexpected tensor
    let mut missing = st_entries.clone();
    missing.retain(|(k, _, _, _)| !k.ends_with("cap_pad_token"));
    let missing_path = tmp.join("missing.safetensors");
    write_safetensors(&missing_path, &missing);
    let err = ZImageTransformer::load_single_file(&missing_path, WeightQuant::F32, Some(cfg))
        .err()
        .unwrap();
    assert!(err.contains("cap_pad_token"), "unexpected error: {err}");

    let mut extra = st_entries.clone();
    extra.push(("bogus_extra_tensor".to_owned(), "F32".to_owned(), vec![4], f32_to_bytes(&[0.0; 4])));
    let extra_path = tmp.join("extra.safetensors");
    write_safetensors(&extra_path, &extra);
    let err = ZImageTransformer::load_single_file(&extra_path, WeightQuant::F32, Some(cfg))
        .err()
        .unwrap();
    assert!(err.contains("bogus_extra_tensor"), "unexpected error: {err}");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn flux_dev_and_schnell_single_file_bfl_and_gguf_match_diffusers() {
    let tracker = std::sync::Mutex::new(crate::image_gen::ops::DeviceTracker::new("cpu"));
    for (fixture, expect_family, guidance) in [
        ("flux_tiny_schnell", ImageFamily::FluxSchnell, None),
        ("flux_tiny_dev", ImageFamily::FluxDev, Some(3.5)),
    ] {
        let dir = testdata(fixture);
        let tr_dir = dir.join("transformer");
        let ref_tr = FluxTransformer::load(&tr_dir, WeightQuant::F32).unwrap();
        let ref_map = load_st_f32_map(&tr_dir);
        let cfg = &ref_tr.config;
        let tmp = temp_dir(fixture);

        let (h_p, w_p) = (2usize, 2usize);
        let img_len = h_p * w_p;
        let txt_len = 3usize;
        let hidden: Vec<f32> = (0..img_len * cfg.in_channels).map(|i| (i as f32 * 0.09).sin() * 0.3).collect();
        let enc_h: Vec<f32> = (0..txt_len * cfg.joint_attention_dim).map(|i| (i as f32 * 0.04).cos() * 0.2).collect();
        let pooled: Vec<f32> = (0..cfg.pooled_projection_dim).map(|i| (i as f32 * 0.11).sin() * 0.2).collect();

        let ref_out = ref_tr
            .forward_single(&hidden, h_p, w_p, &enc_h, txt_len, &pooled, 0.5, guidance, None, &tracker)
            .unwrap();

        // BFL single safetensors with model.diffusion_model. prefix
        let bfl_entries = convert_flux_to_bfl(&ref_map, DIFFUSION_PREFIX);
        let st_entries: Vec<_> = bfl_entries
            .iter()
            .map(|(k, s, v)| (k.clone(), "F32".to_owned(), s.clone(), f32_to_bytes(v)))
            .collect();
        let st_path = tmp.join("bfl.safetensors");
        write_safetensors(&st_path, &st_entries);
        let (hdr, _) = peek_file_header(&st_path).unwrap();
        assert_eq!(detect_family(&hdr).unwrap(), (expect_family, TensorFormat::FluxBfl));
        let st_tr = FluxTransformer::load_single_file(&st_path, WeightQuant::F32, Some(cfg)).unwrap();
        let st_out = st_tr
            .forward_single(&hidden, h_p, w_p, &enc_h, txt_len, &pooled, 0.5, guidance, None, &tracker)
            .unwrap();
        assert!(
            max_abs_diff(&ref_out, &st_out) < 1e-6,
            "{fixture} BFL ST mismatch: {}",
            max_abs_diff(&ref_out, &st_out)
        );

        // city96-style GGUF with Q8_0 weights preserved natively
        let q_ref_tr = FluxTransformer::load(&tr_dir, WeightQuant::Q8_0).unwrap();
        let q_ref_out = q_ref_tr
            .forward_single(&hidden, h_p, w_p, &enc_h, txt_len, &pooled, 0.5, guidance, None, &tracker)
            .unwrap();
        let bfl_plain = convert_flux_to_bfl(&ref_map, "");
        let gg_entries: Vec<_> = bfl_plain
            .iter()
            .map(|(k, s, v)| {
                if s.len() == 2 && (s[1] as usize).is_multiple_of(32) {
                    let raw = quantize_matrix_rows(QType::Q8_0, v, s[0] as usize, s[1] as usize);
                    (k.clone(), s.clone(), 8u32, raw)
                } else {
                    (k.clone(), s.clone(), 0u32, f32_to_bytes(v))
                }
            })
            .collect();
        let gg_path = tmp.join("flux_q8_0.gguf");
        write_gguf(&gg_path, "flux", &gg_entries);
        let gg_tr = FluxTransformer::load_single_file(&gg_path, WeightQuant::F32, Some(cfg)).unwrap();
        let gg_out = gg_tr
            .forward_single(&hidden, h_p, w_p, &enc_h, txt_len, &pooled, 0.5, guidance, None, &tracker)
            .unwrap();
        assert!(
            max_abs_diff(&q_ref_out, &gg_out) < 1e-5,
            "{fixture} GGUF Q8_0 mismatch: {}",
            max_abs_diff(&q_ref_out, &gg_out)
        );

        // Confirm zero-dequantization preservation inside UnifiedTensorStore for linear1 & final_layer
        let mut store = UnifiedTensorStore::open_file(&gg_path, "transformer").unwrap();
        let d = cfg.inner_dim();
        let lin1 = store
            .take_fused_linear1("single_blocks.0.linear1", d, 4 * d, WeightQuant::F32, true, ("q", "k", "v", "mlp"))
            .unwrap();
        assert_eq!(lin1.0.weight.backend_quant_type(), QuantType::Q8_0);
        assert_eq!(lin1.3.weight.backend_quant_type(), QuantType::Q8_0);

        let _ = fs::remove_dir_all(&tmp);
    }
}

#[test]
fn detect_family_rejects_unknown_layout_with_found_keys() {
    let fake = vec![
        ("foo.bar.weight".to_owned(), vec![16, 16]),
        ("baz.bias".to_owned(), vec![16]),
    ];
    let err = detect_family(&fake).unwrap_err();
    assert!(err.contains("foo.bar.weight"), "error missing found key: {err}");
    assert!(err.contains("baz.bias"), "error missing found key: {err}");
}

#[test]
fn hub_parse_file_reference_handles_all_forms() {
    use crate::hub::parse_file_reference;
    assert_eq!(
        parse_file_reference("jayn7/Z-Image-Turbo-GGUF:z_image_turbo-Q4_K_M.gguf").unwrap(),
        Some((
            "jayn7".to_owned(),
            "Z-Image-Turbo-GGUF".to_owned(),
            "z_image_turbo-Q4_K_M.gguf".to_owned()
        ))
    );
    assert_eq!(
        parse_file_reference("Comfy-Org/z_image_turbo:split_files/vae/ae.safetensors").unwrap(),
        Some((
            "Comfy-Org".to_owned(),
            "z_image_turbo".to_owned(),
            "split_files/vae/ae.safetensors".to_owned()
        ))
    );
    assert_eq!(
        parse_file_reference("hf://city96/FLUX.1-schnell-gguf/flux1-schnell-Q4_K_S.gguf").unwrap(),
        Some((
            "city96".to_owned(),
            "FLUX.1-schnell-gguf".to_owned(),
            "flux1-schnell-Q4_K_S.gguf".to_owned()
        ))
    );
    assert_eq!(
        parse_file_reference("https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors").unwrap(),
        Some((
            "comfyanonymous".to_owned(),
            "flux_text_encoders".to_owned(),
            "clip_l.safetensors".to_owned()
        ))
    );
    // Plain repo:QUANT stays None (handled by existing GGUF selector path).
    assert_eq!(parse_file_reference("owner/repo:Q4_K_M").unwrap(), None);
    assert_eq!(parse_file_reference("Tongyi-MAI/Z-Image-Turbo").unwrap(), None);
}

#[test]
fn single_file_encoders_and_bfl_ae_match_diffusers_dirs() {
    use crate::image_gen::clip_encoder::ClipTextEncoder;
    use crate::image_gen::t5_encoder::T5Encoder;
    use crate::image_gen::text_encoder::Qwen3TextEncoder;
    use crate::image_gen::vae::AutoencoderKl;

    let tracker = std::sync::Mutex::new(crate::image_gen::ops::DeviceTracker::new("cpu"));
    let tmp = temp_dir("encoders_ae");

    // 1. Qwen3-4B: single safetensors (with lm_head) + llama.cpp GGUF
    let q_dir = testdata("z_image_tiny").join("text_encoder");
    let q_ref = Qwen3TextEncoder::load(&q_dir, WeightQuant::F32).unwrap();
    let q_map = load_st_f32_map(&q_dir);
    let ids = [1u32, 2, 3, 4];
    let mask = [true, true, true, false];
    let (q_len, q_ref_out) = q_ref.encode_penultimate(&ids, &mask, None, &tracker).unwrap();

    let mut q_st_entries: Vec<_> = q_map
        .iter()
        .map(|(k, (s, v))| (k.clone(), "F32".to_owned(), s.clone(), f32_to_bytes(v)))
        .collect();
    q_st_entries.push((
        "lm_head.weight".to_owned(),
        "F32".to_owned(),
        vec![q_ref.config.vocab_size as u64, q_ref.config.hidden_size as u64],
        f32_to_bytes(&vec![0.0; q_ref.config.vocab_size * q_ref.config.hidden_size]),
    ));
    let q_st_path = tmp.join("qwen_3_4b.safetensors");
    write_safetensors(&q_st_path, &q_st_entries);
    let q_st = Qwen3TextEncoder::load_single_file(&q_st_path, WeightQuant::F32, Some(&q_ref.config)).unwrap();
    let (q_st_len, q_st_out) = q_st.encode_penultimate(&ids, &mask, None, &tracker).unwrap();
    assert_eq!(q_len, q_st_len);
    assert!(max_abs_diff(&q_ref_out, &q_st_out) < 1e-6);

    let q_gg_entries: Vec<_> = q_map
        .iter()
        .map(|(k, (s, v))| {
            let bare = k.strip_prefix("model.").unwrap_or(k);
            let mapped = if bare == "embed_tokens.weight" {
                "token_embd.weight".to_owned()
            } else if bare == "norm.weight" {
                "output_norm.weight".to_owned()
            } else if let Some(rest) = bare.strip_prefix("layers.") {
                let (i, tail) = rest.split_once('.').unwrap();
                let gtail = tail
                    .replace("input_layernorm.", "attn_norm.")
                    .replace("self_attn.q_proj.", "attn_q.")
                    .replace("self_attn.k_proj.", "attn_k.")
                    .replace("self_attn.v_proj.", "attn_v.")
                    .replace("self_attn.o_proj.", "attn_output.")
                    .replace("self_attn.q_norm.", "attn_q_norm.")
                    .replace("self_attn.k_norm.", "attn_k_norm.")
                    .replace("post_attention_layernorm.", "ffn_norm.")
                    .replace("mlp.gate_proj.", "ffn_gate.")
                    .replace("mlp.up_proj.", "ffn_up.")
                    .replace("mlp.down_proj.", "ffn_down.");
                format!("blk.{i}.{gtail}")
            } else {
                panic!("unmapped qwen3 key {k}");
            };
            (mapped, s.clone(), 0u32, f32_to_bytes(v))
        })
        .collect();
    let q_gg_path = tmp.join("qwen_3_4b.gguf");
    write_gguf(&q_gg_path, "qwen3", &q_gg_entries);
    let q_gg = Qwen3TextEncoder::load_single_file(&q_gg_path, WeightQuant::F32, Some(&q_ref.config)).unwrap();
    let (_, q_gg_out) = q_gg.encode_penultimate(&ids, &mask, None, &tracker).unwrap();
    assert!(max_abs_diff(&q_ref_out, &q_gg_out) < 1e-6);

    // 2. CLIP-L standalone safetensors (with text_projection & logit_scale)
    let c_dir = testdata("flux_tiny_schnell").join("text_encoder");
    let c_ref = ClipTextEncoder::load(&c_dir, WeightQuant::F32).unwrap();
    let c_map = load_st_f32_map(&c_dir);
    let c_ids = [1u32, 3, c_ref.config.eos_token_id];
    let c_ref_out = c_ref.encode_pooled(&c_ids, None, &tracker).unwrap();
    let mut c_entries: Vec<_> = c_map
        .iter()
        .map(|(k, (s, v))| (k.clone(), "F32".to_owned(), s.clone(), f32_to_bytes(v)))
        .collect();
    c_entries.push(("logit_scale".to_owned(), "F32".to_owned(), vec![], 1.0f32.to_le_bytes().to_vec()));
    let c_path = tmp.join("clip_l.safetensors");
    write_safetensors(&c_path, &c_entries);
    let c_st = ClipTextEncoder::load_single_file(&c_path, WeightQuant::F32, Some(&c_ref.config)).unwrap();
    let c_out = c_st.encode_pooled(&c_ids, None, &tracker).unwrap();
    assert!(max_abs_diff(&c_ref_out, &c_out) < 1e-6);

    // 3. T5-XXL: scaled FP8 safetensors (with scale_weight + scaled_fp8 sentinel) + city96 GGUF Q8_0
    let t5_dir = testdata("flux_tiny_schnell").join("text_encoder_2");
    let t5_ref = T5Encoder::load(&t5_dir, WeightQuant::F32).unwrap();
    let t5_q_ref = T5Encoder::load(&t5_dir, WeightQuant::Q8_0).unwrap();
    let t5_map = load_st_f32_map(&t5_dir);
    let t5_ids = [1u32, 2, 3];
    let t5_ref_out = t5_ref.encode(&t5_ids, None, &tracker).unwrap();
    let t5_q_ref_out = t5_q_ref.encode(&t5_ids, None, &tracker).unwrap();

    let mut t5_fp8 = Vec::new();
    let mut t5_fp8_ref = Vec::new();
    t5_fp8.push(("scaled_fp8".to_owned(), "F8_E4M3".to_owned(), vec![0], Vec::new()));
    for (k, (s, v)) in &t5_map {
        if s.len() == 2 && k.starts_with("encoder.block.") && !k.contains("relative_attention_bias") {
            let max_abs = v.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-6);
            let scale = max_abs / 224.0;
            let qbytes: Vec<u8> = v.iter().map(|&x| f32_to_e4m3(x / scale)).collect();
            let deq_bf16: Vec<u8> = qbytes
                .iter()
                .flat_map(|&b| bf16::from_f32(fp8_e4m3_to_f32(b) * scale).to_le_bytes())
                .collect();
            let stem = k.strip_suffix(".weight").unwrap();
            t5_fp8.push((k.clone(), "F8_E4M3".to_owned(), s.clone(), qbytes));
            t5_fp8.push((format!("{stem}.scale_weight"), "F32".to_owned(), vec![], scale.to_le_bytes().to_vec()));
            t5_fp8_ref.push((k.clone(), "BF16".to_owned(), s.clone(), deq_bf16));
        } else {
            t5_fp8.push((k.clone(), "F32".to_owned(), s.clone(), f32_to_bytes(v)));
            t5_fp8_ref.push((k.clone(), "F32".to_owned(), s.clone(), f32_to_bytes(v)));
        }
    }
    let t5_fp8_path = tmp.join("t5xxl_fp8_scaled.safetensors");
    let t5_fp8_ref_path = tmp.join("t5xxl_fp8_ref.safetensors");
    write_safetensors(&t5_fp8_path, &t5_fp8);
    write_safetensors(&t5_fp8_ref_path, &t5_fp8_ref);
    let t5_fp8_enc = T5Encoder::load_single_file(&t5_fp8_path, WeightQuant::BF16, Some(&t5_ref.config)).unwrap();
    let t5_fp8_ref_enc = T5Encoder::load_single_file(&t5_fp8_ref_path, WeightQuant::BF16, Some(&t5_ref.config)).unwrap();
    assert!(max_abs_diff(
        &t5_fp8_enc.encode(&t5_ids, None, &tracker).unwrap(),
        &t5_fp8_ref_enc.encode(&t5_ids, None, &tracker).unwrap()
    ) < 1e-6);

    let mut t5_gg = Vec::new();
    for (k, (s, v)) in &t5_map {
        if k == "encoder.embed_tokens.weight" && t5_map.contains_key("shared.weight") {
            continue;
        }
        let mapped = if k == "shared.weight" || k == "encoder.embed_tokens.weight" {
            "token_embd.weight".to_owned()
        } else if k == "encoder.final_layer_norm.weight" {
            "enc.output_norm.weight".to_owned()
        } else if let Some(rest) = k.strip_prefix("encoder.block.") {
            let (i, tail) = rest.split_once('.').unwrap();
            let gtail = match tail {
                "layer.0.layer_norm.weight" => "attn_norm.weight",
                "layer.0.SelfAttention.q.weight" => "attn_q.weight",
                "layer.0.SelfAttention.k.weight" => "attn_k.weight",
                "layer.0.SelfAttention.v.weight" => "attn_v.weight",
                "layer.0.SelfAttention.o.weight" => "attn_o.weight",
                "layer.0.SelfAttention.relative_attention_bias.weight" => "attn_rel_b.weight",
                "layer.1.layer_norm.weight" => "ffn_norm.weight",
                "layer.1.DenseReluDense.wi_0.weight" => "ffn_gate.weight",
                "layer.1.DenseReluDense.wi_1.weight" => "ffn_up.weight",
                "layer.1.DenseReluDense.wo.weight" => "ffn_down.weight",
                other => panic!("unmapped t5 key {k} ({other})"),
            };
            format!("enc.blk.{i}.{gtail}")
        } else {
            panic!("unmapped t5 key {k}");
        };
        if s.len() == 2 && (s[1] as usize).is_multiple_of(32) && mapped != "token_embd.weight" && !mapped.ends_with("attn_rel_b.weight") {
            t5_gg.push((mapped, s.clone(), 8u32, quantize_matrix_rows(QType::Q8_0, v, s[0] as usize, s[1] as usize)));
        } else {
            t5_gg.push((mapped, s.clone(), 0u32, f32_to_bytes(v)));
        }
    }
    let t5_gg_path = tmp.join("t5xxl_q8_0.gguf");
    write_gguf(&t5_gg_path, "t5encoder", &t5_gg);
    let t5_gg_enc = T5Encoder::load_single_file(&t5_gg_path, WeightQuant::F32, Some(&t5_ref.config)).unwrap();
    let t5_gg_out = t5_gg_enc.encode(&t5_ids, None, &tracker).unwrap();
    assert!(
        max_abs_diff(&t5_q_ref_out, &t5_gg_out) < 1e-5,
        "T5 GGUF Q8_0 mismatch: {} (vs f32 diff={})",
        max_abs_diff(&t5_q_ref_out, &t5_gg_out),
        max_abs_diff(&t5_ref_out, &t5_gg_out)
    );

    // 4. BFL ae.safetensors (reversed decoder.up.{N-1..0}, nin_shortcut, [c,c,1,1] mid.attn_1)
    let v_dir = testdata("z_image_tiny").join("vae");
    let v_ref = AutoencoderKl::load(&v_dir).unwrap();
    let v_map = load_st_f32_map(&v_dir);
    let n_levels = v_ref.config.block_out_channels.len();
    let lat: Vec<f32> = (0..v_ref.config.latent_channels * 2 * 2)
        .map(|i| (i as f32 * 0.13).sin() * 0.4)
        .collect();
    let (rh, rw, rpix) = v_ref.decode_scaled(&lat, 2, 2).unwrap();

    let mut ae_entries = Vec::new();
    for (k, (s, v)) in &v_map {
        let (mapped, out_s) = if let Some(rest) = k.strip_prefix("decoder.up_blocks.") {
            let (bi_s, tail) = rest.split_once('.').unwrap();
            let bi: usize = bi_s.parse().unwrap();
            let bfl_i = n_levels - 1 - bi;
            let btail = tail
                .replace("resnets.", "block.")
                .replace("conv_shortcut.", "nin_shortcut.")
                .replace("upsamplers.0.conv.", "upsample.conv.");
            (format!("decoder.up.{bfl_i}.{btail}"), s.clone())
        } else if let Some(rest) = k.strip_prefix("encoder.down_blocks.") {
            let (bi, tail) = rest.split_once('.').unwrap();
            let btail = tail
                .replace("resnets.", "block.")
                .replace("conv_shortcut.", "nin_shortcut.")
                .replace("downsamplers.0.conv.", "downsample.conv.");
            (format!("encoder.down.{bi}.{btail}"), s.clone())
        } else if k.starts_with("decoder.mid_block.resnets.") || k.starts_with("encoder.mid_block.resnets.") {
            let (side, rest) = k.split_once(".mid_block.resnets.").unwrap();
            let (ri_s, tail) = rest.split_once('.').unwrap();
            let ri: usize = ri_s.parse().unwrap();
            let btail = tail.replace("conv_shortcut.", "nin_shortcut.");
            (format!("{side}.mid.block_{}.{btail}", ri + 1), s.clone())
        } else if k.starts_with("decoder.mid_block.attentions.0.") || k.starts_with("encoder.mid_block.attentions.0.") {
            let (side, tail) = k.split_once(".mid_block.attentions.0.").unwrap();
            let (bname, ns) = match tail {
                "group_norm.weight" => ("norm.weight", s.clone()),
                "group_norm.bias" => ("norm.bias", s.clone()),
                "to_q.weight" => ("q.weight", vec![s[0], s[1], 1, 1]),
                "to_q.bias" => ("q.bias", s.clone()),
                "to_k.weight" => ("k.weight", vec![s[0], s[1], 1, 1]),
                "to_k.bias" => ("k.bias", s.clone()),
                "to_v.weight" => ("v.weight", vec![s[0], s[1], 1, 1]),
                "to_v.bias" => ("v.bias", s.clone()),
                "to_out.0.weight" => ("proj_out.weight", vec![s[0], s[1], 1, 1]),
                "to_out.0.bias" => ("proj_out.bias", s.clone()),
                other => panic!("unmapped mid_attn key {k} ({other})"),
            };
            (format!("{side}.mid.attn_1.{bname}"), ns)
        } else {
            (k.replace(".conv_norm_out.", ".norm_out."), s.clone())
        };
        ae_entries.push((mapped, "F32".to_owned(), out_s, f32_to_bytes(v)));
    }
    let ae_path = tmp.join("ae.safetensors");
    write_safetensors(&ae_path, &ae_entries);
    let ae = AutoencoderKl::load_single_file(&ae_path, Some(&v_ref.config)).unwrap();
    let (ah, aw, apix) = ae.decode_scaled(&lat, 2, 2).unwrap();
    assert_eq!((rh, rw), (ah, aw));
    assert!(
        max_abs_diff(&rpix, &apix) < 1e-6,
        "BFL ae.safetensors mismatch: {}",
        max_abs_diff(&rpix, &apix)
    );

    // Negative check on ae.safetensors unexpected tensor
    let mut ae_extra = ae_entries.clone();
    ae_extra.push(("decoder.mystery.weight".to_owned(), "F32".to_owned(), vec![2], f32_to_bytes(&[0.0; 2])));
    let ae_extra_path = tmp.join("ae_extra.safetensors");
    write_safetensors(&ae_extra_path, &ae_extra);
    let err = AutoencoderKl::load_single_file(&ae_extra_path, Some(&v_ref.config)).err().unwrap();
    assert!(err.contains("decoder.mystery.weight"), "got: {err}");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn lora_diffusers_comfy_and_kohya_match_and_never_mutate_base() {
    use crate::image_gen::lora::{map_lora_stem_for_family, with_active_loras, LoraFamily, LoraSet};
    use std::sync::Arc;

    let tr_dir = testdata("z_image_tiny").join("transformer");
    let tr_f32 = ZImageTransformer::load(&tr_dir, WeightQuant::F32).unwrap();
    let tr_q8 = ZImageTransformer::load(&tr_dir, WeightQuant::Q8_0).unwrap();
    let d = tr_f32.config.dim;
    let rank = 2usize;
    let a: Vec<f32> = (0..rank * d).map(|i| (i as f32 * 0.17).sin() * 0.25).collect();
    let b: Vec<f32> = (0..d * rank).map(|i| (i as f32 * 0.23).cos() * 0.25).collect();
    let alpha = 4.0f32;
    let tmp = temp_dir("lora");

    // Write identical LoRA in all 3 key conventions.
    let diff_path = tmp.join("lora_diffusers.safetensors");
    write_safetensors(
        &diff_path,
        &[
            ("transformer.layers.0.attention.to_q.lora_A.weight".into(), "F32".into(), vec![rank as u64, d as u64], f32_to_bytes(&a)),
            ("transformer.layers.0.attention.to_q.lora_B.weight".into(), "F32".into(), vec![d as u64, rank as u64], f32_to_bytes(&b)),
            ("transformer.layers.0.attention.to_q.alpha".into(), "F32".into(), vec![], alpha.to_le_bytes().to_vec()),
        ],
    );
    let comfy_path = tmp.join("lora_comfy.safetensors");
    write_safetensors(
        &comfy_path,
        &[
            ("diffusion_model.layers.0.attention.to_q.lora_A.default.weight".into(), "F32".into(), vec![rank as u64, d as u64], f32_to_bytes(&a)),
            ("diffusion_model.layers.0.attention.to_q.lora_B.default.weight".into(), "F32".into(), vec![d as u64, rank as u64], f32_to_bytes(&b)),
            ("diffusion_model.layers.0.attention.to_q.alpha".into(), "F32".into(), vec![], alpha.to_le_bytes().to_vec()),
        ],
    );
    let kohya_path = tmp.join("lora_kohya.safetensors");
    write_safetensors(
        &kohya_path,
        &[
            ("lora_unet_layers_0_attention_to_q.lora_down.weight".into(), "F32".into(), vec![rank as u64, d as u64], f32_to_bytes(&a)),
            ("lora_unet_layers_0_attention_to_q.lora_up.weight".into(), "F32".into(), vec![d as u64, rank as u64], f32_to_bytes(&b)),
            ("lora_unet_layers_0_attention_to_q.alpha".into(), "F32".into(), vec![], alpha.to_le_bytes().to_vec()),
        ],
    );

    let latents: Vec<f32> = (0..tr_f32.config.in_channels * 4 * 4).map(|i| (i as f32 * 0.07).sin() * 0.3).collect();
    let cap_feats: Vec<f32> = (0..5 * tr_f32.config.cap_feat_dim).map(|i| (i as f32 * 0.05).cos() * 0.2).collect();
    let tracker = std::sync::Mutex::new(crate::image_gen::ops::DeviceTracker::new("cpu"));

    let base_out = tr_f32.forward_single(&latents, 4, 4, 0.5, &cap_feats, 5, None, &tracker).unwrap();

    // strength 0.0 matches base identically
    let mut s_zero = LoraSet::default();
    assert_eq!(s_zero.load_file(&diff_path, 0.0, "diff").unwrap(), 0);
    let zero_out = with_active_loras(Some(Arc::new(s_zero)), || {
        tr_f32.forward_single(&latents, 4, 4, 0.5, &cap_feats, 5, None, &tracker).unwrap()
    });
    assert_eq!(base_out, zero_out);

    // Non-zero strength changes output and all 3 conventions match identically
    let z_layers = tr_f32.linear_layers();
    let mut outs = Vec::new();
    for p in [&diff_path, &comfy_path, &kohya_path] {
        let mut set = LoraSet::default();
        assert_eq!(
            set.load_file_for_family(p, 0.8, "test", Some(LoraFamily::ZImage), &z_layers)
                .unwrap(),
            1
        );
        let out = with_active_loras(Some(Arc::new(set)), || {
            tr_f32.forward_single(&latents, 4, 4, 0.5, &cap_feats, 5, None, &tracker).unwrap()
        });
        outs.push(out);
    }
    let delta = max_abs_diff(&base_out, &outs[0]);
    assert!(delta > 1e-4, "expected LoRA to change output, diff={delta}");
    assert!(max_abs_diff(&outs[0], &outs[1]) < 1e-6, "diffusers vs comfy mismatch");
    assert!(max_abs_diff(&outs[0], &outs[2]) < 1e-6, "diffusers vs kohya mismatch");

    // Verify family-aware mapping: FLUX keeps x_embedder, maps final_layer.linear -> proj_out,
    // and maps final_layer.adaLN_modulation.1 -> norm_out.linear with B halves swapped.
    assert_eq!(
        map_lora_stem_for_family(Some(LoraFamily::Flux), "transformer.x_embedder", 8, 4, None),
        vec![("x_embedder".to_owned(), 0, 8, false)]
    );
    assert_eq!(
        map_lora_stem_for_family(Some(LoraFamily::Flux), "final_layer.linear", 8, 4, None),
        vec![("proj_out".to_owned(), 0, 8, false)]
    );
    assert_eq!(
        map_lora_stem_for_family(
            Some(LoraFamily::Flux),
            "final_layer.adaLN_modulation.1",
            8,
            4,
            None
        ),
        vec![("norm_out.linear".to_owned(), 0, 8, true)]
    );
    assert_eq!(
        map_lora_stem_for_family(Some(LoraFamily::ZImage), "final_layer.linear", 8, 4, None),
        vec![("all_final_layer.2-1.linear".to_owned(), 0, 8, false)]
    );

    // Subsequent call without LoRA matches original base bit-identically (no mutation!)
    let after_out = tr_f32.forward_single(&latents, 4, 4, 0.5, &cap_feats, 5, None, &tracker).unwrap();
    assert_eq!(base_out, after_out);

    // Works on quantized Q8_0 base weights without mutating them
    let q8_base = tr_q8.forward_single(&latents, 4, 4, 0.5, &cap_feats, 5, None, &tracker).unwrap();
    let mut q8_set = LoraSet::default();
    q8_set.load_file(&diff_path, 0.8, "diff").unwrap();
    let q8_lora = with_active_loras(Some(Arc::new(q8_set)), || {
        tr_q8.forward_single(&latents, 4, 4, 0.5, &cap_feats, 5, None, &tracker).unwrap()
    });
    assert!(max_abs_diff(&q8_base, &q8_lora) > 1e-4);
    let q8_after = tr_q8.forward_single(&latents, 4, 4, 0.5, &cap_feats, 5, None, &tracker).unwrap();
    assert_eq!(q8_base, q8_after);

    let _ = fs::remove_dir_all(&tmp);
}
