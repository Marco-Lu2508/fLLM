//! Names, shapes and metadata of a llama.cpp mmproj file (`qwen3vl_merger`): the mapping
//! from clip tensor names to the fields of `QwenVlEncoder`. The tower arithmetic (rotary
//! angles, position interpolation, attention, merger, frame runs) lives once in
//! `qwen_vl.rs`; this file only reads the file.
use super::qwen_vl::{Act, Block, Merger, Mlp, QwenVlConfig, VisionNorm};
use crate::compute::{LayerNorm, Linear, Tensor};
use fllm_gguf_probe::MappedGguf;
use serde_json::Value;

fn meta_u64(meta: &serde_json::Map<String, Value>, key: &str) -> Result<usize, String> {
    meta.get(key)
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("missing/invalid mmproj metadata {key}"))
}

fn meta_triple(meta: &serde_json::Map<String, Value>, key: &str) -> Result<[f32; 3], String> {
    let a = meta
        .get(key)
        .and_then(Value::as_array)
        .filter(|a| a.len() == 3)
        .ok_or_else(|| format!("invalid mmproj metadata {key}"))?;
    let mut out = [0.0; 3];
    for (o, v) in out.iter_mut().zip(a) {
        *o = v.as_f64().ok_or("invalid image mean/std")? as f32;
    }
    Ok(out)
}

fn norm(mapping: &MappedGguf, base: &str, dim: usize, eps: f32) -> Result<VisionNorm, String> {
    Ok(VisionNorm::Layer(LayerNorm::load(mapping, base, dim, eps)?))
}

fn fast(linear: &mut Linear) {
    linear.enable_fast_cpu();
}

/// Reads a clip-layout mmproj mapping into the blocks of a `QwenVlEncoder` and hands them
/// to `build` together with the config, the patch embedding, the position table and the
/// merger: names, shapes and metadata only. The caller owns the pool and the device.
pub(crate) fn from_clip<T>(
    mapping: &MappedGguf,
    image_token_id: i64,
    video_token_id: Option<i64>,
    _threads: usize,
    _device: &str,
    build: impl FnOnce(QwenVlConfig, Linear, Option<Vec<f32>>, Vec<Block>, Merger) -> Result<T, String>,
) -> Result<T, String> {
    let meta = &mapping.index().metadata;
    if meta.get("clip.projector_type").and_then(Value::as_str) != Some("qwen3vl_merger") {
        return Err("mmproj projector is not qwen3vl_merger".into());
    }
    let dim = meta_u64(meta, "clip.vision.embedding_length")?;
    let out_dim = meta_u64(meta, "clip.vision.projection_dim")?;
    let mlp_hidden = meta_u64(meta, "clip.vision.feed_forward_length")?;
    let depth = meta_u64(meta, "clip.vision.block_count")?;
    let heads = meta_u64(meta, "clip.vision.attention.head_count")?;
    let patch = meta_u64(meta, "clip.vision.patch_size")?;
    let merge = meta_u64(meta, "clip.vision.spatial_merge_size").unwrap_or(2);
    let temporal = 2usize;
    let eps = meta
        .get("clip.vision.attention.layer_norm_epsilon")
        .and_then(Value::as_f64)
        .unwrap_or(1e-6) as f32;
    if eps <= 0.0 || !eps.is_finite() {
        return Err("invalid mmproj layer norm epsilon".into());
    }
    if dim % heads != 0 || (dim / heads) % 4 != 0 || depth > 128 || dim > 8192 || merge == 0 {
        return Err("unsupported mmproj vision dimensions".into());
    }
    let act = match meta.get("clip.use_gelu").and_then(Value::as_bool) {
        Some(false) => Act::Gelu,
        _ => Act::GeluTanh,
    };
    // Pixel bounds: the file's own `clip.vision.image_min/max_pixels` when present
    // (llama.cpp converters write the preprocessor size there), else the Qwen3-VL
    // processor defaults (shortest_edge 65536, longest_edge 16777216). Video bounds
    // have no mmproj keys; the Qwen3-VL video processor defaults apply
    // (shortest_edge 4096, longest_edge 25165824).
    let meta_pixels = |key: &str| meta.get(key).and_then(Value::as_u64).map(|n| n as usize).filter(|&n| n > 0);
    let (min_pixels, max_pixels) = (
        meta_pixels("clip.vision.image_min_pixels").unwrap_or(65536),
        meta_pixels("clip.vision.image_max_pixels").unwrap_or(16_777_216),
    );
    // Split temporal patch embedding: `v.patch_embd.weight` holds slice 0 and
    // `v.patch_embd.weight.1` slice 1 of the Conv3d kernel [temporal][patch][patch][in][out]
    // flattened as [out, rest] in GGUF order [patch, patch, 3, out]. Concatenating the two
    // slices in temporal order and reordering each output row to (channel, temporal, y, x)
    // gives the matrix over the patches `preprocess::qwen_patches` produces.
    let has = |name: &str| mapping.index().tensors.iter().any(|t| t.name == name);
    let patch_len = 3 * patch * patch;
    let mut patch_data = vec![0.0f32; patch_len * temporal * dim];
    for t in 0..temporal {
        let name = if t == 0 {
            "v.patch_embd.weight".to_owned()
        } else {
            format!("v.patch_embd.weight.{t}")
        };
        if !has(&name) {
            return Err(format!("missing mmproj tensor {name}"));
        }
        let w = Tensor::load(mapping, &name)?;
        if w.shape != [patch, patch, 3, dim] {
            return Err(format!("invalid patch embedding shape for {name}: {:?}", w.shape));
        }
        let full_len = patch_len * temporal;
        for o in 0..dim {
            for c in 0..3 {
                for y in 0..patch {
                    for x in 0..patch {
                        let src = ((o * 3 + c) * patch + y) * patch + x;
                        let dst = o * full_len + (c * temporal + t) * patch * patch + y * patch + x;
                        patch_data[dst] = w.data[src];
                    }
                }
            }
        }
    }
    let patch_bias = has("v.patch_embd.bias").then(|| Tensor::load(mapping, "v.patch_embd.bias")).transpose()?.map(|t| t.data);
    let mut patch_embed = Linear::from_parts(
        Tensor { shape: vec![patch_len * temporal, dim], data: patch_data },
        dim,
        patch_len * temporal,
        patch_bias,
    )?;
    fast(&mut patch_embed);

    // The position table is stored [hidden, side*side] in GGUF order (the hidden index
    // runs fastest in the flat data); the encoder reads it as (position, hidden) rows, so
    // transpose once here: element (d, p) sits at flat index d + dim * p.
    let pos = Tensor::load(mapping, "v.position_embd.weight")?;
    if pos.shape.len() != 2 || pos.shape[0] != dim {
        return Err(format!("invalid position embedding shape: {:?}", pos.shape));
    }
    let pos_side = (pos.shape[1] as f64).sqrt().round() as usize;
    if pos_side * pos_side != pos.shape[1] {
        return Err("position embedding table must be square".into());
    }
    let mut pos_data = vec![0.0f32; pos_side * pos_side * dim];
    for p in 0..pos_side * pos_side {
        for d in 0..dim {
            pos_data[p * dim + d] = pos.data[d + dim * p];
        }
    }

    let mut blocks = Vec::with_capacity(depth);
    for i in 0..depth {
        let p = format!("v.blk.{i}");
        let mut qkv = Linear::load(mapping, &format!("{p}.attn_qkv"), 3 * dim, dim)?;
        let mut proj = Linear::load(mapping, &format!("{p}.attn_out"), dim, dim)?;
        let mut fc1 = Linear::load(mapping, &format!("{p}.ffn_up"), mlp_hidden, dim)?;
        let mut fc2 = Linear::load(mapping, &format!("{p}.ffn_down"), dim, mlp_hidden)?;
        for linear in [&mut qkv, &mut proj, &mut fc1, &mut fc2] {
            fast(linear);
        }
        blocks.push(Block {
            norm1: norm(mapping, &format!("{p}.ln1"), dim, eps)?,
            norm2: norm(mapping, &format!("{p}.ln2"), dim, eps)?,
            qkv,
            proj,
            mlp: Mlp::Plain { fc1, fc2 },
        });
    }
    let merged = dim * merge * merge;
    let mut merger_fc1 = Linear::load(mapping, "mm.0", merged, merged)?;
    let mut merger_fc2 = Linear::load(mapping, "mm.2", out_dim, merged)?;
    fast(&mut merger_fc1);
    fast(&mut merger_fc2);
    let merger = Merger {
        norm: norm(mapping, "v.post_ln", dim, eps)?,
        fc1: merger_fc1,
        fc2: merger_fc2,
    };

    let cfg = QwenVlConfig {
        dim,
        depth,
        heads,
        mlp_hidden,
        patch,
        temporal,
        merge,
        out_dim,
        v25: false,
        v3: true,
        pos_side,
        deepstack: Vec::new(),
        window_size: 0,
        fullatt: Vec::new(),
        theta: 10000.0,
        act,
        mean: meta_triple(meta, "clip.vision.image_mean").unwrap_or([0.5, 0.5, 0.5]),
        std: meta_triple(meta, "clip.vision.image_std").unwrap_or([0.5, 0.5, 0.5]),
        // Pixel bounds from the file metadata or the Qwen3-VL processor defaults
        // (see the metadata read above); the server limit in `pixel_bounds` applies
        // on top.
        min_pixels,
        max_pixels,
        video_min_pixels: 4096,
        video_max_pixels: 25_165_824,
        image_token_id,
        video_token_id,
        tokens_per_second: 2.0,
    };
    build(cfg, patch_embed, Some(pos_data), blocks, merger)
}
