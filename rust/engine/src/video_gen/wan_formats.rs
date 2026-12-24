//! Single-file Wan checkpoint detection and key remapping (ComfyUI safetensors & GGUF:
//! `city96`, `QuantStack`, `unsloth` layouts).
//!
//! Family detection inspects **tensor names and shapes only** — never the file name.
//! GGUF quantized matrices stay in their native GGML block format (`Q4_K`, `Q5_K`, `Q6_K`,
//! `Q8_0`, `F16`, `BF16`, ...) without converting to FP32 first.

use std::collections::BTreeMap;
use std::path::Path;

use crate::image_gen::loader::tensor_to_f32;
use crate::image_gen::ops::{Linear, WeightMatrix};
use crate::image_gen::WeightQuant;
use crate::video_gen::wan_transformer::WanTransformerConfig;

/// Verified ungated default Hugging Face references for single-file Wan checkpoints.
pub const DEFAULT_WAN_TEXT_ENCODER: &str =
    "city96/umt5-xxl-encoder-gguf:umt5-xxl-encoder-Q8_0.gguf";
pub const DEFAULT_WAN21_VAE: &str =
    "Comfy-Org/Wan_2.1_ComfyUI_repackaged:split_files/vae/wan_2.1_vae.safetensors";
pub const DEFAULT_WAN22_VAE: &str =
    "Comfy-Org/Wan_2.2_ComfyUI_Repackaged:split_files/vae/wan2.2_vae.safetensors";

/// Detected Wan architecture derived strictly from tensor names and shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WanModelFamily {
    /// Wan2.1-T2V-1.3B (`in_channels=16, num_heads=12, num_layers=30`).
    Wan21_1_3B,
    /// Wan2.1-T2V-14B or one branch of Wan2.2-A14B (`in_channels=16, num_heads=40, num_layers=40`).
    Wan14B,
    /// Wan2.2-TI2V-5B (`in_channels=48, num_heads=24, num_layers=30`, `expand_timesteps=true`).
    Wan22Ti2v5B,
    /// Custom/tiny test checkpoint (inferred directly from shapes).
    Custom {
        num_layers: usize,
        num_heads: usize,
        head_dim: usize,
        in_channels: usize,
        ffn_dim: usize,
        text_dim: usize,
        freq_dim: usize,
    },
}

impl WanModelFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Wan21_1_3B => "wan2.1-1.3b",
            Self::Wan14B => "wan-14b",
            Self::Wan22Ti2v5B => "wan2.2-ti2v-5b",
            Self::Custom { .. } => "wan-custom",
        }
    }

    pub fn default_vae(self) -> &'static str {
        match self {
            Self::Wan22Ti2v5B => DEFAULT_WAN22_VAE,
            _ => DEFAULT_WAN21_VAE,
        }
    }

    pub fn default_expand_timesteps(self) -> bool {
        matches!(self, Self::Wan22Ti2v5B)
    }
}

/// Maps a ComfyUI / city96 / QuantStack / unsloth Wan transformer key into the canonical
/// diffusers `WanTransformer3DModel` tensor name. Returns `None` for non-Wan keys.
pub fn map_comfy_or_gguf_key(raw: &str) -> Option<String> {
    let k = raw.strip_prefix("model.diffusion_model.").unwrap_or(raw);
    let mapped = match k {
        "patch_embedding.weight" | "patch_embedding.bias" => k.to_owned(),
        "text_embedding.0.weight" => "condition_embedder.text_embedder.linear_1.weight".to_owned(),
        "text_embedding.0.bias" => "condition_embedder.text_embedder.linear_1.bias".to_owned(),
        "text_embedding.2.weight" => "condition_embedder.text_embedder.linear_2.weight".to_owned(),
        "text_embedding.2.bias" => "condition_embedder.text_embedder.linear_2.bias".to_owned(),
        "time_embedding.0.weight" => "condition_embedder.time_embedder.linear_1.weight".to_owned(),
        "time_embedding.0.bias" => "condition_embedder.time_embedder.linear_1.bias".to_owned(),
        "time_embedding.2.weight" => "condition_embedder.time_embedder.linear_2.weight".to_owned(),
        "time_embedding.2.bias" => "condition_embedder.time_embedder.linear_2.bias".to_owned(),
        "time_projection.1.weight" => "condition_embedder.time_proj.weight".to_owned(),
        "time_projection.1.bias" => "condition_embedder.time_proj.bias".to_owned(),
        "head.head.weight" => "proj_out.weight".to_owned(),
        "head.head.bias" => "proj_out.bias".to_owned(),
        "head.modulation" => "scale_shift_table".to_owned(),
        _ if k.starts_with("blocks.") => {
            let rest = k.strip_prefix("blocks.")?;
            let (idx, tail) = rest.split_once('.')?;
            if idx.parse::<usize>().is_err() {
                return None;
            }
            let new_tail = match tail {
                "modulation" => "scale_shift_table",
                "norm3.weight" => "norm2.weight",
                "norm3.bias" => "norm2.bias",
                "self_attn.q.weight" => "attn1.to_q.weight",
                "self_attn.q.bias" => "attn1.to_q.bias",
                "self_attn.k.weight" => "attn1.to_k.weight",
                "self_attn.k.bias" => "attn1.to_k.bias",
                "self_attn.v.weight" => "attn1.to_v.weight",
                "self_attn.v.bias" => "attn1.to_v.bias",
                "self_attn.o.weight" => "attn1.to_out.0.weight",
                "self_attn.o.bias" => "attn1.to_out.0.bias",
                "self_attn.norm_q.weight" => "attn1.norm_q.weight",
                "self_attn.norm_k.weight" => "attn1.norm_k.weight",
                "cross_attn.q.weight" => "attn2.to_q.weight",
                "cross_attn.q.bias" => "attn2.to_q.bias",
                "cross_attn.k.weight" => "attn2.to_k.weight",
                "cross_attn.k.bias" => "attn2.to_k.bias",
                "cross_attn.v.weight" => "attn2.to_v.weight",
                "cross_attn.v.bias" => "attn2.to_v.bias",
                "cross_attn.o.weight" => "attn2.to_out.0.weight",
                "cross_attn.o.bias" => "attn2.to_out.0.bias",
                "cross_attn.norm_q.weight" => "attn2.norm_q.weight",
                "cross_attn.norm_k.weight" => "attn2.norm_k.weight",
                "ffn.0.weight" => "ffn.net.0.proj.weight",
                "ffn.0.bias" => "ffn.net.0.proj.bias",
                "ffn.2.weight" => "ffn.net.2.weight",
                "ffn.2.bias" => "ffn.net.2.bias",
                // Already in diffusers canonical layout?
                "scale_shift_table"
                | "norm2.weight"
                | "norm2.bias"
                | "attn1.to_q.weight"
                | "attn1.to_q.bias"
                | "attn1.to_k.weight"
                | "attn1.to_k.bias"
                | "attn1.to_v.weight"
                | "attn1.to_v.bias"
                | "attn1.to_out.0.weight"
                | "attn1.to_out.0.bias"
                | "attn1.norm_q.weight"
                | "attn1.norm_k.weight"
                | "attn2.to_q.weight"
                | "attn2.to_q.bias"
                | "attn2.to_k.weight"
                | "attn2.to_k.bias"
                | "attn2.to_v.weight"
                | "attn2.to_v.bias"
                | "attn2.to_out.0.weight"
                | "attn2.to_out.0.bias"
                | "attn2.norm_q.weight"
                | "attn2.norm_k.weight"
                | "ffn.net.0.proj.weight"
                | "ffn.net.0.proj.bias"
                | "ffn.net.2.weight"
                | "ffn.net.2.bias" => tail,
                _ => return None,
            };
            format!("blocks.{idx}.{new_tail}")
        }
        // Diffusers canonical top-level names accepted directly.
        "condition_embedder.text_embedder.linear_1.weight"
        | "condition_embedder.text_embedder.linear_1.bias"
        | "condition_embedder.text_embedder.linear_2.weight"
        | "condition_embedder.text_embedder.linear_2.bias"
        | "condition_embedder.time_embedder.linear_1.weight"
        | "condition_embedder.time_embedder.linear_1.bias"
        | "condition_embedder.time_embedder.linear_2.weight"
        | "condition_embedder.time_embedder.linear_2.bias"
        | "condition_embedder.time_proj.weight"
        | "condition_embedder.time_proj.bias"
        | "proj_out.weight"
        | "proj_out.bias"
        | "scale_shift_table" => k.to_owned(),
        _ => return None,
    };
    Some(mapped)
}

/// Detects the Wan model family and infers its exact `WanTransformerConfig` purely from
/// canonical tensor names and shapes (never file names).
pub fn detect_wan_family(
    shapes: &BTreeMap<String, Vec<usize>>,
) -> Result<(WanModelFamily, WanTransformerConfig), String> {
    let sample = || {
        let mut s: Vec<&str> = shapes.keys().map(String::as_str).take(8).collect();
        s.sort_unstable();
        s.join(", ")
    };

    let patch_sh = shapes
        .get("patch_embedding.weight")
        .ok_or_else(|| {
            format!(
                "unrecognized video checkpoint (missing patch_embedding.weight); found keys: {}",
                sample()
            )
        })?;
    if patch_sh.len() != 5 {
        return Err(format!(
            "patch_embedding.weight expected 5D shape [dim, in_ch, pt, ph, pw], got {patch_sh:?}"
        ));
    }
    let dim = patch_sh[0];
    let in_channels = patch_sh[1];
    let patch_size = [patch_sh[2], patch_sh[3], patch_sh[4]];

    let proj_sh = shapes
        .get("proj_out.weight")
        .ok_or_else(|| format!("unrecognized video checkpoint (missing proj_out.weight); found: {}", sample()))?;
    let pv = patch_size[0] * patch_size[1] * patch_size[2];
    if proj_sh.len() != 2 || !proj_sh[0].is_multiple_of(pv) {
        return Err(format!("invalid proj_out.weight shape {proj_sh:?} for patch volume {pv}"));
    }
    let out_channels = proj_sh[0] / pv;

    let ffn_sh = shapes
        .get("blocks.0.ffn.net.0.proj.weight")
        .ok_or_else(|| format!("unrecognized video checkpoint (missing blocks.0.ffn.net.0.proj.weight); found: {}", sample()))?;
    let ffn_dim = ffn_sh[0];

    let text_sh = shapes
        .get("condition_embedder.text_embedder.linear_1.weight")
        .ok_or_else(|| format!("missing text_embedder.linear_1.weight; found: {}", sample()))?;
    let text_dim = text_sh[1];

    let time_sh = shapes
        .get("condition_embedder.time_embedder.linear_1.weight")
        .ok_or_else(|| format!("missing time_embedder.linear_1.weight; found: {}", sample()))?;
    let freq_dim = time_sh[1];

    let mut num_layers = 0usize;
    while shapes.contains_key(&format!("blocks.{num_layers}.attn1.to_q.weight")) {
        num_layers += 1;
    }
    if num_layers == 0 {
        return Err(format!("unrecognized video checkpoint (0 blocks found); sample keys: {}", sample()));
    }

    let (family, num_heads, head_dim) = match (in_channels, dim, num_layers) {
        (16, 1536, 30) => (WanModelFamily::Wan21_1_3B, 12, 128),
        (16, 5120, 40) => (WanModelFamily::Wan14B, 40, 128),
        (48, 3072, 30) => (WanModelFamily::Wan22Ti2v5B, 24, 128),
        _ => {
            let hd = if dim.is_multiple_of(128) {
                128
            } else if dim.is_multiple_of(24) {
                24
            } else if dim.is_multiple_of(2) {
                dim / 2
            } else {
                dim
            };
            let nh = dim / hd;
            (
                WanModelFamily::Custom {
                    num_layers,
                    num_heads: nh,
                    head_dim: hd,
                    in_channels,
                    ffn_dim,
                    text_dim,
                    freq_dim,
                },
                nh,
                hd,
            )
        }
    };

    let cfg = WanTransformerConfig {
        patch_size,
        num_attention_heads: num_heads,
        attention_head_dim: head_dim,
        in_channels,
        out_channels,
        text_dim,
        freq_dim,
        ffn_dim,
        num_layers,
        cross_attn_norm: shapes.contains_key("blocks.0.norm2.weight"),
        eps: 1e-6,
        rope_max_seq_len: 1024,
    };
    Ok((family, cfg))
}

/// Validates and maps every tensor of a single safetensors file (ComfyUI / diffusers) into canonical names.
/// Rejects unknown keys strictly (names what was found).
pub fn load_single_safetensors_canonical(
    path: &Path,
) -> Result<(WanModelFamily, WanTransformerConfig, BTreeMap<String, (Vec<usize>, Vec<f32>)>), String> {
    let tensors = fllm_checkpoint::safetensors::read_file(path)?;
    let mut shapes = BTreeMap::new();
    let mut data = BTreeMap::new();
    let mut unknown = Vec::new();

    for t in tensors {
        if let Some(canon) = map_comfy_or_gguf_key(&t.name) {
            let sh: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            let vals = tensor_to_f32(&t)?;
            shapes.insert(canon.clone(), sh.clone());
            data.insert(canon, (sh, vals));
        } else {
            unknown.push(t.name);
        }
    }
    if !unknown.is_empty() {
        unknown.sort();
        return Err(format!(
            "wan single-file safetensors '{}': {} unknown tensor(s): {}",
            path.display(),
            unknown.len(),
            unknown.iter().take(8).cloned().collect::<Vec<_>>().join(", ")
        ));
    }
    let (family, cfg) = detect_wan_family(&shapes)?;
    Ok((family, cfg, data))
}

/// Opens a GGUF file (`city96`, `QuantStack`, `unsloth` layout), validates and maps all tensor names
/// into canonical diffusers names, and preserves quantized tensors in their native GGML block format.
pub fn inspect_gguf_canonical(
    path: &Path,
) -> Result<(WanModelFamily, WanTransformerConfig, BTreeMap<String, (Vec<usize>, WeightMatrix)>), String> {
    let mapped = fllm_gguf_probe::MappedGguf::open(path)?;
    let idx = mapped.index();
    let mut shapes = BTreeMap::new();
    let mut unknown = Vec::new();
    let mut mats = BTreeMap::new();

    for t in &idx.tensors {
        let Some(canon) = map_comfy_or_gguf_key(&t.name) else {
            unknown.push(t.name.clone());
            continue;
        };
        // GGUF stores dims reversed (innermost first); reverse to PyTorch [out, in, ...] order.
        let mut sh: Vec<usize> = t.dims.iter().rev().map(|&d| d as usize).collect();
        if sh.is_empty() {
            sh.push(1);
        }
        let qtype = crate::backend::QuantType::from_gguf_type_id(t.type_id);
        let raw_bytes = mapped.tensor_bytes(t)?.to_vec();
        let rows = if sh.len() >= 2 { sh[0] } else { 1 };
        let cols: usize = if sh.len() >= 2 { sh[1..].iter().product() } else { sh[0] };
        let wm = WeightMatrix::from_raw_quant(&canon, qtype, raw_bytes, rows, cols)?;
        shapes.insert(canon.clone(), sh.clone());
        mats.insert(canon, (sh, wm));
    }
    if !unknown.is_empty() {
        unknown.sort();
        return Err(format!(
            "wan GGUF '{}': {} unknown tensor(s): {}",
            path.display(),
            unknown.len(),
            unknown.iter().take(8).cloned().collect::<Vec<_>>().join(", ")
        ));
    }
    let (family, cfg) = detect_wan_family(&shapes)?;
    Ok((family, cfg, mats))
}
