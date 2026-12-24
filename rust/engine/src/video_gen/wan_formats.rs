//! Single-file Wan checkpoint detection and key remapping (ComfyUI safetensors & GGUF:
//! `city96`, `QuantStack`, `unsloth` layouts).
//!
//! Family detection inspects **tensor names and shapes only** — never the file name.
//! GGUF quantized matrices stay in their native GGML block format (`Q4_K`, `Q5_K`, `Q6_K`,
//! `Q8_0`, `F16`, `BF16`, ...) without converting to FP32 first.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::image_gen::formats::UnifiedTensorStore;
use crate::image_gen::WeightQuant;
use crate::video_gen::wan_transformer::{WanTransformer, WanTransformerConfig};

/// Share of the noise schedule at which Wan2.2 A14B changes to its second transformer (`boundary_ratio` of its `model_index.json`).
pub const A14B_BOUNDARY_RATIO: f64 = 0.875;

/// The repository whose UMT5-XXL goes with a single transformer file: every Wan model has the same one, here in 16 bit instead of 32.
const TEXT_ENCODER_REPO: (&str, &str) = ("Wan-AI", "Wan2.2-TI2V-5B-Diffusers");

/// Fetches tokenizer, VAE and scheduler for a single transformer file and returns their folder.
pub fn fetch_companions(family: WanModelFamily) -> Result<PathBuf, String> {
    let files = [
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/special_tokens_map.json",
        "scheduler/scheduler_config.json",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
    ];
    crate::hub::resolve_hf_subdir_files("Wan-AI", family.companion_repo(), "", &files, None, false).map(|(dir, _)| dir)
}

/// Fetches the text encoder for a single transformer file and returns its folder.
pub fn fetch_text_encoder() -> Result<PathBuf, String> {
    let (owner, repo) = TEXT_ENCODER_REPO;
    let get = |files: &[&str]| crate::hub::resolve_hf_subdir_files(owner, repo, "text_encoder", files, None, false).map(|(dir, _)| dir);
    let dir = get(&["config.json", "model.safetensors.index.json"])?;
    let index = crate::image_gen::loader::read_json(&dir.join("model.safetensors.index.json"))?;
    let shards: BTreeSet<&str> = index["weight_map"].as_object().into_iter().flatten().filter_map(|(_, file)| file.as_str()).collect();
    if shards.is_empty() {
        return Err(format!("{owner}/{repo}: the index of the text encoder names no file"));
    }
    get(&shards.into_iter().collect::<Vec<_>>())
}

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

    fn companion_repo(self) -> &'static str {
        match self {
            Self::Wan22Ti2v5B => "Wan2.2-TI2V-5B-Diffusers",
            _ => "Wan2.1-T2V-1.3B-Diffusers",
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

/// Inspects a single-file Wan checkpoint (ComfyUI safetensors or GGUF `city96`/`QuantStack`/`unsloth`),
/// strictly rejecting unknown tensors and detecting family/config from **tensor names and shapes only**.
pub fn inspect_wan_file(
    path: &Path,
) -> Result<(WanModelFamily, WanTransformerConfig, BTreeMap<String, String>, UnifiedTensorStore), String> {
    let store = UnifiedTensorStore::open_file(path, "wan_transformer")?;
    let mut shapes = BTreeMap::new();
    let mut key_map = BTreeMap::new();
    let mut unknown = Vec::new();

    for (raw, sh) in store.tensor_shapes() {
        if let Some(canon) = map_comfy_or_gguf_key(&raw) {
            shapes.insert(canon.clone(), sh);
            key_map.insert(canon, raw);
        } else {
            unknown.push(raw);
        }
    }
    if !unknown.is_empty() {
        unknown.sort();
        return Err(format!(
            "wan single-file checkpoint '{}': {} unknown tensor(s): {}",
            path.display(),
            unknown.len(),
            unknown.iter().take(8).cloned().collect::<Vec<_>>().join(", ")
        ));
    }
    let (family, cfg) = detect_wan_family(&shapes)?;
    Ok((family, cfg, key_map, store))
}

/// Loads a `WanTransformer` from a single safetensors (ComfyUI) or GGUF (`city96`, `QuantStack`, `unsloth`) file.
/// Preserves native GGML quantized weights without converting to FP32 first, detects family purely from tensor
/// names and shapes (never file name), and fails strictly on any unknown or missing tensor.
pub fn load_wan_transformer_file(
    path: &Path,
    quant: WeightQuant,
    prefix: &str,
) -> Result<(WanModelFamily, WanTransformer), String> {
    let (family, cfg, key_map, mut store) = inspect_wan_file(path)?;
    let model = WanTransformer::from_unified_store_mapped(&mut store, &key_map, cfg, quant, prefix)?;
    store.finish_strict()?;
    Ok((family, model))
}
