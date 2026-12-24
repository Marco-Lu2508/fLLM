//! Pure-Rust image generation pipeline registry and execution cache.
//!
//! Each supported diffusion family lives in its own module implementing [`ImagePipeline`].
//! There is no synthetic/formula fallback: if no model is provided, a path does not exist,
//! tensors are missing or unexpected, or a pipeline class is not implemented, an explicit
//! error is returned.

pub mod clip_encoder;
pub mod flux;
pub mod flux2;
pub mod sdxl;
pub mod unet;
pub mod formats;
pub mod loader;
pub mod lora;
pub mod ops;
pub(crate) mod prompt_cache;
pub mod scheduler;
pub(crate) mod step_cache;
pub mod t5_encoder;
pub mod text_encoder;
pub mod tokenizer;
pub mod vae;
pub mod worker;
pub mod z_image;

#[cfg(test)]
mod formats_tests;
#[cfg(test)]
mod flux2_tests;
#[cfg(test)]
mod sdxl_tests;

use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use step_cache::check_threshold as check_step_cache;

use crate::backend::Backend;
use crate::devices::AcceleratorBackend;

/// Weight storage precision for linear projections in the diffusion transformer and text encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WeightQuant {
    F32,
    #[default]
    BF16,
    Q8_0,
    Q4K,
}

impl WeightQuant {
    /// Parses an explicit weight mode (`f32`, `bf16`, `q8_0`, `q4_k`).
    /// Returns `Ok(None)` for omitted, empty, or `"auto"` so the loader picks from free memory.
    pub fn parse_requested(raw: Option<&str>) -> Result<Option<Self>, String> {
        let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(None);
        };
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(None),
            "f32" | "fp32" | "none" => Ok(Some(Self::F32)),
            "bf16" | "bfloat16" => Ok(Some(Self::BF16)),
            "q8_0" | "q8" => Ok(Some(Self::Q8_0)),
            "q4_k" | "q4k" | "q4_k_m" => Ok(Some(Self::Q4K)),
            other => Err(format!(
                "unsupported image weight quantization '{other}'; expected auto, f32, bf16, q8_0, or q4_k"
            )),
        }
    }

    pub fn parse(raw: Option<&str>) -> Result<Self, String> {
        Ok(Self::parse_requested(raw)?.unwrap_or(Self::BF16))
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::BF16 => "bf16",
            Self::Q8_0 => "q8_0",
            Self::Q4K => "q4_k",
        }
    }

    /// Approximate bytes per 2D matrix element (fallback when no `Backend` is provided).
    pub fn bytes_per_matrix_elem(self) -> f64 {
        match self {
            Self::F32 => 4.0,
            Self::BF16 => 2.0,
            Self::Q8_0 => 34.0 / 32.0,
            Self::Q4K => 144.0 / 256.0,
        }
    }

    /// Actual `QuantType` produced by `WeightMatrix::from_f32` for a matrix with `cols` columns.
    pub fn effective_quant_type(self, cols: usize) -> crate::backend::QuantType {
        use crate::backend::QuantType;
        match self {
            Self::F32 => QuantType::F32,
            Self::BF16 => QuantType::BF16,
            Self::Q8_0 if cols.is_multiple_of(32) => QuantType::Q8_0,
            Self::Q4K if cols.is_multiple_of(256) => QuantType::Q4_K,
            Self::Q8_0 | Self::Q4K => QuantType::F32,
        }
    }
}

/// Memory estimate and offload/tiling decision computed from safetensors headers and model configs
/// before loading weights.
#[derive(Debug, Clone, Copy)]
pub struct MemoryPlan {
    pub quant: WeightQuant,
    pub text_encoder_bytes: u64,
    pub text_encoder_2_bytes: u64,
    pub transformer_bytes: u64,
    pub vae_bytes: u64,
    pub text_encoder_act_bytes: u64,
    pub text_encoder_2_act_bytes: u64,
    pub transformer_act_bytes: u64,
    pub vae_act_bytes: u64,
    /// Peak activation/scratch bytes across stages for the planned `(width, height, max_seq)`.
    pub activation_bytes: u64,
    pub total_host_bytes: u64,
    pub peak_device_bytes: u64,
    /// True when the device cannot hold all components + activations simultaneously, so stages
    /// release each other sequentially (`transformer` released before `text_encoder` and `vae`).
    pub offload_text_encoder: bool,
    /// With `offload_text_encoder`: the transformer and the VAE stay on the device all the same, because the text encoder fits beside them when it
    /// passes through layer by layer.
    pub keep_image_model: bool,
    /// Planner-selected latent-space tile size for VAE decode (`None` = untiled / default threshold).
    pub vae_tile_size: Option<usize>,
    pub planned_width: u32,
    pub planned_height: u32,
    pub planned_max_seq: usize,
}

impl MemoryPlan {
    /// Peak of an offloaded model whose stages release each other.
    fn stage_peak(&self) -> u64 {
        self.text_encoder_bytes
            .saturating_add(self.text_encoder_act_bytes)
            .max(self.text_encoder_2_bytes.saturating_add(self.text_encoder_2_act_bytes))
            .max(self.transformer_bytes.saturating_add(self.transformer_act_bytes))
            .max(self.vae_bytes.saturating_add(self.vae_act_bytes))
    }

    /// Decides whether an offloaded model keeps its transformer and VAE on the device. Neither the picture nor the size of the VAE tiles depends on it,
    /// it only saves uploading them again for every picture.
    fn keep_if_it_fits(mut self, budget: Option<u64>) -> Self {
        // An encoder of several GB is in memory one layer at a time: the largest piece is its embedding table (Qwen3-4B: a tenth, T5-XXL: a thirtieth).
        // The first encoder of FLUX (CLIP) and small models are taken as a whole.
        let passing = |bytes: u64| if bytes < 1 << 30 { bytes } else { bytes / 8 };
        let beside = (passing(self.text_encoder_bytes).saturating_add(self.text_encoder_act_bytes))
            .max(passing(self.text_encoder_2_bytes).saturating_add(self.text_encoder_2_act_bytes))
            .max(self.transformer_act_bytes)
            .max(self.vae_act_bytes);
        let peak = self.transformer_bytes.saturating_add(self.vae_bytes).saturating_add(beside);
        self.keep_image_model = self.offload_text_encoder && budget.is_some_and(|b| peak <= b);
        if self.keep_image_model {
            self.peak_device_bytes = peak.max(self.peak_device_bytes);
        }
        self
    }

    /// The plan of a single-file model for another picture size and VAE tile; weights, quantization and offload mode stay.
    fn for_file_size(self, width: u32, height: u32, tile: Option<usize>) -> Self {
        let edge = |pixels: u32| vae::AutoencoderKl::tile_edge(pixels as usize / 8, tile) as u64 * 8;
        let vae_act = if width > 0 && height > 0 {
            (3u64 * 256 + 128).saturating_mul(edge(height).max(1)).saturating_mul(edge(width).max(1)).saturating_mul(4)
        } else {
            0
        };
        let peak = if self.offload_text_encoder {
            self.transformer_bytes.max(self.text_encoder_bytes).max(self.vae_bytes.saturating_add(vae_act))
        } else {
            self.total_host_bytes.saturating_add(vae_act)
        };
        Self {
            vae_act_bytes: vae_act,
            activation_bytes: vae_act,
            peak_device_bytes: peak,
            vae_tile_size: tile,
            planned_width: width,
            planned_height: height,
            ..self
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct StageActivations {
    text_encoder: u64,
    text_encoder_2: u64,
    transformer: u64,
    vae: u64,
}

impl StageActivations {
    fn peak(self) -> u64 {
        self.text_encoder
            .max(self.text_encoder_2)
            .max(self.transformer)
            .max(self.vae)
    }
}

/// The folder of the network that removes the noise.
fn denoiser_dir(dir: &Path) -> PathBuf {
    let unet = dir.join("unet");
    if unet.is_dir() {
        unet
    } else {
        dir.join("transformer")
    }
}

fn component_estimated_bytes_with_backend(
    dir: &Path,
    quant: WeightQuant,
    quantizable: bool,
    backend: Option<&dyn Backend>,
) -> u64 {
    let Ok(shapes) = loader::component_tensor_shapes(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for (name, shape) in shapes {
        if shape.len() == 2 {
            let (rows, cols) = (shape[0], shape[1]);
            let qt = if quantizable {
                quant.effective_quant_type(cols)
            } else {
                crate::backend::QuantType::F32
            };
            total = total.saturating_add(formats::matrix_device_bytes(backend, &name, qt, rows, cols));
        } else {
            let elems = shape
                .iter()
                .fold(1u64, |acc, &d| acc.saturating_mul(d as u64));
            total = total.saturating_add(elems.saturating_mul(4));
        }
    }
    total
}

#[derive(Debug, Clone, Copy)]
enum TextEncoderActKind {
    Clip,
    T5,
    Qwen3,
}

#[derive(Debug, Clone, Copy)]
struct TextEncoderActConfig {
    kind: TextEncoderActKind,
    hidden: u64,
    inter: u64,
    q_dim: u64,
    kv_dim: u64,
    max_position_embeddings: Option<u64>,
}

fn estimate_text_encoder_act_bytes_from_cfg(
    cfg: TextEncoderActConfig,
    max_seq: usize,
    quant: WeightQuant,
) -> u64 {
    let seq = match (cfg.kind, cfg.max_position_embeddings) {
        (TextEncoderActKind::Clip, Some(mp)) => (max_seq as u64).min(mp),
        _ => max_seq as u64,
    };
    let half_range = u64::from(!matches!(quant, WeightQuant::F32 | WeightQuant::BF16))
        .saturating_mul(cfg.hidden.max(cfg.inter));
    let elems_per_tok = match cfg.kind {
        TextEncoderActKind::Clip => {
            // h + clip_norm + clip_proj (3*hidden) + q/k/v/attn (4*q_dim) + mlp/act (2*inter)
            cfg.hidden
                .saturating_mul(3)
                .saturating_add(cfg.q_dim.saturating_mul(4))
                .saturating_add(cfg.inter.saturating_mul(2))
                .saturating_add(half_range)
        }
        TextEncoderActKind::T5 => {
            // h + t5_norm + t5_proj (3*hidden) + q/k/v/attn (4*q_dim) + wi0/wi1/inter (3*inter)
            cfg.hidden
                .saturating_mul(3)
                .saturating_add(cfg.q_dim.saturating_mul(4))
                .saturating_add(cfg.inter.saturating_mul(3))
                .saturating_add(half_range)
        }
        TextEncoderActKind::Qwen3 => {
            // Qwen3: h + te_norm + te_proj (3*hidden) + q/attn/qn (3*q_dim) + k/v/kn (3*kv_dim)
            // + gate/up/inter (3*inter) + optional half_range.x
            cfg.hidden
                .saturating_mul(3)
                .saturating_add(cfg.q_dim.saturating_mul(3))
                .saturating_add(cfg.kv_dim.saturating_mul(3))
                .saturating_add(cfg.inter.saturating_mul(3))
                .saturating_add(half_range)
        }
    };
    seq.saturating_mul(elems_per_tok).saturating_mul(4)
}

fn estimate_text_encoder_act_bytes(dir: &Path, max_seq: usize, quant: WeightQuant) -> u64 {
    let Ok(cfg) = loader::read_json(&dir.join("config.json")) else {
        return 0;
    };
    let hidden = cfg
        .get("hidden_size")
        .or_else(|| cfg.get("d_model"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let inter = cfg
        .get("intermediate_size")
        .or_else(|| cfg.get("d_ff"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(hidden.saturating_mul(4));
    let head_dim = cfg
        .get("head_dim")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or_else(|| {
            let nh = cfg
                .get("num_attention_heads")
                .or_else(|| cfg.get("num_heads"))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(1)
                .max(1);
            hidden / nh
        });
    let q_dim = cfg
        .get("num_attention_heads")
        .or_else(|| cfg.get("num_heads"))
        .and_then(serde_json::Value::as_u64)
        .map_or(hidden, |nh| nh.saturating_mul(head_dim));
    let kv_dim = cfg
        .get("num_key_value_heads")
        .and_then(serde_json::Value::as_u64)
        .map_or(q_dim, |nkv| nkv.saturating_mul(head_dim));
    let kind = match cfg.get("model_type").and_then(serde_json::Value::as_str) {
        Some("clip_text_model") => TextEncoderActKind::Clip,
        Some("t5") => TextEncoderActKind::T5,
        _ => TextEncoderActKind::Qwen3,
    };
    let max_position_embeddings = cfg
        .get("max_position_embeddings")
        .and_then(serde_json::Value::as_u64);
    estimate_text_encoder_act_bytes_from_cfg(
        TextEncoderActConfig {
            kind,
            hidden,
            inter,
            q_dim,
            kv_dim,
            max_position_embeddings,
        },
        max_seq,
        quant,
    )
}

#[derive(Debug, Clone, Copy)]
enum TransformerActConfig {
    ZImage { dim: u64, ffn_h: u64, patch: u64 },
    Flux { inner_dim: u64, ffn_h: u64 },
}

fn estimate_transformer_act_bytes_from_cfg(
    cfg: TransformerActConfig,
    h_lat: u64,
    w_lat: u64,
    max_seq: usize,
    quant: WeightQuant,
) -> u64 {
    let ceil32 = |n: u64| n.div_ceil(32).saturating_mul(32);
    let use_half = !matches!(quant, WeightQuant::F32 | WeightQuant::BF16);
    match cfg {
        TransformerActConfig::ZImage { dim, ffn_h, patch } => {
            let p = patch.max(1);
            let x_len = ceil32((h_lat / p).saturating_mul(w_lat / p));
            let cap_len = ceil32(max_seq as u64);
            let u_len = x_len.saturating_add(cap_len);
            // Live FP32 buffers in ZImageBlock::forward_dev:
            // cap_dev + tr_x + tr_x_final + 10*u_len (unified, norm, h, q, k, v, attn, out, qn, kn)
            // + 3*u_len*ffn_h (g1, g3, gated) + optional half_range.x
            let d_elems = cap_len
                .saturating_add(x_len.saturating_mul(2))
                .saturating_add(u_len.saturating_mul(10))
                .saturating_mul(dim);
            let half_elems = if use_half {
                u_len.saturating_mul(ffn_h.max(dim))
            } else {
                0
            };
            let f_elems = u_len
                .saturating_mul(ffn_h.saturating_mul(3))
                .saturating_add(half_elems);
            d_elems.saturating_add(f_elems).saturating_mul(4)
        }
        TransformerActConfig::Flux { inner_dim, ffn_h } => {
            let img_len = (h_lat / 2).saturating_mul(w_lat / 2);
            let txt_len = max_seq as u64;
            let u_len = img_len.saturating_add(txt_len);
            let d_elems = u_len.saturating_mul(inner_dim).saturating_mul(10);
            let half_elems = if use_half {
                u_len.saturating_mul(ffn_h.max(inner_dim))
            } else {
                0
            };
            let f_elems = u_len
                .saturating_mul(ffn_h)
                .saturating_mul(3)
                .saturating_add(half_elems);
            d_elems.saturating_add(f_elems).saturating_mul(4)
        }
    }
}

fn infer_transformer_act_cfg_from_shapes(
    family: formats::ImageFamily,
    shapes: &[(String, Vec<usize>)],
) -> TransformerActConfig {
    fn bare(name: &str) -> &str {
        name.strip_prefix("model.diffusion_model.")
            .or_else(|| name.strip_prefix("diffusion_model."))
            .unwrap_or(name)
    }
    let find_2d = |pred: &dyn Fn(&str) -> bool| -> Option<(u64, u64)> {
        shapes.iter().find_map(|(name, s)| {
            if s.len() == 2 && pred(bare(name)) {
                Some((s[0] as u64, s[1] as u64))
            } else {
                None
            }
        })
    };
    match family {
        // (has an estimate of its own, `sdxl_working_bytes`)
        formats::ImageFamily::Sdxl => TransformerActConfig::Flux { inner_dim: 0, ffn_h: 0 },
        formats::ImageFamily::ZImage => {
            let dim = find_2d(&|k| {
                k == "x_embedder.weight" || (k.starts_with("all_x_embedder.") && k.ends_with(".weight"))
            })
            .map(|(rows, _)| rows)
            .unwrap_or(3840);
            let ffn_h = find_2d(&|k| k.ends_with("feed_forward.w1.weight"))
                .map(|(rows, _)| rows)
                .unwrap_or_else(|| (dim.saturating_mul(8) / 3).div_ceil(256).saturating_mul(256));
            TransformerActConfig::ZImage { dim, ffn_h, patch: 2 }
        }
        formats::ImageFamily::FluxDev | formats::ImageFamily::FluxSchnell => {
            let inner_dim = find_2d(&|k| k == "img_in.weight" || k == "x_embedder.weight")
                .map(|(rows, _)| rows)
                .unwrap_or(3072);
            let ffn_h = find_2d(&|k| {
                k.ends_with("img_mlp.0.weight") || k.ends_with("ff.net.0.proj.weight")
            })
            .map(|(rows, _)| rows)
            .unwrap_or_else(|| inner_dim.saturating_mul(4));
            TransformerActConfig::Flux { inner_dim, ffn_h }
        }
        formats::ImageFamily::Flux2Klein | formats::ImageFamily::Flux2KleinBase => {
            let inner_dim = find_2d(&|k| k == "img_in.weight" || k == "x_embedder.weight")
                .map(|(rows, _)| rows)
                .unwrap_or(3072);
            let ffn_h = find_2d(&|k| {
                k.ends_with("img_mlp.0.weight") || k.ends_with("ff.linear_in.weight")
            })
            .map(|(rows, _)| rows / 2)
            .unwrap_or_else(|| inner_dim.saturating_mul(3));
            TransformerActConfig::Flux { inner_dim, ffn_h }
        }
    }
}

/// Every CLIP text encoder takes this many tokens.
const CLIP_TOKENS: usize = 77;

fn estimate_transformer_act_bytes(
    dir: &Path,
    h_lat: u64,
    w_lat: u64,
    max_seq: usize,
    quant: WeightQuant,
) -> u64 {
    let Ok(cfg) = loader::read_json(&dir.join("config.json")) else {
        return 0;
    };
    if cfg.get("block_out_channels").is_some() {
        return unet::UnetConfig::from_json(&cfg).map_or(0, |c| c.working_values(h_lat as usize, w_lat as usize, CLIP_TOKENS) * 4);
    }
    if let Some(dim) = cfg.get("dim").and_then(serde_json::Value::as_u64) {
        let patch = cfg
            .get("all_patch_size")
            .and_then(serde_json::Value::as_array)
            .and_then(|a| a.first())
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(2)
            .max(1);
        let ffn_h = loader::component_tensor_shapes(dir)
            .ok()
            .and_then(|shapes| {
                shapes
                    .into_iter()
                    .find(|(n, s)| n.ends_with("feed_forward.w1.weight") && s.len() == 2)
                    .map(|(_, s)| s[0] as u64)
            })
            .unwrap_or_else(|| (dim.saturating_mul(8) / 3).div_ceil(256).saturating_mul(256));
        return estimate_transformer_act_bytes_from_cfg(
            TransformerActConfig::ZImage { dim, ffn_h, patch },
            h_lat,
            w_lat,
            max_seq,
            quant,
        );
    }
    if cfg.get("num_single_layers").is_some() {
        let heads = cfg
            .get("num_attention_heads")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let head_dim = cfg
            .get("attention_head_dim")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let inner_dim = heads.saturating_mul(head_dim);
        let ffn_h = inner_dim.saturating_mul(4);
        return estimate_transformer_act_bytes_from_cfg(
            TransformerActConfig::Flux { inner_dim, ffn_h },
            h_lat,
            w_lat,
            max_seq,
            quant,
        );
    }
    0
}

fn estimate_vae_act_bytes_from_cfg(
    channels: &[u64],
    mid_attn: bool,
    width: u32,
    height: u32,
    tile_size: Option<usize>,
) -> (u64, u64, u64) {
    if channels.is_empty() {
        return (0, 0, 0);
    }
    let scale = 1u64 << channels.len().saturating_sub(1);
    let h_lat = (height as u64) / scale;
    let w_lat = (width as u64) / scale;
    let mut cur_h = vae::AutoencoderKl::tile_edge(h_lat as usize, tile_size) as u64;
    let mut cur_w = vae::AutoencoderKl::tile_edge(w_lat as usize, tile_size) as u64;
    let mut prev_c = *channels.last().unwrap();
    let mut peak_elems = 0u64;
    let mut max_im2col_bytes = 0u64;
    const MAX_COL_BYTES: u64 = 128 << 20;
    // Decoder walks block_out_channels in reverse. After each upsampler the next stage's
    // resnets[0] runs at the NEW (upsampled) resolution with the PREVIOUS stage's channel
    // count (`prev_c`) across cur + vae_t1 + vae_t2 plus `c` for out_slot.
    for (i, &c) in channels.iter().rev().enumerate() {
        let hw = cur_h.saturating_mul(cur_w);
        let resnet0_elems = prev_c.saturating_mul(3).saturating_add(c).saturating_mul(hw);
        let resnet_elems = c.saturating_mul(4).saturating_mul(hw);
        let attn_elems = if i == 0 && mid_attn {
            c.saturating_mul(7).saturating_mul(hw)
        } else {
            0
        };
        // Upsampler holds cur (c*hw) + up_buf (4*c*hw) + next (4*c*hw) + idle vae_t2 (prev_c*hw).
        let upsampler_elems = if i + 1 < channels.len() {
            c.saturating_mul(9).saturating_add(prev_c).saturating_mul(hw)
        } else {
            0
        };
        peak_elems = peak_elems
            .max(resnet0_elems)
            .max(resnet_elems)
            .max(attn_elems)
            .max(upsampler_elems);
        let c_in_max = prev_c.max(c);
        let k_dim = c_in_max.saturating_mul(9);
        if hw.saturating_mul(c_in_max).saturating_mul(k_dim) >= 16_384 && k_dim > 0 {
            let max_chunk = (MAX_COL_BYTES / (k_dim.saturating_mul(4)))
                .clamp(256, 32_768)
                .min(hw);
            max_im2col_bytes = max_im2col_bytes.max(k_dim.saturating_mul(max_chunk).saturating_mul(4));
        }
        prev_c = c;
        if i + 1 < channels.len() {
            cur_h = cur_h.saturating_mul(2);
            cur_w = cur_w.saturating_mul(2);
        }
    }
    (
        h_lat,
        w_lat,
        peak_elems.saturating_mul(4).saturating_add(max_im2col_bytes),
    )
}

fn estimate_vae_act_bytes(dir: &Path, width: u32, height: u32, tile_size: Option<usize>) -> (u64, u64, u64) {
    let Ok(cfg) = loader::read_json(&dir.join("config.json")) else {
        return (0, 0, 0);
    };
    let channels: Vec<u64> = cfg
        .get("block_out_channels")
        .and_then(serde_json::Value::as_array)
        .map(|a| a.iter().filter_map(serde_json::Value::as_u64).collect())
        .unwrap_or_default();
    let mid_attn = cfg
        .get("mid_block_add_attention")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    estimate_vae_act_bytes_from_cfg(&channels, mid_attn, width, height, tile_size)
}

/// Estimates per-stage activation bytes for a single-file checkpoint using the transformer config
/// inferred from its header plus the documented default encoder and 4-stage `ae.safetensors` shapes.
fn estimate_file_stage_activations(
    family: formats::ImageFamily,
    shapes: &[(String, Vec<usize>)],
    width: u32,
    height: u32,
    max_seq: usize,
    vae_tile_size: Option<usize>,
    quant: WeightQuant,
) -> StageActivations {
    if width == 0 || height == 0 {
        return StageActivations::default();
    }
    let (h_lat, w_lat, vae_act) =
        estimate_vae_act_bytes_from_cfg(&[128, 256, 512, 512], true, width, height, vae_tile_size);
    let clip = |hidden: u64| {
        let cfg = TextEncoderActConfig {
            kind: TextEncoderActKind::Clip,
            hidden,
            inter: 4 * hidden,
            q_dim: hidden,
            kv_dim: hidden,
            max_position_embeddings: Some(CLIP_TOKENS as u64),
        };
        estimate_text_encoder_act_bytes_from_cfg(cfg, max_seq, quant)
    };
    if family == formats::ImageFamily::Sdxl {
        return StageActivations {
            text_encoder: clip(768),
            text_encoder_2: clip(1280),
            transformer: sdxl_working_bytes(shapes, h_lat, w_lat),
            vae: vae_act,
        };
    }
    let tr_cfg = infer_transformer_act_cfg_from_shapes(family, shapes);
    let tr_act = estimate_transformer_act_bytes_from_cfg(tr_cfg, h_lat, w_lat, max_seq, quant);
    let (te_act, te2_act) = match family {
        formats::ImageFamily::Sdxl => (0, 0),
        formats::ImageFamily::ZImage
        | formats::ImageFamily::Flux2Klein
        | formats::ImageFamily::Flux2KleinBase => (
            // Default Qwen3-4B text encoder (Comfy-Org/z_image_turbo qwen_3_4b.safetensors)
            estimate_text_encoder_act_bytes_from_cfg(
                TextEncoderActConfig {
                    kind: TextEncoderActKind::Qwen3,
                    hidden: 2560,
                    inter: 9728,
                    q_dim: 4096,
                    kv_dim: 1024,
                    max_position_embeddings: None,
                },
                max_seq,
                quant,
            ),
            0,
        ),
        formats::ImageFamily::FluxDev | formats::ImageFamily::FluxSchnell => (
            // Default CLIP-L (comfyanonymous/flux_text_encoders clip_l.safetensors)
            estimate_text_encoder_act_bytes_from_cfg(
                TextEncoderActConfig {
                    kind: TextEncoderActKind::Clip,
                    hidden: 768,
                    inter: 3072,
                    q_dim: 768,
                    kv_dim: 768,
                    max_position_embeddings: Some(77),
                },
                max_seq,
                quant,
            ),
            // Default T5-XXL (comfyanonymous/flux_text_encoders t5xxl_fp16.safetensors)
            estimate_text_encoder_act_bytes_from_cfg(
                TextEncoderActConfig {
                    kind: TextEncoderActKind::T5,
                    hidden: 4096,
                    inter: 10240,
                    q_dim: 4096,
                    kv_dim: 4096,
                    max_position_embeddings: None,
                },
                max_seq,
                quant,
            ),
        ),
    };
    StageActivations {
        text_encoder: te_act,
        text_encoder_2: te2_act,
        transformer: tr_act,
        vae: vae_act,
    }
}

fn sdxl_working_bytes(shapes: &[(String, Vec<usize>)], h_lat: u64, w_lat: u64) -> u64 {
    let by_name: std::collections::HashMap<&str, &Vec<usize>> = shapes.iter().map(|(n, s)| (formats::strip_diffusion_prefix(n), s)).collect();
    unet::UnetConfig::from_ldm_shapes(&|name| by_name.get(name).map(|s| (*s).clone()))
        .map_or(0, |c| c.working_values(h_lat as usize, w_lat as usize, CLIP_TOKENS) * 4)
}

fn apply_stage_activations_to_plan(
    mut p: MemoryPlan,
    acts: StageActivations,
    width: u32,
    height: u32,
    max_seq: usize,
    tile: Option<usize>,
) -> MemoryPlan {
    let act_peak = acts.peak();
    let peak = if p.offload_text_encoder {
        p.text_encoder_bytes
            .saturating_add(acts.text_encoder)
            .max(p.text_encoder_2_bytes.saturating_add(acts.text_encoder_2))
            .max(p.transformer_bytes.saturating_add(acts.transformer))
            .max(p.vae_bytes.saturating_add(acts.vae))
    } else {
        p.total_host_bytes.saturating_add(act_peak)
    };
    p.text_encoder_act_bytes = acts.text_encoder;
    p.text_encoder_2_act_bytes = acts.text_encoder_2;
    p.transformer_act_bytes = acts.transformer;
    p.vae_act_bytes = acts.vae;
    p.activation_bytes = act_peak;
    p.peak_device_bytes = peak;
    p.vae_tile_size = tile;
    p.planned_width = width;
    p.planned_height = height;
    p.planned_max_seq = max_seq;
    p
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_single_file_memory_from_header(
    path: &Path,
    family: formats::ImageFamily,
    shapes: &[(String, Vec<usize>)],
    requested_quant: Option<WeightQuant>,
    dev_free: Option<u64>,
    backend: Option<&dyn Backend>,
    width: u32,
    height: u32,
    max_seq: usize,
) -> MemoryPlan {
    let eff_quant = requested_quant.unwrap_or(WeightQuant::BF16);
    let est_tr = if family == formats::ImageFamily::Sdxl {
        formats::estimate_file_part_bytes(path, eff_quant, backend, false, &|n| !n.starts_with("conditioner.") && !n.starts_with("first_stage_model."))
    } else {
        formats::estimate_file_weight_bytes(path, eff_quant, backend)
    };
    let (est_te, est_te2) = match family {
        // CLIP-L (123 million weights) and OpenCLIP bigG (695 million)
        formats::ImageFamily::Sdxl => {
            let bytes = |elems: f64| (elems * eff_quant.bytes_per_matrix_elem()) as u64;
            (bytes(123e6), bytes(695e6))
        }
        formats::ImageFamily::ZImage
        | formats::ImageFamily::Flux2Klein
        | formats::ImageFamily::Flux2KleinBase => (
            match eff_quant {
                WeightQuant::F32 => 16u64 << 30,
                WeightQuant::BF16 => 8u64 << 30,
                WeightQuant::Q8_0 => 4500u64 << 20,
                WeightQuant::Q4K => 2800u64 << 20,
            },
            0,
        ),
        formats::ImageFamily::FluxDev | formats::ImageFamily::FluxSchnell => (
            // Default CLIP-L (~246 MiB BF16) + T5-XXL
            match eff_quant {
                WeightQuant::F32 => 492u64 << 20,
                WeightQuant::BF16 => 246u64 << 20,
                WeightQuant::Q8_0 => 140u64 << 20,
                WeightQuant::Q4K => 80u64 << 20,
            },
            match eff_quant {
                WeightQuant::F32 => 18508u64 << 20,
                WeightQuant::BF16 => 9754u64 << 20,
                WeightQuant::Q8_0 => 5360u64 << 20,
                WeightQuant::Q4K => 3120u64 << 20,
            },
        ),
    };
    let est_vae = 335u64 << 20;
    let total_host = est_tr
        .saturating_add(est_te)
        .saturating_add(est_te2)
        .saturating_add(est_vae);
    let h_lat = (height as u64) / 8;
    let w_lat = (width as u64) / 8;
    let tile_cands = if width > 0 && height > 0 {
        vae_tile_candidates(h_lat, w_lat)
    } else {
        vec![None]
    };
    let dev_budget = dev_free.map(|df| (df as f64 * 0.90) as u64);
    let base = MemoryPlan {
        quant: eff_quant,
        text_encoder_bytes: est_te,
        text_encoder_2_bytes: est_te2,
        transformer_bytes: est_tr,
        vae_bytes: est_vae,
        text_encoder_act_bytes: 0,
        text_encoder_2_act_bytes: 0,
        transformer_act_bytes: 0,
        vae_act_bytes: 0,
        activation_bytes: 0,
        total_host_bytes: total_host,
        peak_device_bytes: 0,
        offload_text_encoder: false,
        keep_image_model: false,
        vae_tile_size: None,
        planned_width: width,
        planned_height: height,
        planned_max_seq: max_seq,
    };
    let mut plan = base;
    'pick: for offload_text_encoder in [false, true] {
        for &tile in &tile_cands {
            let acts = estimate_file_stage_activations(
                family,
                shapes,
                width,
                height,
                max_seq,
                tile,
                eff_quant,
            );
            plan = apply_stage_activations_to_plan(
                MemoryPlan { offload_text_encoder, ..base },
                acts,
                width,
                height,
                max_seq,
                tile,
            );
            if dev_budget.is_none_or(|db| plan.peak_device_bytes <= db) {
                break 'pick;
            }
        }
    }
    plan.keep_if_it_fits(dev_budget)
}

fn estimate_stage_activations(
    dir: &Path,
    width: u32,
    height: u32,
    max_seq: usize,
    vae_tile_size: Option<usize>,
    quant: WeightQuant,
) -> StageActivations {
    if width == 0 || height == 0 {
        return StageActivations::default();
    }
    let (h_lat, w_lat, vae_act) = estimate_vae_act_bytes(&dir.join("vae"), width, height, vae_tile_size);
    let te_act = estimate_text_encoder_act_bytes(&dir.join("text_encoder"), max_seq, quant);
    let te2_dir = dir.join("text_encoder_2");
    let te2_act = if te2_dir.is_dir() {
        estimate_text_encoder_act_bytes(&te2_dir, max_seq, quant)
    } else {
        0
    };
    let tr_act = estimate_transformer_act_bytes(&denoiser_dir(dir), h_lat, w_lat, max_seq, quant);
    StageActivations {
        text_encoder: te_act,
        text_encoder_2: te2_act,
        transformer: tr_act,
        vae: vae_act,
    }
}

fn vae_tile_candidates(h_lat: u64, w_lat: u64) -> Vec<Option<usize>> {
    let max_dim = h_lat.max(w_lat) as usize;
    let mut cands = vec![None];
    for t in [vae::AutoencoderKl::DEFAULT_TILE_SIZE, 48, 32, 24, 16] {
        if max_dim > t && !cands.contains(&Some(t)) {
            cands.push(Some(t));
        }
    }
    cands
}

/// Returns the next stricter `(offload_text_encoder, vae_tile_size)` plan without changing
/// the weight quantization format.
pub(crate) fn next_stricter_plan(
    current_offload: bool,
    current_tile: Option<usize>,
    h_lat: u64,
    w_lat: u64,
) -> Option<(bool, Option<usize>)> {
    if !current_offload {
        return Some((true, current_tile));
    }
    let eff_tile = current_tile.unwrap_or(vae::AutoencoderKl::DEFAULT_TILE_SIZE);
    let max_dim = h_lat.max(w_lat) as usize;
    for t in [48usize, 32, 24, 16] {
        if t < eff_tile && max_dim > t {
            return Some((true, Some(t)));
        }
    }
    None
}

/// Estimates weight-only memory for a diffusers directory (legacy helper preserved for callers
/// without explicit image dimensions). Prefer [`plan_image_memory`] for runtime planning.
pub fn select_weight_quant(
    dir: &Path,
    requested: Option<WeightQuant>,
    device_free_bytes: Option<u64>,
    host_free_bytes: Option<u64>,
) -> Result<MemoryPlan, String> {
    plan_image_memory(dir, requested, device_free_bytes, host_free_bytes, None, 0, 0, 0)
}

/// Estimates weights (using `backend.device_weight_bytes` when provided so CUDA Marlin dual
/// layouts are accounted for accurately) AND activations for `(width, height, max_sequence_length)`.
///
/// Search order minimizes quality/latency loss:
/// 1. Weight quant: requested, else `BF16` → `Q8_0` → `Q4_K`
/// 2. Offload mode: keep resident (`false`) → sequential stage offload (`true`)
/// 3. VAE decode tiling: untiled (`None`) → `64` → `48` → `32`
///
/// Pass `None` when a memory pool's free size is unknown (e.g. `device_free_bytes = None` on CPU).
/// `Some(0)` is treated as zero free memory and returns an error.
#[allow(clippy::too_many_arguments)]
pub fn plan_image_memory(
    dir: &Path,
    requested: Option<WeightQuant>,
    device_free_bytes: Option<u64>,
    host_free_bytes: Option<u64>,
    backend: Option<&dyn Backend>,
    width: u32,
    height: u32,
    max_sequence_length: usize,
) -> Result<MemoryPlan, String> {
    let plan = |device_share: f64| {
        plan_image_memory_within(dir, requested, device_free_bytes, host_free_bytes, backend, width, height, max_sequence_length, device_share)
    };
    // A tenth of the device stays free. Before a picture is refused, even the last plan that fits with less room is better: the estimates are close, and
    // a device that turns out to be too full reports that as an error as well.
    plan(0.90).or_else(|_| plan(0.97))
}

#[allow(clippy::too_many_arguments)]
fn plan_image_memory_within(
    dir: &Path,
    requested: Option<WeightQuant>,
    device_free_bytes: Option<u64>,
    host_free_bytes: Option<u64>,
    backend: Option<&dyn Backend>,
    width: u32,
    height: u32,
    max_sequence_length: usize,
    device_share: f64,
) -> Result<MemoryPlan, String> {
    if device_free_bytes == Some(0) {
        return Err(format!(
            "image model '{}': device reports 0 bytes free memory",
            dir.display()
        ));
    }
    if host_free_bytes == Some(0) {
        return Err(format!(
            "image model '{}': host reports 0 bytes free memory",
            dir.display()
        ));
    }
    let candidates: Vec<WeightQuant> = match requested {
        Some(q) => vec![q],
        None => vec![WeightQuant::BF16, WeightQuant::Q8_0, WeightQuant::Q4K],
    };
    let host_budget = host_free_bytes.map(|b| (b as f64 * 0.90) as u64);
    let dev_budget = device_free_bytes.map(|b| (b as f64 * device_share) as u64);

    let te2_dir = dir.join("text_encoder_2");
    let has_te2 = te2_dir.is_dir();
    let (h_lat, w_lat, _) = if width > 0 && height > 0 {
        estimate_vae_act_bytes(&dir.join("vae"), width, height, None)
    } else {
        (0, 0, 0)
    };
    let tile_cands = if width > 0 && height > 0 {
        vae_tile_candidates(h_lat, w_lat)
    } else {
        vec![None]
    };

    let mut last_err = String::new();
    for q in candidates {
        let te = component_estimated_bytes_with_backend(&dir.join("text_encoder"), q, true, backend);
        let te2 = if has_te2 {
            component_estimated_bytes_with_backend(&te2_dir, q, true, backend)
        } else {
            0
        };
        let tr = component_estimated_bytes_with_backend(&denoiser_dir(dir), q, true, backend);
        let vae = component_estimated_bytes_with_backend(&dir.join("vae"), q, false, backend);
        let total_host = te
            .saturating_add(te2)
            .saturating_add(tr)
            .saturating_add(vae);
        let host_ok = host_budget.is_none_or(|hb| total_host <= hb);

        for offload_te in [false, true] {
            for &tile in &tile_cands {
                let acts = estimate_stage_activations(dir, width, height, max_sequence_length, tile, q);
                let peak_act = acts.peak();
                let peak_dev = if dev_budget.is_none() {
                    0
                } else if !offload_te {
                    total_host.saturating_add(peak_act)
                } else {
                    // Sequential stage offload releases transformer/vae before text encoders,
                    // text_encoder before text_encoder_2/transformer, and transformer before vae.
                    te.saturating_add(acts.text_encoder)
                        .max(te2.saturating_add(acts.text_encoder_2))
                        .max(tr.saturating_add(acts.transformer))
                        .max(vae.saturating_add(acts.vae))
                };
                let dev_ok = dev_budget.is_none_or(|db| peak_dev <= db);

                if host_ok && dev_ok {
                    return Ok(MemoryPlan {
                        quant: q,
                        text_encoder_bytes: te,
                        text_encoder_2_bytes: te2,
                        transformer_bytes: tr,
                        vae_bytes: vae,
                        text_encoder_act_bytes: acts.text_encoder,
                        text_encoder_2_act_bytes: acts.text_encoder_2,
                        transformer_act_bytes: acts.transformer,
                        vae_act_bytes: acts.vae,
                        activation_bytes: peak_act,
                        total_host_bytes: total_host,
                        peak_device_bytes: peak_dev,
                        offload_text_encoder: offload_te,
                        keep_image_model: false,
                        vae_tile_size: tile,
                        planned_width: width,
                        planned_height: height,
                        planned_max_seq: max_sequence_length,
                    }
                    .keep_if_it_fits(dev_budget));
                }

                let gib = |b: u64| b as f64 / (1024.0 * 1024.0 * 1024.0);
                let te2_part = if has_te2 {
                    format!(", text_encoder_2 {:.2} GiB", gib(te2))
                } else {
                    String::new()
                };
                last_err = match dev_budget {
                    Some(db) if !dev_ok => format!(
                        "image model '{}' with quant={} at {}x{} needs ~{:.2} GiB peak device memory (transformer {:.2} GiB, text_encoder {:.2} GiB{te2_part}, vae {:.2} GiB, activations {:.2} GiB), exceeding device budget {:.2} GiB (free {:.2} GiB)",
                        dir.display(),
                        q.as_str(),
                        width,
                        height,
                        gib(peak_dev),
                        gib(tr),
                        gib(te),
                        gib(vae),
                        gib(peak_act),
                        gib(db),
                        gib(device_free_bytes.unwrap_or(0)),
                    ),
                    _ => format!(
                        "image model '{}' with quant={} needs ~{:.2} GiB host RAM (transformer {:.2} GiB, text_encoder {:.2} GiB{te2_part}, vae {:.2} GiB), exceeding available budget {:.2} GiB (free {:.2} GiB)",
                        dir.display(),
                        q.as_str(),
                        gib(total_host),
                        gib(tr),
                        gib(te),
                        gib(vae),
                        gib(host_budget.unwrap_or(0)),
                        gib(host_free_bytes.unwrap_or(0)),
                    ),
                };
            }
        }
    }
    Err(last_err)
}

/// Returns a random non-deterministic 64-bit seed from the OS CSPRNG.
pub fn random_seed() -> u64 {
    let mut buf = [0u8; 8];
    if getrandom::fill(&mut buf).is_ok() {
        return u64::from_le_bytes(buf);
    }
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    nanos.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ n.wrapping_mul(0xBF58_476D_1CE4_E5B9)
}

/// Wall-clock milliseconds spent in each stage of image generation.
#[derive(Debug, Clone, Default)]
pub struct StageTimings {
    pub tokenize_ms: u64,
    pub text_encoder_ms: u64,
    pub transformer_ms: u64,
    pub vae_ms: u64,
    pub total_ms: u64,
    /// Transformer passes that the step cache answered (not a time, not part of [`Self::to_json`]).
    pub steps_reused: u32,
}

impl StageTimings {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "tokenize_ms": self.tokenize_ms,
            "text_encoder_ms": self.text_encoder_ms,
            "transformer_ms": self.transformer_ms,
            "vae_ms": self.vae_ms,
            "total_ms": self.total_ms,
        })
    }
}

/// Request parameters for pure-Rust image generation.
#[derive(Debug, Clone)]
pub struct ImageRequest {
    pub prompt: String,
    pub negative_prompt: String,
    pub model: Option<String>,
    pub device: Option<String>,
    /// Explicit weight precision, or `None` to auto-select from free device/host memory.
    pub quant: Option<WeightQuant>,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg_scale: f32,
    /// Fixed seed, or `None` to draw a random seed via [`random_seed`].
    pub seed: Option<u64>,
    pub max_sequence_length: usize,
    /// Optional caller-supplied initial latents `(C, H_lat, W_lat)` in NCHW f32 order (used by deterministic tests).
    pub initial_latents: Option<Vec<f32>>,
    /// Optional latent-space tile size for VAE decode (set automatically by the memory planner when needed).
    pub vae_tile_size: Option<usize>,
    /// Optional separate text encoder file/ref (`owner/repo:file`, `hf://...`, or local path).
    pub text_encoder: Option<String>,
    /// Optional separate second text encoder file/ref (T5-XXL for FLUX.1).
    pub text_encoder_2: Option<String>,
    /// Optional separate VAE file/ref (e.g. `ae.safetensors`).
    pub vae: Option<String>,
    /// Per-request LoRA overlays (applied dynamically without mutating base weights).
    pub loras: Vec<lora::LoraSpec>,
    /// First Block Cache threshold (relative L1 distance, above 0 up to 1). `None` computes every step.
    pub step_cache: Option<f32>,
}

impl Default for ImageRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative_prompt: String::new(),
            model: None,
            device: None,
            quant: None,
            width: 1024,
            height: 1024,
            steps: 8,
            cfg_scale: 0.0,
            seed: None,
            max_sequence_length: 512,
            initial_latents: None,
            vae_tile_size: None,
            text_encoder: None,
            text_encoder_2: None,
            vae: None,
            loras: Vec::new(),
            step_cache: None,
        }
    }
}

/// Output produced by a real [`ImagePipeline`] run.
#[derive(Debug, Clone)]
pub struct ImageOutput {
    pub png_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub seed: u64,
    pub family: String,
    pub model_id: String,
    pub weight_source: String,
    pub weight_quant: String,
    pub device_used: String,
    /// Operations that ran on CPU because the selected accelerator backend lacked them.
    pub cpu_fallbacks: Vec<String>,
    /// True when the text encoder was kept off-device or freed before denoising to fit memory.
    pub text_encoder_offloaded: bool,
    pub stage_ms: StageTimings,
    /// Transformer passes answered by the step cache (two passes per step with guidance), 0 without `step_cache`.
    pub steps_reused: u32,
    pub tensors_loaded: usize,
    pub elapsed_ms: u64,
    /// Exact files/sources resolved and used for this image (transformer, encoders, VAE, tokenizers, LoRAs).
    pub files_used: Vec<String>,
    /// Number of LoRA adapter targets applied to the transformer during generation.
    pub lora_applied: usize,
    /// LoRA keys skipped (e.g. text encoder LoRAs or layers absent from this model).
    pub lora_skipped: Vec<String>,
}

/// Common interface for diffusion image generation families.
///
/// New families (FLUX, Qwen-Image, SD3, SDXL, ...) implement this trait in their own module
/// and register their `model_index.json` `_class_name` in [`open_pipeline_dir`].
pub trait ImagePipeline: Send + Sync {
    fn family(&self) -> &str;
    fn source_label(&self) -> &str;
    fn tensors_loaded(&self) -> usize;
    fn lora_family(&self) -> lora::LoraFamily {
        lora::LoraFamily::ZImage
    }
    fn linear_layers(&self) -> Vec<(String, usize, usize)> {
        Vec::new()
    }
    /// Total bytes currently held on the accelerator by this pipeline's persistent `DeviceState`.
    fn device_bytes_held(&self) -> u64 {
        0
    }
    /// [`MemoryPlan::keep_image_model`] of the plan for the next picture.
    fn set_keep_image_model(&self, _keep: bool) {}
    /// Drops any accelerator allocations held by this pipeline (used on error recovery / replan).
    fn release_device_state(&self) {}
    fn generate(
        &self,
        req: &ImageRequest,
        backend: Option<&Arc<dyn Backend>>,
        device_label: &str,
    ) -> Result<ImageOutput, String>;
}

pub(crate) fn is_oom_error(msg: &str) -> bool {
    let low = msg.to_ascii_lowercase();
    low.contains("out of memory")
        || low.contains("cuda_error_out_of_memory")
        || low.contains("hip_error_out_of_memory")
        || low.contains("allocation failed")
        || low.contains("alloc(")
        || low
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|w| w == "oom")
}

/// Explicit error returned when no model is configured/supplied.
pub fn missing_model_error(req_model: Option<&str>) -> String {
    match req_model.map(str::trim).filter(|s| !s.is_empty()) {
        Some(name) => format!(
            "image model '{name}' could not be loaded: no local diffusers directory found and download failed"
        ),
        None => format!(
            "no image model specified; pass `model` as a local diffusers directory path or Hugging Face repo id (supported: {})",
            SUPPORTED_PIPELINE_CLASSES.join(", ")
        ),
    }
}

/// Supported diffusers `_class_name` values.
pub const SUPPORTED_PIPELINE_CLASSES: &[&str] = &[
    "ZImagePipeline",
    "FluxPipeline",
    "Flux2KleinPipeline",
    "StableDiffusionXLPipeline",
];

/// Verified ungated default Hugging Face files used when a single-file transformer is loaded
/// without explicit `text_encoder`, `text_encoder_2`, or `vae` overrides.
pub const DEFAULT_Z_IMAGE_TEXT_ENCODER: &str =
    "Comfy-Org/z_image_turbo:split_files/text_encoders/qwen_3_4b.safetensors";
pub const DEFAULT_Z_IMAGE_VAE: &str =
    "Comfy-Org/z_image_turbo:split_files/vae/ae.safetensors";
pub const DEFAULT_Z_IMAGE_TOKENIZER: (&str, &str, &str) =
    ("Tongyi-MAI", "Z-Image-Turbo", "tokenizer");
pub const DEFAULT_FLUX_CLIP: &str =
    "comfyanonymous/flux_text_encoders:clip_l.safetensors";
pub const DEFAULT_FLUX_T5: &str =
    "comfyanonymous/flux_text_encoders:t5xxl_fp8_e4m3fn_scaled.safetensors";
pub const DEFAULT_FLUX_VAE: &str =
    "Comfy-Org/z_image_turbo:split_files/vae/ae.safetensors";
pub const DEFAULT_FLUX_CLIP_TOKENIZER: (&str, &str, &str) =
    ("openai", "clip-vit-large-patch14", "");
pub const DEFAULT_FLUX_T5_TOKENIZER: (&str, &str, &str) =
    ("unsloth", "FLUX.1-schnell", "tokenizer_2");
/// For a file that has only the UNet of SDXL; a whole checkpoint has its own.
pub const DEFAULT_SDXL_TEXT_ENCODER: &str = "stabilityai/stable-diffusion-xl-base-1.0:text_encoder/model.fp16.safetensors";
pub const DEFAULT_SDXL_TEXT_ENCODER_2: &str = "stabilityai/stable-diffusion-xl-base-1.0:text_encoder_2/model.fp16.safetensors";
pub const DEFAULT_SDXL_VAE: &str = "stabilityai/stable-diffusion-xl-base-1.0:vae/diffusion_pytorch_model.safetensors";
pub const DEFAULT_FLUX2_TEXT_ENCODER: &str =
    "Comfy-Org/z_image_turbo:split_files/text_encoders/qwen_3_4b.safetensors";
pub const DEFAULT_FLUX2_VAE: &str =
    "black-forest-labs/FLUX.2-klein-4B:vae/diffusion_pytorch_model.safetensors";
pub const DEFAULT_FLUX2_TOKENIZER: (&str, &str, &str) =
    ("black-forest-labs", "FLUX.2-klein-4B", "tokenizer");

/// Resolves a model reference (local directory or HF repo id) via [`crate::hub::resolve_diffusers`].
pub fn resolve_model_dir(reference: &str) -> Result<PathBuf, String> {
    let trimmed = reference.trim();
    if trimmed.is_empty() {
        return Err(missing_model_error(None));
    }
    crate::hub::resolve_diffusers(trimmed, None, false)
}

/// Resolved transformer model target: either a diffusers directory or a single `.safetensors`/`.gguf` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedModelTarget {
    Dir(PathBuf),
    File { path: PathBuf, label: String },
}

pub fn resolve_model_target(reference: &str) -> Result<ResolvedModelTarget, String> {
    let trimmed = reference.trim();
    if trimmed.is_empty() {
        return Err(missing_model_error(None));
    }
    let local = Path::new(trimmed);
    if local.is_dir() {
        return Ok(ResolvedModelTarget::Dir(local.to_path_buf()));
    }
    if local.is_file() {
        return Ok(ResolvedModelTarget::File {
            path: local.to_path_buf(),
            label: trimmed.to_owned(),
        });
    }
    if crate::hub::parse_file_reference(trimmed)?.is_some() {
        let (path, label) = crate::hub::resolve_hf_file(trimmed, None, false)?;
        return Ok(ResolvedModelTarget::File { path, label });
    }
    Ok(ResolvedModelTarget::Dir(crate::hub::resolve_diffusers(trimmed, None, false)?))
}

fn unsupported_class_error(class: &str, dir: &Path) -> String {
    format!(
        "unsupported diffusers pipeline class '{class}' in '{}'; supported classes: {}",
        dir.display(),
        SUPPORTED_PIPELINE_CLASSES.join(", ")
    )
}

/// Reads `model_index.json` only and fails when no family of this build can load the directory.
fn check_pipeline_class(dir: &Path) -> Result<(), String> {
    let index = loader::ModelIndex::load(dir)?;
    if SUPPORTED_PIPELINE_CLASSES.contains(&index.class_name.as_str()) {
        Ok(())
    } else {
        Err(unsupported_class_error(&index.class_name, dir))
    }
}

/// Loads an [`ImagePipeline`] from a resolved diffusers directory by dispatching on `model_index.json`'s `_class_name`.
pub fn open_pipeline_dir(dir: &Path, quant: WeightQuant) -> Result<Box<dyn ImagePipeline>, String> {
    open_pipeline_dir_with_plan(dir, quant, false)
}

pub fn open_pipeline_dir_with_plan(
    dir: &Path,
    quant: WeightQuant,
    offload_text_encoder: bool,
) -> Result<Box<dyn ImagePipeline>, String> {
    let index = loader::ModelIndex::load(dir)?;
    match index.class_name.as_str() {
        "ZImagePipeline" => Ok(Box::new(z_image::ZImagePipeline::load_with_offload(
            dir,
            quant,
            offload_text_encoder,
        )?)),
        "FluxPipeline" => Ok(Box::new(flux::FluxPipeline::load_with_offload(
            dir,
            quant,
            offload_text_encoder,
        )?)),
        "Flux2KleinPipeline" => Ok(Box::new(flux2::Flux2Pipeline::load_with_offload(
            dir,
            quant,
            offload_text_encoder,
        )?)),
        "StableDiffusionXLPipeline" => Ok(Box::new(sdxl::SdxlPipeline::load_with_offload(dir, quant, offload_text_encoder)?)),
        other => Err(unsupported_class_error(other, dir)),
    }
}

/// Loads a single-file transformer (`.safetensors`, FP8 / scaled FP8, or `.gguf`) paired with
/// explicit or documented ungated default text encoder(s), VAE, and tokenizer(s).
/// Family is detected strictly from tensor names and shapes, never from filename.
#[allow(clippy::too_many_arguments)]
pub fn open_pipeline_file(
    transformer_path: &Path,
    transformer_label: &str,
    text_encoder_ref: Option<&str>,
    text_encoder_2_ref: Option<&str>,
    vae_ref: Option<&str>,
    quant: WeightQuant,
    offload_text_encoder: bool,
) -> Result<Box<dyn ImagePipeline>, String> {
    let (shapes, _) = formats::peek_file_header(transformer_path)?;
    let (family, _format) = formats::detect_family(&shapes)?;
    let model_id = transformer_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(family.as_str())
        .to_owned();

    match family {
        formats::ImageFamily::ZImage => {
            let te_ref = text_encoder_ref
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(DEFAULT_Z_IMAGE_TEXT_ENCODER);
            let vae_r = vae_ref
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(DEFAULT_Z_IMAGE_VAE);
            let (te_path, te_label) = crate::hub::resolve_hf_file(te_ref, None, false)?;
            let (vae_path, vae_label) = crate::hub::resolve_hf_file(vae_r, None, false)?;
            let (tok_dir, tok_label) = crate::hub::resolve_hf_subdir_files(
                DEFAULT_Z_IMAGE_TOKENIZER.0,
                DEFAULT_Z_IMAGE_TOKENIZER.1,
                DEFAULT_Z_IMAGE_TOKENIZER.2,
                &["tokenizer.json", "tokenizer_config.json"],
                None,
                false,
            )?;
            let tokenizer = tokenizer::DiffusersTokenizer::load_with_options(&tok_dir, true)?;
            let text_encoder = text_encoder::Qwen3TextEncoder::load_single_file(&te_path, quant, None)?;
            let transformer = z_image::ZImageTransformer::load_single_file(transformer_path, quant, None)?;
            let vae = vae::AutoencoderKl::load_single_file(&vae_path, None)?;
            let files_used = vec![
                transformer_label.to_owned(),
                te_label,
                vae_label,
                tok_label,
            ];
            Ok(Box::new(z_image::ZImagePipeline::from_components(
                transformer_label.to_owned(),
                model_id,
                quant,
                offload_text_encoder,
                tokenizer,
                text_encoder,
                transformer,
                vae,
                scheduler::FlowMatchEulerConfig::default_for_z_image(),
                files_used,
            )))
        }
        formats::ImageFamily::FluxSchnell | formats::ImageFamily::FluxDev => {
            let clip_ref = text_encoder_ref
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(DEFAULT_FLUX_CLIP);
            let t5_ref = text_encoder_2_ref
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(DEFAULT_FLUX_T5);
            let vae_r = vae_ref
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(DEFAULT_FLUX_VAE);
            let (clip_path, clip_label) = crate::hub::resolve_hf_file(clip_ref, None, false)?;
            let (t5_path, t5_label) = crate::hub::resolve_hf_file(t5_ref, None, false)?;
            let (vae_path, vae_label) = crate::hub::resolve_hf_file(vae_r, None, false)?;
            let (tok_dir, tok_label) = crate::hub::resolve_hf_subdir_files(
                DEFAULT_FLUX_CLIP_TOKENIZER.0,
                DEFAULT_FLUX_CLIP_TOKENIZER.1,
                DEFAULT_FLUX_CLIP_TOKENIZER.2,
                &["tokenizer.json", "tokenizer_config.json"],
                None,
                false,
            )?;
            let (tok2_dir, tok2_label) = crate::hub::resolve_hf_subdir_files(
                DEFAULT_FLUX_T5_TOKENIZER.0,
                DEFAULT_FLUX_T5_TOKENIZER.1,
                DEFAULT_FLUX_T5_TOKENIZER.2,
                &["tokenizer.json", "tokenizer_config.json"],
                None,
                false,
            )?;
            let tokenizer = tokenizer::DiffusersTokenizer::load_with_options(&tok_dir, false)?;
            let tokenizer_2 = tokenizer::DiffusersTokenizer::load_with_options(&tok2_dir, false)?;
            let text_encoder = clip_encoder::ClipTextEncoder::load_single_file(&clip_path, quant, None)?;
            let text_encoder_2 = t5_encoder::T5Encoder::load_single_file(&t5_path, quant, None)?;
            let transformer = flux::FluxTransformer::load_single_file(transformer_path, quant, None)?;
            let vae = vae::AutoencoderKl::load_single_file(&vae_path, None)?;
            let sched = if family == formats::ImageFamily::FluxDev {
                scheduler::FlowMatchEulerConfig::default_for_flux_dev()
            } else {
                scheduler::FlowMatchEulerConfig::default_for_flux_schnell()
            };
            let files_used = vec![
                transformer_label.to_owned(),
                clip_label,
                t5_label,
                vae_label,
                tok_label,
                tok2_label,
            ];
            Ok(Box::new(flux::FluxPipeline::from_components(
                transformer_label.to_owned(),
                model_id,
                quant,
                offload_text_encoder,
                tokenizer,
                tokenizer_2,
                text_encoder,
                text_encoder_2,
                transformer,
                vae,
                sched,
                files_used,
            )))
        }
        formats::ImageFamily::Sdxl => {
            let mut files_used = vec![transformer_label.to_owned()];
            let inside = sdxl::parts_inside(&shapes);
            let mut part = |given: Option<&str>, inside: bool, default: &str| -> Result<Option<PathBuf>, String> {
                let reference = match given.map(str::trim).filter(|s| !s.is_empty()) {
                    Some(r) => r,
                    None if inside => return Ok(None),
                    None => default,
                };
                let (path, label) = crate::hub::resolve_hf_file(reference, None, false)?;
                files_used.push(label);
                Ok(Some(path))
            };
            let te = part(text_encoder_ref, inside[0], DEFAULT_SDXL_TEXT_ENCODER)?;
            let te2 = part(text_encoder_2_ref, inside[1], DEFAULT_SDXL_TEXT_ENCODER_2)?;
            let vae = part(vae_ref, inside[2], DEFAULT_SDXL_VAE)?;
            let (owner, repo, sub) = DEFAULT_FLUX_CLIP_TOKENIZER;
            let (tok_dir, tok_label) =
                crate::hub::resolve_hf_subdir_files(owner, repo, sub, &["tokenizer.json", "tokenizer_config.json"], None, false)?;
            files_used.push(tok_label);
            let tokenizer = || tokenizer::DiffusersTokenizer::load(&tok_dir);
            Ok(Box::new(sdxl::SdxlPipeline::load_file(
                transformer_path,
                transformer_label,
                &sdxl::SdxlParts { text_encoder: te.as_deref(), text_encoder_2: te2.as_deref(), vae: vae.as_deref() },
                [tokenizer()?, tokenizer()?.padded_with(0)],
                quant,
                offload_text_encoder,
                files_used,
            )?))
        }
        formats::ImageFamily::Flux2Klein | formats::ImageFamily::Flux2KleinBase => {
            let te_ref = text_encoder_ref
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(DEFAULT_FLUX2_TEXT_ENCODER);
            let vae_r = vae_ref
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(DEFAULT_FLUX2_VAE);
            let (te_path, te_label) = crate::hub::resolve_hf_file(te_ref, None, false)?;
            let (vae_path, vae_label) = crate::hub::resolve_hf_file(vae_r, None, false)?;
            let (tok_dir, tok_label) = crate::hub::resolve_hf_subdir_files(
                DEFAULT_FLUX2_TOKENIZER.0,
                DEFAULT_FLUX2_TOKENIZER.1,
                DEFAULT_FLUX2_TOKENIZER.2,
                &["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"],
                None,
                false,
            )?;
            let tokenizer = tokenizer::DiffusersTokenizer::load_with_options(&tok_dir, true)?;
            let text_encoder = text_encoder::Qwen3TextEncoder::load_single_file(&te_path, quant, None)?;
            let transformer = flux2::Flux2Transformer::load_single_file(transformer_path, quant, None)?;
            let vae = vae::AutoencoderKl::load_single_file(&vae_path, None)?;
            let is_distilled = family == formats::ImageFamily::Flux2Klein;
            let files_used = vec![
                transformer_label.to_owned(),
                te_label,
                vae_label,
                tok_label,
            ];
            Ok(Box::new(flux2::Flux2Pipeline::from_components(
                transformer_label.to_owned(),
                model_id,
                quant,
                is_distilled,
                offload_text_encoder,
                tokenizer,
                text_encoder,
                transformer,
                vae,
                scheduler::FlowMatchEulerConfig::default_for_flux2_klein(),
                files_used,
            )?))
        }
    }
}

pub(crate) fn device_free_bytes_for_label(label: &str) -> Option<u64> {
    if label.eq_ignore_ascii_case("cpu") {
        return None;
    }
    let (backend, idx_s) = label.split_once(':').unwrap_or((label, "0"));
    let idx: usize = idx_s.parse().unwrap_or(0);
    crate::devices::planning_device(backend, idx, 1.0)
        .ok()
        .map(|d| d.budget_bytes)
}

/// The image model in memory and what it was loaded for.
struct LoadedPipeline {
    dir: PathBuf,
    extra_key: (Option<String>, Option<String>, Option<String>),
    quant: WeightQuant,
    device_label: String,
    plan: Option<MemoryPlan>,
    pipeline: Arc<dyn ImagePipeline>,
}

/// Runtime cache holding an optional accelerator backend and the loaded image pipeline.
///
/// One pipeline at a time: an image model takes most of a card, so another model, weight format or
/// device replaces the loaded one instead of being planned into the memory that is left beside it.
pub struct ImageEngineCache {
    pub backend: Option<AcceleratorBackend>,
    loaded: Option<LoadedPipeline>,
}

impl ImageEngineCache {
    pub fn new(backend: Option<AcceleratorBackend>) -> Self {
        Self {
            backend,
            loaded: None,
        }
    }

    pub fn from_runtime_backend(backend: Option<Arc<dyn Backend>>) -> Self {
        let labeled = backend.map(|b| (format!("{}:{}", b.name(), b.device_id()), b));
        Self::new(labeled)
    }

    pub fn resolve_backend(
        &mut self,
        requested: Option<&str>,
    ) -> Result<Option<AcceleratorBackend>, String> {
        let spec = requested
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("auto");
        if spec.eq_ignore_ascii_case("cpu") {
            return Ok(None);
        }
        if crate::devices::is_auto(spec) {
            if let Some(cached) = &self.backend {
                return Ok(Some(cached.clone()));
            }
            let found = crate::devices::create_accelerator(spec)?;
            if let Some(accel) = &found {
                self.backend = Some(accel.clone());
            }
            return Ok(found);
        }
        if let Some(cached) = &self.backend {
            if cached.0.eq_ignore_ascii_case(spec)
                || cached
                    .0
                    .split(':')
                    .next()
                    .is_some_and(|p| p.eq_ignore_ascii_case(spec))
            {
                return Ok(Some(cached.clone()));
            }
        }
        let created = crate::devices::create_accelerator(spec)?;
        if self.backend.is_none() {
            self.backend = created.clone();
        }
        Ok(created)
    }

    pub fn get_or_load(
        &mut self,
        model_ref: &str,
        requested_quant: Option<WeightQuant>,
        device_label: &str,
    ) -> Result<Arc<dyn ImagePipeline>, String> {
        self.get_or_load_with(model_ref, requested_quant, device_label, |label| {
            let host_free = crate::devices::host_free_memory_bytes();
            (device_free_bytes_for_label(label), (host_free > 0).then_some(host_free))
        })
    }

    /// Returns the loaded [`MemoryPlan`] if a model is currently cached.
    pub fn loaded_plan(&self) -> Option<MemoryPlan> {
        self.loaded.as_ref().and_then(|l| l.plan)
    }

    /// [`Self::get_or_load`] with the free memory of (device, host) from `free_memory`. It is asked only when a model has to be
    /// loaded, and after the old one is gone: the memory of the loaded model is not free, but it is not missing either.
    fn get_or_load_with(
        &mut self,
        model_ref: &str,
        requested_quant: Option<WeightQuant>,
        device_label: &str,
        free_memory: impl FnMut(&str) -> (Option<u64>, Option<u64>),
    ) -> Result<Arc<dyn ImagePipeline>, String> {
        let (pipeline, _) = self.get_or_load_for_size_with(
            model_ref,
            requested_quant,
            device_label,
            None,
            0,
            0,
            0,
            free_memory,
        )?;
        Ok(pipeline)
    }

    /// Loads or reuses a pipeline sized for `(width, height, max_sequence_length)`.
    ///
    /// When a later request is larger than what the loaded pipeline was planned for, this first
    /// tries enabling/shrinking VAE tiling if the remaining free memory covers the extra
    /// activations; otherwise it drops the loaded pipeline, re-queries free memory, and replans
    /// (tiling → offload → smaller quant if `requested_quant` is `None`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn get_or_load_for_size_with(
        &mut self,
        model_ref: &str,
        requested_quant: Option<WeightQuant>,
        device_label: &str,
        backend: Option<&dyn Backend>,
        width: u32,
        height: u32,
        max_sequence_length: usize,
        free_memory: impl FnMut(&str) -> (Option<u64>, Option<u64>),
    ) -> Result<(Arc<dyn ImagePipeline>, Option<usize>), String> {
        self.get_or_load_target_with(
            model_ref,
            None,
            None,
            None,
            requested_quant,
            device_label,
            backend,
            width,
            height,
            max_sequence_length,
            free_memory,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn get_or_load_target_with(
        &mut self,
        model_ref: &str,
        text_encoder: Option<&str>,
        text_encoder_2: Option<&str>,
        vae: Option<&str>,
        requested_quant: Option<WeightQuant>,
        device_label: &str,
        backend: Option<&dyn Backend>,
        width: u32,
        height: u32,
        max_sequence_length: usize,
        mut free_memory: impl FnMut(&str) -> (Option<u64>, Option<u64>),
    ) -> Result<(Arc<dyn ImagePipeline>, Option<usize>), String> {
        let extra_key = (
            text_encoder.map(str::to_owned),
            text_encoder_2.map(str::to_owned),
            vae.map(str::to_owned),
        );
        match resolve_model_target(model_ref)? {
            ResolvedModelTarget::File { path, label } => {
                if let Some(l) = &self.loaded {
                    let same_model = l.dir == path
                        && l.extra_key == extra_key
                        && l.device_label == device_label
                        && requested_quant.is_none_or(|q| q == l.quant);
                    if same_model {
                        let fits = l.plan.is_none_or(|p| {
                            width == 0
                                || height == 0
                                || (width <= p.planned_width
                                    && height <= p.planned_height
                                    && max_sequence_length <= p.planned_max_seq)
                        });
                        if fits {
                            return Ok((Arc::clone(&l.pipeline), l.plan.and_then(|p| p.vae_tile_size)));
                        }
                        // a larger picture: only the plan changes as long as the loaded weights still fit beside it
                        let budget = free_memory(device_label)
                            .0
                            .map(|free| (free.saturating_add(l.pipeline.device_bytes_held()) as f64 * 0.90) as u64);
                        let header_info = formats::peek_file_header(&path)
                            .ok()
                            .and_then(|(sh, _)| formats::detect_family(&sh).ok().map(|(fam, _)| (fam, sh)));
                        let replanned = l.plan.and_then(|plan| {
                            vae_tile_candidates(u64::from(height) / 8, u64::from(width) / 8)
                                .into_iter()
                                .map(|tile| {
                                    if let Some((fam, ref sh)) = header_info {
                                        let acts = estimate_file_stage_activations(
                                            fam,
                                            sh,
                                            width,
                                            height,
                                            max_sequence_length,
                                            tile,
                                            plan.quant,
                                        );
                                        apply_stage_activations_to_plan(
                                            plan,
                                            acts,
                                            width,
                                            height,
                                            max_sequence_length,
                                            tile,
                                        )
                                    } else {
                                        MemoryPlan {
                                            planned_max_seq: max_sequence_length,
                                            ..plan.for_file_size(width, height, tile)
                                        }
                                    }
                                })
                                .find(|p| budget.is_none_or(|b| p.peak_device_bytes <= b))
                                .map(|p| p.keep_if_it_fits(budget))
                        });
                        if let Some(plan) = replanned {
                            let pipeline = Arc::clone(&l.pipeline);
                            if let Some(l) = &mut self.loaded {
                                l.plan = Some(plan);
                            }
                            return Ok((pipeline, plan.vae_tile_size));
                        }
                    }
                }
                // Validate file header & family before dropping any currently loaded pipeline.
                let (shapes, _) = formats::peek_file_header(&path)?;
                let (family, _) = formats::detect_family(&shapes)?;
                self.loaded = None;
                let (dev_free, _host_free) = free_memory(device_label);
                let plan = plan_single_file_memory_from_header(
                    &path,
                    family,
                    &shapes,
                    requested_quant,
                    dev_free,
                    backend,
                    width,
                    height,
                    max_sequence_length,
                );
                let eff_quant = plan.quant;
                let tile = plan.vae_tile_size;
                let pipeline: Arc<dyn ImagePipeline> = Arc::from(open_pipeline_file(
                    &path,
                    &label,
                    text_encoder,
                    text_encoder_2,
                    vae,
                    eff_quant,
                    plan.offload_text_encoder,
                )?);
                self.loaded = Some(LoadedPipeline {
                    dir: path,
                    extra_key,
                    quant: eff_quant,
                    device_label: device_label.to_owned(),
                    plan: Some(plan),
                    pipeline: Arc::clone(&pipeline),
                });
                Ok((pipeline, tile))
            }
            ResolvedModelTarget::Dir(dir) => {
                if let Some(l) = &self.loaded {
                    let same_model = l.dir == dir
                        && l.extra_key == extra_key
                        && l.device_label == device_label
                        && requested_quant.is_none_or(|q| q == l.quant);
                    if same_model {
                        if let Some(plan) = l.plan {
                            let fits_planned = width == 0
                                || height == 0
                                || (width <= plan.planned_width
                                    && height <= plan.planned_height
                                    && max_sequence_length <= plan.planned_max_seq);
                            if fits_planned {
                                return Ok((Arc::clone(&l.pipeline), plan.vae_tile_size));
                            }
                            let (dev_free, _) = free_memory(device_label);
                            let (h_lat, w_lat, _) = estimate_vae_act_bytes(&dir.join("vae"), width, height, None);
                            let tile_cands = vae_tile_candidates(h_lat, w_lat);
                            if let Some(df) = dev_free {
                                let held = l.pipeline.device_bytes_held();
                                let total_budget = (df.saturating_add(held) as f64 * 0.90) as u64;
                                for &tile in &tile_cands {
                                    let acts = estimate_stage_activations(
                                        &dir,
                                        width,
                                        height,
                                        max_sequence_length,
                                        tile,
                                        plan.quant,
                                    );
                                    let new_peak = acts.peak();
                                    let full_peak = if !plan.offload_text_encoder {
                                        plan.total_host_bytes.saturating_add(new_peak)
                                    } else {
                                        plan.text_encoder_bytes
                                            .saturating_add(acts.text_encoder)
                                            .max(plan.text_encoder_2_bytes.saturating_add(acts.text_encoder_2))
                                            .max(plan.transformer_bytes.saturating_add(acts.transformer))
                                            .max(plan.vae_bytes.saturating_add(acts.vae))
                                    };
                                    if full_peak <= total_budget {
                                        let mut updated = plan;
                                        updated.text_encoder_act_bytes = acts.text_encoder;
                                        updated.text_encoder_2_act_bytes = acts.text_encoder_2;
                                        updated.transformer_act_bytes = acts.transformer;
                                        updated.vae_act_bytes = acts.vae;
                                        updated.activation_bytes = new_peak;
                                        updated.peak_device_bytes = full_peak;
                                        updated.vae_tile_size = tile;
                                        updated.planned_width = width;
                                        updated.planned_height = height;
                                        updated.planned_max_seq = max_sequence_length;
                                        let updated = updated.keep_if_it_fits(Some(total_budget));
                                        let pipe = Arc::clone(&l.pipeline);
                                        if let Some(lm) = &mut self.loaded {
                                            lm.plan = Some(updated);
                                        }
                                        return Ok((pipe, tile));
                                    }
                                }
                            } else {
                                return Ok((Arc::clone(&l.pipeline), None));
                            }
                        }
                    }
                }
                // A directory that cannot be loaded at all must not cost the model that works.
                check_pipeline_class(&dir)?;
                self.loaded = None;
                let (dev_free, host_free) = free_memory(device_label);
                let plan = plan_image_memory(
                    &dir,
                    requested_quant,
                    dev_free,
                    host_free,
                    backend,
                    width,
                    height,
                    max_sequence_length,
                )?;
                let pipeline: Arc<dyn ImagePipeline> =
                    Arc::from(open_pipeline_dir_with_plan(&dir, plan.quant, plan.offload_text_encoder)?);
                let tile = plan.vae_tile_size;
                self.loaded = Some(LoadedPipeline {
                    dir,
                    extra_key,
                    quant: plan.quant,
                    device_label: device_label.to_owned(),
                    plan: Some(plan),
                    pipeline: Arc::clone(&pipeline),
                });
                Ok((pipeline, tile))
            }
        }
    }
}

/// Asks for the free memory of (device, host); the argument is the device label.
type MemoryProbe<'a> = dyn FnMut(&str) -> (Option<u64>, Option<u64>) + 'a;

/// Runs image generation using the cache. Returns an explicit error if no real model can be loaded.
pub fn generate_with_cache(
    req: &ImageRequest,
    cache: &mut ImageEngineCache,
) -> Result<ImageOutput, String> {
    generate_with_cache_and_memory(req, cache, |label| {
        let host_free = crate::devices::host_free_memory_bytes();
        (device_free_bytes_for_label(label), (host_free > 0).then_some(host_free))
    })
}

/// Like [`generate_with_cache`], accepting a custom `(device_free_bytes, host_free_bytes)` probe
/// (used by fixed-memory-budget tests).
pub(crate) fn generate_with_cache_and_memory(
    req: &ImageRequest,
    cache: &mut ImageEngineCache,
    mut free_memory: impl FnMut(&str) -> (Option<u64>, Option<u64>),
) -> Result<ImageOutput, String> {
    if req.prompt.trim().is_empty() {
        return Err("prompt is required".to_owned());
    }
    step_cache::check_threshold(req.step_cache)?;
    // the plan does not know the step cache: its buffers count as taken
    let cache_bytes = step_cache::reserve_bytes(req);
    let mut free_memory = |label: &str| {
        let (device, host) = free_memory(label);
        (device.map(|b| b.saturating_sub(cache_bytes).max(1)), host)
    };
    let model_ref = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| missing_model_error(None))?;
    for spec in &req.loras {
        if spec.path.trim().is_empty() {
            return Err("LoRA path must not be empty".into());
        }
        if !spec.strength.is_finite() {
            return Err(format!(
                "LoRA '{}': strength must be finite, got {}",
                spec.path, spec.strength
            ));
        }
    }
    let accel = cache.resolve_backend(req.device.as_deref())?;
    let device_label = accel
        .as_ref()
        .map(|(l, _)| l.as_str())
        .unwrap_or("cpu")
        .to_owned();
    let backend_ref = accel.as_ref().map(|(_, b)| b.as_ref());
    let (pipeline, planned_tile) = cache.get_or_load_target_with(
        model_ref,
        req.text_encoder.as_deref(),
        req.text_encoder_2.as_deref(),
        req.vae.as_deref(),
        req.quant,
        &device_label,
        backend_ref,
        req.width,
        req.height,
        req.max_sequence_length,
        &mut free_memory,
    )?;
    let mut eff_req = req.clone();
    if eff_req.vae_tile_size.is_none() {
        eff_req.vae_tile_size = planned_tile;
    }
    let run_once = |pipe: &Arc<dyn ImagePipeline>,
                    r: &ImageRequest,
                    acc: &Option<(String, Arc<dyn Backend>)>,
                    plan_opt: Option<MemoryPlan>,
                    probe: &mut MemoryProbe<'_>|
     -> Result<ImageOutput, String> {
        let (active_loras, lora_report) = if r.loras.is_empty() {
            (None, lora::LoraReport::default())
        } else {
            lora::LoraSet::from_specs_validated(
                &r.loras,
                pipe.lora_family(),
                &pipe.linear_layers(),
            )?
        };
        let mut keep = plan_opt.is_some_and(|p| p.keep_image_model);
        let lora_labels: Vec<String> = active_loras
            .as_ref()
            .map(|s| s.files_loaded.clone())
            .unwrap_or_default();
        if let Some(ls) = &active_loras {
            let lora_bytes = ls.device_bytes();
            if lora_bytes > 0 {
                if let Some((label, _)) = acc {
                    let (dev_free, _) = probe(label);
                    if let Some(df) = dev_free {
                        if let Some(plan) = plan_opt {
                            let held = pipe.device_bytes_held();
                            let total_budget = (df.saturating_add(held) as f64 * 0.90) as u64;
                            let mut peak = plan.peak_device_bytes;
                            if keep && peak.saturating_add(lora_bytes) > total_budget {
                                keep = false;
                                peak = plan.stage_peak();
                            }
                            if peak.saturating_add(lora_bytes) > total_budget {
                                return Err(format!(
                                    "out of memory: model + LoRA weights need ~{:.2} MiB on device '{label}' (plan {:.2} MiB + LoRA {:.2} MiB), exceeding budget {:.2} MiB",
                                    peak.saturating_add(lora_bytes) as f64 / (1024.0 * 1024.0),
                                    peak as f64 / (1024.0 * 1024.0),
                                    lora_bytes as f64 / (1024.0 * 1024.0),
                                    total_budget as f64 / (1024.0 * 1024.0),
                                ));
                            }
                        } else if lora_bytes > (df as f64 * 0.90) as u64 {
                            return Err(format!(
                                "out of memory: LoRA weights need {:.2} MiB on device '{label}', exceeding available free memory ({:.2} MiB)",
                                lora_bytes as f64 / (1024.0 * 1024.0),
                                df as f64 / (1024.0 * 1024.0),
                            ));
                        }
                    }
                }
            }
        }
        pipe.set_keep_image_model(keep);
        let mut out = lora::with_active_loras(active_loras, || match acc {
            Some((label, backend_arc)) => pipe.generate(r, Some(backend_arc), label),
            None => pipe.generate(r, None, "cpu"),
        })?;
        out.files_used.extend(lora_labels);
        out.lora_applied = lora_report.applied;
        out.lora_skipped = lora_report.skipped;
        Ok(out)
    };
    let initial_plan = cache.loaded.as_ref().and_then(|l| l.plan);
    let mut first = run_once(&pipeline, &eff_req, &accel, initial_plan, &mut free_memory);
    if eff_req.step_cache.is_some() && first.as_ref().is_err_and(|e| is_oom_error(e)) {
        // the buffers of the step cache are the only memory that the picture does not need
        tracing::warn!("image step cache off for this picture: no memory left for its buffers");
        eff_req.step_cache = None;
        first = run_once(&pipeline, &eff_req, &accel, initial_plan, &mut free_memory);
    }
    match first {
        Ok(out) => Ok(out),
        Err(first_err) if is_oom_error(&first_err) => {
            // Capture current plan details before dropping every device allocation.
            let loaded_meta = cache
                .loaded
                .as_ref()
                .map(|l| (l.dir.clone(), l.extra_key.clone(), l.quant, l.plan));
            let Some((dir, extra_key, quant, maybe_plan)) = loaded_meta else {
                return Err(first_err);
            };
            let is_dir = dir.is_dir();
            let current_offload = maybe_plan.is_some_and(|p| p.offload_text_encoder);
            let current_tile = eff_req
                .vae_tile_size
                .or_else(|| maybe_plan.and_then(|p| p.vae_tile_size));
            let (h_lat, w_lat) = if is_dir {
                let (h, w, _) = estimate_vae_act_bytes(&dir.join("vae"), req.width, req.height, None);
                (h, w)
            } else {
                ((req.height as u64) / 8, (req.width as u64) / 8)
            };
            // an image model that stayed on the device goes first, that changes nothing in the picture
            let next = if maybe_plan.is_some_and(|p| p.keep_image_model) {
                Some((true, current_tile))
            } else {
                next_stricter_plan(current_offload, current_tile, h_lat, w_lat)
            };
            let Some((next_offload, next_tile)) = next else {
                return Err(first_err);
            };
            let file_label = pipeline.source_label().to_owned();
            // Drop both local Arc and cached entry so DeviceState::drop frees VRAM BEFORE probing.
            drop(pipeline);
            cache.loaded = None;
            let _ = free_memory(&device_label);
            // Retry once with the next stricter (offload/tile) plan, NEVER changing `quant`.
            let retry_pipe: Arc<dyn ImagePipeline> = if is_dir {
                Arc::from(open_pipeline_dir_with_plan(&dir, quant, next_offload)?)
            } else {
                Arc::from(open_pipeline_file(
                    &dir,
                    &file_label,
                    extra_key.0.as_deref(),
                    extra_key.1.as_deref(),
                    extra_key.2.as_deref(),
                    quant,
                    next_offload,
                )?)
            };
            let retry_plan = maybe_plan.map(|mut p| {
                p.offload_text_encoder = next_offload;
                p.keep_image_model = false;
                p.vae_tile_size = next_tile;
                let acts = if is_dir {
                    estimate_stage_activations(
                        &dir,
                        req.width,
                        req.height,
                        req.max_sequence_length,
                        next_tile,
                        quant,
                    )
                } else if let Some((fam, sh)) = formats::peek_file_header(&dir)
                    .ok()
                    .and_then(|(sh, _)| formats::detect_family(&sh).ok().map(|(fam, _)| (fam, sh)))
                {
                    estimate_file_stage_activations(
                        fam,
                        &sh,
                        req.width,
                        req.height,
                        req.max_sequence_length,
                        next_tile,
                        quant,
                    )
                } else {
                    let vae_act = if req.width > 0 && req.height > 0 {
                        let s_h = (vae::AutoencoderKl::tile_edge(h_lat as usize, next_tile) as u64 * 8).max(1);
                        let s_w = (vae::AutoencoderKl::tile_edge(w_lat as usize, next_tile) as u64 * 8).max(1);
                        (3u64 * 256 + 128)
                            .saturating_mul(s_h)
                            .saturating_mul(s_w)
                            .saturating_mul(4)
                    } else {
                        0
                    };
                    StageActivations { vae: vae_act, ..Default::default() }
                };
                apply_stage_activations_to_plan(
                    p,
                    acts,
                    req.width,
                    req.height,
                    req.max_sequence_length,
                    next_tile,
                )
            });
            cache.loaded = Some(LoadedPipeline {
                dir,
                extra_key,
                quant,
                device_label,
                plan: retry_plan,
                pipeline: Arc::clone(&retry_pipe),
            });
            let mut retry_req = req.clone();
            retry_req.vae_tile_size = next_tile;
            run_once(&retry_pipe, &retry_req, &accel, retry_plan, &mut free_memory)
        }
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod lora_tests;

#[cfg(test)]
mod stage_tests;

#[cfg(test)]
mod flux_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_model() -> String {
        concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/z_image_tiny").to_owned()
    }

    const ENOUGH: (Option<u64>, Option<u64>) = (Some(64 << 20), Some(64 << 20));

    #[test]
    fn a_loaded_model_is_reused_although_it_has_filled_the_card() {
        let mut cache = ImageEngineCache::new(None);
        let first = cache.get_or_load_with(&tiny_model(), None, "cuda:0", |_| ENOUGH).unwrap();
        let again = cache
            .get_or_load_with(&tiny_model(), None, "cuda:0", |_| panic!("the memory is planned for a model that is loaded"))
            .unwrap();
        assert!(Arc::ptr_eq(&first, &again));
        let named = cache
            .get_or_load_with(&tiny_model(), Some(WeightQuant::BF16), "cuda:0", |_| panic!("bf16 is what is loaded"))
            .unwrap();
        assert!(Arc::ptr_eq(&first, &named));
    }

    #[test]
    fn another_format_or_device_replaces_the_model_before_the_memory_is_measured() {
        let mut cache = ImageEngineCache::new(None);
        let mut old = Arc::downgrade(&cache.get_or_load_with(&tiny_model(), None, "cuda:0", |_| ENOUGH).unwrap());
        for (quant, device) in [(Some(WeightQuant::Q8_0), "cuda:0"), (Some(WeightQuant::Q8_0), "cuda:1"), (None, "cpu")] {
            let new = cache
                .get_or_load_with(&tiny_model(), quant, device, |_| {
                    assert!(old.upgrade().is_none(), "{quant:?} on {device}: the old model still holds its memory");
                    ENOUGH
                })
                .unwrap();
            old = Arc::downgrade(&new);
        }
    }

    #[test]
    fn a_single_file_model_serves_a_larger_picture_without_loading_again() {
        const MIB: u64 = 1 << 20;
        let mut cache = ImageEngineCache::new(None);
        let first = cache.get_or_load_with(&tiny_model(), None, "cuda:0", |_| ENOUGH).unwrap();
        // the loaded model stands for one that came from a file; the file itself is no model, so loading it again fails
        let file = std::env::temp_dir().join(format!("fllm_image_single_file_{}.safetensors", std::process::id()));
        std::fs::write(&file, b"not a model").unwrap();
        let l = cache.loaded.as_mut().unwrap();
        l.dir = file.clone();
        l.plan = Some(
            MemoryPlan {
                text_encoder_bytes: 500 * MIB,
                transformer_bytes: 700 * MIB,
                vae_bytes: 300 * MIB,
                total_host_bytes: 1500 * MIB,
                offload_text_encoder: true,
                planned_max_seq: 256,
                ..l.plan.unwrap()
            }
            .for_file_size(512, 512, None),
        );
        let mut request = |edge: u32, seq: usize, free_mib: u64| {
            let got = cache.get_or_load_for_size_with(file.to_str().unwrap(), None, "cuda:0", None, edge, edge, seq, |_| (Some(free_mib * MIB), None));
            (got, cache.loaded_plan().unwrap())
        };
        // the decoder of a 1024 x 1024 picture works in tiles of 68: 300 + 1011 MiB; 1536 x 1536 in tiles of 70: 300 + 1071 MiB, or of 54: 300 + 637 MiB
        for (edge, seq, free, tile, peak) in [(1024, 256, 1500, None, 1311), (1536, 256, 1100, Some(48), 937), (1536, 512, 1600, None, 1371)] {
            let (got, plan) = request(edge, seq, free);
            let (pipeline, got_tile) = got.unwrap();
            assert!(Arc::ptr_eq(&first, &pipeline), "{edge} seq {seq}: loaded again");
            assert_eq!((got_tile, plan.vae_tile_size, plan.peak_device_bytes / MIB), (tile, tile, peak), "{edge} seq {seq}");
            assert_eq!((plan.planned_width, plan.planned_height, plan.planned_max_seq), (edge, edge, seq));
            assert!(plan.offload_text_encoder);
        }
        // nothing fits beside the weights: the model is loaded again, which this file cannot do
        assert!(request(2048, 512, 100).0.is_err());
        std::fs::remove_file(&file).unwrap();
    }

    #[test]
    fn a_directory_that_cannot_be_loaded_keeps_the_model_that_works() {
        let mut cache = ImageEngineCache::new(None);
        let first = cache.get_or_load_with(&tiny_model(), None, "cuda:0", |_| ENOUGH).unwrap();
        let other = std::env::temp_dir().join(format!("fllm_image_unknown_class_{}", std::process::id()));
        std::fs::create_dir_all(&other).unwrap();
        std::fs::write(other.join("model_index.json"), r#"{"_class_name": "SomethingPipeline"}"#).unwrap();
        let err = cache
            .get_or_load_with(other.to_str().unwrap(), None, "cuda:0", |_| ENOUGH)
            .err()
            .expect("an unknown class must fail");
        std::fs::remove_dir_all(&other).unwrap();
        assert!(err.contains("SomethingPipeline"), "got: {err}");
        let again = cache.get_or_load_with(&tiny_model(), None, "cuda:0", |_| ENOUGH).unwrap();
        assert!(Arc::ptr_eq(&first, &again));
    }

    #[test]
    fn missing_or_nonexistent_model_returns_error() {
        let mut cache = ImageEngineCache::new(None);
        let err = generate_with_cache(
            &ImageRequest {
                prompt: "a red apple".into(),
                model: None,
                ..Default::default()
            },
            &mut cache,
        )
        .unwrap_err();
        assert!(err.contains("no image model specified"), "got: {err}");

        let err2 = generate_with_cache(
            &ImageRequest {
                prompt: "a red apple".into(),
                model: Some("/definitely/does/not/exist/zimage".into()),
                ..Default::default()
            },
            &mut cache,
        )
        .unwrap_err();
        assert!(err2.contains("does not exist"), "got: {err2}");
    }
}
