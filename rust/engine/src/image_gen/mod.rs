//! Pure-Rust image generation pipeline registry and execution cache.
//!
//! Each supported diffusion family lives in its own module implementing [`ImagePipeline`].
//! There is no synthetic/formula fallback: if no model is provided, a path does not exist,
//! tensors are missing or unexpected, or a pipeline class is not implemented, an explicit
//! error is returned.

pub mod clip_encoder;
pub mod flux;
pub mod loader;
pub mod ops;
pub mod scheduler;
pub mod t5_encoder;
pub mod text_encoder;
pub mod tokenizer;
pub mod vae;
pub mod z_image;

use std::path::{Path, PathBuf};
use std::sync::Arc;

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
    /// Planner-selected latent-space tile size for VAE decode (`None` = untiled / default threshold).
    pub vae_tile_size: Option<usize>,
    pub planned_width: u32,
    pub planned_height: u32,
    pub planned_max_seq: usize,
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
    for (_, shape) in shapes {
        if shape.len() == 2 {
            let (rows, cols) = (shape[0], shape[1]);
            let qt = if quantizable {
                quant.effective_quant_type(cols)
            } else {
                crate::backend::QuantType::F32
            };
            let bytes = match backend {
                Some(b) => b.device_weight_bytes(qt, rows, cols),
                None => crate::backend::default_device_weight_bytes(qt, rows, cols),
            };
            total = total.saturating_add(bytes);
        } else {
            let elems = shape
                .iter()
                .fold(1u64, |acc, &d| acc.saturating_mul(d as u64));
            total = total.saturating_add(elems.saturating_mul(4));
        }
    }
    total
}

fn estimate_text_encoder_act_bytes(dir: &Path, max_seq: usize) -> u64 {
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
    let seq = match cfg
        .get("max_position_embeddings")
        .and_then(serde_json::Value::as_u64)
    {
        Some(mp) if cfg.get("model_type").and_then(serde_json::Value::as_str) == Some("clip_text_model") => {
            (max_seq as u64).min(mp)
        }
        _ => max_seq as u64,
    };
    // Q, K, V, attn, norm, hidden (6 * hidden) + gate, up / FFN (2 * inter), FP32.
    seq.saturating_mul(hidden.saturating_mul(6).saturating_add(inter.saturating_mul(2)))
        .saturating_mul(4)
}

fn estimate_transformer_act_bytes(dir: &Path, h_lat: u64, w_lat: u64, max_seq: usize) -> u64 {
    let Ok(cfg) = loader::read_json(&dir.join("config.json")) else {
        return 0;
    };
    let ceil32 = |n: u64| n.div_ceil(32).saturating_mul(32);
    if let Some(dim) = cfg.get("dim").and_then(serde_json::Value::as_u64) {
        // ZImageTransformer2DModel
        let p = cfg
            .get("all_patch_size")
            .and_then(serde_json::Value::as_array)
            .and_then(|a| a.first())
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(2)
            .max(1);
        let x_len = ceil32((h_lat / p).saturating_mul(w_lat / p));
        let cap_len = ceil32(max_seq as u64);
        let u_len = x_len.saturating_add(cap_len);
        let ffn_h = loader::component_tensor_shapes(dir)
            .ok()
            .and_then(|shapes| {
                shapes
                    .into_iter()
                    .find(|(n, s)| n.ends_with("feed_forward.w1.weight") && s.len() == 2)
                    .map(|(_, s)| s[0] as u64)
            })
            .unwrap_or_else(|| (dim.saturating_mul(8) / 3).div_ceil(256).saturating_mul(256));
        // Live FP32 buffers in ZImageBlock::forward_dev:
        // cap_dev + tr_x + tr_unified + norm + h + q + k + v + attn + out + qn + kn
        // + g1 + g3 + gated + half_range.x
        let d_elems = cap_len
            .saturating_add(x_len)
            .saturating_add(u_len.saturating_mul(10))
            .saturating_mul(dim);
        let f_elems = u_len.saturating_mul(ffn_h.saturating_mul(3).saturating_add(ffn_h.max(dim)));
        return d_elems.saturating_add(f_elems).saturating_mul(4);
    }
    if cfg.get("num_single_layers").is_some() {
        // FluxTransformer2DModel
        let heads = cfg
            .get("num_attention_heads")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let head_dim = cfg
            .get("attention_head_dim")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let d = heads.saturating_mul(head_dim);
        let img_len = (h_lat / 2).saturating_mul(w_lat / 2);
        let txt_len = max_seq as u64;
        let u_len = img_len.saturating_add(txt_len);
        let ffn_h = d.saturating_mul(4);
        let d_elems = u_len.saturating_mul(d).saturating_mul(10);
        let f_elems = u_len.saturating_mul(ffn_h).saturating_mul(3);
        return d_elems.saturating_add(f_elems).saturating_mul(4);
    }
    0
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
    if channels.is_empty() {
        return (0, 0, 0);
    }
    let scale = 1u64 << channels.len().saturating_sub(1);
    let h_lat = (height as u64) / scale;
    let w_lat = (width as u64) / scale;
    let tile = tile_size.unwrap_or(vae::AutoencoderKl::DEFAULT_TILE_SIZE) as u64;
    let mut cur_h = h_lat.min(tile);
    let mut cur_w = w_lat.min(tile);
    let mut peak_elems = 0u64;
    let mut max_im2col_bytes = 0u64;
    const MAX_COL_BYTES: u64 = 128 << 20;
    // Decoder walks block_out_channels in reverse; each stage peaks at ~5 live feature maps
    // (ResnetBlock2D residual + norm + conv + shortcut, or MidAttention q/k/v/attn/seq_in),
    // plus the chunked im2col scratch buffer used by 3x3 conv2d_nchw on CUDA/HIP.
    for (i, &c) in channels.iter().rev().enumerate() {
        let stage_elems = c
            .saturating_mul(cur_h)
            .saturating_mul(cur_w)
            .saturating_mul(5);
        peak_elems = peak_elems.max(stage_elems);
        let k_dim = c.saturating_mul(9);
        let hw = cur_h.saturating_mul(cur_w);
        if hw.saturating_mul(c).saturating_mul(k_dim) >= 16_384 && k_dim > 0 {
            let max_chunk = (MAX_COL_BYTES / (k_dim.saturating_mul(4)))
                .clamp(256, 32_768)
                .min(hw);
            max_im2col_bytes = max_im2col_bytes.max(k_dim.saturating_mul(max_chunk).saturating_mul(4));
        }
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

fn estimate_stage_activations(
    dir: &Path,
    width: u32,
    height: u32,
    max_seq: usize,
    vae_tile_size: Option<usize>,
) -> StageActivations {
    if width == 0 || height == 0 {
        return StageActivations::default();
    }
    let (h_lat, w_lat, vae_act) = estimate_vae_act_bytes(&dir.join("vae"), width, height, vae_tile_size);
    let te_act = estimate_text_encoder_act_bytes(&dir.join("text_encoder"), max_seq);
    let te2_dir = dir.join("text_encoder_2");
    let te2_act = if te2_dir.is_dir() {
        estimate_text_encoder_act_bytes(&te2_dir, max_seq)
    } else {
        0
    };
    let tr_act = estimate_transformer_act_bytes(&dir.join("transformer"), h_lat, w_lat, max_seq);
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
    for t in [vae::AutoencoderKl::DEFAULT_TILE_SIZE, 48, 32] {
        if max_dim > t && !cands.contains(&Some(t)) {
            cands.push(Some(t));
        }
    }
    cands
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
    let dev_budget = device_free_bytes.map(|b| (b as f64 * 0.90) as u64);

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
        let tr = component_estimated_bytes_with_backend(&dir.join("transformer"), q, true, backend);
        let vae = component_estimated_bytes_with_backend(&dir.join("vae"), q, false, backend);
        let total_host = te
            .saturating_add(te2)
            .saturating_add(tr)
            .saturating_add(vae);
        let host_ok = host_budget.is_none_or(|hb| total_host <= hb);

        for offload_te in [false, true] {
            for &tile in &tile_cands {
                let acts = estimate_stage_activations(dir, width, height, max_sequence_length, tile);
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
                        vae_tile_size: tile,
                        planned_width: width,
                        planned_height: height,
                        planned_max_seq: max_sequence_length,
                    });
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
    pub tensors_loaded: usize,
    pub elapsed_ms: u64,
}

/// Common interface for diffusion image generation families.
///
/// New families (FLUX, Qwen-Image, SD3, SDXL, ...) implement this trait in their own module
/// and register their `model_index.json` `_class_name` in [`open_pipeline_dir`].
pub trait ImagePipeline: Send + Sync {
    fn family(&self) -> &str;
    fn source_label(&self) -> &str;
    fn tensors_loaded(&self) -> usize;
    fn generate(
        &self,
        req: &ImageRequest,
        backend: Option<&Arc<dyn Backend>>,
        device_label: &str,
    ) -> Result<ImageOutput, String>;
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
pub const SUPPORTED_PIPELINE_CLASSES: &[&str] = &["ZImagePipeline", "FluxPipeline"];

/// Resolves a model reference (local directory or HF repo id) via [`crate::hub::resolve_diffusers`].
pub fn resolve_model_dir(reference: &str) -> Result<PathBuf, String> {
    let trimmed = reference.trim();
    if trimmed.is_empty() {
        return Err(missing_model_error(None));
    }
    crate::hub::resolve_diffusers(trimmed, None, false)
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
        other => Err(unsupported_class_error(other, dir)),
    }
}

fn device_free_bytes_for_label(label: &str) -> Option<u64> {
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
    quant: WeightQuant,
    device_label: String,
    plan: MemoryPlan,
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
        self.loaded.as_ref().map(|l| l.plan)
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
        mut free_memory: impl FnMut(&str) -> (Option<u64>, Option<u64>),
    ) -> Result<(Arc<dyn ImagePipeline>, Option<usize>), String> {
        let dir = resolve_model_dir(model_ref)?;
        if let Some(l) = &self.loaded {
            let same_model = l.dir == dir
                && l.device_label == device_label
                && requested_quant.is_none_or(|q| q == l.quant);
            if same_model {
                let fits_planned = width == 0
                    || height == 0
                    || (width <= l.plan.planned_width
                        && height <= l.plan.planned_height
                        && max_sequence_length <= l.plan.planned_max_seq);
                if fits_planned {
                    return Ok((Arc::clone(&l.pipeline), l.plan.vae_tile_size));
                }
                // Larger request on the same model: check if we can keep it loaded by adjusting tiling.
                let (dev_free, _) = free_memory(device_label);
                let (h_lat, w_lat, _) = estimate_vae_act_bytes(&dir.join("vae"), width, height, None);
                let old_peak = l.plan.activation_bytes;
                let tile_cands = vae_tile_candidates(h_lat, w_lat);
                if let Some(df) = dev_free {
                    let budget = (df as f64 * 0.90) as u64;
                    for &tile in &tile_cands {
                        let acts = estimate_stage_activations(&dir, width, height, max_sequence_length, tile);
                        let new_peak = acts.peak();
                        if new_peak.saturating_sub(old_peak) <= budget {
                            let mut updated = l.plan;
                            updated.text_encoder_act_bytes = acts.text_encoder;
                            updated.text_encoder_2_act_bytes = acts.text_encoder_2;
                            updated.transformer_act_bytes = acts.transformer;
                            updated.vae_act_bytes = acts.vae;
                            updated.activation_bytes = new_peak;
                            updated.vae_tile_size = tile;
                            updated.planned_width = width;
                            updated.planned_height = height;
                            updated.planned_max_seq = max_sequence_length;
                            let pipe = Arc::clone(&l.pipeline);
                            if let Some(lm) = &mut self.loaded {
                                lm.plan = updated;
                            }
                            return Ok((pipe, tile));
                        }
                    }
                } else {
                    // Unknown free memory (CPU): keep loaded model and use default tile policy.
                    return Ok((Arc::clone(&l.pipeline), None));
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
            quant: plan.quant,
            device_label: device_label.to_owned(),
            plan,
            pipeline: Arc::clone(&pipeline),
        });
        Ok((pipeline, tile))
    }
}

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
    free_memory: impl FnMut(&str) -> (Option<u64>, Option<u64>),
) -> Result<ImageOutput, String> {
    if req.prompt.trim().is_empty() {
        return Err("prompt is required".to_owned());
    }
    let model_ref = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| missing_model_error(None))?;
    let accel = cache.resolve_backend(req.device.as_deref())?;
    let device_label = accel
        .as_ref()
        .map(|(l, _)| l.as_str())
        .unwrap_or("cpu")
        .to_owned();
    let backend_ref = accel.as_ref().map(|(_, b)| b.as_ref());
    let (pipeline, planned_tile) = cache.get_or_load_for_size_with(
        model_ref,
        req.quant,
        &device_label,
        backend_ref,
        req.width,
        req.height,
        req.max_sequence_length,
        free_memory,
    )?;
    let mut eff_req = req.clone();
    if eff_req.vae_tile_size.is_none() {
        eff_req.vae_tile_size = planned_tile;
    }
    match accel {
        Some((label, backend_arc)) => pipeline.generate(&eff_req, Some(&backend_arc), &label),
        None => pipeline.generate(&eff_req, None, "cpu"),
    }
}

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
