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

    /// Approximate bytes per 2D matrix element for pre-load memory estimation.
    pub fn bytes_per_matrix_elem(self) -> f64 {
        match self {
            Self::F32 => 4.0,
            Self::BF16 => 2.0,
            Self::Q8_0 => 34.0 / 32.0,
            Self::Q4K => 144.0 / 256.0,
        }
    }
}

/// Memory estimate and offload decision computed from safetensors headers before loading weights.
#[derive(Debug, Clone, Copy)]
pub struct MemoryPlan {
    pub quant: WeightQuant,
    pub text_encoder_bytes: u64,
    pub text_encoder_2_bytes: u64,
    pub transformer_bytes: u64,
    pub vae_bytes: u64,
    pub total_host_bytes: u64,
    pub peak_device_bytes: u64,
    /// True when the device cannot hold text encoder(s) and transformer simultaneously, so the
    /// text encoder(s)' device weights are freed sequentially before denoising runs.
    pub offload_text_encoder: bool,
}

fn component_estimated_bytes(dir: &Path, quant: WeightQuant, quantizable: bool) -> u64 {
    let Ok((matrix_elems, other_elems)) = loader::component_param_elements(dir) else {
        return 0;
    };
    let mat_bytes = if quantizable {
        (matrix_elems as f64 * quant.bytes_per_matrix_elem()) as u64
    } else {
        matrix_elems.saturating_mul(4)
    };
    mat_bytes.saturating_add(other_elems.saturating_mul(4))
}

/// Estimates memory needed for a diffusers directory (including optional `text_encoder_2`,
/// e.g. T5-XXL for FLUX.1) and picks the best `WeightQuant` that fits.
///
/// Pass `None` when a memory pool's free size is unknown (e.g. `device_free_bytes = None` on CPU).
/// `Some(0)` is treated as zero free memory and returns an error.
pub fn select_weight_quant(
    dir: &Path,
    requested: Option<WeightQuant>,
    device_free_bytes: Option<u64>,
    host_free_bytes: Option<u64>,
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
    // Reserve modest headroom for activations/OS so we don't OOM at the exact boundary.
    let host_budget = host_free_bytes.map(|b| (b as f64 * 0.90) as u64);
    let dev_budget = device_free_bytes.map(|b| (b as f64 * 0.90) as u64);

    let te2_dir = dir.join("text_encoder_2");
    let has_te2 = te2_dir.is_dir();

    let mut last_err = String::new();
    for q in candidates {
        let te = component_estimated_bytes(&dir.join("text_encoder"), q, true);
        let te2 = if has_te2 {
            component_estimated_bytes(&te2_dir, q, true)
        } else {
            0
        };
        let tr = component_estimated_bytes(&dir.join("transformer"), q, true);
        let vae = component_estimated_bytes(&dir.join("vae"), q, false);
        let total_host = te
            .saturating_add(te2)
            .saturating_add(tr)
            .saturating_add(vae);
        let all_dev = total_host;
        // Text encoders run and can be released sequentially before denoising starts.
        let peak_with_offload = te.max(te2).max(tr).saturating_add(vae);

        let host_ok = host_budget.is_none_or(|hb| total_host <= hb);
        let (dev_ok, offload_te, peak_dev) = match dev_budget {
            None => (true, false, 0),
            Some(db) if all_dev <= db => (true, false, all_dev),
            Some(db) if peak_with_offload <= db => (true, true, peak_with_offload),
            Some(_) => (false, true, peak_with_offload),
        };

        if host_ok && dev_ok {
            return Ok(MemoryPlan {
                quant: q,
                text_encoder_bytes: te,
                text_encoder_2_bytes: te2,
                transformer_bytes: tr,
                vae_bytes: vae,
                total_host_bytes: total_host,
                peak_device_bytes: peak_dev,
                offload_text_encoder: offload_te,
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
                "image model '{}' with quant={} needs ~{:.2} GiB peak device memory (transformer {:.2} GiB, text_encoder {:.2} GiB{te2_part}, vae {:.2} GiB), exceeding device budget {:.2} GiB (free {:.2} GiB)",
                dir.display(),
                q.as_str(),
                gib(peak_dev),
                gib(tr),
                gib(te),
                gib(vae),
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

    /// [`Self::get_or_load`] with the free memory of (device, host) from `free_memory`. It is asked only when a model has to be
    /// loaded, and after the old one is gone: the memory of the loaded model is not free, but it is not missing either.
    fn get_or_load_with(
        &mut self,
        model_ref: &str,
        requested_quant: Option<WeightQuant>,
        device_label: &str,
        free_memory: impl FnOnce(&str) -> (Option<u64>, Option<u64>),
    ) -> Result<Arc<dyn ImagePipeline>, String> {
        let dir = resolve_model_dir(model_ref)?;
        if let Some(l) = &self.loaded {
            if l.dir == dir && l.device_label == device_label && requested_quant.is_none_or(|q| q == l.quant) {
                return Ok(Arc::clone(&l.pipeline));
            }
        }
        // a directory that cannot be loaded at all must not cost the model that works
        check_pipeline_class(&dir)?;
        self.loaded = None;
        let (dev_free, host_free) = free_memory(device_label);
        let plan = select_weight_quant(&dir, requested_quant, dev_free, host_free)?;
        let pipeline: Arc<dyn ImagePipeline> =
            Arc::from(open_pipeline_dir_with_plan(&dir, plan.quant, plan.offload_text_encoder)?);
        self.loaded = Some(LoadedPipeline {
            dir,
            quant: plan.quant,
            device_label: device_label.to_owned(),
            pipeline: Arc::clone(&pipeline),
        });
        Ok(pipeline)
    }
}

/// Runs image generation using the cache. Returns an explicit error if no real model can be loaded.
pub fn generate_with_cache(
    req: &ImageRequest,
    cache: &mut ImageEngineCache,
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
    let pipeline = cache.get_or_load(model_ref, req.quant, &device_label)?;
    match accel {
        Some((label, backend_arc)) => pipeline.generate(req, Some(&backend_arc), &label),
        None => pipeline.generate(req, None, "cpu"),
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
