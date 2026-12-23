//! Pure-Rust image generation pipeline registry and execution cache.
//!
//! Each supported diffusion family lives in its own module implementing [`ImagePipeline`].
//! There is no synthetic/formula fallback: if no model is provided, a path does not exist,
//! tensors are missing or unexpected, or a pipeline class is not implemented, an explicit
//! error is returned.

pub mod loader;
pub mod ops;
pub mod scheduler;
pub mod text_encoder;
pub mod tokenizer;
pub mod vae;
pub mod z_image;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::backend::Backend;
use crate::devices::AcceleratorBackend;

/// Weight storage precision for linear projections in the diffusion transformer and text encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WeightQuant {
    #[default]
    F32,
    Q8_0,
    Q4K,
}

impl WeightQuant {
    pub fn parse(raw: Option<&str>) -> Result<Self, String> {
        let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self::F32);
        };
        match s.to_ascii_lowercase().as_str() {
            "f32" | "fp32" | "none" => Ok(Self::F32),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "q4_k" | "q4k" | "q4_k_m" => Ok(Self::Q4K),
            other => Err(format!(
                "unsupported image weight quantization '{other}'; expected f32, q8_0, or q4_k"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8_0 => "q8_0",
            Self::Q4K => "q4_k",
        }
    }
}

/// Request parameters for pure-Rust image generation.
#[derive(Debug, Clone)]
pub struct ImageRequest {
    pub prompt: String,
    pub negative_prompt: String,
    pub model: Option<String>,
    pub device: Option<String>,
    pub quant: WeightQuant,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg_scale: f32,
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
            quant: WeightQuant::F32,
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
pub const SUPPORTED_PIPELINE_CLASSES: &[&str] = &["ZImagePipeline"];

/// Resolves a model reference (local directory or HF repo id) via [`crate::hub::resolve_diffusers`].
pub fn resolve_model_dir(reference: &str) -> Result<PathBuf, String> {
    let trimmed = reference.trim();
    if trimmed.is_empty() {
        return Err(missing_model_error(None));
    }
    crate::hub::resolve_diffusers(trimmed, None, false)
}

/// Loads an [`ImagePipeline`] from a resolved diffusers directory by dispatching on `model_index.json`'s `_class_name`.
pub fn open_pipeline_dir(dir: &Path, quant: WeightQuant) -> Result<Box<dyn ImagePipeline>, String> {
    let index = loader::ModelIndex::load(dir)?;
    match index.class_name.as_str() {
        "ZImagePipeline" => Ok(Box::new(z_image::ZImagePipeline::load(dir, quant)?)),
        other => Err(format!(
            "unsupported diffusers pipeline class '{other}' in '{}'; supported classes: {}",
            dir.display(),
            SUPPORTED_PIPELINE_CLASSES.join(", ")
        )),
    }
}

/// Runtime cache holding an optional accelerator backend and loaded image pipelines.
pub struct ImageEngineCache {
    pub backend: Option<AcceleratorBackend>,
    pipelines: HashMap<String, Arc<dyn ImagePipeline>>,
}

impl ImageEngineCache {
    pub fn new(backend: Option<AcceleratorBackend>) -> Self {
        Self {
            backend,
            pipelines: HashMap::new(),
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
        quant: WeightQuant,
    ) -> Result<Arc<dyn ImagePipeline>, String> {
        let dir = resolve_model_dir(model_ref)?;
        let key = format!("{}::{}", dir.display(), quant.as_str());
        if let Some(existing) = self.pipelines.get(&key) {
            return Ok(Arc::clone(existing));
        }
        let pipeline: Arc<dyn ImagePipeline> = Arc::from(open_pipeline_dir(&dir, quant)?);
        self.pipelines.insert(key, Arc::clone(&pipeline));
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
    let pipeline = cache.get_or_load(model_ref, req.quant)?;
    let accel = cache.resolve_backend(req.device.as_deref())?;
    match accel {
        Some((label, backend_arc)) => pipeline.generate(req, Some(&backend_arc), &label),
        None => pipeline.generate(req, None, "cpu"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
