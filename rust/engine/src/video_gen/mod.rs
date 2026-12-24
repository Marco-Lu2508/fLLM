//! Pure-Rust video generation pipeline (Wan family: Wan2.1-T2V-1.3B, Wan2.2-TI2V-5B, Wan2.2-A14B).
//!
//! Zero placeholder formulas, zero silent fallbacks: if no loadable video checkpoint is supplied
//! or a required component is missing, loading returns an explicit error naming what is missing.

pub mod scheduler;
pub mod video_io;
pub mod wan_formats;
pub mod wan_lora;
pub mod wan_tokenizer;
pub mod wan_transformer;
pub mod wan_vae;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::backend::Backend;
use crate::image_gen::loader::ModelIndex;
use crate::image_gen::ops::{BackendSession, DeviceState, DeviceTracker};
use crate::image_gen::prompt_cache::PromptCache;
use crate::image_gen::t5_encoder::T5Encoder;
use crate::image_gen::{random_seed, resolve_model_target, ImageEngineCache, ResolvedModelTarget, WeightQuant};

use scheduler::{UniPcConfig, UniPcScheduler};
use wan_tokenizer::WanTokenizer;
use wan_transformer::{compute_wan_rope_3d, WanTransformer};
use wan_vae::{WanVae, WanVaeEncoder};

/// Per-stage execution timings returned alongside the generated video.
#[derive(Debug, Clone, Default)]
pub struct VideoStageTimings {
    pub text_encode_ms: f64,
    pub denoise_ms: f64,
    pub vae_decode_ms: f64,
    pub encode_ms: f64,
    pub total_ms: f64,
    /// The picture was decoded in tiles (not part of `stage_ms`).
    pub vae_tiled: bool,
}

impl VideoStageTimings {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "text_encode_ms": self.text_encode_ms,
            "denoise_ms": self.denoise_ms,
            "vae_decode_ms": self.vae_decode_ms,
            "encode_ms": self.encode_ms,
            "total_ms": self.total_ms,
        })
    }
}

/// Progress snapshot emitted after each denoising step (and stage boundary).
#[derive(Debug, Clone)]
pub struct VideoProgress {
    pub stage: &'static str,
    pub step: usize,
    pub total_steps: usize,
}

/// Memory plan computed for a specific `(width, height, num_frames)` and weight format.
#[derive(Debug, Clone)]
pub struct VideoMemoryPlan {
    pub weight_quant: WeightQuant,
    pub offload_text_encoder: bool,
    pub offload_transformer: bool,
    pub vae_tiling: bool,
    pub text_encoder_bytes: u64,
    pub transformer_bytes: u64,
    pub vae_bytes: u64,
    pub activation_bytes: u64,
    pub planned_peak_bytes: u64,
}

/// Request parameters for pure-Rust video generation.
#[derive(Debug, Clone)]
pub struct VideoRequest {
    /// Diffusers folder, repository id, or one transformer file (safetensors or GGUF).
    pub model: Option<String>,
    /// The transformer file for the late steps of a Wan2.2 A14B whose first one is `model`.
    pub model_low_noise: Option<String>,
    pub prompt: String,
    pub negative_prompt: String,
    pub width: usize,
    pub height: usize,
    pub num_frames: usize,
    pub fps: u32,
    pub steps: usize,
    pub guidance_scale: f32,
    pub seed: Option<u64>,
    pub quant: Option<WeightQuant>,
    pub response_format: String, // "avi" (MJPEG RIFF AVI) or "apng" (browser-playable animated PNG)
    pub max_sequence_length: usize,
    /// Optional encoded image bytes (PNG/JPEG/WebP) for Wan2.2 TI2V image-to-video conditioning.
    pub image: Option<Vec<u8>>,
    /// Optional First Block Cache threshold (0 < t <= 1). None disables caching (default).
    pub step_cache: Option<f32>,
    /// Optional LoRA adapters (diffusers or ComfyUI `.safetensors`) applied on device without mutating base weights.
    pub loras: Vec<crate::image_gen::lora::LoraSpec>,
}

impl VideoRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.prompt.trim().is_empty() {
            return Err("prompt must not be empty".to_owned());
        }
        if self.width < 16 || self.height < 16 || !self.width.is_multiple_of(16) || !self.height.is_multiple_of(16) {
            return Err(format!(
                "video size {}x{} must be >= 16 and divisible by 16",
                self.width, self.height
            ));
        }
        if self.num_frames == 0 || (self.num_frames > 1 && !(self.num_frames - 1).is_multiple_of(4)) {
            return Err(format!(
                "num_frames ({}) must be 4*k + 1 (e.g., 5, 9, 17, 33, 81)",
                self.num_frames
            ));
        }
        if self.steps == 0 {
            return Err("steps must be >= 1".to_owned());
        }
        if self.fps == 0 || self.fps > 120 {
            return Err(format!("fps ({}) must be in 1..=120", self.fps));
        }
        crate::image_gen::check_step_cache(self.step_cache)?;
        Ok(())
    }
}

/// Output bytes and metadata from a completed video generation request.
#[derive(Debug, Clone)]
pub struct VideoOutput {
    pub bytes: Vec<u8>,
    pub mime_type: &'static str,
    pub container: &'static str,
    pub width: usize,
    pub height: usize,
    pub num_frames: usize,
    pub fps: u32,
    pub seed: u64,
    pub family: &'static str,
    pub weight_quant: String,
    pub device: String,
    pub cpu_fallbacks: Vec<String>,
    pub timings: VideoStageTimings,
    pub plan: VideoMemoryPlan,
    pub steps_reused: u32,
    pub lora_applied: usize,
    pub lora_skipped: Vec<String>,
}

/// Clear error message returned when no loadable video model is configured.
pub fn missing_video_model_error(req_model: Option<&str>) -> String {
    match req_model {
        Some(m) => format!(
            "video model '{m}' is not available locally and no built-in placeholder exists; \
             supply a diffusers Wan checkpoint directory or Hugging Face repo id \
             (e.g. Wan-AI/Wan2.1-T2V-1.3B-Diffusers)"
        ),
        None => "no video model specified and no built-in placeholder exists; \
                 pass 'model' pointing to a Wan diffusers directory or HF repo id \
                 (e.g. Wan-AI/Wan2.1-T2V-1.3B-Diffusers)"
            .to_owned(),
    }
}

/// Generates deterministic standard-normal noise from `seed` (xorshift64* + Box-Muller).
pub fn seeded_gaussian_latents(seed: u64, len: usize) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u64 = || -> u64 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    let mut next_u01 = || -> f64 {
        let u = (next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        u.max(1e-12)
    };
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = next_u01();
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < len {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

/// Common trait implemented by video generation model families (Wan2.1, Wan2.2 TI2V, Wan2.2 A14B).
pub trait VideoPipeline: Send + Sync {
    fn family(&self) -> &'static str;
    fn weight_quant(&self) -> WeightQuant;
    fn plan_memory(
        &self,
        width: usize,
        height: usize,
        num_frames: usize,
        free_bytes: Option<u64>,
    ) -> VideoMemoryPlan;
    #[allow(clippy::too_many_arguments)]
    fn generate(
        &self,
        req: &VideoRequest,
        init_latents: Option<&[f32]>,
        device_state: &mut DeviceState,
        tracker: &Mutex<DeviceTracker>,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(VideoProgress),
    ) -> Result<VideoOutput, String>;
    fn release_host_weights(&self) -> usize;
}

/// Pure-Rust Wan pipeline supporting Wan2.1 T2V, Wan2.2 TI2V (5B T2V+I2V), and Wan2.2 A14B (two transformers with `boundary_ratio`).
pub struct WanPipeline {
    tokenizer: WanTokenizer,
    text_encoder: T5Encoder,
    transformer: WanTransformer,
    /// Optional low-noise second transformer for Wan2.2 A14B (`transformer_2`).
    transformer_2: Option<WanTransformer>,
    /// Normalized timestep ratio `[0, 1]` where Wan2.2 A14B switches from `transformer` to `transformer_2` (`0.875`).
    boundary_ratio: Option<f64>,
    /// True for Wan2.2 TI2V (`expand_timesteps = true` in `model_index.json`).
    expand_timesteps: bool,
    vae: WanVae,
    vae_encoder: Option<WanVaeEncoder>,
    scheduler_cfg: UniPcConfig,
    quant: WeightQuant,
    /// Embeddings of the last prompts: the negative prompt is mostly the same one.
    prompts: PromptCache<Vec<f32>>,
}

impl WanPipeline {
    pub fn load_dir(dir: &Path, quant: WeightQuant) -> Result<Self, String> {
        let index = ModelIndex::load(dir)?;
        let _ = index.require_component("tokenizer", None)?;
        let _ = index.require_component("text_encoder", None)?;
        let _ = index.require_component("transformer", None)?;
        let _ = index.require_component("vae", None)?;
        let _ = index.require_component("scheduler", None)?;

        let idx_json = crate::image_gen::loader::read_json(&dir.join("model_index.json"))?;
        let expand_timesteps = idx_json
            .get("expand_timesteps")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let boundary_ratio = idx_json
            .get("boundary_ratio")
            .and_then(serde_json::Value::as_f64);

        let transformer = WanTransformer::load(dir, quant, "wan.tr")?;
        let tr2_dir = dir.join("transformer_2");
        let transformer_2 = if tr2_dir.is_dir() && tr2_dir.join("config.json").is_file() {
            let cfg2 = wan_transformer::WanTransformerConfig::load(&tr2_dir)?;
            let mut store2 = crate::image_gen::loader::TensorStore::open_component(&tr2_dir, "transformer_2")?;
            let m2 = WanTransformer::from_store(&mut store2, cfg2, quant, "wan.tr2")?;
            store2.finish_strict()?;
            Some(m2)
        } else {
            None
        };
        Self::assemble(dir, &dir.join("text_encoder"), quant, transformer, transformer_2, boundary_ratio, expand_timesteps)
    }

    /// One transformer file (two for Wan2.2 A14B). `base` holds tokenizer, VAE and scheduler in the diffusers layout.
    pub fn load_files(file: &Path, low_noise: Option<&Path>, base: &Path, text_encoder: &Path, quant: WeightQuant) -> Result<Self, String> {
        let (family, transformer) = wan_formats::load_wan_transformer_file(file, quant, "wan.tr")?;
        let second = match low_noise {
            Some(path) => {
                let (other, tr) = wan_formats::load_wan_transformer_file(path, quant, "wan.tr2")?;
                if other != family {
                    return Err(format!("'{}' is {}, but '{}' is {}: not the two parts of one model", path.display(), other.as_str(), file.display(), family.as_str()));
                }
                Some(tr)
            }
            None => None,
        };
        let boundary = second.is_some().then_some(wan_formats::A14B_BOUNDARY_RATIO);
        Self::assemble(base, text_encoder, quant, transformer, second, boundary, family.default_expand_timesteps())
    }

    fn assemble(
        base: &Path,
        text_encoder: &Path,
        quant: WeightQuant,
        transformer: WanTransformer,
        transformer_2: Option<WanTransformer>,
        boundary_ratio: Option<f64>,
        expand_timesteps: bool,
    ) -> Result<Self, String> {
        let tokenizer = WanTokenizer::load(&base.join("tokenizer"))?;
        let encoder = T5Encoder::load(text_encoder, quant)?;
        if !encoder.is_umt5() {
            return Err(format!(
                "WanPipeline expected UMT5EncoderModel (per-layer relative_attention_bias) in '{}'",
                text_encoder.display()
            ));
        }
        let vae = WanVae::load_decoder(base)?;
        let vae_encoder = if expand_timesteps { WanVaeEncoder::load(base).ok() } else { None };
        let scheduler_cfg = UniPcConfig::from_dir(&base.join("scheduler"))?;
        Ok(Self {
            tokenizer,
            text_encoder: encoder,
            transformer,
            transformer_2,
            boundary_ratio,
            expand_timesteps,
            vae,
            vae_encoder,
            scheduler_cfg,
            quant,
            prompts: PromptCache::new(),
        })
    }

    /// Attaches a low-noise second transformer (`transformer_2`) and `boundary_ratio` for Wan2.2 A14B.
    pub fn with_second_transformer(mut self, tr2: WanTransformer, boundary_ratio: f64) -> Self {
        self.transformer_2 = Some(tr2);
        self.boundary_ratio = Some(boundary_ratio);
        self
    }

    /// Lower-level generation returning raw `[C, T, H, W]` video tensor (for exact fixture tests).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_raw_with_ids(
        &self,
        pos_ids: &[u32],
        neg_ids: &[u32],
        init_latents: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        steps: usize,
        guidance_scale: f32,
        plan: &VideoMemoryPlan,
        device_state: &mut DeviceState,
        tracker: &Mutex<DeviceTracker>,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(VideoProgress),
    ) -> Result<(Vec<f32>, Vec<f32>, VideoStageTimings), String> {
        let (latents, video, timings, _) = self.generate_raw_with_ids_i2v(
            pos_ids,
            neg_ids,
            init_latents,
            t_lat,
            h_lat,
            w_lat,
            steps,
            guidance_scale,
            None,
            None,
            plan,
            device_state,
            tracker,
            cancel,
            progress,
        )?;
        Ok((latents, video, timings))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_raw_with_ids_i2v(
        &self,
        pos_ids: &[u32],
        neg_ids: &[u32],
        init_latents: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        steps: usize,
        guidance_scale: f32,
        cond_first_frame: Option<&[f32]>,
        step_cache: Option<f32>,
        plan: &VideoMemoryPlan,
        device_state: &mut DeviceState,
        tracker: &Mutex<DeviceTracker>,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(VideoProgress),
    ) -> Result<(Vec<f32>, Vec<f32>, VideoStageTimings, u32), String> {
        crate::image_gen::check_step_cache(step_cache)?;
        let t_total = Instant::now();
        let mut timings = VideoStageTimings::default();

        device_state.begin_request();
        let run = (|| -> Result<(Vec<f32>, Vec<f32>, u32), String> {
            // Stage 1: Text encoding (UMT5-XXL with per-layer bias & padding trimmed/zeroed).
            progress(VideoProgress { stage: "text_encode", step: 0, total_steps: steps });
            let t0 = Instant::now();
            let pad = self.tokenizer.pad_id;
            let pos_mask: Vec<bool> = pos_ids.iter().map(|&id| id != pad).collect();
            let neg_mask: Vec<bool> = neg_ids.iter().map(|&id| id != pad).collect();
            let (pos_emb, neg_emb) = {
                let mut session = BackendSession::new(device_state, tracker);
                // (without room for all, the encoder passes through layer by layer and the image model stays where it is)
                session.set_pass_through(plan.offload_text_encoder);
                let device = tracker.lock().map(|t| t.device_label.clone()).unwrap_or_default();
                let mut encode = |ids: &[u32], mask: &[bool]| -> Result<Arc<Vec<f32>>, String> {
                    if let Some(known) = self.prompts.get(&device, &[ids]) {
                        return Ok(known);
                    }
                    let text = Arc::new(self.text_encoder.encode_masked_with_session(ids, mask, Some(&mut session))?);
                    if tracker.lock().is_ok_and(|t| t.cpu_fallbacks.is_empty()) {
                        self.prompts.put(&device, &[ids], Arc::clone(&text), text.len() * 4);
                    }
                    Ok(text)
                };
                let both = (encode(pos_ids, &pos_mask)?, encode(neg_ids, &neg_mask)?);
                if plan.offload_text_encoder {
                    session.release_prefix("text_encoder_2.");
                    session.release_scratch_prefix("t5_");
                }
                both
            };
            timings.text_encode_ms = t0.elapsed().as_secs_f64() * 1000.0;

            if cancel.load(Ordering::Relaxed) {
                return Err("cancelled by client disconnect".to_owned());
            }

            // Stage 2: Denoising loop with cached 3D RoPE & cached cross-attention K/V for both CFG branches.
            // For Wan2.2 A14B, only ONE transformer (`wan.tr` or `wan.tr2`) is resident on the device at a time.
            let t1 = Instant::now();
            let mut scheduler = UniPcScheduler::new(self.scheduler_cfg.clone());
            scheduler.set_timesteps(steps)?;
            let rope = compute_wan_rope_3d(&self.transformer.config, t_lat, h_lat, w_lat)?;
            let boundary_ts = self
                .boundary_ratio
                .map(|r| r * self.scheduler_cfg.num_train_timesteps as f64);
            let use_cfg = (guidance_scale - 1.0).abs() > 1e-6;
            let mut latents = init_latents.to_vec();
            let hw_lat = h_lat * w_lat;
            let z_dim = self.vae.config.z_dim;
            let pin_first_frame = |buf: &mut [f32], z0: &[f32]| {
                for c in 0..z_dim {
                    let dst = c * t_lat * hw_lat;
                    let src = c * hw_lat;
                    buf[dst..dst + hw_lat].copy_from_slice(&z0[src..src + hw_lat]);
                }
            };
            if let Some(z0) = cond_first_frame {
                if z0.len() != z_dim * hw_lat {
                    return Err(format!(
                        "cond_first_frame expected {} elements, got {}",
                        z_dim * hw_lat,
                        z0.len()
                    ));
                }
                pin_first_frame(&mut latents, z0);
            }
            let [_, ph, pw] = self.transformer.config.patch_size;
            let first_frame_tokens = (h_lat / ph) * (w_lat / pw);
            let mut total_reused = 0u32;

            {
                let mut session = BackendSession::new(device_state, tracker);
                let mut active_idx: usize = 0;
                let mut pos_kv = Some(self.transformer.cache_cross_kv_dev(&mut session, &pos_emb, pos_ids.len())?);
                let mut neg_kv = if use_cfg {
                    Some(self.transformer.cache_cross_kv_dev(&mut session, &neg_emb, neg_ids.len())?)
                } else {
                    None
                };
                let mut pos_sc = crate::image_gen::step_cache::StepCache::new(
                    step_cache,
                    crate::image_gen::step_cache::WAN_SLOTS[0],
                );
                let mut neg_sc = crate::image_gen::step_cache::StepCache::new(
                    step_cache,
                    crate::image_gen::step_cache::WAN_SLOTS[1],
                );

                for step_i in 0..steps {
                    if cancel.load(Ordering::Relaxed) {
                        if let Some(pkv) = pos_kv.take() {
                            pkv.release(&mut session);
                        }
                        if let Some(nkv) = neg_kv.take() {
                            nkv.release(&mut session);
                        }
                        session.release_scratch_prefix("wan_sc");
                        if plan.offload_transformer || self.transformer_2.is_some() {
                            session.release_prefix("wan.tr");
                            session.release_scratch_prefix("wan.tr");
                        }
                        return Err("cancelled by client disconnect".to_owned());
                    }
                    let ts = scheduler.timesteps[step_i] as f32;
                    let want_idx = if self.transformer_2.is_some()
                        && boundary_ts.is_some_and(|b| (ts as f64) < b)
                    {
                        1
                    } else {
                        0
                    };
                    if want_idx != active_idx {
                        // Release the outgoing transformer, its cached cross-KV, and reset both StepCaches
                        // BEFORE uploading the incoming transformer (A14B uses one cache per transformer).
                        if let Some(sc) = pos_sc.as_ref() {
                            total_reused += sc.reused();
                        }
                        if let Some(sc) = neg_sc.as_ref() {
                            total_reused += sc.reused();
                        }
                        session.release_scratch_prefix("wan_sc");
                        pos_sc = crate::image_gen::step_cache::StepCache::new(
                            step_cache,
                            crate::image_gen::step_cache::WAN_SLOTS[0],
                        );
                        neg_sc = crate::image_gen::step_cache::StepCache::new(
                            step_cache,
                            crate::image_gen::step_cache::WAN_SLOTS[1],
                        );
                        if let Some(pkv) = pos_kv.take() {
                            pkv.release(&mut session);
                        }
                        if let Some(nkv) = neg_kv.take() {
                            nkv.release(&mut session);
                        }
                        let old_pfx = if active_idx == 0 { "wan.tr." } else { "wan.tr2." };
                        session.release_prefix(old_pfx);
                        session.release_scratch_prefix(old_pfx);
                        active_idx = want_idx;
                        let active_tr = if active_idx == 1 {
                            self.transformer_2.as_ref().unwrap()
                        } else {
                            &self.transformer
                        };
                        pos_kv = Some(active_tr.cache_cross_kv_dev(&mut session, &pos_emb, pos_ids.len())?);
                        neg_kv = if use_cfg {
                            Some(active_tr.cache_cross_kv_dev(&mut session, &neg_emb, neg_ids.len())?)
                        } else {
                            None
                        };
                    }

                    let active_tr = if active_idx == 1 {
                        self.transformer_2.as_ref().unwrap()
                    } else {
                        &self.transformer
                    };
                    let pkv = pos_kv.as_ref().unwrap();
                    let make_ts_vec = || {
                        let mut ts_vec = vec![ts; rope.tokens];
                        if cond_first_frame.is_some() {
                            for v in ts_vec.iter_mut().take(first_frame_tokens) {
                                *v = 0.0;
                            }
                        }
                        ts_vec
                    };
                    let noise_pos = if self.expand_timesteps {
                        let ts_vec = make_ts_vec();
                        active_tr.forward_dev_expanded_with_cached_kv(
                            &mut session,
                            &latents,
                            t_lat,
                            h_lat,
                            w_lat,
                            &ts_vec,
                            &rope,
                            pkv,
                            pos_sc.as_mut(),
                        )?
                    } else {
                        active_tr.forward_dev_with_cached_kv(
                            &mut session,
                            &latents,
                            t_lat,
                            h_lat,
                            w_lat,
                            ts,
                            &rope,
                            pkv,
                            pos_sc.as_mut(),
                        )?
                    };
                    let noise_pred = if let Some(ref nkv) = neg_kv {
                        let noise_neg = if self.expand_timesteps {
                            let ts_vec = make_ts_vec();
                            active_tr.forward_dev_expanded_with_cached_kv(
                                &mut session,
                                &latents,
                                t_lat,
                                h_lat,
                                w_lat,
                                &ts_vec,
                                &rope,
                                nkv,
                                neg_sc.as_mut(),
                            )?
                        } else {
                            active_tr.forward_dev_with_cached_kv(
                                &mut session,
                                &latents,
                                t_lat,
                                h_lat,
                                w_lat,
                                ts,
                                &rope,
                                nkv,
                                neg_sc.as_mut(),
                            )?
                        };
                        noise_neg
                            .iter()
                            .zip(noise_pos.iter())
                            .map(|(&un, &co)| un + guidance_scale * (co - un))
                            .collect()
                    } else {
                        noise_pos
                    };
                    latents = scheduler.step(&noise_pred, &latents)?;
                    if let Some(z0) = cond_first_frame {
                        pin_first_frame(&mut latents, z0);
                    }
                    progress(VideoProgress {
                        stage: "denoise",
                        step: step_i + 1,
                        total_steps: steps,
                    });
                }

                if let Some(sc) = pos_sc.as_ref() {
                    total_reused += sc.reused();
                }
                if let Some(sc) = neg_sc.as_ref() {
                    total_reused += sc.reused();
                }
                session.release_scratch_prefix("wan_sc");
                if let Some(pkv) = pos_kv.take() {
                    pkv.release(&mut session);
                }
                if let Some(nkv) = neg_kv.take() {
                    nkv.release(&mut session);
                }
                if plan.offload_transformer || self.transformer_2.is_some() {
                    session.release_prefix("wan.tr");
                    session.release_scratch_prefix("wan.tr");
                }
            }
            timings.denoise_ms = t1.elapsed().as_secs_f64() * 1000.0;

            if cancel.load(Ordering::Relaxed) {
                return Err("cancelled by client disconnect".to_owned());
            }

            // Stage 3: Causal 3D VAE decode (temporal chunk-by-chunk + optional spatial tiling).
            progress(VideoProgress { stage: "vae_decode", step: steps, total_steps: steps });
            let t2 = Instant::now();
            let video = {
                let mut session = BackendSession::new(device_state, tracker);
                // (one piece without seams is worth an upload of what makes room for it)
                let need = self.vae.decode_bytes(h_lat, w_lat);
                for other in ["text_encoder_2.", "wan.tr"] {
                    if session.free_bytes_for_large_buffers().is_some_and(|free| need > free) {
                        session.release_prefix(other);
                    }
                }
                let (v, tiled) = self.vae.decode_dev(&mut session, &latents, t_lat, h_lat, w_lat, plan.vae_tiling)?;
                timings.vae_tiled = tiled;
                session.release_prefix("wan_vae.");
                v
            };
            timings.vae_decode_ms = t2.elapsed().as_secs_f64() * 1000.0;

            Ok((latents, video, total_reused))
        })();

        // Always reclaim unused scratch & RoPE buffers on both Ok and Err exit paths.
        // On error, also reclaim any buffer whose host handle was dropped mid-step (matching z_image/flux).
        if run.is_err() {
            device_state.reclaim_lost();
        }
        device_state.end_request();
        timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let (latents, video, total_reused) = run?;
        Ok((latents, video, timings, total_reused))
    }
}

impl VideoPipeline for WanPipeline {
    fn family(&self) -> &'static str {
        if self.transformer_2.is_some() {
            "wan2.2-a14b"
        } else if self.expand_timesteps {
            "wan2.2-ti2v"
        } else {
            "wan2.1"
        }
    }

    fn weight_quant(&self) -> WeightQuant {
        self.quant
    }

    fn plan_memory(
        &self,
        width: usize,
        height: usize,
        num_frames: usize,
        free_bytes: Option<u64>,
    ) -> VideoMemoryPlan {
        let sf = self.vae.config.scale_factor_spatial;
        let tf = self.vae.config.scale_factor_temporal;
        let h_lat = height / sf;
        let w_lat = width / sf;
        let t_lat = if num_frames <= 1 { 1 } else { (num_frames - 1) / tf + 1 };
        let [pt, ph, pw] = self.transformer.config.patch_size;
        let seq = (t_lat / pt) * (h_lat / ph) * (w_lat / pw);
        let dim = self.transformer.config.dim();
        let ffn = self.transformer.config.ffn_dim;

        let bpe = self.quant.bytes_per_matrix_elem();
        let tr_elems = (self.transformer.config.num_layers as u64)
            * (4 * (dim * dim) as u64 * 2 + 2 * (dim * ffn) as u64);
        // Q4_K Marlin on CUDA stores ~0.63 B/elem (no plain blocks alongside Marlin).
        let tr_bpe = if self.quant == WeightQuant::Q4K { 0.63 } else { bpe };
        let tr_bytes = ((tr_elems as f64) * tr_bpe) as u64;
        let te = &self.text_encoder.config;
        let (d, d_ff) = (te.d_model as u64, te.d_ff as u64);
        // (the embedding table keeps 16 bit)
        let te_layers = te.num_layers as u64 * (4 * d * d + 3 * d * d_ff);
        let te_bytes = (te_layers as f64 * tr_bpe) as u64 + te.vocab_size as u64 * d * 2;
        let vae_bytes = self.vae.estimate_weight_bytes();

        // Activation peak for transformer: ~12 buffers of [seq, dim] + 2 of [seq, ffn_dim] in FP32,
        // plus cached cross-attention K/V for 2 CFG branches (kv_len=512).
        let cross_kv = 2 * (self.transformer.config.num_layers as u64) * 2 * 512 * (dim as u64) * 4;
        let tr_act = (seq as u64) * ((12 * dim + 2 * ffn) as u64) * 4 + cross_kv;
        // Activation peak for tiled single-frame VAE decode + 64 MiB FP16 im2col scratch.
        let vae_tile_h = height.min(self.vae.config.tile_sample_min_height) as u64;
        let vae_tile_w = width.min(self.vae.config.tile_sample_min_width) as u64;
        let vae_act = 6 * (self.vae.config.base_dim as u64) * vae_tile_h * vae_tile_w * 4 + (64u64 << 20);
        let act_peak = tr_act.max(vae_act);

        let full_resident = te_bytes.saturating_add(tr_bytes).saturating_add(vae_bytes).saturating_add(act_peak);
        let offload_te = free_bytes.is_some_and(|f| full_resident.saturating_add(full_resident / 8) > f);
        let offload_tr = free_bytes.is_some_and(|f| tr_bytes.saturating_add(vae_bytes).saturating_add(act_peak) > f);
        let vae_tiling = width > self.vae.config.tile_sample_min_width
            || height > self.vae.config.tile_sample_min_height
            || offload_te;

        let peak_stage = if offload_tr {
            te_bytes.max(tr_bytes.saturating_add(tr_act)).max(vae_bytes.saturating_add(vae_act))
        } else if offload_te {
            te_bytes.max(tr_bytes.saturating_add(tr_act)).max(tr_bytes.saturating_add(vae_bytes).saturating_add(vae_act))
        } else {
            full_resident
        };

        VideoMemoryPlan {
            weight_quant: self.quant,
            offload_text_encoder: offload_te,
            offload_transformer: offload_tr,
            vae_tiling,
            text_encoder_bytes: te_bytes,
            transformer_bytes: tr_bytes,
            vae_bytes,
            activation_bytes: act_peak,
            planned_peak_bytes: peak_stage,
        }
    }

    fn generate(
        &self,
        req: &VideoRequest,
        init_latents: Option<&[f32]>,
        device_state: &mut DeviceState,
        tracker: &Mutex<DeviceTracker>,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(VideoProgress),
    ) -> Result<VideoOutput, String> {
        req.validate()?;
        let sf = self.vae.config.scale_factor_spatial;
        let tf = self.vae.config.scale_factor_temporal;
        let h_lat = req.height / sf;
        let w_lat = req.width / sf;
        let t_lat = if req.num_frames <= 1 { 1 } else { (req.num_frames - 1) / tf + 1 };
        let z_dim = self.vae.config.z_dim;

        let seed = req.seed.unwrap_or_else(random_seed);
        let owned_init;
        let latents = match init_latents {
            Some(l) => l,
            None => {
                owned_init = seeded_gaussian_latents(seed, z_dim * t_lat * h_lat * w_lat);
                &owned_init
            }
        };

        let cond_first_frame: Option<Vec<f32>> = match req.image.as_deref() {
            Some(img_bytes) => {
                let enc = self.vae_encoder.as_ref().ok_or_else(|| {
                    format!(
                        "image-to-video requires a Wan2.2-TI2V model with a VAE encoder (loaded family: {})",
                        self.family()
                    )
                })?;
                let decoded = image::load_from_memory(img_bytes)
                    .map_err(|e| format!("failed to decode input image for I2V: {e}"))?;
                let rgb = if decoded.width() as usize == req.width && decoded.height() as usize == req.height {
                    decoded.to_rgb8()
                } else {
                    decoded
                        .resize_exact(
                            req.width as u32,
                            req.height as u32,
                            image::imageops::FilterType::Triangle,
                        )
                        .to_rgb8()
                };
                let hw = req.height * req.width;
                let mut planar = vec![0.0f32; 3 * hw];
                for y in 0..req.height {
                    for x in 0..req.width {
                        let p = rgb.get_pixel(x as u32, y as u32);
                        let i = y * req.width + x;
                        planar[i] = (p[0] as f32 / 127.5) - 1.0;
                        planar[hw + i] = (p[1] as f32 / 127.5) - 1.0;
                        planar[2 * hw + i] = (p[2] as f32 / 127.5) - 1.0;
                    }
                }
                let (_mean, norm) = {
                    let mut session = BackendSession::new(device_state, tracker);
                    let res = enc.encode_dev(&mut session, &planar, 1, req.height, req.width);
                    session.release_prefix("wan_vae_enc.");
                    res?
                };
                Some(norm)
            }
            None => None,
        };

        let (pos_ids, _) = self.tokenizer.encode(&req.prompt, req.max_sequence_length)?;
        let (neg_ids, _) = self.tokenizer.encode(&req.negative_prompt, req.max_sequence_length)?;

        let (lora_set, lora_report) = wan_lora::WanLoraSet::load_and_validate(
            &req.loras,
            &self.transformer.linear_layers(),
        )?;
        let lora_bytes = lora_set.as_ref().map_or(0, wan_lora::WanLoraSet::device_bytes);
        let lora_arc = lora_set.map(Arc::new);

        // (what this pipeline already holds counts as free: the plan is about all of its parts, minus active LoRA weights)
        let free = {
            let held = device_state.allocated_bytes();
            BackendSession::new(device_state, tracker)
                .free_bytes_for_large_buffers()
                .map(|f| f.saturating_add(held).saturating_sub(lora_bytes))
        };
        let mut plan = self.plan_memory(req.width, req.height, req.num_frames, free);
        let has_lora = lora_arc.is_some();
        let (_, video, mut timings, steps_reused) = wan_lora::with_active_wan_loras(lora_arc, || {
            let res = loop {
                let run = self.generate_raw_with_ids_i2v(
                    &pos_ids,
                    &neg_ids,
                    latents,
                    t_lat,
                    h_lat,
                    w_lat,
                    req.steps,
                    req.guidance_scale,
                    cond_first_frame.as_deref(),
                    req.step_cache,
                    &plan,
                    device_state,
                    tracker,
                    cancel,
                    progress,
                );
                match run {
                    // (the plan is an estimate; the text encoder is the largest part that can make room)
                    Err(e) if !plan.offload_text_encoder && crate::image_gen::is_oom_error(&e) => {
                        tracing::warn!("video: the text encoder leaves the device, no memory beside it: {e}");
                        device_state.release_prefix("text_encoder_2.");
                        plan.offload_text_encoder = true;
                    }
                    done => break done,
                }
            };
            if has_lora {
                BackendSession::new(device_state, tracker).release_prefix("wan_lora.");
            }
            res
        })?;

        let t_enc = Instant::now();
        let actual_frames = 1 + (t_lat - 1) * tf;
        let frames = video_io::tensor_to_rgb_frames(&video, actual_frames, req.height, req.width)?;
        let (bytes, mime_type, container) = match req.response_format.to_ascii_lowercase().as_str() {
            "apng" | "png" => (
                video_io::encode_apng(&frames, req.width as u32, req.height as u32, req.fps)?,
                "image/png",
                "apng",
            ),
            "avi" | "mjpeg" | "" => (
                video_io::encode_mjpeg_avi(&frames, req.width as u32, req.height as u32, req.fps, 90)?,
                "video/x-msvideo",
                "mjpeg-avi",
            ),
            other => {
                return Err(format!(
                    "unsupported video response_format '{other}' (expected 'avi' or 'apng')"
                ));
            }
        };
        timings.encode_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
        timings.total_ms += timings.encode_ms;

        let (device, cpu_fallbacks) = {
            let guard = tracker.lock().map_err(|_| "tracker lock poisoned".to_owned())?;
            (
                guard.device_label.clone(),
                guard.cpu_fallbacks.iter().cloned().collect(),
            )
        };

        Ok(VideoOutput {
            bytes,
            mime_type,
            container,
            width: req.width,
            height: req.height,
            num_frames: actual_frames,
            fps: req.fps,
            seed,
            family: self.family(),
            weight_quant: self.quant.as_str().to_owned(),
            device,
            cpu_fallbacks,
            timings,
            plan,
            steps_reused,
            lora_applied: lora_report.applied,
            lora_skipped: lora_report.skipped,
        })
    }

    fn release_host_weights(&self) -> usize {
        self.text_encoder.release_host_weights()
            + self.transformer.release_host_weights()
            + self
                .transformer_2
                .as_ref()
                .map_or(0, WanTransformer::release_host_weights)
    }
}

/// Opens a Wan diffusers directory after validating `model_index.json`.
pub fn open_video_pipeline_dir(dir: &Path, quant: WeightQuant) -> Result<Box<dyn VideoPipeline>, String> {
    let idx = ModelIndex::load(dir)?;
    let (_, tr_cls) = idx.require_component("transformer", None)?;
    if tr_cls == "WanTransformer3DModel" || idx.require_component("vae", None).is_ok() {
        let p = WanPipeline::load_dir(dir, quant)?;
        return Ok(Box::new(p));
    }
    Err(format!(
        "unsupported video pipeline class '{tr_cls}' in {}",
        dir.display()
    ))
}

/// Where the weights of a video model come from.
#[derive(Debug, Clone, PartialEq, Eq)]
enum VideoFiles {
    Dir(PathBuf),
    File { path: PathBuf, low_noise: Option<PathBuf> },
}

impl VideoFiles {
    fn resolve(model: &str, low_noise: Option<&str>) -> Result<Self, String> {
        let target = |r: &str| resolve_model_target(r).map_err(|e| format!("{}: {e}", missing_video_model_error(Some(r))));
        let low = low_noise.map(str::trim).filter(|s| !s.is_empty()).map(target).transpose()?;
        match (target(model)?, low) {
            (ResolvedModelTarget::Dir(dir), None) => Ok(Self::Dir(dir)),
            (ResolvedModelTarget::File { path, .. }, None) => Ok(Self::File { path, low_noise: None }),
            (ResolvedModelTarget::File { path, .. }, Some(ResolvedModelTarget::File { path: low, .. })) => Ok(Self::File { path, low_noise: Some(low) }),
            _ => Err("model_low_noise is the second file of a Wan2.2 A14B whose first file is `model`; a folder already holds both".to_owned()),
        }
    }

    fn transformer_config(&self) -> Result<wan_transformer::WanTransformerConfig, String> {
        match self {
            Self::Dir(dir) => wan_transformer::WanTransformerConfig::load(&dir.join("transformer")),
            Self::File { path, .. } => wan_formats::inspect_wan_file(path).map(|(_, cfg, ..)| cfg),
        }
    }

    fn open(&self, quant: WeightQuant) -> Result<Box<dyn VideoPipeline>, String> {
        match self {
            Self::Dir(dir) => open_video_pipeline_dir(dir, quant),
            Self::File { path, low_noise } => {
                // (the header is read before anything is fetched: a file of another model fails at once)
                let (family, ..) = wan_formats::inspect_wan_file(path)?;
                let base = wan_formats::fetch_companions(family)?;
                let text_encoder = wan_formats::fetch_text_encoder()?;
                Ok(Box::new(WanPipeline::load_files(path, low_noise.as_deref(), &base, &text_encoder, quant)?))
            }
        }
    }
}

/// The most exact weights whose transformer fits on the device beside the values of this video. Unknown free memory: 16 bit.
fn quant_for(cfg: &wan_transformer::WanTransformerConfig, req: &VideoRequest, free: Option<u64>) -> WeightQuant {
    let Some(free) = free else { return WeightQuant::BF16 };
    let (dim, ffn) = (cfg.dim() as u64, cfg.ffn_dim as u64);
    let elems = cfg.num_layers as u64 * (8 * dim * dim + 2 * dim * ffn);
    let scale = if cfg.in_channels > 16 { 16 } else { 8 };
    let [pt, ph, pw] = cfg.patch_size.map(|p| p as u64);
    let (w, h) = (req.width as u64 / scale / pw, req.height as u64 / scale / ph);
    let tokens = w * h * ((req.num_frames.max(1) as u64 - 1) / 4 + 1).div_ceil(pt);
    let values = tokens * (12 * dim + 2 * ffn) * 4 + cfg.num_layers as u64 * 2 * 2 * 512 * dim * 4;
    let fits = |bytes_per_elem: f64| ((elems as f64 * bytes_per_elem) as u64 + values) as f64 * 1.1 <= free as f64;
    [WeightQuant::BF16, WeightQuant::Q8_0].into_iter().find(|q| fits(q.bytes_per_matrix_elem())).unwrap_or(WeightQuant::Q4K)
}

/// Persistent cache keeping the loaded video pipeline and reusable `DeviceState` across requests.
pub struct VideoEngineCache {
    runtime_backend: Option<Arc<dyn Backend>>,
    loaded_key: Option<(VideoFiles, WeightQuant)>,
    pipeline: Option<Box<dyn VideoPipeline>>,
    device_state: Option<DeviceState>,
}

impl VideoEngineCache {
    pub fn from_runtime_backend(backend: Option<Arc<dyn Backend>>) -> Self {
        Self {
            runtime_backend: backend,
            loaded_key: None,
            pipeline: None,
            device_state: None,
        }
    }

    pub fn unload(&mut self) {
        self.device_state = None;
        self.pipeline = None;
        self.loaded_key = None;
    }

    pub fn is_loaded(&self) -> bool {
        self.pipeline.is_some()
    }
}

/// Runs video generation through `VideoEngineCache`, resolving HF repos or local directories.
pub fn generate_video_with_cache(
    cache: &mut VideoEngineCache,
    req: &VideoRequest,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(VideoProgress),
) -> Result<VideoOutput, String> {
    req.validate()?;
    let model_ref = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| missing_video_model_error(None))?;
    let files = VideoFiles::resolve(model_ref, req.model_low_noise.as_deref())?;
    let (device_label, backend): (String, Arc<dyn Backend>) = match cache.runtime_backend.clone() {
        Some(b) => (b.name().to_owned(), b),
        None => match ImageEngineCache::from_runtime_backend(None).resolve_backend(None)? {
            Some((label, b)) => (label, b),
            None => ("cpu".to_owned(), Arc::new(crate::backend::cpu::CpuBackend::new())),
        },
    };
    let quant = match req.quant {
        Some(q) => q,
        None => {
            let held = cache.device_state.as_ref().map_or(0, DeviceState::allocated_bytes);
            let free = crate::image_gen::device_free_bytes_for_label(&device_label).map(|f| f.saturating_add(held));
            let best = quant_for(&files.transformer_config()?, req, free);
            // (smaller weights that are loaded already stay: loading takes longer than many videos)
            let small_enough = |q: &WeightQuant| q.bytes_per_matrix_elem() <= best.bytes_per_matrix_elem();
            cache.loaded_key.as_ref().filter(|(f, q)| *f == files && small_enough(q)).map_or(best, |(_, q)| *q)
        }
    };
    let key = (files, quant);
    if cache.loaded_key.as_ref() != Some(&key) {
        cache.unload();
        let pipe = key.0.open(quant)?;
        let state = DeviceState::open(Arc::clone(&backend), &device_label)?;
        cache.pipeline = Some(pipe);
        cache.device_state = Some(state);
        cache.loaded_key = Some(key);
    }

    let tracker = Mutex::new(DeviceTracker::new(&device_label));
    let pipe = cache.pipeline.as_ref().ok_or("video pipeline missing")?;
    let state = cache.device_state.as_mut().ok_or("video device state missing")?;
    pipe.generate(req, None, state, &tracker, cancel, progress)
}

#[cfg(test)]
mod wan_tests;
