//! `StableDiffusionXLPipeline`: two CLIP text encoders, a UNet and a VAE, from a diffusers folder or a checkpoint in one file.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use crate::backend::cpu::CpuBackend;
use crate::backend::Backend;

use super::clip_encoder::ClipTextEncoder;
use super::formats::UnifiedTensorStore;
use super::loader::{read_json, ModelIndex, TensorStore};
use super::ops::{BackendSession, DeviceState, DeviceTracker};
use super::prompt_cache::PromptCache;
use super::scheduler::DiscreteSchedule;
use super::tokenizer::DiffusersTokenizer;
use super::unet::{SdxlUnet, UnetConfig, UnetSource};
use super::vae::AutoencoderKl;
use super::z_image::{gaussian_latents, pixels_nchw_to_png};
use super::{random_seed, ImageOutput, ImagePipeline, ImageRequest, StageTimings, WeightQuant};

/// Guidance when the request names none (`cfg_scale` 0), as in diffusers. Distilled models work without guidance.
const DEFAULT_GUIDANCE: f32 = 5.0;
/// `scaling_factor` of the SDXL autoencoder; a checkpoint does not contain it.
const VAE_SCALING: f32 = 0.13025;

/// Hidden states of both encoders side by side, and the pooled output of the second one.
type PromptEmbeds = (Vec<f32>, Vec<f32>);

pub struct SdxlPipeline {
    source_label: String,
    model_id: String,
    weight_quant: WeightQuant,
    offload_text_encoder: bool,
    keep_image_model: AtomicBool,
    prompts: PromptCache<PromptEmbeds>,
    pub tokenizers: [DiffusersTokenizer; 2],
    pub text_encoders: [ClipTextEncoder; 2],
    pub unet: SdxlUnet,
    pub vae: AutoencoderKl,
    pub schedule: DiscreteSchedule,
    /// An empty negative prompt is zeros instead of the embedding of an empty text (`force_zeros_for_empty_prompt`).
    pub zero_empty_negative: bool,
    device_state: Mutex<Option<DeviceState>>,
    total_tensors: usize,
    files_used: Vec<String>,
}

/// Files for the parts that a checkpoint does not contain, or that the request replaces.
#[derive(Default)]
pub struct SdxlParts<'a> {
    pub text_encoder: Option<&'a Path>,
    pub text_encoder_2: Option<&'a Path>,
    pub vae: Option<&'a Path>,
}

/// Which parts are inside a file, from its tensor names: `[text_encoder, text_encoder_2, vae]`.
pub fn parts_inside(tensors: &[(String, Vec<usize>)]) -> [bool; 3] {
    [TE1_PREFIX, TE2_PREFIX, VAE_PREFIX].map(|p| tensors.iter().any(|(name, _)| name.starts_with(p)))
}

const TE1_PREFIX: &str = "conditioner.embedders.0.transformer.text_model.";
const TE2_PREFIX: &str = "conditioner.embedders.1.model.";
const VAE_PREFIX: &str = "first_stage_model.";

impl SdxlPipeline {
    pub fn load(dir: &Path, quant: WeightQuant) -> Result<Self, String> {
        Self::load_with_offload(dir, quant, false)
    }

    pub fn load_with_offload(dir: &Path, quant: WeightQuant, offload_text_encoder: bool) -> Result<Self, String> {
        let index = ModelIndex::load(dir)?;
        index.require_component("unet", Some("UNet2DConditionModel"))?;
        index.require_component("text_encoder", Some("CLIPTextModel"))?;
        index.require_component("text_encoder_2", Some("CLIPTextModelWithProjection"))?;
        index.require_component("vae", Some("AutoencoderKL"))?;
        let zero_empty_negative = read_json(&dir.join("model_index.json"))?["force_zeros_for_empty_prompt"].as_bool().unwrap_or(true);
        let tokenizer = |name: &str| DiffusersTokenizer::load(&dir.join(name));
        let tokenizers = [tokenizer("tokenizer")?, tokenizer("tokenizer_2")?];
        let text_encoders = [ClipTextEncoder::load(&dir.join("text_encoder"), quant)?, ClipTextEncoder::load(&dir.join("text_encoder_2"), quant)?];
        let config = UnetConfig::from_json(&read_json(&dir.join("unet/config.json"))?)?;
        let mut store = TensorStore::open_component(&dir.join("unet"), "unet")?;
        let unet = SdxlUnet::load(UnetSource::Diffusers(&mut store), config, quant)?;
        let unet_tensors = store.finish_strict()?;
        let source = dir.display().to_string();
        Self {
            model_id: dir.file_name().and_then(|n| n.to_str()).unwrap_or("sdxl").to_owned(),
            files_used: ["unet", "text_encoder", "text_encoder_2", "vae", "tokenizer", "tokenizer_2"].iter().map(|c| format!("{source}/{c}")).collect(),
            source_label: source,
            weight_quant: quant,
            offload_text_encoder,
            keep_image_model: AtomicBool::new(false),
            prompts: PromptCache::new(),
            tokenizers,
            text_encoders,
            unet,
            vae: AutoencoderKl::load(&dir.join("vae"))?,
            schedule: DiscreteSchedule::load(&dir.join("scheduler/scheduler_config.json"))?,
            zero_empty_negative,
            device_state: Mutex::new(None),
            total_tensors: unet_tensors,
        }
        .checked()
    }

    /// A checkpoint in the original layout of Stability AI, whole or only its UNet; `parts` has the files for the rest.
    pub fn load_file(
        path: &Path,
        label: &str,
        parts: &SdxlParts,
        tokenizers: [DiffusersTokenizer; 2],
        quant: WeightQuant,
        offload_text_encoder: bool,
        files_used: Vec<String>,
    ) -> Result<Self, String> {
        let mut store = UnifiedTensorStore::open_file(path, "unet")?;
        let (mut te1, mut te2) = (store.split_off(TE1_PREFIX, "text_encoder"), store.split_off(TE2_PREFIX, "text_encoder_2"));
        let vae = store.split_off(VAE_PREFIX, "vae");
        // what trainers leave in their files; two of them are marks of how the model was trained
        let _ = store.split_off("model_ema.", "ema");
        let mut mark = |name: &str| store.remove_optional(name).is_some();
        ["denoiser.sigmas", "betas", "alphas_cumprod", "alphas_cumprod_prev", "edm_mean", "edm_std"].iter().for_each(|n| {
            mark(n);
        });
        let schedule = DiscreteSchedule { v_prediction: mark("v_pred"), zero_snr: mark("ztsnr"), ..DiscreteSchedule::sdxl() };

        let missing = |what: &str| format!("'{}' has no {what}, and none was given", path.display());
        let first = match parts.text_encoder {
            Some(file) => ClipTextEncoder::load_single_file(file, quant, None)?,
            None if te1.is_empty() => return Err(missing("text encoder")),
            None => {
                let encoder = ClipTextEncoder::load_ldm_hf(&mut te1, "", quant, false)?;
                te1.finish_strict()?;
                encoder
            }
        };
        let second = match parts.text_encoder_2 {
            Some(file) => ClipTextEncoder::load_single_file(file, quant, None)?,
            None if te2.is_empty() => return Err(missing("second text encoder (is it a refiner?)")),
            None => {
                let encoder = ClipTextEncoder::load_ldm_openclip(&mut te2, "", quant, false)?;
                te2.finish_strict()?;
                encoder
            }
        };
        let mut vae = match parts.vae {
            Some(file) => AutoencoderKl::load_single_file(file, None)?,
            None if vae.is_empty() => return Err(missing("VAE")),
            None => AutoencoderKl::from_store(vae, None)?,
        };
        vae.config.scaling_factor = VAE_SCALING;
        vae.config.shift_factor = 0.0;
        let config = UnetConfig::from_ldm_shapes(&|name| store.shape_of(name))?;
        let unet = SdxlUnet::load(UnetSource::Ldm(&mut store), config, quant)?;
        let unet_tensors = store.finish_strict()?;
        Self {
            source_label: label.to_owned(),
            model_id: path.file_name().and_then(|n| n.to_str()).unwrap_or("sdxl").to_owned(),
            weight_quant: quant,
            offload_text_encoder,
            keep_image_model: AtomicBool::new(false),
            prompts: PromptCache::new(),
            tokenizers,
            text_encoders: [first, second],
            unet,
            vae,
            schedule,
            zero_empty_negative: true,
            device_state: Mutex::new(None),
            total_tensors: unet_tensors,
            files_used,
        }
        .checked()
    }

    fn checked(mut self) -> Result<Self, String> {
        let [a, b] = &self.text_encoders;
        let (width, cfg) = (a.config.hidden_size + b.config.hidden_size, &self.unet.config);
        if width != cfg.cross_attention_dim || a.config.max_position_embeddings != b.config.max_position_embeddings {
            return Err(format!("the text encoders give {width} values per token, the UNet takes {}", cfg.cross_attention_dim));
        }
        if self.vae.config.latent_channels != cfg.in_channels || cfg.out_channels != cfg.in_channels {
            return Err(format!("the VAE has {} channels, the UNet {} in and {} out", self.vae.config.latent_channels, cfg.in_channels, cfg.out_channels));
        }
        self.total_tensors += a.tensors_loaded + b.tensors_loaded + self.vae.tensors_loaded;
        Ok(self)
    }

    fn embed(&self, prompt: &str, device: &str, tracker: &Mutex<DeviceTracker>, s: &mut BackendSession) -> Result<Arc<PromptEmbeds>, String> {
        let len = self.text_encoders[0].config.max_position_embeddings;
        let ids = [self.tokenizers[0].encode_clip(prompt, len)?, self.tokenizers[1].encode_clip(prompt, len)?];
        let tokens = [&ids[0][..], &ids[1][..]];
        if let Some(known) = self.prompts.get(device, &tokens) {
            return Ok(known);
        }
        let (a, _) = self.text_encoders[0].encode_sdxl_with_session(&ids[0], 0, "text_encoder", Some(s))?;
        let (b, pooled) = self.text_encoders[1].encode_sdxl_with_session(&ids[1], 0, "text_encoder_2", Some(s))?;
        let rows = a.chunks_exact(a.len() / len).zip(b.chunks_exact(b.len() / len));
        let embeds = Arc::new((rows.flat_map(|(a, b)| a.iter().chain(b)).copied().collect::<Vec<f32>>(), pooled));
        // (a result that needed the CPU has to be reported again next time)
        if tracker.lock().is_ok_and(|t| t.cpu_fallbacks.is_empty()) {
            self.prompts.put(device, &tokens, Arc::clone(&embeds), (embeds.0.len() + embeds.1.len()) * 4);
        }
        Ok(embeds)
    }

    /// `(width, height, pixels in [-1, 1] as [3, height, width], seed, operations that ran on the CPU, times)`.
    #[allow(clippy::type_complexity)]
    pub fn generate_pixels_detailed(
        &self,
        req: &ImageRequest,
        backend: Option<&Arc<dyn Backend>>,
        device_label: &str,
    ) -> Result<(u32, u32, Vec<f32>, u64, Vec<String>, StageTimings), String> {
        let total = Instant::now();
        let scale = self.vae.config.scale_factor();
        let (w, h) = (req.width as usize, req.height as usize);
        let multiple = scale << (self.unet.config.block_out_channels.len() - 1);
        if w == 0 || h == 0 || !w.is_multiple_of(multiple) || !h.is_multiple_of(multiple) {
            return Err(format!("width ({w}) and height ({h}) must be multiples of {multiple} for Stable Diffusion XL"));
        }
        if req.step_cache.is_some() {
            return Err("step_cache is not available for Stable Diffusion XL".to_owned());
        }
        let (start_scale, steps) = self.schedule.plan(req.steps as usize)?;
        let seed = req.seed.unwrap_or_else(random_seed);
        let latent_len = self.unet.config.in_channels * (h / scale) * (w / scale);
        let mut latents = match &req.initial_latents {
            Some(given) if given.len() != latent_len => return Err(format!("initial_latents length {} != expected {latent_len}", given.len())),
            Some(given) => given.clone(),
            None => gaussian_latents(seed, latent_len),
        };
        latents.iter_mut().for_each(|v| *v *= start_scale);

        let host: Arc<dyn Backend> = Arc::new(CpuBackend::new());
        let (used, label) = backend.map_or((&host, "cpu"), |b| (b, device_label));
        let tracker = Mutex::new(DeviceTracker::new(label));
        let mut guard = self.device_state.lock().unwrap_or_else(PoisonError::into_inner);
        // (the CPU backend made for this call matches no kept state: without an accelerator nothing is kept)
        if backend.is_none() || guard.as_ref().is_none_or(|st| !st.matches(used, label)) {
            *guard = None;
            *guard = Some(DeviceState::open(Arc::clone(used), label)?);
        }
        let state = guard.as_mut().ok_or("no device")?;
        state.begin_request();
        let run = self.run(req, latents, (h / scale, w / scale), &steps, label, &tracker, &mut BackendSession::new(state, &tracker));
        let _ = state.release_prefix("lora.");
        let _ = state.release_all_scratch();
        if run.is_err() {
            state.reclaim_lost();
        }
        state.end_request();
        if backend.is_none() || run.as_ref().is_err_and(|e| self.offload_text_encoder || super::is_oom_error(e)) {
            *guard = None;
        }
        drop(guard);
        let ((out_h, out_w, pixels), mut times) = run?;
        times.total_ms = total.elapsed().as_millis() as u64;
        Ok((out_w as u32, out_h as u32, pixels, seed, tracker.into_inner().unwrap_or_default().into_fallbacks(), times))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn run(
        &self,
        req: &ImageRequest,
        latents: Vec<f32>,
        (h, w): (usize, usize),
        steps: &[super::scheduler::DiscreteStep],
        device: &str,
        tracker: &Mutex<DeviceTracker>,
        s: &mut BackendSession,
    ) -> Result<((usize, usize, Vec<f32>), StageTimings), String> {
        let mut times = StageTimings::default();
        let keep = self.keep_image_model.load(Ordering::Relaxed);
        let evict = self.offload_text_encoder && !keep;

        let clock = Instant::now();
        if evict {
            s.release_prefix("unet.");
            s.release_prefix("vae.");
        }
        s.set_pass_through(self.offload_text_encoder && keep);
        let guidance = match req.cfg_scale {
            g if g > 0.0 => g,
            // (the distilled models of this family are the ones with this spacing)
            _ if self.schedule.timestep_spacing == "trailing" && !self.schedule.v_prediction => 1.0,
            _ => DEFAULT_GUIDANCE,
        };
        let mut prompts = vec![(self.embed(&req.prompt, device, tracker, s)?, guidance)];
        if guidance > 1.0 {
            let negative = if req.negative_prompt.is_empty() && self.zero_empty_negative {
                Arc::new((vec![0.0; prompts[0].0 .0.len()], vec![0.0; prompts[0].0 .1.len()]))
            } else {
                self.embed(&req.negative_prompt, device, tracker, s)?
            };
            prompts.push((negative, 1.0 - guidance));
        }
        s.set_pass_through(false);
        s.release_scratch_prefix("clip_");
        if self.offload_text_encoder {
            s.release_prefix("text_encoder");
        }
        times.text_encoder_ms = clock.elapsed().as_millis() as u64;

        let clock = Instant::now();
        let scale = self.vae.config.scale_factor();
        let (height, width) = ((h * scale) as f32, (w * scale) as f32);
        // original size, corner of the crop, size of the picture
        let time_ids = [height, width, 0.0, 0.0, height, width];
        let text_len = self.text_encoders[0].config.max_position_embeddings;
        let embeds: Vec<(&[f32], &[f32])> = prompts.iter().map(|(p, _)| (&p.0[..], &p.1[..])).collect();
        let step_times: Vec<f32> = steps.iter().map(|step| step.t).collect();
        let cond = self.unet.condition(&embeds, text_len, &time_ids, &step_times, s)?;
        let n = latents.len();
        let mut x = s.upload_new(&latents)?;
        let mut next = s.alloc_buf(n)?;
        let mut out = s.alloc_buf(prompts.len() * n)?;
        for (at, step) in steps.iter().enumerate() {
            let mut input = s.scratch_buf("un_in", n)?;
            s.zero_dev(&mut input)?;
            s.residual_add_dev(&mut input, &x, n, step.input)?;
            s.zero_dev(&mut next)?;
            s.residual_add_dev(&mut next, &x, n, step.keep)?;
            self.unet.forward(&input, (h, w), at, &cond, &mut out, s)?;
            for (i, (_, weight)) in prompts.iter().enumerate() {
                let one = out.slice(i * n * 4, n * 4).map_err(|e| e.to_string())?;
                s.residual_add_dev(&mut next, &one, n, step.add * weight)?;
            }
            s.return_scratch("un_in", input);
            std::mem::swap(&mut x, &mut next);
        }
        let latents = s.download_f32(&x, n)?;
        for buf in [x, next, out] {
            s.free_buf(buf);
        }
        cond.release(s);
        s.release_scratch_prefix("un_");
        s.release_scratch_prefix("half_range.");
        if evict {
            s.release_prefix("unet.");
        }
        times.transformer_ms = clock.elapsed().as_millis() as u64;

        let clock = Instant::now();
        let picture = self.vae.decode_scaled_with_session_tiled(&latents, h, w, req.vae_tile_size, Some(s), tracker)?;
        times.vae_ms = clock.elapsed().as_millis() as u64;
        Ok((picture, times))
    }
}

impl ImagePipeline for SdxlPipeline {
    fn family(&self) -> &str {
        "sdxl"
    }

    fn source_label(&self) -> &str {
        &self.source_label
    }

    fn tensors_loaded(&self) -> usize {
        self.total_tensors
    }

    fn lora_family(&self) -> super::lora::LoraFamily {
        super::lora::LoraFamily::Sdxl
    }

    fn linear_layers(&self) -> Vec<(String, usize, usize)> {
        self.unet.linears().into_iter().map(|l| (super::lora::normalize_target_key(l.weight.name()), l.weight.cols(), l.weight.rows())).chain(self.unet.conv_layers()).collect()
    }

    fn device_bytes_held(&self) -> u64 {
        self.device_state.lock().ok().and_then(|g| g.as_ref().map(DeviceState::allocated_bytes)).unwrap_or(0)
    }

    fn set_keep_image_model(&self, keep: bool) {
        self.keep_image_model.store(keep, Ordering::Relaxed);
    }

    fn release_device_state(&self) {
        if let Ok(mut g) = self.device_state.lock() {
            *g = None;
        }
    }

    fn generate(&self, req: &ImageRequest, backend: Option<&Arc<dyn Backend>>, device_label: &str) -> Result<ImageOutput, String> {
        let (width, height, pixels, seed, cpu_fallbacks, stage_ms) = self.generate_pixels_detailed(req, backend, device_label)?;
        Ok(ImageOutput {
            png_bytes: pixels_nchw_to_png(&pixels, width, height)?,
            width,
            height,
            steps: req.steps,
            seed,
            family: self.family().to_owned(),
            model_id: self.model_id.clone(),
            weight_source: self.source_label.clone(),
            weight_quant: super::ops::weight_format(&self.unet.linears(), self.weight_quant),
            device_used: device_label.to_owned(),
            cpu_fallbacks,
            text_encoder_offloaded: self.offload_text_encoder,
            elapsed_ms: stage_ms.total_ms,
            steps_reused: stage_ms.steps_reused,
            stage_ms,
            tensors_loaded: self.total_tensors,
            files_used: self.files_used.clone(),
            lora_applied: 0,
            lora_skipped: Vec::new(),
        })
    }
}
