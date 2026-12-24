//! Pure-Rust Image & Video Generation (`/v1/images/generations`, `/v1/videos/generations`),
//! Studio Media Gallery (`/api/studio/media`), and Data Recipes (`/api/studio/tune/recipe`).

use super::*;
use axum::extract::Path as AxumPath;
use base64::Engine as _;
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

/// Live progress snapshot of the active (or most recent) video generation request.
#[derive(Debug, Clone, Default)]
pub(in crate::server) struct VideoJobStatus {
    pub running: bool,
    pub stage: String,
    pub step: usize,
    pub total_steps: usize,
    pub started_ms: u64,
    pub finished_ms: Option<u64>,
    pub error: Option<String>,
    pub file: Option<String>,
    pub url: Option<String>,
    pub container: Option<String>,
    pub steps_reused: u32,
    pub family: Option<String>,
}

impl VideoJobStatus {
    pub fn to_json(&self) -> Value {
        json!({
            "running": self.running,
            "stage": self.stage,
            "step": self.step,
            "total_steps": self.total_steps,
            "started_ms": self.started_ms,
            "finished_ms": self.finished_ms,
            "error": self.error,
            "file": self.file,
            "url": self.url,
            "container": self.container,
            "steps_reused": self.steps_reused,
            "family": self.family,
        })
    }
}

/// Coordinates per-step progress reporting and explicit cancellation for `/v1/videos/generations`.
#[derive(Default)]
pub(in crate::server) struct VideoJobTracker {
    status: Mutex<VideoJobStatus>,
    cancel: Mutex<Option<Arc<AtomicBool>>>,
}

impl VideoJobTracker {
    pub fn begin(&self, total_steps: usize, cancel: Arc<AtomicBool>) {
        if let Ok(mut c) = self.cancel.lock() {
            *c = Some(cancel);
        }
        if let Ok(mut s) = self.status.lock() {
            *s = VideoJobStatus {
                running: true,
                stage: "loading".to_owned(),
                step: 0,
                total_steps,
                started_ms: now_ms(),
                ..VideoJobStatus::default()
            };
        }
    }

    pub fn update_progress(&self, stage: &str, step: usize, total_steps: usize) {
        if let Ok(mut s) = self.status.lock() {
            s.stage = stage.to_owned();
            s.step = step;
            s.total_steps = total_steps;
        }
    }

    pub fn finish_ok(&self, file: String, url: String, container: &str, steps_reused: u32, family: &str) {
        if let Ok(mut c) = self.cancel.lock() {
            *c = None;
        }
        if let Ok(mut s) = self.status.lock() {
            s.running = false;
            s.stage = "done".to_owned();
            s.step = s.total_steps;
            s.finished_ms = Some(now_ms());
            s.error = None;
            s.file = Some(file);
            s.url = Some(url);
            s.container = Some(container.to_owned());
            s.steps_reused = steps_reused;
            s.family = Some(family.to_owned());
        }
    }

    pub fn finish_err(&self, err: String) {
        if let Ok(mut c) = self.cancel.lock() {
            *c = None;
        }
        if let Ok(mut s) = self.status.lock() {
            s.running = false;
            s.stage = "error".to_owned();
            s.finished_ms = Some(now_ms());
            s.error = Some(err);
        }
    }

    pub fn request_cancel(&self) -> bool {
        if let Ok(c) = self.cancel.lock() {
            if let Some(flag) = c.as_ref() {
                flag.store(true, Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    pub fn snapshot(&self) -> VideoJobStatus {
        self.status
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn media_dir() -> PathBuf {
    let dir = crate::agent_cli::studio_folder().join("media");
    let _ = fs::create_dir_all(&dir);
    dir
}

fn datasets_dir() -> PathBuf {
    let dir = crate::agent_cli::studio_folder().join("datasets");
    let _ = fs::create_dir_all(&dir);
    dir
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn parse_size(raw: Option<&str>, default_w: u32, default_h: u32) -> Result<(u32, u32), String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((default_w, default_h));
    };
    let Some((ws, hs)) = s.split_once('x').or_else(|| s.split_once('X')) else {
        return Err(format!("invalid size '{s}'; expected WIDTHxHEIGHT (e.g. 512x512)"));
    };
    let w: u32 = ws.trim().parse().map_err(|_| format!("invalid width in size '{s}'"))?;
    let h: u32 = hs.trim().parse().map_err(|_| format!("invalid height in size '{s}'"))?;
    if !(64..=2048).contains(&w) || !(64..=2048).contains(&h) {
        return Err("image/video dimensions must be between 64 and 2048".into());
    }
    Ok((w, h))
}

fn safe_filename(name: &str) -> Result<String, String> {
    let clean = name.trim();
    if clean.is_empty()
        || clean.contains('/')
        || clean.contains('\\')
        || clean.contains("..")
        || !clean
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
    {
        return Err("invalid media filename".into());
    }
    Ok(clean.to_owned())
}

fn write_meta(id: &str, meta: &Value) {
    let path = media_dir().join(format!("{id}.meta.json"));
    let _ = fs::write(path, serde_json::to_vec_pretty(meta).unwrap_or_default());
}

/// `POST /v1/images/generations`: OpenAI-compatible pure-Rust image generation using a real diffusers checkpoint.
pub(in crate::server) async fn images_generations(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let prompt = body["prompt"].as_str().unwrap_or_default().trim().to_owned();
    if prompt.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "prompt is required");
    }
    let model = body["model"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    if model.is_none() {
        return api_error(StatusCode::BAD_REQUEST, &crate::image_gen::missing_model_error(None));
    }
    let (width, height) = match parse_size(body["size"].as_str(), 1024, 1024) {
        Ok(dims) => dims,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, &msg),
    };
    let quant = match crate::image_gen::WeightQuant::parse_requested(body["quant"].as_str()) {
        Ok(q) => q,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, &msg),
    };
    let n = body["n"].as_u64().unwrap_or(1).clamp(1, 4) as usize;
    let negative_prompt = body["negative_prompt"].as_str().unwrap_or_default().to_owned();
    let device = body["device"].as_str().map(str::to_owned);
    let steps = body["steps"].as_u64().unwrap_or(8).clamp(1, 64) as u32;
    let cfg_scale = body["cfg_scale"].as_f64().unwrap_or(0.0) as f32;
    let max_sequence_length = body["max_sequence_length"].as_u64().unwrap_or(512).clamp(1, 4096) as usize;
    let base_seed = body["seed"].as_u64();
    // absent, null, false or 0: every step is computed
    let step_cache = match &body["step_cache"] {
        Value::Null | Value::Bool(false) => None,
        v => match v.as_f64() {
            Some(0.0) => None,
            Some(t) => Some(t as f32),
            None => return api_error(StatusCode::BAD_REQUEST, "step_cache must be a number above 0 and at most 1 (0 or absent: off)"),
        },
    };
    if let Err(msg) = crate::image_gen::check_step_cache(step_cache) {
        return api_error(StatusCode::BAD_REQUEST, &msg);
    }
    let text_encoder = body["text_encoder"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let text_encoder_2 = body["text_encoder_2"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let vae = body["vae"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let mut loras = Vec::new();
    if let Some(arr) = body["loras"].as_array() {
        for item in arr {
            if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                loras.push(crate::image_gen::lora::LoraSpec {
                    path: s.to_owned(),
                    strength: 1.0,
                });
            } else if let Some(obj) = item.as_object() {
                let Some(path) = obj
                    .get("path")
                    .or_else(|| obj.get("model"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    return api_error(StatusCode::BAD_REQUEST, "each lora entry must include a non-empty 'path'");
                };
                let strength = obj
                    .get("strength")
                    .or_else(|| obj.get("scale"))
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0) as f32;
                loras.push(crate::image_gen::lora::LoraSpec {
                    path: path.to_owned(),
                    strength,
                });
            } else {
                return api_error(StatusCode::BAD_REQUEST, "each lora entry must be a string or {path, strength}");
            }
        }
    }
    let response_format = body["response_format"].as_str().unwrap_or("b64_json").to_owned();
    let cache = Arc::clone(&state.image_cache);

    let picture = move || -> Result<Value, String> {
        let mut guard = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut items = Vec::with_capacity(n);
        let created = now_secs();
        for idx in 0..n {
            let seed = base_seed.map(|s| s.wrapping_add(idx as u64));
            let req = crate::image_gen::ImageRequest {
                prompt: prompt.clone(),
                negative_prompt: negative_prompt.clone(),
                model: model.clone(),
                device: device.clone(),
                quant,
                width,
                height,
                steps,
                cfg_scale,
                seed,
                max_sequence_length,
                initial_latents: None,
                vae_tile_size: None,
                text_encoder: text_encoder.clone(),
                text_encoder_2: text_encoder_2.clone(),
                vae: vae.clone(),
                loras: loras.clone(),
                step_cache,
            };
            let out = crate::image_gen::generate_with_cache(&req, &mut guard)?;
            let id = format!("img_{}", new_id("gen"));
            let file_name = format!("{id}.png");
            let file_path = media_dir().join(&file_name);
            fs::write(&file_path, &out.png_bytes).map_err(|e| format!("save image: {e}"))?;
            let url = format!("/api/studio/media/file/{file_name}");
            let b64 = base64::engine::general_purpose::STANDARD.encode(&out.png_bytes);
            write_meta(
                &id,
                &json!({
                    "id": id,
                    "kind": "image",
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "width": out.width,
                    "height": out.height,
                    "steps": out.steps,
                    "seed": out.seed,
                    "family": out.family,
                    "model_id": out.model_id,
                    "weight_source": out.weight_source,
                    "weight_quant": out.weight_quant,
                    "files_used": out.files_used,
                    "lora_applied": out.lora_applied,
                    "lora_skipped": out.lora_skipped,
                    "device": out.device_used,
                    "cpu_fallbacks": out.cpu_fallbacks,
                    "text_encoder_offloaded": out.text_encoder_offloaded,
                    "stage_ms": out.stage_ms.to_json(),
                    "steps_reused": out.steps_reused,
                    "tensors_loaded": out.tensors_loaded,
                    "elapsed_ms": out.elapsed_ms,
                    "created": created,
                    "url": url,
                    "file": file_name,
                }),
            );
            let mut obj = json!({
                "url": url,
                "revised_prompt": prompt,
                "seed": out.seed,
                "family": out.family,
                "model_id": out.model_id,
                "weight_source": out.weight_source,
                "weight_quant": out.weight_quant,
                "files_used": out.files_used,
                "lora_applied": out.lora_applied,
                "lora_skipped": out.lora_skipped,
                "device": out.device_used,
                "cpu_fallbacks": out.cpu_fallbacks,
                "text_encoder_offloaded": out.text_encoder_offloaded,
                "stage_ms": out.stage_ms.to_json(),
                "steps_reused": out.steps_reused,
                "tensors_loaded": out.tensors_loaded,
                "elapsed_ms": out.elapsed_ms,
            });
            if response_format != "url" {
                obj["b64_json"] = json!(b64);
            }
            items.push(obj);
        }
        Ok(json!({
            "created": created,
            "data": items,
        }))
    };
    match tokio::task::spawn_blocking(|| crate::image_gen::worker::on_image_thread(picture)).await {
        Ok(Ok(Ok(payload))) => Json(payload).into_response(),
        Ok(Ok(Err(msg))) => api_error(StatusCode::BAD_REQUEST, &msg),
        Ok(Err(e)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

/// Sets `flag` to true if dropped before `disarm()` — used to stop video generation when an HTTP client disconnects.
struct CancelOnDrop {
    flag: Arc<std::sync::atomic::AtomicBool>,
    armed: bool,
}

impl CancelOnDrop {
    fn new(flag: Arc<std::sync::atomic::AtomicBool>) -> Self {
        Self { flag, armed: true }
    }
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// `POST /v1/videos/generations`: pure-Rust video generation using real Wan checkpoints.
/// Writes MJPEG in RIFF AVI (`response_format: "avi"`, default) or browser-playable lossless APNG (`"apng"`).
pub(in crate::server) async fn videos_generations(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let prompt = body["prompt"].as_str().unwrap_or_default().trim().to_owned();
    if prompt.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "prompt is required");
    }
    let model = body["model"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    if model.is_none() {
        return api_error(
            StatusCode::BAD_REQUEST,
            &crate::video_gen::missing_video_model_error(None),
        );
    }
    let (width, height) = match parse_size(body["size"].as_str(), 832, 480) {
        Ok(dims) => dims,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, &msg),
    };
    let quant = match crate::image_gen::WeightQuant::parse_requested(body["quant"].as_str()) {
        Ok(q) => q,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, &msg),
    };
    let negative_prompt = body["negative_prompt"].as_str().unwrap_or_default().to_owned();
    let num_frames = body["num_frames"].as_u64().unwrap_or(17) as usize;
    let fps = body["fps"].as_u64().unwrap_or(16).clamp(1, 120) as u32;
    let steps = body["steps"].as_u64().unwrap_or(20).clamp(1, 100) as usize;
    let guidance_scale = body["guidance"]
        .as_f64()
        .or_else(|| body["guidance_scale"].as_f64())
        .or_else(|| body["cfg_scale"].as_f64())
        .unwrap_or(5.0) as f32;
    let seed = body["seed"].as_u64();
    let step_cache = match &body["step_cache"] {
        Value::Null | Value::Bool(false) => None,
        v => match v.as_f64() {
            Some(0.0) => None,
            Some(t) => Some(t as f32),
            None => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "step_cache must be a number above 0 and at most 1 (0 or absent: off)",
                );
            }
        },
    };
    if let Err(msg) = crate::image_gen::check_step_cache(step_cache) {
        return api_error(StatusCode::BAD_REQUEST, &msg);
    }
    let max_sequence_length = body["max_sequence_length"]
        .as_u64()
        .unwrap_or(512)
        .clamp(1, 512) as usize;
    let response_format = body["response_format"]
        .as_str()
        .unwrap_or("avi")
        .to_ascii_lowercase();
    let image = match body["image"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            let b64 = raw.split_once(',').map_or(raw, |(_, rest)| rest);
            match base64::engine::general_purpose::STANDARD.decode(b64) {
                Ok(bytes) => Some(bytes),
                Err(e) => return api_error(StatusCode::BAD_REQUEST, &format!("invalid base64 image: {e}")),
            }
        }
        None => None,
    };
    let mut loras = Vec::new();
    if let Some(arr) = body["loras"].as_array() {
        for item in arr {
            if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                loras.push(crate::image_gen::lora::LoraSpec {
                    path: s.to_owned(),
                    strength: 1.0,
                });
            } else if let Some(obj) = item.as_object() {
                let Some(path) = obj
                    .get("path")
                    .or_else(|| obj.get("model"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    return api_error(StatusCode::BAD_REQUEST, "each lora entry must include a non-empty 'path'");
                };
                let strength = obj
                    .get("strength")
                    .or_else(|| obj.get("scale"))
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0) as f32;
                loras.push(crate::image_gen::lora::LoraSpec {
                    path: path.to_owned(),
                    strength,
                });
            } else {
                return api_error(StatusCode::BAD_REQUEST, "each lora entry must be a string or {path, strength}");
            }
        }
    }
    let cache = Arc::clone(&state.video_cache);
    let job = Arc::clone(&state.video_job);
    let job_worker = Arc::clone(&job);
    let cancel = Arc::new(AtomicBool::new(false));
    let mut guard_drop = CancelOnDrop::new(Arc::clone(&cancel));
    let cancel_worker = Arc::clone(&cancel);

    let req = crate::video_gen::VideoRequest {
        model,
        model_low_noise: body["model_low_noise"].as_str().map(str::to_owned),
        prompt: prompt.clone(),
        negative_prompt: negative_prompt.clone(),
        width: width as usize,
        height: height as usize,
        num_frames,
        fps,
        steps,
        guidance_scale,
        seed,
        quant,
        // (`url` and `b64_json` say how the file is handed over, not what it is)
        response_format: if matches!(response_format.as_str(), "url" | "b64_json") { "avi".to_owned() } else { response_format.clone() },
        max_sequence_length,
        image,
        step_cache,
        loras,
    };
    if let Err(msg) = req.validate() {
        guard_drop.disarm();
        return api_error(StatusCode::BAD_REQUEST, &msg);
    }

    job.begin(steps, Arc::clone(&cancel));
    let res = tokio::task::spawn_blocking(move || {
        crate::image_gen::worker::on_image_thread(move || -> Result<Value, String> {
            let mut cache_guard = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let out = crate::video_gen::generate_video_with_cache(
                &mut cache_guard,
                &req,
                &cancel_worker,
                &mut |p| {
                    job_worker.update_progress(p.stage, p.step, p.total_steps);
                    if p.stage == "denoise" {
                        tracing::info!(
                            stage = p.stage,
                            step = p.step,
                            total_steps = p.total_steps,
                            "video generation progress"
                        );
                    } else {
                        tracing::info!(stage = p.stage, "video generation stage");
                    }
                },
            )
            .inspect_err(|e| job_worker.finish_err(e.clone()))?;
            let id = format!("vid_{}", new_id("gen"));
            let ext = if out.container == "apng" { "png" } else { "avi" };
            let file_name = format!("{id}.{ext}");
            let file_path = media_dir().join(&file_name);
            fs::write(&file_path, &out.bytes).map_err(|e| {
                let msg = format!("save video: {e}");
                job_worker.finish_err(msg.clone());
                msg
            })?;
            let url = format!("/api/studio/media/file/{file_name}");
            let created = now_secs();
            let meta = json!({
                "id": id,
                "kind": "video",
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "width": out.width,
                "height": out.height,
                "num_frames": out.num_frames,
                "fps": out.fps,
                "steps": steps,
                "steps_reused": out.steps_reused,
                "lora_applied": out.lora_applied,
                "lora_skipped": out.lora_skipped,
                "guidance_scale": guidance_scale,
                "seed": out.seed,
                "family": out.family,
                "container": out.container,
                "mime_type": out.mime_type,
                "weight_quant": out.weight_quant,
                "device": out.device,
                "cpu_fallbacks": out.cpu_fallbacks,
                "stage_ms": out.timings.to_json(),
                "vae_tiling": out.timings.vae_tiled,
                "offload_text_encoder": out.plan.offload_text_encoder,
                "offload_transformer": out.plan.offload_transformer,
                "created": created,
                "url": url,
                "file": file_name,
            });
            write_meta(&id, &meta);
            job_worker.finish_ok(file_name, url, out.container, out.steps_reused, out.family);
            let mut obj = meta.clone();
            if response_format == "b64_json" {
                obj["b64_json"] = json!(base64::engine::general_purpose::STANDARD.encode(&out.bytes));
            }
            Ok(json!({
                "created": created,
                "data": [obj],
            }))
        })
        .unwrap_or_else(Err)
    })
    .await;
    guard_drop.disarm();

    match res {
        Ok(Ok(payload)) => Json(payload).into_response(),
        Ok(Err(msg)) => {
            job.finish_err(msg.clone());
            api_error(StatusCode::BAD_REQUEST, &msg)
        }
        Err(e) => {
            let msg = e.to_string();
            job.finish_err(msg.clone());
            api_error(StatusCode::INTERNAL_SERVER_ERROR, &msg)
        }
    }
}

/// `GET /api/studio/media/video/status`: live per-step progress of the active or most recent video job.
pub(in crate::server) async fn video_job_status(State(state): State<Arc<AppState>>) -> Response {
    Json(state.video_job.snapshot().to_json()).into_response()
}

/// `POST /api/studio/media/video/cancel`: asks the running video generation job to stop cleanly.
pub(in crate::server) async fn video_job_cancel(State(state): State<Arc<AppState>>) -> Response {
    let cancelled = state.video_job.request_cancel();
    Json(json!({ "cancelled": cancelled })).into_response()
}

/// `GET /api/studio/media`: list generated media gallery items and supported real model checkpoints.
pub(in crate::server) async fn list_media() -> Response {
    let dir = media_dir();
    let mut items: Vec<Value> = fs::read_dir(&dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            if !name.ends_with(".meta.json") {
                return None;
            }
            let text = fs::read_to_string(e.path()).ok()?;
            serde_json::from_str::<Value>(&text).ok()
        })
        .collect();
    items.sort_by(|a, b| {
        b["created"]
            .as_u64()
            .unwrap_or(0)
            .cmp(&a["created"].as_u64().unwrap_or(0))
    });
    Json(json!({
        "items": items,
        "presets": [
            {"id": "Tongyi-MAI/Z-Image-Turbo", "name": "Tongyi-MAI/Z-Image-Turbo (Diffusers)", "kind": "image", "note": "Local diffusers directory or Hugging Face repo id"},
            {"id": "jayn7/Z-Image-Turbo-GGUF:z_image_turbo-Q4_K_M.gguf", "name": "Z-Image-Turbo Q4_K_M (GGUF)", "kind": "image", "note": "Single GGUF file + ungated Comfy-Org Qwen3-4B & ae.safetensors defaults"},
            {"id": "Comfy-Org/z_image_turbo:split_files/diffusion_models/z_image_turbo_bf16.safetensors", "name": "Z-Image-Turbo BF16 (ComfyUI safetensors)", "kind": "image", "note": "Single ComfyUI safetensors + ungated defaults"},
            {"id": "city96/FLUX.1-schnell-gguf:flux1-schnell-Q4_K_S.gguf", "name": "FLUX.1-schnell Q4_K_S (GGUF)", "kind": "image", "note": "Single city96 GGUF + ungated CLIP-L, T5-XXL FP8, and ae.safetensors defaults"},
            {"id": "stabilityai/stable-diffusion-xl-base-1.0", "name": "Stable Diffusion XL base 1.0 (Diffusers)", "kind": "image", "note": "About 25 steps, CFG 5 to 7"},
            {"id": "stabilityai/sdxl-turbo:sd_xl_turbo_1.0_fp16.safetensors", "name": "SDXL Turbo (checkpoint)", "kind": "image", "note": "Whole checkpoint in one file; 1 to 4 steps, CFG 1, 512x512"},
            {"id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "name": "Wan2.1-T2V-1.3B (Diffusers)", "kind": "video", "note": "Pure-Rust UMT5-XXL + WanTransformer3DModel + UniPC + causal 3D AutoencoderKLWan (MJPEG AVI or lossless APNG)"},
            {"id": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "name": "Wan2.2-TI2V-5B (Diffusers, T2V + I2V)", "kind": "video", "note": "48-ch residual VAE with first-frame image conditioning (optional start image)"},
            {"id": "Comfy-Org/Wan_2.1_ComfyUI_repackaged:split_files/diffusion_models/wan2.1_t2v_1.3B_bf16.safetensors", "name": "Wan2.1-T2V-1.3B BF16 (ComfyUI safetensors)", "kind": "video", "note": "Single ComfyUI diffusion file"}
        ],
        "defaults": {
            "z_image": {
                "text_encoder": crate::image_gen::DEFAULT_Z_IMAGE_TEXT_ENCODER,
                "vae": crate::image_gen::DEFAULT_Z_IMAGE_VAE
            },
            "flux": {
                "text_encoder": crate::image_gen::DEFAULT_FLUX_CLIP,
                "text_encoder_2": crate::image_gen::DEFAULT_FLUX_T5,
                "vae": crate::image_gen::DEFAULT_FLUX_VAE
            },
            "sdxl": {
                "text_encoder": crate::image_gen::DEFAULT_SDXL_TEXT_ENCODER,
                "text_encoder_2": crate::image_gen::DEFAULT_SDXL_TEXT_ENCODER_2,
                "vae": crate::image_gen::DEFAULT_SDXL_VAE
            }
        },
        "video_supported": true
    }))
    .into_response()
}

/// `GET /api/studio/media/file/{name}`: serves a generated PNG, GIF, or AVI artifact.
pub(in crate::server) async fn get_media_file(AxumPath(name): AxumPath<String>) -> Response {
    let Ok(clean) = safe_filename(&name) else {
        return api_error(StatusCode::BAD_REQUEST, "invalid filename");
    };
    let path = media_dir().join(&clean);
    let Ok(bytes) = fs::read(&path) else {
        return api_error(StatusCode::NOT_FOUND, "media file not found");
    };
    let content_type = if clean.ends_with(".png") {
        "image/png"
    } else if clean.ends_with(".gif") {
        "image/gif"
    } else if clean.ends_with(".avi") {
        "video/x-msvideo"
    } else {
        "application/octet-stream"
    };
    (
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, content_type)],
        bytes,
    )
        .into_response()
}

/// `DELETE /api/studio/media/file/{name}`: removes a generated media item and its metadata.
pub(in crate::server) async fn delete_media_file(AxumPath(name): AxumPath<String>) -> Response {
    let Ok(clean) = safe_filename(&name) else {
        return api_error(StatusCode::BAD_REQUEST, "invalid filename");
    };
    let path = media_dir().join(&clean);
    let _ = fs::remove_file(&path);
    if let Some((stem, _)) = clean.rsplit_once('.') {
        let _ = fs::remove_file(media_dir().join(format!("{stem}.meta.json")));
        if clean.ends_with(".gif") {
            let _ = fs::remove_file(media_dir().join(format!("{stem}.avi")));
            let _ = fs::remove_file(media_dir().join(format!("{stem}.png")));
        }
    }
    Json(json!({"ok": true})).into_response()
}

fn format_recipe_record(format: &str, system_prompt: &str, instruction: &str, response: &str) -> Value {
    match format {
        "alpaca" => json!({
            "instruction": instruction,
            "input": "",
            "output": response,
            "system": system_prompt,
        }),
        "sharegpt" => json!({
            "conversations": [
                {"from": "system", "value": system_prompt},
                {"from": "human", "value": instruction},
                {"from": "gpt", "value": response},
            ]
        }),
        _ => json!({
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": response},
            ]
        }),
    }
}

/// `POST /api/studio/tune/recipe`: Data Recipes converter producing ChatML/Alpaca/ShareGPT `.jsonl` training sets cleanly in pure Rust.
pub(in crate::server) async fn tune_data_recipe(Json(body): Json<Value>) -> Response {
    let format = body["format"].as_str().unwrap_or("chatml").to_ascii_lowercase();
    let system_prompt = body["system"].as_str().unwrap_or("You are a helpful assistant.").to_owned();
    let raw_text = body["text"].as_str().map(str::to_owned);
    let source_path = body["path"].as_str().map(str::trim).filter(|p| !p.is_empty()).map(PathBuf::from);
    let save_name = body["save_as"]
        .as_str()
        .or_else(|| body["save_path"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let mut records = Vec::new();
    if let Some(items) = body["examples"].as_array() {
        for item in items {
            let user = item["user"]
                .as_str()
                .or_else(|| item["instruction"].as_str())
                .unwrap_or_default()
                .trim();
            let assistant = item["assistant"]
                .as_str()
                .or_else(|| item["output"].as_str())
                .unwrap_or_default()
                .trim();
            let sys = item["system"].as_str().unwrap_or(&system_prompt);
            if !user.is_empty() && !assistant.is_empty() {
                records.push(format_recipe_record(&format, sys, user, assistant));
            }
        }
    }

    if records.is_empty() {
        let text = match (raw_text, source_path) {
            (Some(t), _) if !t.trim().is_empty() => t,
            (_, Some(p)) => match fs::read(&p) {
                Ok(bytes) => {
                    let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("document.txt");
                    match super::extract::extract_document(fname, &bytes) {
                        Ok(doc) => doc.text,
                        Err(e) => return api_error(StatusCode::BAD_REQUEST, &format!("cannot read {}: {e}", p.display())),
                    }
                }
                Err(e) => return api_error(StatusCode::BAD_REQUEST, &format!("cannot read {}: {e}", p.display())),
            },
            _ => return api_error(StatusCode::BAD_REQUEST, "provide examples, text, or path to build a dataset recipe"),
        };
        records = build_recipe_records(&text, &format, &system_prompt);
    }

    if records.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "input produced zero training examples");
    }

    let jsonl: String = records
        .iter()
        .filter_map(|v| serde_json::to_string(v).ok())
        .collect::<Vec<_>>()
        .join("\n");

    let saved_path = if let Some(name) = save_name {
        let leaf = std::path::Path::new(&name)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&name);
        let clean = match safe_filename(leaf) {
            Ok(c) => if c.ends_with(".jsonl") { c } else { format!("{c}.jsonl") },
            Err(msg) => return api_error(StatusCode::BAD_REQUEST, &msg),
        };
        let target = datasets_dir().join(clean);
        if let Err(e) = fs::write(&target, &jsonl) {
            return api_error(StatusCode::INTERNAL_SERVER_ERROR, &format!("write dataset failed: {e}"));
        }
        Some(target.to_string_lossy().into_owned())
    } else {
        None
    };

    Json(json!({
        "format": format,
        "examples": records.len(),
        "saved_path": saved_path,
        "preview": records.iter().take(5).collect::<Vec<_>>(),
        "jsonl": jsonl,
    }))
    .into_response()
}

/// `GET /api/studio/tune/datasets`: lists saved `.jsonl` dataset recipes under `~/.fllm/datasets`.
pub(in crate::server) async fn list_datasets() -> Response {
    let dir = datasets_dir();
    let mut files: Vec<Value> = fs::read_dir(&dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            if !name.ends_with(".jsonl") {
                return None;
            }
            let meta = e.metadata().ok()?;
            let examples = fs::read_to_string(e.path())
                .ok()
                .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
                .unwrap_or(0);
            Some(json!({
                "name": name,
                "path": e.path().to_string_lossy().into_owned(),
                "bytes": meta.len(),
                "examples": examples,
            }))
        })
        .collect();
    files.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    Json(json!({ "datasets": files })).into_response()
}

/// `GET /api/studio/tune/datasets/{name}`: downloads a saved `.jsonl` recipe file.
pub(in crate::server) async fn get_dataset_file(AxumPath(name): AxumPath<String>) -> Response {
    let Ok(clean) = safe_filename(&name) else {
        return api_error(StatusCode::BAD_REQUEST, "invalid dataset filename");
    };
    let path = datasets_dir().join(&clean);
    let Ok(bytes) = fs::read(&path) else {
        return api_error(StatusCode::NOT_FOUND, "dataset not found");
    };
    (
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "application/x-ndjson; charset=utf-8")],
        bytes,
    )
        .into_response()
}

/// `DELETE /api/studio/tune/datasets/{name}`: removes a saved `.jsonl` dataset file.
pub(in crate::server) async fn delete_dataset_file(AxumPath(name): AxumPath<String>) -> Response {
    let Ok(clean) = safe_filename(&name) else {
        return api_error(StatusCode::BAD_REQUEST, "invalid dataset filename");
    };
    let _ = fs::remove_file(datasets_dir().join(&clean));
    Json(json!({"ok": true})).into_response()
}

pub fn build_recipe_records(text: &str, format: &str, system_prompt: &str) -> Vec<Value> {
    let mut records = Vec::new();
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return records;
    }
    // Support TSV `user<TAB>assistant` lines when there are no Q:/A: markers and at least one tab pair
    let has_qa_markers = trimmed.contains("\nA:") || trimmed.starts_with("Q:");
    let tab_lines: Vec<(&str, &str)> = if !has_qa_markers {
        trimmed
            .lines()
            .filter_map(|line| {
                let line = line.trim();
                if line.is_empty() {
                    return None;
                }
                line.split_once('\t').map(|(u, a)| (u.trim(), a.trim())).filter(|(u, a)| !u.is_empty() && !a.is_empty())
            })
            .collect()
    } else {
        Vec::new()
    };
    if !tab_lines.is_empty() {
        for (u, a) in tab_lines {
            records.push(format_recipe_record(format, system_prompt, u, a));
        }
        return records;
    }

    for block in trimmed.split("\n\n").map(str::trim).filter(|b| !b.is_empty()) {
        let (instruction, response) = if let Some((q, a)) = block.split_once("\nA:") {
            (q.strip_prefix("Q:").unwrap_or(q).trim(), a.trim())
        } else if let Some((first, rest)) = block.split_once('\n') {
            (first.trim(), rest.trim())
        } else {
            ("Summarize or explain the following knowledge block:", block)
        };
        if instruction.is_empty() || response.is_empty() {
            continue;
        }
        records.push(format_recipe_record(format, system_prompt, instruction, response));
    }
    records
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipe_builder_supports_chatml_alpaca_and_sharegpt() {
        let sample = "Q: What is fLLM?\nA: A pure-Rust local inference engine.\n\nTitle Line\nBody explanation here.";
        let chatml = build_recipe_records(sample, "chatml", "Sys");
        assert_eq!(chatml.len(), 2);
        assert_eq!(chatml[0]["messages"][1]["content"], "What is fLLM?");
        assert_eq!(chatml[0]["messages"][2]["content"], "A pure-Rust local inference engine.");

        let alpaca = build_recipe_records(sample, "alpaca", "Sys");
        assert_eq!(alpaca[1]["instruction"], "Title Line");
        assert_eq!(alpaca[1]["output"], "Body explanation here.");

        let sharegpt = build_recipe_records(sample, "sharegpt", "Sys");
        assert_eq!(sharegpt[0]["conversations"][1]["from"], "human");
    }

    #[test]
    fn recipe_builder_supports_tab_pairs() {
        let sample = "Prompt 1\tAnswer 1\nPrompt 2\tAnswer 2";
        let records = build_recipe_records(sample, "chatml", "Sys");
        assert_eq!(records.len(), 2);
        assert_eq!(records[0]["messages"][1]["content"], "Prompt 1");
        assert_eq!(records[1]["messages"][2]["content"], "Answer 2");
    }

    #[test]
    fn parse_size_and_safe_filename_validate_inputs() {
        assert_eq!(parse_size(Some("640x384"), 512, 512).unwrap(), (640, 384));
        assert!(parse_size(Some("16x16"), 512, 512).is_err());
        assert!(safe_filename("img_123.png").is_ok());
        assert!(safe_filename("../etc/passwd").is_err());
    }

    #[test]
    fn video_job_tracker_tracks_progress_cancel_and_finish() {
        let tracker = VideoJobTracker::default();
        assert!(!tracker.snapshot().running);
        assert!(!tracker.request_cancel());

        let cancel = Arc::new(AtomicBool::new(false));
        tracker.begin(8, Arc::clone(&cancel));
        tracker.update_progress("denoise", 3, 8);
        let snap = tracker.snapshot();
        assert!(snap.running);
        assert_eq!(snap.stage, "denoise");
        assert_eq!(snap.step, 3);
        assert_eq!(snap.total_steps, 8);

        assert!(tracker.request_cancel());
        assert!(cancel.load(Ordering::Relaxed));

        tracker.finish_ok("vid_1.png".into(), "/api/studio/media/file/vid_1.png".into(), "apng", 4, "wan2.1");
        let done = tracker.snapshot();
        assert!(!done.running);
        assert_eq!(done.stage, "done");
        assert_eq!(done.step, 8);
        assert_eq!(done.steps_reused, 4);
        assert_eq!(done.family.as_deref(), Some("wan2.1"));
        assert!(!tracker.request_cancel());

        tracker.begin(4, Arc::new(AtomicBool::new(false)));
        tracker.finish_err("boom".into());
        let err = tracker.snapshot();
        assert!(!err.running);
        assert_eq!(err.stage, "error");
        assert_eq!(err.error.as_deref(), Some("boom"));
    }
}
