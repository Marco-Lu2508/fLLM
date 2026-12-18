//! Pure-Rust Image & Video Generation (`/v1/images/generations`, `/v1/videos/generations`),
//! Studio Media Gallery (`/api/studio/media`), and Data Recipes (`/api/studio/tune/recipe`).

use super::*;
use axum::extract::Path as AxumPath;
use base64::Engine as _;
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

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

/// `POST /v1/images/generations`: OpenAI-compatible pure-Rust DiT image synthesis (GPU-accelerated when available).
pub(in crate::server) async fn images_generations(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let prompt = body["prompt"].as_str().unwrap_or_default().trim().to_owned();
    if prompt.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "prompt is required");
    }
    let (width, height) = match parse_size(body["size"].as_str(), 512, 512) {
        Ok(dims) => dims,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, &msg),
    };
    let n = body["n"].as_u64().unwrap_or(1).clamp(1, 4) as usize;
    let negative_prompt = body["negative_prompt"].as_str().unwrap_or_default().to_owned();
    let model = body["model"].as_str().map(str::to_owned);
    let device = body["device"].as_str().map(str::to_owned);
    let steps = body["steps"].as_u64().unwrap_or(8).clamp(1, 64) as u32;
    let cfg_scale = body["cfg_scale"].as_f64().unwrap_or(3.5) as f32;
    let shift = body["shift"].as_f64().unwrap_or(3.0) as f32;
    let base_seed = body["seed"].as_u64();
    let response_format = body["response_format"].as_str().unwrap_or("b64_json").to_owned();
    let cache = Arc::clone(&state.diffusion_cache);

    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let mut guard = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut items = Vec::with_capacity(n);
        let created = now_secs();
        for idx in 0..n {
            let seed = base_seed.map(|s| s.wrapping_add(idx as u64));
            let req = crate::diffusion::DiffusionRequest {
                prompt: prompt.clone(),
                negative_prompt: negative_prompt.clone(),
                model: model.clone(),
                device: device.clone(),
                width,
                height,
                frames: 1,
                fps: 1,
                steps,
                cfg_scale,
                shift,
                seed,
            };
            let out = crate::diffusion::generate_with_cache(&req, &mut guard)?;
            let id = format!("img_{}", new_id("gen"));
            let file_name = format!("{id}.png");
            let file_path = media_dir().join(&file_name);
            fs::write(&file_path, &out.preview_png).map_err(|e| format!("save image: {e}"))?;
            let url = format!("/api/studio/media/file/{file_name}");
            let b64 = base64::engine::general_purpose::STANDARD.encode(&out.preview_png);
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
                    "weight_source": out.weight_source,
                    "device": out.device_used,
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
                "weight_source": out.weight_source,
                "device": out.device_used,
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
    })
    .await;

    match res {
        Ok(Ok(payload)) => Json(payload).into_response(),
        Ok(Err(msg)) => api_error(StatusCode::BAD_REQUEST, &msg),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

/// `POST /v1/videos/generations`: Pure-Rust spatio-temporal DiT video synthesis (GPU-accelerated when available).
pub(in crate::server) async fn videos_generations(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let prompt = body["prompt"].as_str().unwrap_or_default().trim().to_owned();
    if prompt.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "prompt is required");
    }
    let (width, height) = match parse_size(body["size"].as_str(), 320, 224) {
        Ok(dims) => dims,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, &msg),
    };
    let frames = body["frames"].as_u64().unwrap_or(12).clamp(2, 64) as u32;
    let fps = body["fps"].as_u64().unwrap_or(12).clamp(1, 60) as u32;
    let steps = body["steps"].as_u64().unwrap_or(6).clamp(1, 64) as u32;
    let negative_prompt = body["negative_prompt"].as_str().unwrap_or_default().to_owned();
    let model = body["model"].as_str().map(str::to_owned);
    let device = body["device"].as_str().map(str::to_owned);
    let cfg_scale = body["cfg_scale"].as_f64().unwrap_or(3.5) as f32;
    let shift = body["shift"].as_f64().unwrap_or(3.0) as f32;
    let seed = body["seed"].as_u64();
    let cache = Arc::clone(&state.diffusion_cache);

    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let mut guard = cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let req = crate::diffusion::DiffusionRequest {
            prompt: prompt.clone(),
            negative_prompt: negative_prompt.clone(),
            model,
            device,
            width,
            height,
            frames,
            fps,
            steps,
            cfg_scale,
            shift,
            seed,
        };
        let out = crate::diffusion::generate_with_cache(&req, &mut guard)?;
        let gif = out.gif_bytes.as_deref().ok_or("missing GIF video output")?;
        let avi = out.avi_bytes.as_deref().ok_or("missing AVI video output")?;
        let created = now_secs();
        let id = format!("vid_{}", new_id("gen"));
        let gif_name = format!("{id}.gif");
        let avi_name = format!("{id}.avi");
        let png_name = format!("{id}.png");
        fs::write(media_dir().join(&gif_name), gif).map_err(|e| format!("save gif: {e}"))?;
        fs::write(media_dir().join(&avi_name), avi).map_err(|e| format!("save avi: {e}"))?;
        fs::write(media_dir().join(&png_name), &out.preview_png).map_err(|e| format!("save preview: {e}"))?;

        let gif_url = format!("/api/studio/media/file/{gif_name}");
        let avi_url = format!("/api/studio/media/file/{avi_name}");
        let preview_url = format!("/api/studio/media/file/{png_name}");
        write_meta(
            &id,
            &json!({
                "id": id,
                "kind": "video",
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "width": out.width,
                "height": out.height,
                "frames": out.frames,
                "fps": out.fps,
                "steps": out.steps,
                "seed": out.seed,
                "family": out.family,
                "weight_source": out.weight_source,
                "device": out.device_used,
                "tensors_loaded": out.tensors_loaded,
                "elapsed_ms": out.elapsed_ms,
                "created": created,
                "url": gif_url,
                "avi_url": avi_url,
                "preview_url": preview_url,
                "file": gif_name,
            }),
        );

        let b64_preview = base64::engine::general_purpose::STANDARD.encode(&out.preview_png);
        let b64_gif = base64::engine::general_purpose::STANDARD.encode(gif);
        Ok(json!({
            "created": created,
            "data": [{
                "id": id,
                "url": gif_url,
                "avi_url": avi_url,
                "preview_url": preview_url,
                "b64_preview_png": b64_preview,
                "b64_gif": b64_gif,
                "width": out.width,
                "height": out.height,
                "frames": out.frames,
                "fps": out.fps,
                "seed": out.seed,
                "family": out.family,
                "weight_source": out.weight_source,
                "device": out.device_used,
                "elapsed_ms": out.elapsed_ms,
            }]
        }))
    })
    .await;

    match res {
        Ok(Ok(payload)) => Json(payload).into_response(),
        Ok(Err(msg)) => api_error(StatusCode::BAD_REQUEST, &msg),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

/// `GET /api/studio/media`: list generated media gallery items and supported diffusion checkpoints.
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
            {"id": "builtin-image-flow", "name": "fLLM Built-in Flow DiT (Image)", "kind": "image", "note": "Zero-download pure-Rust Flow Matching preview"},
            {"id": "builtin-video-flow", "name": "fLLM Built-in Flow DiT (Video)", "kind": "video", "note": "Zero-download pure-Rust 3D RoPE GIF + MJPEG AVI synthesis"},
            {"id": "z-image-turbo", "name": "Tongyi-MAI/Z-Image-Turbo (Local GGUF/Safetensors Path)", "kind": "image", "note": "Single-Stream DiT checkpoint path"},
            {"id": "qwen-image-2.1", "name": "Qwen/Qwen-Image-2.1 (Local GGUF/Safetensors Path)", "kind": "image", "note": "DiT image generation checkpoint path"},
            {"id": "ltx-2.5", "name": "Lightricks/LTX-2.5 (Local GGUF/Safetensors Path)", "kind": "video", "note": "Video DiT checkpoint path"}
        ]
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
}
