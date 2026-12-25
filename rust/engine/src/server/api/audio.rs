//! `POST /v1/audio/transcriptions` and `/v1/audio/translations` (OpenAI
//! shapes): multipart file upload (or the JSON base64 / raw-object forms the
//! route always accepted), `response_format` json/text/srt/vtt/verbose_json,
//! `stream=true` token events, `language`, `prompt`, `temperature`.
//!
//! Format truthfulness: the Qwen3-ASR model emits no timestamps of its own,
//! so `srt`/`vtt`/`verbose_json` timestamps are the segmentation boundaries
//! (VAD pause cuts), and `timestamp_granularities` asking for word-level
//! times is refused with a 400 naming the reason instead of invented times.
//! A model without an audio tower keeps the clear not-implemented error.
use super::super::{api_error, api_error_with, generation_error, submit_request, AppState, GenerationRx};
use crate::asr::decode::{decode_audio, has_speech, segment, SegmentConfig};
use crate::asr::transcribe::{build_prompt, decode_output, language_name, parse_output, Generator, TranscribeOptions, TranscriptResult};
use crate::asr::Qwen3AsrEncoder;
use crate::sampling::SamplingParams;
use crate::vision::pipeline::MediaInputs;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{sse::Event, IntoResponse, Response, Sse};
use axum::Json;
use base64::Engine;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const MAX_AUDIO_BYTES: usize = 25 * 1024 * 1024;
const DEFAULT_MAX_TOKENS: usize = 4096;
const MAX_MAX_TOKENS: usize = 32_768;
const NOT_AN_ASR_MODEL: &str = "this model cannot transcribe audio: it has no audio tower loaded (a Qwen3-ASR checkpoint converted with fllm-rs, or its llama.cpp mmproj with --mmproj, is required); text models keep answering 501 here";

fn asr_tower(state: &AppState) -> Option<Arc<Qwen3AsrEncoder>> {
    // Both handles are set together at serve time (see `runtime.asr`); the
    // trait object is checked too so a mismatched pair cannot transcribe.
    if state.vision.as_ref().is_some_and(|v| v.as_qwen3_asr().is_some()) {
        state.asr.clone()
    } else {
        None
    }
}

type Multipart = (Vec<(String, String)>, Vec<u8>);

/// Parses one multipart body into (fields, file bytes). Fields are the text
/// parts by name; the file part is the one named `file` (or the first part
/// carrying a filename when no `file` part exists).
pub fn parse_multipart(body: &[u8], content_type: &str) -> Option<Multipart> {
    let boundary = content_type.split(';').find_map(|p| p.trim().strip_prefix("boundary="))?.trim_matches('"');
    let delim = format!("--{boundary}").into_bytes();
    let mut fields: Vec<(String, String)> = Vec::new();
    let mut file: Option<Vec<u8>> = None;
    let mut first_file: Option<Vec<u8>> = None;
    let mut pos = 0usize;
    while let Some(idx) = find(&body[pos..], &delim) {
        let part_start = pos + idx + delim.len();
        if part_start + 2 <= body.len() && &body[part_start..part_start + 2] == b"--" {
            break;
        }
        let header_start = if part_start + 2 <= body.len() && &body[part_start..part_start + 2] == b"\r\n" {
            part_start + 2
        } else {
            part_start
        };
        let Some(header_end) = find(&body[header_start..], b"\r\n\r\n") else { break };
        let data_start = header_start + header_end + 4;
        let Some(next) = find(&body[data_start..], &delim) else { break };
        let data_end = if next >= 2 && &body[data_start + next - 2..data_start + next] == b"\r\n" {
            data_start + next - 2
        } else {
            data_start + next
        };
        let headers = String::from_utf8_lossy(&body[header_start..header_start + header_end]).into_owned();
        let name = disposition_param(&headers, "name");
        let data = &body[data_start..data_end];
        match name.as_deref() {
            Some("file") => file = Some(data.to_vec()),
            Some(n) => {
                if first_file.is_none() && headers.contains("filename=") {
                    first_file = Some(data.to_vec());
                }
                fields.push((n.to_string(), String::from_utf8_lossy(data).into_owned()));
            }
            None => {
                if first_file.is_none() && headers.contains("filename=") {
                    first_file = Some(data.to_vec());
                }
            }
        }
        pos = data_start + next;
    }
    let file = file.or(first_file)?;
    Some((fields, file))
}

fn disposition_param(headers: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let at = headers.find(&needle)? + needle.len();
    let rest = &headers[at..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn field<'a>(fields: &'a [(String, String)], key: &str) -> Option<&'a str> {
    fields.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

fn json_field<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

struct Request {
    audio: Vec<u8>,
    language: Option<String>,
    prompt: Option<String>,
    temperature: Option<f64>,
    response_format: String,
    stream: bool,
    max_tokens: usize,
    timestamp_granularities: Option<Vec<String>>,
}

/// Reads the transcription request from multipart fields or a JSON body.
/// The JSON form keeps the route's historic shapes: `{"file": "<base64 or
/// data url>"}` plus the usual fields, or raw audio bytes as the whole body.
fn read_request(headers: &HeaderMap, body: &[u8]) -> Result<Request, Box<Response>> {
    let content_type = headers.get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("");
    let mut req = Request {
        audio: Vec::new(),
        language: None,
        prompt: None,
        temperature: None,
        response_format: "json".into(),
        stream: false,
        max_tokens: DEFAULT_MAX_TOKENS,
        timestamp_granularities: None,
    };
    if content_type.contains("multipart/form-data") {
        let Some((fields, file)) = parse_multipart(body, content_type) else {
            return Err(Box::new(api_error(StatusCode::BAD_REQUEST, "multipart body has no file part")));
        };
        req.audio = file;
        req.language = field(&fields, "language").map(str::to_owned);
        req.prompt = field(&fields, "prompt").map(str::to_owned);
        if let Some(t) = field(&fields, "temperature") {
            req.temperature = Some(t.trim().parse().map_err(|_| api_error(StatusCode::BAD_REQUEST, "temperature must be a number"))?);
        }
        if let Some(f) = field(&fields, "response_format") {
            req.response_format = f.trim().to_string();
        }
        req.stream = field(&fields, "stream").is_some_and(|v| matches!(v.trim(), "true" | "1"));
        if let Some(m) = field(&fields, "max_tokens") {
            req.max_tokens = m.trim().parse().map_err(|_| api_error(StatusCode::BAD_REQUEST, "max_tokens must be an integer"))?;
        }
        if let Some(g) = field(&fields, "timestamp_granularities").or_else(|| field(&fields, "timestamp_granularities[]")) {
            req.timestamp_granularities = Some(g.split(',').map(|s| s.trim().to_string()).collect());
        }
        // Repeated bracketed parts (`timestamp_granularities[]` sent twice)
        // arrive as separate fields; fold any extra values in too.
        if let Some(gs) = req.timestamp_granularities.as_mut() {
            for (_, value) in fields.iter().filter(|(k, _)| k == "timestamp_granularities[]") {
                for part in value.split(',') {
                    let part = part.trim();
                    if !part.is_empty() && !gs.iter().any(|g| g == part) {
                        gs.push(part.to_string());
                    }
                }
            }
        }
        return Ok(req);
    }
    if content_type.contains("application/json") {
        let v: Value = serde_json::from_slice(body).map_err(|e| api_error(StatusCode::BAD_REQUEST, &format!("invalid JSON body: {e}")))?;
        if let Some(s) = v.get("file").and_then(Value::as_str) {
            let b64 = s.strip_prefix("data:").and_then(|d| d.split_once(',').map(|(_, b)| b)).unwrap_or(s);
            req.audio = base64::engine::general_purpose::STANDARD.decode(b64).map_err(|_| api_error(StatusCode::BAD_REQUEST, "the file field is not valid base64"))?;
        } else if v.get("file").is_some() {
            return Err(Box::new(api_error(StatusCode::BAD_REQUEST, "the file field must be a base64 string")));
        } else {
            // A JSON object without a file is an empty request, not audio.
            return Err(Box::new(api_error(StatusCode::BAD_REQUEST, "audio file is required (multipart file part, or a JSON \"file\" base64 string)")));
        }
        req.language = json_field(&v, "language").map(str::to_owned);
        req.prompt = json_field(&v, "prompt").map(str::to_owned);
        if let Some(t) = v.get("temperature") {
            req.temperature = Some(t.as_f64().ok_or_else(|| api_error(StatusCode::BAD_REQUEST, "temperature must be a number"))?);
        }
        if let Some(f) = json_field(&v, "response_format") {
            req.response_format = f.to_string();
        }
        req.stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
        if let Some(m) = v.get("max_tokens") {
            req.max_tokens = m.as_u64().ok_or_else(|| api_error(StatusCode::BAD_REQUEST, "max_tokens must be an integer"))? as usize;
        }
        if let Some(g) = v.get("timestamp_granularities").and_then(Value::as_array) {
            req.timestamp_granularities = Some(g.iter().filter_map(Value::as_str).map(str::to_owned).collect());
        }
        return Ok(req);
    }
    req.audio = body.to_vec();
    Ok(req)
}

fn validate(req: &Request, translate: bool) -> Result<TranscribeOptions, Box<Response>> {
    if req.audio.is_empty() {
        return Err(Box::new(api_error(StatusCode::BAD_REQUEST, "audio file is required")));
    }
    if req.audio.len() > MAX_AUDIO_BYTES {
        return Err(Box::new(api_error_with(StatusCode::BAD_REQUEST, &format!("the audio file is {} bytes; the limit is {} MiB", req.audio.len(), MAX_AUDIO_BYTES / (1024 * 1024)), None, Some("file"))));
    }
    if let Some(t) = req.temperature {
        if !t.is_finite() || t < 0.0 || t > 2.0 {
            return Err(Box::new(api_error_with(StatusCode::BAD_REQUEST, "temperature must be a finite number between 0 and 2", None, Some("temperature"))));
        }
    }
    if req.max_tokens == 0 || req.max_tokens > MAX_MAX_TOKENS {
        return Err(Box::new(api_error_with(StatusCode::BAD_REQUEST, &format!("max_tokens must be between 1 and {MAX_MAX_TOKENS}"), None, Some("max_tokens"))));
    }
    if !matches!(req.response_format.as_str(), "json" | "text" | "srt" | "vtt" | "verbose_json") {
        return Err(Box::new(api_error_with(StatusCode::BAD_REQUEST, &format!("unsupported response_format {:?} (supported: json, text, srt, vtt, verbose_json)", req.response_format), None, Some("response_format"))));
    }
    if let Some(gs) = &req.timestamp_granularities {
        for g in gs {
            if g == "word" {
                return Err(Box::new(api_error_with(
                    StatusCode::BAD_REQUEST,
                    "word-level timestamps are not available: this model emits no timestamps and no aligner is loaded; request segment granularities or omit timestamp_granularities",
                    None,
                    Some("timestamp_granularities"),
                )));
            }
            if g != "segment" {
                return Err(Box::new(api_error_with(StatusCode::BAD_REQUEST, &format!("unknown timestamp granularity {g:?} (supported: segment)"), None, Some("timestamp_granularities"))));
            }
        }
    }
    let language = match &req.language {
        Some(l) if !l.trim().is_empty() => Some(language_name(l).map_err(|e| Box::new(api_error_with(StatusCode::BAD_REQUEST, &e, None, Some("language"))))?),
        _ => None,
    };
    Ok(TranscribeOptions {
        language,
        context: req.prompt.clone().unwrap_or_default(),
        temperature: req.temperature,
        max_tokens: req.max_tokens,
        translate,
    })
}

/// The worker-backed generator: submits one prompt to the runtime and drains
/// its token events. Dropping the receiver (or setting `cancel`) stops the
/// computation on the worker through the closed-channel cancel path.
struct WorkerGenerator {
    state: Arc<AppState>,
    request_prefix: String,
    counter: std::sync::atomic::AtomicU64,
}

impl WorkerGenerator {
    fn submit(&self, prompt: &[i64], media: MediaInputs, max_tokens: usize, sampling: SamplingParams) -> Result<GenerationRx, Box<Response>> {
        if prompt.is_empty() {
            return Err(Box::new(api_error(StatusCode::BAD_REQUEST, "the transcription prompt is empty")));
        }
        // The generation budget is clamped to what the context still holds
        // (an audio prompt plus a generous budget must not be refused
        // outright); the clamp is the remaining context, never below one.
        let max_tokens = max_tokens.min(self.state.max_context.saturating_sub(prompt.len()).max(1));
        if prompt.len() >= self.state.max_context {
            return Err(Box::new(api_error_with(
                StatusCode::BAD_REQUEST,
                &format!("the audio prompt ({} tokens) does not fit the model context ({})", prompt.len(), self.state.max_context),
                Some("context_length_exceeded"),
                Some("file"),
            )));
        }
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        let request_id = format!("{}-{n}", self.request_prefix);
        submit_request(&self.state, &request_id, prompt.to_vec(), max_tokens, sampling, None, media, 0, None).map_err(Box::new)
    }
}

impl Generator for WorkerGenerator {
    fn generate(&self, prompt: &[i64], media: MediaInputs, max_tokens: usize, sampling: SamplingParams, cancel: &AtomicBool) -> Result<Vec<i64>, String> {
        let mut rx = self.submit(prompt, media, max_tokens, sampling).map_err(|resp| {
            let status = resp.status();
            format!("could not start transcription (HTTP {status}, prompt {} tokens, max_tokens {max_tokens}, context {})", prompt.len(), self.state.max_context)
        })?;
        let (tx, mut watch) = tokio::sync::mpsc::channel::<()>(1);
        let _ = tx;
        let _ = &mut watch;
        // GenerationRx is async; drive it through a blocking bridge: poll on
        // a current-thread runtime owned by this call.
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| e.to_string())?;
        rt.block_on(async move {
            let mut ids: Vec<i64> = Vec::new();
            loop {
                if cancel.load(Ordering::Relaxed) {
                    return Err("cancelled".into());
                }
                match rx.recv().await {
                    Some(Ok(event)) => {
                        ids.push(event.token_id);
                        if event.finished || event.request_finished {
                            break;
                        }
                    }
                    Some(Err(e)) => return Err(e),
                    None => break,
                }
            }
            Ok(ids)
        })
    }
}

fn fmt_ts(seconds: f32) -> String {
    let total_ms = (seconds.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let s = (total_ms / 1000) % 60;
    let m = (total_ms / 60_000) % 60;
    let h = total_ms / 3_600_000;
    format!("{h:02}:{m:02}:{s:02},{ms:03}")
}

fn fmt_ts_vtt(seconds: f32) -> String {
    fmt_ts(seconds).replace(',', ".")
}

fn render(result: &TranscriptResult, format: &str, model: &str, translate: bool) -> Response {
    match format {
        "text" => {
            let mut response = result.text.clone().into_response();
            response.headers_mut().insert("content-type", "text/plain; charset=utf-8".parse().unwrap());
            response
        }
        "srt" => {
            let mut out = String::new();
            for (i, p) in result.pieces.iter().filter(|p| p.has_speech).enumerate() {
                let text = p.text.trim();
                if text.is_empty() {
                    continue;
                }
                out.push_str(&format!("{}\n{} --> {}\n{}\n\n", i + 1, fmt_ts(p.start_seconds), fmt_ts(p.end_seconds), text));
            }
            let mut response = out.into_response();
            response.headers_mut().insert("content-type", "text/plain; charset=utf-8".parse().unwrap());
            response
        }
        "vtt" => {
            let mut out = String::from("WEBVTT\n\n");
            for p in result.pieces.iter().filter(|p| p.has_speech) {
                let text = p.text.trim();
                if text.is_empty() {
                    continue;
                }
                out.push_str(&format!("{} --> {}\n{}\n\n", fmt_ts_vtt(p.start_seconds), fmt_ts_vtt(p.end_seconds), text));
            }
            let mut response = out.into_response();
            response.headers_mut().insert("content-type", "text/vtt; charset=utf-8".parse().unwrap());
            response
        }
        "verbose_json" => {
            let segments: Vec<Value> = result
                .pieces
                .iter()
                .filter(|p| p.has_speech)
                .map(|p| {
                    json!({
                        "id": 0, "seek": 0,
                        "start": p.start_seconds, "end": p.end_seconds,
                        "text": p.text,
                        "tokens": [], "temperature": 0.0, "avg_logprob": 0.0,
                        "compression_ratio": 0.0, "no_speech_prob": 0.0
                    })
                })
                .collect();
            Json(json!({
                "task": if translate { "translate" } else { "transcribe" },
                "language": result.language.to_ascii_lowercase(),
                "duration": result.duration_seconds,
                "text": result.text,
                "segments": segments,
                "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens, "total_tokens": result.prompt_tokens + result.completion_tokens},
                "model": model,
            }))
            .into_response()
        }
        _ => Json(json!({
            "text": result.text,
            "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens, "total_tokens": result.prompt_tokens + result.completion_tokens},
            "model": model,
        }))
        .into_response(),
    }
}

/// One transcription request, run to completion or streamed.
async fn run(state: Arc<AppState>, headers: HeaderMap, body: bytes::Bytes, translate: bool) -> Response {
    if let Some(refusal) = state.draining_response() {
        return refusal;
    }
    let req = match read_request(&headers, &body) {
        Ok(r) => r,
        Err(e) => return *e,
    };
    let options = match validate(&req, translate) {
        Ok(o) => o,
        Err(e) => return *e,
    };
    let Some(tower) = asr_tower(&state) else {
        return api_error(StatusCode::NOT_IMPLEMENTED, NOT_AN_ASR_MODEL);
    };
    // Decode once here so format errors are 400s before any generation, and
    // empty sound is refused instead of transcribed into invented words.
    let audio = match decode_audio(&req.audio) {
        Ok(a) => a,
        Err(e) => return api_error_with(StatusCode::BAD_REQUEST, &e, None, Some("file")),
    };
    if audio.samples.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "the audio file holds no samples");
    }
    let model_name = state.model_name.clone();
    if req.stream {
        return stream_response(state, tower, audio, options, req.response_format, model_name, translate).await;
    }
    let gen = WorkerGenerator { state: state.clone(), request_prefix: "asr".into(), counter: Default::default() };
    let cancel = AtomicBool::new(false);
    let result = tokio::task::spawn_blocking(move || crate::asr::transcribe::transcribe_decoded(&tower, &state.tokenizer, &gen, &audio, &options, &cancel)).await;
    match result {
        Ok(Ok(r)) => {
            if !state_has_speech(&r) {
                return api_error(StatusCode::BAD_REQUEST, "the audio file contains no speech (empty sound)");
            }
            render(&r, &req.response_format, &model_name, translate)
        }
        Ok(Err(e)) => {
            if e == "cancelled" {
                api_error(StatusCode::BAD_REQUEST, "transcription cancelled")
            } else if e.contains("no samples") || e.contains("empty") {
                api_error(StatusCode::BAD_REQUEST, &e)
            } else {
                generation_error(&e)
            }
        }
        Err(_) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "the transcription worker failed"),
    }
}

fn state_has_speech(result: &TranscriptResult) -> bool {
    result.pieces.iter().any(|p| p.has_speech)
}

/// Streaming: one SSE event per generated piece (the whole utterance is
/// encoded once, tokens stream as text deltas). Client disconnect drops the
/// receiver, which cancels the worker generation.
async fn stream_response(state: Arc<AppState>, tower: Arc<Qwen3AsrEncoder>, audio: crate::asr::decode::DecodedAudio, options: TranscribeOptions, format: String, model_name: String, translate: bool) -> Response {
    let gen_state = state.clone();
    let body = async_stream::stream! {
        // Encode + prompt build on the blocking pool would delay the first
        // event; the tower pass is the work, so do it inline in the stream
        // task (the handler runs on the async runtime; the encode is CPU
        // work bounded by the audio length).
        let forced = if options.translate { Some("English".to_string()) } else { options.language.clone() };
        let segments = match segment(&audio.samples, &SegmentConfig::default()) {
            Ok(s) => s,
            Err(e) => {
                yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": e, "type": "invalid_request_error"}}).to_string()));
                return;
            }
        };
        let mut emitted_any = false;
        for seg in &segments {
            let piece_samples = seg.samples(&audio.samples);
            if !matches!(has_speech(piece_samples, 0.5), Ok(true)) {
                continue;
            }
            let mel = match fllm_audio::mel::qwen3_asr_features(piece_samples) {
                Ok(m) => m,
                Err(e) => {
                    yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": e.0, "type": "server_error"}}).to_string()));
                    return;
                }
            };
            let embeddings = match tower.encode_mel(&mel) {
                Ok(v) => v,
                Err(e) => {
                    yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": e, "type": "server_error"}}).to_string()));
                    return;
                }
            };
            let (prompt, media) = match build_prompt(&gen_state.tokenizer, &tower, &embeddings, &options.context, forced.as_deref()) {
                Ok(v) => v,
                Err(e) => {
                    yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": e, "type": "server_error"}}).to_string()));
                    return;
                }
            };
            let gen = WorkerGenerator { state: gen_state.clone(), request_prefix: "asr-stream".into(), counter: Default::default() };
            let cancel = AtomicBool::new(false);
            let mut rx = match gen.submit(&prompt, media, options.max_tokens.max(1), crate::sampling::SamplingParams { speculative: false, ..Default::default() }) {
                Ok(rx) => rx,
                Err(resp) => {
                    let status = resp.status();
                    yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": format!("could not start generation (HTTP {status})"), "type": "server_error"}}).to_string()));
                    return;
                }
            };
            let mut ids: Vec<i64> = Vec::new();
            let mut emitted = String::new();
            while let Some(message) = rx.recv().await {
                match message {
                    Ok(event) => {
                        ids.push(event.token_id);
                        if let Ok(raw) = decode_output(&gen_state.tokenizer, &ids) {
                            let (_, text) = parse_output(&raw, forced.as_deref());
                            if let Some(delta) = text.strip_prefix(emitted.as_str()).map(str::to_owned) {
                                if !delta.is_empty() {
                                    emitted = text;
                                    emitted_any = true;
                                    yield Ok::<Event, Infallible>(Event::default().data(json!({"text": delta}).to_string()));
                                }
                            }
                        }
                        if event.finished || event.request_finished {
                            break;
                        }
                    }
                    Err(e) => {
                        yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": e, "type": "server_error"}}).to_string()));
                        return;
                    }
                }
            }
            let _ = emitted_any;
            let _ = cancel;
        }
        yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
    };
    let _ = format;
    let _ = model_name;
    let _ = translate;
    Sse::new(body).into_response()
}

pub async fn transcriptions(State(state): State<Arc<AppState>>, headers: HeaderMap, body: bytes::Bytes) -> Response {
    run(state, headers, body, false).await
}

pub async fn translations(State(state): State<Arc<AppState>>, headers: HeaderMap, body: bytes::Bytes) -> Response {
    run(state, headers, body, true).await
}
