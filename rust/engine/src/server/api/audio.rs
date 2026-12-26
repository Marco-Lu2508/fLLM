//! `POST /v1/audio/transcriptions` (OpenAI shape): multipart file upload
//! (or the JSON base64 / raw-body forms the route always accepted),
//! `response_format` json/text/srt/vtt/verbose_json, `stream=true`
//! transcript events, `language`, `prompt`, `temperature`.
//! The translations route answers 501: Qwen3-ASR is not trained to
//! translate, so it must not return a transcription dressed as a
//! translation (measured in docs/vision-audio.md).
//!
//! Format truthfulness: the Qwen3-ASR model emits no timestamps of its own,
//! so `srt`/`vtt`/`verbose_json` timestamps are the segmentation boundaries
//! (VAD pause cuts), and `timestamp_granularities` asking for word-level
//! times is refused with a 400 naming the reason instead of invented times.
//! A model without an audio tower keeps the clear not-implemented error.
use super::super::{api_error, api_error_with, generation_error, submit_request, AppState, GenerationRx};
use crate::asr::decode::{has_speech, segment, SegmentConfig};
use crate::asr::transcribe::{build_prompt, language_name, sampling_for, Generated, Generator, TranscribeOptions, TranscriptResult};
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

type Multipart = (Vec<(String, String)>, Vec<u8>, String);

/// Parses one multipart body into (fields, file bytes). Fields are the text
/// parts by name; the file part is the one named `file` (or the first part
/// carrying a filename when no `file` part exists).
pub fn parse_multipart(body: &[u8], content_type: &str) -> Option<Multipart> {
    let boundary = content_type.split(';').find_map(|p| p.trim().strip_prefix("boundary="))?.trim_matches('"');
    let delim = format!("--{boundary}").into_bytes();
    let mut fields: Vec<(String, String)> = Vec::new();
    let mut file: Option<Vec<u8>> = None;
    let mut file_type = String::new();
    let mut first_file: Option<Vec<u8>> = None;
    let mut first_file_type = String::new();
    let part_type = |headers: &str| -> String {
        headers.lines().find_map(|line| {
            let (k, v) = line.split_once(':')?;
            (k.trim().eq_ignore_ascii_case("content-type")).then(|| v.trim().to_string())
        }).unwrap_or_default()
    };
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
        let ctype = part_type(&headers);
        match name.as_deref() {
            Some("file") => {
                file = Some(data.to_vec());
                file_type = ctype;
            }
            Some(n) => {
                if first_file.is_none() && headers.contains("filename=") {
                    first_file = Some(data.to_vec());
                    first_file_type = ctype;
                }
                fields.push((n.to_string(), String::from_utf8_lossy(data).into_owned()));
            }
            None => {
                if first_file.is_none() && headers.contains("filename=") {
                    first_file = Some(data.to_vec());
                    first_file_type = ctype;
                }
            }
        }
        pos = data_start + next;
    }
    let (file, file_type) = match (file, first_file) {
        (Some(f), _) => (f, file_type),
        (None, Some(f)) => (f, first_file_type),
        (None, None) => return None,
    };
    Some((fields, file, file_type))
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
    /// The declared raw PCM content type (request or file-part), if any:
    /// rate, channels and byte order are read from it, never assumed.
    raw_content_type: Option<String>,
    language: Option<String>,
    prompt: Option<String>,
    temperature: Option<f64>,
    response_format: String,
    stream: bool,
    max_tokens: usize,
    timestamp_granularities: Option<Vec<String>>,
    include_logprobs: bool,
}

/// Reads the transcription request from multipart fields or a JSON body.
/// The JSON form keeps the route's historic shapes: `{"file": "<base64 or
/// data url>"}` plus the usual fields, or raw audio bytes as the whole body.
fn read_request(headers: &HeaderMap, body: &[u8]) -> Result<Request, Box<Response>> {
    let content_type = headers.get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("");
    let mut req = Request {
        audio: Vec::new(),
        raw_content_type: None,
        language: None,
        prompt: None,
        temperature: None,
        response_format: "json".into(),
        stream: false,
        max_tokens: DEFAULT_MAX_TOKENS,
        timestamp_granularities: None,
        include_logprobs: false,
    };
    if content_type.contains("multipart/form-data") {
        let Some((fields, file, file_type)) = parse_multipart(body, content_type) else {
            return Err(Box::new(api_error(StatusCode::BAD_REQUEST, "multipart body has no file part")));
        };
        req.audio = file;
        if crate::asr::decode::content_type_is_raw_pcm(&file_type) {
            req.raw_content_type = Some(file_type);
        }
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
        if let Some(inc) = field(&fields, "include[]").or_else(|| field(&fields, "include")) {
            if inc.split(',').map(str::trim).any(|v| v == "logprobs") {
                req.include_logprobs = true;
            }
        }
        for (_k, value) in fields.iter().filter(|(k, _)| k == "include[]") {
            if value.trim() == "logprobs" {
                req.include_logprobs = true;
            }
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
        if let Some(inc) = v.get("include").and_then(Value::as_array) {
            if inc.iter().filter_map(Value::as_str).any(|s| s == "logprobs") {
                req.include_logprobs = true;
            }
        }
        if let Some(g) = v.get("timestamp_granularities").and_then(Value::as_array) {
            req.timestamp_granularities = Some(g.iter().filter_map(Value::as_str).map(str::to_owned).collect());
        }
        return Ok(req);
    }
    // The raw body form names PCM in its content type; anything else is
    // refused by the decoder by name.
    if crate::asr::decode::content_type_is_raw_pcm(content_type) {
        req.raw_content_type = Some(content_type.to_string());
    }
    req.audio = body.to_vec();
    Ok(req)
}

fn validate(req: &Request) -> Result<TranscribeOptions, Box<Response>> {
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
        request_logprobs: req.response_format == "verbose_json" || req.include_logprobs,
    })
}

/// The worker-backed generator: submits one prompt to the runtime and drains
/// its token events. Dropping the receiver (or setting `cancel`) stops the
/// computation on the worker through the closed-channel cancel path.
struct WorkerGenerator {
    state: Arc<AppState>,
    request_prefix: String,
}

/// Process-wide counter so request ids never collide between requests.
static ASR_REQUEST_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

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
        let n = ASR_REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let request_id = format!("{}-{n}", self.request_prefix);
        submit_request(&self.state, &request_id, prompt.to_vec(), max_tokens, sampling, None, media, 0, None).map_err(Box::new)
    }
}

impl Generator for WorkerGenerator {
    fn generate(&self, prompt: &[i64], media: MediaInputs, max_tokens: usize, sampling: SamplingParams, cancel: &AtomicBool) -> Result<Generated, String> {
        let mut rx = self.submit(prompt, media, max_tokens, sampling).map_err(|resp| {
            let status = resp.status();
            format!("could not start transcription (HTTP {status}, prompt {} tokens, max_tokens {max_tokens}, context {})", prompt.len(), self.state.max_context)
        })?;
        // GenerationRx is async; drive it through a blocking bridge: poll on
        // a current-thread runtime owned by this call. The wait selects on a
        // watch flag as well as on the receiver, so a client that leaves
        // while the request waits in the queue or in prefill (no token has
        // arrived yet) still stops the work at once: dropping the receiver
        // ends the worker generation through its closed channel.
        // A `watch` channel carries state, not an edge: a cancel that lands
        // before the wait begins is still seen (with `Notify`, a
        // `notify_waiters` that ran before any waiter registered would be
        // lost and the bridge would wait forever). Log-probabilities stay
        // `None` for tokens the runtime did not report; no NaN
        // placeholders are invented.
        let (stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);
        let cancel_ptr = cancel as *const AtomicBool as usize;
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let watcher_done = done.clone();
        let watcher = std::thread::Builder::new()
            .name("asr-cancel-watch".to_string())
            .spawn(move || {
                let flag = unsafe { &*(cancel_ptr as *const AtomicBool) };
                loop {
                    if flag.load(Ordering::Relaxed) {
                        let _ = stop_tx.send(true);
                        return;
                    }
                    if watcher_done.load(Ordering::Relaxed) {
                        let _ = stop_tx.send(true);
                        return;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
            })
            .ok();
        let mut timer = Some(crate::asr::profile::span("prefill"));
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| e.to_string())?;
        let result = rt.block_on(async move {
            let mut ids: Vec<i64> = Vec::new();
            let mut logprobs: Vec<Option<f32>> = Vec::new();
            let mut first = true;
            loop {
                if cancel.load(Ordering::Relaxed) {
                    return Err("cancelled".into());
                }
                let message = tokio::select! {
                    biased;
                    _ = stop_rx.changed() => None,
                    m = rx.recv() => m,
                };
                match message {
                    Some(Ok(event)) => {
                        let _ = first;
                        first = false;
                        if let Some(span) = timer.take() {
                            drop(span);
                        }
                        ids.push(event.token_id);
                        // Log-probabilities stay `None` for tokens the
                        // runtime did not report; no NaN placeholders.
                        logprobs.push(event.logprobs.as_ref().map(|lp| lp.logprob as f32));
                        if event.finished || event.request_finished {
                            break;
                        }
                    }
                    Some(Err(e)) => return Err(e),
                    None => {
                        // The watch fired: either a cancel, or the done
                        // signal after a normal finish. The loop top
                        // re-checks the flag; `stop_rx` already holds the
                        // value, so no wake-up can be lost.
                        if cancel.load(Ordering::Relaxed) {
                            return Err("cancelled".into());
                        }
                        if *stop_rx.borrow() {
                            break;
                        }
                        continue;
                    }
                }
            }
            Ok((ids, logprobs))
        });
        done.store(true, Ordering::Relaxed);
        if let Some(handle) = watcher {
            let _ = handle.join();
        }
        result
    }
}

/// Drops the flag to true, so work that outlives its future stops: a client
/// that has disconnected, or a server that is shutting down, must not leave
/// a blocking transcription running for nobody.
struct CancelGuard {
    flag: Arc<AtomicBool>,
}

impl CancelGuard {
    fn new() -> Self {
        CancelGuard { flag: Arc::new(AtomicBool::new(false)) }
    }
    fn flag(&self) -> Arc<AtomicBool> {
        self.flag.clone()
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.flag.store(true, Ordering::Relaxed);
    }
}

struct StreamJob {
    prompt: Vec<i64>,
    media: MediaInputs,
    audio_tokens: usize,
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

/// The OpenAI token-usage object of the current API reference:
/// `{"type":"tokens","input_tokens","output_tokens","total_tokens",
/// "input_token_details":{"audio_tokens","text_tokens"}}`.
fn usage_json(input_tokens: usize, output_tokens: usize, audio_tokens: usize) -> Value {
    json!({
        "type": "tokens",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_token_details": {
            "audio_tokens": audio_tokens,
            "text_tokens": input_tokens.saturating_sub(audio_tokens),
        },
    })
}

fn render(result: &TranscriptResult, format: &str, model: &str, include_logprobs: bool) -> Response {
    match format {
        "text" => {
            let mut response = result.text.clone().into_response();
            response.headers_mut().insert("content-type", "text/plain; charset=utf-8".parse().unwrap());
            response
        }
        "srt" => {
            let mut out = String::new();
            let mut n = 0usize;
            for p in result.pieces.iter().filter(|p| p.has_speech) {
                let text = p.text.trim();
                if text.is_empty() {
                    continue;
                }
                n += 1;
                out.push_str(&format!("{n}\n{} --> {}\n{}\n\n", fmt_ts(p.start_seconds), fmt_ts(p.end_seconds), text));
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
            let mut segments: Vec<Value> = Vec::new();
            for (id, p) in result.pieces.iter().filter(|p| p.has_speech).enumerate() {
                let mut seg = json!({
                    "id": id, "seek": 0,
                    "start": p.start_seconds, "end": p.end_seconds,
                    "text": p.text,
                    "tokens": [], "temperature": 0.0,
                });
                seg["avg_logprob"] = p.avg_logprob.map_or(Value::Null, |avg| json!(avg));
                seg["compression_ratio"] = Value::Null;
                seg["no_speech_prob"] = Value::Null;
                segments.push(seg);
            }
            let mut body = json!({
                "task": "transcribe",
                "language": result.language.to_ascii_lowercase(),
                "duration": result.duration_seconds,
                "text": result.text,
                "segments": segments,
                "usage": usage_json(result.prompt_tokens, result.completion_tokens, result.audio_tokens),
                "model": model,
            });
            if result.skipped_packets > 0 {
                body["skipped_packets"] = json!(result.skipped_packets);
            }
            if result.truncated {
                body["truncated"] = json!(true);
            }
            Json(body).into_response()
        }
        _ => {
            let mut body = json!({
                "text": result.text,
                "usage": usage_json(result.prompt_tokens, result.completion_tokens, result.audio_tokens),
                "model": model,
            });
            if include_logprobs {
                body["logprobs"] = Value::Array(
                    result.pieces.iter().filter(|p| p.has_speech).flat_map(|p| p.logprobs.iter().enumerate().map(|(i, lp)| { let bytes = p.logprob_bytes.get(i).cloned().unwrap_or_default(); json!({"token": String::from_utf8_lossy(&bytes).into_owned(), "logprob": lp, "bytes": bytes}) })).collect(),
                );
            }
            if result.truncated {
                body["truncated"] = json!(true);
            }
            Json(body).into_response()
        }
    }
}

/// One transcription request, run to completion or streamed. The
/// `translate` flag only selects the route: the translations route
/// answers 501 before any work (Qwen3-ASR transcribes in the spoken
/// language; there is no translation mode to switch on).
async fn run(state: Arc<AppState>, headers: HeaderMap, body: bytes::Bytes, translate: bool) -> Response {
    if let Some(refusal) = state.draining_response() {
        return refusal;
    }
    if translate {
        // Qwen3-ASR is not trained to translate: forced to English on ten
        // German clips it answers in English only four times (see
        // docs/vision-audio.md), so this route must
        // not return a transcription dressed as a translation.
        return api_error(StatusCode::NOT_IMPLEMENTED, "translation is not supported: Qwen3-ASR transcribes in the spoken language and is not trained to translate to English; use /v1/audio/transcriptions");
    }
    let req = match read_request(&headers, &body) {
        Ok(r) => r,
        Err(e) => return *e,
    };
    let _ = translate;
    let options = match validate(&req) {
        Ok(o) => o,
        Err(e) => return *e,
    };
    let Some(tower) = asr_tower(&state) else {
        return api_error(StatusCode::NOT_IMPLEMENTED, NOT_AN_ASR_MODEL);
    };
    // Decode on the blocking pool: a 25 MB file is seconds of CPU work and
    // must not hold an async runtime thread. Format errors are 400s before
    // any generation, and empty sound is refused instead of transcribed
    // into invented words.
    let raw_content_type = req.raw_content_type.clone();
    let raw_bytes = req.audio.clone();
    // The decode runs under the same guard as the tower pass below, so a
    // client that leaves (or a draining server) stops a long file decode
    // between packets instead of after it.
    let decode_guard = CancelGuard::new();
    let decode_cancel = decode_guard.flag();
    let decoded = tokio::task::spawn_blocking(move || crate::asr::decode::decode_audio_as_typed_cancel(&raw_bytes, raw_content_type.as_deref(), Some(&decode_cancel))).await;
    let audio = match decoded {
        Ok(Ok(a)) => a,
        Ok(Err(e)) => {
            if e == "cancelled" {
                return api_error(StatusCode::BAD_REQUEST, "transcription cancelled");
            }
            return api_error_with(StatusCode::BAD_REQUEST, &e, None, Some("file"));
        }
        Err(_) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "the audio decode worker failed"),
    };
    if audio.samples.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "the audio file holds no samples");
    }
    let model_name = state.model_name.clone();
    if req.stream {
        return stream_response(state, tower, audio, options, req.response_format, model_name, req.include_logprobs).await;
    }
    // The guard sets the flag when this future is dropped (client gone, or
    // shutdown); the blocking work, the tower pass and the generation all
    // look at it and stop instead of computing for nobody.
    let guard = CancelGuard::new();
    let cancel = guard.flag();
    let gen = WorkerGenerator { state: state.clone(), request_prefix: "asr".into() };
    let state_tok = state.tokenizer.clone();
    let result = tokio::task::spawn_blocking(move || crate::asr::transcribe::transcribe_decoded(&tower, &state_tok, &gen, &audio, &options, &cancel)).await;
    match result {
        Ok(Ok(r)) => {
            if !state_has_speech(&r) {
                return api_error(StatusCode::BAD_REQUEST, "the audio file contains no speech (empty sound)");
            }
            crate::asr::profile::print_report();
            render(&r, &req.response_format, &model_name, req.include_logprobs)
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

/// Streaming: pieces are prepared on the blocking pool through a channel
/// (VAD, mel, tower, prompt of one piece at a time, at most one piece
/// ahead of the generation that consumes it), so the first token arrives
/// after the first piece instead of after the whole recording, and at
/// most two pieces' embeddings are alive at once. Dropping the stream (a
/// client that leaves) sets the cancel flag through the guard; the
/// encode checks it between chunks and layers, and the token loop
/// selects on the flag through a watcher watch flag. When the server drains,
/// the loop sends an error event instead of a done event with half the
/// text: a cut transcript must not look complete.
async fn stream_response(state: Arc<AppState>, tower: Arc<Qwen3AsrEncoder>, audio: crate::asr::decode::DecodedAudio, options: TranscribeOptions, format: String, _model_name: String, include_logprobs: bool) -> Response {
    if format != "json" {
        return api_error_with(StatusCode::BAD_REQUEST, &format!("stream=true needs response_format json (got {format:?}); streaming text, srt, vtt and verbose_json are not streamed"), None, Some("response_format"));
    }
    let segments = match segment(&audio.samples, &SegmentConfig::default()) {
        Ok(s) => s,
        Err(e) => return api_error_with(StatusCode::BAD_REQUEST, &e, None, Some("file")),
    };
    let guard = CancelGuard::new();
    let cancel = guard.flag();
    let (stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Result<Option<(usize, StreamJob)>, String>>(1);
    {
        let tower = tower.clone();
        let state = state.clone();
        let samples = Arc::new(audio.samples.clone());
        let cancel = cancel.clone();
        let options = options.clone();
        tokio::task::spawn_blocking(move || {
            let forced: Option<String> = crate::asr::transcribe::forced_language(&options).map(str::to_owned);
            for (index, seg) in segments.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    let _ = tx.blocking_send(Err("cancelled".into()));
                    return;
                }
                let piece_samples = seg.samples(&samples);
                if !matches!(has_speech(piece_samples, 0.5), Ok(true)) {
                    continue;
                }
                let timer = crate::asr::profile::span("mel");
                let mel = match fllm_audio::mel::qwen3_asr_features(piece_samples) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = tx.blocking_send(Err(e.0));
                        return;
                    }
                };
                drop(timer);
                let embeddings = match tower.encode_mel_flat_cancel(&mel, Some(cancel.as_ref())) {
                    Ok(e) => e,
                    Err(e) => {
                        let _ = tx.blocking_send(Err(e));
                        return;
                    }
                };
                let (prompt, media) = match build_prompt(&state.tokenizer, &tower, &embeddings, &options.context, forced.as_deref()) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = tx.blocking_send(Err(e));
                        return;
                    }
                };
                let job = StreamJob { prompt, media, audio_tokens: embeddings.len() / tower.cfg.output_dim };
                if tx.blocking_send(Ok(Some((index, job)))).is_err() {
                    return;
                }
            }
            let _ = tx.blocking_send(Ok(None));
        });
    }
    let watch_stop = stop_tx;
    let watch_cancel = cancel.clone();
    let watch_state = state.clone();
    let stream_state = state.clone();
    let stream_options = options.clone();
    let body = async_stream::stream! {
        // The guard lives in the stream: dropping the stream sets the flag.
        let _guard = &guard;
        let mut full_text = String::new();
        let mut total_prompt = 0usize;
        let mut total_audio = 0usize;
        let mut total_completion = 0usize;
        let mut all_logprobs: Vec<Value> = Vec::new();
        let mut draining_hit = false;
        // One piece buffered ahead: the bounded (1) channel parks the
        // producer until this loop takes a job, so the tower of piece
        // n+1 runs while piece n is decoded, never more than one ahead.
        let mut pending: Option<StreamJob> = None;
        'pieces: loop {
            let job = match pending.take() {
                Some(j) => Some(j),
                None => match rx.recv().await {
                    Some(Ok(Some((_, j)))) => Some(j),
                    Some(Ok(None)) => None,
                    Some(Err(e)) => {
                        if e == "cancelled" {
                            return;
                        }
                        yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": e, "type": "invalid_request_error"}}).to_string()));
                        return;
                    }
                    None => None,
                },
            };
            let Some(job) = job else { break 'pieces };
            // The producer already holds piece n+1 (or is computing it)
            // while this piece generates; at most one ahead by the
            // bounded channel.
            let (prompt, media) = (job.prompt, job.media);
            total_prompt += prompt.len();
            total_audio += job.audio_tokens;
            let gen = WorkerGenerator { state: stream_state.clone(), request_prefix: "asr-stream".into() };
            let mut rx_gen = match gen.submit(&prompt, media, stream_options.max_tokens.max(1), sampling_for(&stream_options)) {
                Ok(rx) => rx,
                Err(resp) => {
                    let status = resp.status();
                    yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": format!("could not start generation (HTTP {status})"), "type": "server_error"}}).to_string()));
                    return;
                }
            };
            let mut decoder = crate::asr::transcribe::IncrementalPieceDecoder::new(&stream_state.tokenizer, crate::asr::transcribe::forced_language(&stream_options));
            let mut piece_text = String::new();
            let mut piece_done = false;
            let timer = crate::asr::profile::span("tokens");
            'tokens: loop {
                let message = tokio::select! {
                    biased;
                    _ = stop_rx.changed() => None,
                    m = rx_gen.recv() => m,
                };
                let Some(message) = message else {
                    if stream_state.draining.load(Ordering::Relaxed) {
                        draining_hit = true;
                    }
                    break 'tokens;
                };
                let event = match message {
                    Ok(event) => event,
                    Err(e) => {
                        yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": e, "type": "server_error"}}).to_string()));
                        return;
                    }
                };
                total_completion += 1;
                let delta = match decoder.push(event.token_id) {
                    Ok(d) => d,
                    Err(e) => {
                        yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": e, "type": "server_error"}}).to_string()));
                        return;
                    }
                };
                if !delta.is_empty() {
                    let mut out_delta = String::new();
                    if piece_text.is_empty() && !full_text.is_empty() {
                        let left = full_text.chars().last().unwrap();
                        let right = delta.chars().next().unwrap();
                        if crate::asr::transcribe::needs_space(left, right) {
                            out_delta.push(' ');
                        }
                    }
                    out_delta.push_str(&delta);
                    piece_text.push_str(&delta);
                    full_text.push_str(&out_delta);
                    let mut ev = json!({"type": "transcript.text.delta", "delta": out_delta});
                    if include_logprobs {
                        let lp = event.logprobs.as_ref().map(|l| l.logprob);
                        let bytes = crate::asr::transcribe::token_bytes(&stream_state.tokenizer, event.token_id);
                        let entry = json!({"token": String::from_utf8_lossy(&bytes).into_owned(), "logprob": lp, "bytes": bytes});
                        all_logprobs.push(entry.clone());
                        ev["logprobs"] = json!([entry]);
                    }
                    yield Ok::<Event, Infallible>(Event::default().data(ev.to_string()));
                } else if include_logprobs {
                    if let Some(l) = &event.logprobs {
                        let bytes = crate::asr::transcribe::token_bytes(&stream_state.tokenizer, event.token_id);
                        all_logprobs.push(json!({"token": String::from_utf8_lossy(&bytes).into_owned(), "logprob": l.logprob, "bytes": bytes}));
                    }
                }
                if event.finished || event.request_finished {
                    piece_done = true;
                    break 'tokens;
                }
            }
            drop(timer);
            if draining_hit {
                break 'pieces;
            }
            if !piece_done {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": "the transcription ended before the piece finished", "type": "server_error"}}).to_string()));
                return;
            }
            let tail = match decoder.finish() {
                Ok(t) => t,
                Err(e) => {
                    yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": e, "type": "server_error"}}).to_string()));
                    return;
                }
            };
            if tail.len() > piece_text.len() {
                let rest = &tail[piece_text.len()..];
                if !rest.is_empty() {
                    let mut out_delta = String::new();
                    if piece_text.is_empty() && !full_text.is_empty() {
                        let left = full_text.chars().last().unwrap();
                        let right = rest.chars().next().unwrap();
                        if crate::asr::transcribe::needs_space(left, right) {
                            out_delta.push(' ');
                        }
                    }
                    out_delta.push_str(rest);
                    full_text.push_str(&out_delta);
                    piece_text.push_str(rest);
                    let ev = json!({"type": "transcript.text.delta", "delta": out_delta});
                    yield Ok::<Event, Infallible>(Event::default().data(ev.to_string()));
                }
            }
        }
        if draining_hit {
            yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": "the server is draining: the transcription was cut short", "type": "server_error"}}).to_string()));
            return;
        }
        let mut done = json!({"type": "transcript.text.done", "text": full_text, "usage": usage_json(total_prompt, total_completion, total_audio)});
        if include_logprobs {
            done["logprobs"] = Value::Array(all_logprobs);
        }
        crate::asr::profile::print_report();
        yield Ok::<Event, Infallible>(Event::default().data(done.to_string()));
        yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
    };
    // Watcher: copies cancel/drain into the watch flag so the token loop
    // wakes at once instead of polling. It lives until the stream ends
    // (it exits as soon as the guard flag is set, which the stream drop
    // does) and the flag is sticky state, so a drain that lands before
    // the token loop waits is still seen.
    let _watcher = std::thread::Builder::new().name("asr-stream-watch".to_string()).spawn(move || {
        while !watch_cancel.load(Ordering::Relaxed) {
            if watch_state.draining.load(Ordering::Relaxed) {
                let _ = watch_stop.send(true);
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let _ = watch_stop.send(true);
    }).ok();
    Sse::new(body).into_response()
}

pub async fn transcriptions(State(state): State<Arc<AppState>>, headers: HeaderMap, body: bytes::Bytes) -> Response {
    run(state, headers, body, false).await
}

pub async fn translations(State(state): State<Arc<AppState>>, headers: HeaderMap, body: bytes::Bytes) -> Response {
    run(state, headers, body, true).await
}

#[cfg(test)]
mod render_tests {
    use super::*;
    use crate::asr::transcribe::Piece;

    fn piece(text: &str, start: f32, end: f32, logprob: Option<f32>) -> Piece {
        Piece {
            text: text.into(),
            language: "German".into(),
            start_seconds: start,
            end_seconds: end,
            has_speech: !text.is_empty(),
            avg_logprob: logprob,
            logprobs: logprob.map(|v| vec![Some(f64::from(v))]).unwrap_or_default(),
            logprob_bytes: logprob.map(|_| vec![b"x".to_vec()]).unwrap_or_default(),
            truncated: false,
        }
    }

    fn transcript(pieces: Vec<Piece>) -> TranscriptResult {
        TranscriptResult {
            text: pieces.iter().map(|p| p.text.as_str()).collect::<Vec<_>>().join(" "),
            language: "German".into(),
            pieces,
            audio_tokens: 10,
            skipped_packets: 2,
            truncated: false,
            duration_seconds: 4.0,
            prompt_tokens: 20,
            completion_tokens: 5,
        }
    }

    async fn body_text(resp: Response) -> String {
        String::from_utf8_lossy(&axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap()).into_owned()
    }

    #[tokio::test]
    async fn srt_and_vtt_cues_are_exact_and_numbered() {
        // Deterministic content (scripted pieces built like a scripted
        // Generator would return): cue timestamps, part numbering and
        // text are checked literally. An empty piece produces no cue.
        let r = transcript(vec![
            piece("Hallo Welt.", 0.0, 1.5, Some(-0.5)),
            piece("", 1.5, 2.0, None),
            piece("Zweite Zeile.", 2.0, 3.25, Some(-1.0)),
        ]);
        let srt = body_text(render(&r, "srt", "m", false)).await;
        assert_eq!(srt, "1\n00:00:00,000 --> 00:00:01,500\nHallo Welt.\n\n2\n00:00:02,000 --> 00:00:03,250\nZweite Zeile.\n\n", "srt: {srt}");
        let vtt = body_text(render(&r, "vtt", "m", false)).await;
        assert_eq!(vtt, "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHallo Welt.\n\n00:00:02.000 --> 00:00:03.250\nZweite Zeile.\n\n", "vtt: {vtt}");
    }

    #[tokio::test]
    async fn verbose_json_usage_and_logprobs_shapes() {
        // Usage follows the OpenAI tokens shape; verbose_json carries the
        // real segment mean and the skipped-packet count; include=
        // logprobs carries the pieces' own token entries.
        let r = transcript(vec![piece("Hallo Welt.", 0.0, 1.5, Some(-0.5)), piece("Zweite Zeile.", 2.0, 3.25, Some(-1.0))]);
        let v: Value = serde_json::from_str(&body_text(render(&r, "verbose_json", "m", false)).await).unwrap();
        assert_eq!(v["usage"], json!({"type": "tokens", "input_tokens": 20, "output_tokens": 5, "total_tokens": 25, "input_token_details": {"audio_tokens": 10, "text_tokens": 10}}));
        assert_eq!(v["skipped_packets"], json!(2));
        assert_eq!(v["segments"][0]["avg_logprob"], json!(-0.5));
        assert_eq!(v["segments"][1]["avg_logprob"], json!(-1.0));
        let j: Value = serde_json::from_str(&body_text(render(&r, "json", "m", true)).await).unwrap();
        assert_eq!(j["usage"]["type"], json!("tokens"));
        assert_eq!(j["logprobs"], json!([{"token": "x", "logprob": -0.5, "bytes": [120]}, {"token": "x", "logprob": -1.0, "bytes": [120]}]));
        let j2: Value = serde_json::from_str(&body_text(render(&r, "json", "m", false)).await).unwrap();
        assert!(j2.get("logprobs").is_none(), "logprobs only when included: {j2}");
    }
}

#[cfg(test)]
mod cancel_watch_tests {
    /// The cancel bridge must see a flag that was set before the wait
    /// began: the watcher is started, the flag is set immediately, and
    /// only then does the select wait on the watch channel. With an
    /// edge-triggered `Notify` the early `notify_waiters` would be lost
    /// and this select would hang; the watch channel holds the state.
    /// The receiver is a channel that never produces, standing in for a
    /// worker still in its queue.
    #[tokio::test]
    async fn cancel_set_before_the_wait_is_not_lost() {
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);
        let watcher_flag = flag.clone();
        let watcher = std::thread::Builder::new()
            .name("asr-cancel-watch-test".to_string())
            .spawn(move || {
                while !watcher_flag.load(std::sync::atomic::Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                let _ = stop_tx.send(true);
            })
            .unwrap();
        // Set the flag before anyone waits.
        flag.store(true, std::sync::atomic::Ordering::Relaxed);
        let (_tx, mut rx) = tokio::sync::mpsc::channel::<i64>(1);
        let message = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            tokio::select! {
                biased;
                _ = stop_rx.changed() => None,
                m = rx.recv() => m,
            }
        })
        .await;
        assert!(matches!(message, Ok(None)), "wait must wake on the pre-set cancel, got {message:?}");
        assert!(stop_rx.borrow().clone(), "watch value must hold the cancel state");
        watcher.join().unwrap();
    }
}
