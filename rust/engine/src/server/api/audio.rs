//! `POST /v1/audio/transcriptions` (OpenAI shape): multipart file upload
//! (or the JSON base64 / raw-body forms the route always accepted),
//! `response_format` json/text/srt/vtt/verbose_json, `stream=true`
//! transcript events, `language`, `prompt`, `temperature`.
//! The translations route answers 501: Qwen3-ASR is not trained to
//! translate (measured in docs/vision-audio.md), so it must not return a
//! transcription dressed as a translation.
//!
//! Format truthfulness: the Qwen3-ASR model emits no timestamps of its own,
//! so `srt`/`vtt`/`verbose_json` timestamps are the segmentation boundaries
//! (VAD pause cuts), and `timestamp_granularities` asking for word-level
//! times is refused with a 400 naming the reason instead of invented times.
//! A model without an audio tower keeps the clear not-implemented error.
use super::super::{api_error, api_error_with, generation_error, submit_request, AppState, GenerationRx};
use crate::asr::decode::{has_speech, segment, SegmentConfig};
use crate::asr::transcribe::{build_prompt, decode_output, language_name, parse_output, sampling_for, Generated, Generator, TranscribeOptions, TranscriptResult};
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
    /// True when the caller declared raw 16 kHz PCM16 (request or file-part
    /// content type).
    raw_pcm: bool,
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
        raw_pcm: false,
        language: None,
        prompt: None,
        temperature: None,
        response_format: "json".into(),
        stream: false,
        max_tokens: DEFAULT_MAX_TOKENS,
        timestamp_granularities: None,
    };
    if content_type.contains("multipart/form-data") {
        let Some((fields, file, file_type)) = parse_multipart(body, content_type) else {
            return Err(Box::new(api_error(StatusCode::BAD_REQUEST, "multipart body has no file part")));
        };
        req.audio = file;
        req.raw_pcm = crate::asr::decode::content_type_is_raw_pcm(&file_type);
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
    // The raw body form names PCM in its content type; anything else is
    // refused by the decoder by name.
    req.raw_pcm = crate::asr::decode::content_type_is_raw_pcm(content_type);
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
        // a current-thread runtime owned by this call. The cancel flag is
        // looked at between events; when it is set the receiver is dropped,
        // which ends the worker generation through its closed channel.
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| e.to_string())?;
        rt.block_on(async move {
            let mut ids: Vec<i64> = Vec::new();
            let mut logprobs: Vec<f32> = Vec::new();
            loop {
                if cancel.load(Ordering::Relaxed) {
                    return Err("cancelled".into());
                }
                match rx.recv().await {
                    Some(Ok(event)) => {
                        ids.push(event.token_id);
                        if let Some(lp) = &event.logprobs {
                            logprobs.push(lp.logprob as f32);
                        }
                        if event.finished || event.request_finished {
                            break;
                        }
                    }
                    Some(Err(e)) => return Err(e),
                    None => break,
                }
            }
            logprobs.resize(ids.len(), f32::NAN);
            Ok((ids, logprobs))
        })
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
}

/// Holds back a trailing incomplete UTF-8 replacement while streaming.
fn hold_incomplete_utf8(text: &str, done: bool) -> &str {
    if done {
        text
    } else {
        text.trim_end_matches('\u{FFFD}')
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

fn render(result: &TranscriptResult, format: &str, model: &str, _translate: bool) -> Response {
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
                "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens, "total_tokens": result.prompt_tokens + result.completion_tokens},
                "model": model,
            });
            if result.truncated {
                body["truncated"] = json!(true);
            }
            Json(body).into_response()
        }
        _ => {
            let mut body = json!({
                "text": result.text,
                "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens, "total_tokens": result.prompt_tokens + result.completion_tokens},
                "model": model,
            });
            if result.truncated {
                body["truncated"] = json!(true);
            }
            Json(body).into_response()
        }
    }
}

/// One transcription request, run to completion or streamed.
async fn run(state: Arc<AppState>, headers: HeaderMap, body: bytes::Bytes, translate: bool) -> Response {
    if let Some(refusal) = state.draining_response() {
        return refusal;
    }
    if translate {
        // Qwen3-ASR is not trained to translate: measured on German clips it
        // answers in German (see docs/vision-audio.md), so this route must
        // not return a transcription dressed as a translation.
        return api_error(StatusCode::NOT_IMPLEMENTED, "translation is not supported: Qwen3-ASR transcribes in the spoken language and is not trained to translate to English; use /v1/audio/transcriptions");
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
    // Decode on the blocking pool: a 25 MB file is seconds of CPU work and
    // must not hold an async runtime thread. Format errors are 400s before
    // any generation, and empty sound is refused instead of transcribed
    // into invented words.
    let raw_pcm = req.raw_pcm;
    let raw_bytes = req.audio.clone();
    let decoded = tokio::task::spawn_blocking(move || crate::asr::decode::decode_audio_as(&raw_bytes, raw_pcm)).await;
    let audio = match decoded {
        Ok(Ok(a)) => a,
        Ok(Err(e)) => return api_error_with(StatusCode::BAD_REQUEST, &e, None, Some("file")),
        Err(_) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "the audio decode worker failed"),
    };
    if audio.samples.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "the audio file holds no samples");
    }
    let model_name = state.model_name.clone();
    if req.stream {
        return stream_response(state, tower, audio, options, req.response_format, model_name, translate).await;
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

/// Streaming: the tower pass runs on the blocking pool, tokens stream as
/// OpenAI transcript events. Dropping the stream (a client that leaves)
/// sets the cancel flag through the guard; the encode checks it between
/// pieces and the token loop selects on it, so the next request is not
/// queued behind work for nobody.
async fn stream_response(state: Arc<AppState>, tower: Arc<Qwen3AsrEncoder>, audio: crate::asr::decode::DecodedAudio, options: TranscribeOptions, format: String, _model_name: String, _translate: bool) -> Response {
    if format != "json" {
        return api_error_with(StatusCode::BAD_REQUEST, &format!("stream=true needs response_format json (got {format:?}); streaming text, srt, vtt and verbose_json are not streamed"), None, Some("response_format"));
    }
    let guard = CancelGuard::new();
    let cancel = guard.flag();
    let state2 = state.clone();
    let tower2 = tower.clone();
    let cancel2 = cancel.clone();
    let opts2 = options.clone();
    let work = tokio::task::spawn_blocking(move || -> Result<Vec<StreamJob>, String> {
        // One blocking pass per piece: VAD, mel, tower, prompt. The token
        // loop below runs on the async runtime.
        let forced = if opts2.translate { Some("English".to_string()) } else { opts2.language.clone() };
        let segments = segment(&audio.samples, &SegmentConfig::default())?;
        let mut jobs: Vec<StreamJob> = Vec::new();
        for seg in &segments {
            if cancel2.load(Ordering::Relaxed) {
                return Err("cancelled".into());
            }
            let piece_samples = seg.samples(&audio.samples);
            if !matches!(has_speech(piece_samples, 0.5), Ok(true)) {
                continue;
            }
            let mel = fllm_audio::mel::qwen3_asr_features(piece_samples).map_err(|e| e.0)?;
            let embeddings = tower2.encode_mel_flat(&mel)?;
            let (prompt, media) = build_prompt(&state2.tokenizer, &tower2, &embeddings, &opts2.context, forced.as_deref())?;
            jobs.push(StreamJob { prompt, media });
        }
        Ok(jobs)
    });
    let body = async_stream::stream! {
        // The guard lives in the stream: dropping the stream sets the flag.
        let _guard = &guard;
        let jobs = match work.await {
            Ok(Ok(j)) => j,
            Ok(Err(e)) => {
                if e == "cancelled" {
                    return;
                }
                yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": e, "type": "invalid_request_error"}}).to_string()));
                return;
            }
            Err(_) => {
                yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": "the transcription worker failed", "type": "server_error"}}).to_string()));
                return;
            }
        };
        if jobs.is_empty() {
            // No speech: headers are already sent, so the done event carries
            // empty text in the same shape a spoken clip ends with.
            yield Ok::<Event, Infallible>(Event::default().data(json!({"type": "transcript.text.done", "text": "", "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}).to_string()));
            yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
            return;
        }
        let forced = if options.translate { Some("English".to_string()) } else { options.language.clone() };
        let mut full_text = String::new();
        let mut total_prompt = 0usize;
        let mut total_completion = 0usize;
        for job in jobs {
            let (prompt, media) = (job.prompt, job.media);
            total_prompt += prompt.len();
            let gen = WorkerGenerator { state: state.clone(), request_prefix: "asr-stream".into() };
            let mut rx = match gen.submit(&prompt, media, options.max_tokens.max(1), sampling_for(&options)) {
                Ok(rx) => rx,
                Err(resp) => {
                    let status = resp.status();
                    yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": format!("could not start generation (HTTP {status})"), "type": "server_error"}}).to_string()));
                    return;
                }
            };
            let mut ids: Vec<i64> = Vec::new();
            let mut piece_logprobs: Vec<f64> = Vec::new();
            let mut emitted_len = 0usize;
            loop {
                // Select on the cancel flag instead of blocking on recv
                // alone: a dropped stream or a drain stops the wait.
                let message = tokio::select! {
                    biased;
                    _ = async {
                        loop {
                            if cancel.load(Ordering::Relaxed) || state.draining.load(Ordering::Relaxed) {
                                break;
                            }
                            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                        }
                    } => None,
                    m = rx.recv() => m,
                };
                let Some(message) = message else { break };
                let event = match message {
                    Ok(event) => event,
                    Err(e) => {
                        yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error": {"message": e, "type": "server_error"}}).to_string()));
                        return;
                    }
                };
                ids.push(event.token_id);
                total_completion += 1;
                if let Some(lp) = &event.logprobs {
                    piece_logprobs.push(lp.logprob);
                }
                // Decode the ids so far and emit the new suffix. Without a
                // forced language the raw text starts with the language
                // prefix; parse_output splits it off once <asr_text> lands.
                if let Ok(raw) = decode_output(&state.tokenizer, &ids) {
                    let prefix_done = forced.is_some() || raw.contains("<asr_text>");
                    if !prefix_done {
                        continue;
                    }
                    let (_, text) = parse_output(&raw, forced.as_deref());
                    let visible = if event.finished || event.request_finished { text.as_str() } else { hold_incomplete_utf8(&text, false) };
                    if visible.len() > emitted_len {
                        let delta = visible[emitted_len..].to_owned();
                        if !delta.is_empty() {
                            full_text.push_str(&delta);
                            let logprobs_json: Vec<Value> = piece_logprobs.iter().map(|&lp| json!({"token": "", "logprob": lp})).collect();
                            yield Ok::<Event, Infallible>(Event::default().data(json!({"type": "transcript.text.delta", "delta": delta, "logprobs": logprobs_json}).to_string()));
                        }
                        emitted_len = visible.len();
                    }
                }
                if event.finished || event.request_finished {
                    break;
                }
            }
            if emitted_len > 0 && !full_text.ends_with(' ') {
                full_text.push(' ');
            }
        }
        yield Ok::<Event, Infallible>(Event::default().data(json!({"type": "transcript.text.done", "text": full_text.trim_end(), "usage": {"prompt_tokens": total_prompt, "completion_tokens": total_completion, "total_tokens": total_prompt + total_completion}}).to_string()));
        yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
    };
    Sse::new(body).into_response()
}

pub async fn transcriptions(State(state): State<Arc<AppState>>, headers: HeaderMap, body: bytes::Bytes) -> Response {
    run(state, headers, body, false).await
}

pub async fn translations(State(state): State<Arc<AppState>>, headers: HeaderMap, body: bytes::Bytes) -> Response {
    run(state, headers, body, true).await
}
