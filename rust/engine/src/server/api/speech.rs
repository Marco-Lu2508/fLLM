//! `POST /v1/audio/speech`, the OpenAI speech endpoint over the native
//! Qwen3-TTS talker in `crate::tts`.
//!
//! Request (OpenAI shape): `{model, input, voice, response_format, speed,
//! stream_format}` plus the fLLM extensions this build accepts:
//! `language`, `instruct`, `temperature`, `top_k`, `top_p`,
//! `repetition_penalty`, `seed`, and (only when the server switch
//! `FLLM_TTS_ALLOW_CLONE=1` is set) `reference_audio` (base64 WAV or raw
//! s16le PCM) and `consent: true` (embedding-only cloning;
//! `reference_text` is refused, see `docs/tts.md`). Cloning stays off
//! by default and requires both the server switch and the per-request
//! consent flag; see `docs/tts.md` for why (a cloned voice can impersonate
//! a person).
//!
//! Responses: `wav` (default), `pcm`, `flac` audio bodies; `mp3`/`opus`
//! answer 400 with the supported list (no pure-Rust encoder with a fitting
//! licence). `stream_format: "audio"` streams one container for the whole
//! response (a WAV header with unknown length, then PCM; one FLAC stream
//! with a running frame number). `"sse"` streams `data:` JSON events: a
//! `speech.begin` event first (format, sample rate, voice, language),
//! then `audio.delta` events, each holding base64 of the next piece of the
//! one consistent container (concatenating every delta in order yields
//! the same body as `stream_format: "audio"`), and finally `audio.done`
//! (or `audio.error` when synthesis fails) and `[DONE]`. A client that
//! disconnects cancels the synthesis between frames: a drop guard sets the
//! cancel flag when the body stream is dropped, and a failed send stops
//! the worker at once.
//!
//! Limits: input text is capped (default 20_000 chars, `FLLM_TTS_MAX_CHARS`;
//! longer is a 400, never a silent truncation), speed is OpenAI's range
//! (0.25..=4.0), and at most `FLLM_TTS_CONCURRENCY` (default 2) syntheses
//! run at once, the rest get 429 with `Retry-After`. Long input is split at
//! sentence ends into pieces spoken with one voice, each over its own codec stream;
//! when a piece ends at the frame budget the response says so (an
//! `X-TTS-Truncated` header buffered, an `audio.truncated` SSE event).

use super::*;
use crate::tts::config::{TtsConfig, TtsKind};
use crate::tts::encoders::{write_length, StreamEncoder, Wsola};
use crate::tts::loader;
use crate::tts::realtime::{openai_voice_map, synthesize_prepared};
use crate::tts::stream::JobParams;
use crate::tts::textprep::Lang;
use crate::tts::TtsModel;
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Default input cap in characters (long texts work, unbounded do not).
pub fn max_input_chars() -> usize {
    std::env::var("FLLM_TTS_MAX_CHARS").ok().and_then(|v| v.parse().ok()).filter(|n| *n > 0).unwrap_or(20_000)
}

/// How many syntheses may run at once (the rest get 429).
pub fn concurrency() -> usize {
    std::env::var("FLLM_TTS_CONCURRENCY").ok().and_then(|v| v.parse().ok()).filter(|n| *n > 0).unwrap_or(2)
}

/// Voice cloning server switch (off by default).
pub fn clone_allowed() -> bool {
    matches!(std::env::var("FLLM_TTS_ALLOW_CLONE").ok().as_deref(), Some("1") | Some("true") | Some("True"))
}

/// Longest accepted reference clip for cloning, in seconds of 24 kHz audio
/// (a speaker embedding needs a few seconds; minutes only waste memory).
pub const MAX_REFERENCE_SECONDS: usize = 60;

fn err_json(status: StatusCode, message: &str, ty: &str) -> Response {
    (status, axum::Json(json!({"error": {"message": message, "type": ty, "code": status.as_u16()}}))).into_response()
}

fn bad(message: &str) -> Response {
    err_json(StatusCode::BAD_REQUEST, message, "invalid_request_error")
}

fn kind_reject(cfg: &TtsConfig, voice: Option<&str>, has_reference: bool) -> Option<String> {
    if has_reference && cfg.kind != TtsKind::Base {
        return Some("reference_audio voice cloning needs a Base checkpoint (this one is a CustomVoice/VoiceDesign model)".into());
    }
    if has_reference && cfg.kind == TtsKind::Base && voice.is_some_and(|v| openai_voice_map(cfg, v).is_some()) {
        return Some("send either a preset voice or a reference clip, not both".into());
    }
    if voice.is_some() && cfg.kind == TtsKind::Base && !has_reference {
        return Some("this Base checkpoint has no preset voices; send reference_audio+consent, or use a CustomVoice checkpoint".into());
    }
    None
}

/// Sets the cancel flag when dropped. Held by every body stream, so a
/// client disconnect stops the synthesis even though the stream's own
/// trailing line never runs.
struct CancelOnDrop(Arc<AtomicBool>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

struct SpeechJob {
    /// Prepared text pieces (sentence-split for long input), spoken in order.
    pieces: Vec<String>,
    voice: Option<String>,
    language: Option<String>,
    instruct: Option<String>,
    params: JobParams,
    speed: f32,
    format: String,
    /// Cloned speaker embedding (Base checkpoints, gated); `None` = preset.
    speaker_embed: Option<Vec<f32>>,
    /// True when synthesis ended at a frame budget (reported, not hidden).
    truncated: bool,
    /// Samples in the finished file.
    samples: u64,
}

/// Splits long text at sentence ends into speakable pieces (each at most
/// `max_chars` long where a sentence break exists). One voice speaks all
/// pieces; each has its own codec stream, and the joints lie in the pause between sentences.
pub fn split_pieces(text: &str, max_chars: usize) -> Vec<String> {
    if text.chars().count() <= max_chars {
        return vec![text.to_string()];
    }
    let mut pieces: Vec<String> = Vec::new();
    let mut cur = String::new();
    for sent in split_sentences(text) {
        if !cur.is_empty() && cur.chars().count() + 1 + sent.chars().count() > max_chars {
            pieces.push(std::mem::take(&mut cur));
        }
        // A single sentence longer than the cap is hard-split at spaces.
        let mut rest = sent.as_str();
        while rest.chars().count() > max_chars {
            let cut = rest.char_indices().nth(max_chars).map(|(i, _)| i).unwrap_or(rest.len());
            let at = rest[..cut].rfind(' ').map(|i| i + 1).filter(|&i| i > 0).unwrap_or(cut);
            let (head, tail) = rest.split_at(at);
            if !cur.is_empty() {
                pieces.push(std::mem::take(&mut cur));
            }
            pieces.push(head.trim().to_string());
            rest = tail.trim_start();
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(rest);
    }
    if !cur.trim().is_empty() {
        pieces.push(cur);
    }
    pieces.into_iter().filter(|p| !p.trim().is_empty()).collect()
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        cur.push(c);
        if matches!(c, '.' | '!' | '?' | '。' | '！' | '？') {
            let next = chars.get(i + 1).copied();
            if next.is_none() || next == Some(' ') || next == Some('\n') {
                out.push(cur.trim().to_string());
                cur.clear();
            }
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out.into_iter().filter(|s| !s.is_empty()).collect()
}

/// Runs one synthesis over all pieces of a job, delivering encoded bytes
/// through `on_chunk`. One streaming encoder and one WSOLA stretch span
/// the whole job, so the body is one container and the joints carry no
/// click. A send failure (client gone) stops the work at once.
fn run_synthesis<F: FnMut(&[u8]) -> bool + Send>(
    model: &TtsModel,
    job: &mut SpeechJob,
    cancel: &AtomicBool,
    on_chunk: &mut F,
) -> Result<(), String> {
    let stage_log = std::env::var_os("FLLM_TTS_STAGE_LOG").is_some();
    let t_job = Instant::now();
    let mut prepare_ns: u64 = 0;
    let mut encode_ns: u64 = 0;
    let lang = job.language.as_deref().and_then(Lang::parse).unwrap_or_else(|| crate::tts::textprep::detect_lang(&job.pieces.join(" ")));
    job.truncated = false;
    let mut encoder = StreamEncoder::new(&job.format)?;
    let mut stretch = Wsola::new(job.speed);
    let mut stop = false;
    let mut emit = |samples: &[f32], on_chunk: &mut F| -> bool {
        if samples.is_empty() {
            return true;
        }
        let t_enc = Instant::now();
        let sped = stretch.push(samples);
        if sped.is_empty() {
            encode_ns += t_enc.elapsed().as_nanos() as u64;
            return true;
        }
        let bytes = encoder.push(&sped);
        encode_ns += t_enc.elapsed().as_nanos() as u64;
        if bytes.is_empty() {
            return true;
        }
        on_chunk(&bytes)
    };
    'pieces: for piece in &job.pieces {
        let t_prep = Instant::now();
        let prepared = crate::tts::textprep::prepare(piece, lang);
        prepare_ns += t_prep.elapsed().as_nanos() as u64;
        if prepared.trim().is_empty() {
            continue;
        }
        // One code path for all kinds; the clone embedding (when present)
        // enters through synthesize_prepared's speaker_embed.
        let embed = job.speaker_embed.clone();
        let r = synthesize_prepared(model, &job.params, job.voice.as_deref(), job.language.as_deref(), job.instruct.as_deref(), &prepared, embed, cancel, &mut |samples| {
            if stop {
                return;
            }
            if !emit(samples, on_chunk) {
                stop = true;
                cancel.store(true, Ordering::Relaxed);
            }
        });
        match r {
            Ok(()) => {}
            Err(e) if e == "cancelled" || cancel.load(Ordering::Relaxed) => {
                job.truncated = false;
                return Err("cancelled".into());
            }
            Err(e) if e.contains("frame budget") => {
                job.truncated = true;
                break 'pieces;
            }
            Err(e) => return Err(e),
        }
        if stop {
            return Err("cancelled".into());
        }
    }
    let tail = stretch.finish();
    if !tail.is_empty() {
        let bytes = encoder.push(&tail);
        if !bytes.is_empty() && !on_chunk(&bytes) {
            return Err("cancelled".into());
        }
    }
    // One container even for an empty job: header (and one silent FLAC
    // frame) so the body always decodes.
    let bytes = encoder.finish();
    job.samples = encoder.samples();
    if !bytes.is_empty() && !on_chunk(&bytes) {
        return Err("cancelled".into());
    }
    if stage_log {
        let last = crate::tts::stream::take_last_run();
        eprintln!(
            "tts-stages: total_ms={:.1} prepare_ms={:.1} begin_ms={:.1} prefill_ms={:.1} talker_ms={:.1} pred_ms={:.1} decode_ms={:.1} encode_ms={:.1} synthnew_ms={:.1} feed_ms={:.1} finish_ms={:.1} rest_ms={:.1}",
            t_job.elapsed().as_secs_f64() * 1000.0,
            prepare_ns as f64 / 1e6,
            last.begin_ns as f64 / 1e6,
            last.prefill_ns as f64 / 1e6,
            last.talker_ns as f64 / 1e6,
            last.pred_ns as f64 / 1e6,
            last.decode_ns as f64 / 1e6,
            encode_ns as f64 / 1e6,
            last.synth_new_ns as f64 / 1e6,
            last.feed_ns as f64 / 1e6,
            last.finish_ns as f64 / 1e6,
            (t_job.elapsed().as_nanos() as u64).saturating_sub(prepare_ns + last.begin_ns + last.prefill_ns + last.talker_ns + last.pred_ns + last.decode_ns + encode_ns + last.synth_new_ns) as f64 / 1e6,
        );
    }
    Ok(())
}

fn decode_reference(body: &Value) -> Result<Option<Vec<f32>>, String> {
    let Some(s) = body.get("reference_audio").and_then(|v| v.as_str()) else { return Ok(None) };
    let bytes = B64.decode(s).map_err(|e| format!("reference_audio is not valid base64: {e}"))?;
    let samples = if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" {
        let wav = fllm_audio::wav::decode_wav(&bytes).map_err(|e| e.to_string())?;
        if wav.sample_rate == 24_000 {
            wav.samples
        } else {
            fllm_audio::resample::resample(&wav.samples, wav.sample_rate, 24_000).map_err(|e| e.to_string())?
        }
    } else {
        if bytes.len() % 2 != 0 {
            return Err("reference_audio raw PCM must have an even byte length (s16le WAV or 24 kHz s16le)".into());
        }
        let mut v: Vec<f32> = Vec::with_capacity(bytes.len() / 2);
        for pair in bytes.chunks(2) {
            if pair.len() == 2 {
                v.push(i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.0);
            }
        }
        v
    };
    let max = MAX_REFERENCE_SECONDS * 24_000;
    if samples.len() > max {
        return Err(format!("reference_audio is {} seconds; the limit is {MAX_REFERENCE_SECONDS} seconds", samples.len() / 24_000));
    }
    if samples.is_empty() {
        return Err("reference_audio holds no samples".into());
    }
    Ok(Some(samples))
}

fn parse_sampling(cfg: &TtsConfig, body: &Value) -> Result<JobParams, String> {
    let mut p = JobParams { talker: cfg.talker_defaults, predictor: cfg.predictor_defaults, ..JobParams::default() };
    let getf = |k: &str| body.get(k).and_then(|v| v.as_f64());
    if let Some(t) = getf("temperature") {
        if !(0.0..=2.0).contains(&t) {
            return Err("`temperature` must be between 0 and 2".into());
        }
        p.talker.temperature = t as f32;
        p.predictor.temperature = t as f32;
        if t == 0.0 {
            p.talker.do_sample = false;
            p.predictor.do_sample = false;
        }
    }
    if let Some(t) = getf("top_p") {
        if !(0.0..=1.0).contains(&t) {
            return Err("`top_p` must be between 0 and 1".into());
        }
        p.talker.top_p = t as f32;
        p.predictor.top_p = t as f32;
    }
    if let Some(k) = body.get("top_k").and_then(|v| v.as_u64()) {
        p.talker.top_k = k as usize;
        p.predictor.top_k = k as usize;
    }
    if let Some(r) = getf("repetition_penalty") {
        if !(0.5..=2.0).contains(&r) {
            return Err("`repetition_penalty` must be between 0.5 and 2".into());
        }
        p.talker.repetition_penalty = r as f32;
    }
    if let Some(s) = body.get("subtalker_temperature").and_then(|v| v.as_f64()) {
        p.predictor.temperature = s as f32;
    }
    if let Some(s) = body.get("subtalker_top_p").and_then(|v| v.as_f64()) {
        p.predictor.top_p = s as f32;
    }
    if let Some(k) = body.get("subtalker_top_k").and_then(|v| v.as_u64()) {
        p.predictor.top_k = k as usize;
    }
    if let Some(seed) = body.get("seed").and_then(|v| v.as_u64()) {
        p.seed = seed;
    }
    if let Some(n) = body.get("max_frames").and_then(|v| v.as_u64()) {
        p.max_frames = n as usize;
    }
    Ok(p)
}

/// `POST /v1/audio/speech`.
pub(crate) async fn speech(State(state): State<Arc<AppState>>, _headers: HeaderMap, Json(body): Json<Value>) -> Response {
    speech_core(state.tts.clone(), state.tts_semaphore.clone(), body).await
}

/// The same handler for the speech-only server's state shape (built by
/// `serve_tts_only` in `server.rs`); the two states carry the same two
/// fields this handler reads.
pub(crate) async fn speech_tts_only(State(state): State<Arc<TtsOnlyState>>, _headers: HeaderMap, Json(body): Json<Value>) -> Response {
    speech_core(state.tts.clone(), state.tts_semaphore.clone(), body).await
}

/// State of the speech-only server (defined here because the handler
/// lives here; `serve_tts_only` in `server.rs` builds it).
pub struct TtsOnlyState {
    pub tts: Option<Result<Arc<TtsModel>, String>>,
    pub tts_semaphore: Arc<tokio::sync::Semaphore>,
    pub model_name: String,
    pub ready: Arc<std::sync::atomic::AtomicBool>,
}

/// The speech handler over its two pieces of state (shared by the main
/// server, whose state is `AppState`, and the speech-only server, which
/// builds the normal router with no text model; see `serve_speech_only`).
async fn speech_core(tts_state: Option<Result<Arc<TtsModel>, String>>, semaphore: Arc<tokio::sync::Semaphore>, body: Value) -> Response {
    if let Some(e) = tts_state.as_ref().and_then(|r| r.as_ref().err().cloned()) {
        return err_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("TTS checkpoint failed to load: {e}"), "server_error");
    }
    let Some(model) = tts_state.as_ref().and_then(|r| r.as_ref().ok()).cloned() else {
        return err_json(StatusCode::NOT_IMPLEMENTED, "this server loaded no TTS checkpoint; start it with a Qwen3-TTS directory (see docs/tts.md)", "not_implemented");
    };
    let text = match body.get("input").and_then(|v| v.as_str()) {
        Some(t) if !t.trim().is_empty() => t.to_string(),
        _ => return bad("`input` must be a non-empty string"),
    };
    let n_chars = text.chars().count();
    if n_chars > max_input_chars() {
        return bad(&format!("input is {n_chars} characters; the limit is {} (split long texts into pieces)", max_input_chars()));
    }
    let format = body.get("response_format").and_then(|v| v.as_str()).unwrap_or("wav").to_lowercase();
    if matches!(format.as_str(), "mp3" | "opus") {
        return bad(&format!(
            "response_format {format:?} is not available in this build (no pure-Rust encoder with a fitting licence); supported formats: wav, pcm, flac"
        ));
    }
    if !matches!(format.as_str(), "wav" | "pcm" | "flac") {
        return bad(&format!("response_format {format:?} is not supported; supported formats: wav, pcm, flac"));
    }
    let speed = body.get("speed").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    if !speed.is_finite() || !(0.25..=4.0).contains(&speed) {
        return bad("`speed` must be between 0.25 and 4.0");
    }
    let stream_format = body.get("stream_format").and_then(|v| v.as_str()).unwrap_or("").to_lowercase();
    if !matches!(stream_format.as_str(), "" | "audio" | "sse") {
        return bad(&format!("stream_format {stream_format:?} is not supported (expected \"audio\" or \"sse\")"));
    }
    // Voice: OpenAI names map onto presets; unknown names are a 400.
    let voice_raw = body.get("voice").and_then(|v| v.as_str()).map(str::to_string);
    let voice = match &voice_raw {
        None => None,
        Some(v) => match openai_voice_map(&model.config, v) {
            Some(mapped) => Some(mapped),
            None => {
                let list: Vec<&str> = model.config.talker.speakers.keys().map(|s| s.as_str()).collect();
                return bad(&format!("voice {v:?} is not one of this checkpoint's preset voices ({list:?}); \\\"alloy\\\" picks the first preset"));
            }
        },
    };
    let language = body.get("language").and_then(|v| v.as_str()).map(str::to_lowercase);
    let instruct = body.get("instruct").and_then(|v| v.as_str()).map(str::to_string);
    if model.config.kind == TtsKind::CustomVoice && model.config.model_size == "0b6" && instruct.as_deref().is_some_and(|s| !s.trim().is_empty()) {
        return bad("the 0.6B CustomVoice checkpoint does not support `instruct` (only the 1.7B sizes do); omit it or use a 1.7B checkpoint");
    }
    if let Some(name) = &language {
        if name != "auto" && !model.config.talker.languages.contains_key(name) {
            let list: Vec<&str> = model.config.talker.languages.keys().map(|s| s.as_str()).collect();
            return bad(&format!("language {name:?} is not supported by this checkpoint (supported: auto, {list:?})"));
        }
    }
    let has_reference = body.get("reference_audio").and_then(|v| v.as_str()).is_some();
    // The cloning gate comes first: without the server switch (and then
    // without consent) a clone request is refused before any kind logic.
    if has_reference && !clone_allowed() {
        return err_json(StatusCode::FORBIDDEN, "voice cloning is disabled on this server (set FLLM_TTS_ALLOW_CLONE=1 to allow it); preset voices need no switch", "forbidden");
    }
    if let Some(msg) = kind_reject(&model.config, voice_raw.as_deref(), has_reference) {
        return bad(&msg);
    }
    let reference_samples = if has_reference {
        if body.get("consent").and_then(|v| v.as_bool()) != Some(true) {
            return bad("voice cloning needs `consent: true` in the request: you attest that you have the right to use this voice and will not impersonate anyone with it");
        }
        match decode_reference(&body) {
            Ok(s) => s,
            Err(e) => return bad(&e),
        }
    } else {
        None
    };
    // Cloning here is embedding-only (the speaker encoder over the
    // reference clip). In-context cloning (reference transcript plus the
    // reference audio tokens in the prompt) is not implemented; a
    // `reference_text` field is refused with a 400 instead of being
    // silently ignored.
    if reference_samples.is_some() && body.get("reference_text").and_then(|v| v.as_str()).is_some_and(|t| !t.trim().is_empty()) {
        return bad("`reference_text` (in-context cloning) is not supported by this server; omit it to clone by speaker embedding only");
    }
    let speaker_embed = match reference_samples {
        Some(samples) => match model.speaker.embedding(&samples) {
            Ok(e) => Some(e),
            Err(e) => return err_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("reference embedding failed: {e}"), "server_error"),
        },
        None => None,
    };
    let params = match parse_sampling(&model.config, &body) {
        Ok(p) => p,
        Err(e) => return bad(&e),
    };
    let job = SpeechJob {
        pieces: split_pieces(&text, 4000),
        voice,
        language,
        instruct,
        params,
        speed,
        format: format.clone(),
        speaker_embed,
        truncated: false,
        samples: 0,
    };
    let permit = match semaphore.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            let mut r = err_json(StatusCode::TOO_MANY_REQUESTS, "too many concurrent speech requests; retry shortly", "rate_limit_error");
            r.headers_mut().insert(header::RETRY_AFTER, "1".parse().unwrap());
            return r;
        }
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let content_type = match format.as_str() {
        "pcm" => "audio/pcm",
        "flac" => "audio/flac",
        _ => "audio/wav",
    };

    if stream_format == "audio" {
        let (tx, rx) = tokio::sync::mpsc::channel::<Vec<u8>>(16);
        let flag = cancel.clone();
        let model2 = model.clone();
        let mut job2 = move_job(job);
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let tx2 = tx.clone();
            let mut sink = move |bytes: &[u8]| -> bool {
                tx2.blocking_send(bytes.to_vec()).is_ok()
            };
            let r = run_synthesis(&model2, &mut job2, &flag, &mut sink);
            if let Err(e) = &r {
                if e != "cancelled" {
                    tracing::warn!("speech synthesis failed: {e}");
                }
            }
        });
        let cancel_body = CancelOnDrop(cancel.clone());
        let stream = async_stream::stream! {
            let _guard = cancel_body;
            let mut rx = rx;
            while let Some(bytes) = rx.recv().await {
                yield Ok::<_, std::io::Error>(bytes);
            }
        };
        let mut resp = Response::new(Body::from_stream(stream));
        resp.headers_mut().insert(header::CONTENT_TYPE, content_type.parse().unwrap());
        return resp;
    }
    if stream_format == "sse" {
        let (tx, rx) = tokio::sync::mpsc::channel::<String>(64);
        let flag = cancel.clone();
        let model2 = model.clone();
        let mut job2 = move_job(job);
        let begin = json!({
            "type": "speech.begin",
            "format": job2.format,
            "sample_rate": 24000,
            "voice": job2.voice,
            "language": job2.language,
        })
        .to_string();
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let started = Instant::now();
            let fmt_sse = job2.format.clone();
            if tx.blocking_send(format!("data: {begin}\n\n")).is_err() {
                return;
            }
            let tx_sink = tx.clone();
            let mut sink = move |bytes: &[u8]| -> bool {
                let ev = json!({"type": "audio.delta", "audio": B64.encode(bytes), "format": fmt_sse});
                tx_sink.blocking_send(format!("data: {ev}\n\n")).is_ok()
            };
            let r = run_synthesis(&model2, &mut job2, &flag, &mut sink);
            match &r {
                Ok(()) if job2.truncated => {
                    let _ = tx.blocking_send("data: {\"type\":\"audio.truncated\",\"reason\":\"frame_budget\"}\n\n".to_string());
                }
                Ok(()) => {}
                Err(e) if e == "cancelled" => {
                    tracing::debug!("speech synthesis cancelled (client gone or timeout)");
                    return;
                }
                Err(e) => {
                    tracing::warn!("speech synthesis failed: {e}");
                    let ev = json!({"type": "audio.error", "message": e});
                    let _ = tx.blocking_send(format!("data: {ev}\n\n"));
                }
            }
            let _ = tx.blocking_send(format!("data: {{\"type\":\"audio.done\",\"elapsed_ms\":{}}}\n\n", started.elapsed().as_millis()));
            let _ = tx.blocking_send("data: [DONE]\n\n".to_string());
        });
        let cancel_body = CancelOnDrop(cancel.clone());
        let stream = async_stream::stream! {
            let _guard = cancel_body;
            let mut rx = rx;
            while let Some(line) = rx.recv().await {
                yield Ok::<_, std::io::Error>(line.into_bytes());
            }
        };
        let mut resp = Response::new(Body::from_stream(stream));
        resp.headers_mut().insert(header::CONTENT_TYPE, "text/event-stream".parse().unwrap());
        return resp;
    }

    // Buffered. The worker thread collects samples and encodes once; the
    // handler awaits on a tokio channel, so /health answers during the
    // synthesis even on a one-worker runtime. A dropped handler (request
    // timeout) sets the cancel flag through the drop guard.
    let _guard = CancelOnDrop(cancel.clone());
    let model2 = model.clone();
    let flag = cancel.clone();
    let mut job2 = move_job(job);
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<(Vec<u8>, bool), String>>(1);
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut all: Vec<u8> = Vec::new();
        let r = run_synthesis(&model2, &mut job2, &flag, &mut |bytes| {
            all.extend_from_slice(bytes);
            true
        });
        let payload = match r {
            Ok(()) => {
                write_length(&mut all, &job2.format, job2.samples);
                Ok((all, job2.truncated))
            }
            Err(e) => Err(e),
        };
        let _ = tx.blocking_send(payload);
    });
    let mut rx = rx;
    match rx.recv().await {
        Some(Ok((bytes, truncated))) => {
            let mut resp = Response::new(Body::from(bytes));
            resp.headers_mut().insert(header::CONTENT_TYPE, content_type.parse().unwrap());
            if truncated {
                resp.headers_mut().insert("x-tts-truncated", "frame_budget".parse().unwrap());
            }
            resp
        }
        Some(Err(e)) => {
            if e == "cancelled" || cancel.load(Ordering::Relaxed) {
                err_json(StatusCode::REQUEST_TIMEOUT, "speech synthesis was cancelled", "cancelled")
            } else {
                tracing::warn!("speech synthesis failed: {e}");
                err_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("speech synthesis failed: {e}"), "server_error")
            }
        }
        None => err_json(StatusCode::INTERNAL_SERVER_ERROR, "speech synthesis thread ended unexpectedly", "server_error"),
    }
}

fn move_job(job: SpeechJob) -> SpeechJob {
    SpeechJob { pieces: job.pieces, voice: job.voice, language: job.language, instruct: job.instruct, params: job.params, speed: job.speed, format: job.format, speaker_embed: job.speaker_embed, truncated: false, samples: 0 }
}

/// Loads the TTS checkpoint for serve startup (called from `build` wiring).
/// A load failure is fatal at startup (the caller aborts with the message)
/// rather than an answer-500-later.
pub(crate) fn load_for_state(model_dir: &std::path::Path, threads: usize, kind: crate::tts::talker::LinKind) -> Result<Arc<TtsModel>, String> {
    Ok(Arc::new(loader::load_tts_dir(model_dir, threads, kind)?))
}

/// Speech-only server for `fllm-rs serve --model <Qwen3-TTS dir>`: the
/// checkpoint is not a text model the engine can run, so serve startup
/// branches here before the checkpoint import path when the loaded model
/// itself recognises as TTS. It builds the normal router with no text
/// model (the `tts_only` flag in `server::build`), so the speech route
/// gets the same HTTP layer as every other route: API key check, bind
/// rule, CORS, body limit, graceful shutdown, telemetry and metrics.
pub fn serve_speech_only(model_dir: &std::path::Path, threads: usize, host: &str, port: u16, model_name: String, http: crate::server::options::HttpOptions, kind: crate::tts::talker::LinKind) -> Result<(), String> {
    let model = load_for_state(model_dir, threads, kind).map_err(|e| format!("loading TTS checkpoint {}: {e}", model_dir.display()))?;
    // Probed voice load: the checkpoint is loaded beside the old server
    // now (before the bind). Report before serving so the old server
    // can exit and free the port.
    crate::server::replacement_report("loaded --tts-model");
    crate::server::serve_tts_only(model, model_name, host.to_string(), port, http, threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_parse() {
        assert!(max_input_chars() > 0);
        assert!(concurrency() > 0);
        assert!(!clone_allowed() || std::env::var("FLLM_TTS_ALLOW_CLONE").is_ok());
    }

    #[test]
    fn sampling_validation() {
        let cfg = crate::tts::config::recognise(&serde_json::json!({"model_type":"qwen3_tts","tts_model_type":"custom_voice","talker_config":{}})).unwrap();
        assert!(parse_sampling(&cfg, &json!({"temperature": 3.0})).is_err());
        let p = parse_sampling(&cfg, &json!({"temperature": 0.0})).unwrap();
        assert!(!p.talker.do_sample);
        assert!(parse_sampling(&cfg, &json!({"temperature": 0.9, "seed": 7})).is_ok());
    }

    #[test]
    fn kind_rejects() {
        let cfg = crate::tts::config::recognise(&serde_json::json!({"model_type":"qwen3_tts","tts_model_type":"custom_voice","talker_config":{}})).unwrap();
        assert!(kind_reject(&cfg, None, true).is_some());
        assert!(kind_reject(&cfg, Some("serena"), false).is_none());
    }

    #[test]
    fn long_text_splits_at_sentences() {
        let text = "Eins. Zwei! Drei? ".repeat(200);
        let pieces = split_pieces(&text, 60);
        assert!(pieces.len() > 3, "pieces: {}", pieces.len());
        for p in &pieces {
            assert!(p.chars().count() <= 60, "piece too long: {p:?}");
        }
        // Short text stays one piece.
        assert_eq!(split_pieces("Hallo Welt.", 4000).len(), 1);
    }

    /// One-worker runtime: while a synthesis runs (on the blocking
    /// pool), /health must still answer promptly. This is the
    /// regression test for the old `std::sync::mpsc::recv()` in the
    /// async handlers, which starved every other task on the runtime.
    #[test]
    fn health_answers_during_synthesis_on_one_worker() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let model = crate::tts::tests::load_tiny().expect("tiny fixture loads");
            let state = Arc::new(TtsOnlyState {
                tts: Some(Ok(Arc::new(model))),
                tts_semaphore: Arc::new(tokio::sync::Semaphore::new(2)),
                model_name: "tiny".into(),
                ready: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            });
            let app = axum::Router::new()
                .route("/health", axum::routing::get(|| async { "ok" }))
                .route("/v1/audio/speech", axum::routing::post(speech_tts_only))
                .with_state(state);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            // Long buffered synthesis in the background (5000 chars =
            // several pieces on the tiny model).
            let long_text = "Hallo, dies ist ein langer Satz zum Vorlesen. ".repeat(105);
            let body = serde_json::json!({"input": long_text, "voice": "serena", "temperature": 0, "max_frames": 2000}).to_string();
            let synth = tokio::spawn(async move {
                let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
                let req = format!("POST /v1/audio/speech HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
                stream.write_all(req.as_bytes()).await.unwrap();
                let mut buf = Vec::new();
                let _ = stream.read_to_end(&mut buf).await;
                buf
            });
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            let started = std::time::Instant::now();
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            stream.write_all(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").await.unwrap();
            let mut buf = Vec::new();
            tokio::time::timeout(std::time::Duration::from_secs(5), stream.read_to_end(&mut buf)).await.expect("health answered").unwrap();
            let elapsed = started.elapsed();
            let text = String::from_utf8_lossy(&buf);
            assert!(text.contains("200"), "health status: {text}");
            assert!(elapsed < std::time::Duration::from_millis(100), "/health took {elapsed:?} during synthesis on a one-worker runtime");
            let synth = tokio::time::timeout(std::time::Duration::from_secs(60), synth).await.expect("synthesis finished").unwrap();
            let text = String::from_utf8_lossy(&synth);
            assert!(text.contains("200"), "speech status line: {}", &text[..text.len().min(120)]);
            server.abort();
        });
    }
}
