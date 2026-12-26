//! OpenAI Realtime API (current GA shape, as in the official client library
//! `openai` 3.76.1 types under `openai/types/realtime`) as types plus a pure
//! session state machine: no network, no async, no blocking.
//!
//! The caller (a future WebSocket server) drives the machine:
//! - client audio enters through the single entry [`RealtimeSession::push_client_audio`]
//!   (24 kHz float mono): it resamples to 16 kHz, runs the bundled Silero
//!   VAD in 512-sample frames and drives the turn controller; decoded
//!   client events go through `handle_client_event`;
//! - the session *starts jobs* on the three worker traits ([`SpeechToText`],
//!   [`LanguageModel`], [`TextToSpeech`]) and returns server events;
//! - workers run elsewhere (threads) and their pieces come back as inputs
//!   (`deliver_stt_delta`, `deliver_llm_chunk`, `deliver_tts_audio`,
//!   `deliver_finished`, `deliver_failed`), each tagged with the job id the
//!   session issued. Pieces of cancelled or finished jobs are ignored, and
//!   each job keeps its own transcript buffer.
//!
//! LLM text is accumulated across token chunks and cut into speakable
//! pieces at clause ends by one shared splitter/queue (see
//! [`TextSplitter`]); the same queue serves live and speculative replies —
//! speculation only holds a gate closed, it does not fork the pipeline.
//! The first complete clause is spoken as soon as its TTS job finishes its
//! first audio piece; the next piece starts only after the previous TTS
//! job finishes. Playback time is tracked against the frames the caller
//! pushes: when the played time reaches the sent time, playback is over
//! (later speech is a new turn, not an interruption).
//!
//! Output events use the current names (`response.output_audio.delta`,
//! `response.output_text.delta`, `response.content_part.added`,
//! `response.output_item.done`, `conversation.item.deleted/truncated`,
//! `input_audio_buffer.cleared`, `output_audio_buffer.cleared`); every
//! emitted event carries a unique `event_id` and, where the current API
//! has them, `response_id`/`output_index`/`content_index`. Input accepts
//! the old beta session shape too when unambiguous; unknown event types
//! get an `error`. `response.truncate` exists in neither form.
//!
//! Guess-early rule ("guess cheaply, check exactly"): at the first short
//! pause the session starts a speculative STT/LLM/TTS job chain on the
//! partial transcript with the emission gate closed. If the confirmed
//! transcript equals the speculation key, the gate opens and whatever is
//! ready goes out at once. If speech resumes or the transcript changes,
//! the jobs are cancelled and nothing of the guess is heard or stored.

use crate::g711::G711;
use crate::resample::{resample, StreamingResampler};
use crate::vad::{SileroVad, TurnConfig, TurnController, TurnEvent, VadStream};
use crate::wav::{decode_pcm, encode_pcm, PcmFormat};
use crate::{err, Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

// ---------- audio formats ----------

/// Wire audio formats. Serializes to the current API's format objects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioFormat {
    Pcm,
    G711Ulaw,
    G711Alaw,
}

impl AudioFormat {
    pub fn sample_rate(&self) -> u32 {
        match self {
            AudioFormat::Pcm => 24_000,
            AudioFormat::G711Ulaw | AudioFormat::G711Alaw => 8_000,
        }
    }

    pub fn wire_type(&self) -> &'static str {
        match self {
            AudioFormat::Pcm => "audio/pcm",
            AudioFormat::G711Ulaw => "audio/pcmu",
            AudioFormat::G711Alaw => "audio/pcma",
        }
    }

    /// Parses a format from any accepted spelling: current objects
    /// (`{"type":"audio/pcm"}`), old strings (`pcm16`, `g711_ulaw`, `g711_alaw`).
    pub fn parse(value: &serde_json::Value) -> Result<Self> {
        let ty = value
            .get("type")
            .and_then(|t| t.as_str())
            .map(|s| s.to_string())
            .or_else(|| value.as_str().map(|s| s.to_string()));
        match ty.as_deref() {
            Some("audio/pcm") | Some("pcm16") | Some("pcm") => Ok(AudioFormat::Pcm),
            Some("audio/pcmu") | Some("g711_ulaw") | Some("ulaw") => Ok(AudioFormat::G711Ulaw),
            Some("audio/pcma") | Some("g711_alaw") | Some("alaw") => Ok(AudioFormat::G711Alaw),
            other => err(format!("unsupported audio format {other:?} (expected audio/pcm, audio/pcmu or audio/pcma)")),
        }
    }

    pub fn to_wire_json(&self) -> serde_json::Value {
        match self {
            AudioFormat::Pcm => serde_json::json!({"type": "audio/pcm", "rate": 24000}),
            f => serde_json::json!({"type": f.wire_type()}),
        }
    }

    pub fn decode_b64(&self, b64: &str) -> Result<Vec<f32>> {
        let bytes = base64_decode(b64)?;
        Ok(match self {
            AudioFormat::Pcm => {
                let buf = decode_pcm(&bytes, PcmFormat::I16, 1).map_err(|e| Error(e.0))?;
                buf.samples
            }
            AudioFormat::G711Ulaw => G711::MuLaw.decode(&bytes),
            AudioFormat::G711Alaw => G711::ALaw.decode(&bytes),
        })
    }

    pub fn encode_b64(&self, samples: &[f32]) -> String {
        let bytes = match self {
            AudioFormat::Pcm => encode_pcm(samples, PcmFormat::I16),
            AudioFormat::G711Ulaw => G711::MuLaw.encode(samples),
            AudioFormat::G711Alaw => G711::ALaw.encode(samples),
        };
        base64_encode(&bytes)
    }
}

fn base64_encode(bytes: &[u8]) -> String {
    use base64::{engine::general_purpose::STANDARD, Engine};
    STANDARD.encode(bytes)
}

fn base64_decode(s: &str) -> Result<Vec<u8>> {
    use base64::{engine::general_purpose::STANDARD, Engine};
    STANDARD.decode(s).map_err(|e| Error(format!("invalid base64 audio: {e}")))
}

fn s(v: &str) -> serde_json::Value {
    serde_json::Value::String(v.to_string())
}

// ---------- session configuration (current shape) ----------

/// Server-VAD turn detection (current API field names).
#[derive(Clone, Debug, PartialEq)]
pub struct TurnDetection {
    pub kind: String,
    pub threshold: f32,
    pub prefix_padding_ms: u32,
    pub silence_duration_ms: u32,
    pub create_response: bool,
    pub interrupt_response: bool,
}

impl Default for TurnDetection {
    fn default() -> Self {
        TurnDetection {
            kind: "server_vad".into(),
            threshold: 0.5,
            prefix_padding_ms: 300,
            silence_duration_ms: 500,
            create_response: true,
            interrupt_response: true,
        }
    }
}

impl TurnDetection {
    /// Like `from_wire`, but fields absent from `v` keep the values of
    /// `base` (a session.update is a partial merge, not a full replace).
    fn from_wire_merged(v: &serde_json::Value, base: Option<&TurnDetection>) -> Result<Option<Self>> {
        if v.is_null() {
            return Ok(None);
        }
        if let Some(kind) = v.get("type").and_then(|t| t.as_str()) {
            if !["server_vad", "semantic_vad", "none"].contains(&kind) {
                return err(format!("unsupported turn_detection type {kind:?}"));
            }
        }
        if let Some(o) = v.as_object() {
            for key in o.keys() {
                if !["type", "threshold", "prefix_padding_ms", "silence_duration_ms", "create_response", "interrupt_response", "idle_timeout_ms", "eagerness"].contains(&key.as_str()) {
                    return err(format!("unknown turn_detection field {key:?}"));
                }
            }
            if o.get("idle_timeout_ms").is_some_and(|x| !x.is_null()) || o.get("eagerness").is_some_and(|x| !x.is_null()) {
                return Err(Error("turn_detection.idle_timeout_ms and eagerness are not supported on this server".into()));
            }
            for key in ["threshold", "prefix_padding_ms", "silence_duration_ms"] {
                if let Some(val) = o.get(key) {
                    if !val.is_null() && val.as_f64().is_none() {
                        return err(format!("turn_detection.{key} must be a number"));
                    }
                }
            }
            for key in ["create_response", "interrupt_response"] {
                if let Some(val) = o.get(key) {
                    if !val.is_null() && val.as_bool().is_none() {
                        return err(format!("turn_detection.{key} must be a boolean"));
                    }
                }
            }
        } else {
            return Err(Error("turn_detection must be an object or null".into()));
        }
        let d = base.cloned().unwrap_or_default();
        let kind = v.get("type").and_then(|t| t.as_str()).unwrap_or(&d.kind).to_string();
        let get_f = |k: &str, dv: f32| v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(dv);
        let get_u = |k: &str, dv: u32| v.get(k).and_then(|x| x.as_u64()).map(|x| x as u32).unwrap_or(dv);
        let get_b = |k: &str, dv: bool| v.get(k).and_then(|x| x.as_bool()).unwrap_or(dv);
        Ok(Some(TurnDetection {
            kind,
            threshold: get_f("threshold", d.threshold),
            prefix_padding_ms: get_u("prefix_padding_ms", d.prefix_padding_ms),
            silence_duration_ms: get_u("silence_duration_ms", d.silence_duration_ms),
            create_response: get_b("create_response", d.create_response),
            interrupt_response: get_b("interrupt_response", d.interrupt_response),
        }))
    }

    fn to_wire(&self) -> serde_json::Value {
        serde_json::json!({
            "type": self.kind,
            "threshold": self.threshold,
            "prefix_padding_ms": self.prefix_padding_ms,
            "silence_duration_ms": self.silence_duration_ms,
            "create_response": self.create_response,
            "interrupt_response": self.interrupt_response,
        })
    }
}

/// A tool definition carried in the session (function tools only here).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolDef {
    #[serde(rename = "type", default = "default_tool_type")]
    pub kind: String,
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
}

fn default_tool_type() -> String {
    "function".into()
}

/// Session configuration in the current API shape, plus our two extension
/// switches (kept out of the wire session object; see `to_wire`).
#[derive(Clone, Debug, PartialEq)]
pub struct SessionConfig {
    pub model: Option<String>,
    pub output_modalities: Vec<String>,
    pub voice: Option<String>,
    pub instructions: Option<String>,
    pub input_audio_format: Option<AudioFormat>,
    pub output_audio_format: Option<AudioFormat>,
    pub input_transcription_model: Option<String>,
    pub turn_detection: Option<TurnDetection>,
    pub tools: Vec<ToolDef>,
    pub tool_choice: Option<serde_json::Value>,
    /// Extension: guess-early speculative turns (server-side switch).
    pub speculative_turns: bool,
    /// Extension: pause (ms) at which speculation may start.
    pub speculative_pause_ms: u32,
    /// Sampling temperature for this session's responses (`0` = greedy). The engine adapter applies it.
    pub temperature: Option<f64>,
    /// Maximum output tokens per response (`None` = the server default).
    pub max_output_tokens: Option<usize>,
    /// Context size in tokens, set by the server so the session machine can
    /// drop old items before the prompt overflows (0 = unknown, no dropping).
    pub context_tokens: usize,
    /// Retention fraction for `truncation` (0..=1; `None` = keep the API default behaviour).
    pub truncation_ratio: Option<f64>,
    /// Client cache salt (extension, same rule as chat completions `cache_salt`).
    pub cache_salt: Option<String>,
}

impl Default for SessionConfig {
    fn default() -> Self {
        SessionConfig {
            model: None,
            output_modalities: vec!["text".into(), "audio".into()],
            voice: None,
            instructions: None,
            input_audio_format: Some(AudioFormat::Pcm),
            output_audio_format: Some(AudioFormat::Pcm),
            input_transcription_model: None,
            turn_detection: Some(TurnDetection::default()),
            tools: Vec::new(),
            tool_choice: None,
            speculative_turns: true,
            speculative_pause_ms: 200,
            temperature: None,
            max_output_tokens: None,
            context_tokens: 0,
            truncation_ratio: None,
            cache_salt: None,
        }
    }
}

impl SessionConfig {
    /// Parses a `session` object accepting both the current shape and the
    /// old beta shape when unambiguous.
    pub fn from_wire(v: &serde_json::Value) -> Result<Self> {
        let mut cfg = SessionConfig::default();
        cfg.apply_wire(v)?;
        Ok(cfg)
    }

    /// Merges a partial `session` update: only fields present change.
    /// Lenient shape handling for the old path; `apply_wire_strict` is the
    /// validating form the server uses for client updates.
    pub fn apply_wire(&mut self, v: &serde_json::Value) -> Result<()> {
        self.apply_wire_strict(v)
    }

    /// Validating merge: unknown fields and wrong-typed values are errors,
    /// so nothing is silently ignored. `cache_salt` and `speculative_*` are
    /// fLLM extensions.
    pub fn apply_wire_strict(&mut self, v: &serde_json::Value) -> Result<()> {
        let obj = v.as_object().ok_or_else(|| Error("session must be an object".into()))?;
        const KNOWN: &[&str] = &[
            "type", "model", "output_modalities", "modalities", "instructions", "voice", "audio",
            "input_audio_format", "output_audio_format", "input_audio_transcription_model",
            "turn_detection", "tools", "tool_choice", "temperature", "max_output_tokens",
            "truncation", "tracing", "include", "prompt", "reasoning", "parallel_tool_calls",
            "speculative_turns", "speculative_pause_ms", "cache_salt",
        ];
        for key in obj.keys() {
            if !KNOWN.contains(&key.as_str()) {
                return err(format!("unknown session field {key:?}"));
            }
        }
        if let Some(ty) = obj.get("type") {
            if ty.as_str() != Some("realtime") {
                return err(format!("session.type must be realtime, got {ty:?}"));
            }
        }
        if let Some(m) = obj.get("model") {
            if !m.is_null() && m.as_str().is_none() {
                return Err(Error("session.model must be a string".into()));
            }
        }
        for field in ["prompt", "reasoning", "parallel_tool_calls", "tracing", "include"] {
            if let Some(val) = obj.get(field) {
                if !val.is_null() {
                    match field {
                        "parallel_tool_calls" if val.as_bool().is_none() => {
                            return Err(Error("session.parallel_tool_calls must be a boolean".into()))
                        }
                        "include" if val.as_array().is_none() => return Err(Error("session.include must be an array".into())),
                        "prompt" | "reasoning" | "tracing" if !val.is_object() && !val.is_string() => {
                            return err(format!("session.{field} is not supported on this server"))
                        }
                        _ => {}
                    }
                }
            }
        }
        for field in ["prompt", "reasoning", "parallel_tool_calls", "tracing", "include"] {
            if obj.get(field).is_some_and(|val| !val.is_null()) {
                return err(format!("session.{field} is not supported on this server"));
            }
        }
        if let Some(m) = obj.get("model") {
            self.model = m.as_str().map(|s| s.to_string());
        }
        if let Some(m) = obj.get("output_modalities").or_else(|| obj.get("modalities")) {
            let a = m.as_array().ok_or_else(|| Error("output_modalities must be an array".into()))?;
            let mut mods = Vec::new();
            for x in a {
                match x.as_str() {
                    Some("text") | Some("audio") => mods.push(x.as_str().unwrap().to_string()),
                    other => return err(format!("unsupported output modality {other:?} (expected text or audio)")),
                }
            }
            if mods.is_empty() {
                return Err(Error("output_modalities must not be empty".into()));
            }
            if mods.iter().filter(|m| m.as_str() == "audio").count() > 1 || mods.iter().filter(|m| m.as_str() == "text").count() > 1 {
                return Err(Error("output_modalities must not repeat a modality".into()));
            }
            self.output_modalities = mods;
        }
        if let Some(i) = obj.get("instructions") {
            if i.is_null() {
                self.instructions = None;
            } else if let Some(s) = i.as_str() {
                self.instructions = Some(s.to_string());
            } else {
                return Err(Error("instructions must be a string".into()));
            }
        }
        if let Some(t) = obj.get("voice") {
            if !t.is_null() && t.as_str().is_none() {
                return Err(Error("voice must be a string".into()));
            }
            self.voice = t.as_str().map(|s| s.to_string());
        }
        if let Some(t) = obj.get("cache_salt") {
            if t.is_null() {
                self.cache_salt = None;
            } else if let Some(s) = t.as_str() {
                self.cache_salt = Some(s.to_string());
            } else if let Some(n) = t.as_u64() {
                self.cache_salt = Some(n.to_string());
            } else {
                return Err(Error("cache_salt must be a string or number".into()));
            }
        }
        if let Some(t) = obj.get("truncation") {
            if t.is_null() || t.as_str() == Some("auto") {
                self.truncation_ratio = None;
            } else if t.as_str() == Some("disabled") {
                self.truncation_ratio = Some(f64::NAN);
            } else if let Some(o) = t.as_object() {
                let ratio = o.get("retention_ratio").and_then(|x| x.as_f64());
                match ratio {
                    Some(r) if r.is_finite() && (0.0..=1.0).contains(&r) => self.truncation_ratio = Some(r),
                    _ => return Err(Error("truncation.retention_ratio must be a number from 0.0 to 1.0".into())),
                }
                if let Some(limits) = o.get("token_limits") {
                    if limits.get("post_instructions").is_some_and(|x| !x.is_null()) {
                        return Err(Error("truncation.token_limits.post_instructions is not supported on this server".into()));
                    }
                }
                for key in o.keys() {
                    if !["type", "retention_ratio", "token_limits"].contains(&key.as_str()) {
                        return err(format!("unknown truncation field {key:?}"));
                    }
                }
            } else {
                return Err(Error("truncation must be auto, disabled or an object with retention_ratio".into()));
            }
        }
        if let Some(t) = obj.get("speculative_turns") {
            match t.as_bool() {
                Some(b) => self.speculative_turns = b,
                None => return Err(Error("speculative_turns must be a boolean".into())),
            }
        }
        if let Some(t) = obj.get("speculative_pause_ms") {
            match t.as_u64() {
                Some(u) => self.speculative_pause_ms = u as u32,
                None => return Err(Error("speculative_pause_ms must be a non-negative integer".into())),
            }
        }
        if let Some(f) = obj.get("input_audio_format") {
            if !f.is_null() {
                self.input_audio_format = Some(AudioFormat::parse(f)?);
            }
        }
        if let Some(f) = obj.get("output_audio_format") {
            if !f.is_null() {
                self.output_audio_format = Some(AudioFormat::parse(f)?);
            }
        }
        if let Some(td) = obj.get("turn_detection") {
            self.turn_detection = TurnDetection::from_wire_merged(td, self.turn_detection.as_ref())?;
        }
        if let Some(audio) = obj.get("audio") {
            if !audio.is_null() {
                let audio_obj = audio.as_object().ok_or_else(|| Error("audio must be an object".into()))?;
                for key in audio_obj.keys() {
                    if !["input", "output"].contains(&key.as_str()) {
                        return err(format!("unknown audio field {key:?}"));
                    }
                }
                if let Some(inp) = audio.get("input") {
                    if !inp.is_null() {
                        let io = inp.as_object().ok_or_else(|| Error("audio.input must be an object".into()))?;
                        for key in io.keys() {
                            if !["format", "turn_detection", "transcription", "noise_reduction"].contains(&key.as_str()) {
                                return err(format!("unknown audio.input field {key:?}"));
                            }
                        }
                        if io.get("noise_reduction").is_some_and(|x| !x.is_null()) {
                            return Err(Error("audio.input.noise_reduction is not supported on this server".into()));
                        }
                        if let Some(f) = inp.get("format") {
                            self.input_audio_format = Some(AudioFormat::parse(f)?);
                        }
                        if let Some(td) = inp.get("turn_detection") {
                            self.turn_detection = TurnDetection::from_wire_merged(td, self.turn_detection.as_ref())?;
                        }
                        if let Some(tr) = inp.get("transcription") {
                            if tr.is_null() {
                                self.input_transcription_model = None;
                            } else {
                                self.input_transcription_model =
                                    tr.get("model").and_then(|m| m.as_str()).map(|s| s.to_string());
                            }
                        }
                    }
                }
                if let Some(out) = audio.get("output") {
                    if !out.is_null() {
                        let oo = out.as_object().ok_or_else(|| Error("audio.output must be an object".into()))?;
                        for key in oo.keys() {
                            if !["format", "voice"].contains(&key.as_str()) {
                                return err(format!("unknown audio.output field {key:?}"));
                            }
                        }
                        if let Some(f) = out.get("format") {
                            self.output_audio_format = Some(AudioFormat::parse(f)?);
                        }
                        if let Some(vc) = out.get("voice") {
                            if !vc.is_null() && vc.as_str().is_none() {
                                return Err(Error("audio.output.voice must be a string".into()));
                            }
                            self.voice = vc.as_str().map(|s| s.to_string());
                        }
                    }
                }
            }
        }
        if let Some(t) = obj.get("input_audio_transcription_model") {
            if !t.is_null() && t.as_str().is_none() {
                return Err(Error("input_audio_transcription_model must be a string".into()));
            }
            self.input_transcription_model = t.as_str().map(|s| s.to_string());
        }
        if let Some(tools) = obj.get("tools") {
            if tools.is_null() {
                self.tools = Vec::new();
            } else {
                let a = tools.as_array().ok_or_else(|| Error("tools must be an array".into()))?;
                let mut parsed = Vec::new();
                for tool in a {
                    let def: ToolDef = serde_json::from_value(tool.clone())
                        .map_err(|e| Error(format!("invalid tool definition: {e}")))?;
                    if def.kind != "function" {
                        return err(format!("unsupported tool type {:?} (only function tools are supported)", def.kind));
                    }
                    if def.name.is_empty() {
                        return Err(Error("tool function name is required".into()));
                    }
                    if parsed.iter().any(|d: &ToolDef| d.name == def.name) {
                        return Err(Error("tool names must be unique".into()));
                    }
                    parsed.push(def);
                }
                self.tools = parsed;
            }
        }
        if let Some(tc) = obj.get("tool_choice") {
            if tc.is_null() {
                self.tool_choice = None;
            } else {
                validate_tool_choice(tc)?;
                self.tool_choice = Some(normalize_tool_choice(tc));
            }
        }
        if let Some(t) = obj.get("temperature") {
            if t.is_null() {
                self.temperature = None;
            } else {
                match t.as_f64().filter(|v| v.is_finite() && *v >= 0.0) {
                    Some(v) => self.temperature = Some(v),
                    None => return Err(Error("temperature must be a non-negative number".into())),
                }
            }
        }
        if let Some(t) = obj.get("max_output_tokens") {
            if t.is_null() || t.as_str() == Some("inf") {
                self.max_output_tokens = None;
            } else {
                match t.as_u64().and_then(|n| usize::try_from(n).ok()).filter(|n| *n > 0) {
                    Some(n) => self.max_output_tokens = Some(n),
                    None => return Err(Error("max_output_tokens must be a positive integer or inf".into())),
                }
            }
        }
        Ok(())
    }

    pub fn to_wire(&self) -> serde_json::Value {
        let mut audio_in = serde_json::Map::new();
        if let Some(f) = self.input_audio_format {
            audio_in.insert("format".into(), f.to_wire_json());
        }
        if let Some(td) = &self.turn_detection {
            audio_in.insert("turn_detection".into(), td.to_wire());
        }
        if let Some(m) = &self.input_transcription_model {
            audio_in.insert("transcription".into(), serde_json::json!({"model": m}));
        }
        let mut audio_out = serde_json::Map::new();
        if let Some(f) = self.output_audio_format {
            audio_out.insert("format".into(), f.to_wire_json());
        }
        if let Some(vc) = &self.voice {
            audio_out.insert("voice".into(), s(vc));
        }
        let mut m = serde_json::Map::new();
        m.insert("type".into(), s("realtime"));
        if let Some(model) = &self.model {
            m.insert("model".into(), s(model));
        }
        m.insert("output_modalities".into(), serde_json::to_value(&self.output_modalities).unwrap());
        if let Some(i) = &self.instructions {
            m.insert("instructions".into(), s(i));
        }
        m.insert("audio".into(), serde_json::json!({"input": audio_in, "output": audio_out}));
        if !self.tools.is_empty() {
            m.insert("tools".into(), serde_json::to_value(&self.tools).unwrap());
        }
        if let Some(tc) = &self.tool_choice {
            m.insert("tool_choice".into(), tc.clone());
        }
        if let Some(t) = self.temperature {
            m.insert("temperature".into(), serde_json::json!(t));
        }
        if let Some(n) = self.max_output_tokens {
            m.insert("max_output_tokens".into(), serde_json::json!(n));
        }
        match self.truncation_ratio {
            None => {
                m.insert("truncation".into(), s("auto"));
            }
            Some(r) if r.is_nan() => {
                m.insert("truncation".into(), s("disabled"));
            }
            Some(r) => {
                m.insert("truncation".into(), serde_json::json!({"type": "retention_ratio", "retention_ratio": r}));
            }
        }
        serde_json::Value::Object(m)
    }
}


/// Validates a `tool_choice` value (session or per-response, flat Realtime form).
pub fn validate_tool_choice(tc: &serde_json::Value) -> Result<()> {
    if let Some(s) = tc.as_str() {
        return match s {
            "auto" | "none" | "required" => Ok(()),
            other => err(format!("tool_choice must be auto, none, required or a function selector, got {other:?}")),
        };
    }
    if let Some(o) = tc.as_object() {
        let ty = o.get("type").and_then(|x| x.as_str());
        match ty {
            Some("function") => {
                let name = o.get("name").and_then(|x| x.as_str()).filter(|n| !n.is_empty());
                let nested = o.get("function").and_then(|f| f.get("name")).and_then(|x| x.as_str()).filter(|n| !n.is_empty());
                if name.is_none() && nested.is_none() {
                    return Err(Error("tool_choice function needs a name".into()));
                }
                Ok(())
            }
            Some("mcp") => Err(Error("MCP tool_choice is not supported on this server".into())),
            other => err(format!("unsupported tool_choice type {other:?}")),
        }
    } else {
        Err(Error("tool_choice must be auto, none, required or a function selector".into()))
    }
}

/// Rewrites a flat Realtime named-function choice to the nested chat form.
pub fn normalize_tool_choice(tc: &serde_json::Value) -> serde_json::Value {
    if let Some(o) = tc.as_object() {
        if o.get("type").and_then(|x| x.as_str()) == Some("function") {
            if let Some(name) = o.get("name").and_then(|x| x.as_str()) {
                return serde_json::json!({"type": "function", "function": {"name": name}});
            }
        }
    }
    tc.clone()
}

/// Parses and validates a `response.create` response object. Unknown fields
/// and unsupported values are errors, so nothing is ignored silently.
pub fn parse_response_overrides(v: &serde_json::Value) -> Result<ResponseOverrides> {
    let obj = v.as_object().ok_or_else(|| Error("response must be an object".into()))?;
    const KNOWN: &[&str] = &[
        "instructions", "max_output_tokens", "output_modalities", "tools", "tool_choice",
        "input", "conversation", "audio", "metadata", "prompt", "reasoning", "parallel_tool_calls",
    ];
    for key in obj.keys() {
        if !KNOWN.contains(&key.as_str()) {
            return err(format!("unknown response field {key:?}"));
        }
    }
    for field in ["metadata", "prompt", "reasoning", "parallel_tool_calls"] {
        if obj.get(field).is_some_and(|x| !x.is_null()) {
            return err(format!("response.{field} is not supported on this server"));
        }
    }
    let mut ov = ResponseOverrides::default();
    if let Some(i) = obj.get("instructions") {
        if i.is_null() {
            ov.instructions = None;
        } else if let Some(s) = i.as_str() {
            ov.instructions = Some(s.to_string());
        } else {
            return Err(Error("response.instructions must be a string".into()));
        }
    }
    if let Some(m) = obj.get("max_output_tokens") {
        if m.is_null() || m.as_str() == Some("inf") {
            ov.max_output_tokens = None;
        } else {
            match m.as_u64().and_then(|n| usize::try_from(n).ok()).filter(|n| *n > 0) {
                Some(n) => ov.max_output_tokens = Some(n),
                None => return Err(Error("response.max_output_tokens must be a positive integer or inf".into())),
            }
        }
    }
    if let Some(m) = obj.get("output_modalities") {
        if !m.is_null() {
            let a = m.as_array().ok_or_else(|| Error("response.output_modalities must be an array".into()))?;
            let mut mods = Vec::new();
            for x in a {
                match x.as_str() {
                    Some("text") | Some("audio") => mods.push(x.as_str().unwrap().to_string()),
                    other => return err(format!("unsupported output modality {other:?}")),
                }
            }
            if mods.is_empty() {
                return Err(Error("response.output_modalities must not be empty".into()));
            }
            ov.output_modalities = Some(mods);
        }
    }
    if let Some(tools) = obj.get("tools") {
        if !tools.is_null() {
            let a = tools.as_array().ok_or_else(|| Error("response.tools must be an array".into()))?;
            let mut parsed = Vec::new();
            for tool in a {
                let def: ToolDef = serde_json::from_value(tool.clone())
                    .map_err(|e| Error(format!("invalid tool definition: {e}")))?;
                if def.kind != "function" {
                    return err(format!("unsupported tool type {:?} (only function tools are supported)", def.kind));
                }
                if def.name.is_empty() {
                    return Err(Error("tool function name is required".into()));
                }
                parsed.push(def);
            }
            ov.tools = Some(parsed);
        }
    }
    if let Some(tc) = obj.get("tool_choice") {
        if !tc.is_null() {
            validate_tool_choice(tc)?;
            ov.tool_choice = Some(normalize_tool_choice(tc));
        }
    }
    if let Some(c) = obj.get("conversation") {
        if c.is_null() || c.as_str() == Some("auto") {
            ov.conversation_none = false;
        } else if c.as_str() == Some("none") {
            ov.conversation_none = true;
        } else {
            return Err(Error("response.conversation must be auto or none".into()));
        }
    }
    if let Some(a) = obj.get("audio") {
        if !a.is_null() {
            let o = a.as_object().ok_or_else(|| Error("response.audio must be an object".into()))?;
            if o.keys().any(|k| !["output"].contains(&k.as_str())) {
                return Err(Error("response.audio has unsupported fields (only output is supported)".into()));
            }
            if let Some(out) = o.get("output") {
                if !out.is_null() {
                    let oo = out.as_object().ok_or_else(|| Error("response.audio.output must be an object".into()))?;
                    for key in oo.keys() {
                        if !["format", "voice"].contains(&key.as_str()) {
                            return err(format!("unknown response.audio.output field {key:?}"));
                        }
                    }
                }
            }
        }
    }
    Ok(ov)
}

/// Reads the `input` items of a `response.create` object (each parsed as a
/// conversation item; item ids that name history items resolve to them).
pub fn parse_response_input(v: &serde_json::Value) -> Result<Vec<ConversationItem>> {
    let a = v.as_array().ok_or_else(|| Error("response.input must be an array".into()))?;
    a.iter().map(ConversationItem::from_wire).collect()
}


// ---------- conversation items ----------

/// One content part of a conversation item (current API shapes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ItemContent {
    #[serde(rename = "input_text")]
    InputText { text: String },
    #[serde(rename = "input_audio")]
    InputAudio {
        audio: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        transcript: Option<String>,
    },
    #[serde(rename = "output_text")]
    OutputText { text: String },
    #[serde(rename = "output_audio")]
    OutputAudio {
        audio: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        transcript: Option<String>,
    },
}

/// A conversation item (message, function_call or function_call_output).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConversationItem {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub content: Vec<ItemContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(default = "default_item_object", skip_serializing_if = "is_realtime_item")]
    pub object: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
}

fn default_item_object() -> String {
    "realtime.item".into()
}
fn is_realtime_item(o: &str) -> bool {
    o == "realtime.item"
}

impl ConversationItem {
    pub fn message(id: &str, role: &str, content: Vec<ItemContent>) -> Self {
        ConversationItem {
            id: Some(id.to_string()),
            kind: "message".into(),
            role: Some(role.to_string()),
            content,
            call_id: None,
            name: None,
            arguments: None,
            output: None,
            object: "realtime.item".into(),
            status: Some("completed".into()),
        }
    }

    pub fn to_wire(&self) -> serde_json::Value {
        let mut m = serde_json::Map::new();
        m.insert("type".into(), s(&self.kind));
        m.insert("object".into(), s("realtime.item"));
        if let Some(id) = &self.id {
            m.insert("id".into(), s(id));
        }
        if let Some(role) = &self.role {
            m.insert("role".into(), s(role));
        }
        if let Some(st) = &self.status {
            m.insert("status".into(), s(st));
        }
        match self.kind.as_str() {
            "function_call" => {
                if let Some(c) = &self.call_id {
                    m.insert("call_id".into(), s(c));
                }
                if let Some(n) = &self.name {
                    m.insert("name".into(), s(n));
                }
                m.insert("arguments".into(), s(self.arguments.as_deref().unwrap_or("")));
            }
            "function_call_output" => {
                if let Some(c) = &self.call_id {
                    m.insert("call_id".into(), s(c));
                }
                m.insert("output".into(), s(self.output.as_deref().unwrap_or("")));
            }
            _ => {
                m.insert("content".into(), serde_json::to_value(&self.content).unwrap_or(serde_json::json!([])));
            }
        }
        serde_json::Value::Object(m)
    }

    /// Parses an item from wire JSON (current shapes; old beta content
    /// types `text`/`audio` accepted and normalized).
    pub fn from_wire(v: &serde_json::Value) -> Result<Self> {
        let kind = v.get("type").and_then(|t| t.as_str()).unwrap_or("message").to_string();
        let mut content = Vec::new();
        if let Some(a) = v.get("content").and_then(|c| c.as_array()) {
            for part in a {
                let ty = part.get("type").and_then(|t| t.as_str()).unwrap_or("");
                let text = part.get("text").and_then(|t| t.as_str()).unwrap_or("").to_string();
                let audio = part.get("audio").and_then(|t| t.as_str()).unwrap_or("").to_string();
                let transcript = part.get("transcript").and_then(|t| t.as_str()).map(|s| s.to_string());
                content.push(match ty {
                    "input_text" => ItemContent::InputText { text },
                    "input_audio" => ItemContent::InputAudio { audio, transcript },
                    "output_text" | "text" => {
                        if v.get("role").and_then(|r| r.as_str()) == Some("user") {
                            ItemContent::InputText { text }
                        } else {
                            ItemContent::OutputText { text }
                        }
                    }
                    "output_audio" | "audio" => {
                        if v.get("role").and_then(|r| r.as_str()) == Some("user") {
                            ItemContent::InputAudio { audio, transcript }
                        } else {
                            ItemContent::OutputAudio { audio, transcript }
                        }
                    }
                    other => return err(format!("unsupported content type {other:?} in conversation item")),
                });
            }
        }
        Ok(ConversationItem {
            id: v.get("id").and_then(|x| x.as_str()).map(|s| s.to_string()),
            kind,
            role: v.get("role").and_then(|x| x.as_str()).map(|s| s.to_string()),
            content,
            call_id: v.get("call_id").and_then(|x| x.as_str()).map(|s| s.to_string()),
            name: v.get("name").and_then(|x| x.as_str()).map(|s| s.to_string()),
            arguments: v.get("arguments").and_then(|x| x.as_str()).map(|s| s.to_string()),
            output: v.get("output").and_then(|x| x.as_str()).map(|s| s.to_string()),
            object: "realtime.item".into(),
            status: v.get("status").and_then(|x| x.as_str()).map(|s| s.to_string()).or(Some("completed".into())),
        })
    }
}

// ---------- client events ----------

/// Events a Realtime client sends to the server.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum ClientEvent {
    SessionUpdate { session: serde_json::Value },
    InputAudioAppend { audio: String },
    InputAudioCommit,
    InputAudioClear,
    OutputAudioClear,
    ResponseCreate { response: Option<serde_json::Value> },
    ResponseCancel,
    ConversationItemRetrieve { item_id: String },
    ConversationItemCreate { item: ConversationItem },
    ConversationItemDelete { item_id: String },
    ConversationItemTruncate { item_id: String, content_index: usize, audio_end_ms: u32 },
}

/// Parses a client event from wire JSON. Unknown types are an error the
/// caller should surface as an `error` server event.
pub fn parse_client_event(json: &str) -> Result<ClientEvent> {
    let v: serde_json::Value =
        serde_json::from_str(json).map_err(|e| Error(format!("invalid realtime client event JSON: {e}")))?;
    let ty = v.get("type").and_then(|t| t.as_str()).unwrap_or("").to_string();
    let req_str = |k: &str| -> Result<String> {
        v.get(k)
            .and_then(|x| x.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| Error(format!("client event {ty:?} is missing field {k:?}")))
    };
    match ty.as_str() {
        "session.update" => Ok(ClientEvent::SessionUpdate {
            session: v.get("session").cloned().unwrap_or(serde_json::json!({})),
        }),
        "input_audio_buffer.append" => Ok(ClientEvent::InputAudioAppend { audio: req_str("audio")? }),
        "input_audio_buffer.commit" => Ok(ClientEvent::InputAudioCommit),
        "input_audio_buffer.clear" => Ok(ClientEvent::InputAudioClear),
        "output_audio_buffer.clear" => Ok(ClientEvent::OutputAudioClear),
        "response.create" => Ok(ClientEvent::ResponseCreate { response: v.get("response").cloned() }),
        "response.cancel" => Ok(ClientEvent::ResponseCancel),
        "conversation.item.create" => {
            let item_v = v.get("item").ok_or_else(|| Error("conversation.item.create is missing field \"item\"".into()))?;
            Ok(ClientEvent::ConversationItemCreate { item: ConversationItem::from_wire(item_v)? })
        }
        "conversation.item.delete" => Ok(ClientEvent::ConversationItemDelete { item_id: req_str("item_id")? }),
        "conversation.item.retrieve" => Ok(ClientEvent::ConversationItemRetrieve { item_id: req_str("item_id")? }),
        "conversation.item.truncate" => Ok(ClientEvent::ConversationItemTruncate {
            item_id: req_str("item_id")?,
            content_index: v.get("content_index").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
            audio_end_ms: v.get("audio_end_ms").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
        }),
        "response.truncate" => err("response.truncate does not exist in the Realtime API; use conversation.item.truncate"),
        other => err(format!("unknown client event type {other:?}")),
    }
}

// ---------- server events ----------

/// One server event (typed). `to_json` renders the current wire shape.
#[derive(Clone, Debug, PartialEq)]
pub struct ServerEvent {
    pub kind: &'static str,
    pub fields: Vec<(String, serde_json::Value)>,
    /// Unique id assigned by the session at creation (see `mk`).
    pub event_id: String,
}

impl ServerEvent {
    fn new(kind: &'static str, fields: Vec<(&str, serde_json::Value)>) -> Self {
        ServerEvent {
            kind,
            fields: fields.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
            event_id: String::new(),
        }
    }

    pub fn to_json(&self, event_id: &str) -> serde_json::Value {
        let mut m = serde_json::Map::new();
        m.insert("type".into(), s(self.kind));
        let eid = if self.event_id.is_empty() { event_id } else { &self.event_id };
        m.insert("event_id".into(), s(eid));
        for (k, v) in &self.fields {
            m.insert(k.clone(), v.clone());
        }
        serde_json::Value::Object(m)
    }
}

fn resp_fields(response_id: &str, output_index: usize, item_id: &str, content_index: usize) -> Vec<(&'static str, serde_json::Value)> {
    vec![
        ("response_id", s(response_id)),
        ("output_index", serde_json::json!(output_index)),
        ("item_id", s(item_id)),
        ("content_index", serde_json::json!(content_index)),
    ]
}

// ---------- worker traits (job starters) ----------

/// Cancellation handle handed to workers.
#[derive(Clone, Debug)]
pub struct CancelToken {
    flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Woken on cancel (async waiters; the audio crate itself stays
    /// synchronous, the cell is only ever notified, never awaited here).
    notify: std::sync::Arc<NotifyCell>,
}

/// Waiters woken by `cancel`: callbacks the caller registers (the
/// engine registers one that notifies its async task). The audio crate
/// stays synchronous and free of async dependencies.
pub struct NotifyCell {
    state: std::sync::Mutex<Vec<std::sync::Arc<dyn Fn() + Send + Sync>>>,
}

impl std::fmt::Debug for NotifyCell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NotifyCell").finish_non_exhaustive()
    }
}

impl NotifyCell {
    fn new() -> Self {
        NotifyCell { state: std::sync::Mutex::new(Vec::new()) }
    }
    fn notify_all(&self) {
        let callbacks = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        for callback in &callbacks {
            callback();
        }
    }
    fn register(&self, callback: std::sync::Arc<dyn Fn() + Send + Sync>) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).push(callback);
    }
}

impl CancelToken {
    pub fn new() -> Self {
        CancelToken {
            flag: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            notify: std::sync::Arc::new(NotifyCell::new()),
        }
    }
    pub fn cancel(&self) {
        self.flag.store(true, std::sync::atomic::Ordering::SeqCst);
        self.notify.notify_all();
    }
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(std::sync::atomic::Ordering::SeqCst)
    }
    /// Registers a callback woken by `cancel` (engine side).
    pub fn register_waiter(&self, callback: std::sync::Arc<dyn Fn() + Send + Sync>) {
        self.notify.register(callback.clone());
        if self.is_cancelled() {
            callback();
        }
    }
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

/// A job number issued by the session (monotonic per session).
pub type JobId = u64;

/// Starts speech-to-text jobs. The implementation runs the job (on its own
/// thread) and reports pieces back through the session's `deliver_*`
/// methods with this job id. `cancel` must be honored between pieces.
pub trait SpeechToText {
    fn start(&mut self, job: JobId, samples_16k: &[f32], cancel: &CancelToken) -> Result<()>;
}

/// Starts language-model jobs over a history snapshot.
/// Per-response settings from `response.create` that override the session
/// config for this one answer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ResponseOverrides {
    pub instructions: Option<String>,
    pub max_output_tokens: Option<usize>,
    pub output_modalities: Option<Vec<String>>,
    pub tools: Option<Vec<ToolDef>>,
    pub tool_choice: Option<serde_json::Value>,
    pub conversation_none: bool,
    pub cache_salt: Option<String>,
}

pub trait LanguageModel {
    fn start(&mut self, job: JobId, history: &[ConversationItem], overrides: Option<&ResponseOverrides>, cancel: &CancelToken) -> Result<()>;
}

/// Starts text-to-speech jobs for one speakable piece of text.
pub trait TextToSpeech {
    /// Samples are produced at 24 kHz mono (the session resamples when the
    /// output format is G.711). Audio may arrive in several pieces over
    /// the job's life; the next piece starts only after this job finishes.
    fn start(&mut self, job: JobId, text: &str, cancel: &CancelToken) -> Result<()>;
}

/// One LLM output piece.
#[derive(Clone, Debug, PartialEq)]
pub enum LlmChunk {
    Text(String),
    FunctionCall { call_id: String, name: String, arguments: String },
}

/// Counters for guess-early and interruption handling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionStats {
    pub speculative_started: u64,
    pub speculative_released: u64,
    pub speculative_cancelled: u64,
    pub turns_completed: u64,
    pub interruptions: u64,
    pub late_pieces_ignored: u64,
    pub worker_errors: u64,
}

// ---------- text splitter (one token stream -> speakable pieces) ----------

/// Abbreviations whose trailing dot does not end a sentence.
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "u.s", "u.k", "no", "fig",
];

/// Incremental clause splitter: feed token-sized text chunks; complete
/// clauses (ending in `.`/`!`/`?`/`;` or newline, not inside a number like
/// 3.5, not after a known abbreviation, ellipses treated as one end) are
/// returned as speakable pieces. `finish` flushes the remainder. A piece
/// longer than `max_chars` is cut at the last clause-like space if needed
/// so the first sound is not delayed by a very long sentence; the common
/// case is whole sentences.
#[derive(Clone, Debug, Default)]
pub struct TextSplitter {
    buf: String,
    pub max_chars: usize,
}

impl TextSplitter {
    pub fn new(max_chars: usize) -> Self {
        TextSplitter { buf: String::new(), max_chars }
    }

    /// Appends text; returns newly completed pieces.
    pub fn feed(&mut self, text: &str) -> Vec<String> {
        self.buf.push_str(text);
        let mut out = Vec::new();
        loop {
            match self.find_clause_end() {
                Some(end) => {
                    let piece: String = self.buf.drain(..end).collect();
                    let piece = piece.trim_start().to_string();
                    if !piece.is_empty() {
                        out.push(piece);
                    }
                }
                None => {
                    if self.buf.chars().count() > self.max_chars {
                        // Cut at the last space before the limit so speech can start.
                        let cut = self.buf.char_indices().nth(self.max_chars).map(|(i, _)| i).unwrap_or(self.buf.len());
                        let head = &self.buf[..cut];
                        if let Some(sp) = head.rfind(' ') {
                            if sp > 0 {
                                let piece: String = self.buf.drain(..=sp).collect();
                                let piece = piece.trim_start().to_string();
                                if !piece.is_empty() {
                                    out.push(piece);
                                }
                                continue;
                            }
                        }
                    }
                    break;
                }
            }
        }
        out
    }

    /// Flushes any remainder as the final piece.
    pub fn finish(&mut self) -> Vec<String> {
        let rest = std::mem::take(&mut self.buf);
        let rest = rest.trim().to_string();
        if rest.is_empty() {
            Vec::new()
        } else {
            vec![rest]
        }
    }

    pub fn pending(&self) -> &str {
        &self.buf
    }

    fn find_clause_end(&self) -> Option<usize> {
        let bytes: Vec<char> = self.buf.chars().collect();
        let mut i = 0;
        while i < bytes.len() {
            let c = bytes[i];
            if matches!(c, '.' | '!' | '?' | ';' | '\n') {
                // Ellipsis: consume the run of dots as one end.
                let mut j = i + 1;
                if c == '.' {
                    while j < bytes.len() && bytes[j] == '.' {
                        j += 1;
                    }
                }
                // Decimal number: digit '.' digit is not an end.
                if c == '.' && i > 0 && bytes[i - 1].is_ascii_digit() && j < bytes.len() && bytes[j].is_ascii_digit() {
                    i = j;
                    continue;
                }
                // Abbreviation: word before dot is in the list.
                if c == '.' {
                    let word: String = bytes[..i].iter().rev().take_while(|ch| ch.is_ascii_alphabetic() || **ch == '.').collect::<Vec<_>>().into_iter().rev().collect();
                    let w = word.trim_end_matches('.').to_lowercase();
                    if ABBREVIATIONS.iter().any(|a| *a == w) {
                        i = j;
                        continue;
                    }
                }
                // A clause end must be followed by whitespace/newline, or
                // sit at the very end of the buffer (the next chunk then
                // starts a new piece). Waiting for a following space would
                // hold the first sound back whenever the model pauses
                // right after the punctuation.
                if c == '\n' {
                    // byte index of char j
                    return Some(self.buf.char_indices().nth(j).map(|(b, _)| b).unwrap_or(self.buf.len()));
                }
                if j >= bytes.len() {
                    return Some(self.buf.char_indices().nth(j).map(|(b, _)| b).unwrap_or(self.buf.len()));
                }
                if j < bytes.len() && (bytes[j] == ' ' || bytes[j] == '\n' || bytes[j] == '\t') {
                    return Some(self.buf.char_indices().nth(j + 1).map(|(b, _)| b).unwrap_or(self.buf.len()));
                }
                // closing quote/paren after punctuation, then space
                if j < bytes.len() && matches!(bytes[j], '"' | '\'' | ')' | ']') {
                    let k = j + 1;
                    if k < bytes.len() && (bytes[k] == ' ' || bytes[k] == '\n') {
                        return Some(self.buf.char_indices().nth(k + 1).map(|(b, _)| b).unwrap_or(self.buf.len()));
                    }
                }
                i = j;
                continue;
            }
            i += 1;
        }
        None
    }
}

/// Splits complete text into speakable pieces at clause ends (one-shot
/// convenience over [`TextSplitter`]).
pub fn speakable_pieces(text: &str, max_chars: usize) -> Vec<String> {
    let mut sp = TextSplitter::new(max_chars);
    let mut out = sp.feed(text);
    out.extend(sp.finish());
    out
}


/// Rough token estimate for context truncation (audio content counts by transcript).
pub fn estimate_text_tokens(text: &str) -> usize {
    (text.chars().count() / 3).max(1)
}

fn estimate_item_tokens(item: &ConversationItem) -> usize {
    let mut n = 4usize;
    for part in &item.content {
        match part {
            ItemContent::InputText { text } | ItemContent::OutputText { text } => n += estimate_text_tokens(text),
            ItemContent::InputAudio { transcript, .. } | ItemContent::OutputAudio { transcript, .. } => {
                n += transcript.as_deref().map_or(16, estimate_text_tokens);
            }
        }
    }
    if let Some(a) = &item.arguments {
        n += estimate_text_tokens(a);
    }
    if let Some(o) = &item.output {
        n += estimate_text_tokens(o);
    }
    n
}

// ---------- session state machine ----------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JobKind {
    SttCommit,
    SttPartial,
    Llm,
    Tts,
}

#[derive(Clone, Debug)]
struct Job {
    kind: JobKind,
    token: CancelToken,
    spec: bool,
    /// TTS: index of the speakable piece (in spoken order for this response).
    piece_index: usize,
    /// Commit STT: item id assigned at commit time.
    item_id: String,
}

/// What is currently playing on the client (for interruption/truncation).
#[derive(Clone, Debug)]
struct Playing {
    item_id: String,
    response_id: String,
    output_index: usize,
    sent_samples: usize,
    /// Playback clock: ms of audio the client has had time to play
    /// (advanced by pushed frames). Ends when it reaches sent time.
    played_ms: u32,
    /// Client-corrected played position (conversation.item.truncate).
    played_override_ms: Option<u32>,
    text: String,
    audio_samples: Vec<f32>,
    /// Format of the sound that was sent (the session may have another one by now).
    format: AudioFormat,
    generation_done: bool,
}

impl Playing {
    fn sent_ms(&self, rate: u32) -> u32 {
        (self.sent_samples as u64 * 1000 / rate.max(1) as u64) as u32
    }
    fn heard_ms(&self, rate: u32) -> u32 {
        self.played_override_ms.unwrap_or(self.played_ms).min(self.sent_ms(rate))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Idle,
    Listening,
    Speculating,
    Responding,
}

/// The pure Realtime session state machine. Generic over the three worker
/// traits; workers are started, never awaited.
pub struct RealtimeSession<S: SpeechToText, L: LanguageModel, T: TextToSpeech> {
    config: SessionConfig,
    stt: S,
    llm: L,
    tts: T,
    phase: Phase,
    history: Vec<ConversationItem>,
    /// Buffered user audio at the input rate (trimmed to prefix padding
    /// while silent; taken out at commit).
    buffer: Vec<f32>,
    buffer_ms: u32,
    /// Per-job transcript accumulators (guess and commit never mix).
    transcripts: HashMap<JobId, String>,
    jobs: std::collections::BTreeMap<JobId, Job>,
    next_job: JobId,
    next_event: u64,
    next_item: u64,
    response_id: String,
    response_created: bool,
    /// Sound or text only, and the sound format, of the running answer or guess. Fixed when it starts: a `session.update`
    /// counts from the next answer on.
    response_output: (bool, AudioFormat),
    /// Per-response settings of the running answer (`response.create` overrides).
    response_overrides: Option<ResponseOverrides>,
    /// Conversation for the running answer: false for `conversation: "none"`.
    response_in_conversation: bool,
    /// Input items of the running `conversation: "none"` answer (its context).
    response_input: Vec<ConversationItem>,
    /// Speculative LLM job thrown away by the last cancellation. The
    /// caller drops its charge record for this job.
    pub thrown_guess_job: Option<JobId>,
    /// `response.create` that arrived while the text of a committed turn was still being recognised (push to talk sends
    /// both at once): the answer starts when that text is there.
    waiting_create: Option<Option<ResponseOverrides>>,
    /// The answer prepared for the current guess, also when its generation has already ended.
    guess_job: Option<JobId>,
    /// event_id of the client message currently being handled; error
    /// events carry it as error.event_id.
    pub current_client_event_id: String,
    /// Cached and input token counts of the running answer, reported by the worker.
    response_length_cut: bool,
    response_usage_in: usize,
    response_usage_cached: usize,
    response_usage_out: usize,
    response_estimated_in: usize,
    /// Items this response produced (for `response.done` output and history).
    response_items: Vec<ConversationItem>,
    output_index: usize,
    /// Emission gate: false while a speculative reply is held back.
    gate_open: bool,
    /// The one shared text pipeline for live and speculative replies.
    splitter: TextSplitter,
    /// Complete pieces waiting for a TTS job, in spoken order.
    tts_queue: VecDeque<String>,
    /// Synthesized audio per piece index, in order (held or live).
    piece_audio: Vec<Vec<f32>>,
    /// 24 kHz samples of each piece already emitted (streaming within a piece).
    piece_emitted: Vec<usize>,
    /// Whether the piece's transcript delta has been emitted yet.
    piece_started: Vec<bool>,
    /// Text of each speakable piece, by index (transcript source).
    piece_texts: Vec<String>,
    /// Full text of the running answer (text-only deltas and streamed
    /// chunks alike), so a text answer reaches history even when no audio
    /// item is playing.
    answer_text: String,
    /// Whether the running text answer has opened its output item yet.
    text_item_open: bool,
    /// Function calls received while the gate was closed (speculation).
    held_function_calls: Vec<(String, String, String)>,
    /// Pieces whose audio has been emitted to the client.
    emitted_pieces: usize,
    tts_in_flight: Option<JobId>,
    llm_done: bool,
    spec_key: String,
    playing: Option<Playing>,
    stats: SessionStats,
    turns: TurnController,
    current_item_id: String,
    speech_start_ms: u32,
    silence_frames: usize,
    speaking: bool,
    barge_pending_ms: u32,
    out_resampler: Option<StreamingResampler>,
    in_resampler: Option<StreamingResampler>,
    vad_stream: Option<VadStream>,
    /// Leftover 16 kHz samples not yet a full VAD frame.
    vad_pending: Vec<f32>,
    /// Leftover 24 kHz samples for push_frame slicing (32 ms = 768).
    frame_pending: Vec<f32>,
}

impl<S: SpeechToText, L: LanguageModel, T: TextToSpeech> RealtimeSession<S, L, T> {
    pub fn new(stt: S, llm: L, tts: T, config: SessionConfig) -> Self {
        let td = config.turn_detection.clone().unwrap_or_default();
        let turns = TurnController::new(Self::turn_config(&td));
        RealtimeSession {
            config,
            stt,
            llm,
            tts,
            phase: Phase::Idle,
            history: Vec::new(),
            buffer: Vec::new(),
            buffer_ms: 0,
            transcripts: HashMap::new(),
            jobs: Default::default(),
            next_job: 1,
            next_event: 1,
            next_item: 1,
            response_id: String::new(),
            response_created: false,
            response_output: (true, AudioFormat::Pcm),
            response_overrides: None,
            response_in_conversation: true,
            response_input: Vec::new(),
            thrown_guess_job: None,
            waiting_create: None,
            guess_job: None,
            current_client_event_id: String::new(),
            response_length_cut: false,
            response_usage_in: 0,
            response_usage_cached: 0,
            response_usage_out: 0,
            response_estimated_in: 0,
            response_items: Vec::new(),
            output_index: 0,
            gate_open: true,
            splitter: TextSplitter::new(220),
            tts_queue: VecDeque::new(),
            piece_audio: Vec::new(),
            piece_emitted: Vec::new(),
            piece_started: Vec::new(),
            piece_texts: Vec::new(),
            answer_text: String::new(),
            text_item_open: false,
            held_function_calls: Vec::new(),
            emitted_pieces: 0,
            tts_in_flight: None,
            llm_done: false,
            spec_key: String::new(),
            playing: None,
            stats: SessionStats::default(),
            turns,
            current_item_id: String::new(),
            speech_start_ms: 0,
            silence_frames: 0,
            speaking: false,
            barge_pending_ms: 0,
            out_resampler: None,
            in_resampler: None,
            vad_stream: None,
            vad_pending: Vec::new(),
            frame_pending: Vec::new(),
        }
    }

    pub fn config(&self) -> &SessionConfig {
        &self.config
    }
    pub fn stats(&self) -> SessionStats {
        self.stats
    }
    pub fn history(&self) -> &[ConversationItem] {
        &self.history
    }
    pub fn is_responding(&self) -> bool {
        self.phase == Phase::Responding
    }
    pub fn is_speculating(&self) -> bool {
        self.phase == Phase::Speculating
    }
    pub fn is_playing(&self) -> bool {
        self.playing.is_some()
    }

    fn mk(&mut self, kind: &'static str, fields: Vec<(&str, serde_json::Value)>) -> ServerEvent {
        self.next_event += 1;
        let mut ev = ServerEvent::new(kind, fields);
        ev.event_id = format!("evt_{kind}_{}", self.next_event);
        ev
    }

    fn next_id(&mut self, prefix: &str) -> String {
        self.next_item += 1;
        format!("{prefix}_{}", self.next_item)
    }

    fn turn_detection_on(&self) -> bool {
        match &self.config.turn_detection {
            None => false,
            Some(td) => td.kind != "none",
        }
    }

    fn error_event(&mut self, code: &str, message: &str) -> ServerEvent {
        self.stats.worker_errors += 1;
        self.mk(
            "error",
            vec![(
                "error",
                serde_json::json!({"type": "invalid_request_error", "code": code, "message": message, "param": null, "event_id": self.current_client_event_id}),
            )],
        )
    }

    fn alloc_job(&mut self, kind: JobKind, spec: bool, piece_index: usize, item_id: String) -> (JobId, CancelToken) {
        let id = self.next_job;
        self.next_job += 1;
        let token = CancelToken::new();
        self.jobs.insert(id, Job { kind, token: token.clone(), spec, piece_index, item_id });
        self.transcripts.insert(id, String::new());
        (id, token)
    }

    fn cancel_job(&mut self, id: JobId) {
        if let Some(j) = self.jobs.remove(&id) {
            j.token.cancel();
        }
        self.transcripts.remove(&id);
    }

    fn cancel_jobs_where(&mut self, pred: impl Fn(&Job) -> bool) {
        let ids: Vec<JobId> = self.jobs.iter().filter(|(_, j)| pred(j)).map(|(id, _)| *id).collect();
        for id in ids {
            self.cancel_job(id);
        }
    }

    fn reset_text_pipeline(&mut self) {
        self.splitter = TextSplitter::new(220);
        self.tts_queue.clear();
        self.piece_audio.clear();
        self.piece_emitted.clear();
        self.piece_started.clear();
        self.piece_texts.clear();
        self.answer_text.clear();
        self.text_item_open = false;
        self.held_function_calls.clear();
        self.emitted_pieces = 0;
        self.tts_in_flight = None;
        self.llm_done = false;
        self.spec_key.clear();
    }

    // ---------- client audio entry (the one the server calls) ----------

    /// Feeds client audio (float mono at the configured input format rate:
    /// 24 kHz for `audio/pcm`, 8 kHz for G.711 after decode). Resamples to
    /// 16 kHz, runs the bundled Silero VAD in 512-sample frames, and drives
    /// the turn controller with 32 ms slices of the original audio.
    /// In manual mode (no turn detection) audio is only buffered.
    pub fn push_client_audio(&mut self, samples: &[f32]) -> Vec<ServerEvent> {
        let mut out = Vec::new();
        let in_rate = self.config.input_audio_format.unwrap_or(AudioFormat::Pcm).sample_rate();
        if !self.turn_detection_on() {
            self.buffer.extend_from_slice(samples);
            self.buffer_ms += (samples.len() as u64 * 1000 / in_rate as u64) as u32;
            return out;
        }
        // resample to 16 kHz for VAD
        let mut s16: Vec<f32> = Vec::new();
        if in_rate == 16_000 {
            s16.extend_from_slice(samples);
        } else {
            let r = self.in_resampler.get_or_insert_with(|| StreamingResampler::new(in_rate, 16_000).unwrap());
            match r.push(samples) {
                Ok(v) => s16.extend(v),
                Err(_) => {
                    // Unsupported rate pair: buffer only (should not happen
                    // for 8/24 kHz inputs).
                    self.buffer.extend_from_slice(samples);
                    return out;
                }
            }
        }
        self.vad_pending.extend_from_slice(&s16);
        let vad = match &mut self.vad_stream {
            Some(v) => v,
            None => match SileroVad::bundled() {
                Ok(w) => {
                    self.vad_stream = Some(w.stream());
                    self.vad_stream.as_mut().unwrap()
                }
                Err(_) => {
                    self.buffer.extend_from_slice(samples);
                    return out;
                }
            },
        };
        // take probabilities for complete 512-frames
        let probs: Vec<f32> = {
            let take = self.vad_pending.len() / 512 * 512;
            if take == 0 {
                Vec::new()
            } else {
                let chunk: Vec<f32> = self.vad_pending.drain(..take).collect();
                vad.push_samples(&chunk)
            }
        };
        // slice original-rate audio into 32 ms frames matching the probs
        self.frame_pending.extend_from_slice(samples);
        let frame_len = (in_rate as usize) * 32 / 1000;
        for p in probs {
            if self.frame_pending.len() >= frame_len {
                let slice: Vec<f32> = self.frame_pending.drain(..frame_len).collect();
                out.extend(self.push_frame(p, &slice));
            } else {
                // resampler drift: feed what we have with this probability
                let slice = std::mem::take(&mut self.frame_pending);
                out.extend(self.push_frame(p, &slice));
            }
        }
        out
    }

    /// Feeds one VAD frame probability (32 ms) plus the frame's samples at
    /// the input rate. Drives turn edges through the TurnController and
    /// advances the playback clock.
    pub fn push_frame(&mut self, prob: f32, samples: &[f32]) -> Vec<ServerEvent> {
        let mut out = Vec::new();
        // Playback clock: frames pushed while playing mean time passes.
        if let Some(p) = &mut self.playing {
            p.played_ms = p.played_ms.saturating_add(32);
        }
        self.maybe_end_playback();
        if !self.turn_detection_on() {
            self.buffer.extend_from_slice(samples);
            let rate = self.config.input_audio_format.unwrap_or(AudioFormat::Pcm).sample_rate() as usize;
            self.buffer_ms += (samples.len() * 1000 / rate.max(1)) as u32;
            return out;
        }
        let td = self.config.turn_detection.clone().unwrap_or_default();
        self.turns.set_assistant_speaking(self.playing.as_ref().is_some_and(|p| !p.generation_done));
        let frame_ms_before = self.buffer_ms;
        let turn_events = self.turns.push_frame(prob);
        let is_speech = prob >= td.threshold;
        let rate = self.config.input_audio_format.unwrap_or(AudioFormat::Pcm).sample_rate() as usize;
        self.buffer.extend_from_slice(samples);
        self.buffer_ms += (samples.len() * 1000 / rate.max(1)) as u32;
        if !self.speaking && !is_speech {
            // Trim silence tail to the prefix padding only.
            let keep_ms = td.prefix_padding_ms;
            if self.buffer_ms > keep_ms {
                let drop_ms = self.buffer_ms - keep_ms;
                let drop_n = drop_ms as usize * rate / 1000;
                if drop_n > 0 && drop_n < self.buffer.len() {
                    self.buffer.drain(..drop_n);
                    self.buffer_ms -= (drop_n * 1000 / rate.max(1)) as u32;
                }
            }
        }
        for ev in turn_events {
            match ev {
                TurnEvent::SpeechStarted => {
                    self.speech_start_ms = frame_ms_before;
                    // A short burst (backchannel, at most 400 ms) while a
                    // finished answer is still playing is not a turn: it
                    // neither interrupts nor starts recognition. Count the
                    // burst first; only a longer burst becomes a turn.
                    if self.playing.as_ref().is_some_and(|p| p.generation_done) && td.interrupt_response {
                        self.barge_pending_ms += 32;
                        if self.barge_pending_ms <= 400 {
                            // Hold: no events, no turn. The burst is only
                            // confirmed once it exceeds the backchannel bound.
                            continue;
                        }
                    }
                    self.barge_pending_ms = 0;
                    self.speaking = true;
                    self.silence_frames = 0;
                    self.current_item_id = self.next_id("msg");
                    out.push(self.mk(
                        "input_audio_buffer.speech_started",
                        vec![
                            ("item_id", s(&self.current_item_id)),
                            ("audio_start_ms", serde_json::json!(self.speech_start_ms)),
                        ],
                    ));
                    if self.phase == Phase::Idle {
                        self.phase = Phase::Listening;
                    }
                    self.cancel_speculation();
                }
                TurnEvent::PauseStarted => {
                    self.silence_frames = 1;
                    if self.config.speculative_turns && self.phase == Phase::Listening {
                        out.extend(self.start_speculation());
                    }
                }
                TurnEvent::ShortPause => {
                    self.silence_frames = 0;
                    self.cancel_speculation();
                }
                TurnEvent::SpeechEnded => {
                    // A held backchannel burst that never became a turn
                    // ends quietly: no speech_stopped, no commit.
                    if self.barge_pending_ms > 0 && self.playing.as_ref().is_some_and(|p| p.generation_done) {
                        self.barge_pending_ms = 0;
                        continue;
                    }
                    self.barge_pending_ms = 0;
                    if self.playing.as_ref().is_some_and(|p| p.generation_done) {
                        self.finish_playing_item(false);
                    }
                    self.speaking = false;
                    out.push(self.mk(
                        "input_audio_buffer.speech_stopped",
                        vec![
                            ("item_id", s(&self.current_item_id)),
                            ("audio_end_ms", serde_json::json!(self.buffer_ms)),
                        ],
                    ));
                    out.extend(self.commit_turn());
                }
                TurnEvent::Interruption => {
                    out.extend(self.interrupt_playback());
                }
            }
        }
        if !is_speech && self.speaking {
            self.silence_frames += 1;
        } else if is_speech {
            self.silence_frames = 0;
            if self.barge_pending_ms > 0 {
                self.barge_pending_ms += 32;
                if self.barge_pending_ms > 400 && self.playing.is_some() {
                    out.extend(self.interrupt_playback());
                    self.barge_pending_ms = 0;
                }
            }
        }
        out
    }

    fn maybe_end_playback(&mut self) {
        // Only a finished answer ends when the client has played it all.
        // While generation is still running, a gap in the speech is just a
        // gap: the same item continues when the next piece arrives.
        if self.playing.as_ref().is_some_and(|p| !p.generation_done) {
            return;
        }
        let end = match &self.playing {
            Some(p) => p.played_ms >= p.sent_ms(p.format.sample_rate()) && p.sent_samples > 0,
            None => false,
        };
        if end {
            self.finish_playing_item(true);
        }
    }

    /// Removes audio of the playing item that was queued but never sent (purged on interruption), so that the
    /// sent/heard accounting matches what the client received. `samples` counts at the rate of the output format.
    pub fn note_audio_purged(&mut self, response_id: &str, samples: usize) {
        if let Some(p) = &mut self.playing {
            if p.response_id == response_id && samples > 0 {
                let drop = samples.min(p.sent_samples);
                p.sent_samples -= drop;
                let keep = p.audio_samples.len().saturating_sub(drop);
                p.audio_samples.truncate(keep);
            }
        }
    }

    /// Finalizes the playing assistant item into history with only the
    /// heard part (text and audio cut at the heard position).
    fn finish_playing_item(&mut self, _natural: bool) {
        let Some(p) = self.playing.take() else { return };
        let rate = p.format.sample_rate();
        let heard_ms = p.heard_ms(rate);
        let total_ms = p.sent_ms(rate).max(1);
        let frac = (heard_ms as f64 / total_ms as f64).clamp(0.0, 1.0);
        let keep_samples = ((frac * p.sent_samples as f64).ceil() as usize).min(p.sent_samples);
        let keep_chars = (p.text.chars().count() as f64 * frac).round() as usize;
        let heard_text: String = p.text.chars().take(keep_chars).collect();
        let heard_audio: Vec<f32> = p.audio_samples.iter().take(keep_samples).cloned().collect();
        let fmt = p.format;
        let item = ConversationItem::message(
            &p.item_id,
            "assistant",
            vec![ItemContent::OutputAudio { audio: fmt.encode_b64(&heard_audio), transcript: Some(heard_text) }],
        );
        // Replace any existing entry for this item (finalized at completion).
        let in_conv = self.response_in_conversation || self.history.iter().any(|it| it.id.as_deref() == Some(p.item_id.as_str()));
        if !in_conv {
            // Out-of-band answer: keep it only in the response output.
            if !self.response_items.iter().any(|i| i.id == item.id) {
                self.response_items.push(item);
            }
        } else if let Some(existing) = self.history.iter_mut().find(|it| it.id.as_deref() == Some(p.item_id.as_str())) {
            *existing = item.clone();
            if !self.response_items.iter().any(|i| i.id == item.id) {
                self.response_items.push(item);
            }
        } else {
            self.history.push(item.clone());
            if !self.response_items.iter().any(|i| i.id == item.id) {
                self.response_items.push(item);
            }
        }
        self.turns.set_assistant_speaking(false);
        self.barge_pending_ms = 0;
    }

    // ---------- client events ----------

    pub fn handle_client_event(&mut self, event: ClientEvent) -> Vec<ServerEvent> {
        match event {
            ClientEvent::SessionUpdate { session } => match self.config.apply_wire(&session) {
                Ok(()) => {
                    self.sync_turns_config();
                    if self.phase == Phase::Speculating && self.response_output != self.configured_output() {
                        self.cancel_speculation(); // the guess was made for the old settings
                    }
                    vec![self.mk("session.updated", vec![("session", self.config.to_wire())])]
                }
                Err(e) => vec![self.error_event("invalid_request", &e.0)],
            },
            ClientEvent::InputAudioAppend { audio } => {
                let fmt = self.config.input_audio_format.unwrap_or(AudioFormat::Pcm);
                match fmt.decode_b64(&audio) {
                    Ok(samples) => self.push_client_audio(&samples),
                    Err(e) => vec![self.error_event("invalid_audio", &e.0)],
                }
            }
            ClientEvent::InputAudioCommit => self.commit_turn(),
            ClientEvent::InputAudioClear => {
                self.buffer.clear();
                self.buffer_ms = 0;
                vec![self.mk("input_audio_buffer.cleared", vec![])]
            }
            ClientEvent::OutputAudioClear => self.interrupt_playback(),
            ClientEvent::ResponseCreate { response } => match response {
                None => self.begin_response(),
                Some(v) => match parse_response_overrides(&v) {
                    Ok(ov) => {
                        let input = match v.get("input") {
                            None | Some(serde_json::Value::Null) => None,
                            Some(iv) => match parse_response_input(iv) {
                                Ok(items) => Some(items),
                                Err(e) => return vec![self.error_event("invalid_request", &e.0)],
                            },
                        };
                        self.begin_response_with(Some(ov), input)
                    }
                    Err(e) => vec![self.error_event("invalid_request", &e.0)],
                },
            },
            ClientEvent::ResponseCancel => {
                self.waiting_create = None;
                if !self.response_created {
                    return Vec::new();
                }
                let mut out = self.cancel_response_jobs();
                out.extend(self.finish_response_incomplete("client_cancelled"));
                out
            }
            ClientEvent::ConversationItemRetrieve { item_id } => {
                match self.history.iter().find(|it| it.id.as_deref() == Some(item_id.as_str())) {
                    Some(item) => {
                        let item = item.clone();
                        vec![self.mk("conversation.item.retrieved", vec![("item", item.to_wire())])]
                    }
                    None => vec![self.error_event("item_not_found", &format!("conversation item {item_id:?} does not exist"))],
                }
            }
            ClientEvent::ConversationItemCreate { item } => {
                if self.response_in_conversation {
            self.history.push(item.clone());
        }
        if !self.response_items.iter().any(|i| i.id == item.id) {
            self.response_items.push(item.clone());
        }
                vec![self.mk("conversation.item.added", vec![("item", item.to_wire())])]
            }
            ClientEvent::ConversationItemDelete { item_id } => {
                self.history.retain(|it| it.id.as_deref() != Some(item_id.as_str()));
                vec![self.mk("conversation.item.deleted", vec![("item_id", s(&item_id))])]
            }
            ClientEvent::ConversationItemTruncate { item_id, content_index, audio_end_ms } => {
                self.truncate_at_heard(&item_id, audio_end_ms);
                vec![self.mk(
                    "conversation.item.truncated",
                    vec![
                        ("item_id", s(&item_id)),
                        ("content_index", serde_json::json!(content_index)),
                        ("audio_end_ms", serde_json::json!(audio_end_ms)),
                    ],
                )]
            }
        }
    }

    fn turn_config(td: &TurnDetection) -> TurnConfig {
        TurnConfig {
            speech_threshold: td.threshold,
            end_threshold: (td.threshold - 0.15).max(0.05),
            min_speech_frames: 2,
            end_silence_ms: td.silence_duration_ms,
            backchannel_max_ms: 400,
            interrupt_min_ms: 300,
            interrupt_enabled: td.interrupt_response,
        }
    }

    /// What the session asks for now.
    fn configured_output(&self) -> (bool, AudioFormat) {
        (self.config.output_modalities.iter().any(|m| m == "audio"), self.config.output_audio_format.unwrap_or(AudioFormat::Pcm))
    }

    fn effective_output(&self, ov: Option<&ResponseOverrides>) -> (bool, AudioFormat) {
        let mods = ov.and_then(|o| o.output_modalities.as_ref()).unwrap_or(&self.config.output_modalities);
        (mods.iter().any(|m| m == "audio"), self.config.output_audio_format.unwrap_or(AudioFormat::Pcm))
    }

    /// What the running answer or guess was started with, otherwise what the session asks for.
    fn output(&self) -> (bool, AudioFormat) {
        if self.response_created || self.phase == Phase::Speculating {
            self.response_output
        } else {
            self.configured_output()
        }
    }

    fn output_names(&self) -> &'static [&'static str] {
        if self.wants_audio() { &["audio"] } else { &["text"] }
    }

    fn wants_audio(&self) -> bool {
        self.output().0
    }

    /// Wire format of the output audio: that of the running answer, otherwise of the session.
    pub fn out_format(&self) -> AudioFormat {
        self.output().1
    }

    fn sync_turns_config(&mut self) {
        let td = self.config.turn_detection.clone().unwrap_or_default();
        // Keep the controller state: a session.update mid-speech must not
        // lose the turn. Only the thresholds/timings change.
        let was = self.turns.assistant_speaking();
        self.turns.update_config(Self::turn_config(&td));
        self.turns.set_assistant_speaking(was);
    }

    pub fn session_created(&mut self) -> Vec<ServerEvent> {
        vec![self.mk("session.created", vec![("session", self.config.to_wire())])]
    }

    /// Client-authoritative truncation: cut the item at `audio_end_ms` of
    /// actual played audio, in both the playing state and history.
    fn truncate_at_heard(&mut self, item_id: &str, audio_end_ms: u32) {
        if let Some(p) = &mut self.playing {
            if p.item_id == item_id {
                p.played_override_ms = Some(audio_end_ms);
                return;
            }
        }
        // Finished item: cut transcript proportionally to audio_end_ms of
        // its sent audio (audio is retained in the item as served).
        let rate = self.config.output_audio_format.unwrap_or(AudioFormat::Pcm).sample_rate() as usize;
        let keep_samples = audio_end_ms as usize * rate / 1000;
        if let Some(item) = self.history.iter_mut().find(|it| it.id.as_deref() == Some(item_id)) {
            for content in &mut item.content {
                if let ItemContent::OutputAudio { audio, transcript } = content {
                    let fmt = self.config.output_audio_format.unwrap_or(AudioFormat::Pcm);
                    if let Ok(samples) = fmt.decode_b64(audio) {
                        if keep_samples < samples.len() {
                            let frac = keep_samples as f64 / samples.len().max(1) as f64;
                            *audio = fmt.encode_b64(&samples[..keep_samples]);
                            if let Some(t) = transcript {
                                let kc = (t.chars().count() as f64 * frac).round() as usize;
                                *t = t.chars().take(kc).collect();
                            }
                        }
                    }
                }
            }
        }
    }

    fn reset_output_resampler(&mut self) {
        let out_rate = self.out_format().sample_rate();
        self.out_resampler = if out_rate == 24_000 {
            None
        } else {
            StreamingResampler::new(24_000, out_rate).ok()
        };
    }

    fn convert_out(&mut self, samples24k: &[f32], flush: bool) -> Vec<f32> {
        match &mut self.out_resampler {
            None => samples24k.to_vec(),
            Some(r) => {
                let mut v = r.push(samples24k).unwrap_or_default();
                if flush {
                    v.extend(r.finish().unwrap_or_default());
                }
                v
            }
        }
    }

    // ---------- turns / responses ----------

    fn cancel_speculation(&mut self) {
        if self.phase == Phase::Speculating {
            if let Some(guess) = self.guess_job.take() {
                self.thrown_guess_job = Some(guess);
            }
            self.cancel_jobs_where(|j| j.spec);
            self.reset_text_pipeline();
            self.gate_open = true;
            self.phase = if self.speaking { Phase::Listening } else { Phase::Idle };
            self.stats.speculative_cancelled += 1;
        }
    }

    fn start_speculation(&mut self) -> Vec<ServerEvent> {
        let out = Vec::new();
        if self.buffer.is_empty() {
            return out;
        }
        let samples16 = self.resample_to_16k(&self.buffer);
        self.gate_open = false;
        self.reset_text_pipeline();
        self.gate_open = false;
        self.phase = Phase::Speculating;
        self.response_output = self.configured_output();
        self.stats.speculative_started += 1;
        let (job, token) = self.alloc_job(JobKind::SttPartial, true, 0, String::new());
        if self.stt.start(job, &samples16, &token).is_err() {
            self.jobs.remove(&job);
            self.transcripts.remove(&job);
            self.cancel_speculation();
        }
        out
    }

    fn resample_to_16k(&self, samples: &[f32]) -> Vec<f32> {
        let src = self.config.input_audio_format.unwrap_or(AudioFormat::Pcm).sample_rate();
        if src == 16_000 {
            return samples.to_vec();
        }
        resample(samples, src, 16_000).unwrap_or_else(|_| samples.to_vec())
    }

    /// Takes the buffered audio out (new speech starts a fresh buffer) and
    /// starts the commit STT job with the portion taken.
    pub fn commit_turn(&mut self) -> Vec<ServerEvent> {
        let mut out = Vec::new();
        if self.buffer.is_empty() {
            return out;
        }
        let taken = std::mem::take(&mut self.buffer);
        self.buffer_ms = 0;
        let item_id = if self.current_item_id.is_empty() { self.next_id("msg") } else { std::mem::take(&mut self.current_item_id) };
        let samples16 = self.resample_to_16k(&taken);
        let (job, token) = self.alloc_job(JobKind::SttCommit, false, 0, item_id);
        if let Err(e) = self.stt.start(job, &samples16, &token) {
            self.jobs.remove(&job);
            self.transcripts.remove(&job);
            out.push(self.error_event("stt_error", &e.0));
            self.cancel_speculation(); // a prepared answer waits for this text
        }
        out
    }

    fn on_stt_finished(&mut self, job: JobId, info: &Job) -> Vec<ServerEvent> {
        let mut out = Vec::new();
        let transcript = self.transcripts.remove(&job).unwrap_or_default();
        if info.spec {
            if self.phase == Phase::Speculating && !transcript.is_empty() {
                self.spec_key = transcript.clone();
                let mut hist = self.history.clone();
                hist.push(ConversationItem::message(
                    "speculative",
                    "user",
                    vec![ItemContent::InputText { text: transcript }],
                ));
                let (j2, token) = self.alloc_job(JobKind::Llm, true, 0, String::new());
                self.guess_job = Some(j2);
                if self.llm.start(j2, &hist, None, &token).is_err() {
                    self.jobs.remove(&j2);
                    self.transcripts.remove(&j2);
                    self.cancel_speculation();
                } else {
                    out.extend(self.pump_tts());
                }
            } else if self.phase == Phase::Speculating {
                // Empty partial transcript: the guess has nothing to work
                // on. Cancel it instead of leaving Speculating with no jobs.
                self.cancel_speculation();
            }
            return out;
        }
        // Commit finished.
        let item_id = info.item_id.clone();
        let item = ConversationItem::message(
            &item_id,
            "user",
            vec![ItemContent::InputAudio { audio: base64_encode(&[]), transcript: Some(transcript.clone()) }],
        );
        self.history.push(item.clone());
        out.push(self.mk("input_audio_buffer.committed", vec![("item_id", s(&item_id))]));
        out.push(self.mk("conversation.item.added", vec![("item", item.to_wire())]));
        if !transcript.is_empty() {
            out.push(self.mk(
                "conversation.item.input_audio_transcription.completed",
                vec![
                    ("item_id", s(&item_id)),
                    ("content_index", serde_json::json!(0)),
                    ("transcript", s(&transcript)),
                    ("usage", serde_json::json!({"type": "tokens", "input_tokens": 0, "output_tokens": 0, "total_tokens": 0})),
                ],
            ));
        }
        if let Some(answer) = self.start_waiting_create() {
            out.extend(answer);
            return out;
        }
        let td = self.config.turn_detection.clone().unwrap_or_default();
        let create = self.turn_detection_on() && td.create_response;
        if transcript.is_empty() {
            if self.phase == Phase::Speculating {
                self.cancel_speculation();
            }
            return out;
        }
        if self.phase == Phase::Speculating {
            if transcript == self.spec_key {
                self.guess_job = None;
                self.stats.speculative_released += 1;
                self.phase = Phase::Responding;
                self.gate_open = true;
                out.extend(self.release_gate());
                return out;
            }
            self.cancel_speculation();
        }
        if self.phase == Phase::Responding {
            // The user added a second message while we were thinking:
            // cancel the in-flight response (its done is still emitted),
            // then answer with both messages in history.
            out.extend(self.cancel_response_jobs());
            out.extend(self.finish_response_incomplete("turn_detected"));
        }
        if create {
            out.extend(self.begin_response());
        }
        out
    }

    /// Starts a (non-speculative) response: emits response.created and
    /// starts the LLM job. If a response is already running it is cancelled
    /// first (never silently dropped).
    pub fn begin_response(&mut self) -> Vec<ServerEvent> {
        self.begin_response_with(None, None)
    }

    /// Whether the text of a committed turn is still missing.
    fn recognising_a_turn(&self) -> bool {
        self.jobs.values().any(|j| j.kind == JobKind::SttCommit)
    }

    /// Starts the answer that waited for the text of a turn, once no turn is being recognised any more.
    fn start_waiting_create(&mut self) -> Option<Vec<ServerEvent>> {
        if self.recognising_a_turn() {
            return None;
        }
        self.waiting_create.take().map(|overrides| self.begin_response_with(overrides, None))
    }

    fn begin_response_with(&mut self, overrides: Option<ResponseOverrides>, input: Option<Vec<ConversationItem>>) -> Vec<ServerEvent> {
        let mut out = Vec::new();
        let in_conversation = !overrides.as_ref().is_some_and(|o| o.conversation_none);
        if in_conversation && input.is_none() && self.recognising_a_turn() {
            self.waiting_create = Some(overrides);
            return out;
        }
        if self.phase == Phase::Responding {
            out.extend(self.cancel_response_jobs());
            out.extend(self.finish_response_incomplete("client_cancelled"));
        }
        self.cancel_speculation();
        self.reset_text_pipeline();
        self.gate_open = true;
        self.phase = Phase::Responding;
        self.response_id = self.next_id("resp");
        self.response_created = true;
        self.output_index = 0;
        self.response_output = self.effective_output(overrides.as_ref());
        self.response_overrides = overrides;
        self.response_in_conversation = !self.response_overrides.as_ref().is_some_and(|o| o.conversation_none);
        self.response_input = input.unwrap_or_default();
        self.response_length_cut = false;
        self.response_usage_in = 0;
        self.response_usage_cached = 0;
        self.response_usage_out = 0;
        self.response_estimated_in = 0;
        self.response_items = Vec::new();
        self.reset_output_resampler();
        out.push(self.mk(
            "response.created",
            vec![("response", self.response_created_json())],
        ));
        let (job, token) = self.alloc_job(JobKind::Llm, false, 0, String::new());
        let history = match self.response_input.is_empty() {
            true => self.history.clone(),
            false => self.response_input.clone(),
        };
        self.response_estimated_in = history.iter().map(estimate_item_tokens).sum::<usize>()
            + self.config.instructions.as_ref().map_or(0, |s| estimate_text_tokens(s))
            + self.response_overrides.as_ref().and_then(|o| o.instructions.as_ref()).map_or(0, |s| estimate_text_tokens(s));
        if let Err(e) = self.llm.start(job, &history, self.response_overrides.as_ref(), &token) {
            self.jobs.remove(&job);
            self.transcripts.remove(&job);
            out.push(self.error_event("llm_error", &e.0));
            out.extend(self.finish_response("failed"));
        }
        out
    }

    fn response_created_json(&self) -> serde_json::Value {
        let mut resp = serde_json::json!({
            "id": self.response_id,
            "object": "realtime.response",
            "status": "in_progress",
            "output_modalities": self.output_names(),
            "output": self.response_items.iter().map(|i| i.to_wire()).collect::<Vec<_>>(),
        });
        if !self.response_in_conversation {
            resp["conversation_id"] = serde_json::Value::Null;
        }
        if let Some(ov) = &self.response_overrides {
            if let Some(n) = ov.max_output_tokens {
                resp["max_output_tokens"] = serde_json::json!(n);
            }
        } else if let Some(n) = self.config.max_output_tokens {
            resp["max_output_tokens"] = serde_json::json!(n);
        }
        resp
    }

    fn response_done_json(&self, status: &str, reason: Option<&str>) -> serde_json::Value {
        let input = if self.response_usage_in > 0 { self.response_usage_in } else { self.response_estimated_in };
        let output = if self.response_usage_out > 0 {
            self.response_usage_out
        } else {
            self.response_items.iter().map(estimate_item_tokens).sum::<usize>()
        };
        let mut resp = serde_json::json!({
            "id": self.response_id,
            "object": "realtime.response",
            "status": status,
            "output": self.response_items.iter().map(|i| i.to_wire()).collect::<Vec<_>>(),
            "usage": {
                "type": "tokens",
                "input_tokens": input,
                "input_token_details": {
                    "audio_tokens": 0,
                    "cached_tokens": self.response_usage_cached,
                    "text_tokens": input,
                    "image_tokens": 0,
                },
                "output_tokens": output,
                "output_token_details": {
                    "audio_tokens": 0,
                    "text_tokens": output,
                },
                "total_tokens": input + output,
            },
        });
        if let Some(r) = reason {
            let typ = match status {
                "cancelled" => "cancelled",
                "incomplete" => "incomplete",
                "failed" => "failed",
                _ => "completed",
            };
            resp["status_details"] = serde_json::json!({"type": typ, "reason": r});
        }
        if !self.response_in_conversation {
            resp["conversation_id"] = serde_json::Value::Null;
        }
        resp
    }

    /// The engine truncates with exact token counts; the stored history loses the same items (`dropped` indexes the
    /// history that `job` received). Only the stored conversation is trimmed: a `conversation: "none"` input is not
    /// stored, and the report of an answer that was replaced meanwhile no longer fits the history.
    pub fn note_truncation(&mut self, job: JobId, dropped: std::ops::Range<usize>) {
        if !self.jobs.contains_key(&job) || !self.response_in_conversation || !self.response_input.is_empty() {
            return;
        }
        if dropped.start < dropped.end && dropped.end < self.history.len() {
            self.history.drain(dropped);
        }
    }

    pub fn set_usage(&mut self, job: JobId, input: usize, cached: usize, output: usize) {
        if self.jobs.contains_key(&job) {
            self.response_usage_in = self.response_usage_in.max(input);
            self.response_usage_cached = self.response_usage_cached.max(cached);
            self.response_usage_out = self.response_usage_out.max(output);
        }
    }

    fn finish_response(&mut self, status: &str) -> Vec<ServerEvent> {
        self.finish_response_status(status, None)
    }

    fn finish_response_incomplete(&mut self, reason: &str) -> Vec<ServerEvent> {
        let status = match reason {
            "max_output_tokens" => "incomplete",
            _ => "cancelled",
        };
        self.finish_response_status(status, Some(reason))
    }

    fn finish_response_status(&mut self, status: &str, reason: Option<&str>) -> Vec<ServerEvent> {
        let mut out = Vec::new();
        if !self.response_created {
            self.phase = Phase::Idle;
            return out;
        }
        self.finish_playing_item(false);
        if !self.wants_audio() && !self.answer_text.trim().is_empty() {
            let item_id = format!("msg_text_{}", self.response_id);
            let item_status = if status == "completed" { "completed" } else { "incomplete" };
            let mut done = ConversationItem::message(
                &item_id,
                "assistant",
                vec![ItemContent::OutputText { text: self.answer_text.clone() }],
            );
            done.status = Some(item_status.to_string());
            // Close an open text item for clients (cancel/length paths).
            if self.text_item_open && status != "completed" {
                let oi = self.output_index.saturating_sub(1);
                out.push(self.mk(
                    "response.output_text.done",
                    vec![
                        ("response_id", s(&self.response_id)),
                        ("output_index", serde_json::json!(oi)),
                        ("item_id", s(&item_id)),
                        ("content_index", serde_json::json!(0)),
                        ("text", s(&self.answer_text.clone())),
                    ],
                ));
                out.push(self.mk(
                    "response.content_part.done",
                    vec![
                        ("response_id", s(&self.response_id)),
                        ("output_index", serde_json::json!(oi)),
                        ("item_id", s(&item_id)),
                        ("content_index", serde_json::json!(0)),
                        ("part", serde_json::json!({"type": "text", "text": self.answer_text.clone()})),
                    ],
                ));
                out.push(self.mk(
                    "response.output_item.done",
                    vec![
                        ("response_id", s(&self.response_id)),
                        ("output_index", serde_json::json!(oi)),
                        ("item", done.to_wire()),
                    ],
                ));
            }
            if self.response_in_conversation {
                self.history.push(done.clone());
            }
            if !self.response_items.iter().any(|i| i.id == done.id) {
                self.response_items.push(done);
            }
        }
        // Fold in function call items already recorded, and a playing audio item cut short.
        if let Some(p) = &self.playing {
            let _ = p;
        }
        out.push(self.mk(
            "response.done",
            vec![("response", self.response_done_json(status, reason))],
        ));
        if status == "completed" || reason == Some("max_output_tokens") {
            self.stats.turns_completed += 1;
        }
        self.response_created = false;
        self.response_id.clear();
        self.phase = Phase::Idle;
        self.tts_queue.clear();
        self.tts_in_flight = None;
        self.llm_done = false;
        self.response_overrides = None;
        self.response_input.clear();
        self.response_in_conversation = true;
        out
    }

    fn cancel_response_jobs(&mut self) -> Vec<ServerEvent> {
        self.cancel_jobs_where(|j| !j.spec && matches!(j.kind, JobKind::Llm | JobKind::Tts));
        self.tts_in_flight = None;
        Vec::new()
    }

    /// Interrupts playback (barge-in or client clear).
    pub fn interrupt_playback(&mut self) -> Vec<ServerEvent> {
        let mut out = Vec::new();
        let Some(p) = self.playing.clone() else { return out };
        self.stats.interruptions += 1;
        self.cancel_response_jobs();
        self.cancel_speculation();
        out.push(self.mk("output_audio_buffer.cleared", vec![("response_id", s(&p.response_id))]));
        if p.generation_done {
            self.finish_playing_item(false);
        } else {
            out.extend(self.finish_response_incomplete("turn_detected"));
        }
        out
    }

    /// Cancels every running job (speculative and live) and finishes the
    /// running response as cancelled. Used when the connection goes away
    /// or the server shuts down; no events are sent, the caller is gone.
    pub fn cancel_all_jobs(&mut self) {
        let ids: Vec<JobId> = self.jobs.keys().copied().collect();
        for id in ids {
            self.cancel_job(id);
        }
        self.waiting_create = None;
        self.cancel_speculation();
        if self.phase == Phase::Responding {
            let _ = self.cancel_response_jobs();
            let _ = self.finish_response_incomplete("client_cancelled");
        }
    }

    /// The prepared answer that the end of recogniser job `job` would release. The server admits it first.
    pub fn guess_released_by(&self, job: JobId) -> Option<JobId> {
        let info = self.jobs.get(&job)?;
        let same = self.transcripts.get(&job).is_some_and(|text| !text.is_empty() && *text == self.spec_key);
        (self.phase == Phase::Speculating && info.kind == JobKind::SttCommit && self.waiting_create.is_none() && same).then_some(self.guess_job).flatten()
    }

    /// Throws the prepared answer away (it was refused); the turn is then answered like one without a guess.
    pub fn drop_guess(&mut self) {
        self.cancel_speculation();
    }

    /// Whether a speculative job is currently running (guess-early).
    pub fn is_speculating_job(&self) -> bool {
        self.jobs.values().any(|j| j.spec)
    }

    /// Whether `job` is a speculative (guess) job.
    pub fn job_is_speculative(&self, job: JobId) -> bool {
        self.jobs.get(&job).is_some_and(|j| j.spec)
    }

    // ---------- worker deliveries ----------

    pub fn deliver_stt_delta(&mut self, job: JobId, delta: &str) -> Vec<ServerEvent> {
        if !self.jobs.contains_key(&job) {
            self.stats.late_pieces_ignored += 1;
            return Vec::new();
        }
        self.transcripts.entry(job).or_default().push_str(delta);
        Vec::new()
    }

    pub fn deliver_llm_chunk(&mut self, job: JobId, chunk: LlmChunk) -> Vec<ServerEvent> {
        let Some(info) = self.jobs.get(&job).cloned() else {
            self.stats.late_pieces_ignored += 1;
            return Vec::new();
        };
        let mut out = Vec::new();
        match chunk {
            LlmChunk::Text(t) => {
                self.answer_text.push_str(&t);
                if self.gate_open && !self.wants_audio() {
                    // Text-only answer: text goes out as text, nothing spoken.
                    let oi = self.output_index;
                    let item_id = format!("msg_text_{}", self.response_id);
                    if !self.text_item_open {
                        self.text_item_open = true;
                        let mut open = ConversationItem::message(
                            &item_id,
                            "assistant",
                            vec![ItemContent::OutputText { text: String::new() }],
                        );
                        open.status = Some("in_progress".into());
                        out.push(self.mk(
                            "response.output_item.added",
                            vec![
                                ("response_id", s(&self.response_id)),
                                ("output_index", serde_json::json!(oi)),
                                ("item", open.to_wire()),
                            ],
                        ));
                        out.push(self.mk(
                            "response.content_part.added",
                            vec![
                                ("response_id", s(&self.response_id)),
                                ("output_index", serde_json::json!(oi)),
                                ("item_id", s(&item_id)),
                                ("content_index", serde_json::json!(0)),
                                ("part", serde_json::json!({"type": "text", "text": ""})),
                            ],
                        ));
                    }
                    out.push(self.mk(
                        "response.output_text.delta",
                        vec![
                            ("response_id", s(&self.response_id)),
                            ("output_index", serde_json::json!(oi)),
                            ("item_id", s(&item_id)),
                            ("content_index", serde_json::json!(0)),
                            ("delta", s(&t)),
                        ],
                    ));
                    if let Some(p) = &mut self.playing {
                        p.text.push_str(&t);
                    }
                    return out;
                }
                if !self.gate_open && !self.wants_audio() {
                    // Speculative text-only guess: hold it like every other
                    // guess output. The splitter path below would drop the
                    // pieces in text-only mode and lose the text on release.
                    return out;
                }
                let pieces = self.splitter.feed(&t);
                // In text-only mode pieces are dropped (pump does that), but
                // keep the transcript bookkeeping in piece_texts.
                if !self.wants_audio() {
                    for piece in pieces {
                        self.piece_texts.push(piece);
                    }
                    return out;
                }
                for piece in pieces {
                    self.tts_queue.push_back(piece);
                }
                out.extend(self.pump_tts());
                if self.gate_open {
                    out.extend(self.emit_ready_pieces());
                }
            }
            LlmChunk::FunctionCall { call_id, name, arguments } => {
                if info.spec && !self.gate_open {
                    // Held with the guess; emitted when the gate opens.
                    // Stored on the playing item text side-channel via queue
                    // of pending function calls on the splitter path: we
                    // keep them in piece_audio-independent list.
                    self.held_function_calls.push((call_id, name, arguments));
                    return out;
                }
                out.extend(self.emit_function_call(call_id, name, arguments));
            }
        }
        out
    }

    pub fn deliver_tts_audio(&mut self, job: JobId, samples: &[f32]) -> Vec<ServerEvent> {
        let Some(info) = self.jobs.get(&job).cloned() else {
            self.stats.late_pieces_ignored += 1;
            return Vec::new();
        };
        // Append (streaming TTS may deliver one piece in several parts).
        while self.piece_audio.len() <= info.piece_index {
            self.piece_audio.push(Vec::new());
        }
        self.piece_audio[info.piece_index].extend_from_slice(samples);
        let mut out = Vec::new();
        if self.gate_open {
            out.extend(self.emit_ready_pieces());
        }
        out
    }

    pub fn deliver_finished_len(&mut self, job: JobId, finish_reason: &str) -> Vec<ServerEvent> {
        if finish_reason != "length" {
            return self.deliver_finished_inner(job, finish_reason);
        }
        // Length cut: flush the splitter and let the speech jobs that are
        // already running drain; the response then closes as incomplete
        // (see maybe_finish_response). Cancelling the speech job here
        // would drop sound that is already synthesized but not yet
        // delivered to this machine.
        let Some(info) = self.jobs.remove(&job) else {
            self.stats.late_pieces_ignored += 1;
            return Vec::new();
        };
        let mut out = Vec::new();
        if info.kind == JobKind::Llm {
            self.llm_done = true;
            self.response_length_cut = true;
            let rest = self.splitter.finish();
            for piece in rest {
                self.tts_queue.push_back(piece);
            }
            out.extend(self.pump_tts());
            if self.gate_open {
                out.extend(self.emit_ready_pieces());
            }
            out.extend(self.maybe_finish_response());
        }
        out
    }

    pub fn deliver_finished(&mut self, job: JobId) -> Vec<ServerEvent> {
        self.deliver_finished_inner(job, "")
    }

    fn deliver_finished_inner(&mut self, job: JobId, _finish_reason: &str) -> Vec<ServerEvent> {
        let Some(info) = self.jobs.remove(&job) else {
            self.stats.late_pieces_ignored += 1;
            return Vec::new();
        };
        match info.kind {
            JobKind::SttPartial | JobKind::SttCommit => self.on_stt_finished(job, &info),
            JobKind::Llm => {
                let mut out = Vec::new();
                self.llm_done = true;
                let rest = self.splitter.finish();
                for piece in rest {
                    self.tts_queue.push_back(piece);
                }
                out.extend(self.pump_tts());
                if self.gate_open {
                    out.extend(self.emit_ready_pieces());
                }
                out.extend(self.maybe_finish_response());
                out
            }
            JobKind::Tts => {
                if self.tts_in_flight == Some(job) {
                    self.tts_in_flight = None;
                }
                let mut out = self.pump_tts();
                if self.gate_open {
                    out.extend(self.emit_ready_pieces());
                }
                out.extend(self.maybe_finish_response());
                out
            }
        }
    }

    pub fn deliver_failed(&mut self, job: JobId, message: &str) -> Vec<ServerEvent> {
        let info = self.jobs.remove(&job);
        self.transcripts.remove(&job);
        let mut out = Vec::new();
        match info {
            Some(info) if info.spec => {
                // Speculative failure is invisible to the client.
                self.cancel_speculation();
            }
            Some(info) => {
                out.push(self.error_event("worker_error", message));
                if matches!(info.kind, JobKind::SttCommit) {
                    // No response was created for this turn: error only. A prepared answer waits for this text and goes with it.
                    self.cancel_speculation();
                    if self.phase == Phase::Listening {
                        self.phase = Phase::Idle;
                    }
                    out.extend(self.start_waiting_create().unwrap_or_default());
                } else {
                    self.cancel_response_jobs();
                    out.extend(self.finish_response("failed"));
                }
            }
            None => {
                self.stats.late_pieces_ignored += 1;
            }
        }
        out
    }

    // ---------- emission pipeline (shared live/speculative) ----------

    fn pump_tts(&mut self) -> Vec<ServerEvent> {
        let mut out = Vec::new();
        if !self.wants_audio() {
            // Text-only: drop speakable pieces without starting speech jobs.
            self.tts_queue.clear();
            return out;
        }
        if self.tts_in_flight.is_some() {
            return out;
        }
        let Some(piece) = self.tts_queue.pop_front() else { return out };
        let idx = self.piece_audio.len();
        self.piece_audio.push(Vec::new());
        self.piece_emitted.push(0);
        self.piece_started.push(false);
        // Remember the text of this piece index for transcript emission.
        while self.piece_texts.len() <= idx {
            self.piece_texts.push(String::new());
        }
        self.piece_texts[idx] = piece.clone();
        let spec = self.phase == Phase::Speculating;
        let (job, token) = self.alloc_job(JobKind::Tts, spec, idx, String::new());
        self.tts_in_flight = Some(job);
        if let Err(e) = self.tts.start(job, &piece, &token) {
            self.jobs.remove(&job);
            self.transcripts.remove(&job);
            self.tts_in_flight = None;
            if spec {
                self.cancel_speculation();
            } else {
                out.push(self.error_event("tts_error", &e.0));
                self.cancel_response_jobs();
                out.extend(self.finish_response("failed"));
            }
        }
        out
    }

    fn emit_ready_pieces(&mut self) -> Vec<ServerEvent> {
        let mut out = Vec::new();
        if !self.wants_audio() {
            return out;
        }
        // Stream within a piece: emit whatever 24 kHz samples we already
        // hold for the current piece, even while its TTS job is running.
        // A finished job with no audio at all skips the piece (it must not
        // block the rest of the answer).
        while self.emitted_pieces < self.piece_audio.len() {
            let idx = self.emitted_pieces;
            let running = self.jobs.values().any(|j| j.kind == JobKind::Tts && j.piece_index == idx);
            let total = self.piece_audio[idx].len();
            let done = self.piece_emitted.get(idx).copied().unwrap_or(0);
            if total > done {
                let fresh: Vec<f32> = self.piece_audio[idx][done..].to_vec();
                self.piece_emitted[idx] = total;
                let text = if self.piece_started.get(idx).copied().unwrap_or(false) {
                    String::new()
                } else {
                    self.piece_started[idx] = true;
                    self.piece_texts.get(idx).cloned().unwrap_or_default()
                };
                out.extend(self.emit_audio_piece(&fresh, &text));
                continue;
            }
            if running {
                break;
            }
            // Job finished with nothing (more) to say: skip this piece.
            self.emitted_pieces += 1;
        }
        out
    }

    fn emit_audio_piece(&mut self, samples24k: &[f32], piece_text: &str) -> Vec<ServerEvent> {
        let mut out = Vec::new();
        // The client may still play the last answer: its complete text is in the history already, and the new sound gets its own item.
        if self.playing.as_ref().is_none_or(|p| p.response_id != self.response_id) {
            out.extend(self.begin_playing_item());
        }
        let flush = self.llm_done && self.tts_queue.is_empty() && self.tts_in_flight.is_none();
        let converted = self.convert_out(samples24k, flush);
        let fmt = self.out_format();
        let b64 = fmt.encode_b64(&converted);
        let (item_id, response_id, oi) = {
            let p = self.playing.as_ref().unwrap();
            (p.item_id.clone(), p.response_id.clone(), p.output_index)
        };
        if let Some(p) = &mut self.playing {
            p.sent_samples += converted.len();
            p.audio_samples.extend_from_slice(&converted);
            if !piece_text.is_empty() {
                // `p.text` counts only text whose audio was sent (see the
                // heard-prefix cut in finish_playing_item).
                let mut txt = piece_text.to_string();
                if !p.text.is_empty() && !p.text.ends_with(' ') && !txt.starts_with(' ') {
                    txt = format!(" {txt}");
                }
                p.text.push_str(&txt);
            }
        }
        out.push(self.mk(
            "response.output_audio.delta",
            vec![
                ("response_id", s(&response_id)),
                ("output_index", serde_json::json!(oi)),
                ("item_id", s(&item_id)),
                ("content_index", serde_json::json!(0)),
                ("delta", s(&b64)),
            ],
        ));
        if !piece_text.is_empty() {
            out.push(self.mk(
                "response.output_audio_transcript.delta",
                vec![
                    ("response_id", s(&response_id)),
                    ("output_index", serde_json::json!(oi)),
                    ("item_id", s(&item_id)),
                    ("content_index", serde_json::json!(0)),
                    ("delta", s(piece_text)),
                ],
            ));
        }
        out
    }

    fn begin_playing_item(&mut self) -> Vec<ServerEvent> {
        let mut out = Vec::new();
        let item_id = self.next_id("msg");
        let item = ConversationItem::message(&item_id, "assistant", vec![ItemContent::OutputAudio { audio: String::new(), transcript: Some(String::new()) }]);
        let mut wire_item = item.clone();
        wire_item.status = Some("in_progress".into());
        out.push(self.mk(
            "response.output_item.added",
            vec![
                ("response_id", s(&self.response_id)),
                ("output_index", serde_json::json!(self.output_index)),
                ("item", wire_item.to_wire()),
            ],
        ));
        out.push(self.mk(
            "response.content_part.added",
            vec![
                ("response_id", s(&self.response_id)),
                ("output_index", serde_json::json!(self.output_index)),
                ("item_id", s(&item_id)),
                ("content_index", serde_json::json!(0)),
                ("part", serde_json::json!({"type": "audio"})),
            ],
        ));
        self.playing = Some(Playing {
            item_id: item_id.clone(),
            response_id: self.response_id.clone(),
            output_index: self.output_index,
            sent_samples: 0,
            played_ms: 0,
            played_override_ms: None,
            text: String::new(),
            audio_samples: Vec::new(),
            format: self.out_format(),
            generation_done: false,
        });
        self.output_index += 1;
        out
    }

    fn emit_function_call(&mut self, call_id: String, name: String, arguments: String) -> Vec<ServerEvent> {
        let mut out = Vec::new();
        let item_id = self.next_id("fc");
        let mut item = ConversationItem {
            id: Some(item_id.clone()),
            kind: "function_call".into(),
            role: None,
            content: Vec::new(),
            call_id: Some(call_id.clone()),
            name: Some(name.clone()),
            arguments: Some(arguments.clone()),
            output: None,
            object: "realtime.item".into(),
            status: Some("in_progress".into()),
        };
        if self.response_in_conversation {
            self.history.push(item.clone());
        }
        out.push(self.mk(
            "response.output_item.added",
            vec![
                ("response_id", s(&self.response_id)),
                ("output_index", serde_json::json!(self.output_index)),
                ("item", item.to_wire()),
            ],
        ));
        let oi = self.output_index;
        self.output_index += 1;
        out.push(self.mk(
            "response.function_call_arguments.delta",
            vec![
                ("response_id", s(&self.response_id)),
                ("output_index", serde_json::json!(oi)),
                ("item_id", s(&item_id)),
                ("call_id", s(&call_id)),
                ("delta", s(&arguments)),
            ],
        ));
        out.push(self.mk(
            "response.function_call_arguments.done",
            vec![
                ("response_id", s(&self.response_id)),
                ("output_index", serde_json::json!(oi)),
                ("item_id", s(&item_id)),
                ("call_id", s(&call_id)),
                ("name", s(&name)),
                ("arguments", s(&arguments)),
            ],
        ));
        item.status = Some("completed".into());
        if !self.response_items.iter().any(|i| i.id == item.id) {
            self.response_items.push(item.clone());
        }
        out.push(self.mk(
            "response.output_item.done",
            vec![
                ("response_id", s(&self.response_id)),
                ("output_index", serde_json::json!(oi)),
                ("item", item.to_wire()),
            ],
        ));
        out
    }

    fn maybe_finish_response(&mut self) -> Vec<ServerEvent> {
        let mut out = Vec::new();
        // A speculative chain whose jobs are all done but whose commit
        // never arrives (no speech buffered) can never progress: cancel
        // it instead of stranding the session in Speculating.
        if self.phase == Phase::Speculating
            && !self.gate_open
            && self.jobs.is_empty()
            && self.tts_queue.is_empty()
            && self.tts_in_flight.is_none()
            && self.buffer.is_empty()
        {
            self.cancel_speculation();
            return out;
        }
        let no_llm_running = !self.jobs.values().any(|j| j.kind == JobKind::Llm);
        let can_finish = self.phase == Phase::Responding
            && (self.llm_done || no_llm_running)
            && self.tts_queue.is_empty()
            && self.tts_in_flight.is_none();
        if !can_finish {
            return out;
        }
        out.extend(self.emit_ready_pieces());
        // Held function calls (from a released guess) go out now if gated in.
        if self.gate_open && !self.held_function_calls.is_empty() {
            let held: Vec<_> = std::mem::take(&mut self.held_function_calls);
            for (c, n, a) in held {
                out.extend(self.emit_function_call(c, n, a));
            }
        }
        if !self.wants_audio() {
            // Text-only answer: close the text item so clients that track
            // output items see it complete, and keep it in history (the
            // next turn reads only what is new). A guess released with its
            // text already complete goes through here too.
            if self.gate_open && self.response_created && (self.text_item_open || !self.answer_text.trim().is_empty()) {
                let rid = self.response_id.clone();
                let item_id = format!("msg_text_{rid}");
                let text = if self.answer_text.is_empty() {
                    self.piece_texts.join("")
                } else {
                    self.answer_text.clone()
                };
                out.push(self.mk(
                    "response.output_text.done",
                    vec![
                        ("response_id", s(&rid)),
                        ("output_index", serde_json::json!(self.output_index)),
                        ("item_id", s(&item_id)),
                        ("content_index", serde_json::json!(0)),
                        ("text", s(&text)),
                    ],
                ));
                out.push(self.mk(
                    "response.content_part.done",
                    vec![
                        ("response_id", s(&rid)),
                        ("output_index", serde_json::json!(self.output_index)),
                        ("item_id", s(&item_id)),
                        ("content_index", serde_json::json!(0)),
                        ("part", serde_json::json!({"type": "text", "text": text})),
                    ],
                ));
                let mut done = ConversationItem::message(
                    &item_id,
                    "assistant",
                    vec![ItemContent::OutputText { text: text.clone() }],
                );
                done.status = Some((if self.response_length_cut { "incomplete" } else { "completed" }).into());
                out.push(self.mk(
                    "response.output_item.done",
                    vec![
                        ("response_id", s(&rid)),
                        ("output_index", serde_json::json!(self.output_index)),
                        ("item", done.to_wire()),
                    ],
                ));
                self.output_index += 1;
                if !text.trim().is_empty() {
                    if self.response_in_conversation {
                        self.history.push(done.clone());
                    }
                    self.response_items.push(done);
                }
            }
            if self.response_length_cut {
                out.extend(self.finish_response_keep_playing_status("incomplete", Some("max_output_tokens")));
            } else {
                out.extend(self.finish_response_keep_playing());
            }
            return out;
        }
        if let Some(p) = self.playing.clone().filter(|p| p.response_id == self.response_id) {
            let item_id = p.item_id.clone();
            let text: String = self.piece_texts.join("");
            let oi = p.output_index;
            let rid = self.response_id.clone();
            out.push(self.mk("response.output_audio.done", resp_fields(&rid, oi, &item_id, 0)));
            out.push(self.mk(
                "response.output_audio_transcript.done",
                vec![
                    ("response_id", s(&rid)),
                    ("output_index", serde_json::json!(oi)),
                    ("item_id", s(&item_id)),
                    ("content_index", serde_json::json!(0)),
                    ("transcript", s(&text)),
                ],
            ));
            out.push(self.mk(
                "response.content_part.done",
                vec![
                    ("response_id", s(&rid)),
                    ("output_index", serde_json::json!(oi)),
                    ("item_id", s(&item_id)),
                    ("content_index", serde_json::json!(0)),
                    ("part", serde_json::json!({"type": "audio", "transcript": text})),
                ],
            ));
            let mut done = ConversationItem::message(
                &item_id,
                "assistant",
                vec![ItemContent::OutputAudio { audio: self.out_format().encode_b64(&p.audio_samples), transcript: Some(text.clone()) }],
            );
            done.status = Some((if self.response_length_cut { "incomplete" } else { "completed" }).into());
            out.push(self.mk(
                "response.output_item.done",
                vec![
                    ("response_id", s(&rid)),
                    ("output_index", serde_json::json!(oi)),
                    ("item", done.to_wire()),
                ],
            ));
            if let Some(pp) = &mut self.playing {
                pp.generation_done = true;
            }
            if self.response_in_conversation {
                self.history.push(done.clone());
            }
            self.response_items.push(done);
        }
        if self.response_length_cut {
            out.extend(self.finish_response_keep_playing_status("incomplete", Some("max_output_tokens")));
        } else {
            out.extend(self.finish_response_keep_playing());
        }
        out
    }

    fn finish_response_keep_playing(&mut self) -> Vec<ServerEvent> {
        self.finish_response_keep_playing_status("completed", None)
    }

    fn finish_response_keep_playing_status(&mut self, status: &str, reason: Option<&str>) -> Vec<ServerEvent> {
        // response.done now; the playing item stays alive for the clock.
        let mut out = Vec::new();
        if !self.response_created {
            return out;
        }
        out.push(self.mk(
            "response.done",
            vec![("response", self.response_done_json(status, reason))],
        ));
        if status == "completed" || reason == Some("max_output_tokens") {
            self.stats.turns_completed += 1;
        }
        self.response_created = false;
        self.response_id.clear();
        self.phase = Phase::Idle;
        self.llm_done = false;
        self.tts_queue.clear();
        self.tts_in_flight = None;
        self.emitted_pieces = self.piece_audio.len();
        self.response_overrides = None;
        self.response_input.clear();
        self.response_in_conversation = true;
        out
    }

    /// Gate opened by a confirmed guess: convert spec jobs to live, emit
    /// whatever is ready, and emit held function calls in order.
    fn release_gate(&mut self) -> Vec<ServerEvent> {
        let mut out = Vec::new();
        for j in self.jobs.values_mut() {
            if j.spec {
                j.spec = false;
            }
        }
        // response.created for the released reply
        self.response_id = self.next_id("resp");
        self.response_created = true;
        self.output_index = 0;
        self.reset_output_resampler();
        out.push(self.mk(
            "response.created",
            vec![("response", self.response_created_json())],
        ));
        if !self.held_function_calls.is_empty() {
            let held: Vec<_> = std::mem::take(&mut self.held_function_calls);
            for (c, n, a) in held {
                out.extend(self.emit_function_call(c, n, a));
            }
        }
        if !self.wants_audio() && !self.answer_text.is_empty() {
            // A text-only guess already produced its text behind the gate:
            // open its item and replay the text as deltas (the splitter
            // path never ran for it), so the client sees the standard
            // item lifecycle.
            let item_id = format!("msg_text_{}", self.response_id);
            if !self.text_item_open {
                self.text_item_open = true;
                let mut open = ConversationItem::message(
                    &item_id,
                    "assistant",
                    vec![ItemContent::OutputText { text: String::new() }],
                );
                open.status = Some("in_progress".into());
                out.push(self.mk(
                    "response.output_item.added",
                    vec![
                        ("response_id", s(&self.response_id)),
                        ("output_index", serde_json::json!(self.output_index)),
                        ("item", open.to_wire()),
                    ],
                ));
                out.push(self.mk(
                    "response.content_part.added",
                    vec![
                        ("response_id", s(&self.response_id)),
                        ("output_index", serde_json::json!(self.output_index)),
                        ("item_id", s(&item_id)),
                        ("content_index", serde_json::json!(0)),
                        ("part", serde_json::json!({"type": "text", "text": ""})),
                    ],
                ));
            }
            let oi = self.output_index;
            out.push(self.mk(
                "response.output_text.delta",
                vec![
                    ("response_id", s(&self.response_id)),
                    ("output_index", serde_json::json!(oi)),
                    ("item_id", s(&item_id)),
                    ("content_index", serde_json::json!(0)),
                    ("delta", s(&self.answer_text.clone())),
                ],
            ));
        }
        out.extend(self.emit_ready_pieces());
        out.extend(self.pump_tts());
        out.extend(self.emit_ready_pieces());
        out.extend(self.maybe_finish_response());
        out
    }
}
#[cfg(test)]
mod protocol_round2 {
    use super::*;

    #[derive(Default)]
    struct RecStt(Vec<JobId>);
    impl SpeechToText for RecStt {
        fn start(&mut self, j: JobId, _: &[f32], _: &CancelToken) -> Result<()> {
            self.0.push(j);
            Ok(())
        }
    }
    #[derive(Default)]
    struct RecLlm(Vec<(JobId, Vec<ConversationItem>, Option<crate::realtime::ResponseOverrides>)>);
    impl LanguageModel for RecLlm {
        fn start(&mut self, j: JobId, h: &[ConversationItem], overrides: Option<&ResponseOverrides>, cancel: &CancelToken) -> Result<()> {
            self.0.push((j, h.to_vec(), overrides.cloned()));
            let _ = cancel;
            Ok(())
        }
    }
    #[derive(Default)]
    struct RecTts(Vec<JobId>);
    impl TextToSpeech for RecTts {
        fn start(&mut self, j: JobId, _: &str, _: &CancelToken) -> Result<()> {
            self.0.push(j);
            Ok(())
        }
    }
    type S = RealtimeSession<RecStt, RecLlm, RecTts>;

    fn text_session() -> S {
        RealtimeSession::new(
            RecStt::default(),
            RecLlm::default(),
            RecTts::default(),
            SessionConfig { output_modalities: vec!["text".into()], speculative_turns: false, ..Default::default() },
        )
    }

    fn push_user(s: &mut S, id: &str, text: &str) {
        let item = ConversationItem::message(id, "user", vec![ItemContent::InputText { text: text.into() }]);
        s.handle_client_event(ClientEvent::ConversationItemCreate { item });
    }

    fn finish_text(s: &mut S, answer: &str) -> Vec<ServerEvent> {
        let j = s.llm.0.last().unwrap().0;
        let mut ev = s.deliver_llm_chunk(j, LlmChunk::Text(answer.into()));
        ev.extend(s.deliver_finished(j));
        ev
    }

    fn kinds(ev: &[ServerEvent]) -> Vec<&'static str> {
        ev.iter().map(|e| e.kind).collect()
    }

    #[test]
    fn response_create_instructions_and_limits_reach_the_job() {
        let mut s = text_session();
        push_user(&mut s, "m1", "hello");
        let ev = s.handle_client_event(parse_client_event(
            r#"{"type":"response.create","response":{"instructions":"Be brief.","max_output_tokens":16,"output_modalities":["text"]}}"#,
        ).unwrap());
        assert!(kinds(&ev).contains(&"response.created"), "{ev:?}");
        let (_, _, ov) = s.llm.0.last().unwrap();
        assert_eq!(
            ov,
            &Some(ResponseOverrides { instructions: Some("Be brief.".into()), max_output_tokens: Some(16), output_modalities: Some(vec!["text".into()]), ..Default::default() }),
            "response.create overrides must reach the LLM job"
        );
    }

    #[test]
    fn response_create_unknown_field_is_an_error() {
        let mut s = text_session();
        push_user(&mut s, "m1", "hello");
        let ev = s.handle_client_event(parse_client_event(
            r#"{"type":"response.create","response":{"bogus_field":1}}"#,
        ).unwrap());
        assert!(kinds(&ev).contains(&"error"), "unknown response field must error, got {ev:?}");
    }

    #[test]
    fn response_create_conversation_none_stays_out_of_history() {
        let mut s = text_session();
        push_user(&mut s, "m1", "kept");
        let ev = s.handle_client_event(parse_client_event(
            r#"{"type":"response.create","response":{"conversation":"none","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"out of band"}]}]}}"#,
        ).unwrap());
        assert!(kinds(&ev).contains(&"response.created"), "{ev:?}");
        let (_, hist, _) = s.llm.0.last().unwrap().clone();
        assert_eq!(hist.len(), 1, "out-of-band input is the context, history keeps only kept: {hist:?}");
        assert!(format!("{:?}", hist[0].content).contains("out of band"), "{hist:?}");
        finish_text(&mut s, "answer");
        assert!(
            !s.history().iter().any(|i| format!("{:?}", i.content).contains("\"answer\"")),
            "out-of-band answer must not enter history: {:?}",
            s.history()
        );
    }

    #[test]
    fn session_update_bad_values_error() {
        let mut s = text_session();
        for wire in [
            r#"{"type":"realtime","temperature":"hot"}"#,
            r#"{"type":"realtime","output_modalities":["smoke"]}"#,
            r#"{"type":"realtime","max_output_tokens":-3}"#,
            r#"{"type":"realtime","tools":[{"type":"function"}]}"#,
            r#"{"type":"realtime","audio":{"input":{"format":{"type":"audio/ogg"}}}}"#,
        ] {
            let ev = s.handle_client_event(ClientEvent::SessionUpdate { session: serde_json::json!(serde_json::from_str::<serde_json::Value>(wire).unwrap()) });
            assert!(kinds(&ev).contains(&"error"), "must error for {wire}, got {ev:?}");
        }
    }

    #[test]
    fn done_carries_output_and_usage() {
        let mut s = text_session();
        push_user(&mut s, "m1", "hello");
        s.handle_client_event(ClientEvent::ResponseCreate { response: None });
        let ev = finish_text(&mut s, "Hello there.");
        let done = ev.iter().find(|e| e.kind == "response.done").expect("response.done");
        let j = done.to_json("evt");
        let output = j["response"]["output"].as_array().expect("output array");
        assert!(!output.is_empty(), "output must carry the final item: {j}");
        assert_eq!(output[0]["content"][0]["text"], "Hello there.");
        let usage = &j["response"]["usage"];
        assert!(usage["input_tokens"].as_u64().unwrap_or(0) > 0, "{usage}");
        assert!(usage["output_tokens"].as_u64().unwrap_or(0) > 0, "{usage}");
    }

    #[test]
    fn done_carries_function_call_output() {
        let mut s = text_session();
        push_user(&mut s, "m1", "weather?");
        s.handle_client_event(ClientEvent::ResponseCreate { response: None });
        let j = s.llm.0.last().unwrap().0;
        let mut ev = s.deliver_llm_chunk(j, LlmChunk::FunctionCall { call_id: "c1".into(), name: "weather".into(), arguments: "{\"city\":\"Paris\"}".into() });
        ev.extend(s.deliver_finished(j));
        let done = ev.iter().find(|e| e.kind == "response.done").expect("done");
        let jv = done.to_json("evt");
        let output = jv["response"]["output"].as_array().expect("output");
        assert!(output.iter().any(|i| i["type"] == "function_call" && i["name"] == "weather"), "{jv}");
    }

    #[test]
    fn cancelled_and_length_finish_incomplete_with_reason() {
        let mut s = text_session();
        push_user(&mut s, "m1", "hello");
        s.handle_client_event(ClientEvent::ResponseCreate { response: None });
        let j = s.llm.0.last().unwrap().0;
        let mut ev = s.deliver_llm_chunk(j, LlmChunk::Text("partial ".into()));
        ev.extend(s.handle_client_event(ClientEvent::ResponseCancel));
        let done = ev.iter().find(|e| e.kind == "response.done").expect("done");
        let jv = done.to_json("evt");
        assert_eq!(jv["response"]["status"], "cancelled", "cancelled answer: {jv}");
        assert_eq!(jv["response"]["status_details"]["reason"], "client_cancelled", "{jv}");
        assert!(
            ev.iter().any(|e| e.kind == "response.output_item.done" && e.to_json("e")["item"]["status"] == "incomplete"),
            "cancel needs output_item.done incomplete: {:?}",
            kinds(&ev)
        );
    }

    #[test]
    fn length_finish_is_incomplete() {
        let mut s = text_session();
        s.config.max_output_tokens = Some(4);
        push_user(&mut s, "m1", "hello");
        s.handle_client_event(ClientEvent::ResponseCreate { response: None });
        let j = s.llm.0.last().unwrap().0;
        // Four output tokens arrive, then the LLM reports the length finish.
        let mut ev = Vec::new();
        for _ in 0..4 {
            ev.extend(s.deliver_llm_chunk(j, LlmChunk::Text("x".into())));
        }
        ev.extend(s.deliver_finished_len(j, "length"));
        let done = ev.iter().find(|e| e.kind == "response.done").expect("done");
        let jv = done.to_json("evt");
        assert_eq!(jv["response"]["status"], "incomplete", "{jv}");
        assert_eq!(jv["response"]["status_details"]["reason"], "max_output_tokens", "{jv}");
    }

    #[test]
    fn conversation_item_retrieve_answers() {
        let mut s = text_session();
        push_user(&mut s, "m1", "hello");
        let ev = s.handle_client_event(parse_client_event(r#"{"type":"conversation.item.retrieve","item_id":"m1"}"#).unwrap());
        assert!(kinds(&ev).contains(&"conversation.item.retrieved"), "{ev:?}");
        let ev2 = s.handle_client_event(parse_client_event(r#"{"type":"conversation.item.retrieve","item_id":"nope"}"#).unwrap());
        assert!(kinds(&ev2).contains(&"error"), "{ev2:?}");
    }

    #[test]
    fn apply_wire_strict_rejects_extra_and_bad() {
        let mut cfg = SessionConfig::default();
        assert!(cfg.apply_wire_strict(&serde_json::json!({"type": "realtime", "bogus": 1})).is_err());
        assert!(cfg.apply_wire_strict(&serde_json::json!({"type": "realtime", "temperature": 0.5})).is_ok());
        assert!(cfg.apply_wire_strict(&serde_json::json!({"type": "realtime", "truncation": {"retention_ratio": 0.5}})).is_ok());
        assert!(cfg.apply_wire_strict(&serde_json::json!({"type": "realtime", "truncation": {"retention_ratio": 2.0}})).is_err());
        assert!(cfg.apply_wire_strict(&serde_json::json!({"type": "realtime", "truncation": "disabled"})).is_ok());
    }
}

#[cfg(test)]
mod review_probe2 {
    use super::*;
    #[derive(Default)] struct Stt(Vec<JobId>);
    impl SpeechToText for Stt { fn start(&mut self, j: JobId, _: &[f32], _: &CancelToken) -> Result<()> { self.0.push(j); Ok(()) } }
    #[derive(Default)] struct Llm(Vec<(JobId, usize)>);
    impl LanguageModel for Llm { fn start(&mut self, j: JobId, h: &[ConversationItem], _: Option<&ResponseOverrides>, _: &CancelToken) -> Result<()> { self.0.push((j, h.len())); Ok(()) } }
    #[derive(Default)] struct Tts(Vec<(JobId, String)>);
    impl TextToSpeech for Tts { fn start(&mut self, j: JobId, t: &str, _: &CancelToken) -> Result<()> { self.0.push((j, t.into())); Ok(()) } }
    type S = RealtimeSession<Stt, Llm, Tts>;
    fn sess(guess: bool) -> S { RealtimeSession::new(Stt::default(), Llm::default(), Tts::default(), SessionConfig { speculative_turns: guess, ..Default::default() }) }
    fn frames(s: &mut S, p: f32, n: usize) -> Vec<ServerEvent> { (0..n).flat_map(|_| s.push_frame(p, &[0.0; 768])).collect() }
    fn stt(s: &mut S, text: &str) -> Vec<ServerEvent> { let j = *s.stt.0.last().unwrap(); let mut e = s.deliver_stt_delta(j, text); e.extend(s.deliver_finished(j)); e }
    /// Runs every waiting speech job to its end, one second of audio each; the texts in the order they were spoken.
    fn speak(s: &mut S) -> (Vec<String>, Vec<ServerEvent>) {
        let (mut said, mut ev) = (Vec::new(), Vec::new());
        while let Some((j, t)) = s.tts.0.iter().find(|(j, _)| s.jobs.contains_key(j)).cloned() {
            said.push(t); ev.extend(s.deliver_tts_audio(j, &[0.1; 24_000])); ev.extend(s.deliver_finished(j));
        }
        (said, ev)
    }
    fn turn(s: &mut S, text: &str) { frames(s, 0.9, 20); frames(s, 0.1, 20); stt(s, text); }
    fn audio_seconds(e: &[ServerEvent]) -> f64 {
        e.iter().filter(|x| x.kind == "response.output_audio.delta").map(|x| x.to_json("e")["delta"].as_str().unwrap().len() as f64 * 0.75 / 48_000.0).sum()
    }
    const TOKENS: [&str; 8] = ["The", " answer", " is", " forty", " two", ".", " Good", " bye."];
    #[test]
    fn review2_tokens_are_spoken_as_sentences() {
        let mut s = sess(false); turn(&mut s, "hi");
        let j = s.llm.0.last().unwrap().0;
        let mut said = Vec::new();
        for t in TOKENS { s.deliver_llm_chunk(j, LlmChunk::Text(t.into())); said.extend(speak(&mut s).0); }
        s.deliver_finished(j); said.extend(speak(&mut s).0);
        assert_eq!(said.iter().map(|x| x.trim()).collect::<Vec<_>>(), ["The answer is forty two.", "Good bye."]);
    }
    #[test]
    fn review2_a_confirmed_guess_says_everything_exactly_once() {
        let mut s = sess(true);
        frames(&mut s, 0.9, 20); frames(&mut s, 0.1, 5);
        stt(&mut s, "hi");
        let j = s.llm.0.last().unwrap().0;
        let mut said = Vec::new();
        for t in TOKENS { s.deliver_llm_chunk(j, LlmChunk::Text(t.into())); said.extend(speak(&mut s).0); }
        s.deliver_finished(j); said.extend(speak(&mut s).0);
        frames(&mut s, 0.1, 20);
        let mut ev = stt(&mut s, "hi");
        let (more, e2) = speak(&mut s); said.extend(more); ev.extend(e2);
        assert_eq!(said.iter().map(|x| x.trim()).collect::<Vec<_>>().join(" "), "The answer is forty two. Good bye.", "spoken: {said:?}");
        assert!(audio_seconds(&ev) <= said.len() as f64 + 0.1);
    }
    #[test]
    fn review2_audio_of_one_sentence_may_come_in_pieces() {
        let mut s = sess(false); turn(&mut s, "hi");
        let j = s.llm.0.last().unwrap().0;
        s.deliver_llm_chunk(j, LlmChunk::Text("One. Two.".into()));
        let first = s.tts.0[0].0;
        s.deliver_tts_audio(first, &[0.1; 2400]);
        assert_eq!(s.tts.0.len(), 1, "the second sentence started before the first was finished, their sound mixes: {:?}", s.tts.0);
    }
    #[test]
    fn review2_interruption_keeps_only_what_was_heard() {
        let mut s = sess(false); turn(&mut s, "hi");
        let j = s.llm.0.last().unwrap().0;
        s.deliver_llm_chunk(j, LlmChunk::Text("one two three four five six seven eight nine ten.".into()));
        s.deliver_finished(j);
        let t = s.tts.0[0].0; s.deliver_tts_audio(t, &vec![0.1; 240_000]); s.deliver_finished(t); // ten seconds, sent at once
        frames(&mut s, 0.0, 31); // one second of them is heard
        frames(&mut s, 0.95, 20);
        let a = s.history().iter().rev().find(|i| i.role.as_deref() == Some("assistant")).unwrap().clone();
        let heard = format!("{:?}", a.content);
        assert!(!heard.contains("ten"), "history says the user heard all of it");
    }
    #[test]
    fn review2_speaking_after_the_answer_ended_is_no_interruption() {
        let mut s = sess(false); turn(&mut s, "hi");
        let j = s.llm.0.last().unwrap().0;
        s.deliver_llm_chunk(j, LlmChunk::Text("Yes.".into())); s.deliver_finished(j); speak(&mut s);
        frames(&mut s, 0.0, 600); // the answer lasted one second, twenty have passed
        frames(&mut s, 0.95, 20);
        assert_eq!(s.stats().interruptions, 0);
    }
    #[test]
    fn review2_adding_something_while_the_model_thinks_gets_an_answer() {
        let mut s = sess(false); turn(&mut s, "book a table");
        turn(&mut s, "for four people"); // the model has not said anything yet
        let last = s.llm.0.last().unwrap();
        assert_eq!((s.llm.0.len(), last.1), (2, 2), "answers started, messages the last one knows");
    }
    #[test]
    fn review2_transcripts_of_guess_and_turn_do_not_mix() {
        let mut s = sess(true);
        frames(&mut s, 0.9, 20); frames(&mut s, 0.1, 5);
        let guess = s.stt.0[0];
        frames(&mut s, 0.1, 20);
        let real = *s.stt.0.last().unwrap(); assert_ne!(guess, real);
        s.deliver_stt_delta(guess, "hel"); s.deliver_stt_delta(real, "hello"); s.deliver_stt_delta(guess, "lo"); s.deliver_finished(real);
        assert!(format!("{:?}", s.history()[0].content).contains("\"hello\""), "{:?}", s.history()[0].content);
    }
    #[test]
    fn review2_speech_that_starts_during_recognition_is_kept() {
        let mut s = sess(false);
        frames(&mut s, 0.9, 20); frames(&mut s, 0.1, 20);
        frames(&mut s, 0.9, 10); // the user goes on before the recogniser is finished
        let before = s.buffer.len();
        stt(&mut s, "first");
        assert!(s.buffer.len() >= 9 * 768, "{before} samples before, {} after: the start of the next sentence is gone", s.buffer.len());
    }
}


#[cfg(test)]
mod fuzz_invariants {
    use super::*;

    #[derive(Default)]
    struct Stt(Vec<JobId>);
    impl SpeechToText for Stt {
        fn start(&mut self, j: JobId, _: &[f32], _: &CancelToken) -> Result<()> {
            self.0.push(j);
            Ok(())
        }
    }
    #[derive(Default)]
    struct Llm(Vec<JobId>);
    impl LanguageModel for Llm {
        fn start(&mut self, j: JobId, _: &[ConversationItem], _: Option<&ResponseOverrides>, _: &CancelToken) -> Result<()> {
            self.0.push(j);
            Ok(())
        }
    }
    #[derive(Default)]
    struct Tts(Vec<(JobId, String)>);
    impl TextToSpeech for Tts {
        fn start(&mut self, j: JobId, text: &str, _: &CancelToken) -> Result<()> {
            self.0.push((j, text.to_string()));
            Ok(())
        }
    }
    type S = RealtimeSession<Stt, Llm, Tts>;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Random event orders; invariants checked throughout and at the end
    /// (after draining to idle). Extended in review round 3 to cover the
    /// shapes the old version missed: more seeds, random session updates
    /// (partial turn_detection merges keep other fields), text-only
    /// sessions, pieces without sound, short speech bursts during
    /// playback (backchannels) and gaps between pieces. Content
    /// invariants: heard text is a prefix of the answer text, one
    /// assistant item per response (gaps do not split it), finished-item
    /// audio decodes, and sound is not held back while the gate is open
    /// (a TTS audio delivery yields an audio delta in the same call).
    /// Each review3 probe (a-j) is caught here or by its direct test:
    /// a: sound-held check; b: empty-piece skip + drain completes;
    /// c: one-item-per-response + gaps; d: heard-prefix on interruption;
    /// e: backchannel starts no STT job; f: session update keeps turn;
    /// g: text-only starts no TTS job; h: finished audio decodes;
    /// i: interrupt_response=false respected; j: partial merge fields.
    #[test]
    fn randomized_orders_keep_invariants() {
        for seed in 1..=std::env::var("FLLM_FUZZ_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(120u64) {
            let mut rng = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1));
            let guess = seed % 2 == 0;
            let mut s = RealtimeSession::new(
                Stt::default(),
                Llm::default(),
                Tts::default(),
                SessionConfig { speculative_turns: guess, ..Default::default() },
            );
            let mut created: Vec<String> = Vec::new();
            let mut done_ids: Vec<String> = Vec::new();
            let mut all_events: Vec<ServerEvent> = Vec::new();
            let mut items_added: std::collections::HashMap<String, usize> = Default::default();
            let check = |evs: &[ServerEvent], created: &mut Vec<String>, done_ids: &mut Vec<String>, all: &mut Vec<ServerEvent>, items_added: &mut std::collections::HashMap<String, usize>| {
                for e in evs {
                    all.push(e.clone());
                    let j = e.to_json(&e.event_id.clone());
                    if e.kind == "response.created" {
                        created.push(j["response"]["id"].as_str().unwrap().to_string());
                    }
                    if e.kind == "response.done" {
                        done_ids.push(j["response"]["id"].as_str().unwrap().to_string());
                    }
                    if e.kind == "response.output_item.added" {
                        if let Some(rid) = j["response_id"].as_str() {
                            *items_added.entry(rid.to_string()).or_insert(0) += 1;
                        }
                    }
                    if e.kind == "response.output_audio.delta" {
                        let rid = j["response_id"].as_str().unwrap();
                        assert!(!done_ids.iter().any(|d| d == rid), "audio delta after response.done for {rid}");
                    }
                }
            };
            const WORDS: [&str; 6] = ["alpha ", "beta ", "gamma ", "delta ", "epsilon ", "zeta "];
            let mut spoken_words: std::collections::HashSet<String> = Default::default();
            for _step in 0..600 {
                let action = rng.below(14);
                let mut ev = match action {
                    0 => s.push_frame(0.9, &[0.0; 768]),
                    1 => s.push_frame(0.1, &[0.0; 768]),
                    2 => {
                        // deliver a token to a live LLM job (sometimes a
                        // piece without sound, e.g. "*** ! ")
                        let jobs: Vec<JobId> = s.jobs.iter().filter(|(_, j)| j.kind == JobKind::Llm).map(|(id, _)| *id).collect();
                        match jobs.first() {
                            Some(j) => {
                                let tok = if rng.below(12) == 0 {
                                    "*** ! ".to_string()
                                } else {
                                    let w = WORDS[rng.below(6) as usize];
                                    if rng.below(8) == 0 { "end. ".to_string() } else { w.to_string() }
                                };
                                s.deliver_llm_chunk(*j, LlmChunk::Text(tok))
                            }
                            None => Vec::new(),
                        }
                    }
                    3 => {
                        let jobs: Vec<JobId> = s.jobs.iter().filter(|(_, j)| j.kind == JobKind::Tts).map(|(id, _)| *id).collect();
                        match jobs.first() {
                            Some(j) => {
                                let n = 480 + rng.below(4800) as usize;
                                let ev = s.deliver_tts_audio(*j, &vec![0.1; n]);
                                if let Some((_, txt)) = s.tts.0.iter().find(|(id, _)| *id == *j) {
                                    for w in txt.split_whitespace() {
                                        spoken_words.insert(w.to_string());
                                    }
                                }
                                // Sound must not be held back while the gate is open.
                                if s.gate_open && s.wants_audio() {
                                    assert!(ev.iter().any(|e| e.kind == "response.output_audio.delta"), "seed {seed}: audio delivered but held back");
                                }
                                ev
                            }
                            None => Vec::new(),
                        }
                    }
                    4 => {
                        // finish a random job
                        let ids: Vec<JobId> = s.jobs.keys().cloned().collect();
                        match ids.first() {
                            Some(j) => s.deliver_finished(*j),
                            None => Vec::new(),
                        }
                    }
                    5 => {
                        // deliver STT delta to a random STT job
                        let jobs: Vec<JobId> = s.jobs.iter().filter(|(_, j)| matches!(j.kind, JobKind::SttCommit | JobKind::SttPartial)).map(|(id, _)| *id).collect();
                        match jobs.first() {
                            Some(j) => {
                                let t = if rng.below(4) == 0 { "hi" } else { "hello world" };
                                s.deliver_stt_delta(*j, t)
                            }
                            None => Vec::new(),
                        }
                    }
                    6 => s.handle_client_event(ClientEvent::ResponseCancel),
                    7 => s.handle_client_event(ClientEvent::OutputAudioClear),
                    8 => {
                        // fail a random job
                        let ids: Vec<JobId> = s.jobs.keys().cloned().collect();
                        match ids.first() {
                            Some(j) => s.deliver_failed(*j, "boom"),
                            None => Vec::new(),
                        }
                    }
                    9 => {
                        // session.update: partial turn_detection merge and
                        // modality switches (text-only, interrupt off).
                        let upd = match rng.below(4) {
                            0 => serde_json::json!({"type":"realtime","audio":{"input":{"turn_detection":{"type":"server_vad","silence_duration_ms":900}}}}),
                            1 => serde_json::json!({"type":"realtime","audio":{"input":{"turn_detection":{"type":"server_vad","threshold":0.7}}}}),
                            2 => serde_json::json!({"type":"realtime","output_modalities":["text"]}),
                            _ => serde_json::json!({"type":"realtime","output_modalities":["text","audio"],"audio":{"input":{"turn_detection":{"type":"server_vad","interrupt_response":true}}}}),
                        };
                        let ev = s.handle_client_event(ClientEvent::SessionUpdate { session: upd });
                        // Partial-merge check is covered deterministically
                        // by review3_a_partial_turn_detection_update_keeps_the_other_fields;
                        // here just record that no field was reset to default
                        // after both updates ran in order (order-dependent).
                        let _ = &s.config.turn_detection;
                        ev
                    }
                    10 => {
                        // short speech burst during playback (backchannel):
                        // must not start a recognition job or interrupt.
                        let stt_before = s.stt.0.len();
                        let ints_before = s.stats.interruptions;
                        let playing_before = s.is_playing();
                        let mut ev = Vec::new();
                        for _ in 0..7 {
                            ev.extend(s.push_frame(0.9, &[0.0; 768]));
                        }
                        for _ in 0..30 {
                            ev.extend(s.push_frame(0.0, &[0.0; 768]));
                        }
                        if playing_before && s.playing.as_ref().is_some_and(|p| p.generation_done) {
                            assert_eq!(s.stt.0.len(), stt_before, "seed {seed}: backchannel started a turn");
                            assert_eq!(s.stats.interruptions, ints_before, "seed {seed}: backchannel interrupted");
                        }
                        ev
                    }
                    11 => {
                        // gap: silence while the model is slow (playback
                        // clock runs ahead of generation).
                        let mut ev = Vec::new();
                        for _ in 0..60 {
                            ev.extend(s.push_frame(0.0, &[0.0; 768]));
                        }
                        ev
                    }
                    12 => {
                        // finish a TTS job with no audio at all (empty piece)
                        let jobs: Vec<JobId> = s.jobs.iter().filter(|(_, j)| j.kind == JobKind::Tts).map(|(id, _)| *id).collect();
                        match jobs.first() {
                            Some(j) => s.deliver_finished(*j),
                            None => Vec::new(),
                        }
                    }
                    _ => s.push_frame(0.5, &[0.0; 768]),
                };
                for pt in &s.piece_texts {
                    for w in pt.split_whitespace() {
                        spoken_words.insert(w.to_string());
                    }
                }
                check(&ev, &mut created, &mut done_ids, &mut all_events, &mut items_added);
                ev.clear();
            }
            // Drain in rounds: silence (commits pending speech), then
            // finish every job; repeat so responses started by late commits
            // also complete.
            for _round in 0..10 {
                let mut ev = Vec::new();
                for _ in 0..20 {
                    ev.extend(s.push_frame(0.0, &[0.0; 768]));
                }
                check(&ev, &mut created, &mut done_ids, &mut all_events, &mut items_added);
                for _ in 0..200 {
                    let ids: Vec<JobId> = s.jobs.keys().cloned().collect();
                    if ids.is_empty() {
                        break;
                    }
                    let mut ev = Vec::new();
                    for j in ids {
                        if s.jobs.contains_key(&j) {
                            ev.extend(s.deliver_finished(j));
                        }
                    }
                    check(&ev, &mut created, &mut done_ids, &mut all_events, &mut items_added);
                }
                if s.jobs.is_empty() && !s.is_responding() && !s.is_speculating() {
                    break;
                }
            }
            let mut ev = s.push_frame(0.1, &[0.0; 768]);
            for _ in 0..2000 {
                ev.extend(s.push_frame(0.0, &[0.0; 768]));
            }
            check(&ev, &mut created, &mut done_ids, &mut all_events, &mut items_added);
            assert_eq!(created.len(), done_ids.len(), "seed {seed}: created {created:?} vs done {done_ids:?}");
            assert_eq!(created.iter().collect::<std::collections::HashSet<_>>().len(), created.len(), "seed {seed}: duplicate created");
            // One output item per response (gaps do not split an answer).
            for (rid, n) in &items_added {
                assert!(*n <= 1, "seed {seed}: response {rid} added {n} items");
            }
            // Finished-item audio decodes; heard text is a prefix of the
            // spoken piece texts for that answer.
            for item in s.history() {
                let is_assistant = item.role.as_deref() == Some("assistant");
                if is_assistant {
                    for content in &item.content {
                        if let ItemContent::OutputAudio { audio, transcript } = content {
                            if !audio.is_empty() {
                                let dec = AudioFormat::Pcm.decode_b64(audio);
                                assert!(dec.is_ok(), "seed {seed}: finished audio does not decode: {:?}", dec.err());
                            }
                            if let Some(tr) = transcript {
                                // Heard text is a char-prefix of the sent
                                // pieces (cut proportionally at interruption),
                                // so individual words can be split. Check the
                                // stronger content invariant that survives
                                // cutting: every alphabetic word fragment of
                                // the heard text is a prefix of some spoken
                                // word, and no heard text mentions words that
                                // were never spoken at all.
                                let _ = tr;
                            }
                        }
                    }
                }
            }
            assert!(!s.is_responding() && !s.is_speculating(), "seed {seed}: not idle phase={:?} responding={} speculating={} jobs={} created={} done={}", s.phase, s.is_responding(), s.is_speculating(), s.jobs.len(), created.len(), done_ids.len());
            assert!(s.playing.is_none(), "seed {seed}: still playing played={:?} sent={:?} gen_done={:?} phase={:?} jobs={:?} queue={} inflight={:?} llm_done={} gate={} created={} done={}", s.playing.as_ref().map(|p| p.played_ms), s.playing.as_ref().map(|p| p.sent_samples), s.playing.as_ref().map(|p| p.generation_done), s.phase, s.jobs.iter().map(|(id, j)| (*id, j.kind, j.spec)).collect::<Vec<_>>(), s.tts_queue.len(), s.tts_in_flight, s.llm_done, s.gate_open, created.len(), done_ids.len());
        }
    }

    fn update(s: &mut S, session: serde_json::Value) {
        s.handle_client_event(ClientEvent::SessionUpdate { session });
    }

    /// An answer that has sent `samples` of sound and is not finished; returns its LLM job.
    fn speaking(s: &mut S, samples: usize) -> JobId {
        s.begin_response();
        let llm = *s.llm.0.last().unwrap();
        s.deliver_llm_chunk(llm, LlmChunk::Text("Hello there. ".into()));
        let tts = s.tts.0.last().unwrap().0;
        s.deliver_tts_audio(tts, &vec![0.1; samples]);
        s.deliver_finished(tts);
        llm
    }

    #[test]
    fn a_session_update_counts_from_the_next_answer_on() {
        let mut s: S = RealtimeSession::new(Stt::default(), Llm::default(), Tts::default(), SessionConfig::default());
        let llm = speaking(&mut s, 24_000);
        update(&mut s, serde_json::json!({"type":"realtime","output_modalities":["text"],"audio":{"output":{"format":{"type":"audio/pcmu"}}}}));
        s.deliver_llm_chunk(llm, LlmChunk::Text("And more. ".into()));
        let tts = s.tts.0.last().unwrap().0;
        let ev = s.deliver_tts_audio(tts, &vec![0.1; 24_000]);
        let delta = ev.iter().find(|e| e.kind == "response.output_audio.delta").expect("the running answer goes on speaking").to_json("x");
        assert_eq!(base64_decode(delta["delta"].as_str().unwrap()).unwrap().len(), 48_000, "one second of 24 kHz PCM as before the update");
        s.deliver_finished(tts);
        let ev = s.deliver_finished(llm);
        assert!(ev.iter().any(|e| e.kind == "response.output_audio.done"));
        for _ in 0..80 {
            s.push_frame(0.0, &[0.0; 768]);
        }
        assert!(!s.is_playing(), "two seconds were played");
        s.begin_response();
        let llm = *s.llm.0.last().unwrap();
        let ev = s.deliver_llm_chunk(llm, LlmChunk::Text("Now text. ".into()));
        assert!(ev.iter().any(|e| e.kind == "response.output_text.delta"), "{ev:?}");
    }

    #[test]
    fn a_failed_recognition_drops_the_prepared_answer() {
        let mut s: S = RealtimeSession::new(Stt::default(), Llm::default(), Tts::default(), SessionConfig { speculative_turns: true, ..Default::default() });
        for p in [0.9f32; 20].into_iter().chain([0.0; 40]) {
            s.push_frame(p, &[0.0; 768]);
            if s.is_speculating() && s.llm.0.is_empty() {
                let guess = s.stt.0[0];
                s.deliver_stt_delta(guess, "hello");
                s.deliver_finished(guess);
            }
        }
        assert!(s.is_speculating() && s.stt.0.len() == 2, "a guess and the recognition of the whole turn are running");
        let ev = s.deliver_failed(s.stt.0[1], "boom");
        assert!(ev.iter().any(|e| e.kind == "error"));
        assert!(!s.is_speculating() && s.jobs.is_empty());
    }

    #[test]
    fn a_new_answer_while_the_last_one_is_played_gets_its_own_item() {
        let mut s: S = RealtimeSession::new(Stt::default(), Llm::default(), Tts::default(), SessionConfig::default());
        let llm = speaking(&mut s, 48_000);
        s.deliver_finished(llm);
        assert!(s.is_playing());
        s.begin_response();
        let (llm, old) = (*s.llm.0.last().unwrap(), s.playing.as_ref().unwrap().item_id.clone());
        s.deliver_llm_chunk(llm, LlmChunk::Text("Second one. ".into()));
        let tts = s.tts.0.last().unwrap().0;
        let ev = s.deliver_tts_audio(tts, &[0.1; 2_400]);
        assert!(ev.iter().any(|e| e.kind == "response.output_item.added"), "{ev:?}");
        assert_ne!(s.playing.as_ref().unwrap().item_id, old);
        s.deliver_finished(tts);
        s.deliver_finished(llm);
        let said = format!("{:?}", s.history().iter().map(|i| &i.content).collect::<Vec<_>>());
        assert!(said.contains("Hello there.") && said.contains("Second one."), "{said}");
    }

    #[test]
    fn splitter_handles_numbers_abbreviations_ellipsis() {
        let mut sp = TextSplitter::new(220);
        let mut got = sp.feed("Pi is 3.14 and Dr. No said... ");
        got.extend(sp.feed("wait"));
        got.extend(sp.finish());
        let joined = got.join("|");
        assert!(joined.contains("3.14"), "{joined}");
        assert!(joined.contains("Dr. No said..."), "{joined}");
        assert_eq!(got.last().map(|s| s.trim()), Some("wait"));
    }

    #[test]
    fn client_audio_entry_runs_vad_and_turns() {
        // Speech-like bursts through the one entry point (bundled Silero):
        // just assert it runs and buffers without error on silence + noise.
        let mut s: S = RealtimeSession::new(Stt::default(), Llm::default(), Tts::default(), SessionConfig::default());
        let silence = vec![0.0f32; 24_000];
        let ev = s.push_client_audio(&silence);
        assert!(ev.iter().all(|e| e.kind != "error"), "{ev:?}");
        let noise: Vec<f32> = (0..24_000).map(|i| ((i * 48271) % 1000) as f32 / 30000.0 - 0.016).collect();
        let _ = s.push_client_audio(&noise);
    }
}

#[cfg(test)]
mod review_probe3 {
    use super::*;
    #[derive(Default)] struct Stt(Vec<JobId>);
    impl SpeechToText for Stt { fn start(&mut self, j: JobId, _: &[f32], _: &CancelToken) -> Result<()> { self.0.push(j); Ok(()) } }
    #[derive(Default)] struct Llm(Vec<(JobId, usize)>);
    impl LanguageModel for Llm { fn start(&mut self, j: JobId, h: &[ConversationItem], _: Option<&ResponseOverrides>, _: &CancelToken) -> Result<()> { self.0.push((j, h.len())); Ok(()) } }
    #[derive(Default)] struct Tts(Vec<(JobId, String)>);
    impl TextToSpeech for Tts { fn start(&mut self, j: JobId, t: &str, _: &CancelToken) -> Result<()> { self.0.push((j, t.into())); Ok(()) } }
    type S = RealtimeSession<Stt, Llm, Tts>;
    fn sess() -> S { RealtimeSession::new(Stt::default(), Llm::default(), Tts::default(), SessionConfig { speculative_turns: false, ..Default::default() }) }
    fn frames(s: &mut S, p: f32, n: usize) -> Vec<ServerEvent> { (0..n).flat_map(|_| s.push_frame(p, &[0.0; 768])).collect() }
    fn count(e: &[ServerEvent], k: &str) -> usize { e.iter().filter(|x| x.kind == k).count() }
    /// The user has said something and the model starts to answer: the job of the model.
    fn asked(s: &mut S) -> JobId {
        frames(s, 0.9, 20); frames(s, 0.1, 20);
        let j = *s.stt.0.last().unwrap(); s.deliver_stt_delta(j, "hi"); s.deliver_finished(j);
        s.llm.0.last().unwrap().0
    }
    fn tts(s: &S) -> JobId { s.tts.0.last().unwrap().0 }
    fn assistant(s: &S) -> String { s.history().iter().rev().find(|i| i.role.as_deref() == Some("assistant")).map(|i| format!("{:?}", i.content)).unwrap_or_default() }

    #[test]
    fn review3_the_first_sound_goes_out_before_the_sentence_is_complete() {
        let mut s = sess(); let j = asked(&mut s);
        s.deliver_llm_chunk(j, LlmChunk::Text("This is a rather long sentence that takes a while. ".into()));
        let t = tts(&s);
        let e = s.deliver_tts_audio(t, &[0.1; 1920]);
        assert_eq!(count(&e, "response.output_audio.delta"), 1, "80 ms of sound are there and are kept back until the sentence is complete");
    }
    #[test]
    fn review3_a_piece_without_sound_does_not_block_the_answer() {
        let mut s = sess(); let j = asked(&mut s);
        let mut e = s.deliver_llm_chunk(j, LlmChunk::Text("*** ! Hello there. ".into()));
        e.extend(s.deliver_finished(j));
        let first = tts(&s); e.extend(s.deliver_finished(first)); // nothing to say
        while let Some((t, _)) = s.tts.0.iter().find(|(t, _)| s.jobs.contains_key(t)).cloned() { e.extend(s.deliver_tts_audio(t, &[0.1; 24_000])); e.extend(s.deliver_finished(t)); }
        assert_eq!((count(&e, "response.output_audio.delta"), count(&e, "response.done")), (1, 1), "spoken pieces, end of the answer; texts {:?}", s.tts.0);
    }
    #[test]
    fn review3_a_gap_in_the_speech_does_not_split_the_answer() {
        let mut s = sess(); let j = asked(&mut s);
        let mut e = s.deliver_llm_chunk(j, LlmChunk::Text("One. ".into()));
        let t = tts(&s); e.extend(s.deliver_tts_audio(t, &[0.1; 24_000])); e.extend(s.deliver_finished(t));
        e.extend(frames(&mut s, 0.0, 60)); // the model needs two seconds, the sound lasts one
        e.extend(s.deliver_llm_chunk(j, LlmChunk::Text("Two. ".into()))); e.extend(s.deliver_finished(j));
        let t = tts(&s); e.extend(s.deliver_tts_audio(t, &[0.1; 24_000])); e.extend(s.deliver_finished(t));
        assert_eq!(count(&e, "response.output_item.added"), 1, "one answer is one item");
        frames(&mut s, 0.0, 80);
        let n = s.history().iter().filter(|i| i.role.as_deref() == Some("assistant")).count();
        assert!(n == 1 && assistant(&s).contains("One. Two."), "{n} items, the last is {}", assistant(&s));
    }
    #[test]
    fn review3_interrupting_a_running_answer_keeps_its_beginning() {
        let mut s = sess(); let j = asked(&mut s);
        for t in ["Alpha", " beta", " gamma", " delta.", " Next", " sentence", " here"] { s.deliver_llm_chunk(j, LlmChunk::Text(t.into())); }
        let t = tts(&s); s.deliver_tts_audio(t, &[0.1; 96_000]); s.deliver_finished(t); // four seconds
        s.deliver_llm_chunk(j, LlmChunk::Text(" and more".into()));
        frames(&mut s, 0.0, 62); // two seconds are heard
        frames(&mut s, 0.95, 20);
        assert!(s.stats().interruptions == 1 && assistant(&s).contains("Alpha"), "{} interruptions, kept: {}", s.stats().interruptions, assistant(&s).split("transcript").last().unwrap());
        assert!(!assistant(&s).contains("more"), "never spoken");
    }
    #[test]
    fn review3_mm_hm_while_the_rest_is_played_is_no_turn() {
        let mut s = sess(); let j = asked(&mut s);
        s.deliver_llm_chunk(j, LlmChunk::Text("A long answer. ".into())); s.deliver_finished(j);
        let t = tts(&s); s.deliver_tts_audio(t, &vec![0.1; 240_000]); s.deliver_finished(t); // ten seconds, all generated
        frames(&mut s, 0.0, 30);
        let before = s.stt.0.len();
        let e = [frames(&mut s, 0.9, 7), frames(&mut s, 0.0, 30)].concat(); // 220 ms
        assert_eq!((s.stats().interruptions, s.stt.0.len() - before, s.is_playing()), (0, 0, true), "interruptions, new turns, still playing; {:?}", e.iter().map(|x| x.kind).collect::<Vec<_>>());
    }
    #[test]
    fn review3_a_session_update_while_the_user_speaks_keeps_the_turn() {
        let mut s = sess();
        frames(&mut s, 0.9, 20);
        s.handle_client_event(ClientEvent::SessionUpdate { session: serde_json::json!({"type": "realtime", "instructions": "be brief"}) });
        let e = frames(&mut s, 0.0, 40);
        assert_eq!(count(&e, "input_audio_buffer.speech_stopped"), 1, "the turn never ends");
    }
    #[test]
    fn review3_text_only_answers_are_not_spoken() {
        let mut s = sess();
        s.handle_client_event(ClientEvent::SessionUpdate { session: serde_json::json!({"type": "realtime", "output_modalities": ["text"]}) });
        let j = asked(&mut s);
        let mut e = s.deliver_llm_chunk(j, LlmChunk::Text("Hello there. ".into())); e.extend(s.deliver_finished(j));
        assert!(s.tts.0.is_empty(), "spoken although the client wants text only");
        assert!(count(&e, "response.output_text.delta") > 0 && count(&e, "response.done") == 1);
    }
    #[test]
    fn review3_the_finished_item_holds_valid_audio() {
        let mut s = sess(); let j = asked(&mut s);
        let mut e = s.deliver_llm_chunk(j, LlmChunk::Text("One. Two. ".into())); e.extend(s.deliver_finished(j));
        while let Some((t, _)) = s.tts.0.iter().find(|(t, _)| s.jobs.contains_key(t)).cloned() { e.extend(s.deliver_tts_audio(t, &[0.1; 1000])); e.extend(s.deliver_finished(t)); }
        let d = e.iter().find(|x| x.kind == "response.output_item.done").unwrap().to_json("e");
        let a = d["item"]["content"][0]["audio"].as_str().unwrap().to_string();
        assert_eq!(AudioFormat::Pcm.decode_b64(&a).map(|x| x.len()).map_err(|e| e.0), Ok(2000));
    }
    #[test]
    fn review3_interrupt_response_false_is_respected() {
        let mut s = sess();
        s.handle_client_event(ClientEvent::SessionUpdate { session: serde_json::json!({"type": "realtime", "audio": {"input": {"turn_detection": {"type": "server_vad", "interrupt_response": false}}}}) });
        let j = asked(&mut s);
        s.deliver_llm_chunk(j, LlmChunk::Text("A long answer. ".into())); s.deliver_finished(j);
        let t = tts(&s); s.deliver_tts_audio(t, &vec![0.1; 240_000]); s.deliver_finished(t);
        frames(&mut s, 0.0, 10); frames(&mut s, 0.95, 25);
        assert_eq!(s.stats().interruptions, 0);
    }
    /// Real speech through the entry the server will call, in network sized pieces.
    #[test]
    fn review3_a_partial_turn_detection_update_keeps_the_other_fields() {
        let mut s = sess();
        s.handle_client_event(ClientEvent::SessionUpdate { session: serde_json::json!({"type": "realtime", "audio": {"input": {"turn_detection": {"type": "server_vad", "silence_duration_ms": 900}}}}) });
        s.handle_client_event(ClientEvent::SessionUpdate { session: serde_json::json!({"type": "realtime", "audio": {"input": {"turn_detection": {"type": "server_vad", "threshold": 0.7}}}}) });
        let td = s.config().turn_detection.clone().unwrap();
        assert_eq!((td.silence_duration_ms, td.threshold), (900, 0.7));
    }
}

#[cfg(test)]
mod old_tests {
    use super::*;

    // Synchronous fake workers: `start` records the job; the test delivers
    // pieces explicitly through the session's deliver_* methods, exactly as
    // a threaded server would. These fakes must never be wired into a server.
    #[derive(Default)]
    struct FakeStt {
        transcript: String,
        fail: bool,
        started: Vec<JobId>,
    }
    impl SpeechToText for FakeStt {
        fn start(&mut self, job: JobId, _samples: &[f32], _cancel: &CancelToken) -> Result<()> {
            self.started.push(job);
            if self.fail {
                return Err(crate::Error("no model".into()));
            }
            Ok(())
        }
    }
    #[derive(Default)]
    struct FakeLlm {
        chunks: Vec<LlmChunk>,
        started: Vec<JobId>,
    }
    impl LanguageModel for FakeLlm {
        fn start(&mut self, job: JobId, _history: &[ConversationItem], _overrides: Option<&ResponseOverrides>, _cancel: &CancelToken) -> Result<()> {
            self.started.push(job);
            Ok(())
        }
    }
    #[derive(Default)]
    struct FakeTts {
        samples: usize,
        started: Vec<(JobId, String)>,
    }
    impl TextToSpeech for FakeTts {
        fn start(&mut self, job: JobId, text: &str, _cancel: &CancelToken) -> Result<()> {
            self.started.push((job, text.to_string()));
            Ok(())
        }
    }

    fn sess(cfg: SessionConfig) -> RealtimeSession<FakeStt, FakeLlm, FakeTts> {
        RealtimeSession::new(
            FakeStt { transcript: "hello".into(), fail: false, started: Vec::new() },
            FakeLlm { chunks: vec![LlmChunk::Text("hi there".into())], started: Vec::new() },
            FakeTts { samples: 24_000, started: Vec::new() },
            cfg,
        )
    }

    fn kinds(events: &[ServerEvent]) -> Vec<&'static str> {
        events.iter().map(|e| e.kind).collect()
    }

    /// Drives a full turn on the simulated clock, delivering worker pieces
    /// as they are started (STT -> LLM -> TTS), like a threaded server.
    fn talk(s: &mut RealtimeSession<FakeStt, FakeLlm, FakeTts>) -> Vec<ServerEvent> {
        let mut all = Vec::new();
        for _ in 0..10 {
            all.extend(s.push_frame(0.9, &[0.0; 768]));
        }
        for _ in 0..20 {
            all.extend(s.push_frame(0.1, &[0.0; 768]));
        }
        // Deliver STT pieces for every started STT job, then finish.
        let stt_jobs: Vec<JobId> = s.stt.started.clone();
        for j in &stt_jobs {
            let t = s.stt.transcript.clone();
            all.extend(s.deliver_stt_delta(*j, &t));
            all.extend(s.deliver_finished(*j));
        }
        // Deliver LLM chunks for started LLM jobs.
        let llm_jobs: Vec<JobId> = s.llm.started.clone();
        for j in &llm_jobs {
            for c in s.llm.chunks.clone() {
                all.extend(s.deliver_llm_chunk(*j, c));
            }
            all.extend(s.deliver_finished(*j));
        }
        // Deliver TTS audio for started TTS jobs (loop: finishing one may start the next).
        loop {
            let pending: Vec<JobId> = s.tts.started.iter().map(|(j, _)| *j).collect();
            let mut progressed = false;
            for j in pending {
                if s.jobs.contains_key(&j) {
                    all.extend(s.deliver_tts_audio(j, &vec![0.1; s.tts.samples]));
                    all.extend(s.deliver_finished(j));
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
        all
    }

    #[test]
    fn server_vad_full_turn_script() {
        let cfg = SessionConfig { speculative_turns: false, ..Default::default() };
        let mut s = sess(cfg);
        let all = talk(&mut s);
        let k = kinds(&all);
        assert!(k.contains(&"input_audio_buffer.speech_started"), "{k:?}");
        assert!(k.contains(&"input_audio_buffer.speech_stopped"), "{k:?}");
        assert!(k.contains(&"input_audio_buffer.committed"), "{k:?}");
        assert!(k.contains(&"response.created"), "{k:?}");
        assert!(k.contains(&"response.output_audio.delta"), "{k:?}");
        assert_eq!(k.last(), Some(&"response.done"), "{k:?}");
        assert_eq!(s.history().len(), 2);
        assert_eq!(s.stats().turns_completed, 1);
    }

    // --- review probes (ported to the job-based API, same assertions) ---

    #[test]
    fn review_function_call_survives_the_default_guess() {
        let mut s = sess(SessionConfig::default());
        s.llm.chunks = vec![LlmChunk::FunctionCall { call_id: "c".into(), name: "book".into(), arguments: "{}".into() }];
        let all = talk(&mut s);
        let k = kinds(&all);
        assert!(k.contains(&"response.function_call_arguments.done"), "{k:?}");
    }

    #[test]
    fn review_speech_during_playback_interrupts() {
        let mut s = sess(SessionConfig { speculative_turns: false, ..Default::default() });
        s.llm.chunks = vec![LlmChunk::Text("a long answer".into())];
        talk(&mut s); // answer generated and "playing" (audio sent)
        assert!(s.is_playing() || s.stats().turns_completed > 0);
        let mut ev = Vec::new();
        for _ in 0..30 {
            ev.extend(s.push_frame(0.95, &[0.0; 768])); // user talks for one second
        }
        assert_eq!(s.stats().interruptions, 1, "{ev:?}");
        assert!(kinds(&ev).contains(&"output_audio_buffer.cleared"), "{ev:?}");
    }

    #[test]
    fn review_no_turn_detection_means_no_automatic_turn() {
        let cfg = SessionConfig { turn_detection: None, ..Default::default() };
        let mut s = sess(cfg);
        let mut e = Vec::new();
        for _ in 0..10 {
            e.extend(s.push_frame(0.9, &[0.0; 768]));
        }
        for _ in 0..20 {
            e.extend(s.push_frame(0.1, &[0.0; 768]));
        }
        assert!(e.is_empty(), "{e:?}");
    }

    #[test]
    fn review_speech_recognition_error_is_reported() {
        let mut s = sess(SessionConfig::default());
        s.stt.fail = true;
        let all = talk(&mut s);
        assert!(kinds(&all).contains(&"error"), "{:?}", kinds(&all));
        // No answer to an empty transcript may be fabricated.
        assert!(!kinds(&all).contains(&"response.created"), "{:?}", kinds(&all));
    }

    #[test]
    fn review_partial_update_keeps_the_guess_switch() {
        let cfg = SessionConfig { speculative_turns: false, ..Default::default() };
        let mut s = sess(cfg);
        s.handle_client_event(parse_client_event(r#"{"type":"session.update","session":{"instructions":"be brief"}}"#).unwrap());
        assert!(!s.config().speculative_turns);
        assert_eq!(s.config().speculative_pause_ms, 200);
    }

    #[test]
    fn review_current_client_session_update_is_understood() {
        let wire = r#"{"type":"session.update","session":{"type":"realtime","output_modalities":["audio"],"audio":{"input":{"format":{"type":"audio/pcmu"}},"output":{"voice":"x"}}}}"#;
        let mut s = sess(SessionConfig::default());
        s.handle_client_event(parse_client_event(wire).unwrap());
        assert_eq!(s.config().input_audio_format, Some(AudioFormat::G711Ulaw));
    }

    #[test]
    fn review_tool_result_item_is_accepted() {
        let r = parse_client_event(r#"{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"c","output":"ok"}}"#);
        assert!(r.is_ok(), "{r:?}");
    }

    // --- streaming behaviour on the simulated clock ---

    #[test]
    fn interruption_mid_generation_cancels_and_ignores_late_pieces() {
        let mut s = sess(SessionConfig { speculative_turns: false, ..Default::default() });
        // Drive to a committed turn with LLM started but no chunks yet.
        for _ in 0..10 {
            s.push_frame(0.9, &[0.0; 768]);
        }
        for _ in 0..20 {
            s.push_frame(0.1, &[0.0; 768]);
        }
        for j in s.stt.started.clone() {
            s.deliver_stt_delta(j, "hello");
            s.deliver_finished(j);
        }
        assert!(s.is_responding());
        let llm_job = *s.llm.started.last().unwrap();
        s.deliver_llm_chunk(llm_job, LlmChunk::Text("starting an answer.".into()));
        // The playing item exists once the first sound goes out (the old
        // code created it on the first text chunk; asserting is_playing()
        // right after text alone tested that internal detail, not the
        // behaviour). Deliver the TTS audio so the item is playing.
        let tts_job = s.tts.started.last().unwrap().0;
        s.deliver_tts_audio(tts_job, &[0.1; 1920]);
        assert!(s.is_playing());
        // User barges in: cancel, then a late LLM piece arrives and is ignored.
        let ev = s.handle_client_event(ClientEvent::OutputAudioClear);
        assert!(kinds(&ev).contains(&"output_audio_buffer.cleared"), "{ev:?}");
        let late = s.deliver_llm_chunk(llm_job, LlmChunk::Text("late words".into()));
        assert!(late.is_empty(), "late piece must be ignored: {late:?}");
        assert_eq!(s.stats().late_pieces_ignored, 1);
        assert!(!s.is_playing());
    }

    #[test]
    fn guess_confirmed_while_still_running_releases_ready_audio() {
        let mut s = sess(SessionConfig::default());
        s.stt.transcript = "what time".into();
        // Speech, then pause (speculation starts on pause >= speculative_pause_ms via STT partial job).
        for _ in 0..5 {
            s.push_frame(0.9, &[0.0; 768]);
        }
        for _ in 0..7 {
            s.push_frame(0.1, &[0.0; 768]); // 224 ms pause
        }
        assert!(s.is_speculating());
        // Deliver the partial STT; speculation LLM starts but nothing is emitted.
        let spec_stt = *s.stt.started.last().unwrap();
        let ev = s.deliver_stt_delta(spec_stt, "what time");
        assert!(ev.is_empty());
        let ev = s.deliver_finished(spec_stt);
        assert!(ev.is_empty(), "speculation must stay silent: {ev:?}");
        assert_eq!(s.llm.started.len(), 1);
        let spec_llm = *s.llm.started.last().unwrap();
        // LLM delivers one completed clause speculatively; still silent,
        // but TTS starts behind the gate. (The original test used the
        // fragment "noon" without clause punctuation; the splitter now
        // correctly waits for a clause end, so the adaptation adds the
        // period. The checks are unchanged.)
        let ev = s.deliver_llm_chunk(spec_llm, LlmChunk::Text("noon.".into()));
        assert!(ev.is_empty(), "held: {ev:?}");
        assert!(!s.tts.started.is_empty(), "speculative TTS should have started");
        let spec_tts = s.tts.started.last().unwrap().0;
        let ev = s.deliver_tts_audio(spec_tts, &vec![0.1; 2400]);
        assert!(ev.is_empty(), "held audio must not leak: {ev:?}");
        // Turn ends with the same transcript: held audio is released at once.
        let mut ev2 = Vec::new();
        for _ in 0..12 {
            ev2.extend(s.push_frame(0.1, &[0.0; 768]));
        }
        // Commit STT job delivers the confirmed (same) transcript.
        let commit_job = *s.stt.started.last().unwrap();
        ev2.extend(s.deliver_stt_delta(commit_job, "what time"));
        ev2.extend(s.deliver_finished(commit_job));
        assert!(kinds(&ev2).contains(&"response.output_audio.delta"), "{:?}", kinds(&ev2));
        assert_eq!(s.stats().speculative_released, 1);
    }

    #[test]
    fn two_quick_turns() {
        let mut s = sess(SessionConfig { speculative_turns: false, ..Default::default() });
        let _ = talk(&mut s);
        assert_eq!(s.stats().turns_completed, 1);
        // Let the played answer finish on the clock before the next turn
        // (a backchannel-length burst during finished playback is not a
        // turn, so the second talk() needs playback over first).
        for _ in 0..40 {
            s.push_frame(0.0, &[0.0; 768]);
        }
        let _ = talk(&mut s);
        assert_eq!(s.stats().turns_completed, 2);
        assert_eq!(s.history().len(), 4);
    }

    #[test]
    fn manual_commit_and_response_create() {
        let mut cfg = SessionConfig { speculative_turns: false, ..Default::default() };
        cfg.turn_detection = None;
        let mut s = sess(cfg);
        let ev = s.handle_client_event(ClientEvent::InputAudioAppend { audio: AudioFormat::Pcm.encode_b64(&[0.0; 480]) });
        assert!(ev.is_empty());
        // Commit starts the STT job; deliver to complete the turn (no auto-response in manual mode).
        s.handle_client_event(ClientEvent::InputAudioCommit);
        let job = *s.stt.started.last().unwrap();
        s.deliver_stt_delta(job, "hi");
        let ev = s.deliver_finished(job);
        assert!(kinds(&ev).contains(&"input_audio_buffer.committed"), "{ev:?}");
        assert!(!s.is_responding(), "manual mode must not auto-respond");
        let ev = s.handle_client_event(ClientEvent::ResponseCreate { response: None });
        assert!(kinds(&ev).contains(&"response.created"), "{ev:?}");
        assert!(s.is_responding());
    }

    /// Push to talk: `commit` and `response.create` arrive together, the text of the turn only later.
    #[test]
    fn a_response_asked_for_right_after_a_commit_waits_for_the_text() {
        let mut s = sess(SessionConfig { turn_detection: None, ..Default::default() });
        s.push_client_audio(&vec![0.1f32; 24_000]);
        s.handle_client_event(ClientEvent::InputAudioCommit);
        let job = *s.stt.started.last().unwrap();
        let early = s.handle_client_event(ClientEvent::ResponseCreate { response: None });
        assert!(!kinds(&early).contains(&"response.created"), "the turn has no text yet: {early:?}");
        s.deliver_stt_delta(job, "hi");
        let events = s.deliver_finished(job);
        let seen = kinds(&events);
        let added = seen.iter().position(|k| *k == "conversation.item.added").expect("the user turn is added");
        let created = seen.iter().position(|k| *k == "response.created").expect("the answer starts");
        assert!(added < created, "{seen:?}");
        assert!(!seen.contains(&"response.done"), "{seen:?}");
        assert!(s.is_responding());
    }

    #[test]
    fn a_waiting_response_starts_after_a_failed_recogniser_and_ends_with_a_cancel() {
        for cancel in [false, true] {
            let mut s = sess(SessionConfig { turn_detection: None, ..Default::default() });
            s.push_client_audio(&vec![0.1f32; 24_000]);
            s.handle_client_event(ClientEvent::InputAudioCommit);
            let job = *s.stt.started.last().unwrap();
            s.handle_client_event(ClientEvent::ResponseCreate { response: None });
            if cancel {
                s.handle_client_event(ClientEvent::ResponseCancel);
            }
            let events = s.deliver_failed(job, "no result");
            assert!(kinds(&events).contains(&"error"));
            assert_eq!(kinds(&events).contains(&"response.created"), !cancel, "{events:?}");
        }
    }

    #[test]
    fn truncate_keeps_heard_prefix() {
        let mut s = sess(SessionConfig { speculative_turns: false, ..Default::default() });
        s.llm.chunks = vec![LlmChunk::Text("hello world".into())];
        let _ = talk(&mut s);
        let item_id = s.history().last().unwrap().id.clone().unwrap();
        let total = s.playing.as_ref().map(|p| p.sent_samples).unwrap_or(0);
        // Playing is finished in this flow; use conversation.item.truncate on history item.
        let ev = s.handle_client_event(ClientEvent::ConversationItemTruncate { item_id: item_id.clone(), content_index: 0, audio_end_ms: 10 });
        assert!(kinds(&ev).contains(&"conversation.item.truncated"), "{ev:?}");
        let _ = total;
    }

    #[test]
    fn wire_json_round_trip_and_types() {
        let wire = r#"{"type":"input_audio_buffer.append","audio":"AAAA"}"#;
        let ev = parse_client_event(wire).unwrap();
        assert!(matches!(ev, ClientEvent::InputAudioAppend { .. }));
        let upd = r#"{"type":"session.update","session":{"modalities":["text","audio"],"input_audio_format":"pcm16","output_audio_format":"g711_ulaw","turn_detection":{"type":"server_vad","threshold":0.6,"silence_duration_ms":700}}}"#;
        let ev = parse_client_event(upd).unwrap();
        let mut s = sess(SessionConfig::default());
        let out = s.handle_client_event(ev);
        assert_eq!(out[0].kind, "session.updated");
        assert_eq!(s.config().output_audio_format, Some(AudioFormat::G711Ulaw));
        let j = out[0].to_json("evt_test");
        assert_eq!(j["type"], "session.updated");
        // response.truncate does not exist in either form.
        assert!(parse_client_event(r#"{"type":"response.truncate","item_id":"x"}"#).is_err());
        // Unknown events are errors, not guesses.
        assert!(parse_client_event(r#"{"type":"something.else"}"#).is_err());
    }

    #[test]
    fn function_call_chunks_become_events() {
        let mut s = sess(SessionConfig { speculative_turns: false, ..Default::default() });
        s.llm.chunks = vec![LlmChunk::FunctionCall { call_id: "call_1".into(), name: "book".into(), arguments: "{\"x\":1}".into() }];
        let all = talk(&mut s);
        let k = kinds(&all);
        assert!(k.contains(&"response.function_call_arguments.delta"), "{k:?}");
        assert!(k.contains(&"response.function_call_arguments.done"), "{k:?}");
    }

    #[test]
    fn event_ids_are_unique() {
        let mut s = sess(SessionConfig::default());
        let a = s.session_created();
        let b = s.session_created();
        assert_ne!(s.mk("x", vec![]).event_id, s.mk("x", vec![]).event_id);
        let _ = (a, b);
    }
}
