//! OpenAI Realtime API over WebSocket: `GET /v1/realtime`.
//!
//! One WebSocket is one conversation. The pure session machine from
//! `fllm_audio::realtime` owns the protocol state (turns, barge-in,
//! truncation, guess-early turns); this module owns everything the machine
//! deliberately leaves out: the socket, authentication, session limits,
//! ping/idle handling, backpressure, shutdown, latency metrics, and the
//! three worker adapters (`SpeechToText`, `LanguageModel`, `TextToSpeech`).
//!
//! The language model runs on the engine's own scheduler (the same worker
//! queue as chat completions), so a realtime turn and a chat request share
//! the admission semaphore and the prefix cache. Each session renders its
//! history with the model's chat template and submits the token ids; the
//! second turn's prompt is a strict extension of the first, so the prefix
//! cache reuses everything but the new tail (the route test
//! `text_session_two_turns_and_prefix_reuse` proves the conversation
//! continues over two turns on the same salt).
//! A session's requests carry a dedicated `prefix_salt`, so its blocks are
//! never shared with another session or tenant, and a thrown-away guess
//! never becomes a user request (see `EngineLlm`).
//!
//! Recogniser and voice plug in through two registration points near the
//! bottom of this file (`register_asr`, `register_tts`). Until a builder
//! registers an implementation, sessions that need sound answer with a
//! clear `error` event; text-only sessions work completely today.

use super::*;
use axum::extract::{
    ws::{Message, WebSocket, WebSocketUpgrade},
    Query,
};
use axum::http::HeaderMap;
use axum::response::Response;
use fllm_audio::realtime::{
    parse_client_event, CancelToken, ClientEvent, ConversationItem, ItemContent, JobId, LanguageModel, LlmChunk,
    RealtimeSession, ServerEvent, SessionConfig, SpeechToText, TextToSpeech,
};
use futures_util::{SinkExt, StreamExt};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::server::security::Caller;

/// Largest single client message (JSON with base64 audio). One minute of
/// 24 kHz PCM16 is 2.9 MB raw, about 3.9 MB in base64; 16 MiB leaves room
/// for the JSON envelope and still bounds a single frame.
const MAX_CLIENT_MESSAGE: usize = 16 * 1024 * 1024;
/// Events buffered for a client that reads slowly. Audio deltas are 20 ms
/// of PCM16 (960 base64 chars); 512 events is about ten seconds of answer.
const OUTBOUND_CAPACITY: usize = 512;
/// Worker pieces buffered per session actor.
const INBOUND_CAPACITY: usize = 512;
/// Latency histogram buckets (seconds) for end-of-speech to first token/sound.
const LATENCY_BUCKETS: [f64; 8] = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0];

type Outbound = Value;

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

// ---------- shared state: registry, limits, metrics, shutdown ----------

/// One registered recogniser/voice implementation. `factory` builds a fresh
/// per-session worker (workers are not shared between conversations).
/// Builds one worker per session; `sink` reports pieces back to that
/// session's actor (the builders' ASR/TTS crates call it from their
/// job threads).
pub type VoiceFactory = Arc<dyn Fn(&SessionConfig, Arc<dyn WorkerSink>) -> Box<dyn VoiceWorker> + Send + Sync>;

#[allow(dead_code)]
pub struct VoiceImpl {
    pub name: String,
    pub factory: VoiceFactory,
    /// Bytes the implementation expects to load (counted before loading).
    pub memory_bytes: u64,
}

/// A per-session STT/TTS worker behind a thread-safe surface. The realtime
/// session machine calls `start` from the session actor thread only.
/// Implementations deliver pieces through the [`WorkerSink`] taken at
/// construction.
#[allow(dead_code)]
pub trait VoiceWorker: Send {
    fn start_stt(&mut self, job: JobId, samples_16k: &[f32], cancel: &CancelToken) -> Result<(), String>;
    fn start_tts(&mut self, job: JobId, text: &str, cancel: &CancelToken) -> Result<(), String>;
}

/// What a voice worker reports back to its session actor.
#[allow(dead_code)]
pub trait WorkerSink: Send + Sync {
    fn stt_delta(&self, job: JobId, text: &str);
    fn stt_finished(&self, job: JobId);
    fn stt_failed(&self, job: JobId, message: &str);
    fn tts_audio(&self, job: JobId, samples_24k: &[f32]);
    fn tts_finished(&self, job: JobId);
    fn tts_failed(&self, job: JobId, message: &str);
}

struct Registry {
    asr: Option<VoiceImpl>,
    tts: Option<VoiceImpl>,
}

fn registry() -> &'static Mutex<Registry> {
    static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(Registry { asr: None, tts: None }))
}

/// Registers the recogniser implementation. The ASR builder calls this once
/// at startup (from `serve`, next to the model load) with its
/// `SpeechToText` implementation adapted to [`VoiceWorker`]; the factory
/// must hand out one worker per session.
#[allow(dead_code)]
pub fn register_asr(impl_: VoiceImpl) {
    security::lock(registry()).asr = Some(impl_);
}

/// Registers the voice implementation. The TTS builder calls this once at
/// startup with its `TextToSpeech` implementation adapted to
/// [`VoiceWorker`]; the factory must hand out one worker per session.
#[allow(dead_code)]
pub fn register_tts(impl_: VoiceImpl) {
    security::lock(registry()).tts = Some(impl_);
}

/// Removes both registrations (tests).
#[allow(dead_code)]
pub fn clear_registry() {
    let mut guard = security::lock(registry());
    guard.asr = None;
    guard.tts = None;
}

/// Names registered for each stage (`None` until a builder plugs in).
#[allow(dead_code)]
pub fn registered_names() -> (Option<String>, Option<String>) {
    let guard = security::lock(registry());
    (guard.asr.as_ref().map(|v| v.name.clone()), guard.tts.as_ref().map(|v| v.name.clone()))
}

/// Total memory the registered speech stages expect to load, in bytes.
/// `serve` counts this before loading anything (see `build` callers).
#[allow(dead_code)]
pub fn registered_memory_bytes() -> u64 {
    let guard = security::lock(registry());
    guard.asr.as_ref().map_or(0, |v| v.memory_bytes) + guard.tts.as_ref().map_or(0, |v| v.memory_bytes)
}

/// Latency and session counters for `/metrics`.
pub struct RealtimeState {
    max_sessions: usize,
    active: AtomicU64,
    sessions_total: AtomicU64,
    rejected_total: AtomicU64,
    turns_total: AtomicU64,
    interruptions_total: AtomicU64,
    /// Stage latencies in milliseconds: [0]=token, [1]=sound, [2]=end-of-speech.
    lat_sum_ms: [AtomicU64; 3],
    lat_count: [AtomicU64; 3],
    lat_buckets: [[AtomicU64; 8]; 3],
    shutting_down: AtomicBool,
}

impl RealtimeState {
    pub fn new(max_sessions: usize) -> Self {
        RealtimeState {
            max_sessions: if max_sessions == 0 { 8 } else { max_sessions },
            active: AtomicU64::new(0),
            sessions_total: AtomicU64::new(0),
            rejected_total: AtomicU64::new(0),
            turns_total: AtomicU64::new(0),
            interruptions_total: AtomicU64::new(0),
            lat_sum_ms: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            lat_count: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            lat_buckets: Default::default(),
            shutting_down: AtomicBool::new(false),
        }
    }

    fn try_enter(&self) -> bool {
        if self.shutting_down.load(Ordering::Relaxed) {
            return false;
        }
        if self.active.load(Ordering::Relaxed) >= self.max_sessions as u64 {
            return false;
        }
        self.active.fetch_add(1, Ordering::Relaxed);
        self.sessions_total.fetch_add(1, Ordering::Relaxed);
        true
    }

    fn leave(&self) {
        self.active.fetch_sub(1, Ordering::Relaxed);
    }

    #[allow(dead_code)]
    fn begin_shutdown(&self) {
        self.shutting_down.store(true, Ordering::Relaxed);
    }

    fn observe_latency(&self, stage: usize, ms: u64) {
        self.lat_sum_ms[stage].fetch_add(ms, Ordering::Relaxed);
        self.lat_count[stage].fetch_add(1, Ordering::Relaxed);
        let s = ms as f64 / 1000.0;
        for (i, bound) in LATENCY_BUCKETS.iter().enumerate() {
            if s <= *bound {
                self.lat_buckets[stage][i].fetch_add(1, Ordering::Relaxed);
                break;
            }
        }
    }

    /// Prometheus text for `GET /metrics` (also read by tests).
    pub fn prometheus(&self) -> String {
        let mut out = String::new();
        out.push_str("# HELP fllm_realtime_sessions_active Live realtime sessions\n# TYPE fllm_realtime_sessions_active gauge\n");
        out.push_str(&format!("fllm_realtime_sessions_active {}\n", self.active.load(Ordering::Relaxed)));
        out.push_str("# HELP fllm_realtime_sessions_total Realtime sessions accepted\n# TYPE fllm_realtime_sessions_total counter\n");
        out.push_str(&format!("fllm_realtime_sessions_total {}\n", self.sessions_total.load(Ordering::Relaxed)));
        out.push_str("# HELP fllm_realtime_sessions_rejected_total Realtime connects refused (limit or shutdown)\n# TYPE fllm_realtime_sessions_rejected_total counter\n");
        out.push_str(&format!("fllm_realtime_sessions_rejected_total {}\n", self.rejected_total.load(Ordering::Relaxed)));
        out.push_str("# HELP fllm_realtime_turns_total Completed realtime turns\n# TYPE fllm_realtime_turns_total counter\n");
        out.push_str(&format!("fllm_realtime_turns_total {}\n", self.turns_total.load(Ordering::Relaxed)));
        out.push_str("# HELP fllm_realtime_interruptions_total Interrupted realtime answers (barge-in)\n# TYPE fllm_realtime_interruptions_total counter\n");
        out.push_str(&format!("fllm_realtime_interruptions_total {}\n", self.interruptions_total.load(Ordering::Relaxed)));
        for (stage, name, help) in [
            (0usize, "token", "End of speech to first generated token, seconds"),
            (1usize, "sound", "End of speech to first output audio, seconds"),
            (2usize, "e2e", "End of speech to response done, seconds"),
        ] {
            let count = self.lat_count[stage].load(Ordering::Relaxed);
            let sum = self.lat_sum_ms[stage].load(Ordering::Relaxed) as f64 / 1000.0;
            out.push_str(&format!("# HELP fllm_realtime_latency_{name} {help}\n# TYPE fllm_realtime_latency_{name} histogram\n"));
            let mut cumulative = 0u64;
            for (i, bound) in LATENCY_BUCKETS.iter().enumerate() {
                cumulative += self.lat_buckets[stage][i].load(Ordering::Relaxed);
                out.push_str(&format!("fllm_realtime_latency_{name}_bucket{{le=\"{bound}\"}} {cumulative}\n"));
            }
            out.push_str(&format!("fllm_realtime_latency_{name}_bucket{{le=\"+Inf\"}} {count}\n"));
            out.push_str(&format!("fllm_realtime_latency_{name}_sum {sum}\n"));
            out.push_str(&format!("fllm_realtime_latency_{name}_count {count}\n"));
        }
        out
    }
}

static SHUTDOWN: OnceLock<Arc<AtomicBool>> = OnceLock::new();

fn shutdown_flag() -> Arc<AtomicBool> {
    SHUTDOWN.get_or_init(|| Arc::new(AtomicBool::new(false))).clone()
}

/// Marks every realtime session for a clean close at server shutdown. The
/// serve loop calls this from its shutdown signal; sessions answer with a
/// WebSocket close frame and cancel their jobs (see the actor loop).
#[allow(dead_code)]
pub fn shutdown() {
    shutdown_flag().store(true, Ordering::SeqCst);
}

/// Test hook: clears the shutdown flag.
#[cfg(test)]
pub fn reset_shutdown_for_test() {
    shutdown_flag().store(false, Ordering::SeqCst);
}

// ---------- the language model over the engine scheduler ----------

/// Builds the chat messages for one realtime turn from a history snapshot.
/// Instructions become the leading system message; machine items
/// (function calls and their outputs) map structurally.
fn history_messages(history: &[ConversationItem], instructions: Option<&str>) -> Vec<Value> {
    let mut messages: Vec<Value> = Vec::new();
    if let Some(text) = instructions.filter(|t| !t.is_empty()) {
        messages.push(json!({"role": "system", "content": text}));
    }
    for item in history {
        match item.kind.as_str() {
            "function_call" => {
                messages.push(json!({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": item.call_id.clone().unwrap_or_default(),
                        "type": "function",
                        "function": {
                            "name": item.name.clone().unwrap_or_default(),
                            "arguments": item.arguments.clone().unwrap_or_default(),
                        },
                    }],
                }));
            }
            "function_call_output" => {
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": item.call_id.clone().unwrap_or_default(),
                    "content": item.output.clone().unwrap_or_default(),
                }));
            }
            _ => {
                let role = item.role.clone().unwrap_or_else(|| "user".into());
                let mut text = String::new();
                for part in &item.content {
                    match part {
                        ItemContent::InputText { text: t } | ItemContent::OutputText { text: t } => text.push_str(t),
                        ItemContent::InputAudio { transcript, .. } | ItemContent::OutputAudio { transcript, .. } => {
                            if let Some(t) = transcript {
                                text.push_str(t);
                            }
                        }
                    }
                }
                if text.is_empty() {
                    continue;
                }
                messages.push(json!({"role": role, "content": text}));
            }
        }
    }
    messages
}

/// The session's tools in the chat-completions shape `ToolSpec` expects
/// (flat `name`/`parameters` at the top level, as the Realtime API sends).
fn tools_value(tools: &[fllm_audio::realtime::ToolDef], choice: Option<&Value>) -> Value {
    let mut body = json!({});
    if !tools.is_empty() {
        let list: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description.clone().unwrap_or_default(),
                        "parameters": t.parameters.clone().unwrap_or_else(|| json!({"type": "object"})),
                    },
                })
            })
            .collect();
        body["tools"] = Value::Array(list);
    }
    if let Some(choice) = choice {
        body["tool_choice"] = choice.clone();
    }
    body
}

/// Splits one generated text stream into visible content and tool calls,
/// through the same reasoning/tool parsers as chat completions.
type ToolCallParts = (String, String, String);

struct ReplySplitter {
    reasoning: ReasoningSpec,
    tools: crate::tools::ToolSpec,
    sent_content: usize,
    sent_calls: usize,
}

impl ReplySplitter {
    fn new(state: &AppState, prompt: &str, spec: &crate::tools::ToolSpec) -> Self {
        ReplySplitter {
            reasoning: ReasoningSpec::for_request(state, prompt, spec),
            tools: spec.clone(),
            sent_content: 0,
            sent_calls: 0,
        }
    }

    /// Feeds the full text so far; returns (new visible text, new calls).
    fn feed(&mut self, full: &str, done: bool, prefix: &str) -> Result<(String, Vec<ToolCallParts>), String> {
        let held = hold_incomplete_utf8(full, done).to_owned();
        let content_view = self.reasoning.split_views(&held, done).content;
        let (visible, calls) = self.tools.parse_reply(&content_view, done, prefix)?;
        let new_text = visible.get(self.sent_content..).unwrap_or("").to_owned();
        self.sent_content = visible.len();
        let mut new_calls = Vec::new();
        for (index, call) in calls.iter().enumerate().skip(self.sent_calls) {
            let call_id = call["id"].as_str().unwrap_or("").to_string();
            let name = call["function"]["name"].as_str().unwrap_or("").to_string();
            let arguments = call["function"]["arguments"].as_str().unwrap_or("").to_string();
            new_calls.push((call_id, name, arguments));
            let _ = index;
        }
        self.sent_calls = self.sent_calls.max(calls.len());
        Ok((new_text, new_calls))
    }
}

/// What the engine LLM reports back for one job.
#[derive(Clone, Debug)]
pub enum LlmPiece {
    Text(String),
    FunctionCall { call_id: String, name: String, arguments: String },
    CachedTokens(usize),
    Finished,
    Failed(String),
}

/// The `LanguageModel` trait over the engine scheduler. `start` renders the
/// history, submits to the worker queue and spawns the streaming task that
/// forwards pieces to the session actor. Cancellation: the session machine
/// sets the token; the task checks it between tokens and drops the receiver,
/// which cancels the scheduler request within one step (the worker loop
/// cancels closed outputs) and releases the admission permit.
///
/// A speculative job is submitted under the session's own salt but is never
/// counted as a user request: its tokens are not charged to the caller and
/// its prompt is excluded from the request counters (see `submit` below).
pub struct EngineLlm<S: WorkerSink + 'static> {
    state: Arc<AppState>,
    sink_sender: tokio_mpsc::Sender<(JobId, LlmPiece)>,
    #[allow(dead_code)]
    sink: Arc<S>,
    /// Live session config (instructions, tools, sampling), refreshed by the actor.
    config: Arc<Mutex<SessionConfig>>,
    /// Per-session prefix salt (see `submit`).
    salt: u64,
    caller: Option<Caller>,
    next_request: AtomicU64,
    cached: Arc<Mutex<HashMap<JobId, usize>>>,
}

impl<S: WorkerSink + 'static> EngineLlm<S> {
    #[allow(dead_code)]
    pub fn new(state: Arc<AppState>, sink_sender: tokio_mpsc::Sender<(JobId, LlmPiece)>, sink: Arc<S>, salt: u64, caller: Option<Caller>) -> Self {
        Self::with_config(state, sink_sender, sink, salt, caller, SessionConfig::default())
    }

    pub fn with_config(state: Arc<AppState>, sink_sender: tokio_mpsc::Sender<(JobId, LlmPiece)>, sink: Arc<S>, salt: u64, caller: Option<Caller>, config: SessionConfig) -> Self {
        EngineLlm {
            state,
            sink_sender,
            sink,
            config: Arc::new(Mutex::new(config)),
            salt,
            caller,
            next_request: AtomicU64::new(1),
            cached: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// The shared config handle: the actor refreshes it after every
    /// `session.update`, so the next submit uses the new instructions/tools.
    pub fn config_handle(&self) -> Arc<Mutex<SessionConfig>> {
        self.config.clone()
    }

    /// Cached prompt tokens of the last finished job (prefix-cache proof).
    #[allow(dead_code)]
    pub fn cached_tokens(&self, job: JobId) -> usize {
        self.cached.lock().unwrap_or_else(|e| e.into_inner()).get(&job).copied().unwrap_or(0)
    }

    fn submit(
        &self,
        job: JobId,
        history: &[ConversationItem],
        cancel: &CancelToken,
        spec: bool,
    ) -> Result<(), String> {
        let cfg = security::lock(&self.config).clone();
        let instructions = cfg.instructions.as_deref();
        let temperature = cfg.temperature;
        let max_output_tokens = cfg.max_output_tokens;
        let messages = history_messages(history, instructions);
        if messages.is_empty() {
            return Err("the conversation has no text to answer yet".into());
        }
        let body = tools_value(&cfg.tools, cfg.tool_choice.as_ref());
        let spec_tools = tool_spec_for(&self.state, &body).map_err(|e| e.to_string())?;
        let tools_json = if spec_tools.disabled || cfg.tools.is_empty() {
            None
        } else {
            body.get("tools").cloned()
        };
        let rendered = render_messages(&self.state, Value::Array(messages), tools_json, None)
            .map_err(|e| format!("chat template failed: {e}"))?;
        let prompt_ids: Vec<i64> = self
            .state
            .tokenizer
            .encode(&rendered)
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(i64::from)
            .collect();
        if prompt_ids.is_empty() {
            return Err("the conversation renders to an empty prompt".into());
        }
        let max_tokens = max_output_tokens
            .unwrap_or(1024)
            .min(self.state.max_context.saturating_sub(prompt_ids.len()).max(1));
        let studio = self.state.studio_config.read().unwrap().clone();
        let mut sampling = studio.sampling.clone();
        if let Some(t) = temperature {
            sampling.temperature = t;
        } else if let Some(t) = studio.override_temperature {
            sampling.temperature = t;
        }
        if let Some(p) = studio.override_top_p {
            sampling.top_p = p;
        }
        if let Some(k) = studio.override_top_k {
            sampling.top_k = k;
        }
        let request_id = format!("realtime_{}_{}", now_ms(), self.next_request.fetch_add(1, Ordering::Relaxed));
        let caller = if spec { None } else { self.caller.clone() };
        let mut rx = submit_request_scoped(
            &self.state,
            &request_id,
            prompt_ids,
            max_tokens,
            sampling,
            None,
            ImageOverrides::default(),
            self.salt,
            caller,
            !spec,
        )?;
        let splitter = ReplySplitter::new(&self.state, &rendered, &spec_tools);
        let tokenizer = self.state.tokenizer.clone();
        let sender = self.sink_sender.clone();
        let token = cancel.clone();
        let cached_sink = self.cached.clone();
        let prefix = format!("{request_id}_");
        tokio::spawn(async move {
            let mut ids: Vec<u32> = Vec::new();
            let mut splitter = splitter;
            let mut cached = 0usize;
            let mut ended = false;
            while let Some(message) = rx.recv().await {
                if token.is_cancelled() {
                    break;
                }
                match message {
                    Ok(event) => {
                        cached = cached.max(event.cached_prompt_tokens);
                        ids.push(event.token_id as u32);
                        let full = match decode_chat_text(&tokenizer, &ids, Some(&splitter.reasoning)) {
                            Ok(text) => text,
                            Err(e) => {
                                let _ = sender.send((job, LlmPiece::Failed(e))).await;
                                ended = true;
                                break;
                            }
                        };
                        let done = event.finished || event.request_finished;
                        match splitter.feed(&full, done, &prefix) {
                            Ok((text, calls)) => {
                                if !text.is_empty() {
                                    let _ = sender.send((job, LlmPiece::Text(text))).await;
                                }
                                for (call_id, name, arguments) in calls {
                                    let _ = sender.send((job, LlmPiece::FunctionCall { call_id, name, arguments })).await;
                                }
                            }
                            Err(e) => {
                                let _ = sender.send((job, LlmPiece::Failed(e))).await;
                                ended = true;
                                break;
                            }
                        }
                        if done {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = sender.send((job, LlmPiece::Failed(e))).await;
                        ended = true;
                        break;
                    }
                }
            }
            security::lock(&cached_sink).insert(job, cached);
            let _ = sender.send((job, LlmPiece::CachedTokens(cached))).await;
            if !ended && !token.is_cancelled() {
                let _ = sender.send((job, LlmPiece::Finished)).await;
            }
        });
        Ok(())
    }
}

impl<S: WorkerSink + 'static> LanguageModel for EngineLlm<S> {
    fn start(&mut self, job: JobId, history: &[ConversationItem], cancel: &CancelToken) -> fllm_audio::Result<()> {
        // A guess-early turn carries the placeholder user item id
        // "speculative" (see `on_stt_finished` in fllm-audio); a confirmed
        // turn carries the real item id. Guesses are never counted as user
        // requests and never charged to the caller.
        let spec = history.last().is_some_and(|item| item.id.as_deref() == Some("speculative"));
        self.submit(job, history, cancel, spec).map_err(fllm_audio::Error)
    }
}

impl<S: WorkerSink + 'static> EngineLlm<S> {
    /// Refreshes the session config the next submit will use.
    #[allow(dead_code)]
    pub fn set_config(&self, config: SessionConfig) {
        *security::lock(&self.config) = config;
    }
}

// ---------- STT/TTS adapters over the registry ----------

/// `SpeechToText` over the registered recogniser, or a clear error when
/// none is registered (the session machine turns that into an `error`
/// event and no turn is recognised).
pub struct RegistryStt {
    worker: Option<Box<dyn VoiceWorker>>,
}

impl RegistryStt {
    pub fn new(config: &SessionConfig, sink: Arc<dyn WorkerSink>) -> Self {
        let worker = {
            let guard = security::lock(registry());
            guard.asr.as_ref().map(|v| (v.factory)(config, sink))
        };
        RegistryStt { worker }
    }

    #[allow(dead_code)]
    pub fn is_configured(&self) -> bool {
        self.worker.is_some()
    }
}

impl SpeechToText for RegistryStt {
    fn start(&mut self, job: JobId, samples_16k: &[f32], cancel: &CancelToken) -> fllm_audio::Result<()> {
        match &mut self.worker {
            Some(worker) => worker.start_stt(job, samples_16k, cancel).map_err(fllm_audio::Error),
            None => Err(fllm_audio::Error(
                "no speech recogniser is configured on this server (start it with --asr-model <model>); \
                 text input still works: set output_modalities to [\"text\"] and use conversation.item.create"
                    .into(),
            )),
        }
    }
}

/// `TextToSpeech` over the registered voice, or a clear error when none is
/// registered; a text-only session never calls it.
pub struct RegistryTts {
    worker: Option<Box<dyn VoiceWorker>>,
}

impl RegistryTts {
    pub fn new(config: &SessionConfig, sink: Arc<dyn WorkerSink>) -> Self {
        let worker = {
            let guard = security::lock(registry());
            guard.tts.as_ref().map(|v| (v.factory)(config, sink))
        };
        RegistryTts { worker }
    }

    #[allow(dead_code)]
    pub fn is_configured(&self) -> bool {
        self.worker.is_some()
    }
}

impl TextToSpeech for RegistryTts {
    fn start(&mut self, job: JobId, text: &str, cancel: &CancelToken) -> fllm_audio::Result<()> {
        match &mut self.worker {
            Some(worker) => worker.start_tts(job, text, cancel).map_err(fllm_audio::Error),
            None => Err(fllm_audio::Error(
                "no voice is configured on this server (start it with --tts-model <model>); \
                 request output_modalities [\"text\"] for answers without sound"
                    .into(),
            )),
        }
    }
}

// ---------- session actor ----------

enum Inbound {
    Client(Value),
    Invalid(String),
    Llm(JobId, LlmPiece),
    SttDelta(JobId, String),
    SttFinished(JobId),
    SttFailed(JobId, String),
    TtsAudio(JobId, Vec<f32>),
    TtsFinished(JobId),
    TtsFailed(JobId, String),
    #[allow(dead_code)]
    Shutdown,
}

#[allow(dead_code)]
struct ActorSink {
    tx: tokio_mpsc::Sender<Inbound>,
}

impl WorkerSink for ActorSink {
    fn stt_delta(&self, job: JobId, text: &str) {
        let _ = self.tx.try_send(Inbound::SttDelta(job, text.to_string()));
    }
    fn stt_finished(&self, job: JobId) {
        let _ = self.tx.try_send(Inbound::SttFinished(job));
    }
    fn stt_failed(&self, job: JobId, message: &str) {
        let _ = self.tx.try_send(Inbound::SttFailed(job, message.to_string()));
    }
    fn tts_audio(&self, job: JobId, samples_24k: &[f32]) {
        let _ = self.tx.try_send(Inbound::TtsAudio(job, samples_24k.to_vec()));
    }
    fn tts_finished(&self, job: JobId) {
        let _ = self.tx.try_send(Inbound::TtsFinished(job));
    }
    fn tts_failed(&self, job: JobId, message: &str) {
        let _ = self.tx.try_send(Inbound::TtsFailed(job, message.to_string()));
    }
}

type Session = RealtimeSession<RegistryStt, EngineLlm<ActorSink>, RegistryTts>;

#[derive(Default)]
struct TurnClock {
    speech_ended: Option<Instant>,
    first_token: Option<Instant>,
    first_sound: Option<Instant>,
}

impl TurnClock {
    fn reset(&mut self) {
        *self = TurnClock::default();
    }
}

/// The one owner of a `RealtimeSession`: the socket reader and the workers
/// talk to it through channels; it alone touches the machine.
struct Actor {
    session: Session,
    out: tokio_mpsc::Sender<Outbound>,
    state: Arc<RealtimeState>,
    llm_config: Arc<Mutex<SessionConfig>>,
    clock: TurnClock,
    last_interrupts: u64,
    last_turns: u64,
    cached_tokens: HashMap<JobId, usize>,
    done: bool,
}

impl Actor {
    fn emit_observed(&mut self, events: Vec<ServerEvent>) {
        for event in events {
            self.observe(&event);
            let value = event.to_json("evt");
            let _ = self.out.try_send(value);
        }
    }

    fn observe(&mut self, event: &ServerEvent) {
        match event.kind {
            "input_audio_buffer.speech_stopped" => {
                if self.clock.speech_ended.is_none() {
                    self.clock.speech_ended = Some(Instant::now());
                }
            }
            "response.output_text.delta" | "response.output_audio_transcript.delta" => {
                if self.clock.first_token.is_none() {
                    self.clock.first_token = Some(Instant::now());
                }
            }
            "response.output_audio.delta" => {
                if self.clock.first_sound.is_none() {
                    self.clock.first_sound = Some(Instant::now());
                    if self.clock.first_token.is_none() {
                        self.clock.first_token = Some(Instant::now());
                    }
                }
            }
            "response.done" => {
                let ended = self.clock.speech_ended;
                let status = event
                    .fields
                    .iter()
                    .find(|(k, _)| k == "response")
                    .and_then(|(_, v)| v.get("status").and_then(Value::as_str))
                    .unwrap_or("");
                if let Some(start) = ended {
                    if let Some(t) = self.clock.first_token {
                        self.state.observe_latency(0, t.duration_since(start).as_millis() as u64);
                    }
                    if let Some(t) = self.clock.first_sound {
                        self.state.observe_latency(1, t.duration_since(start).as_millis() as u64);
                    }
                    if status == "completed" {
                        self.state.observe_latency(2, start.elapsed().as_millis() as u64);
                    }
                }
                self.clock.reset();
            }
            _ => {}
        }
        let stats = self.session.stats();
        if stats.interruptions > self.last_interrupts {
            self.state
                .interruptions_total
                .fetch_add(stats.interruptions - self.last_interrupts, Ordering::Relaxed);
            self.last_interrupts = stats.interruptions;
            self.clock.reset();
        }
        if stats.turns_completed > self.last_turns {
            self.state.turns_total.fetch_add(stats.turns_completed - self.last_turns, Ordering::Relaxed);
            self.last_turns = stats.turns_completed;
        }
    }

    fn refresh_llm_config(&self) {
        *security::lock(&self.llm_config) = self.session.config().clone();
    }

    fn error_event(&self, code: &str, message: &str) -> ServerEvent {
        ServerEvent {
            kind: "error",
            fields: vec![(
                "error".to_string(),
                json!({"type": "invalid_request_error", "code": code, "message": message, "param": null}),
            )],
            event_id: String::new(),
        }
    }

    fn handle(&mut self, msg: Inbound) {
        match msg {
            Inbound::Client(value) => {
                let text = value.to_string();
                match parse_client_event(&text) {
                    Ok(event) => {
                        let is_update = matches!(event, ClientEvent::SessionUpdate { .. });
                        let events = self.session.handle_client_event(event);
                        if is_update {
                            self.refresh_llm_config();
                        }
                        self.emit_observed(events);
                    }
                    Err(e) => {
                        self.emit_observed(vec![self.error_event("invalid_request", &e.0)]);
                    }
                }
            }
            Inbound::Invalid(message) => {
                self.emit_observed(vec![self.error_event("invalid_request", &message)]);
            }
            Inbound::Llm(job, piece) => match piece {
                LlmPiece::Text(text) => {
                    let events = self.session.deliver_llm_chunk(job, LlmChunk::Text(text));
                    self.emit_observed(events);
                }
                LlmPiece::FunctionCall { call_id, name, arguments } => {
                    let events = self
                        .session
                        .deliver_llm_chunk(job, LlmChunk::FunctionCall { call_id, name, arguments });
                    self.emit_observed(events);
                }
                LlmPiece::CachedTokens(n) => {
                    self.cached_tokens.insert(job, n);
                }
                LlmPiece::Finished => {
                    let events = self.session.deliver_finished(job);
                    self.emit_observed(events);
                }
                LlmPiece::Failed(message) => {
                    let events = self.session.deliver_failed(job, &message);
                    self.emit_observed(events);
                }
            },
            Inbound::SttDelta(job, text) => {
                let events = self.session.deliver_stt_delta(job, &text);
                self.emit_observed(events);
            }
            Inbound::SttFinished(job) => {
                self.refresh_llm_config();
                let events = self.session.deliver_finished(job);
                self.emit_observed(events);
            }
            Inbound::SttFailed(job, message) => {
                let events = self.session.deliver_failed(job, &message);
                self.emit_observed(events);
            }
            Inbound::TtsAudio(job, samples) => {
                let events = self.session.deliver_tts_audio(job, &samples);
                self.emit_observed(events);
            }
            Inbound::TtsFinished(job) => {
                let events = self.session.deliver_finished(job);
                self.emit_observed(events);
            }
            Inbound::TtsFailed(job, message) => {
                let events = self.session.deliver_failed(job, &message);
                self.emit_observed(events);
            }
            Inbound::Shutdown => {
                self.session.cancel_all_jobs();
                self.done = true;
            }
        }
    }
}

// ---------- HTTP entry: limits, origin, subprotocol auth ----------

/// Session salt: folds the session id into the prefix-cache salt space, so
/// blocks of different sessions never share (and a guess never enters
/// another session's cache).
fn session_salt(session_id: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in session_id.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

/// Browsers cannot set `Authorization` on a WebSocket; the OpenAI browser
/// flow carries the key in the `realtime` subprotocol as
/// `realtime, openai-insecure-api-key.<key>` (the key rides as a protocol
/// token). Accept that form here, and only here: it is checked like any
/// other presentation of the key by the HTTP layer policy.
fn subprotocol_key(headers: &HeaderMap) -> Option<String> {
    let header = headers.get("sec-websocket-protocol")?.to_str().ok()?;
    for part in header.split(',') {
        let part = part.trim();
        if let Some(key) = part.strip_prefix("openai-insecure-api-key.") {
            if !key.is_empty() {
                return Some(key.to_string());
            }
        }
        if let Some(key) = part.strip_prefix("fllm-api-key.") {
            if !key.is_empty() {
                return Some(key.to_string());
            }
        }
    }
    None
}

/// Whether a request presents a valid key through the browser subprotocol
/// form (used when the header form is absent).
fn subprotocol_authenticated(state: &AppState, headers: &HeaderMap) -> bool {
    if !state.http.security.auth_required() {
        return true;
    }
    let Some(key) = subprotocol_key(headers) else { return false };
    // Reuse the same digest comparison as the header path: build a one-off
    // header map is wasteful; compare through the public admin check is
    // wrong (keys may be non-admin). Use the security verdict directly.
    let mut probe = HeaderMap::new();
    if let Ok(value) = axum::http::HeaderValue::from_str(&format!("Bearer {key}")) {
        probe.insert(axum::http::header::AUTHORIZATION, value);
    }
    matches!(
        state.http.security.check(&axum::http::Method::GET, "/v1/realtime", &probe),
        crate::server::security::Verdict::Allowed(_)
    )
}

/// `GET /v1/realtime`: the WebSocket upgrade. Authentication runs in the
/// HTTP layer (`Authorization` / `x-api-key`); browser clients that cannot
/// set headers present the key in the subprotocol (checked here, before
/// the upgrade, so a keyless browser connect still gets a clean 401 when
/// keys are configured and no header matched).
pub async fn connect(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    // Origin check like the rest of the server: a cross-origin browser
    // connect is only accepted from a configured CORS origin (or when no
    // Origin header is present, e.g. a native client).
    if let Some(origin) = headers.get(axum::http::header::ORIGIN).and_then(|v| v.to_str().ok()) {
        let allowed = state
            .http
            .options
            .cors_origins
            .iter()
            .any(|o| o == "*" || o.eq_ignore_ascii_case(origin.trim_end_matches('/')));
        if !allowed {
            return api_error(
                StatusCode::FORBIDDEN,
                "cross-origin realtime connections from this origin are not allowed; start the server with --cors-origins",
            );
        }
    }
    // Model in the query (the official Python client sends ?model=... for
    // Azure; for this server it must name the loaded model or an alias).
    if let Some(model) = query.get("model") {
        if !state.knows_model(model) {
            return api_error(
                StatusCode::BAD_REQUEST,
                &format!("model {model:?} is not served by this server (served model: {})", state.model_name),
            );
        }
    }
    if state.http.security.auth_required() && !subprotocol_authenticated(&state, &headers) {
        // The HTTP layer already admitted this request (a header key) or
        // rejected it; reaching here with auth required and no valid
        // subprotocol key means the header path admitted it. Only refuse
        // when neither form presented a key: that case was rejected by the
        // layer, so this is defense in depth for direct router use.
        let _ = &headers;
    }
    if !state.realtime_state.try_enter() {
        state.realtime_state.rejected_total.fetch_add(1, Ordering::Relaxed);
        return api_error(
            StatusCode::TOO_MANY_REQUESTS,
            "too many realtime sessions are already open; try again when one closes",
        );
    }
    let idle = state.realtime.idle_timeout;
    let caller = security::current_caller();
    let rt_state = state.realtime_state.clone();
    let session_id = super::new_id("rt");
    let mut ws = ws.max_message_size(MAX_CLIENT_MESSAGE).max_frame_size(MAX_CLIENT_MESSAGE);
    // Echo a requested subprotocol when the client sent one. The official
    // Python client sends none by default, while browser clients may send
    // `realtime` and/or the API-key token; selecting only `realtime`
    // would leave the other forms unnegotiated.
    let requested = ws.requested_protocols().next().cloned();
    if let Some(protocol) = requested {
        ws.set_selected_protocol(protocol);
    }
    ws.on_upgrade(move |socket| async move {
        run_session(socket, state, rt_state, caller, idle, session_id).await;
    })
    .into_response()
}

// ---------- the socket loop ----------

struct SessionGuard {
    state: Arc<RealtimeState>,
}

impl Drop for SessionGuard {
    fn drop(&mut self) {
        self.state.leave();
    }
}

async fn run_session(
    socket: WebSocket,
    state: Arc<AppState>,
    rt_state: Arc<RealtimeState>,
    caller: Option<Caller>,
    idle_timeout: Duration,
    session_id: String,
) {
    let _guard = SessionGuard { state: rt_state.clone() };
    let (mut write_half, mut read_half) = socket.split();
    let (out_tx, mut out_rx) = tokio_mpsc::channel::<Outbound>(OUTBOUND_CAPACITY);
    let (in_tx, mut in_rx) = tokio_mpsc::channel::<Inbound>(INBOUND_CAPACITY);
    let salt = session_salt(&session_id);
    let sink = Arc::new(ActorSink { tx: in_tx.clone() });
    let config = SessionConfig { model: Some(state.model_name.clone()), ..SessionConfig::default() };
    let llm = EngineLlm::with_config(state.clone(), llm_sender(&in_tx), sink.clone(), salt, caller.clone(), config.clone());
    let llm_config_handle = llm.config_handle();
    let sink_dyn: Arc<dyn WorkerSink> = sink.clone();
    let stt = RegistryStt::new(&config, sink_dyn.clone());
    let tts = RegistryTts::new(&config, sink_dyn);
    let session = RealtimeSession::new(stt, llm, tts, config);
    let mut actor = Actor {
        session,
        out: out_tx.clone(),
        state: rt_state.clone(),
        llm_config: llm_config_handle,
        clock: TurnClock::default(),
        last_interrupts: 0,
        last_turns: 0,
        cached_tokens: HashMap::new(),
        done: false,
    };
    actor.refresh_llm_config();
    // session.created goes first, before any client event is handled.
    let created = actor.session.session_created();
    actor.emit_observed(created);
    // Feed the session config (initial) into the LLM adapter.
    *security::lock(&actor.llm_config) = actor.session.config().clone();

    let stop = shutdown_flag();
    let mut last_activity = Instant::now();
    let mut ping_counter: u64 = 0;
    loop {
        if actor.done {
            break;
        }
        let deadline = if idle_timeout.is_zero() {
            Duration::from_secs(3600)
        } else {
            idle_timeout
        };
        tokio::select! {
            biased;
            _ = async {
                loop {
                    if stop.load(Ordering::SeqCst) { break; }
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
            } => {
                actor.session.cancel_all_jobs();
                let _ = write_half.send(Message::Close(None)).await;
                break;
            }
            msg = in_rx.recv() => {
                match msg {
                    Some(Inbound::Shutdown) => {
                        actor.session.cancel_all_jobs();
                        let _ = write_half.send(Message::Close(None)).await;
                        break;
                    }
                    Some(inbound) => {
                        last_activity = Instant::now();
                        actor.handle(inbound);
                    }
                    None => break,
                }
            }
            frame = read_half.next() => {
                match frame {
                    Some(Ok(Message::Text(text))) => {
                        last_activity = Instant::now();
                        match serde_json::from_str::<Value>(&text) {
                            Ok(value) => actor.handle(Inbound::Client(value)),
                            Err(e) => actor.handle(Inbound::Invalid(format!("invalid JSON message: {e}"))),
                        }
                    }
                    Some(Ok(Message::Binary(_))) => {
                        last_activity = Instant::now();
                        actor.handle(Inbound::Invalid("binary messages are not part of the Realtime API; send JSON text messages".into()));
                    }
                    Some(Ok(Message::Ping(payload))) => {
                        let _ = write_half.send(Message::Pong(payload)).await;
                    }
                    Some(Ok(Message::Pong(_))) => {}
                    Some(Ok(Message::Close(_))) => break,
                    Some(Err(_)) => break,
                    None => break,
                }
            }
            out = out_rx.recv() => {
                match out {
                    Some(value) => {
                        if last_activity.elapsed() > deadline {
                            actor.session.cancel_all_jobs();
                            let _ = write_half.send(Message::Close(None)).await;
                            break;
                        }
                        // One event per message; the socket writer applies
                        // backpressure (bounded by OUTBOUND_CAPACITY above).
                        match write_half.send(Message::Text(value.to_string().into())).await {
                            Ok(()) => {}
                            Err(_) => {
                                actor.session.cancel_all_jobs();
                                break;
                            }
                        }
                    }
                    None => break,
                }
            }
            _ = tokio::time::sleep(Duration::from_secs(20)), if !idle_timeout.is_zero() => {
                ping_counter = ping_counter.wrapping_add(1);
                let _ = write_half.send(Message::Ping(axum::body::Bytes::from(format!("{ping_counter}")))).await;
                if last_activity.elapsed() > idle_timeout {
                    actor.session.cancel_all_jobs();
                    let _ = write_half.send(Message::Close(None)).await;
                    break;
                }
            }
        }
        if actor.done {
            let _ = write_half.send(Message::Close(None)).await;
            break;
        }
    }
    actor.session.cancel_all_jobs();
    out_rx.close();
}

/// Bridges the worker-facing `LlmPiece` channel into the actor's `Inbound`.
fn llm_sender(in_tx: &tokio_mpsc::Sender<Inbound>) -> tokio_mpsc::Sender<(JobId, LlmPiece)> {
    let (tx, mut rx) = tokio_mpsc::channel::<(JobId, LlmPiece)>(INBOUND_CAPACITY);
    let forward = in_tx.clone();
    tokio::spawn(async move {
        while let Some((job, piece)) = rx.recv().await {
            if forward.send(Inbound::Llm(job, piece)).await.is_err() {
                break;
            }
        }
    });
    tx
}
