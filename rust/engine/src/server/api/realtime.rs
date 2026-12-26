//! OpenAI Realtime API over WebSocket: `GET /v1/realtime`.
//!
//! One WebSocket is one conversation. The pure session machine from
//! `fllm_audio::realtime` owns the protocol state (turns, barge-in,
//! truncation, guess-early turns); this module owns the socket,
//! authentication, session limits, ping/idle handling, backpressure,
//! shutdown, latency metrics, and the three worker adapters
//! (`SpeechToText`, `LanguageModel`, `TextToSpeech`).
//!
//! Sound needs a recogniser and a voice. Until an implementation is
//! registered on the server state, sessions that need sound answer with a
//! clear `error` event; text-only sessions work completely. There are no
//! CLI flags for sound models yet.

use super::*;
use axum::extract::{
    ws::{Message, WebSocket, WebSocketUpgrade},
    Query,
};
use axum::http::HeaderMap;
use axum::response::Response;
use fllm_audio::realtime::{
    parse_client_event, CancelToken, ClientEvent, ConversationItem, ItemContent, JobId, LanguageModel, LlmChunk,
    RealtimeSession, ResponseOverrides, ServerEvent, SessionConfig, SpeechToText, TextToSpeech,
};
use futures_util::{SinkExt, StreamExt};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::server::security::Caller;
use crate::structured::request_grammar;

const MAX_CLIENT_MESSAGE: usize = 16 * 1024 * 1024;
const INBOUND_CAPACITY: usize = 512;
/// Worker pieces waiting for the actor; the forwarder applies backpressure.
const WORKER_CAPACITY: usize = 64;
/// Queued output audio budget in samples (about 10 s at 24 kHz). Beyond it
/// the actor holds TTS pieces back instead of growing memory.
const OUTBOUND_AUDIO_BUDGET: usize = 240_000;
const LATENCY_BUCKETS: [f64; 8] = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0];

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

// ---------- voice registration (per server) ----------

/// Builds the worker of one job; `sink` reports its pieces back to the
/// session's actor.
pub type VoiceFactory = Arc<dyn Fn(&SessionConfig, Arc<dyn WorkerSink>) -> Box<dyn VoiceWorker> + Send + Sync>;

pub struct VoiceImpl {
    pub factory: VoiceFactory,
}

/// A recogniser or a voice. The factory builds one per job and `start_*` runs on the session's task: it has to return at
/// once and do the work on a thread of its own, which keeps the sink and looks at `cancel` between its steps. While
/// `start_*` runs, the session cannot hear an interruption. The job ends with `*_finished` or `*_failed`, or with an
/// error when the last copy of the sink is dropped before.
pub trait VoiceWorker: Send {
    fn start_stt(&mut self, job: JobId, samples_16k: &[f32], cancel: &CancelToken) -> Result<(), String>;
    fn start_tts(&mut self, job: JobId, text: &str, cancel: &CancelToken) -> Result<(), String>;
}

/// What a voice worker reports back to its session actor.
pub trait WorkerSink: Send + Sync {
    fn stt_delta(&self, job: JobId, text: &str);
    fn stt_finished(&self, job: JobId);
    fn stt_failed(&self, job: JobId, message: &str);
    fn tts_audio(&self, job: JobId, samples_24k: &[f32]);
    fn tts_finished(&self, job: JobId);
    fn tts_failed(&self, job: JobId, message: &str);
}

#[derive(Default)]
pub struct VoiceRegistry {
    asr: Option<VoiceImpl>,
    tts: Option<VoiceImpl>,
}

impl AppState {
    #[cfg(test)]
    pub fn register_voice(&self, asr_factory: VoiceFactory, tts_factory: VoiceFactory) {
        let mut guard = security::lock(&self.realtime_voice);
        guard.asr = Some(VoiceImpl { factory: asr_factory });
        guard.tts = Some(VoiceImpl { factory: tts_factory });
    }
}

// ---------- session state: limits, metrics, shutdown ----------

pub struct RealtimeState {
    max_sessions: usize,
    active: AtomicU64,
    sessions_total: AtomicU64,
    rejected_total: AtomicU64,
    turns_total: AtomicU64,
    interruptions_total: AtomicU64,
    lat_sum_ms: [AtomicU64; 3],
    lat_count: [AtomicU64; 3],
    lat_buckets: [[AtomicU64; 8]; 3],
    shutting_down: AtomicBool,
    spec_started: AtomicU64,
    spec_released: AtomicU64,
    /// Max actor poll durations (microseconds), for the latency tests.
    poll_max_audio_us: AtomicU64,
    poll_max_us: AtomicU64,
}

pub struct SpecStats {
    pub started: u64,
    pub released: u64,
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
            spec_started: AtomicU64::new(0),
            spec_released: AtomicU64::new(0),
            poll_max_audio_us: AtomicU64::new(0),
            poll_max_us: AtomicU64::new(0),
        }
    }

    /// Atomically takes a slot when one is free.
    fn try_enter(self: &Arc<Self>) -> Option<SessionGuard> {
        if self.shutting_down.load(Ordering::SeqCst) {
            return None;
        }
        let mut current = self.active.load(Ordering::SeqCst);
        loop {
            if current >= self.max_sessions as u64 {
                return None;
            }
            match self.active.compare_exchange_weak(current, current + 1, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
        if self.shutting_down.load(Ordering::SeqCst) {
            self.active.fetch_sub(1, Ordering::SeqCst);
            return None;
        }
        self.sessions_total.fetch_add(1, Ordering::Relaxed);
        Some(SessionGuard { state: self.clone() })
    }

    #[cfg(test)]
    pub fn active_sessions(&self) -> u64 {
        self.active.load(Ordering::Relaxed)
    }

    fn leave(&self) {
        self.active.fetch_sub(1, Ordering::SeqCst);
    }

    pub fn begin_shutdown(&self) {
        self.shutting_down.store(true, Ordering::SeqCst);
    }

    /// Waits until every session has ended, at most `limit`.
    pub async fn sessions_ended(&self, limit: Duration) {
        let started = Instant::now();
        while self.active.load(Ordering::SeqCst) > 0 && started.elapsed() < limit {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    pub fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::SeqCst)
    }

    #[cfg(test)]
    pub fn reset_poll_stats(&self) {
        self.poll_max_audio_us.store(0, Ordering::SeqCst);
        self.poll_max_us.store(0, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub fn poll_stats(&self) -> (Duration, Duration) {
        (
            Duration::from_micros(self.poll_max_audio_us.load(Ordering::SeqCst)),
            Duration::from_micros(self.poll_max_us.load(Ordering::SeqCst)),
        )
    }

    pub(crate) fn observe_poll(&self, audio: bool, dur: Duration) {
        let us = dur.as_micros() as u64;
        self.poll_max_us.fetch_max(us, Ordering::SeqCst);
        if audio {
            self.poll_max_audio_us.fetch_max(us, Ordering::SeqCst);
        }
    }

    #[cfg(test)]
    pub fn spec_stats_snapshot(&self) -> SpecStats {
        SpecStats {
            started: self.spec_started.load(Ordering::Relaxed),
            released: self.spec_released.load(Ordering::Relaxed),
        }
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
            out.push_str(&format!("# HELP fllm_realtime_latency_{name}_seconds {help}\n# TYPE fllm_realtime_latency_{name}_seconds histogram\n"));
            let mut cumulative = 0u64;
            for (i, bound) in LATENCY_BUCKETS.iter().enumerate() {
                cumulative += self.lat_buckets[stage][i].load(Ordering::Relaxed);
                out.push_str(&format!("fllm_realtime_latency_{name}_seconds_bucket{{le=\"{bound}\"}} {cumulative}\n"));
            }
            out.push_str(&format!("fllm_realtime_latency_{name}_seconds_bucket{{le=\"+Inf\"}} {count}\n"));
            out.push_str(&format!("fllm_realtime_latency_{name}_seconds_sum {sum}\n"));
            out.push_str(&format!("fllm_realtime_latency_{name}_seconds_count {count}\n"));
        }
        out
    }
}

pub struct SessionGuard {
    state: Arc<RealtimeState>,
}

impl Drop for SessionGuard {
    fn drop(&mut self) {
        self.state.leave();
    }
}

// ---------- history rendering ----------

#[cfg(test)]
pub(crate) fn history_messages_for_test(history: &[ConversationItem], instructions: Option<&str>) -> Vec<Value> {
    history_messages(history, instructions)
}

fn history_messages(history: &[ConversationItem], instructions: Option<&str>) -> Vec<Value> {
    let mut messages: Vec<Value> = Vec::new();
    if let Some(text) = instructions.filter(|t| !t.is_empty()) {
        messages.push(json!({"role": "system", "content": text}));
    }
    let mut i = 0usize;
    while i < history.len() {
        let item = &history[i];
        match item.kind.as_str() {
            "function_call" => {
                // Several calls of one answer render as ONE assistant
                // message with several tool_calls, as the chat route gets it.
                let mut calls = Vec::new();
                let mut j = i;
                while j < history.len() && history[j].kind == "function_call" {
                    let call = &history[j];
                    calls.push(json!({
                        "id": call.call_id.clone().unwrap_or_default(),
                        "type": "function",
                        "function": {
                            "name": call.name.clone().unwrap_or_default(),
                            "arguments": call.arguments.clone().unwrap_or_default(),
                        },
                    }));
                    j += 1;
                }
                messages.push(json!({"role": "assistant", "content": "", "tool_calls": calls}));
                i = j;
                continue;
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
                    i += 1;
                    continue;
                }
                messages.push(json!({"role": role, "content": text}));
            }
        }
        i += 1;
    }
    messages
}

/// Number of history items behind each rendered message (for mapping a
/// dropped message span back to history items). Grouped function calls
/// count as one span of several items; empty-text items produce no
/// message and are counted into the following message's span.
pub(crate) fn message_item_spans(history: &[ConversationItem]) -> Vec<usize> {
    let mut spans = Vec::new();
    let mut pending = 0usize;
    let mut i = 0usize;
    while i < history.len() {
        let item = &history[i];
        if item.kind == "function_call" {
            let mut n = pending + 1;
            pending = 0;
            i += 1;
            while i < history.len() && history[i].kind == "function_call" {
                n += 1;
                i += 1;
            }
            spans.push(n);
            continue;
        }
        if item.kind == "function_call_output" {
            spans.push(pending + 1);
            pending = 0;
            i += 1;
            continue;
        }
        // message item: text empty items are skipped by history_messages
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
            pending += 1;
            i += 1;
            continue;
        }
        spans.push(pending + 1);
        pending = 0;
        i += 1;
    }
    if pending > 0 {
        if let Some(last) = spans.last_mut() {
            *last += pending;
        } else {
            spans.push(pending);
        }
    }
    spans
}

fn is_role(message: &Value, role: &str) -> bool {
    message.get("role").and_then(Value::as_str) == Some(role)
}

/// End of the oldest droppable part of `messages[at..]`: everything before the next user message, so that the rest
/// starts with a user again and a tool result never loses its call. Without a later user message it is one message with
/// the tool results behind it; the newest part always stays (`None`).
fn exchange_end(messages: &[Value], at: usize) -> Option<usize> {
    let rest = messages.get(at + 1..)?;
    let end = match rest.iter().position(|m| is_role(m, "user")) {
        Some(next) => at + 1 + next,
        None => at + 1 + rest.iter().take_while(|m| is_role(m, "tool")).count(),
    };
    (end < messages.len()).then_some(end)
}

/// Cuts `messages` from the front until the rendered prompt has at most `target` tokens and returns the history items
/// that left with them. The first message stays when it is a system message. `spans` are the history items behind each
/// message (`message_item_spans`), `instructions` tells that the first message is not from the history. `cost` estimates
/// the tokens of one message, to cut in as few steps as possible; `measure` renders and counts exactly.
pub(crate) fn drop_exchanges(
    messages: &mut Vec<Value>,
    spans: &[usize],
    instructions: bool,
    mut tokens: usize,
    target: usize,
    cost: &dyn Fn(&Value) -> usize,
    measure: &mut dyn FnMut(&[Value]) -> Result<usize, String>,
) -> Result<std::ops::Range<usize>, String> {
    let kept = usize::from(messages.first().is_some_and(|m| is_role(m, "system")));
    let first = kept - usize::from(instructions).min(kept);
    let mut dropped = 0;
    while tokens > target {
        let (mut end, mut estimate) = (kept, tokens);
        while estimate > target {
            let Some(next) = exchange_end(messages, end) else { break };
            estimate = estimate.saturating_sub(messages[end..next].iter().map(cost).sum());
            end = next;
        }
        if end == kept {
            break;
        }
        messages.drain(kept..end);
        dropped += end - kept;
        tokens = measure(messages)?;
    }
    let start: usize = spans.iter().take(first).sum();
    Ok(start..start + spans.iter().skip(first).take(dropped).sum::<usize>())
}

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

/// Splits one generated text stream into visible content and tool calls.
/// The chat route behaviour this mirrors: keep what was sent, emit only
/// the part of the current visible text that extends it, and on the final
/// chunk emit whatever remains of the final visible text after the sent
/// prefix (common-prefix aware, so a parser correction at the end still
/// delivers the final text instead of losing it).
type ToolCallParts = (String, String, String);

pub(crate) struct ReplySplitter {
    reasoning: ReasoningSpec,
    tools: crate::tools::ToolSpec,
    sent_content: String,
    sent_calls: usize,
}

impl ReplySplitter {
    pub(crate) fn new(state: &AppState, prompt: &str, spec: &crate::tools::ToolSpec) -> Self {
        ReplySplitter {
            reasoning: ReasoningSpec::for_request(state, prompt, spec),
            tools: spec.clone(),
            sent_content: String::new(),
            sent_calls: 0,
        }
    }

    pub(crate) fn feed(&mut self, full: &str, done: bool, prefix: &str) -> Result<(String, Vec<ToolCallParts>), String> {
        let held = hold_incomplete_utf8(full, done).to_owned();
        let content_view = self.reasoning.split_views(&held, done).content;
        let (visible, calls) = self.tools.parse_reply(&content_view, done, prefix)?;
        let new_text = if done {
            // Final text: everything after the sent prefix. When the final
            // text is not an extension of what was sent (a correction in
            // the tail the parsers trimmed differently at the end), emit
            // the final text after the common prefix so the joined deltas
            // end at the final visible text rather than losing the tail.
            let common = common_prefix_len(&self.sent_content, &visible);
            let rest = visible[common..].to_owned();
            self.sent_content = visible.clone();
            rest
        } else {
            match visible.strip_prefix(&self.sent_content) {
                Some(rest) => {
                    self.sent_content = visible.clone();
                    rest.to_owned()
                }
                None => String::new(),
            }
        };
        let mut new_calls = Vec::new();
        for call in calls.iter().skip(self.sent_calls) {
            new_calls.push((
                call["id"].as_str().unwrap_or("").to_string(),
                call["function"]["name"].as_str().unwrap_or("").to_string(),
                call["function"]["arguments"].as_str().unwrap_or("").to_string(),
            ));
        }
        self.sent_calls = self.sent_calls.max(calls.len());
        Ok((new_text, new_calls))
    }
}

fn common_prefix_len(a: &str, b: &str) -> usize {
    let mut n = 0;
    for (x, y) in a.chars().zip(b.chars()) {
        if x != y {
            break;
        }
        n += x.len_utf8();
    }
    n
}

/// Incremental text decoder with the chat route's streaming rule: each
/// step decodes all ids so far, and the returned text is that decode
/// without a trailing incomplete character (trimmed replacement
/// characters while generation runs). Multi-token characters and
/// SentencePiece pieces (whose leading space belongs to the piece)
/// therefore decode exactly as one full decode of all ids, and the
/// first token already produces its text. `finish` returns the full
/// decode including a trailing incomplete character.
pub(crate) struct IncrementalDecoder {
    tokenizer: Arc<TokenizerBundle>,
    spec: Option<ReasoningSpec>,
    ids: Vec<u32>,
    pub(crate) text: String,
}

impl IncrementalDecoder {
    pub(crate) fn new(tokenizer: Arc<TokenizerBundle>, spec: Option<ReasoningSpec>) -> Self {
        IncrementalDecoder { tokenizer, spec, ids: Vec::new(), text: String::new() }
    }

    pub(crate) fn push(&mut self, token_id: u32) -> Result<&str, String> {
        self.ids.push(token_id);
        let whole = decode_chat_text(&self.tokenizer, &self.ids, self.spec.as_ref())?;
        let held = hold_incomplete_utf8(&whole, false);
        // A SentencePiece piece can change the text before it (its
        // leading space joins the previous piece), so the decode of the
        // prefix is not always an extension of what was emitted. Keep
        // the emitted text until the decode extends it again, as the
        // chat route does with its sent prefix.
        if held.starts_with(&self.text) {
            self.text = held.to_owned();
        }
        Ok(&self.text)
    }

    pub(crate) fn finish(&mut self) -> Result<&str, String> {
        self.text = decode_chat_text(&self.tokenizer, &self.ids, self.spec.as_ref())?;
        Ok(&self.text)
    }
}

// ---------- the language model over the engine scheduler ----------

#[derive(Clone, Debug)]
pub enum LlmPiece {
    Text(String),
    FunctionCall { call_id: String, name: String, arguments: String },
    /// `dropped`: items of the submitted history that did not fit the context.
    Usage { input: usize, cached: usize, output: usize, dropped: std::ops::Range<usize> },
    Finished(String),
    Failed(String),
}

pub struct EngineLlm {
    state: Arc<AppState>,
    sink_sender: tokio_mpsc::Sender<(JobId, LlmPiece)>,
    config: Arc<std::sync::Mutex<SessionConfig>>,
    salt: u64,
    caller: Option<Caller>,
    next_request: std::sync::atomic::AtomicU64,
    shared: Arc<LlmShared>,
}

impl EngineLlm {
    pub fn with_config(
        state: Arc<AppState>,
        sink_sender: tokio_mpsc::Sender<(JobId, LlmPiece)>,
        salt: u64,
        caller: Option<Caller>,
        config: SessionConfig,
        shared: Arc<LlmShared>,
    ) -> Self {
        EngineLlm {
            state,
            sink_sender,
            config: Arc::new(std::sync::Mutex::new(config)),
            salt,
            caller,
            next_request: std::sync::atomic::AtomicU64::new(1),
            shared,
        }
    }

    pub fn config_handle(&self) -> Arc<std::sync::Mutex<SessionConfig>> {
        self.config.clone()
    }

    fn submit(
        &self,
        job: JobId,
        history: &[ConversationItem],
        overrides: Option<&ResponseOverrides>,
        spec: bool,
        client_salt: Option<String>,
        cancel: &CancelToken,
    ) -> Result<(), String> {
        let cfg = security::lock(&self.config).clone();
        let mut instructions = cfg.instructions.clone();
        if let Some(i) = overrides.and_then(|o| o.instructions.as_ref()) {
            if i.is_empty() {
                instructions = None;
            } else {
                instructions = Some(i.clone());
            }
        }
        let temperature = cfg.temperature;
        let max_output_tokens = overrides.and_then(|o| o.max_output_tokens).or(cfg.max_output_tokens);
        let tools = overrides.and_then(|o| o.tools.clone()).unwrap_or_else(|| cfg.tools.clone());
        let tool_choice = overrides.and_then(|o| o.tool_choice.clone()).or_else(|| cfg.tool_choice.clone());
        let messages = history_messages(history, instructions.as_deref());
        if messages.is_empty() {
            return Err("the conversation has no text to answer yet".into());
        }
        let body = tools_value(&tools, tool_choice.as_ref());
        let spec_tools = tool_spec_for(&self.state, &body)?;
        let tools_json = if spec_tools.disabled || tools.is_empty() {
            None
        } else {
            body.get("tools").cloned()
        };
        // Constraint for tool_choice required / named, like chat completions.
        let mut constraint: Option<llguidance::Matcher> = None;
        let mut constraint_body = body.clone();
        if let Some(schema) = &spec_tools.forced_schema {
            constraint_body["response_format"] =
                json!({"type": "json_schema", "json_schema": {"name": "tool_call", "schema": schema}});
        }
        if spec_tools.forced_schema.is_some() || spec_tools.native_grammar().is_some() {
            let grammar = match spec_tools.native_grammar() {
                Some(g) => Ok(Some(g)),
                None => request_grammar(&constraint_body),
            };
            constraint = match grammar {
                Ok(Some(g)) => Some(crate::structured::matcher(&self.state.grammar_factory, g)?),
                Ok(None) => None,
                Err(e) => return Err(e),
            };
        }
        // The prompt has to leave room for the answer (`retention_ratio` makes the kept part smaller once it is cut).
        let requested_max = max_output_tokens.unwrap_or(1024);
        let reserve = requested_max.min(1024);
        let budget = self.state.max_context.saturating_sub(reserve);
        let disabled = cfg.truncation_ratio.is_some_and(|r| r.is_nan());
        let ratio: f64 = cfg.truncation_ratio.unwrap_or(1.0).clamp(0.0, 1.0);
        let target = (((budget as f64) * ratio).floor() as usize).max(1);
        let render = |msgs: &[Value]| -> Result<(String, Vec<i64>), String> {
            let rendered = render_messages(&self.state, Value::Array(msgs.to_vec()), tools_json.clone(), None)
                .map_err(|e| format!("chat template failed: {e}"))?;
            let ids: Vec<i64> = self.state.tokenizer.encode(&rendered)?.into_iter().map(i64::from).collect();
            Ok((rendered, ids))
        };
        let (mut rendered, mut prompt_ids) = render(&messages)?;
        if prompt_ids.is_empty() {
            return Err("the conversation renders to an empty prompt".into());
        }
        // Items of the submitted history that were cut; the usage piece reports them, so that the stored history matches.
        let mut dropped_items = 0..0;
        if prompt_ids.len() > budget {
            if disabled {
                return Err(format!(
                    "prompt of {} tokens exceeds the context of {} with truncation disabled; shorten the prompt or enable truncation",
                    prompt_ids.len(),
                    self.state.max_context
                ));
            }
            let cost = |m: &Value| -> usize {
                let text = match m.get("content").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                    Some(t) => t.to_string(),
                    None => m.to_string(),
                };
                self.state.tokenizer.encode(&text).map_or(1, |ids| ids.len().max(1))
            };
            let mut work = messages.clone();
            dropped_items = drop_exchanges(
                &mut work,
                &message_item_spans(history),
                instructions.as_deref().is_some_and(|t| !t.is_empty()),
                prompt_ids.len(),
                target,
                &cost,
                &mut |rest| {
                    (rendered, prompt_ids) = render(rest)?;
                    Ok(prompt_ids.len())
                },
            )?;
        }
        if prompt_ids.len() >= self.state.max_context {
            return Err(format!(
                "prompt of {} tokens exceeds the context of {} even after dropping old messages; shorten the prompt",
                prompt_ids.len(),
                self.state.max_context
            ));
        }
        let mut max_tokens = max_output_tokens.unwrap_or(1024);
        if spec_tools.forces_call() && max_output_tokens.is_none() {
            max_tokens = max_tokens.min(FORCED_CALL_DEFAULT_MAX_TOKENS);
        }
        max_tokens = max_tokens.min(self.state.max_context.saturating_sub(prompt_ids.len()).max(1));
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
        // Admission per answer: every answer (including a released guess,
        // charged at release) passes the limiter. A refusal is an error
        // event and the session goes on. Guesses are admitted at release
        // time by the actor, not here.
        if !spec {
            if let Some(caller) = &self.caller {
                if let Some(limiter) = &caller.limiter {
                    match limiter.admit() {
                        Ok(()) => {
                            limiter.accepted.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(wait) => {
                            return Err(format!(
                                "rate limit reached for this API key; retry after {} seconds",
                                wait.as_secs().max(1)
                            ));
                        }
                    }
                }
            }
        }
        let request_id = format!("realtime_{}_{}", now_ms(), self.next_request.fetch_add(1, Ordering::Relaxed));
        let prompt_len = prompt_ids.len();
        let salt = client_salt
            .clone()
            .map(|s| cache_salt_of(&json!({"cache_salt": s})))
            .unwrap_or(self.salt);
        // A guess runs without a caller; its cell is filled at release so
        // the tokens after the release charge like any other request.
        let guess = if spec { Some(self.shared.register(job, prompt_len)) } else { None };
        let caller_override = if spec { Some(None) } else { Some(self.caller.clone()) };
        let mut rx = match submit_request(
            &self.state,
            &request_id,
            prompt_ids,
            max_tokens,
            sampling,
            constraint,
            ImageOverrides::default(),
            salt,
            None,
            caller_override,
            !spec,
        ) {
            Ok(rx) => rx,
            Err(resp) => {
                let status = resp.status();
                let message = match status.as_u16() {
                    400 => "prompt exceeds the context or is invalid",
                    429 => "the request queue is full (--max-queue); retry later",
                    503 => "model scheduler is unavailable",
                    _ => "model scheduler refused the request",
                };
                return Err(message.to_string());
            }
        };
        if !spec {
            self.state.metrics.requests.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(record) = guess {
            // Shared with the receiver: attaching the caller at release is enough for later tokens to charge.
            rx.caller = record.caller_cell.clone();
            rx.generated = record.generated.clone();
        }
        let splitter = ReplySplitter::new(&self.state, &rendered, &spec_tools);
        let reasoning = splitter.reasoning.clone();
        let tokenizer = self.state.tokenizer.clone();
        let sender = self.sink_sender.clone();
        let prefix = format!("{request_id}_");
        let cancel_token = cancel.clone();
        tokio::spawn(async move {
            let mut decoder = IncrementalDecoder::new(tokenizer, Some(reasoning));
            let mut splitter = splitter;
            let mut cached = 0usize;
            let mut ended = false;
            let mut finish_reason = "stop".to_string();
            let cancelled = Arc::new(tokio::sync::Notify::new());
            let wake = cancelled.clone();
            cancel_token.register_waiter(Arc::new(move || wake.notify_one()));
            loop {
                let next = tokio::select! {
                    biased;
                    _ = cancelled.notified() => None,
                    msg = rx.recv() => msg,
                };
                let Some(message) = next else { break };
                match message {
                    Ok(event) => {
                        cached = cached.max(event.cached_prompt_tokens);
                        let token_id = event.token_id as u32;
                        let done = event.finished || event.request_finished;
                        if done {
                            finish_reason = event.finish_reason.unwrap_or("stop").to_string();
                        }
                        let full = match decoder.push(token_id) {
                            Ok(text) => text.to_owned(),
                            Err(e) => {
                                let _ = sender.send((job, LlmPiece::Failed(e))).await;
                                ended = true;
                                break;
                            }
                        };
                        let full = if done {
                            match decoder.finish() {
                                Ok(text) => text.to_owned(),
                                Err(e) => {
                                    let _ = sender.send((job, LlmPiece::Failed(e))).await;
                                    ended = true;
                                    break;
                                }
                            }
                        } else {
                            full
                        };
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
            if !ended {
                if let Ok(full) = decoder.finish() {
                    let full = full.to_owned();
                    if let Ok((text, calls)) = splitter.feed(&full, true, &prefix) {
                        if !text.is_empty() {
                            let _ = sender.send((job, LlmPiece::Text(text))).await;
                        }
                        for (call_id, name, arguments) in calls {
                            let _ = sender.send((job, LlmPiece::FunctionCall { call_id, name, arguments })).await;
                        }
                    }
                }
            }
            // The charge record stays until the release or throw decision:
            // generation can end before the confirmed transcript arrives.
            let _ = sender
                .send((
                    job,
                    LlmPiece::Usage { input: prompt_len, cached, output: rx.generated_count(), dropped: dropped_items },
                ))
                .await;
            if !ended {
                let _ = sender.send((job, LlmPiece::Finished(finish_reason))).await;
            }
        });
        Ok(())
    }
}


impl LanguageModel for EngineLlm {
    fn start(&mut self, job: JobId, history: &[ConversationItem], overrides: Option<&ResponseOverrides>, cancel: &CancelToken) -> fllm_audio::Result<()> {
        let spec = history.last().is_some_and(|item| item.id.as_deref() == Some("speculative"));
        let client_salt = overrides.and_then(|o| o.cache_salt.clone()).or_else(|| security::lock(&self.config).cache_salt.clone());
        self.submit(job, history, overrides, spec, client_salt, cancel).map_err(fllm_audio::Error)
    }
}

// ---------- STT/TTS adapters over the per-server registry ----------


/// The session sink handed to a worker for one job. The worker may keep it on a thread of its own; when the last copy
/// is dropped before the job reported its end (the thread died), the job ends with an error instead of hanging.
struct JobSink {
    inner: Arc<dyn WorkerSink>,
    job: JobId,
    recogniser: bool,
    reported: AtomicBool,
}

impl JobSink {
    fn new(inner: Arc<dyn WorkerSink>, job: JobId, recogniser: bool) -> Arc<Self> {
        Arc::new(JobSink { inner, job, recogniser, reported: AtomicBool::new(false) })
    }

    /// Ends the job with an error, unless it has already ended.
    fn fail(&self, message: &str) {
        if self.reported.swap(true, Ordering::SeqCst) {
            return;
        }
        if self.recogniser {
            self.inner.stt_failed(self.job, message);
        } else {
            self.inner.tts_failed(self.job, message);
        }
    }
}

impl Drop for JobSink {
    fn drop(&mut self) {
        self.fail(if self.recogniser { "speech recogniser ended without a result" } else { "voice ended without a result" });
    }
}

impl WorkerSink for JobSink {
    fn stt_delta(&self, job: JobId, text: &str) {
        self.inner.stt_delta(job, text);
    }
    fn stt_finished(&self, job: JobId) {
        self.reported.store(true, Ordering::SeqCst);
        self.inner.stt_finished(job);
    }
    fn stt_failed(&self, job: JobId, message: &str) {
        self.reported.store(true, Ordering::SeqCst);
        self.inner.stt_failed(job, message);
    }
    fn tts_audio(&self, job: JobId, samples_24k: &[f32]) {
        self.inner.tts_audio(job, samples_24k);
    }
    fn tts_finished(&self, job: JobId) {
        self.reported.store(true, Ordering::SeqCst);
        self.inner.tts_finished(job);
    }
    fn tts_failed(&self, job: JobId, message: &str) {
        self.reported.store(true, Ordering::SeqCst);
        self.inner.tts_failed(job, message);
    }
}

pub struct RegistryStt {
    voice: Arc<std::sync::Mutex<VoiceRegistry>>,
    cfg_handle: Arc<std::sync::Mutex<SessionConfig>>,
    sink: Arc<dyn WorkerSink>,
}

impl RegistryStt {
    pub fn new(state: &AppState, cfg_handle: Arc<std::sync::Mutex<SessionConfig>>, sink: Arc<dyn WorkerSink>) -> Self {
        RegistryStt { voice: state.realtime_voice.clone(), cfg_handle, sink }
    }
}

impl SpeechToText for RegistryStt {
    fn start(&mut self, job: JobId, samples_16k: &[f32], cancel: &CancelToken) -> fllm_audio::Result<()> {
        let factory = {
            let guard = security::lock(&self.voice);
            guard.asr.as_ref().map(|v| v.factory.clone())
        };
        match factory {
            Some(factory) => {
                let cfg = security::lock(&self.cfg_handle).clone();
                let sink = JobSink::new(self.sink.clone(), job, true);
                if let Err(message) = factory(&cfg, sink.clone()).start_stt(job, samples_16k, cancel) {
                    sink.fail(&message);
                }
                Ok(())
            }
            None => Err(fllm_audio::Error(
                "no speech recogniser is configured on this server; sound does not work on this route yet, text input still works: set output_modalities to [\"text\"] and use conversation.item.create"
                    .into(),
            )),
        }
    }
}

pub struct RegistryTts {
    voice: Arc<std::sync::Mutex<VoiceRegistry>>,
    cfg_handle: Arc<std::sync::Mutex<SessionConfig>>,
    sink: Arc<dyn WorkerSink>,
}

impl RegistryTts {
    pub fn new(state: &AppState, cfg_handle: Arc<std::sync::Mutex<SessionConfig>>, sink: Arc<dyn WorkerSink>) -> Self {
        RegistryTts { voice: state.realtime_voice.clone(), cfg_handle, sink }
    }
}

impl TextToSpeech for RegistryTts {
    fn start(&mut self, job: JobId, text: &str, cancel: &CancelToken) -> fllm_audio::Result<()> {
        let factory = {
            let guard = security::lock(&self.voice);
            guard.tts.as_ref().map(|v| v.factory.clone())
        };
        match factory {
            Some(factory) => {
                let cfg = security::lock(&self.cfg_handle).clone();
                let sink = JobSink::new(self.sink.clone(), job, false);
                if let Err(message) = factory(&cfg, sink.clone()).start_tts(job, text, cancel) {
                    sink.fail(&message);
                }
                Ok(())
            }
            None => Err(fllm_audio::Error(
                "no voice is configured on this server; sound does not work on this route yet, request output_modalities [\"text\"] for answers without sound"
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
    AudioAppend(String),
}

impl Inbound {
    /// Messages that only end what the client hears now, so they need not wait for sound sent before them.
    fn stops_the_answer(&self) -> bool {
        let Inbound::Client(value) = self else { return false };
        matches!(value.get("type").and_then(Value::as_str), Some("response.cancel" | "output_audio_buffer.clear"))
    }
}

struct ActorSink {
    tx: tokio_mpsc::UnboundedSender<Inbound>,
}

impl WorkerSink for ActorSink {
    fn stt_delta(&self, job: JobId, text: &str) {
        let _ = self.tx.send(Inbound::SttDelta(job, text.to_string()));
    }
    fn stt_finished(&self, job: JobId) {
        let _ = self.tx.send(Inbound::SttFinished(job));
    }
    fn stt_failed(&self, job: JobId, message: &str) {
        let _ = self.tx.send(Inbound::SttFailed(job, message.to_string()));
    }
    fn tts_audio(&self, job: JobId, samples_24k: &[f32]) {
        let _ = self.tx.send(Inbound::TtsAudio(job, samples_24k.to_vec()));
    }
    fn tts_finished(&self, job: JobId) {
        let _ = self.tx.send(Inbound::TtsFinished(job));
    }
    fn tts_failed(&self, job: JobId, message: &str) {
        let _ = self.tx.send(Inbound::TtsFailed(job, message.to_string()));
    }
}

type Session = RealtimeSession<RegistryStt, EngineLlm, RegistryTts>;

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

struct Actor {
    session: Option<Session>,
    out: Arc<OutboundQueue>,
    state: Arc<RealtimeState>,
    app: Arc<AppState>,
    shared: Arc<LlmShared>,
    llm_config: Arc<std::sync::Mutex<SessionConfig>>,
    clock: TurnClock,
    last_interrupts: u64,
    last_turns: u64,
    last_spec_started: u64,
    last_spec_released: u64,
    done: bool,
    closed: bool,
    /// Decoded samples of an append and how many of them the session has;
    /// they go there in slices on a blocking thread (see run_append_slice).
    append: Option<(Vec<f32>, usize)>,
}

impl Actor {
    fn session_ref(&self) -> &Session {
        self.session.as_ref().expect("session present outside its blocking slice")
    }

    fn session_mut(&mut self) -> &mut Session {
        self.session.as_mut().expect("session present outside its blocking slice")
    }

    /// Pushes one slice (100 ms at the input rate) of a pending append
    /// through the session on a blocking thread.
    async fn run_append_slice(&mut self) {
        let Some((samples, at)) = self.append.take() else { return };
        let rate = self.session_ref().config().input_audio_format.unwrap_or(fllm_audio::realtime::AudioFormat::Pcm).sample_rate() as usize;
        let end = (at + (rate / 10).max(1)).min(samples.len());
        let slice = samples[at..end].to_vec();
        if end < samples.len() {
            self.append = Some((samples, end));
        }
        let slice_started = Instant::now();
        let Some(mut session) = self.session.take() else { return };
        let joined = tokio::task::spawn_blocking(move || {
            let events = session.push_client_audio(&slice);
            let thrown = session.thrown_guess_job.take();
            (session, events, thrown)
        })
        .await;
        match joined {
            Ok((returned, events, thrown)) => {
                self.session = Some(returned);
                self.state.observe_poll(true, slice_started.elapsed());
                if let Some(thrown) = thrown {
                    self.shared.forget(thrown);
                }
                self.emit_observed(events).await;
            }
            Err(_) => {
                // The blocking task panicked; the session is lost with it.
                self.closed = true;
            }
        }
    }

    async fn emit_observed(&mut self, events: Vec<ServerEvent>) {
        for event in events {
            self.observe(&event);
            let value = event.to_json("evt");
            // On interruption, purge queued-but-unsent audio of the
            // interrupted response before the cleared event goes out, and
            // make the session's played/heard accounting match what was
            // really sent.
            if event.kind == "output_audio_buffer.cleared" {
                if let Some(rid) = value.get("response_id").and_then(|v| v.as_str()) {
                    let dropped = self.out.purge_audio(rid);
                    if dropped > 0 {
                        self.session_mut().note_audio_purged(rid, dropped);
                    }
                }
            }
            if event.kind == "response.output_audio.delta" {
                let rid = value.get("response_id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let format = self.session_ref().out_format();
                let samples = audio_delta_samples(&value, format);
                self.out.push(value, Some((rid, samples)));
            } else {
                self.out.push(value, None);
            }
            if self.out.closed.load(Ordering::SeqCst) {
                self.closed = true;
                return;
            }
        }
        self.sync_stats();
    }

    fn sync_stats(&mut self) {
        let stats = self.session_ref().stats();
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
        if stats.speculative_started > self.last_spec_started {
            self.state.spec_started.fetch_add(stats.speculative_started - self.last_spec_started, Ordering::Relaxed);
            self.last_spec_started = stats.speculative_started;
        }
        if stats.speculative_released > self.last_spec_released {
            self.state.spec_released.fetch_add(stats.speculative_released - self.last_spec_released, Ordering::Relaxed);
            self.last_spec_released = stats.speculative_released;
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
    }

    fn refresh_llm_config(&self) {
        *security::lock(&self.llm_config) = self.session_ref().config().clone();
    }

    fn error_event(&self, code: &str, message: &str) -> ServerEvent {
        self.error_event_for(code, message, "")
    }

    fn error_event_for(&self, code: &str, message: &str, caused_by: &str) -> ServerEvent {
        ServerEvent {
            kind: "error",
            fields: vec![(
                "error".to_string(),
                json!({"type": "invalid_request_error", "code": code, "message": message, "param": null, "event_id": caused_by}),
            )],
            event_id: String::new(),
        }
    }

    async fn handle(&mut self, msg: Inbound) {
        let poll_started = Instant::now();
        let is_audio = matches!(msg, Inbound::AudioAppend(_));
        self.handle_inner(msg).await;
        self.state.observe_poll(is_audio, poll_started.elapsed());
    }

    async fn handle_inner(&mut self, msg: Inbound) {
        match msg {
            Inbound::Client(value) => {
                let caused_by = value.get("event_id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let text = value.to_string();
                match parse_client_event(&text) {
                    Ok(event) => {
                        let is_update = matches!(event, ClientEvent::SessionUpdate { .. });
                        let is_create = matches!(event, ClientEvent::ResponseCreate { .. });
                        if is_create && self.app.draining.load(Ordering::Relaxed) {
                            let ev = self.error_event_for("server_draining", "the server is draining: it accepts no new responses", &caused_by);
                            self.emit_observed(vec![ev]).await;
                            return;
                        }
                        self.session_mut().current_client_event_id = caused_by.clone();
                        let events = self.session_mut().handle_client_event(event);
                        self.session_mut().current_client_event_id.clear();
                        if is_update {
                            self.refresh_llm_config();
                        }
                        self.emit_observed(events).await;
                    }
                    Err(e) => {
                        let ev = self.error_event_for("invalid_request", &e.0, &caused_by);
                        self.emit_observed(vec![ev]).await;
                    }
                }
            }
            Inbound::Invalid(message) => {
                let ev = self.error_event("invalid_request", &message);
                self.emit_observed(vec![ev]).await;
            }
            Inbound::AudioAppend(audio) => {
                // Base64 decode on a blocking thread; the decoded samples
                // are pushed to the session in slices by the loop (each
                // slice on a blocking thread), so resampling and voice
                // detection never block the actor for a whole append and
                // a cancel is never stuck behind one.
                let session_cfg = self.session_ref().config().clone();
                let decoded = tokio::task::spawn_blocking(move || {
                    let fmt = session_cfg.input_audio_format.unwrap_or(fllm_audio::realtime::AudioFormat::Pcm);
                    fmt.decode_b64(&audio).map_err(|e| e.0)
                })
                .await;
                match decoded {
                    Ok(Ok(samples)) => {
                        if !samples.is_empty() {
                            self.append = Some((samples, 0));
                        }
                    }
                    Ok(Err(message)) => {
                        let ev = self.error_event("invalid_audio", &message);
                        self.emit_observed(vec![ev]).await;
                    }
                    Err(_) => {}
                }
            }
            Inbound::Llm(job, piece) => match piece {
                LlmPiece::Text(text) => {
                    let events = self.session_mut().deliver_llm_chunk(job, LlmChunk::Text(text));
                    self.emit_observed(events).await;
                }
                LlmPiece::FunctionCall { call_id, name, arguments } => {
                    let events = self.session_mut().deliver_llm_chunk(job, LlmChunk::FunctionCall { call_id, name, arguments });
                    self.emit_observed(events).await;
                }
                LlmPiece::Usage { input, cached, output, dropped } => {
                    self.session_mut().set_usage(job, input, cached, output);
                    self.session_mut().note_truncation(job, dropped);
                }
                LlmPiece::Finished(reason) => {
                    let events = self.session_mut().deliver_finished_len(job, &reason);
                    self.emit_observed(events).await;
                }
                LlmPiece::Failed(message) => {
                    let events = self.session_mut().deliver_failed(job, &message);
                    self.emit_observed(events).await;
                }
            },
            Inbound::SttDelta(job, text) => {
                let events = self.session_mut().deliver_stt_delta(job, &text);
                self.emit_observed(events).await;
            }
            Inbound::SttFailed(job, message) => {
                let events = self.session_mut().deliver_failed(job, &message);
                if let Some(thrown) = self.session_mut().thrown_guess_job.take() {
                    self.shared.forget(thrown);
                }
                self.emit_observed(events).await;
            }
            Inbound::SttFinished(job) => {
                self.refresh_llm_config();
                // A released guess is admitted and charged like any request. When the key has no budget left, the guess
                // is dropped and the turn takes the ordinary way, which reports the refusal.
                if let Some(guess) = self.session_ref().guess_released_by(job) {
                    if self.shared.charge_release(&self.app, guess).is_err() {
                        self.session_mut().drop_guess();
                    }
                }
                let events = self.session_mut().deliver_finished(job);
                if let Some(thrown) = self.session_mut().thrown_guess_job.take() {
                    self.shared.forget(thrown);
                }
                self.emit_observed(events).await;
            }
            Inbound::TtsAudio(job, samples) => {
                let events = self.session_mut().deliver_tts_audio(job, &samples);
                self.emit_observed(events).await;
            }
            Inbound::TtsFinished(job) => {
                let events = self.session_mut().deliver_finished(job);
                self.emit_observed(events).await;
            }
            Inbound::TtsFailed(job, message) => {
                let events = self.session_mut().deliver_failed(job, &message);
                self.emit_observed(events).await;
            }
        }
    }
}

// ---------- shared guess-release state ----------

pub struct JobCharge {
    prompt_len: usize,
    /// Tokens the job has produced; shared with its `GenerationRx`.
    generated: Arc<std::sync::atomic::AtomicUsize>,
    /// Caller slot of the running job: a release attaches the session
    /// caller here, so tokens generated after the release charge as for
    /// any request.
    caller_cell: Arc<std::sync::Mutex<Option<Caller>>>,
}

pub struct LlmShared {
    caller: Option<Caller>,
    charges: std::sync::Mutex<HashMap<JobId, Arc<JobCharge>>>,
}

impl LlmShared {
    fn new(caller: Option<Caller>) -> Self {
        LlmShared { caller, charges: std::sync::Mutex::new(HashMap::new()) }
    }

    /// Notes a guess whose tokens nobody pays for yet.
    fn register(&self, job: JobId, prompt_len: usize) -> Arc<JobCharge> {
        let record = Arc::new(JobCharge { prompt_len, generated: Arc::default(), caller_cell: Arc::default() });
        security::lock(&self.charges).insert(job, record.clone());
        record
    }

    /// Charges the one released job: admission first (a refusal charges
    /// nothing and is reported), then prompt and generated-so-far. The
    /// caller is attached to the job's cell before this returns, so the
    /// rest of its tokens charge through `GenerationRx`.
    fn charge_release(&self, state: &AppState, job: JobId) -> Result<(), String> {
        let Some(caller) = &self.caller else { return Ok(()) };
        let rec = match security::lock(&self.charges).remove(&job) {
            Some(rec) => rec,
            None => return Ok(()),
        };
        if let Some(limiter) = &caller.limiter {
            if let Err(wait) = limiter.admit() {
                // The record goes back; it is forgotten when the guess is dropped.
                security::lock(&self.charges).insert(job, rec);
                return Err(format!(
                    "rate limit reached for this API key; retry after {} seconds",
                    wait.as_secs().max(1)
                ));
            }
            limiter.accepted.fetch_add(1, Ordering::Relaxed);
        }
        let generated = {
            let mut cell = security::lock(&rec.caller_cell);
            *cell = Some(caller.clone());
            rec.generated.load(Ordering::Relaxed)
        };
        caller.stats.prompt_tokens.fetch_add(rec.prompt_len as u64, Ordering::Relaxed);
        if let Some(limiter) = &caller.limiter {
            limiter.charge_tokens(rec.prompt_len);
        }
        state.metrics.observability.prompt_tokens(rec.prompt_len);
        state.metrics.requests.fetch_add(1, Ordering::Relaxed);
        if generated > 0 {
            caller.stats.completion_tokens.fetch_add(generated as u64, Ordering::Relaxed);
            if let Some(limiter) = &caller.limiter {
                limiter.charge_tokens(generated);
            }
        }
        Ok(())
    }

    /// Drops the record of a guess that ended (thrown away or finished):
    /// it will never be charged, and the maps do not grow.
    fn forget(&self, job: JobId) {
        security::lock(&self.charges).remove(&job);
    }

}

// ---------- HTTP entry ----------


/// `GET /v1/realtime`: the WebSocket upgrade. Authentication runs in the
/// HTTP layer, including the browser subprotocol form for this route only.
/// The session slot is taken before the upgrade and held by the guard for
/// the whole session, so a failed upgrade cannot leak it.
pub async fn connect(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
    Query(query): Query<HashMap<String, String>>,
    peer: Option<axum::Extension<crate::server::http::ClientAddr>>,
) -> Response {
    if state.draining.load(Ordering::Relaxed) || state.realtime_state.is_shutting_down() {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "the server is draining: it accepts no new realtime sessions",
        );
    }
    // Same origin rule as the other routes (http.rs): the page of this
    // very server is allowed when the server is addressed by localhost
    // or an IP address (a DNS-rebinding name is not); any other origin
    // must be listed in --cors-origins, like every other route.
    if let Some(origin) = headers.get(axum::http::header::ORIGIN).and_then(|v| v.to_str().ok()) {
        let host = headers.get(axum::http::header::HOST).and_then(|v| v.to_str().ok()).unwrap_or("");
        let same_origin = origin
            .split_once("://")
            .is_some_and(|(_, authority)| authority.eq_ignore_ascii_case(host));
        let host_name = match host.strip_prefix('[') {
            Some(rest) => rest.split(']').next().unwrap_or_default(),
            None => host.rsplit_once(':').map_or(host, |(name, _)| name),
        };
        let local_name = host_name.eq_ignore_ascii_case("localhost") || host_name.parse::<std::net::IpAddr>().is_ok();
        let loopback = peer.as_ref().is_some_and(|axum::Extension(crate::server::http::ClientAddr(addr))| addr.ip().to_canonical().is_loopback());
        let allowed = (same_origin && local_name && (loopback || peer.is_none()))
            || state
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
    if let Some(model) = query.get("model") {
        if !state.knows_model(model) {
            return api_error(
                StatusCode::BAD_REQUEST,
                &format!("model {model:?} is not served by this server (served model: {})", state.model_name),
            );
        }
    }
    let Some(guard) = state.realtime_state.try_enter() else {
        state.realtime_state.rejected_total.fetch_add(1, Ordering::Relaxed);
        return api_error(
            StatusCode::TOO_MANY_REQUESTS,
            "too many realtime sessions are already open; try again when one closes",
        );
    };
    let idle = state.realtime.idle_timeout;
    let write_timeout = state.realtime.write_timeout;
    let caller = security::current_caller();
    let mut ws = ws.max_message_size(MAX_CLIENT_MESSAGE).max_frame_size(MAX_CLIENT_MESSAGE);
    // Answer with the realtime subprotocol only when the client offered
    // it (a browser refuses the connection otherwise). The key form
    // (`openai-insecure-api-key.<key>`) counts as offering it.
    let offered: Vec<String> = ws.requested_protocols().filter_map(|p| p.to_str().ok().map(str::to_string)).collect();
    if offered.iter().any(|p| p == "realtime" || p.starts_with("openai-insecure-api-key.")) {
        ws.set_selected_protocol(axum::http::HeaderValue::from_static("realtime"));
    }
    ws.on_upgrade(move |socket| async move {
        run_session(socket, state, guard, caller, idle, write_timeout).await;
    })
    .into_response()
}

// ---------- the socket loop ----------

/// One message on its way to the client; output audio carries its response and its samples at the wire rate.
struct Outgoing {
    value: Value,
    audio: Option<(String, usize)>,
}

/// The session-owned outbound queue: the actor pushes without ever
/// waiting for the socket; the writer task drains it. Removal of queued
/// audio on interruption happens here, before the writer sees it.
struct OutboundQueue {
    queue: std::sync::Mutex<std::collections::VecDeque<Outgoing>>,
    /// Output audio samples queued and being sent.
    audio_samples: std::sync::atomic::AtomicUsize,
    notify: tokio::sync::Notify,
    closed: AtomicBool,
    /// (code, reason) for the Close frame the writer sends at the end.
    close_reason: std::sync::Mutex<Option<(u16, String)>>,
}

impl OutboundQueue {
    fn new() -> Self {
        OutboundQueue {
            queue: std::sync::Mutex::new(std::collections::VecDeque::new()),
            audio_samples: std::sync::atomic::AtomicUsize::new(0),
            notify: tokio::sync::Notify::new(),
            closed: AtomicBool::new(false),
            close_reason: std::sync::Mutex::new(None),
        }
    }

    fn push(&self, value: Value, audio: Option<(String, usize)>) {
        if let Some((_, samples)) = &audio {
            self.audio_samples.fetch_add(*samples, Ordering::SeqCst);
        }
        security::lock(&self.queue).push_back(Outgoing { value, audio });
        self.notify.notify_one();
    }

    fn pop(&self) -> Option<Outgoing> {
        security::lock(&self.queue).pop_front()
    }

    /// Called by the writer when a message has left (or never will).
    fn sent(&self, message: &Outgoing) {
        if let Some((_, samples)) = &message.audio {
            self.audio_samples.fetch_sub(*samples, Ordering::SeqCst);
        }
    }

    /// True when queued audio is within budget.
    fn audio_within_budget(&self) -> bool {
        self.audio_samples.load(Ordering::SeqCst) <= OUTBOUND_AUDIO_BUDGET
    }

    /// Drops queued output audio deltas of `response_id` (not yet sent by
    /// the writer) and returns how many samples were dropped.
    fn purge_audio(&self, response_id: &str) -> usize {
        let mut dropped = 0usize;
        security::lock(&self.queue).retain(|message| match &message.audio {
            Some((id, samples)) if id == response_id => {
                dropped += samples;
                false
            }
            _ => true,
        });
        self.audio_samples.fetch_sub(dropped, Ordering::SeqCst);
        dropped
    }

    fn close(&self) {
        self.close_with(1000, "session ended");
    }

    fn close_with(&self, code: u16, reason: &str) {
        {
            let mut slot = security::lock(&self.close_reason);
            if slot.is_none() {
                *slot = Some((code, reason.to_string()));
            }
        }
        self.closed.store(true, Ordering::SeqCst);
        // `notify_one` leaves a permit when the writer is just about to wait; `notify_waiters` would be lost then.
        self.notify.notify_one();
    }

    fn close_frame(&self) -> Option<(u16, String)> {
        security::lock(&self.close_reason).clone()
    }
}

/// Samples of an output audio delta at the wire rate: PCM16 has two bytes per sample, G.711 one.
pub(crate) fn audio_delta_samples(value: &Value, format: fllm_audio::realtime::AudioFormat) -> usize {
    let delta = value.get("delta").and_then(Value::as_str).unwrap_or("");
    let padding = delta.bytes().rev().take_while(|b| *b == b'=').count();
    let bytes = (delta.len() * 3 / 4).saturating_sub(padding);
    match format {
        fllm_audio::realtime::AudioFormat::Pcm => bytes / 2,
        _ => bytes,
    }
}

struct WriterShared {
    dead: AtomicBool,
    reader_done: AtomicBool,
    /// Set when a client message exceeds the size limit.
    too_large: AtomicBool,
}

async fn run_session(
    socket: WebSocket,
    state: Arc<AppState>,
    guard: SessionGuard,
    caller: Option<Caller>,
    idle_timeout: Duration,
    write_timeout: Duration,
) {
    let _guard = guard;
    let (mut write_half, mut read_half) = socket.split();
    // Session-owned outbound queue: the actor never waits for the socket.
    let outbound = Arc::new(OutboundQueue::new());
    // Client messages have their own queue and are handled first; worker
    // pieces arrive on the bounded worker queue (backpressure through the
    // forwarder, never through the actor).
    let (client_tx, mut client_rx) = tokio_mpsc::channel::<(Inbound, tokio::sync::OwnedSemaphorePermit)>(INBOUND_CAPACITY);
    // Bytes of client messages that may wait; beyond them the socket is not read (one message always fits).
    let waiting_bytes = Arc::new(tokio::sync::Semaphore::new(2 * MAX_CLIENT_MESSAGE));
    let (worker_tx, mut worker_rx) = tokio_mpsc::channel::<Inbound>(WORKER_CAPACITY);
    let (sink_tx, mut sink_rx) = tokio_mpsc::unbounded_channel::<Inbound>();
    let shared_writer = Arc::new(WriterShared { dead: AtomicBool::new(false), reader_done: AtomicBool::new(false), too_large: AtomicBool::new(false) });
    let writer_shared = shared_writer.clone();
    let sink_forward_tx = worker_tx.clone();
    let sink_forwarder = tokio::spawn(async move {
        while let Some(item) = sink_rx.recv().await {
            if sink_forward_tx.send(item).await.is_err() {
                break;
            }
        }
    });
    let write_limit = if write_timeout.is_zero() { Duration::from_secs(10) } else { write_timeout };
    let writer_out = outbound.clone();
    let writer = tokio::spawn(async move {
        loop {
            let Some(message) = writer_out.pop() else {
                if writer_out.closed.load(Ordering::SeqCst) {
                    break;
                }
                writer_out.notify.notified().await;
                continue;
            };
            let result = tokio::time::timeout(write_limit, write_half.send(Message::Text(message.value.to_string().into()))).await;
            writer_out.sent(&message);
            if !matches!(result, Ok(Ok(()))) {
                break;
            }
        }
        writer_shared.dead.store(true, Ordering::SeqCst);
        let (code, reason) = writer_out.close_frame().unwrap_or((1000, "session ended".to_string()));
        let frame = axum::extract::ws::CloseFrame { code, reason: reason.into() };
        let _ = tokio::time::timeout(Duration::from_secs(1), write_half.send(Message::Close(Some(frame)))).await;
        // Closing the write half ends the TCP connection for the peer.
        let _ = write_half.close().await;
    });

    // Reader forwarder: socket reads never block the actor.
    let reader_tx = client_tx.clone();
    let reader_shared = shared_writer.clone();
    let reader = tokio::spawn(async move {
        while let Some(frame) = read_half.next().await {
            let (item, size) = match frame {
                Ok(Message::Text(text)) => {
                    let item = match serde_json::from_str::<Value>(&text) {
                        Ok(value) if value.get("type").and_then(Value::as_str) == Some("input_audio_buffer.append") => {
                            match value.get("audio").and_then(Value::as_str) {
                                Some(audio) => Inbound::AudioAppend(audio.to_string()),
                                None => Inbound::Client(value),
                            }
                        }
                        Ok(value) => Inbound::Client(value),
                        Err(e) => Inbound::Invalid(format!("invalid JSON message: {e}")),
                    };
                    (item, text.len())
                }
                Ok(Message::Binary(_)) => {
                    (Inbound::Invalid("binary messages are not part of the Realtime API; send JSON text messages".into()), 0)
                }
                // The WebSocket library answers pings itself.
                Ok(Message::Ping(_) | Message::Pong(_)) => continue,
                Ok(Message::Close(_)) => break,
                Err(error) => {
                    reader_shared.too_large.store(error.to_string().contains("too long"), Ordering::SeqCst);
                    break;
                }
            };
            let Ok(permit) = waiting_bytes.clone().acquire_many_owned(size as u32).await else { break };
            if reader_tx.send((item, permit)).await.is_err() {
                break;
            }
        }
        reader_shared.reader_done.store(true, Ordering::SeqCst);
    });

    let config0 = SessionConfig {
        model: Some(state.model_name.clone()),
        context_tokens: state.max_context,
        ..SessionConfig::default()
    };
    let llm_shared = Arc::new(LlmShared::new(caller.clone()));
    let sink = Arc::new(ActorSink { tx: sink_tx.clone() });
    let llm = EngineLlm::with_config(
        state.clone(),
        llm_sender(&sink_tx),
        0,
        caller.clone(),
        config0.clone(),
        llm_shared.clone(),
    );
    let cfg_handle = llm.config_handle();
    let sink_dyn: Arc<dyn WorkerSink> = sink.clone();
    let stt = RegistryStt::new(state.as_ref(), cfg_handle.clone(), sink_dyn.clone());
    let tts = RegistryTts::new(state.as_ref(), cfg_handle.clone(), sink_dyn);
    let session = RealtimeSession::new(stt, llm, tts, config0);
    let mut actor = Actor {
        session: Some(session),
        out: outbound.clone(),
        state: state.realtime_state.clone(),
        app: state.clone(),
        llm_config: cfg_handle.clone(),
        shared: llm_shared.clone(),
        clock: TurnClock::default(),
        last_interrupts: 0,
        last_turns: 0,
        last_spec_started: 0,
        last_spec_released: 0,
        done: false,
        closed: false,
        append: None,
    };
    actor.refresh_llm_config();
    let created = actor.session_mut().session_created();
    actor.emit_observed(created).await;
    *security::lock(&actor.llm_config) = actor.session_ref().config().clone();

    let mut last_activity = Instant::now();
    let mut end_reason: Option<(u16, String)> = None;
    let mut held: Option<(Inbound, tokio::sync::OwnedSemaphorePermit)> = None;
    loop {
        if actor.done || actor.closed || shared_writer.dead.load(Ordering::SeqCst) {
            break;
        }
        if state.realtime_state.is_shutting_down() {
            end_reason = Some((1001, "server is ending".to_string()));
            break;
        }
        if shared_writer.reader_done.load(Ordering::SeqCst) && actor.append.is_none() && held.is_none() && client_rx.is_empty() && worker_rx.is_empty() {
            if shared_writer.too_large.load(Ordering::SeqCst) {
                end_reason = Some((1009, "message too large".to_string()));
            }
            break;
        }
        if !idle_timeout.is_zero() && last_activity.elapsed() > idle_timeout {
            end_reason = Some((1001, "idle timeout".to_string()));
            break;
        }
        if actor.append.is_some() {
            // Sound first: a `commit` or an update sent behind an append is about all of it. Only stopping the answer
            // may overtake; anything else waits in `held` and nothing more is read until its turn comes.
            actor.run_append_slice().await;
            last_activity = Instant::now();
            if held.is_none() {
                held = client_rx.try_recv().ok();
            }
            if held.as_ref().is_some_and(|(message, _)| message.stops_the_answer()) {
                if let Some((message, _)) = held.take() {
                    actor.handle(message).await;
                }
            }
            if let Ok(message) = worker_rx.try_recv() {
                actor.handle(message).await;
            }
            continue;
        }
        if let Some((message, _)) = held.take() {
            actor.handle(message).await;
            continue;
        }
        tokio::select! {
            biased;
            msg = client_rx.recv() => {
                match msg {
                    Some((inbound, _size)) => {
                        last_activity = Instant::now();
                        actor.handle(inbound).await;
                    }
                    None => break,
                }
            }
            msg = worker_rx.recv() => {
                match msg {
                    Some(inbound) => {
                        last_activity = Instant::now();
                        // A voice faster than the socket: give the writer
                        // a moment to send before more sound is encoded.
                        if matches!(inbound, Inbound::TtsAudio(_, _)) && !actor.out.audio_within_budget() {
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                        actor.handle(inbound).await;
                    }
                    None => break,
                }
            }
            _ = tokio::time::sleep(Duration::from_millis(200)) => {}
        }
    }
    actor.session_mut().cancel_all_jobs();
    if shared_writer.dead.load(Ordering::SeqCst) && end_reason.is_none() {
        end_reason = Some((1013, "client too slow".to_string()));
    }
    match &end_reason {
        Some((code, reason)) => outbound.close_with(*code, reason),
        None => outbound.close(),
    }
    drop(sink_forwarder);
    drop(client_tx);
    drop(worker_tx);
    drop(actor);
    // Abort the reader: a silent client must not keep it (and with it
    // the TCP connection) alive after the session ended. The writer is
    // given a short grace to send its queued events and the Close frame,
    // then aborted if the client does not read.
    reader.abort();
    let _ = reader.await;
    let mut writer = writer;
    match tokio::time::timeout(Duration::from_secs(2), &mut writer).await {
        Ok(_) => {}
        Err(_) => {
            writer.abort();
            let _ = writer.await;
        }
    }
}

/// Bridges the worker-facing `LlmPiece` channel into the actor's `Inbound`.
fn llm_sender(in_tx: &tokio_mpsc::UnboundedSender<Inbound>) -> tokio_mpsc::Sender<(JobId, LlmPiece)> {
    let (tx, mut rx) = tokio_mpsc::channel::<(JobId, LlmPiece)>(INBOUND_CAPACITY);
    let forward = in_tx.clone();
    tokio::spawn(async move {
        while let Some((job, piece)) = rx.recv().await {
            if forward.send(Inbound::Llm(job, piece)).is_err() {
                break;
            }
        }
    });
    tx
}
