//! The server side: what the window asks an fLLM server over HTTP (`/v1/models`, `/v1/chat/completions` with a stream).
//!
//! The server key never rides in a shared client: a `reqwest` client sends its default
//! headers to every host, so a client built with the key in them would hand the server
//! key to GitHub, the Hub and every redirect target. The key is therefore attached per
//! request, by [`server_request`], and only when scheme, host and port of the request
//! URL equal the server address the key was saved for. Everything that is not the saved
//! server uses [`plain_client`], which cannot know the key by construction.

use std::sync::{Mutex, OnceLock};

/// The key the app sends to the server it was saved for, together with that server's
/// origin (`scheme://host:port`): the only origin the key may ever be sent to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerKey {
    /// `scheme://host:port` the key belongs to (no trailing slash, no path).
    pub origin: String,
    /// The key itself; never logged, never shown back in a field.
    pub key: String,
}

static SERVER_KEY_SLOT: OnceLock<Mutex<Option<ServerKey>>> = OnceLock::new();

fn key_slot() -> &'static Mutex<Option<ServerKey>> {
    SERVER_KEY_SLOT.get_or_init(|| Mutex::new(None))
}

/// Remember the saved key (called at start from `App::with`): replaces whatever was
/// remembered, so a changed connection takes effect at once. An empty key clears.
/// `FLLM_API_KEY` still wins over the saved pair wherever both exist.
pub fn remember_server_key(key: Option<ServerKey>) {
    let clean = key.filter(|pair| !pair.key.trim().is_empty() && !pair.origin.trim().is_empty());
    if let Ok(mut guard) = key_slot().lock() {
        *guard = clean;
    }
}

/// Replace the remembered key (the settings field saved a new one) together with the
/// server it belongs to. An empty key clears, effective for the very next request:
/// no restart, no stale value kept by a lock that could only be set once.
pub fn set_server_key(origin: &str, key: &str) {
    let key = key.trim();
    let pair = (!key.is_empty() && !origin.trim().is_empty()).then(|| ServerKey { origin: origin.trim().trim_end_matches('/').to_owned(), key: key.to_owned() });
    if let Ok(mut guard) = key_slot().lock() {
        *guard = pair;
    }
}

/// The saved key and its origin, if any (without the environment override).
pub fn saved_server_key() -> Option<ServerKey> {
    key_slot().lock().ok().and_then(|guard| guard.clone())
}

/// The origin of a base URL or a full URL: `scheme://host:port`, with the scheme's
/// default port filled in when the URL carries none, so `http://127.0.0.1` and
/// `http://127.0.0.1:80` are the same origin. `None` for a URL without scheme or host.
pub fn origin_of(url: &str) -> Option<String> {
    let parsed = reqwest::Url::parse(url).ok()?;
    let host = parsed.host_str()?;
    let scheme = parsed.scheme().to_lowercase();
    let port = match parsed.port() {
        Some(port) => port,
        None => match scheme.as_str() {
            "http" | "ws" => 80,
            "https" | "wss" => 443,
            _ => return None,
        },
    };
    Some(format!("{scheme}://{host}:{port}"))
}

/// Whether `target` is the origin `saved_origin` names (case, default ports and a
/// trailing slash do not matter). This is the one comparison every keyed request makes.
pub fn key_belongs_to(target: &str, saved_origin: &str) -> bool {
    match (origin_of(target), origin_of(saved_origin)) {
        (Some(a), Some(b)) => a.eq_ignore_ascii_case(&b),
        _ => false,
    }
}

/// The key to send to `target`, if any: `FLLM_API_KEY` first (it accompanies only the
/// base the app talks to now), then the saved pair when `target` is its origin. A key
/// saved for server A is never returned for server B, and never for a foreign host.
pub fn key_for(target: &str, current_base: Option<&str>) -> Option<String> {
    if let Ok(k) = std::env::var("FLLM_API_KEY") {
        let k = k.trim().to_owned();
        if !k.is_empty() {
            if let Some(base) = current_base {
                if key_belongs_to(target, base) {
                    return Some(k);
                }
            }
        }
    }
    let saved = saved_server_key()?;
    key_belongs_to(target, &saved.origin).then_some(saved.key)
}

/// The key a request to the app's current server carries right now.
pub fn current_server_key(current_base: Option<&str>) -> Option<String> {
    match current_base {
        Some(base) => key_for(base, Some(base)),
        None => None,
    }
}

/// A request to the server at `base`: the one builder every server-bound call goes
/// through. It attaches the saved key only when the full URL's scheme, host and port
/// are the saved server's (or the environment key's base). `base` is the server base
/// URL as the app holds it; `url` is the full request URL.
pub fn server_request(client: &reqwest::Client, method: reqwest::Method, base: &str, url: &str) -> reqwest::RequestBuilder {
    let mut request = client.request(method, url);
    if let Some(k) = key_for(url, Some(base)) {
        request = request.bearer_auth(k);
    }
    request
}

/// A client that cannot know the key: for updates, the Hub, first start and every
/// other address that is not the saved server. No key is ever put into its defaults.
pub fn plain_client() -> reqwest::Client {
    reqwest::Client::builder().build().unwrap_or_else(|_| reqwest::Client::new())
}

/// A plain client with a timeout (bounded foreign fetches; still keyless by construction).
pub fn plain_client_with_timeout(dur: std::time::Duration) -> reqwest::Client {
    reqwest::Client::builder().timeout(dur).build().unwrap_or_else(|_| reqwest::Client::new())
}

use futures::stream::{self, Stream, StreamExt};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::pin::Pin;

/// The loaded model, as the server lists it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelInfo {
    pub id: String,
    pub max_context: u64,
    /// What the model can do with its thinking: nothing, a switch, an effort.
    pub thinking: Thinking,
    pub vision: bool,
    /// Name, architecture, size and template, for the system prompt.
    pub detail: crate::prompts::ModelDetail,
    /// The server's speech models (`speech` of `/v1/models`): whether the
    /// recogniser and the voice are loaded, and the voice's preset names.
    /// Boxed: the enum that carries this stays small.
    pub speech: Box<SpeechInfo>,
}

/// Which speech models the server has loaded (`speech` of `/v1/models` and
/// `/api/studio/status`). Defaults to nothing loaded, which is also what an
/// older server without the field means.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpeechInfo {
    pub asr_loaded: bool,
    pub asr_model: Option<String>,
    pub tts_loaded: bool,
    pub tts_error: Option<String>,
    pub voices: Vec<String>,
    pub languages: Vec<String>,
}

impl SpeechInfo {
    pub fn from_json(v: Option<&serde_json::Value>) -> SpeechInfo {
        let Some(v) = v else { return SpeechInfo::default() };
        let list = |key: &str| -> Vec<String> {
            v.get(key).and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect()).unwrap_or_default()
        };
        SpeechInfo {
            asr_loaded: v.get("asr_loaded").and_then(|b| b.as_bool()).unwrap_or(false),
            asr_model: v.get("asr_model").and_then(|s| s.as_str()).map(str::to_string),
            tts_loaded: v.get("tts_loaded").and_then(|b| b.as_bool()).unwrap_or(false),
            tts_error: v.get("tts_error").and_then(|s| s.as_str()).map(str::to_string),
            voices: list("voices"),
            languages: list("languages"),
        }
    }
}

impl ModelInfo {
    pub fn new(id: &str, max_context: u64) -> ModelInfo {
        ModelInfo { id: id.into(), max_context, ..Default::default() }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ThinkControl {
    #[default]
    None,
    /// A switch in the chat template (`enable_thinking`), with levels that cut the thinking off after a number of tokens.
    Toggle,
    /// The model takes a reasoning effort.
    Effort,
    /// The model always thinks; nothing to switch.
    Always,
}

/// What the loaded model can do with thinking (`capabilities.thinking` of `/v1/models`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Thinking {
    pub control: ThinkControl,
    pub variable: String,
    pub levels: Vec<String>,
    pub default: String,
}

pub const THINKING_LEVELS: [&str; 5] = ["off", "low", "medium", "high", "xhigh"];

impl Thinking {
    pub fn from_caps(raw: Option<&serde_json::Value>) -> Thinking {
        let Some(raw) = raw else { return Thinking::default() };
        if raw.as_bool() == Some(true) {
            // an older server only said that the template mentions thinking: a plain switch
            return Thinking { control: ThinkControl::Toggle, variable: "enable_thinking".into(), levels: vec!["off".into(), "high".into()], default: "off".into() };
        }
        let Some(o) = raw.as_object() else { return Thinking::default() };
        let supported = o.get("supported").and_then(|b| b.as_bool()).unwrap_or(false);
        let control = match o.get("control").and_then(|s| s.as_str()) {
            Some("toggle") => ThinkControl::Toggle,
            Some("effort") => ThinkControl::Effort,
            Some("always") => ThinkControl::Always,
            Some("none") => ThinkControl::None,
            _ if supported => ThinkControl::Toggle,
            _ => ThinkControl::None,
        };
        let levels: Vec<String> = o.get("levels").and_then(|l| l.as_array()).into_iter().flatten().filter_map(|l| l.as_str()).filter(|l| THINKING_LEVELS.contains(l)).map(str::to_string).collect();
        if !supported || control == ThinkControl::None || levels.is_empty() {
            return Thinking::default();
        }
        let default = o.get("default").and_then(|d| d.as_str()).filter(|d| levels.iter().any(|l| l == d)).map(str::to_string).unwrap_or_else(|| levels[0].clone());
        Thinking { control, variable: o.get("variable").and_then(|v| v.as_str()).unwrap_or_default().to_string(), levels, default }
    }

    pub fn supported(&self) -> bool {
        self.control != ThinkControl::None
    }

    /// The level to use: the saved one when this model has it, else the model's default.
    pub fn level_for(&self, saved: &str) -> String {
        if self.levels.iter().any(|l| l == saved) {
            saved.to_string()
        } else {
            self.default.clone()
        }
    }

    /// The level after `level` in the list (the chip steps through them).
    pub fn next(&self, level: &str) -> String {
        if !self.supported() || self.levels.len() < 2 {
            return level.to_string();
        }
        let i = self.levels.iter().position(|l| l == level).unwrap_or(0);
        self.levels[(i + 1) % self.levels.len()].clone()
    }

    /// The fields of a request that carry the level; only what the model understands.
    pub fn fields(&self, level: &str) -> serde_json::Map<String, serde_json::Value> {
        let mut out = serde_json::Map::new();
        if level.is_empty() {
            return out;
        }
        match self.control {
            ThinkControl::Effort => {
                out.insert("reasoning_effort".into(), level.into());
            }
            ThinkControl::Toggle => {
                if level != "off" {
                    out.insert("reasoning_effort".into(), level.into());
                }
                if !self.variable.is_empty() {
                    out.insert("chat_template_kwargs".into(), serde_json::json!({ self.variable.clone(): level != "off" }));
                }
            }
            ThinkControl::None | ThinkControl::Always => {}
        }
        out
    }

    /// The label of the chip and its help.
    pub fn chip(&self, level: &str) -> (String, String) {
        if self.control == ThinkControl::Always {
            return (crate::i18n::tr("Thinking", &[]), crate::i18n::tr("This model always thinks before it answers; there is nothing to switch.", &[]));
        }
        let name = crate::i18n::tr(match level {
            "off" => "Off",
            "low" => "Low",
            "medium" => "Medium",
            "high" => "High",
            "xhigh" => "Extra High",
            _ => "",
        }, &[]);
        let label = if level == "off" || name.is_empty() { crate::i18n::tr("Thinking", &[]) } else { crate::i18n::tr("Thinking: {0}", std::slice::from_ref(&name)) };
        let shown = if name.is_empty() { crate::i18n::tr("default", &[]) } else { name.clone() };
        let help = if self.control == ThinkControl::Toggle {
            crate::i18n::tr("Thinking: {0}. Click to change. Low and Medium stop the thinking after about 512 and 2048 tokens and let the model answer.", std::slice::from_ref(&shown))
        } else {
            crate::i18n::tr("Thinking: {0}. Click to change.", std::slice::from_ref(&shown))
        };
        (label, help)
    }
}

/// The settings of a request. `None` leaves the choice to the server (the defaults the model ships with).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatParams {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<u32>,
    /// More fields of the request, put in as they are: top_k, min_p, penalties, seed, stop, the thinking fields.
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// The JSON of a streamed chat request.
pub fn chat_body(model: &str, messages: &[WireMessage], params: ChatParams) -> serde_json::Value {
    chat_body_with_tools(model, messages, params, None)
}

/// The same with the tools the model may call (the list the server's agent offers, in the OpenAI `tools` format).
pub fn chat_body_with_tools(model: &str, messages: &[WireMessage], params: ChatParams, tools: Option<&serde_json::Value>) -> serde_json::Value {
    let mut body = serde_json::json!({
        "model": model,
        "messages": messages,
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if let Some(t) = params.temperature {
        body["temperature"] = serde_json::json!(t);
    }
    if let Some(p) = params.top_p {
        body["top_p"] = serde_json::json!(p);
    }
    if let Some(n) = params.max_tokens {
        body["max_tokens"] = serde_json::json!(n);
    }
    for (k, v) in &params.extra {
        body[k.as_str()] = v.clone();
    }
    if let Some(tools) = tools.filter(|t| t.as_array().is_some_and(|a| !a.is_empty())) {
        body["tools"] = tools.clone();
        body["tool_choice"] = serde_json::json!("auto");
    }
    body
}

/// One word of an answer with the probability the model gave it (the Studio's logprob rows).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Logprob {
    pub token: String,
    pub logprob: f32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct WireMessage {
    pub role: String,
    pub content: String,
    /// With images: the content as OpenAI parts instead of the plain string (`content` stays the text).
    pub parts: Option<Vec<serde_json::Value>>,
    /// On an assistant message: the calls the model made (OpenAI format).
    pub tool_calls: Option<serde_json::Value>,
    /// On a `tool` message: the call it answers.
    pub tool_call_id: Option<String>,
}

impl WireMessage {
    pub fn new(role: &str, content: impl Into<String>) -> WireMessage {
        WireMessage { role: role.into(), content: content.into(), parts: None, tool_calls: None, tool_call_id: None }
    }

    /// A message whose content is an array of parts (the text first, then the images as data URLs).
    pub fn with_parts(role: &str, content: impl Into<String>, parts: Vec<serde_json::Value>) -> WireMessage {
        WireMessage { role: role.into(), content: content.into(), parts: Some(parts), tool_calls: None, tool_call_id: None }
    }
}

/// Sends `content` as the parts array when there are images, as the plain string otherwise; the extra
/// fields are only written when they are set (the shape the `/v1` route of the server takes).
impl serde::Serialize for WireMessage {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let len = 2 + self.tool_calls.is_some() as usize + self.tool_call_id.is_some() as usize;
        let mut st = s.serialize_struct("WireMessage", len)?;
        st.serialize_field("role", &self.role)?;
        match &self.parts {
            Some(parts) => st.serialize_field("content", parts)?,
            None => st.serialize_field("content", &self.content)?,
        }
        if let Some(calls) = &self.tool_calls {
            st.serialize_field("tool_calls", calls)?;
        }
        if let Some(id) = &self.tool_call_id {
            st.serialize_field("tool_call_id", id)?;
        }
        st.end()
    }
}

/// What a route of the memory copy answered: `Got` it did, `Refused` it answered with an error (the
/// Studio switches the copy off then), `Unreachable` it could not be reached (the Studio tries again
/// with the next change).
#[derive(Debug, Clone)]
pub enum SyncAnswer<T> {
    Got(T),
    Refused,
    Unreachable,
}

impl<T> SyncAnswer<T> {
    /// The same answer with something else inside when it is `Got`.
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> SyncAnswer<U> {
        match self {
            SyncAnswer::Got(v) => SyncAnswer::Got(f(v)),
            SyncAnswer::Refused => SyncAnswer::Refused,
            SyncAnswer::Unreachable => SyncAnswer::Unreachable,
        }
    }
}

/// The copy of the memory the server keeps (`GET /api/studio/memory`): its entries, empty when the
/// server has none.
pub async fn get_memory(base: &str) -> SyncAnswer<Vec<serde_json::Value>> {
    let http = plain_client();
    let resp = match server_request(&http, reqwest::Method::GET, base, &format!("{base}/api/studio/memory")).send().await {
        Ok(resp) => resp,
        Err(_) => return SyncAnswer::Unreachable,
    };
    if !resp.status().is_success() {
        return SyncAnswer::Refused;
    }
    let Ok(data) = resp.json::<serde_json::Value>().await else {
        return SyncAnswer::Refused;
    };
    let doc = data.get("memory").cloned().unwrap_or(serde_json::Value::Null);
    let list = doc.get("memories").and_then(serde_json::Value::as_array).cloned().unwrap_or_default();
    SyncAnswer::Got(list)
}

/// Puts the memory to the server (`PUT /api/studio/memory` with `{version, memories}`), the copy
/// next to `studio.json` (the Studio's memSyncSoon).
pub async fn put_memory(base: &str, body: serde_json::Value) -> SyncAnswer<()> {
    let http = plain_client();
    let resp = match server_request(&http, reqwest::Method::PUT, base, &format!("{base}/api/studio/memory")).json(&body).send().await {
        Ok(resp) => resp,
        Err(_) => return SyncAnswer::Unreachable,
    };
    if !resp.status().is_success() {
        return SyncAnswer::Refused;
    }
    SyncAnswer::Got(())
}

/// One step of a streamed reply.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    /// Text of the answer.
    Delta(String),
    /// Text of the reasoning (`reasoning_content`), shown apart from the answer.
    Reasoning(String),
    /// The probabilities of the words of this piece (`choice.logprobs.content`, when the request
    /// asked for them).
    Logprobs(Vec<Logprob>),
    /// A piece of a tool call: the calls arrive in parts, `index` says which call a part belongs to (the id and the name come with the first).
    ToolCall { index: usize, id: Option<String>, name: Option<String>, arguments: String },
    /// Token counts at the end (`stream_options.include_usage`).
    Usage { prompt: u64, completion: u64 },
    /// The server's own timings: tokens per second of the answer, and of reading the prompt.
    Timings { tokens_per_second: f64, prompt_per_second: f64, prompt_tokens: u64 },
    Done,
    Error(String),
}

/// What one `data:` line of the stream means. `None`: a comment, an empty line or something this window does not use.
pub fn parse_sse_line(line: &str) -> Option<Vec<StreamEvent>> {
    let data = line.strip_prefix("data:")?.trim();
    if data.is_empty() {
        return None;
    }
    if data == "[DONE]" {
        return Some(vec![StreamEvent::Done]);
    }
    let v: serde_json::Value = serde_json::from_str(data).ok()?;
    if let Some(err) = v.get("error") {
        let msg = err.get("message").and_then(|m| m.as_str()).or_else(|| err.as_str()).unwrap_or("the server reported an error");
        return Some(vec![StreamEvent::Error(msg.to_string())]);
    }
    let mut out = Vec::new();
    if let Some(delta) = v.pointer("/choices/0/delta") {
        if let Some(r) = delta.get("reasoning_content").and_then(|c| c.as_str()).filter(|s| !s.is_empty()) {
            out.push(StreamEvent::Reasoning(r.to_string()));
        }
        if let Some(c) = delta.get("content").and_then(|c| c.as_str()).filter(|s| !s.is_empty()) {
            out.push(StreamEvent::Delta(c.to_string()));
        }
        if let Some(lps) = v
            .pointer("/choices/0/logprobs/content")
            .and_then(|c| c.as_array())
            .filter(|a| !a.is_empty())
        {
            let parsed: Vec<Logprob> = lps
                .iter()
                .filter_map(|e| {
                    Some(Logprob { token: e.get("token")?.as_str()?.to_string(), logprob: e.get("logprob")?.as_f64()? as f32 })
                })
                .collect();
            if !parsed.is_empty() {
                out.push(StreamEvent::Logprobs(parsed));
            }
        }
        for (i, call) in delta.get("tool_calls").and_then(|c| c.as_array()).into_iter().flatten().enumerate() {
            out.push(StreamEvent::ToolCall {
                index: call.get("index").and_then(|n| n.as_u64()).map(|n| n as usize).unwrap_or(i),
                id: call.get("id").and_then(|s| s.as_str()).filter(|s| !s.is_empty()).map(str::to_string),
                name: call.pointer("/function/name").and_then(|s| s.as_str()).filter(|s| !s.is_empty()).map(str::to_string),
                arguments: call.pointer("/function/arguments").and_then(|s| s.as_str()).unwrap_or_default().to_string(),
            });
        }
    }
    if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
        out.push(StreamEvent::Usage {
            prompt: u.get("prompt_tokens").and_then(|n| n.as_u64()).unwrap_or(0),
            completion: u.get("completion_tokens").and_then(|n| n.as_u64()).unwrap_or(0),
        });
    }
    if let Some(t) = v.get("timings") {
        out.push(StreamEvent::Timings {
            tokens_per_second: t.get("predicted_per_second").and_then(|n| n.as_f64()).unwrap_or(0.0),
            prompt_per_second: t.get("prompt_per_second").and_then(|n| n.as_f64()).unwrap_or(0.0),
            prompt_tokens: t.get("prompt_n").and_then(|n| n.as_u64()).unwrap_or(0),
        });
    }
    Some(out)
}

/// Splits received bytes into lines and keeps the unfinished tail for the next chunk. It keeps bytes, not text: a chunk can end in the
/// middle of a multi-byte character, and that character must arrive whole.
#[derive(Default)]
pub struct LineBuffer {
    pending: Vec<u8>,
}

impl LineBuffer {
    pub fn push(&mut self, chunk: &[u8]) -> Vec<String> {
        self.pending.extend_from_slice(chunk);
        let mut lines = Vec::new();
        while let Some(i) = self.pending.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.pending.drain(..=i).collect();
            lines.push(String::from_utf8_lossy(&line).trim_end_matches(['\r', '\n']).to_string());
        }
        lines
    }
}


/// The failure of a request to the server, typed: the unreachable server
/// (`no server at {base}: …`) is an answer of this app, not of the engine,
/// so the screen shows it through the lookup (`shown`) and callers compare
/// the variant, never the words. `RequestFailed` is the canonical
/// no-message line of `mcp_request`; its handlers answer with their own
/// translated sentence.
#[derive(Debug, Clone, PartialEq)]
pub enum FetchError {
    NoServer { base: String, inner: String },
    RequestFailed(String),
    Msg(String),
}

impl FetchError {
    /// The line for the screen: the unreachable server through the lookup,
    /// the other two as the server (or the request) worded them.
    pub fn shown(&self) -> String {
        match self {
            FetchError::NoServer { base, inner } => crate::i18n::tr("no server at {0}: {1}", &[base.clone(), inner.clone()]),
            FetchError::RequestFailed(s) | FetchError::Msg(s) => s.clone(),
        }
    }

    /// The English line of the error, untranslated: what goes to the model
    /// (a tool answer) keeps the words of main in every language.
    pub fn raw(&self) -> String {
        match self {
            FetchError::NoServer { base, inner } => format!("no server at {base}: {inner}"),
            FetchError::RequestFailed(s) | FetchError::Msg(s) => s.clone(),
        }
    }

    pub fn no_server(base: &str, inner: String) -> FetchError {
        FetchError::NoServer { base: base.to_string(), inner }
    }

    pub fn is_no_server(&self) -> bool {
        matches!(self, FetchError::NoServer { .. })
    }

    pub fn is_request_failed(&self) -> bool {
        matches!(self, FetchError::RequestFailed(_))
    }
}

impl From<String> for FetchError {
    fn from(s: String) -> FetchError {
        FetchError::Msg(s)
    }
}

impl From<&str> for FetchError {
    fn from(s: &str) -> FetchError {
        FetchError::Msg(s.to_string())
    }
}

impl From<FetchError> for String {
    fn from(e: FetchError) -> String {
        e.shown()
    }
}

impl std::fmt::Display for FetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.shown())
    }
}
pub async fn fetch_model(base: &str) -> Result<ModelInfo, FetchError> {
    let http = plain_client_with_timeout(std::time::Duration::from_secs(5));
    let resp = server_request(&http, reqwest::Method::GET, base, &format!("{base}/v1/models")).send().await.map_err(|e| FetchError::no_server(base, e.to_string()))?;
    // the Studio of an fLLM server that has unloaded its model answers only its own pages: `/v1/models` is not a route then
    if resp.status() == reqwest::StatusCode::NOT_FOUND {
        return Err(FetchError::Msg(crate::models::NO_MODEL.to_string()));
    }
    let v: serde_json::Value = resp.error_for_status().map_err(|e| FetchError::Msg(e.to_string()))?.json().await.map_err(|e| FetchError::Msg(e.to_string()))?;
    let first = v.pointer("/data/0").ok_or_else(|| FetchError::Msg(crate::models::NO_MODEL.to_string()))?;
    let id = first.get("id").and_then(|s| s.as_str()).ok_or_else(|| FetchError::Msg(crate::i18n::tr("the model has no id", &[])))?.to_string();
    let caps = first.get("capabilities");
    let mut info = ModelInfo {
        max_context: first.get("max_model_len").and_then(|n| n.as_u64()).unwrap_or(4096),
        thinking: Thinking::from_caps(caps.and_then(|c| c.get("thinking"))),
        vision: caps.and_then(|c| c.get("vision")).and_then(|b| b.as_bool()).unwrap_or(false),
        detail: crate::prompts::ModelDetail { name: id.clone(), ..Default::default() },
        speech: Box::new(SpeechInfo::from_json(first.get("speech"))),
        id,
    };
    // name, architecture, size and template: for the system prompt; a server without the route just gives less
    if let Ok(resp) = server_request(&http, reqwest::Method::GET, base, &format!("{base}/api/studio/status")).send().await {
        if let Ok(v) = resp.json::<serde_json::Value>().await {
            if let Some(speech) = v.get("speech") {
                info.speech = Box::new(SpeechInfo::from_json(Some(speech)));
            }
            if let Some(m) = v.get("model") {
                info.detail = crate::prompts::ModelDetail {
                    name: m.get("name").and_then(|s| s.as_str()).unwrap_or(&info.id).to_string(),
                    arch: m.get("arch").and_then(|s| s.as_str()).unwrap_or_default().to_string(),
                    parameters: m.get("parameters").and_then(|n| n.as_f64()).unwrap_or(0.0),
                    chat_template: m.get("chat_template").and_then(|s| s.as_str()).unwrap_or_default().to_string(),
                    thinks: info.thinking.supported(),
                };
            }
        }
    }
    Ok(info)
}

/// Lets the server open a file dialog (`POST /api/studio/pick-file` with `kind: "file"`). The answer is
/// the path of the chosen file with its text when it is UTF-8 and not too large (a binary document goes
/// through `extract_file` instead), or an empty error when the dialog was closed; no timeout, because a
/// dialog waits for the person at the computer.
pub async fn pick_file_with_text(base: String) -> Result<(String, Option<String>), FetchError> {
    let http = plain_client();
    let resp = server_request(&http, reqwest::Method::POST, &base, &format!("{base}/api/studio/pick-file"))
        .json(&serde_json::json!({ "kind": "file" }))
        .send()
        .await
        .map_err(|e| FetchError::no_server(&base, e.to_string()))?;
    let status = resp.status();
    let data: serde_json::Value = resp.json().await.unwrap_or(serde_json::Value::Null);
    if !status.is_success() {
        let message = data
            .pointer("/error/message")
            .or_else(|| data.get("error"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| crate::i18n::tr("the server answered {0}", std::slice::from_ref(&status.to_string())));
        return Err(FetchError::Msg(message));
    }
    let Some(path) = data.get("path").and_then(serde_json::Value::as_str).map(str::to_string) else {
        // the dialog was closed: no file, and no line about it (the Studio is silent then too)
        return Err(FetchError::Msg(String::new()));
    };
    let text = data.get("text").and_then(serde_json::Value::as_str).map(str::to_string);
    Ok((path, text))
}

/// Reads a document the window could not read itself (PDF, DOCX, XLSX, EPUB, HTML) through the
/// server's extract route (`POST /api/studio/extract?name=…`, the body is the file). The answer is the
/// text, the pages it had and whether only its beginning was read.
pub async fn extract_file(base: String, name: String, bytes: Vec<u8>) -> Result<(String, Option<u64>, bool), FetchError> {
    let http = plain_client();
    let resp = server_request(&http, reqwest::Method::POST, &base, &format!("{base}/api/studio/extract"))
        .query(&[("name", name.as_str())])
        .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
        .body(bytes)
        .send()
        .await
        .map_err(|e| FetchError::no_server(&base, e.to_string()))?;
    let status = resp.status();
    let data: serde_json::Value = resp.json().await.unwrap_or(serde_json::Value::Null);
    if !status.is_success() {
        let message = data
            .pointer("/error/message")
            .or_else(|| data.get("error"))
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| crate::i18n::tr("The server could not read {0} (error {1}).", &[name.clone(), status.to_string()]));
        return Err(FetchError::Msg(message));
    }
    let text = data.get("text").and_then(serde_json::Value::as_str).unwrap_or_default().to_string();
    let pages = data.get("pages").and_then(serde_json::Value::as_u64);
    let truncated = data.get("truncated").and_then(serde_json::Value::as_bool).unwrap_or(false);
    Ok((text, pages, truncated))
}

type ByteStream = Pin<Box<dyn Stream<Item = reqwest::Result<Vec<u8>>> + Send>>;

/// Starts a chat request and gives the events of its stream. The request is dropped, and the server stops generating, when the stream is dropped.
pub fn chat_stream(base: String, model: String, messages: Vec<WireMessage>, params: ChatParams) -> impl Stream<Item = StreamEvent> + Send {
    chat_stream_with_tools(base, model, messages, params, None)
}

/// `chat_stream` with tools the model may call: its calls arrive as `StreamEvent::ToolCall` parts.
pub fn chat_stream_with_tools(base: String, model: String, messages: Vec<WireMessage>, params: ChatParams, tools: Option<serde_json::Value>) -> impl Stream<Item = StreamEvent> + Send {
    struct State {
        bytes: Option<ByteStream>,
        request: Option<(String, serde_json::Value)>,
        lines: LineBuffer,
        queue: VecDeque<StreamEvent>,
        finished: bool,
    }
    let body = chat_body_with_tools(&model, &messages, params, tools.as_ref());
    let state = State { bytes: None, request: Some((format!("{base}/v1/chat/completions"), body)), lines: LineBuffer::default(), queue: VecDeque::new(), finished: false };
    stream::unfold(state, |mut st| async move {
        loop {
            if let Some(ev) = st.queue.pop_front() {
                if matches!(ev, StreamEvent::Done | StreamEvent::Error(_)) {
                    st.finished = true;
                }
                return Some((ev, st));
            }
            if st.finished {
                return None;
            }
            if let Some((url, body)) = st.request.take() {
                let sent = server_request(&plain_client(), reqwest::Method::POST, &url, &url).json(&body).send().await;
                match sent {
                    Ok(resp) if resp.status().is_success() => {
                        let s = resp.bytes_stream().map(|r| r.map(|b| b.to_vec()));
                        st.bytes = Some(Box::pin(s));
                    }
                    Ok(resp) => {
                        let status = resp.status();
                        let text = resp.text().await.unwrap_or_default();
                        let msg = serde_json::from_str::<serde_json::Value>(&text)
                            .ok()
                            .and_then(|v| v.pointer("/error/message").and_then(|m| m.as_str()).map(str::to_string))
                            .unwrap_or_else(|| crate::i18n::tr("the server answered {0}", std::slice::from_ref(&status.to_string())));
                        st.queue.push_back(StreamEvent::Error(msg));
                    }
                    Err(e) => st.queue.push_back(StreamEvent::Error(crate::i18n::tr("the server could not be reached: {0}", std::slice::from_ref(&e.to_string())))),
                }
                continue;
            }
            match st.bytes.as_mut()?.next().await {
                Some(Ok(chunk)) => {
                    for line in st.lines.push(&chunk) {
                        if let Some(events) = parse_sse_line(&line) {
                            st.queue.extend(events);
                        }
                    }
                }
                Some(Err(e)) => st.queue.push_back(StreamEvent::Error(crate::i18n::tr("the connection broke: {0}", std::slice::from_ref(&e.to_string())))),
                None => st.queue.push_back(StreamEvent::Done),
            }
        }
    })
}

/// One non-streaming completion for the research run (the Studio's `researchChat`):
/// temperature 0.2, and a JSON schema when the server takes it — a 400 with the schema means it
/// does not, so the same question is asked again without it (and the run remembers that).
pub async fn chat_once(
    base: &str,
    model: &str,
    messages: Vec<WireMessage>,
    max_tokens: u32,
    schema: Option<&str>,
    no_schema: bool,
) -> Result<(String, bool), String> {
    let mut body = serde_json::json!({
        "model": model,
        "messages": messages,
        "stream": false,
        "temperature": 0.2,
        "max_tokens": max_tokens,
    });
    let mut refused = no_schema;
    if let Some(schema) = schema.filter(|_| !no_schema) {
        let schema: serde_json::Value = serde_json::from_str(schema).map_err(|e| e.to_string())?;
        body["response_format"] = serde_json::json!({ "type": "json_schema", "json_schema": { "name": "research", "strict": true, "schema": schema } });
    }
    let url = format!("{base}/v1/chat/completions");
    let http = plain_client();
    let mut resp = server_request(&http, reqwest::Method::POST, base, &url).json(&body).send().await.map_err(|e| e.to_string())?;
    if !resp.status().is_success() && body.get("response_format").is_some() && resp.status().as_u16() == 400 {
        // this server does not take the schema: the tolerant parser reads plain text
        refused = true;
        body.as_object_mut().map(|o| o.remove("response_format"));
        resp = server_request(&http, reqwest::Method::POST, base, &url).json(&body).send().await.map_err(|e| e.to_string())?;
    }
    if !resp.status().is_success() {
        let status = resp.status().as_u16();
        let detail = resp.text().await.unwrap_or_default();
        let detail: String = detail.chars().take(200).collect();
        return Err(if detail.is_empty() { format!("The server answered with error {status}") } else { format!("{detail} (error {status})") });
    }
    let data: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    let text = data.pointer("/choices/0/message/content").and_then(|c| c.as_str()).unwrap_or("").to_string();
    Ok((crate::research::clean(&text), refused))
}

/// The title of a chat from the model (`maybeTitle` of chat.js): no stream, a low temperature, a
/// small budget, and the thinking switched off so that the budget is not used up by reasoning.
pub async fn complete_title(base: String, model: String, messages: Vec<(&'static str, String)>) -> Result<String, String> {
    let wire: Vec<WireMessage> = messages.into_iter().map(|(role, content)| WireMessage::new(role, content)).collect();
    let body = serde_json::json!({ "model": model, "messages": wire, "stream": false, "temperature": 0.3, "max_tokens": 40, "chat_template_kwargs": { "enable_thinking": false } });
    let resp = server_request(&plain_client(), reqwest::Method::POST, &base, &format!("{base}/v1/chat/completions")).json(&body).send().await.map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("The server answered with error {}", resp.status().as_u16()));
    }
    let data: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(data.pointer("/choices/0/message/content").and_then(|c| c.as_str()).unwrap_or("").to_string())
}

/// How a chat asks the server for its web tools: the routes of the Studio
/// (`/api/studio/web/search` and `/api/studio/web/fetch`).
pub struct EngineFetcher {
    pub base: String,
}

impl crate::tools::Fetcher for EngineFetcher {
    fn get(&self, route: String) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<crate::tools::Resp, String>> + Send>> {
        let url = format!("{}{}", self.base, route);
        let base = self.base.clone();
        Box::pin(async move {
            let resp = server_request(&plain_client(), reqwest::Method::GET, &base, &url).send().await.map_err(|e| e.to_string())?;
            let status = resp.status().as_u16();
            let value = resp.json::<serde_json::Value>().await.unwrap_or(serde_json::Value::Null);
            Ok(crate::tools::Resp { status, body: value })
        })
    }
    fn del(&self, route: String) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<crate::tools::Resp, String>> + Send>> {
        let url = format!("{}{}", self.base, route);
        let base = self.base.clone();
        Box::pin(async move {
            let resp = server_request(&plain_client(), reqwest::Method::DELETE, &base, &url).send().await.map_err(|e| e.to_string())?;
            let status = resp.status().as_u16();
            let value = resp.json::<serde_json::Value>().await.unwrap_or(serde_json::Value::Null);
            Ok(crate::tools::Resp { status, body: value })
        })
    }
    fn post(&self, route: String, body: serde_json::Value) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<crate::tools::Resp, String>> + Send>> {
        let url = format!("{}{}", self.base, route);
        let base = self.base.clone();
        Box::pin(async move {
            let resp = server_request(&plain_client(), reqwest::Method::POST, &base, &url).json(&body).send().await.map_err(|e| e.to_string())?;
            let status = resp.status().as_u16();
            let value = resp.json::<serde_json::Value>().await.unwrap_or(serde_json::Value::Null);
            Ok(crate::tools::Resp { status, body: value })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_sampling_sends_nothing_and_manual_sampling_sends_what_was_set() {
        let m = [WireMessage::new("user", "Hi")];
        let auto = chat_body("tiny", &m, ChatParams::default());
        assert!(auto.get("temperature").is_none() && auto.get("top_p").is_none() && auto.get("max_tokens").is_none(), "{auto}");
        assert_eq!(auto["stream"], true);
        let manual = chat_body("tiny", &m, ChatParams { temperature: Some(0.25), top_p: Some(0.5), max_tokens: Some(300), ..Default::default() });
        assert_eq!((manual["temperature"].as_f64(), manual["top_p"].as_f64(), manual["max_tokens"].as_u64()), (Some(0.25), Some(0.5), Some(300)));
    }

    #[test]
    fn a_content_delta_is_text() {
        let ev = parse_sse_line(r#"data: {"choices":[{"index":0,"delta":{"content":"Hallo"}}]}"#).unwrap();
        assert_eq!(ev, vec![StreamEvent::Delta("Hallo".into())]);
    }

    #[test]
    fn the_probabilities_of_the_words_come_with_the_stream() {
        let ev = parse_sse_line(
            r#"data: {"choices":[{"index":0,"delta":{},"logprobs":{"content":[{"token":"Gold","logprob":-0.123,"bytes":[71,111]},{"token":" rose","logprob":-2.5}]}}]}"#,
        )
        .unwrap();
        let StreamEvent::Logprobs(v) = &ev[0] else { panic!("the probabilities of this piece: {ev:?}") };
        assert_eq!(v.len(), 2, "{v:?}");
        assert_eq!(v[0].token, "Gold");
        assert!((v[0].logprob + 0.123).abs() < 1e-6, "{}", v[0].logprob);
        assert_eq!(v[1].token, " rose");
        assert!(v[1].logprob < -2.0);
        // nothing of it arrives without a request for it
        let plain = parse_sse_line(r#"data: {"choices":[{"index":0,"delta":{"content":"x"}}]}"#).unwrap();
        assert!(!plain.iter().any(|e| matches!(e, StreamEvent::Logprobs(_))), "{plain:?}");
        // an empty list is no event
        let empty = parse_sse_line(r#"data: {"choices":[{"index":0,"delta":{},"logprobs":{"content":[]}}]}"#).unwrap();
        assert!(empty.is_empty(), "{empty:?}");
    }

    #[test]
    fn reasoning_stays_apart_from_the_answer() {
        let ev = parse_sse_line(r#"data: {"choices":[{"delta":{"reasoning_content":"hm","content":""}}]}"#).unwrap();
        assert_eq!(ev, vec![StreamEvent::Reasoning("hm".into())]);
    }

    #[test]
    fn usage_and_timings_come_at_the_end() {
        let ev = parse_sse_line(
            r#"data: {"choices":[],"usage":{"prompt_tokens":922,"completion_tokens":52},"timings":{"predicted_per_second":5.9,"prompt_per_second":66.0,"prompt_n":922}}"#,
        )
        .unwrap();
        assert_eq!(
            ev,
            vec![
                StreamEvent::Usage { prompt: 922, completion: 52 },
                StreamEvent::Timings { tokens_per_second: 5.9, prompt_per_second: 66.0, prompt_tokens: 922 }
            ]
        );
    }

    #[test]
    fn done_comments_and_junk() {
        assert_eq!(parse_sse_line("data: [DONE]"), Some(vec![StreamEvent::Done]));
        assert_eq!(parse_sse_line(": keep-alive"), None);
        assert_eq!(parse_sse_line(""), None);
        assert_eq!(parse_sse_line("data: {not json"), None);
    }

    #[test]
    fn an_error_object_ends_the_stream_with_its_message() {
        let ev = parse_sse_line(r#"data: {"error":{"message":"context length exceeded"}}"#).unwrap();
        assert_eq!(ev, vec![StreamEvent::Error("context length exceeded".into())]);
    }

    #[test]
    fn lines_are_cut_across_chunks_and_a_multibyte_character_is_not_lost() {
        let mut b = LineBuffer::default();
        assert!(b.push(b"data: {\"a\"").is_empty());
        assert_eq!(b.push(b":1}\r\ndata: x\n"), vec![r#"data: {"a":1}"#.to_string(), "data: x".to_string()]);
        let all = "data: ä\n".as_bytes();
        assert!(b.push(&all[..7]).is_empty());
        assert_eq!(b.push(&all[7..]), vec!["data: ä".to_string()]);
    }

    #[test]
    fn a_key_saved_for_one_server_is_never_sent_to_another_origin() {
        // red on 5765542e: this checked nothing of a request and the key rode in a
        // shared client's defaults, so it went to every host (GitHub included).
        set_server_key("http://127.0.0.1:8000", "key-for-a");
        assert_eq!(saved_server_key(), Some(ServerKey { origin: "http://127.0.0.1:8000".into(), key: "key-for-a".into() }));
        assert_eq!(key_for("http://127.0.0.1:8000/v1/models", Some("http://127.0.0.1:8000")).as_deref(), Some("key-for-a"), "the saved server gets its key");
        assert_eq!(key_for("http://127.0.0.1:8000", Some("http://127.0.0.1:8000")).as_deref(), Some("key-for-a"));
        assert_eq!(key_for("http://127.0.0.1:9000/v1/models", Some("http://127.0.0.1:9000")), None, "server B never receives server A's key");
        assert_eq!(key_for("https://api.github.com/repos/x/y", Some("http://127.0.0.1:8000")), None, "GitHub never receives the server key");
        assert!(key_belongs_to("http://127.0.0.1:8000/v1/x", "http://127.0.0.1:8000/"));
        assert!(!key_belongs_to("https://127.0.0.1:8000/v1/x", "http://127.0.0.1:8000"), "the scheme is part of the origin");
        // changing and removing the key takes effect at once (no OnceLock value kept)
        set_server_key("http://127.0.0.1:8000", "key-two");
        assert_eq!(key_for("http://127.0.0.1:8000/v1/models", Some("http://127.0.0.1:8000")).as_deref(), Some("key-two"), "the changed key is sent from the next request");
        set_server_key("http://127.0.0.1:8000", "");
        assert_eq!(saved_server_key(), None, "an emptied key is forgotten at once");
        assert_eq!(key_for("http://127.0.0.1:8000/v1/models", Some("http://127.0.0.1:8000")), None);
        remember_server_key(Some(ServerKey { origin: "http://127.0.0.1:8000".into(), key: "restored".into() }));
        assert_eq!(current_server_key(Some("http://127.0.0.1:8000")).as_deref(), Some("restored"));
        remember_server_key(None);
        assert_eq!(saved_server_key(), None);
    }
}
