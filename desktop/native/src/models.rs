//! The Models page: what the server has loaded, what is on this computer, what can be downloaded, and the downloads that are running.
//!
//! The server owns all of it (`/api/studio/models`, `.../load`, `.../unload`, `.../pull`, `.../progress`, `.../downloads`); this file reads
//! those answers into small types, asks for the actions, and draws the page with the same tokens as the chat.

use crate::app::{Message, UI_FONT};
use crate::theme::{self, Tokens};
use iced::widget::{button, column, container, row, scrollable, text, text_input, Space};
use iced::{Alignment, Element, Font, Length, Padding};
use serde_json::{json, Value};
use std::collections::HashMap;

/// `fetch_model` answers with this text when the server runs but has no model loaded (the window shows the Models page then).
pub const NO_MODEL: &str = "no model is loaded";

#[derive(Debug, Clone, PartialEq)]
pub struct Installed {
    pub name: String,
    /// What `models/load` takes: the file for a model from a folder, the name for one the server downloaded itself.
    pub reference: String,
    pub bytes: u64,
    /// Where it came from: `downloaded`, `added`, or the source that found it (LM Studio, Ollama ...).
    pub where_: String,
    /// What the start plan shows for it: the file of a download, the name of a file the user
    /// added, the name a found model has — the `name` argument of the Studio's `add`.
    pub shown: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Variant {
    pub quant: String,
    pub bytes: u64,
    pub fits: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CatalogEntry {
    pub id: String,
    /// The name people see (`display_name` of the catalog; the id stands in without one).
    pub display_name: String,
    pub default_quant: String,
    pub parameters_b: f64,
    pub context: u64,
    pub vision: bool,
    pub fits: bool,
    pub variants: Vec<Variant>,
    /// What the hub has on disk for this entry (the start plan ranks the model used last).
    pub installed_ref: Option<String>,
}

impl CatalogEntry {
    pub fn bytes_of(&self, quant: &str) -> u64 {
        self.variants.iter().find(|v| v.quant == quant).map_or(0, |v| v.bytes)
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Overview {
    pub loaded: Option<String>,
    pub loaded_detail: String,
    pub memory: u64,
    pub installed: Vec<Installed>,
    pub catalog: Vec<CatalogEntry>,
    /// The ids the hub suggests (the welcome tour shows the first four of them as names).
    pub recommended: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Download {
    pub id: u64,
    pub model: String,
    pub quant: String,
    pub state: String,
    pub written: u64,
    pub total: u64,
    pub mb_per_s: f64,
    pub eta_seconds: u64,
    pub error: String,
    /// What `models/load` takes once the download is done.
    pub reference: String,
}

impl Download {
    pub fn active(&self) -> bool {
        matches!(self.state.as_str(), "queued" | "running")
    }
    pub fn ratio(&self) -> f32 {
        if self.total == 0 {
            0.0
        } else {
            (self.written as f64 / self.total as f64).clamp(0.0, 1.0) as f32
        }
    }
}

/// The page's state (the window owns one).
#[derive(Debug, Clone, Default)]
pub struct ModelsState {
    pub overview: Overview,
    pub downloads: Vec<Download>,
    pub filter: String,
    /// The quantization chosen per catalog entry (else its default).
    pub quant: HashMap<String, String>,
    /// A load or unload that is under way (the name shown on the button).
    pub busy: Option<String>,
    pub error: Option<String>,
    pub fetched: bool,
    /// The text of the card *Add a model*.
    pub local_path: String,
    /// The dialog *Choose a model*.
    pub picker: crate::modelpicker::Picker,
    /// A download that is loaded as soon as it is done (*Download and load*).
    pub pending_load: Option<u64>,
    /// The Hugging Face account the server uses (`None` until it has answered).
    pub hf: Option<HfAccount>,
    /// The token that is typed into the field of the card *Hugging Face account* (never shown, never kept after it was sent).
    pub hf_token: String,
    /// A sign in or sign out is under way.
    pub hf_busy: bool,
    /// What went wrong with the last sign in.
    pub hf_error: Option<String>,
    /// Optional load arguments + hardware auto-tune draft.
    pub show_options: bool,
    pub opts: LoadOptionsDraft,
    /// What the server found out about the model the options are for (`models/inspect`), for the memory estimate under the options.
    pub estimate_facts: Option<crate::modelpicker::Facts>,
    pub estimate_busy: bool,
    /// The search of Hugging Face (`models/search`): the box, what it found, and a line for why it found nothing.
    pub hf_query: String,
    pub hf_hits: Vec<HfHit>,
    pub hf_searching: bool,
    pub hf_search_note: Option<String>,
    /// A model that is asked about before it is deleted: (shown name, reference, where it came from).
    pub delete_ask: Option<(String, String, String)>,
    /// Pure-Rust GGUF conversion / requantization drawer.
    pub show_convert: bool,
    pub convert: ConvertDraft,
}

/// One repository of the Hugging Face search.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HfHit {
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
}

/// Reads the answer of `GET /api/studio/models/search`.
pub fn parse_hf_hits(v: &Value) -> Vec<HfHit> {
    v.get("results")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|r| {
                    Some(HfHit {
                        id: r.get("id")?.as_str()?.to_string(),
                        downloads: r.get("downloads").and_then(Value::as_u64).unwrap_or(0),
                        likes: r.get("likes").and_then(Value::as_u64).unwrap_or(0),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The words under a hit: how often it was downloaded and liked.
pub fn hit_facts(h: &HfHit) -> String {
    let short = |n: u64| if n >= 1_000_000 { format!("{:.1}M", n as f64 / 1e6) } else if n >= 1_000 { format!("{:.1}k", n as f64 / 1e3) } else { n.to_string() };
    format!("{} downloads · {} likes", short(h.downloads), short(h.likes))
}

/// Which request takes a model away: a download is removed from the cache by its name, a file the user added is only taken off the list
/// (the file stays on disk), what other programs found is not ours to delete.
pub fn delete_request(where_: &str, reference: &str) -> Option<(&'static str, Value)> {
    match where_ {
        "downloaded" => Some(("/api/studio/models/cache", json!({ "name": reference }))),
        "added" => Some(("/api/studio/models/local", json!({ "path": reference }))),
        _ => None,
    }
}

pub async fn search_hf(base: String, query: String) -> Result<Vec<HfHit>, String> {
    let q: String = query.trim().chars().map(|c| if c.is_ascii_alphanumeric() || "-_.".contains(c) { c.to_string() } else { format!("%{:02X}", c as u32 & 0xFF) }).collect();
    let v = get_json(&base, &format!("/api/studio/models/search?q={q}")).await?;
    Ok(parse_hf_hits(&v))
}

pub async fn delete_model(base: String, where_: String, reference: String) -> Result<(), String> {
    let Some((path, body)) = delete_request(&where_, &reference) else { return Err("This model belongs to another program; delete it there.".into()) };
    delete_json(&base, path, body, "The server did not answer.").await.map(|_| ())
}

#[derive(Debug, Clone, Default)]
pub struct LoadOptionsDraft {
    pub context: String,
    pub gpu_layers: String,
    pub threads: String,
    pub kv_cache_type: String,
    pub device: String,
    pub speculative: String,
    pub draft_model: String,
    pub lora: String,
    pub max_seqs: String,
    pub gpu_memory_utilization: String,
    pub tensor_parallel: String,
    pub expert_cache_mb: String,
    pub direct_load: String,
    pub npu_mode: String,
    pub speculative_tokens: String,
    pub speculative_window: String,
    pub multi_step: String,
    pub tune_busy: bool,
    pub tune_note: Option<String>,
}

impl LoadOptionsDraft {
    pub fn to_json(&self) -> Option<Value> {
        let mut m = serde_json::Map::new();
        let put = |m: &mut serde_json::Map<String, Value>, k: &str, v: &str| {
            let s = v.trim();
            if !s.is_empty() && !s.eq_ignore_ascii_case("auto") {
                m.insert(k.into(), json!(s));
            }
        };
        put(&mut m, "context", &self.context);
        put(&mut m, "gpu_layers", &self.gpu_layers);
        put(&mut m, "threads", &self.threads);
        put(&mut m, "kv_cache_type", &self.kv_cache_type);
        if !self.device.trim().is_empty() {
            m.insert("device".into(), json!(self.device.trim()));
        }
        put(&mut m, "speculative", &self.speculative);
        put(&mut m, "draft_model", &self.draft_model);
        put(&mut m, "lora", &self.lora);
        put(&mut m, "max_seqs", &self.max_seqs);
        put(&mut m, "gpu_memory_utilization", &self.gpu_memory_utilization);
        put(&mut m, "tensor_parallel", &self.tensor_parallel);
        put(&mut m, "expert_cache_mb", &self.expert_cache_mb);
        put(&mut m, "direct_load", &self.direct_load);
        put(&mut m, "npu_mode", &self.npu_mode);
        put(&mut m, "speculative_tokens", &self.speculative_tokens);
        put(&mut m, "speculative_window", &self.speculative_window);
        put(&mut m, "multi_step", &self.multi_step);
        (!m.is_empty()).then_some(Value::Object(m))
    }
}

/// Bits per element of a conversation-memory type (block formats include their scales); `auto` and unknown names count as f16.
pub fn kv_bits_per_element(kind: &str) -> f64 {
    match kind.trim().to_ascii_lowercase().as_str() {
        "q8_0" => 8.5,
        "q5_1" => 6.0,
        "q5_0" => 5.5,
        "q4_1" => 5.0,
        "q4_0" => 4.5,
        "fp8_e4m3" | "fp8_e5m2" => 8.0,
        "f32" => 32.0,
        _ => 16.0,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Estimate {
    pub weights: u64,
    pub kv: Option<u64>,
    pub margin: u64,
    pub total: u64,
    pub context: u64,
    pub seqs: u64,
    pub free: u64,
    /// `fits`, `tight`, `too_big` or `unknown`.
    pub status: &'static str,
    pub over_trained: bool,
}

/// What a load will roughly need: the model files, the conversation memory (context x chats x key/value elements x type) and a margin,
/// against the free memory (the estimate of the Studio's load dialog). Empty option fields mean auto: a context of at most 8192 tokens, one chat.
pub fn load_estimate(facts: &crate::modelpicker::Facts, opts: &LoadOptionsDraft, available: u64) -> Option<Estimate> {
    if !facts.ok || facts.size_bytes == 0 {
        return None;
    }
    let weights = facts.size_bytes;
    let context = opts.context.trim().parse::<u64>().ok().filter(|&c| c > 0).unwrap_or_else(|| if facts.context_length > 0 { facts.context_length.min(8192) } else { 8192 });
    let seqs = opts.max_seqs.trim().parse::<u64>().ok().filter(|&c| c > 0).unwrap_or(1);
    let kv = (facts.kv_elems_per_token > 0)
        .then(|| (facts.kv_elems_per_token as f64 * kv_bits_per_element(&opts.kv_cache_type) / 8.0 * context as f64 * seqs as f64).ceil() as u64);
    let margin = (512u64 << 20).max((weights as f64 * 0.05).round() as u64);
    let total = weights + kv.unwrap_or(0) + margin;
    let status = if available == 0 {
        "unknown"
    } else if (total as f64) <= available as f64 * 0.92 {
        "fits"
    } else if total <= available {
        "tight"
    } else {
        "too_big"
    };
    Some(Estimate { weights, kv, margin, total, context, seqs, free: available, status, over_trained: facts.context_length > 0 && context > facts.context_length })
}

/// The line under the load options for an estimate (empty for `None`).
pub fn estimate_text(e: Option<&Estimate>) -> String {
    let Some(e) = e else { return String::new() };
    let gb = |n: u64| format!("{:.1} GB", n as f64 / 1_073_741_824.0);
    let kv = match e.kv {
        Some(k) => format!("conversation memory {} ({} tokens x {} chat{})", gb(k), e.context, e.seqs, if e.seqs > 1 { "s" } else { "" }),
        None => "conversation memory unknown".to_string(),
    };
    let verdict = match e.status {
        "fits" => "fits",
        "tight" => "tight, may fail with other programs open",
        "too_big" => "does not fit: lower the context, use a smaller memory type or a smaller quantization",
        _ => "free memory unknown",
    };
    let free = if e.free > 0 { gb(e.free) } else { "unknown".to_string() };
    format!(
        "About {} needed: model {}, {kv}, margin {}. Free: {free}, so it {verdict}.{}",
        gb(e.total),
        gb(e.weights),
        gb(e.margin),
        if e.over_trained { " The context is longer than the model was trained for." } else { "" }
    )
}

#[derive(Debug, Clone)]
pub struct ConvertDraft {
    pub source: String,
    pub output: String,
    pub quant: String,
    pub spec_head: String,
    pub busy: bool,
    pub status: Option<String>,
    pub error: Option<String>,
}

impl Default for ConvertDraft {
    fn default() -> Self {
        Self {
            source: String::new(),
            output: String::new(),
            quant: "q4_k_m".into(),
            spec_head: String::new(),
            busy: false,
            status: None,
            error: None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum ModelsToolMsg {
    ToggleOptions,
    OptField(&'static str, String),
    ResetOptions,
    HfQuery(String),
    HfSearch,
    HfSearched(Result<Vec<HfHit>, String>),
    /// A hit was chosen: the dialog *Choose a model* opens with its name (files and quantizations are listed there).
    HfUse(String),
    AskDelete(String, String, String),
    CancelDelete,
    ConfirmDelete,
    Deleted(Result<(), String>),
    Estimate,
    Estimated(Result<Box<crate::modelpicker::Facts>, String>),
    AutoTune,
    AutoTuneDone(Result<(Value, String), String>),
    ToggleConvert,
    ConvField(&'static str, String),
    PickField(&'static str, &'static str),
    FieldPicked(&'static str, Result<Option<String>, String>),
    StartConvert,
    ConvertStarted(Result<String, String>),
    PollConvert,
    ConvertPolled(Result<Value, String>),
}

/// Whose Hugging Face token the server uses (`GET /api/studio/hf-account`): private and gated models need one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HfAccount {
    pub signed_in: bool,
    pub name: String,
    /// `saved` (typed in here) or `environment` (`HF_TOKEN` of the server).
    pub source: String,
    /// The saved token does not work (the server says why).
    pub error: String,
}

impl HfAccount {
    pub fn from_json(v: &Value) -> HfAccount {
        HfAccount {
            signed_in: v.get("signed_in").and_then(Value::as_bool).unwrap_or(false),
            name: text_of(v, "name"),
            source: text_of(v, "source"),
            error: text_of(v, "error"),
        }
    }

    /// The line under the title of the card (the words of the Studio).
    pub fn line(&self) -> String {
        if self.signed_in {
            format!("Signed in as {}{}.", self.name, if self.source == "environment" { " (token from the environment)" } else { "" })
        } else if !self.error.is_empty() {
            format!("The saved token does not work: {}", self.error)
        } else {
            "Not signed in. Public models need no account.".to_string()
        }
    }

    /// Only a token that was typed in can be taken away from here; one of the environment belongs to the server's computer.
    pub fn can_sign_out(&self) -> bool {
        self.signed_in && self.source == "saved"
    }
}

pub async fn fetch_hf_account(base: String) -> Result<HfAccount, String> {
    get_json(&base, "/api/studio/hf-account").await.map(|v| HfAccount::from_json(&v))
}

/// `POST /api/studio/hf-account`: the server checks the token with Hugging Face and keeps it; an empty token signs out.
pub async fn save_hf_token(base: String, token: String) -> Result<HfAccount, String> {
    post(&base, "/api/studio/hf-account", serde_json::json!({ "token": token })).await.map(|v| HfAccount::from_json(&v))
}

impl ModelsState {
    pub fn chosen_quant(&self, entry: &CatalogEntry) -> String {
        self.quant.get(&entry.id).cloned().unwrap_or_else(|| entry.default_quant.clone())
    }

    /// The catalog entries whose name contains every word of the filter (smallest download first would hide the good ones: keep the server's order).
    pub fn visible(&self) -> Vec<&CatalogEntry> {
        let words: Vec<String> = self.filter.split_whitespace().map(str::to_lowercase).collect();
        self.overview.catalog.iter().filter(|e| words.iter().all(|w| e.id.to_lowercase().contains(w))).collect()
    }

    pub fn any_active(&self) -> bool {
        self.downloads.iter().any(Download::active)
    }
}

// ---- reading the answers ---------------------------------------------------------------------------------------------------------

fn text_of(v: &Value, key: &str) -> String {
    v.get(key).and_then(Value::as_str).unwrap_or_default().to_string()
}

fn number_of(v: &Value, key: &str) -> u64 {
    v.get(key).and_then(Value::as_u64).unwrap_or(0)
}

pub fn parse_overview(v: &Value) -> Overview {
    let loaded = v.pointer("/loaded/name").and_then(Value::as_str).map(str::to_string);
    let loaded_detail = v
        .get("loaded")
        .filter(|l| !l.is_null())
        .map(|l| {
            let parts = [text_of(l, "parameter_size"), text_of(l, "quantization")];
            parts.iter().filter(|p| !p.is_empty()).cloned().collect::<Vec<_>>().join(" · ")
        })
        .unwrap_or_default();
    let mut installed = Vec::new();
    for item in v.get("local").and_then(Value::as_array).into_iter().flatten() {
        // a file from a folder: loaded by its path, shown by its name (or the path when there is none)
        let path = text_of(item, "path");
        let name = { let n = text_of(item, "name"); if n.is_empty() { path.clone() } else { n } };
        installed.push(Installed { name, reference: path.clone(), bytes: number_of(item, "size_bytes"), where_: String::from("added"), shown: { let n = text_of(item, "name"); if n.is_empty() { path.clone() } else { n } } });
    }
    for item in v.get("cached").and_then(Value::as_array).into_iter().flatten() {
        // a download the server keeps: the reference is its name (what people see), the file is
        // beside it (the start plan takes its title from the file — startPlan of the Studio)
        let name = text_of(item, "name");
        let path = text_of(item, "path");
        // the plan shows the file of a download (its name when the hub gives it none)
        let shown = if path.is_empty() { name.clone() } else { path };
        installed.push(Installed { name, reference: text_of(item, "name"), bytes: number_of(item, "size_bytes"), where_: String::from("downloaded"), shown });
    }
    for item in v.get("found").and_then(Value::as_array).into_iter().flatten() {
        let path = text_of(item, "path");
        installed.push(Installed { name: text_of(item, "name"), reference: path, bytes: number_of(item, "size_bytes"), where_: {
            let source = text_of(item, "source");
            if source.is_empty() { String::from("found") } else { source }
        }, shown: text_of(item, "name") });
    }
    installed.retain(|i| !i.name.is_empty() && !i.reference.is_empty());
    let catalog = v
        .get("catalog")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|e| CatalogEntry {
            id: text_of(e, "id"),
            display_name: {
                let name = text_of(e, "display_name");
                if name.is_empty() { text_of(e, "id") } else { name }
            },
            default_quant: if e.get("recommended_quant").and_then(Value::as_str).is_some() { text_of(e, "recommended_quant") } else { text_of(e, "default_quant") },
            parameters_b: e.get("parameters_billion").and_then(Value::as_f64).unwrap_or(0.0),
            context: number_of(e, "context_length"),
            vision: e.get("vision").and_then(Value::as_bool).unwrap_or(false),
            fits: e.get("fits").and_then(Value::as_bool).unwrap_or(true),
            installed_ref: e.pointer("/installed/ref").and_then(Value::as_str).map(str::to_string),
            variants: e
                .get("variants")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .map(|x| Variant { quant: text_of(x, "quant"), bytes: number_of(x, "estimated_bytes"), fits: x.get("fits_memory").and_then(Value::as_bool).unwrap_or(true) })
                .collect(),
        })
        .filter(|e| !e.id.is_empty())
        .collect();
    let recommended = v
        .get("recommended")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    Overview {
        loaded,
        loaded_detail,
        memory: number_of(v, "available_memory_bytes"),
        installed,
        catalog,
        recommended,
    }
}

pub fn parse_downloads(v: &Value) -> Vec<Download> {
    v.get("downloads")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|d| Download {
            id: number_of(d, "id"),
            model: text_of(d, "model"),
            quant: text_of(d, "quant"),
            state: text_of(d, "state"),
            written: number_of(d, "written"),
            total: number_of(d, "total"),
            mb_per_s: d.get("mb_per_s").and_then(Value::as_f64).unwrap_or(0.0),
            eta_seconds: number_of(d, "eta_seconds"),
            error: text_of(d, "error"),
            reference: text_of(d, "reference"),
        })
        .collect()
}

/// "4.9 GB", "420 MB": sizes the way a person reads them (decimal units, like the file managers and the download pages).
pub fn size(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 {
        format!("{:.1} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.0} MB", b / 1e6)
    } else {
        format!("{} KB", bytes / 1000)
    }
}

pub fn duration(seconds: u64) -> String {
    if seconds >= 3600 {
        format!("{} h {} min", seconds / 3600, (seconds % 3600) / 60)
    } else if seconds >= 60 {
        format!("{} min", seconds.div_ceil(60))
    } else {
        format!("{seconds} s")
    }
}

// ---- asking the server -----------------------------------------------------------------------------------------------------------

pub(crate) async fn get_json(base: &str, path: &str) -> Result<Value, String> {
    reqwest::get(format!("{base}{path}"))
        .await
        .map_err(|e| format!("no server at {base}: {e}"))?
        .error_for_status()
        .map_err(|e| e.to_string())?
        .json()
        .await
        .map_err(|e| e.to_string())
}

/// A GET whose answer is plain text and not JSON (`/metrics` of the server, which is the
/// Prometheus exposition format). Whatever status came, the text is the answer — the window shows
/// it the way `refreshPrometheus` shows it.
pub(crate) async fn get_text(base: &str, path: &str) -> Result<String, String> {
    reqwest::get(format!("{base}{path}"))
        .await
        .map_err(|e| format!("no server at {base}: {e}"))?
        .text()
        .await
        .map_err(|e| e.to_string())
}

/// A POST that the server answers with a JSON error body on failure: that message is what the user should read.
pub(crate) async fn post(base: &str, path: &str, body: Value) -> Result<Value, String> {
    let resp = reqwest::Client::new().post(format!("{base}{path}")).json(&body).send().await.map_err(|e| format!("no server at {base}: {e}"))?;
    let status = resp.status();
    let data: Value = resp.json().await.unwrap_or(Value::Null);
    if status.is_success() {
        return Ok(data);
    }
    let message = data.pointer("/error/message").and_then(Value::as_str).or_else(|| data.get("error").and_then(Value::as_str));
    Err(message.map(str::to_string).unwrap_or_else(|| format!("the server answered {status}")))
}

/// `POST /api/studio/config`: the sampling values and the system prompt the server uses when a request brings none.
pub async fn save_defaults(base: String, body: Value) -> Result<(), String> {
    post(&base, "/api/studio/config", body).await.map(|_| ())
}

pub async fn fetch_overview(base: String) -> Result<Overview, String> {
    get_json(&base, "/api/studio/models").await.map(|v| parse_overview(&v))
}

/// The hardware of this machine (`GET /api/studio/hardware`) — what the welcome tour says about
/// the computer (`describeComputer` of the Studio).
pub async fn fetch_hardware(base: String) -> Result<crate::tour::Hardware, String> {
    match get_json(&base, "/api/studio/hardware").await {
        Ok(v) => Ok(crate::tour::Hardware::from_json(&v)),
        Err(e) => Err(e),
    }
}

/// The same report after a bandwidth measurement (`refreshHardware(true)` of `panels.js`: the
/// *Measure memory speed* button asks for `?benchmark=true`).
pub async fn fetch_hardware_measured(base: String) -> Result<crate::tour::Hardware, String> {
    get_json(&base, "/api/studio/hardware?benchmark=true")
        .await
        .map(|v| crate::tour::Hardware::from_json(&v))
}

/// What the start screen shows: what the engine is doing right now — the setup state of a server
/// without a model, the model and the counters of its own clock (the hero of `panels.js` reads
/// them from `GET /api/studio/status`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Status {
    pub setup: bool,
    pub setup_error: String,
    /// The model that loads with the first message (`last_model` of the setup server).
    pub last_model: String,
    pub model_name: String,
    pub parameters: u64,
    pub parameter_size: String,
    pub quantization: String,
    pub max_context: u64,
    /// `model.max_sequences`, the parallel sequences the server runs.
    pub max_sequences: u64,
    /// The other names the model answers to (`model.aliases`).
    pub aliases: Vec<String>,
    /// `build_info` of the route: the version of the server and how it was built.
    pub build_info: String,
    pub uptime_secs: f64,
    pub generated_tokens_total: u64,
    pub slots_running: u64,
    /// What runs on the CPU although a GPU was chosen (`device_fallbacks` of the status, the
    /// engine's placement report; `None` while everything runs where it should).
    pub device_fallbacks: Option<Value>,
    /// The `--device` value the loaded model runs with (`model.load_options/device`, "auto" when
    /// the server chose) — what `deviceRole` of `npu.js` asks for.
    pub load_device: String,
    /// The engine's configuration as the status reports it (`config` of the route) — the two rows
    /// of the hardware card read it before they are touched.
    pub config: StatusConfig,
}

/// The engine settings the hardware card shows: the switch for repacking the weights and the
/// instruction set cap (`cpu_repack` and `cpu_tier_cap` of `data.config` in `refreshStudioStatus`).
#[derive(Debug, Clone, PartialEq)]
pub struct StatusConfig {
    /// Whether long prompts are read faster with repacked weights.
    pub cpu_repack: bool,
    /// The instruction set cap the server runs with; `auto` when it does not say.
    pub cpu_tier_cap: String,
}

impl Default for StatusConfig {
    fn default() -> Self {
        StatusConfig { cpu_repack: false, cpu_tier_cap: String::from("auto") }
    }
}

pub fn parse_status(v: &Value) -> Status {
    let config = v.get("config");
    Status {
        setup: v.get("setup").and_then(Value::as_bool).unwrap_or(false),
        setup_error: v.get("setup_error").and_then(Value::as_str).unwrap_or_default().to_string(),
        last_model: v.get("last_model").and_then(Value::as_str).unwrap_or_default().to_string(),
        model_name: v.pointer("/model/name").and_then(Value::as_str).unwrap_or_default().to_string(),
        parameters: v.pointer("/model/parameters").and_then(Value::as_u64).unwrap_or(0),
        parameter_size: v.pointer("/model/parameter_size").and_then(Value::as_str).unwrap_or_default().to_string(),
        quantization: v.pointer("/model/quantization").and_then(Value::as_str).unwrap_or_default().to_string(),
        max_context: v.pointer("/model/max_context").and_then(Value::as_u64).unwrap_or(0),
        max_sequences: v.pointer("/model/max_sequences").and_then(Value::as_u64).unwrap_or(0),
        aliases: v.pointer("/model/aliases").and_then(Value::as_array).map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect()).unwrap_or_default(),
        build_info: v.get("build_info").and_then(Value::as_str).unwrap_or_default().to_string(),
        uptime_secs: v.pointer("/metrics/uptime_secs").and_then(Value::as_f64).unwrap_or(0.0),
        generated_tokens_total: v.pointer("/metrics/generated_tokens_total").and_then(Value::as_u64).unwrap_or(0),
        slots_running: v.pointer("/metrics/slots_running").and_then(Value::as_u64).unwrap_or(0),
        device_fallbacks: v.get("device_fallbacks").cloned(),
        load_device: v
            .pointer("/model/load_options/device")
            .and_then(Value::as_str)
            .unwrap_or("auto")
            .to_string(),
        config: StatusConfig {
            cpu_repack: config
                .and_then(|c| c.get("cpu_repack"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
            // `data.config?.cpu_tier_cap || 'auto'`
            cpu_tier_cap: config
                .and_then(|c| c.get("cpu_tier_cap"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("auto")
                .to_string(),
        },
    }
}

/// The status of the engine every two seconds, the way the Studio polls it (`refreshStudioStatus`).
pub async fn fetch_status(base: String) -> Result<Status, String> {
    get_json(&base, "/api/studio/status").await.map(|v| parse_status(&v))
}

/// One note a session left for another one (the `session_note` tool of the agent; they wait in
/// `.fllm/messages.json` of the workspace — `inbox.js` of the Studio).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, Default)]
pub struct Note {
    pub id: u64,
    #[serde(default)]
    pub from: String,
    #[serde(default)]
    pub to: String,
    #[serde(default)]
    pub text: String,
}

/// The notes that wait for this chat (`GET /api/studio/agent/messages?chat=`). Without a chosen
/// folder the server answers an empty list, not an error — the page may ask before one is chosen.
pub async fn fetch_notes(base: String, chat: String) -> Result<Vec<Note>, String> {
    let value = get_json(&base, &format!("/api/studio/agent/messages?chat={}", urlencode(&chat))).await?;
    Ok(parse_notes(&value))
}

/// The `messages` list of the route's answer: missing fields are empty, not an error.
pub fn parse_notes(value: &Value) -> Vec<Note> {
    value
        .get("messages")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|n| Note {
                    id: n.get("id").and_then(Value::as_u64).unwrap_or(0),
                    from: text_of(n, "from"),
                    to: text_of(n, "to"),
                    text: text_of(n, "text"),
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Marks notes as read (`DELETE /api/studio/agent/messages` with `{ids: [...]}`).
pub async fn dismiss_notes(base: String, ids: Vec<u64>) -> Result<Vec<u64>, String> {
    let resp = reqwest::Client::new()
        .delete(format!("{base}/api/studio/agent/messages"))
        .json(&json!({ "ids": ids }))
        .send()
        .await
        .map_err(|e| format!("no server at {base}: {e}"))?;
    let status = resp.status();
    if status.is_success() {
        return Ok(ids);
    }
    let data: Value = resp.json().await.unwrap_or(Value::Null);
    let message = data.pointer("/error/message").and_then(Value::as_str).or_else(|| data.get("error").and_then(Value::as_str));
    Err(message.map(str::to_string).unwrap_or_else(|| format!("the server answered {status}")))
}

/// What a URL takes: the chat key as the Studio writes it (`encodeURIComponent`).
fn urlencode(text: &str) -> String {
    let mut out = String::new();
    for byte in text.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(byte as char),
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// The member loop of the check (`runGpuCheck` of `gpucheck.js`): every interface of the card is
/// tested in turn and all the lines land under the one card. A server that says no leaves its
/// line and the loop goes on with the next member; a server that cannot be reached ends the loop
/// with the Studio's own line for the card itself.
pub async fn gpu_check_members(
    base: String,
    card: String,
    members: Vec<String>,
) -> Vec<crate::gpucheck::GpuResult> {
    let client = reqwest::Client::new();
    let mut out = Vec::new();
    for member in members {
        let resp = match client
            .post(format!("{base}/api/studio/gpu-check"))
            .json(&json!({ "device": member }))
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                out.push(crate::gpucheck::GpuResult {
                    device: card.clone(),
                    status: String::from("error"),
                    verdict: format!("The check could not run ({e})."),
                });
                break;
            }
        };
        let status = resp.status();
        let data: Value = resp.json().await.unwrap_or(Value::Null);
        if status.is_success() {
            out.extend(crate::gpucheck::GpuResult::from_json(&data));
        } else {
            out.push(crate::gpucheck::GpuResult {
                device: member,
                status: String::from("error"),
                verdict: fail_words(&data, "The check could not run."),
            });
        }
    }
    out
}

/// One slot of the scheduler (`GET /slots`): which of them is working right now — the table of
/// *Chats answered at the same time* (`hwSlotsTableWrap` of `panels.js`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Slot {
    pub id: u64,
    pub state: String,
    /// The context the slot was started with (`n_ctx`).
    pub n_ctx: u64,
    /// The Studio reads *Running* from `next_token`: anything but null is a task.
    pub running: bool,
}

/// The answer of `/slots`: an array on its own, or under `slots`.
pub fn parse_slots(v: &Value) -> Vec<Slot> {
    let list = v.as_array().or_else(|| v.get("slots").and_then(Value::as_array));
    list.into_iter()
        .flatten()
        .map(|s| Slot {
            id: s.get("id").and_then(Value::as_u64).unwrap_or(0),
            state: text_of(s, "state"),
            n_ctx: s.get("n_ctx").and_then(Value::as_u64).unwrap_or(0),
            running: s.get("next_token").is_some_and(|t| !t.is_null()),
        })
        .collect()
}

/// The slots of the running server (`GET /slots`).
pub async fn fetch_slots(base: String) -> Result<Vec<Slot>, String> {
    get_json(&base, "/slots").await.map(|v| parse_slots(&v))
}

/// The state of the NPU for the card (`GET /api/studio/npu`); the card decides what of it shows.
pub async fn fetch_npu(base: String) -> Result<Value, String> {
    get_json(&base, "/api/studio/npu").await
}

/// `GET /api/studio/runtime`: the sandbox mode, the turbo switch, what the computer can do and
/// what the sandbox really enforces here (`load()` of `runtime.js` reads the same answer).
/// `GET /api/studio/connect?tool=`: what a coding tool needs to talk to this server, written by
/// the same code as `fllm-rs connect`.
pub async fn fetch_connect(base: String, tool: String) -> Result<crate::connect::Plan, String> {
    get_json(&base, &format!("/api/studio/connect?tool={tool}"))
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// One request of the MCP page: `mcpRequest` of `mcp.js`, which reads the message of the server
/// when it sent one and its own line when it sent none — `Request failed ({status})` — and lets a
/// server that could not be reached speak through the error of the request itself.
pub(crate) async fn mcp_request(
    base: &str,
    method: reqwest::Method,
    path: &str,
    body: Option<serde_json::Value>,
) -> Result<serde_json::Value, String> {
    let request = match body {
        Some(body) => reqwest::Client::new()
            .request(method, format!("{base}{path}"))
            .json(&body),
        None => reqwest::Client::new().request(method, format!("{base}{path}")),
    };
    let resp = request.send().await.map_err(|e| e.to_string())?;
    let status = resp.status();
    let data: serde_json::Value = resp.json().await.unwrap_or(serde_json::Value::Null);
    if status.is_success() {
        return Ok(data);
    }
    let message = data
        .pointer("/error/message")
        .and_then(serde_json::Value::as_str)
        .or_else(|| data.get("error").and_then(serde_json::Value::as_str));
    Err(message.map(str::to_string).unwrap_or_else(|| format!("Request failed ({})", status.as_u16())))
}

/// `GET /api/studio/mcp/servers`: the servers, where they are kept and the problem of that file.
pub async fn fetch_mcp(base: String) -> Result<crate::mcp::ServersAnswer, String> {
    mcp_request(&base, reqwest::Method::GET, "/api/studio/mcp/servers", None)
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `POST /api/studio/mcp/servers` with what the form holds (the answer is ignored by the page).
pub async fn save_mcp(base: String, body: serde_json::Value) -> Result<serde_json::Value, String> {
    mcp_request(&base, reqwest::Method::POST, "/api/studio/mcp/servers", Some(body)).await
}

/// `DELETE /api/studio/mcp/servers` with the name of the server.
pub async fn delete_mcp(base: String, name: String) -> Result<serde_json::Value, String> {
    mcp_request(
        &base,
        reqwest::Method::DELETE,
        "/api/studio/mcp/servers",
        Some(serde_json::json!({ "name": name })),
    )
    .await
}

/// `POST /api/studio/mcp/restart` with the name of the server.
pub async fn restart_mcp(base: String, name: String) -> Result<serde_json::Value, String> {
    mcp_request(
        &base,
        reqwest::Method::POST,
        "/api/studio/mcp/restart",
        Some(serde_json::json!({ "name": name })),
    )
    .await
}

/// `POST /api/studio/mcp/resources` for one server: what it publishes.
pub async fn mcp_resources(base: String, server: String) -> Result<crate::mcp::ResourcesAnswer, String> {
    mcp_request(
        &base,
        reqwest::Method::POST,
        "/api/studio/mcp/resources",
        Some(serde_json::json!({ "server": server })),
    )
    .await
    .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `POST /api/studio/mcp/resource` for one resource of one server: what it holds.
pub async fn mcp_resource(base: String, server: String, uri: String) -> Result<String, String> {
    let answer = mcp_request(
        &base,
        reqwest::Method::POST,
        "/api/studio/mcp/resource",
        Some(serde_json::json!({ "server": server, "uri": uri })),
    )
    .await?;
    Ok(match answer.get("content").and_then(serde_json::Value::as_str) {
        Some(content) => content.to_string(),
        None => serde_json::to_string_pretty(&answer).unwrap_or_default(),
    })
}

/// `GET /api/studio/mcp/registry?source=&q=[&cursor=]`: what the two registries offer.
pub async fn search_registry(
    base: String,
    source: String,
    query: String,
    cursor: Option<String>,
) -> Result<crate::mcp::RegistryAnswer, String> {
    let mut path = format!("/api/studio/mcp/registry?source={source}&q={}", urlencoding_lite(&query));
    if let Some(cursor) = cursor {
        path.push_str(&format!("&cursor={}", urlencoding_lite(&cursor)));
    }
    mcp_request(&base, reqwest::Method::GET, &path, None)
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `POST /api/studio/open-url`: the two links of *Find servers* ask the server to open them.
pub async fn open_url(base: String, url: String) -> Result<serde_json::Value, String> {
    mcp_request(&base, reqwest::Method::POST, "/api/studio/open-url", Some(serde_json::json!({ "url": url })))
        .await
}

/// Percent-encoding for a query, the way `URLSearchParams` of the page encodes it.
fn urlencoding_lite(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// The query of `skQuery` of `skills.js`: only the values that are there, encoded.
pub(crate) fn sk_query(pairs: &[(&str, &str)]) -> String {
    pairs
        .iter()
        .filter(|(_, v)| !v.is_empty())
        .map(|(k, v)| format!("{k}={}", urlencoding_lite(v)))
        .collect::<Vec<_>>()
        .join("&")
}

/// `GET /api/studio/skills?workspace=` — the skills and the folder they are kept in.
pub async fn fetch_skills(base: String, workspace: String) -> Result<crate::skills::SkillsAnswer, String> {
    let path = format!("/api/studio/skills?{}", sk_query(&[("workspace", &workspace)]));
    mcp_request(&base, reqwest::Method::GET, &path, None)
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `GET /api/studio/skills/read?name=&scope=&workspace=` — the text of one skill.
pub async fn read_skill(
    base: String,
    name: String,
    scope: String,
    workspace: String,
) -> Result<String, String> {
    let path = format!(
        "/api/studio/skills/read?{}",
        sk_query(&[("name", &name), ("scope", &scope), ("workspace", &workspace)])
    );
    let answer = mcp_request(&base, reqwest::Method::GET, &path, None).await?;
    Ok(answer
        .get("content")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_string())
}

/// `POST /api/studio/skills` — writing a skill (`skSave` of `skills.js`).
pub async fn write_skill(
    base: String,
    name: String,
    scope: String,
    workspace: String,
    content: String,
) -> Result<serde_json::Value, String> {
    let body = serde_json::json!({ "name": name, "scope": scope, "workspace": workspace, "content": content });
    mcp_request(&base, reqwest::Method::POST, "/api/studio/skills", Some(body)).await
}

/// `DELETE /api/studio/skills?name=&scope=&workspace=` (`skDelete`).
pub async fn delete_skill(
    base: String,
    name: String,
    scope: String,
    workspace: String,
) -> Result<serde_json::Value, String> {
    let path = format!(
        "/api/studio/skills?{}",
        sk_query(&[("name", &name), ("scope", &scope), ("workspace", &workspace)])
    );
    mcp_request(&base, reqwest::Method::DELETE, &path, None).await
}

/// `GET /api/studio/skills/library` — the skills that come with the app.
pub async fn fetch_library(base: String) -> Result<crate::skills::LibraryAnswer, String> {
    mcp_request(&base, reqwest::Method::GET, "/api/studio/skills/library", None)
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `POST /api/studio/skills/library {name}` — writing one of them into the folder.
pub async fn install_library(base: String, name: String) -> Result<serde_json::Value, String> {
    mcp_request(&base, reqwest::Method::POST, "/api/studio/skills/library", Some(serde_json::json!({ "name": name })))
        .await
}

/// `POST /api/studio/skills/import` — from a URL, and from a row of a repository.
pub async fn import_skill(base: String, url: String, name: Option<String>) -> Result<serde_json::Value, String> {
    let mut body = serde_json::json!({ "url": url });
    if let Some(name) = name {
        body["name"] = serde_json::json!(name);
    }
    mcp_request(&base, reqwest::Method::POST, "/api/studio/skills/import", Some(body)).await
}

/// `GET /api/studio/skills/github?repo=` — the skills of a repository.
pub async fn github_skills(base: String, repo: String) -> Result<crate::skills::GithubAnswer, String> {
    let path = format!("/api/studio/skills/github?repo={}", urlencoding_lite(&repo));
    mcp_request(&base, reqwest::Method::GET, &path, None)
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `GET /api/studio/skills/directory?q=&view=` — the skills.sh directory.
pub async fn directory_skills(
    base: String,
    query: String,
    view: String,
) -> Result<crate::skills::DirectoryAnswer, String> {
    let path = format!(
        "/api/studio/skills/directory?{}",
        sk_query(&[("q", &query), ("view", &view)])
    );
    mcp_request(&base, reqwest::Method::GET, &path, None)
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `POST /api/studio/skills/directory/install {id}` — installing one from there.
pub async fn directory_install(base: String, id: String) -> Result<serde_json::Value, String> {
    mcp_request(
        &base,
        reqwest::Method::POST,
        "/api/studio/skills/directory/install",
        Some(serde_json::json!({ "id": id })),
    )
    .await
}

/// `POST /api/studio/skills/directory/token {token}` — saving (or with an empty token removing)
/// the Vercel token of the directory.
pub async fn directory_token(base: String, token: String) -> Result<serde_json::Value, String> {
    mcp_request(
        &base,
        reqwest::Method::POST,
        "/api/studio/skills/directory/token",
        Some(serde_json::json!({ "token": token })),
    )
    .await
}

/// `GET /api/studio/schedule` — the tasks and whether the clock of the server runs.
pub async fn fetch_schedule(base: String) -> Result<crate::skills::ScheduleAnswer, String> {
    mcp_request(&base, reqwest::Method::GET, "/api/studio/schedule", None)
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `POST /api/studio/schedule` — a new task or a changed one (`scSave`).
pub async fn save_schedule(
    base: String,
    body: serde_json::Value,
) -> Result<serde_json::Value, String> {
    mcp_request(&base, reqwest::Method::POST, "/api/studio/schedule", Some(body)).await
}

/// `DELETE /api/studio/schedule?id=`.
pub async fn delete_schedule(base: String, id: String) -> Result<serde_json::Value, String> {
    let path = format!("/api/studio/schedule?{}", sk_query(&[("id", &id)]));
    mcp_request(&base, reqwest::Method::DELETE, &path, None).await
}

/// `POST /api/studio/schedule/run {id}` — *Run now*.
pub async fn run_schedule(base: String, id: String) -> Result<serde_json::Value, String> {
    mcp_request(
        &base,
        reqwest::Method::POST,
        "/api/studio/schedule/run",
        Some(serde_json::json!({ "id": id })),
    )
    .await
}

/// `GET /api/studio/schedule/results?id=` — what a task answered the last times.
pub async fn schedule_results(base: String, id: String) -> Result<crate::skills::ResultsAnswer, String> {
    let path = format!("/api/studio/schedule/results?{}", sk_query(&[("id", &id)]));
    mcp_request(&base, reqwest::Method::GET, &path, None)
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `GET /api/studio/schedule/check?when=` — whether a schedule means what it says, and when the
/// first runs would be (`scCheckWhen`; a request that failed gives the same line the page gives).
pub async fn check_schedule(base: String, when: String) -> Result<crate::skills::CheckAnswer, String> {
    let path = format!("/api/studio/schedule/check?{}", sk_query(&[("when", &when)]));
    match mcp_request(&base, reqwest::Method::GET, &path, None).await {
        Ok(v) => serde_json::from_value(v).map_err(|e| e.to_string()),
        Err(e) => Ok(crate::skills::CheckAnswer { ok: false, next: Vec::new(), error: Some(e) }),
    }
}

/// `GET /api/studio/learn?workspace=` — what waits for a decision and when it last ran.
pub async fn learn_overview(base: String, workspace: String) -> Result<crate::skills::LearnOverview, String> {
    let path = format!("/api/studio/learn?{}", sk_query(&[("workspace", &workspace)]));
    mcp_request(&base, reqwest::Method::GET, &path, None)
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `GET /api/studio/learn/log?limit=` — every automatic change with its time and its diff.
pub async fn learn_log(base: String) -> Result<crate::skills::LearnLog, String> {
    mcp_request(&base, reqwest::Method::GET, "/api/studio/learn/log?limit=40", None)
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `GET /api/studio/learn/skills?workspace=` — the skills as the learning loop saw them.
pub async fn learn_skills(base: String, workspace: String) -> Result<crate::skills::LearnSkills, String> {
    let path = format!("/api/studio/learn/skills?{}", sk_query(&[("workspace", &workspace)]));
    mcp_request(&base, reqwest::Method::GET, &path, None)
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `POST /api/studio/learn/skills` — Improve now, Approve, Reject and Roll back.
pub async fn learn_skill_action(base: String, body: serde_json::Value) -> Result<serde_json::Value, String> {
    mcp_request(&base, reqwest::Method::POST, "/api/studio/learn/skills", Some(body)).await
}

/// `POST /api/studio/learn/undo {id}` — taking back an automatic change.
pub async fn learn_undo(base: String, id: String) -> Result<serde_json::Value, String> {
    mcp_request(&base, reqwest::Method::POST, "/api/studio/learn/undo", Some(serde_json::json!({ "id": id }))).await
}

/// `POST /api/studio/learn/consolidate {workspace}` — *Consolidate now*.
pub async fn learn_consolidate(base: String, workspace: String) -> Result<serde_json::Value, String> {
    mcp_request(
        &base,
        reqwest::Method::POST,
        "/api/studio/learn/consolidate",
        Some(serde_json::json!({ "workspace": workspace })),
    )
    .await
}

/// `GET /api/studio/embeddings`: the address of the embeddings server and whether the document
/// search reaches it with it (`route_status`).
pub async fn fetch_embed(base: String) -> Result<crate::search::EmbedConfig, String> {
    get_json(&base, "/api/studio/embeddings")
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// A GET whose answer must be JSON but whose status the page does not look at: `refresh()` of
/// `plugins.js` and `load()` of `hooks.js` read whatever came and only fail when the answer was
/// not an answer at all.
pub(crate) async fn get_json_any(base: &str, path: &str) -> Result<Value, String> {
    let resp = match reqwest::get(format!("{base}{path}")).await {
        Ok(resp) => resp,
        Err(e) => return Err(format!("no server at {base}: {e}")),
    };
    resp.json::<Value>().await.map_err(|e| e.to_string())
}

/// `GET /api/studio/plugins` — the list and the folder the pane reads once when it is built
/// (`refresh()` of `plugins.js`).
pub async fn fetch_plugins(base: String) -> Result<crate::plugins::PluginsAnswer, String> {
    get_json_any(&base, "/api/studio/plugins")
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `POST /api/studio/plugins` — the absolute path of a folder, or the address of a repository
/// with its branch. The page reads the answer only for its errors and asks for the list again
/// when it worked (`refresh()` after the install of `plugins.js`).
pub async fn post_plugins(base: String, body: Value, fallback: &'static str) -> Result<Value, String> {
    post_fallback(&base, "/api/studio/plugins", body, fallback).await
}

/// `GET /api/studio/hooks` — the list the pane reads when it is built and on **Reload**
/// (`load()` of `hooks.js`).
pub async fn fetch_hooks(base: String) -> Result<crate::hooks::HooksAnswer, String> {
    get_json_any(&base, "/api/studio/hooks")
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `POST /api/studio/hooks` — writing the draft of the card.
pub async fn save_hooks(base: String, hooks: Value) -> Result<Value, String> {
    post_fallback(&base, "/api/studio/hooks", serde_json::json!({ "hooks": hooks }), "Could not save.").await
}

/// The two requests of the **Test** button (`test()` of `hooks.js`): the draft is written first,
/// so the server runs exactly what is on screen, then the sample is run against the event. The
/// answer is read whatever status came — the page checks none (`apiFetch` does not throw on one).
pub async fn hooks_test(base: String, hooks: Value, body: Value) -> Result<Value, String> {
    let client = reqwest::Client::new();
    match client
        .post(format!("{base}/api/studio/hooks"))
        .json(&serde_json::json!({ "hooks": hooks }))
        .send()
        .await
    {
        Ok(_) => {}
        // the page stops at a request that could not be made at all
        Err(e) => return Err(e.to_string()),
    }
    let resp = client
        .post(format!("{base}/api/studio/hooks/test"))
        .json(&body)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    resp.json::<Value>().await.map_err(|e| e.to_string())
}

/// `GET /api/studio/agents[?workspace=]` — the list, read when the pane is built and every time
/// it is shown again (`load()` of `agents.js`).
pub async fn fetch_agents(base: String, workspace: String) -> Result<crate::agents::AgentsAnswer, String> {
    let path = if workspace.is_empty() {
        "/api/studio/agents".to_string()
    } else {
        format!("/api/studio/agents?{}", sk_query(&[("workspace", &workspace)]))
    };
    // a status the page does not like is thrown as `the server answered with error {status}`,
    // which is the first thing the catch of `load()` puts in front of its own words
    let resp = match reqwest::get(format!("{base}{path}")).await {
        Ok(resp) => resp,
        Err(e) => return Err(format!("no server at {base}: {e}")),
    };
    let status = resp.status();
    let data: Value = resp.json().await.unwrap_or(Value::Null);
    if !status.is_success() {
        return Err(format!("the server answered with error {}", status.as_u16()));
    }
    serde_json::from_value(data).map_err(|e| e.to_string())
}

/// `GET /api/studio/agent/tools` — the tools a sub-agent may be given. The answer is an array or
/// `{"tools": [...]}`, and each entry keeps its name and its permission (what the form needs of
/// it); anything the server does not name is left to the list, which skips it.
pub async fn fetch_agent_tools(base: String) -> Result<Vec<crate::agents::Tool>, String> {
    let value = get_json(&base, "/api/studio/agent/tools").await?;
    let list = match &value {
        Value::Array(_) => value.clone(),
        other => other.get("tools").cloned().unwrap_or(Value::Array(Vec::new())),
    };
    let mut tools = Vec::new();
    if let Some(items) = list.as_array() {
        for item in items {
            // the page reads `t.function || t`, so both shapes of an answer are one
            let source = item.get("function").unwrap_or(item);
            let name = source
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let permission = item
                .get("permission")
                .and_then(Value::as_str)
                .or_else(|| source.get("permission").and_then(Value::as_str))
                .unwrap_or("command")
                .to_string();
            tools.push(crate::agents::Tool { name, permission });
        }
    }
    Ok(tools)
}

/// `POST /api/studio/agents` — writing one sub-agent.
pub async fn post_agent(base: String, body: Value) -> Result<Value, String> {
    post_fallback(&base, "/api/studio/agents", body, "The sub-agent could not be saved.").await
}

/// `DELETE /api/studio/agents?name=&scope=&workspace=` — the workspace is only part of the
/// question when a folder is open (`remove` of `agents.js`).
pub async fn delete_agent(base: String, name: String, scope: String, workspace: String) -> Result<Value, String> {
    let path = format!(
        "/api/studio/agents?{}",
        sk_query(&[
            ("name", &name),
            ("scope", &scope),
            ("workspace", &workspace),
        ])
    );
    delete_json(&base, &path, serde_json::json!({}), "The sub-agent could not be deleted.").await
}

/// The chat answer of the **Run the sample** button (`tryIt` of `agents.js`): the words to show,
/// whatever status came — and the error of a request that could not be made at all, which the
/// page's catch puts in front of with *The sample could not run: *.
pub async fn agent_try(base: String, model: String, system: String, job: String) -> Result<String, String> {
    let resp = match reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "model": model,
            "stream": false,
            "temperature": 0.3,
            "max_tokens": 400,
            "x_fllm_clamp_max_tokens": true,
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": job },
            ],
        }))
        .send()
        .await
    {
        Ok(resp) => resp,
        Err(e) => return Err(e.to_string()),
    };
    let status = resp.status();
    let data: Value = resp.json().await.unwrap_or(Value::Null);
    if !status.is_success() {
        // `data.error.message || The server answered with error {status}.`
        let fallback = format!("The server answered with error {}.", status.as_u16());
        return Ok(fail_words(&data, &fallback));
    }
    let content = data
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if content.is_empty() {
        Ok("(no answer)".to_string())
    } else {
        Ok(content.to_string())
    }
}

/// `DELETE /api/studio/plugins` — taking one plugin and everything it contributes away.
pub async fn delete_plugins(base: String, name: String) -> Result<Value, String> {
    delete_json(&base, "/api/studio/plugins", serde_json::json!({ "name": name }), "Could not remove it.").await
}

/// The dialog of `confirmDialog` in `core.js`: the question, then **Cancel** on the left and
/// **OK** on the right (`btn btn-primary`).
pub fn confirm_window<'a>(t: Tokens, message: String, ok: Message, cancel: Message) -> Element<'a, Message> {
    let window = container(
        column![
            text(message).size(14),
            row![
                Space::new().width(Length::Fill),
                button(text("Cancel").size(13))
                    .on_press(cancel)
                    .padding([6, 12])
                    .style(theme::ghost_button(t)),
                button(text("OK").size(13))
                    .on_press(ok)
                    .padding([6, 12])
                    .style(theme::primary_button(t)),
            ]
            .spacing(8),
        ]
        .spacing(16),
    )
    .padding(20)
    .width(Length::Fixed(460.0))
    .style(move |theme: &iced::Theme| {
        let palette = theme.extended_palette();
        container::Style {
            background: Some(iced::Background::Color(palette.background.base.color)),
            border: iced::border::rounded(12),
            ..Default::default()
        }
    });
    iced::widget::container(iced::widget::opaque(window))
        .center_x(Length::Fill)
        .center_y(Length::Fill)
        .width(Length::Fill)
        .height(Length::Fill)
        .padding(24)
        .into()
}

/// `POST /api/studio/embeddings` with what the box holds; the answer is the status again. The
/// fallback is the one `save()` of `rag.js` writes when the server sent nothing.
pub async fn save_embed(base: String, url: String) -> Result<crate::search::EmbedConfig, String> {
    post_fallback(
        &base,
        "/api/studio/embeddings",
        serde_json::json!({ "url": url }),
        "Could not save it.",
    )
    .await
    .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `POST /api/studio/embed` with the two sentences of the *Test* button of the embeddings card.
pub async fn test_embed(base: String) -> Result<crate::search::Vectors, String> {
    post_fallback(
        &base,
        "/api/studio/embed",
        serde_json::json!({ "input": ["the quick brown fox", "a fast brown fox"] }),
        "The server did not answer.",
    )
    .await
    .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `GET /api/studio/search/engines`: the engines as they are stored and where they are kept.
pub async fn fetch_engines(base: String) -> Result<crate::search::EngineAnswer, String> {
    get_json(&base, "/api/studio/search/engines")
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `POST /api/studio/search/engines` with the list as the buttons leave it; the answer carries
/// the engines again (`saveEngines` of `searchengines.js`).
pub async fn save_engines(
    base: String,
    engines: Vec<crate::search::Engine>,
) -> Result<crate::search::EngineAnswer, String> {
    post_fallback(
        &base,
        "/api/studio/search/engines",
        serde_json::json!({ "engines": engines }),
        "Could not save the engines.",
    )
    .await
    .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `POST /api/studio/search` with the one query the *Test a search* button always sends. The page
/// writes two different lines: what the server said when it answered with an error, and
/// `The search failed: ...` when it could not be reached — which is the one `post` words with the
/// prefix it matches here.
pub async fn test_search(base: String) -> Result<crate::search::TestAnswer, String> {
    let body = serde_json::json!({ "query": "rust axum middleware", "limit": 3 });
    match post(&base, "/api/studio/search", body).await {
        Ok(v) => serde_json::from_value(v).map_err(|e| e.to_string()),
        Err(e) if e.starts_with("no server at") => Err(format!("The search failed: {e}")),
        Err(e) => Err(e),
    }
}

pub async fn fetch_runtime(base: String) -> Result<crate::runtime::Status, String> {
    get_json(&base, "/api/studio/runtime")
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// `POST /api/studio/runtime`: one of `{sandbox, turbo, computer_use, computer_rate,
/// computer_max_steps}`; the answer is the status again. A failure reads the way `save()` of
/// `runtime.js` writes it: the message of the server, or `Could not save it.` when it sent none.
pub async fn post_runtime(base: String, body: Value) -> Result<crate::runtime::Status, String> {
    post_fallback(&base, "/api/studio/runtime", body, "Could not save it.")
        .await
        .and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string()))
}

/// The error words of a request whose failures must read the way the Studio writes them: what the
/// server sent in `error.message` (or `error`), and `fallback` when it sent nothing at all.
pub(crate) fn fail_words(data: &Value, fallback: &str) -> String {
    data.pointer("/error/message")
        .and_then(Value::as_str)
        .or_else(|| data.get("error").and_then(Value::as_str))
        .map(str::to_string)
        .unwrap_or_else(|| fallback.to_string())
}

/// A POST whose failures read like the Studio's own: the message of the server when it sent one,
/// `fallback` when it sent none — and when the server could not be reached at all
/// (`npuSetupAction` of `npu.js` shows `The NPU action failed.` for every failure but a message).
pub(crate) async fn post_fallback(base: &str, path: &str, body: Value, fallback: &str) -> Result<Value, String> {
    let resp = match reqwest::Client::new()
        .post(format!("{base}{path}"))
        .json(&body)
        .send()
        .await
    {
        Ok(r) => r,
        Err(_) => return Err(fallback.to_string()),
    };
    let status = resp.status();
    let data: Value = resp.json().await.unwrap_or(Value::Null);
    if status.is_success() {
        return Ok(data);
    }
    Err(fail_words(&data, fallback))
}

/// A DELETE whose failures read the way the POSTs of the window do: the message of the server,
/// `fallback` when it sent none (`fail_words` above).
pub(crate) async fn delete_json(base: &str, path: &str, body: Value, fallback: &str) -> Result<Value, String> {
    let resp = match reqwest::Client::new().delete(format!("{base}{path}")).json(&body).send().await {
        Ok(r) => r,
        Err(_) => return Err(fallback.to_string()),
    };
    let status = resp.status();
    let data: Value = resp.json().await.unwrap_or(Value::Null);
    if status.is_success() {
        return Ok(data);
    }
    Err(fail_words(&data, fallback))
}

/// Writes one engine setting (`POST /api/studio/config`) — the *Processor feature limit* select and
/// the *Faster reading of long prompts* switch of the hardware card.
pub async fn post_config(base: String, body: Value) -> Result<Value, String> {
    post(&base, "/api/studio/config", body).await
}

/// Runs the processor's own check (`POST /api/studio/selftest-cpu`) — the report the card
/// *Processor check* draws (`btnRunSimdSelftest` of `listeners-panels.js`).
pub async fn selftest_cpu(base: String) -> Result<crate::gpucheck::Selftest, String> {
    post(&base, "/api/studio/selftest-cpu", json!({}))
        .await
        .map(|v| crate::gpucheck::Selftest::from_json(&v))
}

/// The speed test: one short answer with the loaded model, read for its timings. The prompt and
/// the request are the ones of `btnSpeedTest` in `models.js`.
pub async fn speed_test(base: String, model: String) -> Result<Value, String> {
    let text = "The quick brown fox jumps over the lazy dog. ".repeat(24);
    post_fallback(
        &base,
        "/v1/chat/completions",
        json!({
            "model": model,
            "stream": false,
            "temperature": 0,
            "max_tokens": 64,
            "messages": [{ "role": "user", "content": format!("{text}\nNow write a short story about a fox.") }],
        }),
        "The test failed.",
    )
    .await
}

/// The line under the speed test's button (`btnSpeedTest` of `models.js`): what the answer weighed,
/// how fast it was read and written, and which device did it. The device name is the one of the
/// automatic choice when the server picked it, the device value itself otherwise.
pub fn speed_test_line(
    timings: &Value,
    load_device: &str,
    devices: &[crate::tour::Device],
    auto_choice: &str,
) -> String {
    let number = |key: &str| -> f64 {
        match timings.get(key) {
            Some(Value::String(s)) => s.parse::<f64>().unwrap_or(0.0),
            other => other.and_then(Value::as_f64).unwrap_or(0.0),
        }
    };
    // `(Number(value) > 0 ? … : 'too short to measure')`
    let rate = |value: f64| {
        if value > 0.0 {
            // `Number(value).toFixed(1)`: half away from the zero, before Rust's own rounding
            let tenth = (value * 10.0).round() / 10.0;
            format!("{tenth:.1} tokens per second")
        } else {
            String::from("too short to measure")
        }
    };
    // `nf`: `Number(n || 0).toLocaleString('en-US')`
    let count = |value: f64| {
        if value.is_finite() && value > 0.0 {
            crate::app::group(value.round() as u64)
        } else {
            String::from("0")
        }
    };
    let device = if load_device.is_empty() { "auto" } else { load_device };
    let found = if device == "auto" {
        devices.iter().find(|d| d.id == auto_choice).map(|d| d.name.clone())
    } else {
        Some(device.to_string())
    };
    let name = found.filter(|s| !s.is_empty()).unwrap_or_else(|| device.to_string());
    format!(
        "Reading the prompt: {} ({} tokens). Writing the answer: {} ({} tokens). Device: {}.",
        rate(number("prompt_per_second")),
        count(number("prompt_n")),
        rate(number("predicted_per_second")),
        count(number("predicted_n")),
        name
    )
}

/// The NPU setup actions (`npuSetupAction` of `npu.js`): `install` and `cancel` are a POST, an
/// empty action takes the runtime away (the DELETE behind *Remove the runtime*).
pub async fn npu_setup(base: String, action: &'static str) -> Result<Value, String> {
    const FALLBACK: &str = "The NPU action failed.";
    if action.is_empty() {
        let resp = match reqwest::Client::new()
            .delete(format!("{base}/api/studio/npu/setup"))
            .send()
            .await
        {
            Ok(r) => r,
            Err(_) => return Err(String::from(FALLBACK)),
        };
        let status = resp.status();
        let data: Value = resp.json().await.unwrap_or(Value::Null);
        return if status.is_success() {
            Ok(data)
        } else {
            Err(fail_words(&data, FALLBACK))
        };
    }
    post_fallback(&base, "/api/studio/npu/setup", json!({ "action": action }), FALLBACK).await
}

/// The state of the AMD NPU card (`GET /api/studio/npu/amd`).
pub async fn fetch_amd_npu(base: String) -> Result<Value, String> {
    get_json(&base, "/api/studio/npu/amd").await
}

/// One action of the AMD NPU card (`amdNpuAction` of `amdnpu.js`): start, stop, pull,
/// cancel_pull — always with the model the list holds.
pub async fn amd_npu_action(
    base: String,
    action: &'static str,
    model: String,
) -> Result<Value, String> {
    post_fallback(
        &base,
        "/api/studio/npu/amd",
        json!({ "action": action, "model": model }),
        "The NPU action failed.",
    )
    .await
}

/// The prices per million tokens the user entered (`GET /api/studio/prices`).
pub async fn fetch_prices(base: String) -> Result<Vec<crate::usage::Price>, String> {
    get_json(&base, "/api/studio/prices").await.map(|v| parse_prices(&v))
}

/// Writes the price rows back (`POST /api/studio/prices`) and returns what the server kept.
pub async fn save_prices(base: String, prices: Vec<crate::usage::Price>) -> Result<Vec<crate::usage::Price>, String> {
    post(&base, "/api/studio/prices", json!({ "prices": prices }))
        .await
        .map(|v| parse_prices(&v))
}

fn parse_prices(v: &Value) -> Vec<crate::usage::Price> {
    v.get("prices")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|r| {
            let mut price = crate::usage::Price {
                pattern: text_of(r, "pattern"),
                input_per_million: r.get("input_per_million").and_then(Value::as_f64).unwrap_or(0.0),
                output_per_million: r.get("output_per_million").and_then(Value::as_f64).unwrap_or(0.0),
                note: text_of(r, "note"),
                input_text: String::new(),
                output_text: String::new(),
            };
            price.refresh_text();
            price
        })
        .filter(|p| !p.pattern.is_empty())
        .collect()
}

pub async fn fetch_downloads(base: String) -> Result<Vec<Download>, String> {
    get_json(&base, "/api/studio/models/progress").await.map(|v| parse_downloads(&v))
}

pub async fn load(base: String, reference: String) -> Result<String, String> {
    post(&base, "/api/studio/models/load", json!({ "model": reference })).await.map(|_| reference)
}

pub async fn load_with_options(base: String, reference: String, options: Option<Value>) -> Result<String, String> {
    let body = match options {
        Some(opts) => json!({ "model": reference, "options": opts }),
        None => json!({ "model": reference }),
    };
    post(&base, "/api/studio/models/load", body).await.map(|_| reference)
}

pub async fn auto_tune(base: String, model: String) -> Result<(Value, String), String> {
    let v = post(&base, "/api/studio/models/autotune", json!({ "model": model })).await?;
    let opts = v.get("options").cloned().unwrap_or_else(|| json!({}));
    let reason = v.get("reason").and_then(Value::as_str).unwrap_or("Matched hardware memory.").to_owned();
    Ok((opts, reason))
}

pub async fn start_convert(base: String, source: String, output: String, quant: String, spec_head: String) -> Result<String, String> {
    let mut body = json!({ "source": source, "overwrite": true });
    if !output.trim().is_empty() {
        body["output"] = json!(output.trim());
    }
    if !quant.trim().is_empty() {
        body["quant"] = json!(quant.trim());
    }
    if !spec_head.trim().is_empty() {
        body["spec_head"] = json!(spec_head.trim());
    }
    let v = post(&base, "/api/studio/models/convert", body).await?;
    Ok(v.get("status").and_then(Value::as_str).unwrap_or("started").to_owned())
}

pub async fn poll_convert(base: String) -> Result<Value, String> {
    get_json(&base, "/api/studio/models/convert/status").await
}

pub fn update_tools(s: &mut ModelsState, base: &str, msg: ModelsToolMsg) -> iced::Task<Message> {
    let opt_str = |v: &Value, k: &str| -> String {
        match v.get(k) {
            Some(Value::String(st)) => st.clone(),
            Some(Value::Number(n)) => n.to_string(),
            _ => String::new(),
        }
    };
    match msg {
        ModelsToolMsg::ToggleOptions => { s.show_options = !s.show_options; iced::Task::none() }
        ModelsToolMsg::OptField(k, v) => {
            match k {
                "context" => s.opts.context = v,
                "gpu_layers" => s.opts.gpu_layers = v,
                "threads" => s.opts.threads = v,
                "kv_cache_type" => s.opts.kv_cache_type = v,
                "device" => s.opts.device = v,
                "speculative" => s.opts.speculative = v,
                "draft_model" => s.opts.draft_model = v,
                "lora" => s.opts.lora = v,
                "max_seqs" => s.opts.max_seqs = v,
                "gpu_memory_utilization" => s.opts.gpu_memory_utilization = v,
                "tensor_parallel" => s.opts.tensor_parallel = v,
                "expert_cache_mb" => s.opts.expert_cache_mb = v,
                "direct_load" => s.opts.direct_load = v,
                "npu_mode" => s.opts.npu_mode = v,
                "speculative_tokens" => s.opts.speculative_tokens = v,
                "speculative_window" => s.opts.speculative_window = v,
                "multi_step" => s.opts.multi_step = v,
                _ => {}
            }
            iced::Task::none()
        }
        ModelsToolMsg::ResetOptions => { s.opts = LoadOptionsDraft::default(); iced::Task::none() }
        ModelsToolMsg::HfQuery(v) => { s.hf_query = v; iced::Task::none() }
        ModelsToolMsg::HfSearch => {
            if s.hf_searching || s.hf_query.trim().is_empty() { return iced::Task::none(); }
            s.hf_searching = true;
            s.hf_search_note = None;
            iced::Task::perform(search_hf(base.to_owned(), s.hf_query.clone()), |r| Message::ModelsTool(ModelsToolMsg::HfSearched(r)))
        }
        ModelsToolMsg::HfSearched(r) => {
            s.hf_searching = false;
            match r {
                Ok(h) => { s.hf_search_note = h.is_empty().then(|| "Nothing with GGUF files found for this search.".to_string()); s.hf_hits = h; }
                Err(e) => { s.hf_hits.clear(); s.hf_search_note = Some(e); }
            }
            iced::Task::none()
        }
        ModelsToolMsg::HfUse(id) => {
            s.local_path = id.clone();
            iced::Task::done(Message::Mp(crate::modelpicker::MpMsg::Open(id)))
        }
        ModelsToolMsg::AskDelete(name, reference, where_) => { s.delete_ask = Some((name, reference, where_)); iced::Task::none() }
        ModelsToolMsg::CancelDelete => { s.delete_ask = None; iced::Task::none() }
        ModelsToolMsg::ConfirmDelete => {
            let Some((_, reference, where_)) = s.delete_ask.take() else { return iced::Task::none() };
            iced::Task::perform(delete_model(base.to_owned(), where_, reference), |r| Message::ModelsTool(ModelsToolMsg::Deleted(r)))
        }
        ModelsToolMsg::Deleted(r) => {
            match r {
                Ok(()) => { s.error = None; iced::Task::perform(fetch_overview(base.to_owned()), Message::OverviewLoaded) }
                Err(e) => { s.error = Some(e); iced::Task::none() }
            }
        }
        ModelsToolMsg::Estimate => {
            if s.estimate_busy { return iced::Task::none(); }
            let model = s.overview.loaded.clone()
                .or_else(|| s.overview.installed.first().map(|m| m.reference.clone()))
                .unwrap_or_default();
            if model.is_empty() {
                s.opts.tune_note = Some("There is no model on this computer to estimate yet.".into());
                return iced::Task::none();
            }
            s.estimate_busy = true;
            iced::Task::perform(crate::modelpicker::inspect(base.to_owned(), model), |r| Message::ModelsTool(ModelsToolMsg::Estimated(r.map(Box::new))))
        }
        ModelsToolMsg::Estimated(r) => {
            s.estimate_busy = false;
            match r {
                Ok(f) if f.ok => s.estimate_facts = Some(*f),
                Ok(f) => { s.estimate_facts = None; s.opts.tune_note = Some(if f.problem.is_empty() { "The model could not be inspected.".into() } else { f.problem }); }
                Err(e) => { s.estimate_facts = None; s.opts.tune_note = Some(e); }
            }
            iced::Task::none()
        }
        ModelsToolMsg::AutoTune => {
            if s.opts.tune_busy { return iced::Task::none(); }
            s.opts.tune_busy = true;
            s.opts.tune_note = None;
            let model = s.overview.loaded.clone()
                .or_else(|| s.overview.installed.first().map(|m| m.reference.clone()))
                .unwrap_or_default();
            iced::Task::perform(auto_tune(base.to_owned(), model), |r| Message::ModelsTool(ModelsToolMsg::AutoTuneDone(r)))
        }
        ModelsToolMsg::AutoTuneDone(Ok((v, reason))) => {
            s.opts.tune_busy = false;
            s.opts.tune_note = Some(reason);
            s.opts.device = opt_str(&v, "device");
            s.opts.gpu_layers = opt_str(&v, "gpu_layers");
            s.opts.kv_cache_type = opt_str(&v, "kv_cache_type");
            s.opts.context = opt_str(&v, "context");
            s.opts.max_seqs = opt_str(&v, "max_seqs");
            s.opts.threads = opt_str(&v, "threads");
            s.opts.speculative = opt_str(&v, "speculative");
            s.opts.gpu_memory_utilization = opt_str(&v, "gpu_memory_utilization");
            s.opts.tensor_parallel = opt_str(&v, "tensor_parallel");
            iced::Task::none()
        }
        ModelsToolMsg::AutoTuneDone(Err(e)) => {
            s.opts.tune_busy = false;
            s.opts.tune_note = Some(e);
            iced::Task::none()
        }
        ModelsToolMsg::ToggleConvert => { s.show_convert = !s.show_convert; iced::Task::none() }
        ModelsToolMsg::ConvField(k, v) => {
            match k {
                "source" => s.convert.source = v,
                "output" => s.convert.output = v,
                "quant" => s.convert.quant = v,
                "spec_head" => s.convert.spec_head = v,
                _ => {}
            }
            iced::Task::none()
        }
        ModelsToolMsg::PickField(field, kind) => {
            iced::Task::perform(crate::modelpicker::pick(base.to_owned(), kind), move |r| {
                Message::ModelsTool(ModelsToolMsg::FieldPicked(field, r))
            })
        }
        ModelsToolMsg::FieldPicked(field, Ok(Some(path))) => {
            match field {
                "draft_model" => s.opts.draft_model = path,
                "lora" => s.opts.lora = path,
                "source" => s.convert.source = path,
                _ => {}
            }
            iced::Task::none()
        }
        ModelsToolMsg::FieldPicked(_, Ok(None)) => iced::Task::none(),
        ModelsToolMsg::FieldPicked(_, Err(e)) => {
            s.error = Some(e);
            iced::Task::none()
        }
        ModelsToolMsg::StartConvert => {
            if s.convert.busy || s.convert.source.trim().is_empty() { return iced::Task::none(); }
            s.convert.busy = true;
            s.convert.error = None;
            s.convert.status = Some("Starting…".into());
            iced::Task::perform(
                start_convert(base.to_owned(), s.convert.source.clone(), s.convert.output.clone(), s.convert.quant.clone(), s.convert.spec_head.clone()),
                |r| Message::ModelsTool(ModelsToolMsg::ConvertStarted(r)),
            )
        }
        ModelsToolMsg::ConvertStarted(Ok(st)) => {
            s.convert.status = Some(st);
            iced::Task::perform(poll_convert(base.to_owned()), |r| Message::ModelsTool(ModelsToolMsg::ConvertPolled(r)))
        }
        ModelsToolMsg::ConvertStarted(Err(e)) => {
            s.convert.busy = false;
            s.convert.error = Some(e);
            iced::Task::none()
        }
        ModelsToolMsg::PollConvert => {
            iced::Task::perform(poll_convert(base.to_owned()), |r| Message::ModelsTool(ModelsToolMsg::ConvertPolled(r)))
        }
        ModelsToolMsg::ConvertPolled(Ok(v)) => {
            let running = v["running"].as_bool().unwrap_or(false);
            let status = v["status"].as_str().unwrap_or("idle");
            let mb = v["bytes_written"].as_u64().unwrap_or(0) / (1024 * 1024);
            let tensors = v["tensors"].as_u64().unwrap_or(0);
            let out = v["output"].as_str().unwrap_or("");
            s.convert.busy = running;
            s.convert.error = v["error"].as_str().map(str::to_owned);
            s.convert.status = Some(format!("{status} · {tensors} tensors · {mb} MB{}", if out.is_empty() { String::new() } else { format!(" -> {out}") }));
            iced::Task::none()
        }
        ModelsToolMsg::ConvertPolled(Err(e)) => {
            s.convert.busy = false;
            s.convert.error = Some(e);
            iced::Task::none()
        }
    }
}

pub async fn unload(base: String) -> Result<String, String> {
    post(&base, "/api/studio/models/unload", json!({})).await.map(|_| String::new())
}

pub async fn pull(base: String, model: String, quant: String) -> Result<String, String> {
    post(&base, "/api/studio/models/pull", json!({ "model": model, "quant": quant })).await.map(|_| model)
}

pub async fn download_action(base: String, id: u64, action: &'static str) -> Result<String, String> {
    post(&base, "/api/studio/models/downloads", json!({ "id": id, "action": action })).await.map(|_| String::new())
}

// ---- the page --------------------------------------------------------------------------------------------------------------------

pub(crate) fn bold() -> Font {
    Font { weight: iced::font::Weight::Semibold, ..UI_FONT }
}

pub(crate) fn card<'a>(t: Tokens, title: &'a str, body: Element<'a, Message>) -> Element<'a, Message> {
    container(column![text(title).size(13).font(bold()).color(t.fg_soft), body].spacing(12))
        .padding(16)
        .width(Length::Fill)
        .style(theme::card(t, theme::R_LG, false))
        .into()
}

pub(crate) fn line<'a>(t: Tokens, title: String, detail: String, action: Element<'a, Message>) -> Element<'a, Message> {
    row![
        column![text(title).size(14).font(Font::MONOSPACE), text(detail).size(12).color(t.muted)].spacing(2).width(Length::Fill),
        action
    ]
    .spacing(12)
    .align_y(Alignment::Center)
    .into()
}

pub(crate) fn small_button<'a>(t: Tokens, label: &'a str, message: Option<Message>, primary: bool) -> Element<'a, Message> {
    let b = button(text(label).size(13)).on_press_maybe(message).padding([5, 14]);
    if primary {
        b.style(theme::primary_button(t)).into()
    } else {
        b.style(theme::secondary_button(t)).into()
    }
}

/// A hairline between two rows of a list.
pub(crate) fn rule<'a>(t: Tokens) -> Element<'a, Message> {
    container(Space::new()).width(Length::Fill).height(1).style(move |_| container::Style { background: Some(iced::Background::Color(t.separator)), ..Default::default() }).into()
}

fn quant_chip<'a>(t: Tokens, entry: &'a str, quant: &'a str, selected: bool, fits: bool) -> Element<'a, Message> {
    button(text(quant).size(11))
        .on_press(Message::PickQuant(entry.to_string(), quant.to_string()))
        .padding([2, 8])
        .style(move |_, status| {
            let hovered = matches!(status, button::Status::Hovered | button::Status::Pressed);
            button::Style {
                background: Some(iced::Background::Color(if selected { t.primary_soft } else if hovered { t.fill_hover } else { t.fill })),
                text_color: if selected { t.primary } else if fits { t.fg_soft } else { t.muted },
                border: iced::border::rounded(999),
                ..Default::default()
            }
        })
        .into()
}

pub fn page<'a>(s: &'a ModelsState, t: Tokens, nothing_loaded: bool) -> Element<'a, Message> {
    let mut content = column![container(text("Models").size(26).font(bold())).padding(Padding { top: 14.0, right: 0.0, bottom: 4.0, left: 2.0 })].spacing(14);
    if nothing_loaded {
        content = content.push(text("No model is loaded. Pick one below to start chatting.").size(14).color(t.fg_soft));
    }
    if let Some(error) = &s.error {
        content = content.push(text(error.as_str()).size(13).color(t.danger));
    }

    // what runs now
    let loaded: Element<'_, Message> = match &s.overview.loaded {
        Some(name) => line(
            t,
            name.clone(),
            if s.overview.loaded_detail.is_empty() { "loaded".to_string() } else { s.overview.loaded_detail.clone() },
            small_button(t, if s.busy.is_some() { "Working…" } else { "Unload" }, s.busy.is_none().then_some(Message::UnloadModel), false),
        ),
        None => text("Nothing is loaded.").size(13).color(t.muted).into(),
    };
    content = content.push(card(t, "Loaded", loaded));

    // downloads
    if !s.downloads.is_empty() {
        let mut list = column![].spacing(12);
        for (i, d) in s.downloads.iter().enumerate() {
            if i > 0 {
                list = list.push(rule(t));
            }
            let label = match d.state.as_str() {
                "queued" => "Waiting".to_string(),
                "running" if d.total > 0 => format!("{:.0}% · {} of {} · {:.1} MB/s{}", d.ratio() * 100.0, size(d.written), size(d.total), d.mb_per_s, if d.eta_seconds > 0 { format!(" · about {}", duration(d.eta_seconds)) } else { String::new() }),
                "running" => "Starting…".to_string(),
                "paused" => "Paused".to_string(),
                "failed" => format!("Failed: {}", d.error),
                "done" => "Done".to_string(),
                other => other.to_string(),
            };
            let mut actions = row![].spacing(4);
            if d.active() {
                actions = actions.push(small_button(t, "Pause", Some(Message::DownloadAction(d.id, "pause")), false));
            }
            if d.state == "paused" || d.state == "failed" {
                actions = actions.push(small_button(t, if d.state == "failed" { "Try again" } else { "Resume" }, Some(Message::DownloadAction(d.id, "resume")), false));
            }
            let end = if d.state == "done" || d.state == "failed" { ("Remove", "clear") } else { ("Cancel", "cancel") };
            actions = actions.push(small_button(t, end.0, Some(Message::DownloadAction(d.id, end.1)), false));
            let title = if d.quant.is_empty() { d.model.clone() } else { format!("{} · {}", d.model, d.quant) };
            let mut item = column![line(t, title, label, actions.into())].spacing(8);
            if d.state == "running" && d.total > 0 {
                let done = ((d.ratio() * 1000.0) as u16).clamp(1, 1000);
                item = item.push(
                    container(row![
                        container(Space::new()).width(Length::FillPortion(done)).height(4).style(move |_| container::Style { background: Some(iced::Background::Color(t.primary)), border: iced::border::rounded(2), ..Default::default() }),
                        Space::new().width(Length::FillPortion(1000 - done)),
                    ])
                    .width(Length::Fill)
                    .style(move |_| container::Style { background: Some(iced::Background::Color(t.fill_hover)), border: iced::border::rounded(2), ..Default::default() }),
                );
            }
            list = list.push(item);
        }
        content = content.push(card(t, "Downloads", list.into()));
    }

    // on this computer
    let mut here = column![].spacing(10);
    if s.overview.installed.is_empty() {
        here = here.push(text(if s.fetched { "No models downloaded yet." } else { "Looking…" }).size(13).color(t.muted));
    }
    for (i, m) in s.overview.installed.iter().enumerate() {
        if i > 0 {
            here = here.push(rule(t));
        }
        let is_loaded = s.overview.loaded.as_deref() == Some(m.name.as_str());
        let action = if is_loaded {
            text("Loaded").size(12).color(t.ok).into()
        } else {
            small_button(t, if s.busy.as_deref() == Some(m.reference.as_str()) { "Loading…" } else { "Load" }, s.busy.is_none().then(|| Message::LoadModel(m.reference.clone())), true)
        };
        let action: Element<'_, Message> = if !is_loaded && delete_request(&m.where_, &m.reference).is_some() {
            let asking = s.delete_ask.as_ref().is_some_and(|(_, r, _)| *r == m.reference);
            if asking {
                row![
                    text(if m.where_ == "added" { "Take off the list?" } else { "Delete the download?" }).size(12).color(t.muted),
                    small_button(t, "Yes", Some(Message::ModelsTool(ModelsToolMsg::ConfirmDelete)), true),
                    small_button(t, "No", Some(Message::ModelsTool(ModelsToolMsg::CancelDelete)), false),
                ].spacing(8).align_y(Alignment::Center).into()
            } else {
                row![
                    action,
                    small_button(t, if m.where_ == "added" { "Remove" } else { "Delete" }, s.busy.is_none().then(|| Message::ModelsTool(ModelsToolMsg::AskDelete(m.name.clone(), m.reference.clone(), m.where_.clone()))), false),
                ].spacing(8).align_y(Alignment::Center).into()
            }
        } else {
            action
        };
        here = here.push(line(t, m.name.clone(), size(m.bytes), action));
    }
    content = content.push(card(t, "On this computer", here.into()));

    // search Hugging Face (`models/search`): a hit opens the dialog that lists its files
    let mut found = column![
        row![
            text_input("Search Hugging Face for GGUF models, e.g. qwen3 4b", &s.hf_query)
                .on_input(|v| Message::ModelsTool(ModelsToolMsg::HfQuery(v)))
                .on_submit(Message::ModelsTool(ModelsToolMsg::HfSearch))
                .size(13)
                .padding([8, 12])
                .width(Length::Fill),
            small_button(t, if s.hf_searching { "Searching…" } else { "Search" }, (!s.hf_searching && !s.hf_query.trim().is_empty()).then_some(Message::ModelsTool(ModelsToolMsg::HfSearch)), true),
        ].spacing(8).align_y(Alignment::Center),
    ].spacing(8);
    if let Some(note) = &s.hf_search_note {
        found = found.push(text(note.as_str()).size(12).color(t.muted));
    }
    for hit in &s.hf_hits {
        found = found.push(line(t, hit.id.clone(), hit_facts(hit), small_button(t, "Choose…", Some(Message::ModelsTool(ModelsToolMsg::HfUse(hit.id.clone()))), true)));
    }
    content = content.push(card(t, "Find on Hugging Face", found.into()));

    // add a model of this computer (`localFileCard`): the dialog checks it before anything is loaded
    let local = column![
        text("Already have one? Choose a GGUF file, a Hugging Face model folder (config.json with .safetensors files), or type a Hugging Face name such as owner/name. Files stay where they are; fLLM shows what it found before anything is loaded.").size(12).color(t.muted),
        row![
            text_input("C:\\Models\\model.gguf, a model folder, or owner/name", &s.local_path)
                .on_input(Message::LocalPath)
                .on_submit(Message::Mp(crate::modelpicker::MpMsg::Open(s.local_path.clone())))
                .font(Font::MONOSPACE)
                .size(13)
                .padding([8, 12])
                .style(move |_, status| text_input::Style {
                    background: iced::Background::Color(t.surface_2),
                    border: iced::Border { radius: 10.0.into(), width: 1.0, color: if matches!(status, text_input::Status::Focused { .. }) { t.fg_soft } else { t.separator } },
                    icon: t.muted,
                    placeholder: t.muted,
                    value: t.fg,
                    selection: t.primary_soft,
                }),
            small_button(t, "Choose…", Some(Message::Mp(crate::modelpicker::MpMsg::Open(s.local_path.clone()))), false),
            small_button(t, "Check", Some(Message::Mp(crate::modelpicker::MpMsg::Open(s.local_path.clone()))), true),
        ]
        .spacing(8)
        .align_y(Alignment::Center),
    ]
    .spacing(10);
    content = content.push(card(t, "Add a model", local.into()));

    // the account of Hugging Face (`hfAccountCard`): a token is needed for private and gated models
    let account = s.hf.clone().unwrap_or_default();
    let status_line = if s.hf.is_some() { account.line() } else { "Checking …".to_string() };
    let can_send = !s.hf_busy && !s.hf_token.trim().is_empty();
    let mut buttons = row![small_button(t, if s.hf_busy { "Checking …" } else { "Sign in" }, can_send.then_some(Message::HfSignIn), true)].spacing(8);
    if account.can_sign_out() {
        buttons = buttons.push(small_button(t, "Sign out", (!s.hf_busy).then_some(Message::HfSignOut), false));
    }
    let mut hf = column![
        text(status_line).size(13).color(t.muted),
        row![
            text_input("Paste an access token (hf_...)", &s.hf_token)
                .on_input(Message::HfToken)
                .on_submit_maybe(can_send.then_some(Message::HfSignIn))
                .secure(true)
                .font(Font::MONOSPACE)
                .size(13)
                .padding([8, 12])
                .style(move |_, status| text_input::Style {
                    background: iced::Background::Color(t.surface_2),
                    border: iced::Border { radius: 10.0.into(), width: 1.0, color: if matches!(status, text_input::Status::Focused { .. }) { t.fg_soft } else { t.separator } },
                    icon: t.muted,
                    placeholder: t.muted,
                    value: t.fg,
                    selection: t.primary_soft,
                }),
            buttons,
        ]
        .spacing(8)
        .align_y(Alignment::Center),
    ]
    .spacing(10);
    if let Some(e) = &s.hf_error {
        hf = hf.push(text(e.clone()).size(13).color(t.danger));
    }
    hf = hf.push(
        row![
            text("A token is needed for private and gated models. Read access is enough.").size(12).color(t.muted),
            small_button(t, "Create a token", Some(Message::HfTokenPage), false),
        ]
        .spacing(8)
        .align_y(Alignment::Center),
    );
    content = content.push(card(t, "Hugging Face account", hf.into()));

    // the catalog
    let search = text_input("Search the catalog", &s.filter)
        .on_input(Message::Filter)
        .size(14)
        .padding([8, 12])
        .style(move |_, status| text_input::Style {
            background: iced::Background::Color(t.surface_2),
            border: iced::Border { radius: 10.0.into(), width: 1.0, color: if matches!(status, text_input::Status::Focused { .. }) { t.fg_soft } else { t.separator } },
            icon: t.muted,
            placeholder: t.muted,
            value: t.fg,
            selection: t.primary_soft,
        });
    let mut shop = column![search].spacing(12);
    let visible = s.visible();
    if visible.is_empty() {
        shop = shop.push(text(if s.fetched { "Nothing matches." } else { "Looking…" }).size(13).color(t.muted));
    }
    for (i, e) in visible.into_iter().take(40).enumerate() {
        if i > 0 {
            shop = shop.push(rule(t));
        }
        let quant = s.chosen_quant(e);
        let bytes = e.bytes_of(&quant);
        let downloading = s.downloads.iter().any(|d| d.active() && d.model == e.id);
        let installed = s.overview.installed.iter().any(|i| i.name.to_lowercase().starts_with(&e.id.to_lowercase()));
        let fits = e.variants.iter().find(|v| v.quant == quant).map_or(e.fits, |v| v.fits);
        let mut facts = format!("{} · {} · {} tokens of context", if e.parameters_b > 0.0 { format!("{:.1}B", e.parameters_b) } else { "?".into() }, size(bytes), crate::app::group(e.context));
        if e.vision {
            facts.push_str(" · sees images");
        }
        facts.push_str(if fits { " · fits in memory" } else { " · too big for this computer" });
        let mut chips = row![].spacing(4);
        for v in e.variants.iter().take(6) {
            chips = chips.push(quant_chip(t, &e.id, &v.quant, v.quant == quant, v.fits));
        }
        let action = small_button(
            t,
            if downloading { "Downloading…" } else if installed { "Download again" } else { "Download" },
            (!downloading).then(|| Message::Pull(e.id.clone())),
            !installed,
        );
        shop = shop.push(column![line(t, e.id.clone(), facts, action), chips].spacing(6));
    }
    content = content.push(card(t, "Catalog", shop.into()));

    let opt_input = |ph: &'static str, val: &str, key: &'static str| -> Element<'_, Message> {
        text_input(ph, val)
            .on_input(move |v| Message::ModelsTool(ModelsToolMsg::OptField(key, v)))
            .size(13)
            .padding([6, 10])
            .width(Length::Fill)
            .into()
    };
    let conv_input = |ph: &'static str, val: &str, key: &'static str| -> Element<'_, Message> {
        text_input(ph, val)
            .on_input(move |v| Message::ModelsTool(ModelsToolMsg::ConvField(key, v)))
            .size(13)
            .padding([6, 10])
            .width(Length::Fill)
            .into()
    };

    let mut opt_col = column![
        row![
            small_button(t, if s.show_options { "Hide options" } else { "Load options & Auto-Tune…" }, Some(Message::ModelsTool(ModelsToolMsg::ToggleOptions)), false),
            small_button(t, if s.opts.tune_busy { "Tuning…" } else { "Auto-Tune for Hardware" }, (!s.opts.tune_busy).then_some(Message::ModelsTool(ModelsToolMsg::AutoTune)), true),
            small_button(t, if s.estimate_busy { "Estimating…" } else { "Estimate memory" }, (!s.estimate_busy).then_some(Message::ModelsTool(ModelsToolMsg::Estimate)), false),
            small_button(t, "Reset", Some(Message::ModelsTool(ModelsToolMsg::ResetOptions)), false),
        ]
        .spacing(8)
        .align_y(Alignment::Center),
    ]
    .spacing(10);
    if let Some(note) = &s.opts.tune_note {
        opt_col = opt_col.push(text(note.as_str()).size(12).color(t.fg_soft));
    }
    if let Some(facts) = &s.estimate_facts {
        let line = estimate_text(load_estimate(facts, &s.opts, s.overview.memory).as_ref());
        if !line.is_empty() {
            opt_col = opt_col.push(text(line).size(12).font(Font::MONOSPACE).color(t.fg_soft));
        }
    }
    if s.show_options {
        opt_col = opt_col
            .push(row![
                column![text("Context").size(11).color(t.muted), opt_input("auto", &s.opts.context, "context")].spacing(4).width(Length::Fill),
                column![text("GPU layers").size(11).color(t.muted), opt_input("all / auto", &s.opts.gpu_layers, "gpu_layers")].spacing(4).width(Length::Fill),
                column![text("KV cache").size(11).color(t.muted), opt_input("f16 / q8_0 / q4_0", &s.opts.kv_cache_type, "kv_cache_type")].spacing(4).width(Length::Fill),
                column![text("Device").size(11).color(t.muted), opt_input("auto / cuda:0 / cpu", &s.opts.device, "device")].spacing(4).width(Length::Fill),
            ].spacing(8))
            .push(row![
                column![text("Speculative").size(11).color(t.muted), opt_input("off / mtp / lookup", &s.opts.speculative, "speculative")].spacing(4).width(Length::Fill),
                column![text("Draft model").size(11).color(t.muted), row![opt_input("optional path", &s.opts.draft_model, "draft_model"), small_button(t, "…", Some(Message::ModelsTool(ModelsToolMsg::PickField("draft_model", "model"))), false)].spacing(4)].spacing(4).width(Length::Fill),
                column![text("LoRA").size(11).color(t.muted), row![opt_input("optional adapter", &s.opts.lora, "lora"), small_button(t, "…", Some(Message::ModelsTool(ModelsToolMsg::PickField("lora", "file"))), false)].spacing(4)].spacing(4).width(Length::Fill),
                column![text("Max seqs").size(11).color(t.muted), opt_input("auto", &s.opts.max_seqs, "max_seqs")].spacing(4).width(Length::Fill),
            ].spacing(8))
            .push(row![
                column![text("GPU mem util").size(11).color(t.muted), opt_input("0.92", &s.opts.gpu_memory_utilization, "gpu_memory_utilization")].spacing(4).width(Length::Fill),
                column![text("Tensor parallel").size(11).color(t.muted), opt_input("auto", &s.opts.tensor_parallel, "tensor_parallel")].spacing(4).width(Length::Fill),
                column![text("MoE expert cache (MB)").size(11).color(t.muted), opt_input("auto / off", &s.opts.expert_cache_mb, "expert_cache_mb")].spacing(4).width(Length::Fill),
                column![text("Direct load").size(11).color(t.muted), opt_input("auto / direct / cache", &s.opts.direct_load, "direct_load")].spacing(4).width(Length::Fill),
            ].spacing(8))
            .push(row![
                column![text("NPU mode").size(11).color(t.muted), opt_input("auto / prefill / full", &s.opts.npu_mode, "npu_mode")].spacing(4).width(Length::Fill),
                column![text("Draft tokens").size(11).color(t.muted), opt_input("auto", &s.opts.speculative_tokens, "speculative_tokens")].spacing(4).width(Length::Fill),
                column![text("Lookup window").size(11).color(t.muted), opt_input("auto", &s.opts.speculative_window, "speculative_window")].spacing(4).width(Length::Fill),
                column![text("Multi-step").size(11).color(t.muted), opt_input("auto / 1..8", &s.opts.multi_step, "multi_step")].spacing(4).width(Length::Fill),
            ].spacing(8));
    }
    content = content.push(card(t, "Load options & Auto-Tune", opt_col.into()));

    let mut conv_col = column![
        row![
            small_button(t, if s.show_convert { "Hide GGUF converter" } else { "Convert / Quantize GGUF…" }, Some(Message::ModelsTool(ModelsToolMsg::ToggleConvert)), false),
            small_button(t, "Check status", Some(Message::ModelsTool(ModelsToolMsg::PollConvert)), false),
        ]
        .spacing(8),
    ]
    .spacing(10);
    if s.show_convert {
        conv_col = conv_col
            .push(row![
                column![text("Source folder or GGUF").size(11).color(t.muted), row![conv_input("/path/to/hf-model-or.gguf", &s.convert.source, "source"), small_button(t, "File…", Some(Message::ModelsTool(ModelsToolMsg::PickField("source", "model"))), false), small_button(t, "Dir…", Some(Message::ModelsTool(ModelsToolMsg::PickField("source", "folder"))), false)].spacing(4)].spacing(4).width(Length::Fill),
                column![text("Output GGUF (optional)").size(11).color(t.muted), conv_input("auto-named in models dir", &s.convert.output, "output")].spacing(4).width(Length::Fill),
            ].spacing(8))
            .push(row![
                column![text("Quant preset").size(11).color(t.muted), conv_input("q4_k_m / q8_0 / iq4_xs", &s.convert.quant, "quant")].spacing(4).width(Length::Fill),
                column![text("Spec head (optional)").size(11).color(t.muted), conv_input("none / eagle3 / medusa", &s.convert.spec_head, "spec_head")].spacing(4).width(Length::Fill),
            ].spacing(8))
            .push(small_button(t, if s.convert.busy { "Converting…" } else { "Start Convert / Quantize" }, (!s.convert.busy && !s.convert.source.trim().is_empty()).then_some(Message::ModelsTool(ModelsToolMsg::StartConvert)), true));
    }
    if let Some(st) = &s.convert.status {
        conv_col = conv_col.push(text(st.as_str()).size(12).color(t.fg_soft));
    }
    if let Some(err) = &s.convert.error {
        conv_col = conv_col.push(text(err.as_str()).size(12).color(t.danger));
    }
    content = content.push(card(t, "GGUF Convert & Quantize", conv_col.into()));

    let inner = container(content).max_width(780).width(Length::Fill).padding(Padding { top: 8.0, right: 24.0, bottom: 32.0, left: 24.0 });
    scrollable(container(inner).center_x(Length::Fill).width(Length::Fill)).height(Length::Fill).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Value {
        json!({
            "available_memory_bytes": 8_309_764_096u64,
            "loaded": {"name": "qwen2.5-0.5b-instruct", "parameter_size": "630M", "quantization": "Q4_0"},
            "local": [{"name": "my-model.gguf", "path": "/models/my-model.gguf", "size_bytes": 2_000_000_000u64}],
            "cached": [{"name": "qwen3.5:4b", "path": "/cache/qwen3.5-4b.gguf", "size_bytes": 2_800_000_000u64}, {"name": "", "path": "/x"}],
            "catalog": [
                {"id": "aya-expanse:8b", "recommended_quant": "Q4_K_M", "default_quant": "Q2_K", "parameters_billion": 8.0, "context_length": 32768, "vision": false, "fits": true,
                 "variants": [{"quant": "Q8_0", "estimated_bytes": 8_908_435_456u64, "fits_memory": false}, {"quant": "Q4_K_M", "estimated_bytes": 4_908_435_456u64, "fits_memory": true}]},
                {"id": "gemma3:4b", "default_quant": "Q4_K_M", "vision": true},
                {"display_name": "no id"}
            ]
        })
    }

    #[test]
    fn the_overview_reads_loaded_installed_and_catalog() {
        let o = parse_overview(&sample());
        assert_eq!(o.loaded.as_deref(), Some("qwen2.5-0.5b-instruct"));
        assert_eq!(o.loaded_detail, "630M · Q4_0");
        assert_eq!(o.memory, 8_309_764_096);
        // a model from a folder is loaded by its file; a download is named what the hub calls it and
        // keeps its file beside it for the start plan; an entry without a name is dropped
        assert_eq!(o.installed.iter().map(|i| (i.name.as_str(), i.reference.as_str())).collect::<Vec<_>>(), vec![("my-model.gguf", "/models/my-model.gguf"), ("qwen3.5:4b", "qwen3.5:4b")]);
        assert_eq!(o.installed[1].shown, "/cache/qwen3.5-4b.gguf", "a download is titled by its file (startPlan)");
        assert_eq!(o.installed[1].where_, "downloaded", "a download says where it came from");
        assert_eq!(o.installed[0].where_, "added", "a file from a folder says so too");
        assert_eq!(o.catalog.len(), 2, "an entry without an id is dropped");
        assert_eq!(o.catalog[0].default_quant, "Q4_K_M", "the recommended quantization wins over the plain default");
        assert_eq!(o.catalog[0].bytes_of("Q8_0"), 8_908_435_456);
        assert!(!o.catalog[0].variants[0].fits && o.catalog[0].variants[1].fits);
        assert!(o.catalog[1].vision && o.catalog[1].fits, "missing fields get harmless defaults");
    }

    #[test]
    fn nothing_loaded_is_not_an_error() {
        let o = parse_overview(&json!({"loaded": null, "local": [], "cached": [], "catalog": []}));
        assert_eq!((o.loaded, o.loaded_detail.as_str(), o.installed.len()), (None, "", 0));
        assert_eq!(parse_overview(&json!({})), Overview::default());
    }

    #[test]
    fn the_filter_needs_every_word_and_ignores_case() {
        let mut s = ModelsState { overview: parse_overview(&sample()), ..Default::default() };
        assert_eq!(s.visible().len(), 2);
        s.filter = "AYA 8b".into();
        assert_eq!(s.visible().iter().map(|e| e.id.as_str()).collect::<Vec<_>>(), vec!["aya-expanse:8b"]);
        s.filter = "aya gemma".into();
        assert!(s.visible().is_empty());
    }

    #[test]
    fn a_chosen_quantization_replaces_the_default_for_that_model_only() {
        let mut s = ModelsState { overview: parse_overview(&sample()), ..Default::default() };
        let (aya, gemma) = (s.overview.catalog[0].clone(), s.overview.catalog[1].clone());
        assert_eq!(s.chosen_quant(&aya), "Q4_K_M");
        s.quant.insert("aya-expanse:8b".into(), "Q8_0".into());
        assert_eq!((s.chosen_quant(&aya).as_str(), s.chosen_quant(&gemma).as_str()), ("Q8_0", "Q4_K_M"));
    }

    #[test]
    fn downloads_report_progress_and_which_ones_are_alive() {
        let d = parse_downloads(&json!({"active": true, "downloads": [
            {"id": 3, "model": "qwen3.5:4b", "quant": "Q4_K_M", "state": "running", "written": 500, "total": 2000, "mb_per_s": 41.5, "eta_seconds": 75},
            {"id": 4, "model": "x", "state": "failed", "error": "disk full"},
            {"id": 5, "model": "y", "state": "paused", "written": 9, "total": 0}
        ]}));
        assert_eq!(d.len(), 3);
        assert!((d[0].ratio() - 0.25).abs() < 1e-6 && d[0].active());
        assert!(!d[1].active() && d[1].error == "disk full" && d[1].ratio() == 0.0);
        assert!(!d[2].active() && d[2].ratio() == 0.0, "a paused download with an unknown total shows no bar");
        let s = ModelsState { downloads: d, ..Default::default() };
        assert!(s.any_active());
        assert!(!ModelsState::default().any_active());
    }

    #[test]
    fn sizes_and_times_read_like_a_download_page() {
        assert_eq!((size(4_908_435_456).as_str(), size(428_730_208).as_str(), size(12_000).as_str()), ("4.9 GB", "429 MB", "12 KB"));
        assert_eq!((duration(45).as_str(), duration(61).as_str(), duration(3720).as_str()), ("45 s", "2 min", "1 h 2 min"));
    }

    /// The line under *Run speed test* is the Studio's own: what the answer weighed, how fast it
    /// was read and written, and the device that did it (`btnSpeedTest` of `models.js`).
    #[test]
    fn the_speed_test_line_reads_the_way_the_studio_writes_it() {
        let device = crate::tour::Device {
            id: String::from("cuda:0"),
            name: String::from("NVIDIA GeForce RTX 4060"),
            backend: String::from("cuda"),
            api: String::from("cuda"),
            dev_type: String::from("gpu"),
            total_memory_bytes: 8_000_000_000u64,
            free_memory_bytes: 2_000_000_000u64,
            available: true,
            has_id: true,
        };
        let devices = vec![device];
        let timings = json!({
            "prompt_per_second": 812.34, "prompt_n": 1234,
            "predicted_per_second": 42.0, "predicted_n": 64,
        });
        assert_eq!(
            speed_test_line(&timings, "auto", &devices, "cuda:0"),
            "Reading the prompt: 812.3 tokens per second (1,234 tokens). Writing the answer: 42.0 tokens per second (64 tokens). Device: NVIDIA GeForce RTX 4060."
        );
        // a timing the server does not send is zero: nothing to measure and no tokens
        assert_eq!(
            speed_test_line(&json!({}), "auto", &devices, "cuda:0"),
            "Reading the prompt: too short to measure (0 tokens). Writing the answer: too short to measure (0 tokens). Device: NVIDIA GeForce RTX 4060."
        );
        // a device that was chosen is named as it stands, and a half number is rounded away from
        // the zero the way `toFixed(1)` does it (Rust's own formatting would say 48.2)
        let half = speed_test_line(&json!({"predicted_per_second": 48.25}), "cpu", &devices, "cuda:0");
        assert!(half.contains("48.3 tokens per second"), "{half}");
        assert!(half.ends_with("Device: cpu."), "{half}");
        // without a report the Studio falls back to the device value itself
        let none: Vec<crate::tour::Device> = Vec::new();
        assert!(
            speed_test_line(&timings, "auto", &none, "cuda:0").ends_with("Device: auto."),
            "no report, no device name"
        );
    }

    /// The table of *Chats answered at the same time*: an array or an object, and *Running* from
    /// `next_token` (`hwSlotsTableWrap` of `panels.js`).
    #[test]
    fn the_slots_table_reads_what_the_server_says() {
        let slots = parse_slots(&json!([
            {"id": 0, "state": "idle", "n_ctx": 8192, "next_token": null},
            {"id": 1, "state": "processing", "n_ctx": 4096, "next_token": 17},
        ]));
        assert_eq!(slots.len(), 2);
        assert!(!slots[0].running && slots[0].id == 0 && slots[0].n_ctx == 8192);
        assert!(slots[1].running && slots[1].state == "processing");
        // the same answer under a key, and nothing at all
        assert_eq!(parse_slots(&json!({"slots": [{"id": 3, "state": "idle", "n_ctx": 0}]})).len(), 1);
        assert!(parse_slots(&json!({})).is_empty());
    }

    /// The two engine settings of the hardware card are read from `config` of the status, with the
    /// words the Studio falls back to when the server says nothing.
    #[test]
    fn the_status_carries_the_repack_switch_and_the_instruction_set() {
        let full = parse_status(&json!({"config": {"cpu_repack": true, "cpu_tier_cap": "avx2-fma"}}));
        assert!(full.config.cpu_repack);
        assert_eq!(full.config.cpu_tier_cap, "avx2-fma");
        let plain = parse_status(&json!({"config": {"cpu_tier_cap": ""}}));
        assert!(!plain.config.cpu_repack, "without the field the switch is off");
        assert_eq!(plain.config.cpu_tier_cap, "auto", "an empty cap is the automatic one");
    }

    fn estimate_facts() -> crate::modelpicker::Facts {
        crate::modelpicker::Facts { ok: true, size_bytes: 5 << 30, context_length: 32768, kv_elems_per_token: 4 * 8 * 2 * 128, ..Default::default() }
    }

    #[test]
    fn estimate_adds_weights_memory_and_margin_like_the_page() {
        let mut o = LoadOptionsDraft { context: "4096".into(), max_seqs: "2".into(), ..Default::default() };
        let e = load_estimate(&estimate_facts(), &o, 24 << 30).unwrap();
        assert_eq!(e.kv, Some(8192 * 2 * 4096 * 2));
        assert_eq!(e.total, e.weights + e.kv.unwrap() + e.margin);
        assert_eq!(e.status, "fits");
        o.kv_cache_type = "q8_0".into();
        let q = load_estimate(&estimate_facts(), &o, 24 << 30).unwrap().kv.unwrap();
        assert!(q * 2 > e.kv.unwrap() && q * 2 < e.kv.unwrap() * 12 / 10);
    }

    #[test]
    fn estimate_statuses_auto_context_and_unknowns() {
        let o = LoadOptionsDraft::default();
        let e = load_estimate(&estimate_facts(), &o, 4 << 30).unwrap();
        assert_eq!((e.context, e.status), (8192, "too_big"));
        assert!(estimate_text(Some(&e)).contains("does not fit"));
        assert_eq!(load_estimate(&estimate_facts(), &o, 0).unwrap().status, "unknown");
        assert!(load_estimate(&crate::modelpicker::Facts::default(), &o, 8 << 30).is_none());
        assert_eq!(estimate_text(None), "");
        let mut f = estimate_facts();
        f.kv_elems_per_token = 0;
        assert_eq!(load_estimate(&f, &o, 40 << 30).unwrap().kv, None);
        let long = LoadOptionsDraft { context: "65536".into(), ..Default::default() };
        assert!(load_estimate(&estimate_facts(), &long, 80 << 30).unwrap().over_trained);
    }

    #[test]
    fn hf_hits_are_read_and_described() {
        let v = json!({"results": [{"id": "a/b-GGUF", "downloads": 1_250_000u64, "likes": 42}, {"nope": 1}, {"id": "c/d", "downloads": 900}]});
        let hits = parse_hf_hits(&v);
        assert_eq!(hits.len(), 2, "an entry without an id is left out");
        assert_eq!(hit_facts(&hits[0]), "1.2M downloads · 42 likes");
        assert_eq!(hit_facts(&hits[1]), "900 downloads · 0 likes");
        assert!(parse_hf_hits(&json!({})).is_empty());
    }

    #[test]
    fn only_our_own_models_can_be_deleted() {
        assert_eq!(delete_request("downloaded", "qwen3:4b").unwrap(), ("/api/studio/models/cache", json!({"name": "qwen3:4b"})));
        assert_eq!(delete_request("added", "/m/x.gguf").unwrap(), ("/api/studio/models/local", json!({"path": "/m/x.gguf"})));
        assert!(delete_request("LM Studio", "/m/y.gguf").is_none());
    }

    #[test]
    fn new_load_options_are_sent_when_set() {
        let d = LoadOptionsDraft { npu_mode: "prefill".into(), speculative_tokens: "4".into(), speculative_window: "64".into(), multi_step: "auto".into(), ..Default::default() };
        let v = d.to_json().unwrap();
        assert_eq!((v["npu_mode"].as_str(), v["speculative_tokens"].as_str(), v["speculative_window"].as_str()), (Some("prefill"), Some("4"), Some("64")));
        assert!(v.get("multi_step").is_none(), "auto is left out");
    }

    #[test]
    fn load_options_draft_omits_empty_and_auto_fields() {
        let mut draft = LoadOptionsDraft::default();
        assert!(draft.to_json().is_none());
        draft.context = "auto".into();
        draft.kv_cache_type = "AUTO".into();
        assert!(draft.to_json().is_none());
        draft.context = "16384".into();
        draft.kv_cache_type = "q8_0".into();
        draft.device = "cuda:0".into();
        let v = draft.to_json().unwrap();
        assert_eq!(v["context"], "16384");
        assert_eq!(v["kv_cache_type"], "q8_0");
        assert_eq!(v["device"], "cuda:0");
        assert!(v.get("speculative").is_none());
    }
}
