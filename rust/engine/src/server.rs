use crate::reasoning::{Family, ReasoningParser, ReasoningParts};
use crate::runtime::InferenceRuntime;
use crate::tokenizer::TokenizerBundle;
use axum::{
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{delete, get, head, post, put},
    Json, Router,
};
mod api;
pub use api::serve_speech_only;

/// The report pipe a probed voice-load replacement writes its verdict
/// to (`FLLM_REPLACEMENT_REPORT_FD`): a raw fd inherited from the
/// spawner. One line: `loaded --tts-model` / `loaded --asr-model` once
/// the speech model is loaded beside the old server (before the bind),
/// or `failed <reason>` when the load itself fails. Best effort: a
/// missing or broken pipe never fails a start.
pub fn replacement_report(line: &str) {
    use std::io::Write;
    // Portable path (Windows, macOS, Linux): the spawner handed this
    // process its stdout as a pipe; the verdict is one line on it,
    // flushed at once. Nothing else may write to stdout in this mode;
    // ordinary prints are scanned past by the reader.
    if std::env::var("FLLM_REPLACEMENT_REPORT_STDOUT").is_ok_and(|v| v == "1") {
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, "{line}");
        let _ = out.flush();
        return;
    }
    // Legacy inherited-fd path (unix spanners that still pass one):
    // kept for compatibility, never used by the current spawner.
    let Some(fd) = std::env::var("FLLM_REPLACEMENT_REPORT_FD").ok().and_then(|v| v.trim().parse::<i32>().ok()) else { return };
    if fd < 0 { return; }
    #[cfg(unix)]
    {
        use std::os::unix::io::FromRawFd;
        // SAFETY: fd is inherited from our spawner on purpose for this
        // one write; we never close it (closing stays the spawner's).
        let mut file = std::mem::ManuallyDrop::new(unsafe { std::fs::File::from_raw_fd(fd) });
        let _ = writeln!(file, "{line}");
        let _ = file.flush();
    }
    #[cfg(not(unix))]
    {
        let _ = (fd, line);
    }
}

/// The speech flags this process was started with, one verdict line for
/// the report pipe: `loaded --asr-model` / `loaded --tts-model` for
/// every speech flag present (one line each), which is exactly what
/// the spawner's probe checks for. (The speech-only TTS server has no
/// such flag; `serve_speech_only` reports itself.)
fn report_loaded_flags() {
    for flag in ["--asr-model", "--tts-model"] {
        let present = std::env::args().any(|a| a == flag || a.starts_with(&format!("{flag}=")));
        if present {
            replacement_report(&format!("loaded {flag}"));
        }
    }
}

/// Realtime voice plug-in surface for future recogniser/voice implementations.
pub use api::realtime::{SpecStats, VoiceFactory, VoiceImpl, VoiceRegistry, VoiceWorker, WorkerSink};
pub(crate) mod audit;
mod cache_gate;
pub mod decision;
pub(crate) mod errors;
pub mod gencfg;
pub(crate) mod http;
pub mod logging;
pub mod model_facts;
pub(crate) mod oidc;
pub mod options;
mod remote_image;
pub(crate) mod usage;
mod setup;
pub use setup::serve_setup;
pub(crate) mod security;
mod tls;
#[cfg(test)]
mod tests;

pub use model_facts::ModelFacts;
use options::HttpOptions;
mod media;
pub(crate) mod tool_media;

use minijinja::Environment;
use serde_json::{json, Map, Value};
use std::{
    convert::Infallible,
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc as std_mpsc, Arc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc as tokio_mpsc;

/// Test-only gate holding a vision hand-out (see `Metrics::vision_hold`).
#[cfg(test)]
type VisionHoldGate = std::sync::Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>;

struct Metrics {
    observability: Arc<crate::metrics::Metrics>,
    started: Instant,
    /// Milliseconds since `started` at which the worker loop last made progress (it also wakes once a second when idle).
    heartbeat_ms: AtomicU64,
    worker_panics: AtomicU64,
    /// A parallel group error ended the group: `/health` and `/ready` go red at once with
    /// `Retry-After` while the supervisor relaunches it (`restart_parallel_group`); only when the
    /// restart budget is spent does the worker loop stop the process.
    group_dead: AtomicBool,
    /// A supervised group restart is in flight on the worker thread: new requests get 503 with
    /// `Retry-After` at once (`group_unavailable`) instead of queueing behind a worker that
    /// cannot read its queue until the group is back.
    group_restarting: AtomicBool,
    /// The named cause of the group's death, repeated in the 503 of new requests.
    /// The worker's runtime writes into the same slot while it restarts the group.
    group_dead_cause: Arc<std::sync::Mutex<Option<String>>>,
    /// Seconds until the current supervised restart attempt (the `Retry-After` of a dead group's 503).
    restart_after_secs: AtomicU64,
    queue_rejections: AtomicU64,
    /// How long the worker may go without progress before `/ready` reports 503 (`WORKER_STALL_MS`).
    stall_ms: AtomicU64,
    /// Test hook: the next worker step panics (see `tests.rs`).
    #[cfg(test)]
    inject_panic: AtomicU64,
    /// Test hook: every worker step sleeps this many milliseconds first.
    #[cfg(test)]
    inject_delay_ms: AtomicU64,
    /// Test hook: while armed, a vision hand-out waits at the gate until the test
    /// releases it (the unload-race test holds an encode here, fires the idle
    /// unload behind it, then releases — no sleeps anywhere).
    #[cfg(test)]
    vision_hold: std::sync::Mutex<Option<VisionHoldGate>>,
    requests: AtomicU64,
    generated_tokens: AtomicU64,
    forward_calls: AtomicU64,
    forced_tokens: AtomicU64,
    jumps: AtomicU64,
    rows_total: AtomicU64,
    multi_row_calls: AtomicU64,
    max_rows: AtomicU64,
    prefill_rows: AtomicU64,
    decode_rows: AtomicU64,
    draft_proposed: AtomicU64,
    draft_accepted: AtomicU64,
    scheduler_ns: AtomicU64,
    batch_build_ns: AtomicU64,
    model_forward_ns: AtomicU64,
    slots_running: AtomicU64,
    slots_waiting: AtomicU64,
    /// Slots a running sequence holds, written by the worker before each step: what `GET /slots` reports.
    running_slots: std::sync::Mutex<Vec<usize>>,
    /// Text-free rows of every held sequence, for the telemetry snapshot (the Requests view).
    slot_rows: std::sync::Mutex<Vec<crate::runtime::SlotRow>>,
    postprocess_ns: AtomicU64,
}

struct AppState {
    model_name: String,
    model_arch: String,
    chat_template: String,
    /// `tool_use` template, used instead of `chat_template` when a request carries tools (empty: none)
    tool_chat_template: String,
    /// Tool-call format of the model (--tool-parser, else chosen from the chat template).
    tool_parser: Arc<dyn crate::tool_parsers::ToolParser>,
    /// Reasoning format of the model (--reasoning-parser, else chosen from the chat template).
    reasoning_family: Family,
    /// What the loaded model can do about thinking (`capabilities.thinking` of the status route).
    thinking: crate::thinking::ThinkingCaps,
    tokenizer: Arc<TokenizerBundle>,
    grammar_factory: Arc<llguidance::ParserFactory>,
    worker: std_mpsc::Sender<WorkerCommand>,
    next_request: AtomicU64,
    metrics: Arc<Metrics>,
    /// Authentication, rate limits and the other HTTP-layer settings.
    http: Arc<http::HttpContext>,
    /// Further names a request may put in its `model` field.
    aliases: std::sync::RwLock<Vec<String>>,
    facts: ModelFacts,
    /// The decision head (`POST /v1/systemone`); the error says why a decision model cannot be served.
    decision: Option<Result<Arc<decision::DecisionModel>, String>>,
    /// `false` while the server is starting or shutting down (`/ready`).
    ready: Arc<AtomicBool>,
    /// Fired by `POST /admin/exit`: the same graceful shutdown as SIGTERM (`http::serve`
    /// stops accepting and waits `--shutdown-grace` for the requests in flight).
    exit_signal: Arc<tokio::sync::Notify>,
    /// Last Ollama `keep_alive` the clients asked for. HOOK(multi-model): unloading idle models is not implemented
    /// here, the single resident model only reports the expiry in `/api/ps`.
    keep_alive: std::sync::Mutex<Option<(SystemTime, api::ollama_extra::KeepAlive)>>,
    max_context: usize,
    max_sequences: usize,
    /// The piece size the scheduler runs with (`--max-batched-tokens` as resolved at
    /// start, planner raises included): the models route reports it and calibration
    /// reads its default from it.
    max_batched_tokens: usize,
    /// CPU worker counts the model runs with (`threads`/`prefill_threads` after the
    /// start's choice): reported on `/v1/models` and `/metrics` for calibration.
    threads: usize,
    prefill_threads: usize,
    /// Speculation in force at start (method name and configured depth): reported the
    /// same way; calibration sweeps the depth only where this already speculates.
    speculative_method: &'static str,
    num_speculative_tokens: usize,
    /// Whether the model runs on a device backend (not the host): gates the
    /// device-only calibration knobs.
    on_device: bool,
    /// The model's device ordinal inside its backend (`Backend::device_id`: the
    /// number shown to the user as `cuda:N`, not the device-inventory index, which
    /// numbers all backends in one list with the CPU host row at 0): the `device`
    /// a `/v1/vram` call may name. Another device is refused. (The free figure a
    /// resize sizes itself from is asked from the backend on the worker thread.)
    device_index: usize,
    shared_choices: bool,
    hidden_size: usize,
    admission: Arc<tokio::sync::Semaphore>,
    studio_config: std::sync::RwLock<api::studio::StudioRuntimeConfig>,
    /// The loaded vision encoder, weakly: the worker runtime's tower slot is the only
    /// strong owner between requests, so clearing this mirror (or the slot) after an
    /// idle unload really frees the tower. `upgrade()` is the fast path of an encode;
    /// a dead weak means the tower is unloaded and the next picture reloads it.
    vision: std::sync::Mutex<Option<std::sync::Weak<dyn crate::vision::MultimodalEncoder>>>,
    /// The Qwen3-ASR tower behind `vision`, when the loaded model has one:
    /// transcription reads the concrete type through this (weak) handle. While the
    /// tower is unloaded this is a dead weak; transcription asks the worker to reload.
    asr: Option<std::sync::Weak<crate::asr::Qwen3AsrEncoder>>,
    vision_admission: Arc<tokio::sync::Semaphore>,
    /// Answers that were computed before, handed out again for identical deterministic requests.
    cache: Arc<crate::cache::response_cache::ResponseCache>,
    /// Model and template identity: part of every cache key, so a model change invalidates old answers.
    cache_identity: String,
    /// Set by `POST /admin/drain` before a planned restart: new work is refused, running work finishes.
    draining: Arc<AtomicBool>,
    /// OTLP trace exporter (off unless `FLLM_OTEL_ENDPOINT` is set).
    tracer: Arc<crate::telemetry::Tracer>,
    /// Identical requests that are in flight at the same time share one computation.
    coalesce: Arc<crate::cache::coalescer::Coalescer>,
    /// Cached GPU backend & DiT projections shared across image/video generation requests.
    pub(in crate::server) image_cache: Arc<std::sync::Mutex<crate::image_gen::ImageEngineCache>>,
    /// Cached GPU backend & video pipeline shared across video generation requests.
    pub(in crate::server) video_cache: Arc<std::sync::Mutex<crate::video_gen::VideoEngineCache>>,
    /// Live per-step progress and cancel handle for `/v1/videos/generations`.
    pub(in crate::server) video_job: Arc<api::media::VideoJobTracker>,
    /// Block-diffusion settings of the loaded model (None: ordinary causal model).
    diffusion: Option<crate::diffusion_lm::DiffusionConfig>,
    /// Block-diffusion stop-string decoder over this state's tokenizer, built on first use: the
    /// tokenizer is parsed once at startup, so a diffusion request never rebuilds it.
    diffusion_stop_decode: std::sync::OnceLock<std::sync::Arc<dyn crate::diffusion_lm::generate::StopDecode>>,
    /// Block-diffusion start defaults (`--diffusion-mode` and friends).
    diffusion_mode: Option<crate::diffusion_lm::DiffusionMode>,
    diffusion_max_passes: Option<usize>,
    diffusion_threshold: Option<f32>,
    /// Directory of slot save/restore/erase (`--slot-save-path`), shared with the runtime.
    slot_save_path: Option<std::path::PathBuf>,
    /// The model has recurrent layers: only then are the share/boundary checkpoint hints computed (they are useless otherwise,
    /// and computing them re-renders and re-tokenizes the whole history per chat request).
    stateful: bool,
    /// Qwen3-TTS checkpoint for `POST /v1/audio/speech`: `Some(Ok)` when the
    /// server was started on a TTS directory, `Some(Err)` when it failed to
    /// load (the route then answers 500 naming the reason), `None` otherwise.
    tts: Option<Result<Arc<crate::tts::TtsModel>, String>>,
    /// Concurrency gate of `/v1/audio/speech` (excess requests get 429).
    tts_semaphore: Arc<tokio::sync::Semaphore>,
    /// Realtime session limits; see `api::realtime`.
    realtime: RealtimeOptions,
    /// Live realtime sessions and their latency/interruption counters; see `api::realtime`.
    pub(in crate::server) realtime_state: Arc<api::realtime::RealtimeState>,
    /// Registered recogniser/voice implementations for this server.
    pub(in crate::server) realtime_voice: Arc<std::sync::Mutex<api::realtime::VoiceRegistry>>,
    /// The `--asr-model` sidecar engine (its own runtime, worker thread and
    /// state, no listener of its own), when one was loaded beside the main
    /// model. Transcription and realtime speech-to-text run on it while the
    /// main model keeps serving chat; `None` without the flag.
    pub(in crate::server) asr_state: Option<Arc<AppState>>,
    /// Live sampler for GET /v1/telemetry (lazy: no thread until the first poll).
    telemetry_sampler: Arc<crate::live_telemetry::Sampler>,
    /// Elastic VRAM (`--vram-elastic`): locked while a resize runs (a second call
    /// answers 409), the reserve of the last call (MiB, remembered across unloads).
    vram_resizing: Arc<std::sync::Mutex<bool>>,
    vram_reserve_mib: Arc<std::sync::Mutex<u64>>,
    /// The vision tower's reload source (`--vision-idle-unload`): set exactly when the
    /// model has a tower (loaded, or idle-unloaded): the ability is a property of the
    /// model, so capability answers read this, never the momentary loaded state.
    vision_source: Option<crate::vision::TowerSource>,
    /// What the start's tower accepts (`marker` per media kind), recorded at load: the
    /// capability snapshot the routes answer from while the tower is unloaded (it is
    /// reloaded for a picture, so the answer is the model's, not the moment's).
    vision_markers: (bool, bool, bool),
    /// Generation of the loaded tower: bumped on every load in the worker and echoed
    /// back with the reload answer. The idle-unload thread clears the mirror only when
    /// the generation it asked to drop is still the generation it sees, so a picture
    /// that arrives and reloads between the ask and the clear is never cleared away.
    vision_gen: std::sync::Mutex<u64>,
    /// When an encode started being served (start, bumped on every hand-out): the idle
    /// clock of `--vision-idle-unload`. Set when an encode begins (on the loaded fast
    /// path and after a reload), not only at its start, so an encode in progress counts
    /// as in use: the unload thread also refuses to drop while an encode is running.
    vision_last_used: std::sync::Mutex<std::time::Instant>,
    /// Encodes in flight right now (handed out, not yet finished): the unload thread
    /// never drops the tower while this is above zero (an encoding in progress is not idle).
    vision_in_use: std::sync::Mutex<usize>,
    /// `--vision-idle-unload` in force (0: the tower stays loaded, as before).
    vision_idle_unload: std::time::Duration,
}

/// One row per requested position of every prompt, and the number of tokens the prompts shared.
type HiddenStates = Result<(Vec<Vec<Vec<f32>>>, usize), String>;

/// What a vision-tower reload answers: the encoder, its recogniser twin, and the
/// generation of this load (the idle thread compares it before clearing its mirror).
pub(in crate::server) type VisionTowerReply = (Arc<dyn crate::vision::MultimodalEncoder>, Option<Arc<crate::asr::Qwen3AsrEncoder>>, u64);
/// Result of one whole-prompt decision pass: hidden rows after the final norm,
/// plus a recorded causal prefix when one was asked for.
type DecisionHidden = Result<(Vec<f32>, Option<crate::rust_decoder::decision_pass::PrefixState>), String>;

enum WorkerCommand {
    Submit {
        request_id: String,
        prompt: Vec<i64>,
        max_tokens: usize,
        /// `cache_salt` of the request: 0 when it does not ask for isolation.
        prefix_salt: u64,
        /// Content hash of the pictures of the request and where each item starts
        /// (`None` for text-only): only prompts with the same pictures may share prefix
        /// blocks and state checkpoints from the picture on.
        media_hash: Option<u64>,
        media_items: Vec<(usize, u64)>,
        sampling: Box<crate::sampling::SamplingParams>,
        constraint: Option<Box<llguidance::Matcher>>,
        images: Box<ImageOverrides>,
        /// Set for a beam search (`use_beam_search`): the request is run by `submit_beam` instead of the sampler.
        beam: Option<Box<crate::beam::BeamParams>>,
        output: GenerationTx,
    },
    /// A block-diffusion request (diffusion mode only; autoregressive requests take the ordinary Submit path).
    SubmitDiffusion {
        request_id: String,
        prompt: Vec<i64>,
        max_tokens: usize,
        sampling: Box<crate::sampling::SamplingParams>,
        stop_strings: Vec<String>,
        /// The state's cached stop-string decoder (only set when `stop_strings` is non-empty).
        stop_decode: Option<std::sync::Arc<dyn crate::diffusion_lm::generate::StopDecode>>,
        req: Box<crate::diffusion_lm::DiffusionRequest>,
        features: Vec<(bool, String)>,
        /// `cache_salt` of the request (0: none), for the prefix-cache chain.
        prefix_salt: u64,
        output: GenerationTx,
    },
    Embed {
        tokens: Vec<i64>,
        pooling: String,
        output: tokio::sync::oneshot::Sender<Result<Vec<f32>, String>>,
    },
    /// The hidden states at some positions of prompts with a common start, for a decision model that scores them with its own head.
    Hidden {
        prompts: Vec<(Vec<i64>, Vec<usize>)>,
        output: tokio::sync::oneshot::Sender<HiddenStates>,
    },
    /// One whole prompt through the CPU decision pass (non-causal / span heads); no KV cache is touched.
    DecisionPass {
        kind: crate::rust_decoder::decision_pass::PassKind,
        tokens: Vec<i64>,
        scopes: Vec<i32>,
        backbone_layers: usize,
        prefix: Option<crate::rust_decoder::decision_pass::PrefixState>,
        fill_rows: usize,
        output: tokio::sync::oneshot::Sender<DecisionHidden>,
    },
    /// One whole prompt with granite-switch slots (causal), with the model's own weights.
    DecisionPassSwitch {
        tokens: Vec<i64>,
        slots: Vec<usize>,
        switch: std::sync::Arc<crate::server::decision::switch::SwitchWeights>,
        prefix: Option<crate::rust_decoder::decision_pass::PrefixState>,
        fill_rows: usize,
        output: tokio::sync::oneshot::Sender<DecisionHidden>,
    },
    /// Logits of single hidden rows (byte offsets into the pass output) of a decision pass:
    /// only those rows go through the LM head, the rest of the prompt is not multiplied
    /// by the vocabulary.
    DecisionLogitsRows {
        hidden: Vec<f32>,
        rows: Vec<usize>,
        output: tokio::sync::oneshot::Sender<Result<Vec<f32>, String>>,
    },
    /// `GET /admin/prefix-cache`: what the prefix cache holds right now.
    Stats {
        output: tokio::sync::oneshot::Sender<Value>,
    },
    /// `GET /admin/prefix-blocks`: the chain hashes of the blocks the prefix cache holds
    /// (for the router's block-aware pick), newest first.
    PrefixBlocks {
        output: tokio::sync::oneshot::Sender<(Vec<u64>, usize)>,
    },
    /// `DELETE /admin/prefix-cache`: empty it and give the blocks back.
    ClearPrefixCache {
        output: tokio::sync::oneshot::Sender<Result<usize, String>>,
    },
    /// `POST /admin/disagg/export`: the cached KV blocks of a prompt, for a decode server.
    KvExport {
        tokens: Vec<i64>,
        output: tokio::sync::oneshot::Sender<Result<crate::kv_transfer::KvChain, String>>,
    },
    /// `POST /admin/disagg/import`: KV blocks computed by a prefill server.
    KvImport {
        chain: Box<crate::kv_transfer::KvChain>,
        output: tokio::sync::oneshot::Sender<Result<(usize, usize), String>>,
    },
    /// `POST /admin/prefix-cache/pin`: keep the cached blocks of a prompt out of eviction (or let them go).
    PinPrefix {
        tokens: Vec<i64>,
        pin: bool,
        output: tokio::sync::oneshot::Sender<Result<crate::runtime::PinOutcome, String>>,
    },
    /// Elastic VRAM (`POST /v1/vram`): resize the expert pool between steps on this
    /// (the worker) thread, so no step observes a half-resized pool. Carries only the
    /// reserve: the free figure is asked from the model's backend inside the resize,
    /// at the moment it runs; answers with the outcome (or the refusal's message).
    VramResize {
        target_free_bytes: u64,
        reserve_mib: u64,
        output: tokio::sync::oneshot::Sender<Result<crate::rust_decoder::ElasticOutcome, (u16, String)>>,
    },
    /// Elastic VRAM status (`GET /v1/vram`): read the pool state on the worker
    /// thread without touching it. Its own command — a client cannot forge a
    /// status ask through `POST /v1/vram` (the old `u64::MAX` reserve sentinel
    /// is refused there by name).
    VramStatus {
        output: tokio::sync::oneshot::Sender<Result<crate::rust_decoder::ElasticStatus, (u16, String)>>,
    },
    /// Reload the vision tower after an idle unload (`--vision-idle-unload`): the
    /// runtime owns the model mapping the reload reads; the AppState only downgrades
    /// the encoder. Answers with the reloaded encoder, its recogniser twin, and the
    /// generation of this load (or the reload's reason).
    VisionTower {
        output: tokio::sync::oneshot::Sender<Result<VisionTowerReply, String>>,
    },
    /// Drop the vision tower after its idle time (`--vision-idle-unload`): the runtime
    /// drops its strong handle and answers the generation it dropped (`None`: none was
    /// loaded). The idle thread clears its weak mirror only for that same generation.
    VisionUnload {
        output: std::sync::mpsc::Sender<Option<u64>>,
    },
    /// `GET /admin/kv-tier`: the disk tier's counters.
    KvTierStats {
        output: tokio::sync::oneshot::Sender<Value>,
    },
    /// `DELETE /admin/kv-tier`: drop every stored block.
    ClearKvTier {
        output: tokio::sync::oneshot::Sender<usize>,
    },
    /// `POST /slots/{id}?action=save|restore|erase`: save, restore or erase the prompt cache of one slot.
    Slot {
        slot: usize,
        action: String,
        filename: String,
        output: tokio::sync::oneshot::Sender<Result<crate::runtime::SlotOutcome, String>>,
    },
}

/// The `traceparent` the HTTP middleware put on this request (empty outside a request):
/// the span of the request carries the same trace id as the router's span before it.
fn traceparent_of_request() -> String {
    // The middleware stores the context in the task-local caller; the header itself is not
    // reachable from here, so the span carries the request id the caller knows. The router
    // forwards its own traceparent header to the engine, which the middleware keeps and
    // echoes on the response; the span attribute records the caller request id as the link.
    security::current_caller().map(|c| c.request_id).unwrap_or_default()
}

/// `cache_salt` of a request: a string or a number, folded into 64 bits. 0 means "no isolation".
fn cache_salt_of(body: &Value) -> u64 {
    let Some(value) = body.get("cache_salt") else {
        return 0;
    };
    let text = match value {
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        _ => return 0,
    };
    if text.is_empty() {
        return 0;
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}


#[derive(Clone)]
struct GenerationTx {
    inner: tokio_mpsc::Sender<Result<crate::runtime::TokenEvent, String>>,
    error: Arc<std::sync::Mutex<Option<String>>>,
    /// When the request was handed to the worker, for the queue-time histogram.
    submitted: Instant,
}
impl GenerationTx {
    fn is_closed(&self) -> bool {
        self.inner.is_closed()
    }
    /// Events that fit into the channel right now.
    fn room(&self) -> usize {
        self.inner.capacity()
    }
    fn send(&self, event: Result<crate::runtime::TokenEvent, String>) -> Result<(), ()> {
        self.send_with_timeout(event, std::time::Duration::from_secs(30))
    }

    fn send_with_timeout(
        &self,
        mut event: Result<crate::runtime::TokenEvent, String>,
        timeout: std::time::Duration,
    ) -> Result<(), ()> {
        let deadline = Instant::now() + timeout;
        loop {
            match self.inner.try_send(event) {
                Ok(()) => return Ok(()),
                Err(tokio_mpsc::error::TrySendError::Closed(_)) => return Err(()),
                Err(tokio_mpsc::error::TrySendError::Full(unsent)) => {
                    if Instant::now() >= deadline {
                        *security::lock(&self.error) =
                            Some("client output buffer is full; generation cancelled".into());
                        return Err(());
                    }
                    event = unsent;
                    thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
    }
}
struct GenerationRx {
    observation: crate::metrics::Generation,
    inner: tokio_mpsc::Receiver<Result<crate::runtime::TokenEvent, String>>,
    error: Arc<std::sync::Mutex<Option<String>>>,
    _permit: tokio::sync::OwnedSemaphorePermit,
    /// Token budget and counters of the calling API key / HTTP request.
    /// Behind a cell so a realtime guess release can attach the caller to
    /// the already running job (its later tokens then charge as usual).
    caller: std::sync::Arc<std::sync::Mutex<Option<security::Caller>>>,
    /// Generated tokens seen through `recv`; counted while `caller` is locked, so a release charges each token once.
    generated: Arc<std::sync::atomic::AtomicUsize>,
}
impl GenerationRx {
    async fn recv(&mut self) -> Option<Result<crate::runtime::TokenEvent, String>> {
        match self.inner.recv().await {
            Some(event) => {
                if let Ok(token) = &event {
                    self.observation.token();
                    let caller = security::lock(&self.caller);
                    self.generated.fetch_add(1, Ordering::Relaxed);
                    if let Some(caller) = caller.as_ref() {
                        caller.stats.completion_tokens.fetch_add(1, Ordering::Relaxed);
                        if token.cached_prompt_tokens > 0 {
                            caller.stats.cached_tokens.store(token.cached_prompt_tokens as u64, Ordering::Relaxed);
                        }
                        if let Some(limiter) = &caller.limiter {
                            limiter.charge_tokens(1);
                        }
                    }
                    if token.request_finished {
                        self.observation.finish(token.finish_reason.unwrap_or("stop"));
                        if let Some(stats) = &token.diffusion_stats {
                            self.observation.diffusion_passes = stats.passes;
                            self.observation.diffusion_committed = stats.committed_tokens;
                        }
                    }
                }
                Some(event)
            }
            None => security::lock(&self.error).take().map(Err),
        }
    }

    fn generated_count(&self) -> usize {
        self.generated.load(Ordering::Relaxed)
    }
}

/// Budget forcing for `thinking_budget`: the state of a request whose reasoning block is cut after a number of tokens.
struct BudgetControl {
    state: Arc<AppState>,
    request_id: String,
    prompt: Vec<i64>,
    sampling: crate::sampling::SamplingParams,
    max_tokens: usize,
    spec: ReasoningSpec,
    machine: crate::thinking::BudgetMachine,
    /// Every token produced so far, the forced ones included.
    ids: Vec<u32>,
}

impl BudgetControl {
    /// Looks at one more generated token. When the reasoning block is still open at the budget, returns the tokens that end it
    /// (the closing tag and a line break); the caller continues the generation from there.
    fn observe(&mut self, event: &crate::runtime::TokenEvent) -> Option<Vec<u32>> {
        use crate::thinking::{Probe, Step};
        self.ids.push(event.token_id as u32);
        if event.finished {
            self.machine.finish();
            return None;
        }
        let (state, spec, ids) = (&self.state, &self.spec, &self.ids);
        let mut close = None;
        let step = self.machine.on_token(|| {
            let Ok(text) = decode_chat_text(&state.tokenizer, ids, Some(spec)) else {
                return Probe::Absent;
            };
            let probe = spec.parser.probe(&text);
            if probe == Probe::Open {
                close = spec.parser.close_tag(&text);
            }
            probe
        });
        if step != Step::Force {
            return None;
        }
        let tail = state.tokenizer.encode_without_bos(&format!("
{}

", close?)).ok()?;
        // no room left for an answer: the length limit ends the reply as it would without a budget
        if tail.is_empty() || self.max_tokens <= self.ids.len() + tail.len() {
            return None;
        }
        self.ids.extend(&tail);
        Some(tail)
    }

    /// The second part of the request: the prompt, the reasoning so far and the closing tag, then the answer.
    fn continuation(&self) -> Result<GenerationRx, String> {
        let mut prompt = self.prompt.clone();
        prompt.extend(self.ids.iter().map(|id| i64::from(*id)));
        let mut sampling = self.sampling.clone();
        sampling.min_tokens = sampling.min_tokens.saturating_sub(self.ids.len());
        submit_constrained(
            &self.state,
            &format!("{}.answer", self.request_id),
            prompt,
            self.max_tokens - self.ids.len(),
            sampling,
            None,
            ImageOverrides::default(),
            0,
        )
        .map_err(|_| "the server could not continue the reply after the thinking budget (it is busy)".to_owned())
    }
}

/// The token stream of a chat request. With a thinking budget it ends the reasoning block itself: when the budget's tokens are
/// used up and the block is open, the closing tag is delivered as if the model had written it, the first generation is
/// cancelled and a second one continues from prompt + reasoning + tag. The caller sees one uninterrupted stream.
struct ReasoningRx {
    rx: Option<GenerationRx>,
    control: Option<BudgetControl>,
    queue: std::collections::VecDeque<crate::runtime::TokenEvent>,
    /// The reasoning block was cut: the tokens in `queue` come first, then the continuation starts.
    resume: bool,
    resumed: bool,
    prompt_tokens: usize,
}

impl ReasoningRx {
    fn new(rx: GenerationRx, control: Option<BudgetControl>) -> Self {
        let prompt_tokens = control.as_ref().map_or(0, |c| c.prompt.len());
        Self { rx: Some(rx), control, queue: Default::default(), resume: false, resumed: false, prompt_tokens }
    }

    /// A reply that is not generated: the events of an answer from the output cache, delivered through the same code as a live generation.
    /// It carries its own observation so the recent ring records the replay (prompt length
    /// set at birth) even though no worker generation ran.
    fn replayed(events: Vec<crate::runtime::TokenEvent>, state: &AppState, prompt_tokens: usize) -> Self {
        // A replay from the output cache is not a generation: the ring records it as
        // "from the cache" and no histogram or counter sees it (Review 2 point 6).
        let mut observation = state.metrics.observability.generation_with_prompt(prompt_tokens);
        for event in &events {
            observation.replayed_token();
            if event.request_finished {
                observation.finish_replay(event.finish_reason.unwrap_or("stop"));
                break;
            }
        }
        Self { rx: None, control: None, queue: events.into(), resume: false, resumed: false, prompt_tokens }
    }

    fn timings(&mut self, prompt_tokens: usize) -> Value {
        match self.rx.as_mut() {
            Some(rx) => rx.observation.timings(prompt_tokens),
            None => Value::Null,
        }
    }

    async fn recv(&mut self) -> Option<Result<crate::runtime::TokenEvent, String>> {
        if let Some(event) = self.queue.pop_front() {
            return Some(Ok(event));
        }
        if self.resume {
            self.resume = false;
            // the first part must release its slot before the second one asks for one
            self.rx = None;
            match self.control.as_ref()?.continuation() {
                Ok(rx) => {
                    self.rx = Some(rx);
                    self.resumed = true;
                }
                Err(error) => return Some(Err(error)),
            }
        }
        let item = self.rx.as_mut()?.recv().await?;
        let mut event = match item {
            Ok(event) => event,
            Err(error) => return Some(Err(error)),
        };
        if self.resumed {
            // the continuation reports the cache hits of the longer prompt
            event.cached_prompt_tokens = event.cached_prompt_tokens.min(self.prompt_tokens);
        } else if let Some(control) = self.control.as_mut() {
            if let Some(tail) = control.observe(&event) {
                for id in tail {
                    self.queue.push_back(crate::runtime::TokenEvent {
                        token_id: i64::from(id),
                        finished: false,
                        finish_reason: None,
                        logprobs: None,
                        request_finished: false,
                        diffusion_stats: None,
                        timed_out: false,
                        ..event.clone()
                    });
                }
                self.resume = true;
            }
        }
        Some(Ok(event))
    }
}

/// The `--asr-model` sidecar: a recogniser engine loaded beside the main
/// model. Built by `serve.rs` (which owns device planning and therefore the
/// memory reserve) and started by `serve` on its own worker thread.
pub struct AsrEngineSpec {
    pub runtime: InferenceRuntime,
    pub tokenizer: TokenizerBundle,
    pub facts: ModelFacts,
    pub model_name: String,
}

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_name: String,
    /// Authentication, limits, timeouts, CORS, TLS, logging (see `options.rs`).
    pub http: HttpOptions,
    pub facts: ModelFacts,
    /// Sampling defaults used when a request does not set the parameter (`--temp`, `--top-p`, `--top-k`).
    pub default_temperature: Option<f64>,
    pub default_top_p: Option<f64>,
    pub default_top_k: Option<usize>,
    pub sampling_defaults: crate::sampling::SamplingParams,
    /// --tool-parser: a parser id, or auto/absent to choose from the chat template.
    pub tool_parser: Option<String>,
    /// --reasoning-parser: a reasoning format id, or auto/absent to choose from the chat template.
    pub reasoning_parser: Option<String>,
    /// Jump-forward decoding of grammar-constrained requests (`--no-jump-forward`, `FLLM_JUMP_FORWARD=off`).
    pub jump_forward: bool,
    /// The opened GGUF mapping, kept for decision heads that Lexical rows need (CLEF).
    pub mapping: Option<std::sync::Arc<fllm_gguf_probe::MappedGguf>>,
    /// Block-diffusion start defaults (`--diffusion-mode`, `--diffusion-max-passes`, `--diffusion-threshold`):
    /// a request field wins over them, the model defaults win over both being absent.
    pub diffusion_mode: Option<crate::diffusion_lm::DiffusionMode>,
    pub diffusion_max_passes: Option<usize>,
    pub diffusion_threshold: Option<f32>,
    /// Directory of `POST /slots/{id}` save/restore/erase (`--slot-save-path`); `None`: the actions answer that they are off.
    pub slot_save_path: Option<std::path::PathBuf>,
    /// A Qwen3-TTS checkpoint directory to serve `POST /v1/audio/speech` from
    /// (`--tts-model`); `None` when the loaded model itself is not one.
    pub tts_model_dir: Option<std::path::PathBuf>,
    /// Codec threads for the TTS model (the serve `--threads` value).
    pub tts_threads: usize,
    /// Talker precision storage for the TTS checkpoint (`--tts-quant`).
    pub tts_kind: crate::tts::talker::LinKind,
    /// TTS checkpoint already loaded by the binary (so startup does not
    /// load it twice); takes precedence over `tts_model_dir`.
    pub tts_model_preloaded: Option<Arc<crate::tts::TtsModel>>,
    /// Realtime voice settings (recogniser/voice models, session limits); see `HttpOptions`.
    pub realtime: RealtimeOptions,
    /// The vision tower's reload source (`--vision-idle-unload`); `None` when the
    /// model has no tower. Only the source is taken from the runtime's tower at
    /// build (for the capability snapshot): the runtime's session slot is the one
    /// strong owner, and a clone kept here would hold the tower (and its mmproj
    /// mapping) alive through every idle unload.
    pub vision_source: Option<crate::vision::TowerSource>,
    /// `--vision-idle-unload` in force (0: never unload the tower).
    pub vision_idle_unload: std::time::Duration,
    /// `--vram-reserve-mib` at start: applied once after the model is up (the pool
    /// shrinks to keep this much of the device free); 0 keeps nothing free.
    pub vram_reserve_mib: u64,
    /// Response-cache switch for this server (`FLLM_OUTPUT_CACHE=off` in `serve`;
    /// the test harness sets it per state instead of process-wide env): true builds
    /// the cache from the environment as before.
    pub output_cache: bool,
    /// Prefix-cache switch for this server (`FLLM_PREFIX_CACHE=off` in `serve`;
    /// the harness sets it per runtime instead of process-wide env): true leaves
    /// the runtime's prefix cache as built.
    pub prefix_cache: bool,
    /// `--asr-model` sidecar engine; `None` (the default everywhere else)
    /// leaves every route exactly as it was.
    pub asr_engine: Option<AsrEngineSpec>,
}

/// Settings of the `/v1/realtime` route.
#[derive(Clone, Debug)]
pub struct RealtimeOptions {
    pub max_sessions: usize,
    pub idle_timeout: std::time::Duration,
    pub write_timeout: std::time::Duration,
}

impl Default for RealtimeOptions {
    fn default() -> Self {
        RealtimeOptions { max_sessions: 8, idle_timeout: std::time::Duration::from_secs(300), write_timeout: std::time::Duration::from_secs(10) }
    }
}

/// Temperature of an OpenAI-style request that sets none and whose model ships no `generation_config.json` sampling
/// values: the OpenAI and vLLM default (the engine used to answer greedily).
const OPENAI_DEFAULT_TEMPERATURE: f64 = 1.0;
/// Token limit of a request that forces a tool call (`tool_choice` required or a named function) and sets no `max_tokens`.
const FORCED_CALL_DEFAULT_MAX_TOKENS: usize = 8192;

/// Ollama built-in sampling defaults, used on `/api/chat` and `/api/generate` when neither the request, the command
/// line nor the model sets a value.
const OLLAMA_DEFAULT_TEMPERATURE: f64 = 0.8;
const OLLAMA_DEFAULT_TOP_P: f64 = 0.9;
const OLLAMA_DEFAULT_TOP_K: usize = 40;

/// What a worker that has not made progress for this long counts as: stuck. `/ready` answers 503 then.
const WORKER_STALL_MS: u64 = 120_000;

/// A router and worker channel for `state`, without any socket (the unit tests drive them directly).
struct Built {
    state: Arc<AppState>,
    router: Router,
    worker_rx: std_mpsc::Receiver<WorkerCommand>,
    metrics: Arc<Metrics>,
    jump_forward: Option<Arc<crate::structured::JumpForward>>,
}

/// One engine's HTTP state (main model or `--asr-model` sidecar) without a
/// router: the sidecar runs on this state and its worker channel alone.
/// `config` is consumed; the caller keeps clones of the few fields the
/// router still needs (`http` limits).
/// What one engine's state build hands back: the state, its worker channel,
/// its metrics and the jump-forward table for its runtime.
type BuiltState = (Arc<AppState>, std_mpsc::Receiver<WorkerCommand>, Arc<Metrics>, Option<Arc<crate::structured::JumpForward>>);

fn build_state(
    runtime: &InferenceRuntime,
    tokenizer: TokenizerBundle,
    config: ServerConfig,
    asr_state: Option<Arc<AppState>>,
) -> Result<BuiltState, String> {
    validate_chat_template(runtime.model.chat_template())?;
    let chat_template = normalize_chat_template(runtime.model.chat_template());
    let tool_chat_template = normalize_chat_template(runtime.model.tool_chat_template());
    let max_context = runtime.model.max_context();
    let model_arch = runtime.model.model_arch().to_owned();
    let diffusion_cfg = runtime.diffusion_config().cloned();
    let hidden_size = runtime.model.hidden_size();
    let max_sequences = runtime.model.max_sequences();
    let queue = config.http.max_queue.unwrap_or(8 * max_sequences);
    let server_metrics = Arc::new(Metrics {
        observability: Arc::new(crate::metrics::Metrics::new()),
        started: Instant::now(),
        heartbeat_ms: AtomicU64::new(0),
        worker_panics: AtomicU64::new(0),
        group_dead: AtomicBool::new(false),
        group_restarting: AtomicBool::new(false),
        group_dead_cause: Arc::default(),
        restart_after_secs: AtomicU64::new(5),
        queue_rejections: AtomicU64::new(0),
        stall_ms: AtomicU64::new(WORKER_STALL_MS),
        #[cfg(test)]
        inject_panic: AtomicU64::new(0),
        #[cfg(test)]
        inject_delay_ms: AtomicU64::new(0),
        #[cfg(test)]
        vision_hold: std::sync::Mutex::new(None),
        requests: AtomicU64::new(0),
        generated_tokens: AtomicU64::new(0),
        forward_calls: AtomicU64::new(0),
        forced_tokens: AtomicU64::new(0),
        jumps: AtomicU64::new(0),
        rows_total: AtomicU64::new(0),
        multi_row_calls: AtomicU64::new(0),
        max_rows: AtomicU64::new(0),
        prefill_rows: AtomicU64::new(0),
        decode_rows: AtomicU64::new(0),
        draft_proposed: AtomicU64::new(0),
        draft_accepted: AtomicU64::new(0),
        scheduler_ns: AtomicU64::new(0),
        batch_build_ns: AtomicU64::new(0),
        model_forward_ns: AtomicU64::new(0),
        postprocess_ns: AtomicU64::new(0),
        slots_running: AtomicU64::new(0),
        slots_waiting: AtomicU64::new(0),
        running_slots: std::sync::Mutex::new(Vec::new()),
        slot_rows: std::sync::Mutex::new(Vec::new()),
    });
    server_metrics.observability.set_model_name(&config.model_name);
    let (worker_tx, worker_rx) = std_mpsc::channel::<WorkerCommand>();
    let tool_parser = crate::tool_parsers::select(&model_arch, &format!("{chat_template}\n{tool_chat_template}"), config.tool_parser.as_deref())?;
    // the call markers of the formats that have a tool-call grammar must be reachable by that grammar (see `grammar_factory_with`)
    let grammar_markers = if matches!(tool_parser.id(), "hermes" | "qwen3_coder" | "llama3" | "mistral" | "granite3") { tool_parser.markers() } else { Vec::new() };
    let grammar_factory = Arc::new(tokenizer.grammar_factory_with(&grammar_markers)?);
    let tokenizer = Arc::new(tokenizer);
    let jump_forward = config.jump_forward.then(|| {
        let encoder = tokenizer.clone();
        Arc::new(crate::structured::JumpForward::new(
            grammar_factory.tok_env().clone(),
            Some(Box::new(move |text: &str| encoder.encode_plain(text).ok())),
        ))
    });
    let reasoning_family = Family::select(&chat_template, config.reasoning_parser.as_deref())?;
    let thinking = crate::thinking::ThinkingCaps::detect(&chat_template, reasoning_family, &model_arch);
    tracing::info!("tool parser: {}, reasoning parser: {:?}, thinking: {}", tool_parser.id(), reasoning_family, thinking.control.name());
    let cache_identity = cache_gate::identity(&config.model_name, &model_arch, &chat_template, &tool_chat_template);
    let cache = if config.output_cache { cache_gate::from_env() } else { cache_gate::off_cache() };
    // tenant-scoped answers with a shared prefix cache would still share KV blocks: say it loudly instead of pretending
    if matches!(cache.scope(), crate::cache::response_cache::Scope::Tenant)
        && !matches!(std::env::var("FLLM_PREFIX_CACHE").unwrap_or_default().trim().to_ascii_lowercase().as_str(), "off" | "0" | "no" | "false")
    {
        tracing::warn!(
            "FLLM_CACHE_SCOPE=tenant isolates cached answers, but the prefix cache still shares KV blocks between requests; set FLLM_PREFIX_CACHE=off (or run one server per tenant) for real isolation"
        );
    }
    let cache_stats = cache.stats();
    tracing::info!(
        "output cache: {} (scope {}, {} MiB, ttl {} s)",
        if cache.enabled() { "on" } else { "off" },
        cache.scope().name(),
        cache_stats["max_bytes"].as_u64().unwrap_or(0) / (1 << 20),
        cache_stats["ttl_seconds"].as_u64().unwrap_or(0)
    );
    let http_context = http::HttpContext::new(config.http.clone())?;
    if let Some(path) = &config.http.usage_log {
        let log = usage::UsageLog::open(path, config.http.usage_include_prompt);
        if !log.available() {
            tracing::warn!("the usage log {} could not be opened; usage records are dropped and counted", path.display());
        }
        usage::set_shared(Arc::new(log));
    }
    let ready = Arc::new(AtomicBool::new(false));
    let decision = config.facts.decision.as_ref().map(|spec| decision::DecisionModel::new(spec, &tokenizer, config.mapping.clone()).map(Arc::new));
    match &decision {
        Some(Ok(model)) => println!("[fllm] decision model ({}): POST /v1/systemone", model.type_name()),
        Some(Err(message)) => println!("[fllm] warning: {message}"),
        None => {}
    }
    let state = Arc::new(AppState {
        model_name: config.model_name,
        model_arch,
        chat_template,
        tool_chat_template,
        tool_parser,
        reasoning_family,
        thinking,
        tokenizer,
        grammar_factory,
        worker: worker_tx,
        next_request: AtomicU64::new(1),
        metrics: server_metrics.clone(),
        http: http_context.clone(),
        aliases: std::sync::RwLock::new(config.http.model_aliases.clone()),
        decision,
        facts: config.facts,
        ready,
        keep_alive: std::sync::Mutex::new(None),
        max_context,
        max_sequences,
        max_batched_tokens: runtime.scheduler.cfg.max_num_batched_tokens,
        threads: runtime.model.threads().max(1) as usize,
        prefill_threads: runtime.model.prefill_threads().max(1) as usize,
        speculative_method: runtime.speculative_status().0.name(),
        num_speculative_tokens: runtime.speculative_status().1,
        on_device: runtime.accelerator_backend().is_some_and(|b| b.name() != "CPU"),
        device_index: runtime.accelerator_backend().map_or(0, |b| b.device_id()),
        shared_choices: runtime.supports_shared_choices(),
        hidden_size,
        // requests running plus requests waiting for a sequence slot; a request beyond that gets 429 with Retry-After
        admission: Arc::new(tokio::sync::Semaphore::new(max_sequences + queue)),
        studio_config: std::sync::RwLock::new(api::studio::StudioRuntimeConfig {
            sampling: config.sampling_defaults,
            override_temperature: config.default_temperature,
            override_top_p: config.default_top_p,
            override_top_k: config.default_top_k,
            system_prompt: String::new(),
            cpu_tier_cap: None,
        }),
        vision: std::sync::Mutex::new(runtime.vision_tower.as_ref().map(|t| t.weak().0)),
        asr: runtime.vision_tower.as_ref().and_then(|t| t.weak().1),
        vision_admission: Arc::new(tokio::sync::Semaphore::new(crate::vision::preprocess::MediaLimits::get().concurrency)),
        cache,
        cache_identity,
        draining: Arc::new(AtomicBool::new(false)),
        exit_signal: Arc::new(tokio::sync::Notify::new()),
        tracer: Arc::new(crate::telemetry::Tracer::from_env()),
        coalesce: crate::cache::coalescer::Coalescer::new(),
        image_cache: Arc::new(std::sync::Mutex::new(
            crate::image_gen::ImageEngineCache::from_runtime_backend(runtime.accelerator_backend()),
        )),
        video_cache: Arc::new(std::sync::Mutex::new(
            crate::video_gen::VideoEngineCache::from_runtime_backend(runtime.accelerator_backend()),
        )),
        video_job: Arc::new(api::media::VideoJobTracker::default()),
        diffusion: diffusion_cfg,
        diffusion_stop_decode: std::sync::OnceLock::new(),
        diffusion_mode: config.diffusion_mode,
        diffusion_max_passes: config.diffusion_max_passes,
        diffusion_threshold: config.diffusion_threshold,
        slot_save_path: config.slot_save_path.clone(),
        stateful: runtime.model.is_stateful(),
        tts: match &config.tts_model_preloaded {
            Some(m) => Some(Ok(m.clone())),
            None => {
                let dir = config.tts_model_dir.clone();
                dir.as_ref().map(|d| api::speech::load_for_state(d, config.tts_threads.max(1), config.tts_kind))
            }
        },
        tts_semaphore: Arc::new(tokio::sync::Semaphore::new(api::speech::concurrency())),
        realtime: config.realtime.clone(),
        realtime_state: Arc::new(api::realtime::RealtimeState::new(config.realtime.max_sessions)),
        realtime_voice: Arc::new(std::sync::Mutex::new(api::realtime::VoiceRegistry::default())),
        asr_state,
        telemetry_sampler: crate::live_telemetry::sampler(),
        vram_resizing: Arc::new(std::sync::Mutex::new(false)),
        vram_reserve_mib: Arc::new(std::sync::Mutex::new(config.vram_reserve_mib)),
        vision_source: runtime.vision_source.clone(),
        vision_markers: runtime.vision_tower.as_ref().map_or((false, false, false), |t| {
            let encoder = &t.encoder.0;
            (
                encoder.marker(crate::vision::MediaKind::Image).is_some(),
                encoder.marker(crate::vision::MediaKind::Video).is_some(),
                encoder.marker(crate::vision::MediaKind::Audio).is_some(),
            )
        }),
        vision_gen: std::sync::Mutex::new(if runtime.vision_tower.is_some() { 1 } else { 0 }),
        vision_last_used: std::sync::Mutex::new(std::time::Instant::now()),
        vision_in_use: std::sync::Mutex::new(0),
        vision_idle_unload: config.vision_idle_unload,
    });
    Ok((state, worker_rx, server_metrics, jump_forward))
}

fn build(runtime: &InferenceRuntime, tokenizer: TokenizerBundle, config: ServerConfig, asr_state: Option<Arc<AppState>>) -> Result<Built, String> {
    let max_body_bytes = config.http.max_body_bytes;
    let (state, worker_rx, server_metrics, jump_forward) = build_state(runtime, tokenizer, config, asr_state)?;
    let http_context = state.http.clone();
    // The realtime voice output speaks with the same checkpoint (and
    // the same concurrency semaphore) as /v1/audio/speech.
    if let Some(Ok(model)) = &state.tts {
        let factory = crate::tts::realtime::tts_voice_factory(model.clone(), state.tts_semaphore.clone());
        security::lock(&state.realtime_voice).register_voice_output(factory);
    }
    let upload_limit = api::batches::max_upload_bytes();
    // the provider list follows the model FastFlowLM runs on an AMD NPU
    api::amd_npu::install();
    let router = Router::new()
        .route("/", get(webui).head(api::ollama_extra::head_root))
        .route("/studio/runner.js", get(|| async { crate::webui::runner() }))
        .route("/studio/voice-worklet.js", get(|| async { crate::webui::voice_worklet() }))
        .route("/studio/catalogue/{lang}", get(catalogue))
        .route("/health", get({
            let st = state.clone();
            move || {
                let st = st.clone();
                async move { health_app(&st).await }
            }
        }))
        .route("/ready", get(ready_check))
        .route("/metrics", get(metrics))
        .route("/v1/telemetry", get(telemetry_snapshot))
        .route("/admin/cache", get(admin_cache).delete(admin_cache_clear))
        .route("/admin/drain", post(admin_drain).delete(admin_undrain))
        .route("/admin/exit", post(admin_exit))
        .route("/admin/telemetry", get(admin_telemetry))
        .route("/admin/config", get(admin_config))
        .route("/admin/diagnostics", get(admin_diagnostics))
        .route("/admin/prefix-cache", get(admin_prefix_cache).delete(admin_prefix_cache_clear))
        .route("/admin/prefix-blocks", get(admin_prefix_blocks))
        .route("/admin/keys", get(admin_list_keys).post(admin_create_key))
        .route("/admin/keys/{id}/rotate", post(admin_rotate_key))
        .route("/admin/usage", get(admin_usage))
        .route("/admin/usage/export", get(admin_usage_export))
        .route("/admin/audit", get(admin_audit))
        .route("/admin/kv-tier", get(admin_kv_tier).delete(admin_kv_tier_clear))
        .route("/v1/vram", get(vram_status).post(vram_resize))
        .route("/admin/prefix-cache/pin", post(admin_prefix_pin))
        .route("/admin/disagg/export", post(admin_disagg_export))
        .route("/admin/disagg/import", post(admin_disagg_import).layer(DefaultBodyLimit::max(DISAGG_MAX_BODY.min(usize::MAX as u64) as usize)))
        .route("/version", get(api::vllm::version))
        .route("/is_sleeping", get(api::vllm::is_sleeping))
        .route("/health_generate", get(health_generate))
        .route("/api/studio/status", get(api::studio::status))
        .route("/api/studio/config", post(api::studio::update_config))
        .route("/api/studio/hardware", get(api::studio::hardware))
        .route("/api/studio/plan", post(api::studio::plan))
        .route("/api/studio/npu", get(api::npu::state))
        .route("/api/studio/npu/setup", post(api::npu::start_setup).delete(api::npu::remove_runtime))
        .route("/api/studio/npu/amd", get(api::amd_npu::state).post(api::amd_npu::action))
        .route("/api/studio/hf-account", get(api::studio::hf_account).post(api::studio::hf_login))
        .route("/api/studio/open-url", post(api::studio::open_url))
        .route("/api/studio/extract", post(api::extract::extract).layer(DefaultBodyLimit::max(api::extract::MAX_UPLOAD_BYTES)))
        .route("/api/studio/update", get(api::studio::update_status))
        .route("/api/studio/update/install", post(api::studio::update_install))
        .route("/api/studio/selftest-cpu", post(api::studio::selftest_cpu))
        .route("/api/studio/gpu-check", post(api::studio::gpu_check))
        .route("/api/studio/models", get(api::studio::models_hub))
        .route("/api/studio/hf-files", get(api::studio::hf_files))
        .route("/api/studio/models/pull", post(api::studio::pull_model))
        .route("/api/studio/models/load", post(api::studio::load_model))
        .route("/api/studio/voice/load", post(api::studio::load_voice))
        .route("/api/studio/models/search", get(api::studio::search_models))
        .route("/api/studio/models/progress", get(api::studio::model_progress))
        .route("/api/studio/models/cache", delete(api::studio::delete_cached_model))
        .route("/api/studio/models/local", post(api::studio::add_local_model).delete(api::studio::remove_local_model))
        .route("/api/studio/models/unload", post(api::studio_ops::unload_model))
        .route("/api/studio/models/downloads", post(api::studio_ops::download_action))
        .route("/api/studio/pick-file", post(api::studio_ops::pick_file))
        .route("/api/studio/models/inspect", post(api::studio::inspect_model))
        .route("/api/studio/models/autotune", post(api::studio_ops::auto_tune_options))
        .route("/api/studio/models/convert", post(api::studio_ops::start_convert_job))
        .route("/api/studio/models/convert/status", get(api::studio_ops::convert_job_status))
        .route("/api/studio/fs/browse", get(api::studio::browse_files))
        .route("/api/studio/settings", get(api::studio_ops::get_settings).post(api::studio_ops::update_settings))
        .route("/api/studio/engine", get(api::studio_ops::get_engine).post(api::studio_ops::update_engine))
        .route("/api/studio/restart", post(api::studio_ops::restart_server))
        .route("/api/studio/logs", get(api::studio_ops::logs))
        .route("/api/studio/hf-readme", get(api::studio_ops::hf_readme))
        .route("/api/studio/keys", get(api::studio::list_keys).post(api::studio::create_key))
        .route("/api/studio/keys/{id}", delete(api::studio::delete_key))
        .route("/api/studio/mcp/servers", get(api::mcp::servers).post(api::mcp::upsert).delete(api::mcp::remove))
        .route("/api/studio/mcp/registry", get(api::mcp_registry::search))
        .route("/api/studio/mcp/restart", post(api::mcp::restart))
        .route("/api/studio/mcp/tools", get(api::mcp::tools))
        .route("/api/studio/mcp/call", post(api::mcp::call))
        .route("/tool-media/{file}", get(api::mcp::media_file))
        .route("/api/studio/mcp/resources", post(api::mcp::resources))
        .route("/api/studio/mcp/resource", post(api::mcp::resource))
        .route("/api/studio/providers", get(api::providers::list).post(api::providers::upsert).delete(api::providers::remove))
        .route("/api/studio/providers/test", post(api::providers::test_connection))
        .route("/api/studio/providers/models", get(api::providers::models))
        .route("/api/studio/providers/chat", post(api::providers::chat).layer(DefaultBodyLimit::max(api::providers::MAX_CHAT_BODY)))
        .route("/api/studio/memory", get(api::memory::get_memory).put(api::memory::put_memory).layer(DefaultBodyLimit::max(api::memory::MAX_BODY)))
        .route("/api/studio/connect", get(api::connect::connect))
        .route("/api/studio/prices", get(api::prices::list).post(api::prices::save_handler))
        .route("/api/studio/embeddings", get(api::studio_embed::route_status).post(api::studio_embed::route_save))
        .route("/api/studio/embed", post(api::studio_embed::route_embed))
        .route("/api/studio/runtime", get(api::studio_mode::route_status).post(api::studio_mode::route_save))
        .route("/api/studio/skills/library", get(api::skills::library).post(api::skills::install_builtin))
        .route("/api/studio/skills/import", post(api::skills::import))
        .route("/api/studio/skills/github", get(api::skills::github_list))
        .route("/api/studio/skills/directory", get(api::skills::directory_list))
        .route("/api/studio/skills/directory/install", post(api::skills::directory_install))
        .route("/api/studio/skills/directory/token", post(api::skills::directory_token_save))
        .route("/api/studio/web/fetch", post(api::webnet::fetch_route))
        .route("/api/studio/web/search", post(api::websearch::search_route))
        .route("/api/studio/search", post(api::websearch::search_route))
        .route("/api/studio/search/engines", get(api::websearch::engines_route).post(api::websearch::engines_save))
        .route("/api/studio/skills", get(api::skills::list).post(api::skills::write).delete(api::skills::remove))
        .route("/api/studio/skills/read", get(api::skills::read))
        .route("/api/studio/sessions/index", post(api::sessions_index::index).delete(api::sessions_index::remove))
        .route("/api/studio/sessions/search", get(api::sessions_index::search))
        .route("/api/studio/schedule", get(api::schedule::list).post(api::schedule::upsert).delete(api::schedule::remove))
        .route("/api/studio/schedule/run", post(api::schedule::run_now))
        .route("/api/studio/schedule/results", get(api::schedule::results))
        .route("/api/studio/schedule/check", get(api::schedule::check))
        .route("/v1/models", get(models))
        .route("/v1/models/{id}", get(api::model_by_id))
        .route("/v1/messages", post(api::anthropic::messages))
        .route("/v1/messages/count_tokens", post(api::anthropic::count_tokens))
        .route("/v1/responses", post(api::responses::create))
        .route("/v1/realtime", get(api::realtime::connect))
        .route("/v1/responses/{id}", get(api::responses::get_one).delete(api::responses::delete_one))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/chat/completions/render", post(api::vllm::render_chat))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/systemone", post(decision::systemone))
        .route("/v1/rerank", post(rerank))
        .route("/rerank", post(rerank))
        .route("/v1/score", post(score))
        .route("/classify", post(classify))
        .route("/pooling", post(pooling))
        .route(
            "/v1/files",
            get(api::batches::list_files)
                .post(api::batches::upload)
                .layer(DefaultBodyLimit::max(upload_limit)),
        )
        .route("/v1/files/{id}", get(api::batches::get_file).delete(api::batches::delete_file))
        .route("/v1/files/{id}/content", get(api::batches::file_content))
        .route("/v1/batches", post(api::batches::create_batch).get(api::batches::list_batches))
        .route("/v1/batches/{id}", get(api::batches::get_batch))
        .route("/v1/batches/{id}/cancel", post(api::batches::cancel_batch))
        .route("/v1/images/embeddings", post(image_embeddings))
        .route("/v1/images/generations", post(api::media::images_generations))
        .route("/v1/videos/generations", post(api::media::videos_generations))
        .route("/api/studio/media", get(api::media::list_media))
        .route("/api/studio/media/video/status", get(api::media::video_job_status))
        .route("/api/studio/media/video/cancel", post(api::media::video_job_cancel))
        .route(
            "/api/studio/media/file/{name}",
            get(api::media::get_media_file).delete(api::media::delete_media_file),
        )
        .route("/api/studio/tune/recipe", post(api::media::tune_data_recipe))
        .route("/api/studio/recipes/check", post(api::recipes_jobs::check_recipe))
        .route("/api/studio/recipes/presets", get(api::recipes_jobs::preset_recipes))
        .route("/api/studio/recipes/test", post(api::recipes_jobs::test_recipe))
        .route("/api/studio/recipes/run", post(api::recipes_jobs::run_recipe))
        .route("/api/studio/recipes/jobs", get(api::recipes_jobs::list_jobs))
        .route("/api/studio/recipes/jobs/{id}", get(api::recipes_jobs::get_job).delete(api::recipes_jobs::delete_job))
        .route("/api/studio/recipes/jobs/{id}/cancel", post(api::recipes_jobs::cancel_job))
        .route("/api/studio/recipes/jobs/{id}/resume", post(api::recipes_jobs::resume_job))
        .route("/api/studio/recipes/datasets/{name}/rows", get(api::recipes_jobs::dataset_rows))
        .route("/api/studio/recipes/datasets/{name}/stats", get(api::recipes_jobs::dataset_statistics))
        .route("/api/studio/recipes/datasets/{name}/rows/{line}", put(api::recipes_jobs::dataset_put_row).delete(api::recipes_jobs::dataset_delete_row))
        .route("/api/studio/recipes/datasets/{name}/upload", post(api::recipes_jobs::dataset_upload))
        .route("/api/studio/tune/datasets", get(api::media::list_datasets))
        .route(
            "/api/studio/tune/datasets/{name}",
            get(api::media::get_dataset_file).delete(api::media::delete_dataset_file),
        )
        .route(
            "/v1/audio/transcriptions",
            post(api::audio::transcriptions).layer(DefaultBodyLimit::max(25 * 1024 * 1024)),
        )
        .route(
            "/v1/audio/translations",
            post(api::audio::translations).layer(DefaultBodyLimit::max(25 * 1024 * 1024)),
        )
        .route("/v1/audio/speech", post(api::speech::speech))
        .route("/api/embed", post(api::ollama_extra::embed))
        .route("/api/embeddings", post(embeddings))
        .route("/api/show", post(api::ollama_extra::show))
        .route("/api/ps", get(api::ollama_extra::ps))
        .route("/api/pull", post(api::ollama_extra::pull))
        .route("/api/push", post(api::ollama_extra::push))
        .route("/api/create", post(api::ollama_extra::create))
        .route("/api/copy", post(api::ollama_extra::copy))
        .route("/api/delete", delete(api::ollama_extra::delete_model))
        .route("/api/blobs/{digest}", head(api::ollama_extra::head_blob).post(api::ollama_extra::post_blob))
        .route("/tokenize", post(api::llamacpp::tokenize))
        .route("/detokenize", post(api::llamacpp::detokenize))
        .route("/completion", post(api::llamacpp::completion))
        .route("/infill", post(api::llamacpp::infill))
        .route("/props", get(api::llamacpp::props).post(api::llamacpp::set_props))
        .route("/slots", get(api::llamacpp::slot_list))
        .route("/slots/{id}", post(api::llamacpp::slot_action))
        .route("/lora-adapters", get(api::llamacpp::lora_adapters).post(api::llamacpp::set_lora_adapters))
        .route("/apply-template", post(api::llamacpp::apply_template))
        .route("/embedding", post(api::llamacpp::embedding))
        .route("/embeddings", post(api::llamacpp::embeddings))
        .route("/api/tags", get(ollama_tags))
        .route("/api/version", get(ollama_version))
        .route("/api/generate", post(ollama_generate))
        .route("/api/chat", post(ollama_chat))
        .route("/generate", post(sglang_generate))
        .route("/generate_stream", post(api::tgi::generate_stream))
        .route("/info", get(api::tgi::info))
        .route("/get_model_info", get(sglang_model_info))
        .route("/get_server_info", get(sglang_server_info))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(axum::middleware::from_fn_with_state(server_metrics.observability.clone(), crate::metrics::observe))
        .layer(axum::middleware::from_fn_with_state(http_context, http::layer))
        .with_state(state.clone());
    Ok(Built { state, router, worker_rx, metrics: server_metrics, jump_forward })
}

/// How many workers the HTTP runtime gets: `None` keeps the tokio default (one per processor) when no aux set
/// was recorded; with an aux set, at most as many workers as the set has processors (at least one). The aux set
/// having no processors recorded yet is the `None` case.
pub(crate) fn http_worker_threads(aux: Option<&[usize]>) -> Option<usize> {
    aux.map(|cores| cores.len().clamp(1, usize::MAX))
}

/// Drop the vision tower after `--vision-idle-unload` idle seconds between requests
/// (docs/vram-elastic.md): a thread that wakes once a second while the server runs,
/// never during a step. The drop goes through the worker (the runtime owns the strong
/// handle; this thread only clears the weak mirror, and only for the generation it
/// dropped). An encode in flight is not idle: the thread waits while one runs. Off
/// (0) spawns nothing, and a model without a tower spawns nothing either.
fn spawn_vision_idle_unload(state: Arc<AppState>) {
    if state.vision_idle_unload.is_zero() || state.vision_source.is_none() {
        return;
    }
    let idle = state.vision_idle_unload;
    let _ = std::thread::Builder::new().name("fllm-vision-idle".into()).spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_secs(1));
        if *state.vision_in_use.lock().unwrap_or_else(|e| e.into_inner()) > 0 {
            continue;
        }
        let last = *state.vision_last_used.lock().unwrap_or_else(|e| e.into_inner());
        if last.elapsed() < idle {
            continue;
        }
        // Re-check under the use counter: an encode that began after the first check
        // holds the tower now, so dropping would free it under the encode's feet.
        if *state.vision_in_use.lock().unwrap_or_else(|e| e.into_inner()) > 0 {
            continue;
        }
        let generation = *state.vision_gen.lock().unwrap_or_else(|e| e.into_inner());
        let (tx, rx) = std::sync::mpsc::channel();
        if state.worker.send(WorkerCommand::VisionUnload { output: tx }).is_err() {
            return;
        }
        // The worker answers with the generation it dropped. Clear the weak mirror
        // only when that is still the generation on record: a picture that arrived
        // between the ask and the clear reloads a new generation, and its mirror
        // (and the tower behind it) stays.
        if let Ok(Some(dropped)) = rx.recv() {
            let gen = state.vision_gen.lock().unwrap_or_else(|e| e.into_inner());
            if dropped == *gen && dropped >= generation {
                *state.vision.lock().unwrap_or_else(|e| e.into_inner()) = None;
                tracing::info!("vision tower unloaded after {} s idle (--vision-idle-unload); the next picture reloads it", idle.as_secs());
            }
        }
    });
}

pub fn serve(
    mut runtime: InferenceRuntime,
    tokenizer: TokenizerBundle,
    mut config: ServerConfig,
) -> Result<(), String> {
    if !config.prefix_cache {
        runtime.set_prefix_cache(false);
    }
    // this thread drives the step work loop below, so it never takes the aux set: its share of a step
    // would compute on an aux core. Only the HTTP runtime thread (spawned below) takes it.
    let address = listen_address(&config.host, config.port)?;
    // With an idle unload armed, make freed encoder buffers leave the process
    // promptly instead of sitting in per-thread arenas (see vision::vision_memory_tuning).
    if !config.vision_idle_unload.is_zero() {
        crate::vision::vision_memory_tuning();
    }
    let tls = config.http.tls_cert.is_some();
    let started = std::time::Instant::now();
    match runtime.warm_up() {
        Ok(0) => {}
        Ok(requests) => eprintln!("[fllm-rs] warm-up: {requests} synthetic requests in {:.1} s", started.elapsed().as_secs_f64()),
        Err(error) => tracing::warn!("warm-up skipped: {error}"),
    }
    if config.vram_reserve_mib > 0 {
        let target = config.vram_reserve_mib.saturating_mul(1 << 20);
        // The start reserve is a shrink; it needs no free figure (the resize asks
        // the model's backend itself, only a grow-back needs one).
        match runtime.resize_expert_slots(target, config.vram_reserve_mib) {
            Ok(outcome) => tracing::info!("elastic VRAM: start reserve {} MiB applied ({} bytes given back)", config.vram_reserve_mib, -outcome.delta_bytes),
            Err(refused) => tracing::warn!("elastic VRAM: the start reserve ({} MiB) was not applied: {}", config.vram_reserve_mib, refused.message),
        }
    }
    runtime.set_slot_dir(config.slot_save_path.clone());
    // The `--asr-model` sidecar: its own state and worker thread, started
    // before the main build so the main state can hold it. It stops when
    // the main state drops (its worker channel then disconnects) and is
    // joined below, after the HTTP side ended.
    let mut asr_worker: Option<std::thread::JoinHandle<Result<(), String>>> = None;
    let asr_state: Option<Arc<AppState>> = match config.asr_engine.take() {
        Some(spec) => {
            let side_config = ServerConfig {
                host: config.host.clone(),
                port: config.port,
                model_name: spec.model_name.clone(),
                http: config.http.clone(),
                facts: spec.facts,
                default_temperature: None,
                default_top_p: None,
                default_top_k: None,
                sampling_defaults: Default::default(),
                tool_parser: None,
                reasoning_parser: None,
                jump_forward: false,
                diffusion_mode: None,
                diffusion_max_passes: None,
                diffusion_threshold: None,
                slot_save_path: None,
                realtime: config.realtime.clone(),
                asr_engine: None,
                mapping: None,
                tts_model_dir: None,
                tts_threads: 1,
                tts_kind: crate::tts::talker::LinKind::Bf16,
                tts_model_preloaded: None,
                vision_source: None,
                vision_idle_unload: std::time::Duration::ZERO,
                vram_reserve_mib: 0,
                output_cache: true,
                prefix_cache: true,
            };
            let (side_state, side_rx, side_metrics, side_jump) = build_state(&spec.runtime, spec.tokenizer, side_config, None)?;
            let mut side_runtime = spec.runtime;
            side_runtime.set_jump_forward(side_jump);
            side_state.ready.store(true, Ordering::Relaxed);
            let handle = thread::Builder::new()
                .name("fllm-asr-worker".into())
                .spawn(move || run_worker_loop(side_runtime, side_rx, side_metrics))
                .map_err(|e| format!("cannot start ASR worker thread: {e}"))?;
            asr_worker = Some(handle);
            tracing::info!("ASR sidecar engine '{}' loaded (context {}, own worker thread)", side_state.model_name, side_state.max_context);
            Some(side_state)
        }
        None => None,
    };
    let Built { state, router, worker_rx, metrics, jump_forward } = build(&runtime, tokenizer, config, asr_state.clone())?;
    runtime.set_jump_forward(jump_forward);
    // Probed voice load: the speech model is loaded beside the old
    // server now (before the bind the old server still holds). Report
    // it over the pipe so the old server can exit and free the port;
    // a failed load never reaches here (build/startup aborts first).
    report_loaded_flags();
    // Realtime speech input: the sidecar when there is one, else the main model when it is a
    // recogniser itself.
    if let Some(engine) = state.asr_engine_state() {
        state.register_recogniser(api::realtime::asr_voice_factory(&engine));
    }
    // The sidecar state now lives in the main state; this local clone must go, or the sidecar worker can never see its
    // channel close at shutdown and the join below would wait forever.
    drop(asr_state);
    let ready = state.ready.clone();
    let exit_signal = state.exit_signal.clone();
    let context = state.http.clone();
    let rt_state = state.realtime_state.clone();
    api::studio_ops::spawn_idle_unload(state.metrics.clone());
    spawn_vision_idle_unload(Arc::clone(&state));
    let scheduler_state = Arc::downgrade(&state);
    let recipes_state = Arc::downgrade(&state);
    // the router owns the last sender of the worker channel; the worker must see it disconnect to stop
    drop(state);
    if !context.security.auth_required() && !address.ip().is_loopback() {
        tracing::warn!("listening on {address} without an API key: anyone who can reach this port can use the model (--api-key)");
    }
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
    let http_thread = thread::Builder::new()
        .name("fllm-http-runtime".into())
        .spawn(move || {
            // this thread is not a CPU worker: keep it on the aux set. The tokio workers below inherit
            // the affinity of the thread that creates them at spawn (this one), so they start on the aux
            // set as well and are listed with it in the thread test.
            crate::cpu_placement::pin_aux_thread();
            // Without an aux set the runtime keeps the tokio default (one worker per processor, as on main):
            // tokenising and media work run on these threads, so two for everybody would throttle a card with
            // many parallel prompts. With an aux set, at most as many workers as the set has processors.
            let mut builder = tokio::runtime::Builder::new_multi_thread();
            builder.enable_all();
            if let Some(workers) = http_worker_threads(crate::cpu_placement::aux_cpus().as_deref()) {
                builder.worker_threads(workers);
            }
            let http_runtime = builder.build()
                .map_err(|e| format!("cannot start HTTP runtime: {e}"))?;
            http_runtime.block_on(async move {
                // a server that replaces the one running before (model change in the Studio) waits until the old one has let go of the port
                let patient = std::env::var_os("FLLM_REPLACE_SERVER").is_some();
                let waiting_since = std::time::Instant::now();
                let listener = loop {
                    match tokio::net::TcpListener::bind(address).await {
                        Ok(listener) => break listener,
                        // a probed replacement loads beside the old server and
                        // binds only after it exits, which happens inside the
                        // probe window: outwait that window (120 s + margin)
                        Err(_) if patient && waiting_since.elapsed() < std::time::Duration::from_secs(180) => {
                            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                        }
                        Err(e) => return Err(format!("cannot bind HTTP listener: {e}")),
                    }
                };
                // A voice-load replacement announces itself ONLY now that
                // it is bound and serving: the old server waits for this
                // file (in the private report directory IT created for
                // this load, studio.rs) before exiting, so a failed start
                // (bad checkpoint, OOM while loading) leaves the old
                // server running and the load is answered with the
                // reason instead of a dead port. The speech flags of
                // this process, one per line; a stale file cannot pass
                // because the directory is this load's own and is
                // removed by its spawner before use.
                if let Some(ready) = std::env::var_os("FLLM_REPLACEMENT_READY") {
                    let flags: Vec<String> = std::env::args().filter(|a| a.starts_with("--asr-model") || a.starts_with("--tts-model") || a == "--asr-model" || a == "--tts-model").collect();
                    if !flags.is_empty() {
                        let _ = std::fs::write(&ready, flags.join("\n"));
                    }
                }
                { use std::io::Write as _; let mut so = std::io::stdout().lock(); let _ = writeln!(so, "{}", crate::version::long_version()); let _ = writeln!(so, "fllm-rs listening on http{}://{address}", if tls { "s" } else { "" }); }
                if std::env::var_os("FLLM_OPEN_BROWSER").is_some() && !patient {
                    let host = if address.ip().is_unspecified() { "127.0.0.1".to_owned() } else { address.ip().to_string() };
                    open_browser(&format!("http{}://{}:{}/", if tls { "s" } else { "" }, if host.contains(':') { format!("[{host}]") } else { host }, address.port()));
                }
                ready.store(true, Ordering::Relaxed);
                api::schedule::start(scheduler_state, tokio::runtime::Handle::current());
                api::recipes_jobs::start(recipes_state, tokio::runtime::Handle::current());
                api::recipes_jobs::mark_recipes_files_anywhere(std::env::var("FLLM_RECIPES_FILES_ANYWHERE").map(|v| v.trim() == "1").unwrap_or(false));
                // the router (and with it the sender of the worker channel) lives until the last connection is gone
                let served = http::serve(listener, router, context, ready.clone(), shutdown_signal(shutdown_rx, exit_signal, rt_state.clone())).await;
                // an upgraded connection is no longer one of the server's: without this wait the runtime would end
                // before the realtime sessions have sent their Close frame
                rt_state.sessions_ended(std::time::Duration::from_secs(5)).await;
                served
            })
        })
        .map_err(|e| format!("cannot start HTTP thread: {e}"))?;

    // Keep the native OpenMP model path on the process main thread. Profiling
    // showed the same model call was 2.5-3x slower from a secondary thread. This thread drives the step
    // (it calls into the worker pools), so it must never sit on an aux core either: it is a worker for the
    // step, and the pool builder pins its own threads. Pinning it to aux would put the step's own share on
    // an aux core, so only the HTTP side above takes the aux set.
    let worker_result = run_worker_loop(runtime, worker_rx, metrics);
    let _ = shutdown_tx.send(());
    let http_result = http_thread
        .join()
        .map_err(|_| "HTTP runtime thread panicked".to_owned())?;
    // The router is gone with the HTTP side, so the main state (and with it
    // the sidecar state) dropped: the sidecar worker sees its channel close
    // after its in-flight generation and ends here.
    let asr_result = match asr_worker {
        Some(handle) => Some(handle.join().map_err(|_| "ASR worker thread panicked".to_owned())?),
        None => None,
    };
    worker_result?;
    http_result?;
    if let Some(result) = asr_result {
        result?;
    }
    Ok(())
}

/// Opens a page in the default browser (best effort; llm-rs studio uses it).
fn open_browser(url: &str) {
    let result = if cfg!(windows) {
        std::process::Command::new("cmd").args(["/C", "start", "", url]).spawn()
    } else if cfg!(target_os = "macos") {
        std::process::Command::new("open").arg(url).spawn()
    } else {
        std::process::Command::new("xdg-open").arg(url).spawn()
    };
    if result.is_err() {
        println!("Open {url} in your browser.");
    }
}

/// Speech-only server over the normal HTTP layer: a Qwen3-TTS checkpoint
/// as `--model` has no text model behind it, so the chat router cannot be
/// built; this serves `/v1/audio/speech` plus health/models/metrics on
/// the same `HttpContext` (API keys, CORS, body limit, timeouts), the
/// same bind rule (a public address without a key is refused by
/// `listen_address` callers via the warning below and the auth check in
/// the layer), graceful shutdown and the metrics middleware as the main
/// server. A checkpoint that failed to load never reaches here (the
/// caller aborts startup with the load error).
pub fn serve_tts_only(model: Arc<crate::tts::TtsModel>, model_name: String, host: String, port: u16, http: crate::server::options::HttpOptions, _threads: usize) -> Result<(), String> {
    let address = listen_address(&host, port)?;
    let context = http::HttpContext::new(http)?;
    if !context.security.auth_required() && !address.ip().is_loopback() {
        return Err(format!("refusing to listen on {address} without an API key: start with --api-key (or bind 127.0.0.1)"));
    }
    use api::speech::TtsOnlyState;
    let ready = Arc::new(AtomicBool::new(false));
    let state = Arc::new(TtsOnlyState {
        tts: Some(Ok(model)),
        tts_semaphore: Arc::new(tokio::sync::Semaphore::new(api::speech::concurrency())),
        model_name: model_name.clone(),
        ready: ready.clone(),
    });
    let observability = Arc::new(crate::metrics::Metrics::new());
    observability.set_model_name(&model_name);
    let app = Router::new()
        .route("/health", get(health))
        .route("/ready", get({
            let st = state.clone();
            move || {
                let st = st.clone();
                async move {
                    let ok = st.ready.load(Ordering::Relaxed);
                    let status = if ok { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
                    (status, Json(json!({"status": if ok { "ready" } else { "not_ready" }, "model": st.model_name}))).into_response()
                }
            }
        }))
        .route("/v1/models", get({
            let st = state.clone();
            move || {
                let st = st.clone();
                async move {
                    Json(json!({
                        "object": "list",
                        "data": [{"id": st.model_name, "object": "model", "created": unix_now(), "owned_by": "fllm", "root": st.model_name, "parent": null}]
                    }))
                }
            }
        }))
        .route("/metrics", get({
            let m = observability.clone();
            move || {
                let m = m.clone();
                async move { m.render() }
            }
        }))
        .route("/v1/telemetry", get(|| async {
            Json(crate::live_telemetry::snapshot_json(
                &crate::live_telemetry::empty_sample("speech-only server: no text engine metrics"),
                std::time::Duration::ZERO,
                &serde_json::Map::from_iter([("engine".to_string(), json!("fllm")), ("speech_only".to_string(), json!(true))]),
            ))
        }))
        .route("/v1/audio/speech", post(api::speech::speech_tts_only))
        .layer(DefaultBodyLimit::max(context.options.max_body_bytes))
        .layer(axum::middleware::from_fn_with_state(observability.clone(), crate::metrics::observe))
        .layer(axum::middleware::from_fn_with_state(context.clone(), http::layer))
        .with_state(state);
    // The speech handler reads its state through `speech_tts_only`, a thin
    // adapter for this state shape; the handler itself is shared.
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(|e| format!("cannot start HTTP runtime: {e}"))?;
    let tls = context.options.tls_cert.is_some();
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(address).await.map_err(|e| format!("cannot bind HTTP listener: {e}"))?;
        { use std::io::Write as _; let mut so = std::io::stdout().lock(); let _ = writeln!(so, "{}", crate::version::long_version()); let _ = writeln!(so, "fllm-rs listening on http{}://{address} (speech only: Qwen3-TTS)", if tls { "s" } else { "" }); }
        ready.store(true, Ordering::Relaxed);
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let http_ctx = context.clone();
        let serve_fut = http::serve(listener, app, http_ctx, ready.clone(), shutdown_signal(shutdown_rx, Arc::new(tokio::sync::Notify::new()), Arc::new(api::realtime::RealtimeState::new(8))));
        tokio::select! {
            r = serve_fut => r.map_err(|e| e.to_string()),
            _ = tokio::signal::ctrl_c() => {
                let _ = shutdown_tx.send(());
                Ok(())
            }
        }
    })
}

/// --host as an address: IPv4, IPv6 (with or without brackets) or a name that resolves to one.
fn listen_address(host: &str, port: u16) -> Result<SocketAddr, String> {
    let bare = host.trim_matches(['[', ']']);
    if let Ok(ip) = bare.parse::<std::net::IpAddr>() {
        return Ok(SocketAddr::new(ip, port));
    }
    std::net::ToSocketAddrs::to_socket_addrs(&(bare, port))
        .ok()
        .and_then(|mut found| found.next())
        .ok_or_else(|| format!("invalid listen address: {host}"))
}

/// Set when a shutdown is requested (Ctrl-C / SIGTERM, first press): a supervised group restart
/// in flight on the worker thread checks it between attempts and ends, so the server stops
/// within seconds in that state instead of after the rendezvous wait (which the leader waits out
/// without a limit when `FLLM_PAR_RENDEZVOUS_SECS` is unset). The relaunched group waits are the
/// same for the first launch: a restart attempt already inside `launch` still finishes its
/// rendezvous wait, but no further attempt is started.
static RESTART_ABORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a shutdown has been requested while a supervised group restart runs.
pub(crate) fn restart_aborted() -> bool {
    RESTART_ABORTED.load(Ordering::Relaxed)
}

/// Completes on the first SIGINT/SIGTERM (or when the worker has stopped, or `POST /admin/exit`
/// fires `exit`); a second SIGINT ends the process at once.
async fn shutdown_signal(mut shutdown: tokio::sync::oneshot::Receiver<()>, exit: Arc<tokio::sync::Notify>, rt_state: Arc<api::realtime::RealtimeState>) {
    #[cfg(unix)]
    {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .expect("register SIGTERM handler");
        tokio::select! {
            _ = &mut shutdown => return,
            _ = tokio::signal::ctrl_c() => {},
            _ = terminate.recv() => {},
            _ = exit.notified() => {},
        }
    }
    #[cfg(windows)]
    {
        // Ctrl-Break, closing the console window and logoff / system shutdown end the server as cleanly as Ctrl-C
        use tokio::signal::windows::{ctrl_break, ctrl_close, ctrl_shutdown};
        let mut brk = ctrl_break().expect("register Ctrl-Break handler");
        let mut close = ctrl_close().expect("register console close handler");
        let mut system = ctrl_shutdown().expect("register system shutdown handler");
        tokio::select! {
            _ = &mut shutdown => return,
            _ = tokio::signal::ctrl_c() => {},
            _ = brk.recv() => {},
            _ = close.recv() => {},
            _ = system.recv() => {},
            _ = exit.notified() => {},
        }
    }
    #[cfg(not(any(unix, windows)))]
    tokio::select! {
        _ = &mut shutdown => return,
        _ = tokio::signal::ctrl_c() => {},
        _ = exit.notified() => {},
    }
    api::mcp::shutdown();
    // a restart in flight on the worker thread stops within seconds instead of waiting out the
    // rendezvous (the leader waits without a limit for a missing node when no limit is set)
    RESTART_ABORTED.store(true, Ordering::Relaxed);
    rt_state.begin_shutdown();
    crate::backend::npu::flm::shutdown();
    tracing::info!("shutdown requested; finishing requests in flight (press Ctrl-C again to stop immediately)");
    tokio::spawn(async {
        let _ = tokio::signal::ctrl_c().await;
        std::process::exit(130);
    });
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic payload".to_owned())
}

/// Identifier that ties the 500 response of a client to the log line with the panic.
fn new_error_id() -> String {
    api::new_id("err")
}

/// Logs a panic of model code, counts it, and returns the message the affected request fails with.
fn record_panic(metrics: &Metrics, what: &str, payload: &(dyn std::any::Any + Send)) -> String {
    let id = new_error_id();
    metrics.worker_panics.fetch_add(1, Ordering::Relaxed);
    tracing::error!(error_id = %id, "panic while {what}: {}", panic_message(payload));
    format!("internal error while {what} (error id {id}); the failure was logged by the server")
}


/// Log once that a device build runs this decision pass on the CPU (the whole-prompt
/// non-causal kernels have no device path).
fn log_decision_cpu_once(runtime: &InferenceRuntime) {
    static LOGGED: std::sync::Once = std::sync::Once::new();
    if runtime.decision_runs_on_cpu() {
        LOGGED.call_once(|| {
            tracing::warn!("decision pass runs on the CPU although a device is attached (no device whole-prompt kernels yet)");
        });
    }
}

fn run_worker_loop(
    mut runtime: InferenceRuntime,
    rx: std_mpsc::Receiver<WorkerCommand>,
    metrics: Arc<Metrics>,
) -> Result<(), String> {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let mut outputs = std::collections::HashMap::<String, GenerationTx>::new();
    runtime.attach_metrics(metrics.observability.clone());
    runtime.share_group_cause(metrics.group_dead_cause.clone());
    let mut previous_stats = crate::runtime::BatchStats::default();
    let mut consecutive_panics = 0u32;
    let beat = |metrics: &Metrics| {
        metrics
            .heartbeat_ms
            .store(metrics.started.elapsed().as_millis() as u64, Ordering::Relaxed)
    };
    'worker: loop {
        beat(&metrics);
        // A group that died while idle (the heartbeat aborted its fabric: a rank stopped answering) must
        // turn /health 503 within seconds and relaunch under supervision — not wait for the next request
        // to fail. This runs at least once a second on the idle wake above and every busy iteration.
        // While the restart runs on this thread, the HTTP threads refuse new requests at once with
        // 503 and Retry-After (`submit_request_admitted` reads `group_restarting`), and the
        // restart checks the shutdown flag between attempts, so Ctrl-C / SIGTERM ends the server
        // within seconds instead of after the rendezvous wait.
        if runtime.group_dead() {
            metrics.group_dead.store(true, Ordering::Relaxed);
            metrics.restart_after_secs.store(1, Ordering::Relaxed);
            let cause = runtime.group_dead_cause().unwrap_or_else(|| "parallel group dead".to_owned());
            *metrics.group_dead_cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(cause);
            metrics.group_restarting.store(true, Ordering::Relaxed);
            match runtime.restart_parallel_group() {
                Ok(crate::runtime::GroupRestart::Restarted) => {
                    eprintln!("[fllm-rs] parallel group relaunched under supervision; serving continues");
                    metrics.group_dead.store(false, Ordering::Relaxed);
                    metrics.group_restarting.store(false, Ordering::Relaxed);
                    *metrics.group_dead_cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                    consecutive_panics = 0;
                    continue;
                }
                Ok(crate::runtime::GroupRestart::Shutdown) => {
                    // a requested shutdown (Ctrl-C / SIGTERM) ended the restart wait:
                    // stop the worker loop here (the HTTP side is already shutting down),
                    // exit code 0, not a spent restart
                    eprintln!("[fllm-rs] shutdown requested while the parallel group was away; stopping");
                    break 'worker;
                }
                Err(restart_error) => {
                    return Err(format!("the parallel group failed and its supervised restart is spent (restart error: {restart_error})"));
                }
            }
        }
        let (running, waiting, free, total, hits) = runtime.metrics_snapshot();
        metrics.observability.snapshot(running, waiting, free, total, hits);
        metrics.slots_running.store(running as u64, Ordering::Relaxed);
        metrics.slots_waiting.store(waiting as u64, Ordering::Relaxed);
        *metrics.running_slots.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = runtime.running_slots();
        *metrics.slot_rows.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = runtime.slot_rows();
        let cancelled = outputs
            .iter()
            .filter(|(_, output)| output.is_closed())
            .map(|(request_id, _)| request_id.clone())
            .collect::<Vec<_>>();
        for request_id in cancelled {
            outputs.remove(&request_id);
            let _ = runtime.cancel_request(&request_id);
        }
        for request_id in runtime.expire_requests() {
            if let Some(output) = outputs.remove(&request_id) {
                let _ = output.send(Err("the request exceeded its timeout".to_owned()));
            }
        }
        // Diffusion timeouts already rode their `timed_out` finish events to the reply path (408);
        // their outputs were removed by the step loop above, so nothing remains to send here.
        if runtime.active_requests() == 0 {
            // wake once a second while idle so that /ready can tell an idle worker from a stuck one
            match rx.recv_timeout(std::time::Duration::from_secs(1)) {
                Ok(command) => { metrics.observability.dequeue(); accept_command(command, &mut runtime, &mut outputs, &metrics); },
                Err(std_mpsc::RecvTimeoutError::Timeout) => {
                    // idle: a good moment to keep the finished generations of the suffix cache (at most every five minutes)
                    runtime.save_suffix_cache(std::time::Duration::from_secs(300));
                    continue;
                }
                Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                    runtime.save_suffix_cache(std::time::Duration::ZERO);
                    // a normal stop (SIGTERM/Ctrl+C through the HTTP shutdown) must not lose what waits for the disk: the states and their KV blocks
                    {
                        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
                        let mut settled = false;
                        while std::time::Instant::now() < deadline {
                            if runtime.disk_writes_settled() {
                                settled = true;
                                break;
                            }
                            std::thread::sleep(std::time::Duration::from_millis(50));
                        }
                        if settled {
                            tracing::info!("cache writes flushed on shutdown");
                        } else {
                            tracing::warn!("cache writes still queued after 30 s on shutdown; the rest is lost");
                        }
                    }
                    break;
                }
            }
        }
        while let Ok(command) = rx.try_recv() {
            metrics.observability.dequeue();
            accept_command(command, &mut runtime, &mut outputs, &metrics);
        }
        if runtime.active_requests() == 0 {
            continue;
        }
        let stepped = catch_unwind(AssertUnwindSafe(|| {
            #[cfg(test)]
            {
                let delay = metrics.inject_delay_ms.load(Ordering::Relaxed);
                if delay > 0 {
                    thread::sleep(std::time::Duration::from_millis(delay));
                }
            }
            #[cfg(test)]
            if metrics.inject_panic.swap(0, Ordering::Relaxed) > 0 {
                panic!("injected test panic");
            }
            runtime.step()
        }));
        let stepped = match stepped {
            Ok(result) => result,
            Err(payload) => {
                // The batch that was running is in an unknown state: fail all requests in flight with an error id and
                // drop their sequences, then keep serving. Repeated panics without a good step in between stop the
                // server (a supervisor restarts it) instead of looping forever.
                let message = record_panic(&metrics, "running the model", payload.as_ref());
                for (request_id, output) in outputs.drain() {
                    let _ = output.send(Err(message.clone()));
                    let _ = catch_unwind(AssertUnwindSafe(|| runtime.cancel_request(&request_id)));
                }
                consecutive_panics += 1;
                if consecutive_panics >= 3 {
                    return Err("the model panicked in three consecutive steps; stopping".into());
                }
                continue;
            }
        };
        match stepped {
            Ok(events) => {
                consecutive_panics = 0;
                let stats = runtime.batch_stats();
                metrics.observability.processed(stats.prefill_rows.saturating_sub(previous_stats.prefill_rows));
                metrics.forward_calls.fetch_add(
                    (stats.forward_calls - previous_stats.forward_calls) as u64,
                    Ordering::Relaxed,
                );
                metrics.forced_tokens.fetch_add((stats.forced_tokens - previous_stats.forced_tokens) as u64, Ordering::Relaxed);
                metrics.jumps.fetch_add((stats.jumps - previous_stats.jumps) as u64, Ordering::Relaxed);
                metrics.rows_total.fetch_add(
                    (stats.rows_total - previous_stats.rows_total) as u64,
                    Ordering::Relaxed,
                );
                metrics.multi_row_calls.fetch_add(
                    (stats.calls_with_multiple_rows - previous_stats.calls_with_multiple_rows)
                        as u64,
                    Ordering::Relaxed,
                );
                metrics
                    .max_rows
                    .fetch_max(stats.max_rows as u64, Ordering::Relaxed);
                metrics.prefill_rows.fetch_add(
                    (stats.prefill_rows - previous_stats.prefill_rows) as u64,
                    Ordering::Relaxed,
                );
                metrics.decode_rows.fetch_add(
                    (stats.decode_rows - previous_stats.decode_rows) as u64,
                    Ordering::Relaxed,
                );
                metrics.draft_proposed.fetch_add(
                    (stats.draft_proposed - previous_stats.draft_proposed) as u64,
                    Ordering::Relaxed,
                );
                metrics.draft_accepted.fetch_add(
                    (stats.draft_accepted - previous_stats.draft_accepted) as u64,
                    Ordering::Relaxed,
                );
                metrics.scheduler_ns.fetch_add(
                    stats.scheduler_ns - previous_stats.scheduler_ns,
                    Ordering::Relaxed,
                );
                metrics.batch_build_ns.fetch_add(
                    stats.batch_build_ns - previous_stats.batch_build_ns,
                    Ordering::Relaxed,
                );
                metrics.model_forward_ns.fetch_add(
                    stats.model_forward_ns - previous_stats.model_forward_ns,
                    Ordering::Relaxed,
                );
                metrics.postprocess_ns.fetch_add(
                    stats.postprocess_ns - previous_stats.postprocess_ns,
                    Ordering::Relaxed,
                );
                let did_work = stats.rows_total > previous_stats.rows_total;
                previous_stats = stats;
                let no_events = events.is_empty();
                for event in events {
                    metrics.observability.generated();
                    let request_id = event.request_id.clone();
                    let finished = event.request_finished;
                    if let Some(output) = outputs.get(&request_id) {
                        if output.send(Ok(event)).is_err() {
                            let _ = runtime.cancel_request(&request_id);
                            outputs.remove(&request_id);
                        } else if finished {
                            outputs.remove(&request_id);
                        }
                    }
                }
                // a beam search that failed after it was accepted (the KV pool ran out while forking)
                for (request_id, error) in runtime.take_failures() {
                    if let Some(output) = outputs.remove(&request_id) {
                        let _ = output.send(Err(error));
                    }
                }
                // a diffusion request that failed mid-round: it gets its own error, the others keep running
                for (request_id, error) in runtime.take_diffusion_failures() {
                    if let Some(output) = outputs.remove(&request_id) {
                        let _ = output.send(Err(error));
                    }
                }
                // finished beam searches hand out their hypotheses as fast as the output channel takes them
                let mut waiting_for_room = false;
                for request_id in runtime.beam_outbox_requests() {
                    let Some(output) = outputs.get(&request_id) else {
                        let _ = runtime.cancel_request(&request_id);
                        continue;
                    };
                    let room = output.room();
                    if room == 0 {
                        waiting_for_room = true;
                        continue;
                    }
                    let (mut dropped, mut done) = (false, false);
                    for event in runtime.take_beam_events(&request_id, room) {
                        metrics.observability.generated();
                        done |= event.request_finished;
                        if output.send(Ok(event)).is_err() {
                            dropped = true;
                            break;
                        }
                    }
                    if dropped {
                        let _ = runtime.cancel_request(&request_id);
                        outputs.remove(&request_id);
                    } else if done {
                        outputs.remove(&request_id);
                    }
                }
                if waiting_for_room {
                    thread::sleep(std::time::Duration::from_millis(1));
                } else if no_events && runtime.active_requests() > 0 && !did_work {
                    thread::yield_now();
                }
            }
            Err(error) => {
                // like a panic: the requests of the failed step get the error and the server keeps serving; only repeated
                // failures without a good step in between stop it
                tracing::error!("a model step failed: {error}");
                for (request_id, output) in outputs.drain() {
                    let _ = output.send(Err(error.clone()));
                    let _ = catch_unwind(AssertUnwindSafe(|| runtime.cancel_request(&request_id)));
                }
                if runtime.group_dead() {
                    // The parallel group is gone (a rank died, or its heartbeat stopped answering):
                    // the requests in flight already failed above with the named error; /health and
                    // /ready turn red at once with Retry-After while the supervisor relaunches the
                    // group in-process, new requests are refused at once with 503, and the same
                    // server keeps answering afterwards. Only when the restart budget is spent
                    // does the process end, so an outer supervisor can take over.
                    metrics.group_dead.store(true, Ordering::Relaxed);
                    metrics.restart_after_secs.store(1, Ordering::Relaxed);
                    runtime.name_group_dead(&error);
                    let cause = runtime.group_dead_cause().unwrap_or_else(|| error.clone());
                    *metrics.group_dead_cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(cause);
                    metrics.group_restarting.store(true, Ordering::Relaxed);
                    match runtime.restart_parallel_group() {
                        Ok(crate::runtime::GroupRestart::Restarted) => {
                            eprintln!("[fllm-rs] parallel group relaunched under supervision; serving continues");
                            metrics.group_dead.store(false, Ordering::Relaxed);
                            metrics.group_restarting.store(false, Ordering::Relaxed);
                            *metrics.group_dead_cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                            consecutive_panics = 0;
                            continue;
                        }
                        Ok(crate::runtime::GroupRestart::Shutdown) => {
                            // a requested shutdown (Ctrl-C / SIGTERM) ended the restart wait:
                            // stop the worker loop here (the HTTP side is already shutting down),
                            // exit code 0, not a spent restart
                            eprintln!("[fllm-rs] shutdown requested while the parallel group was away; stopping");
                            break 'worker;
                        }
                        Err(restart_error) => {
                            return Err(format!("the parallel group failed and its supervised restart is spent (restart error: {restart_error}; last error: {error})"));
                        }
                    }
                }
                consecutive_panics += 1;
                if consecutive_panics >= 3 {
                    return Err(format!("three consecutive model steps failed; stopping (last error: {error})"));
                }
            }
        }
    }
    Ok(())
}

/// Admit one diffusion request on the worker thread: build its request settings from the full sampling
/// parameters (temperature, top-k, top-p, seed, timeout), refuse what diffusion cannot honour, and record
/// the stop strings (with the state's cached stop decoder) on the job so generation cuts text there.
/// `n > 1` is refused here with its reason (the diffusion loop generates one choice).
#[allow(clippy::too_many_arguments)]
fn submit_diffusion_now(
    runtime: &mut InferenceRuntime,
    stop_decode: &std::sync::Arc<dyn crate::diffusion_lm::generate::StopDecode>,
    request_id: String,
    prompt: Vec<i64>,
    max_tokens: usize,
    sampling: &crate::sampling::SamplingParams,
    stop_strings: Vec<String>,
    req: &crate::diffusion_lm::DiffusionRequest,
    features: &[(bool, &str)],
    prefix_salt: u64,
) -> Result<i64, String> {
    if sampling.choices > 1 {
        return Err(match runtime.diffusion_config().map(|c| c.family) {
            Some("nemotron") => "n > 1 is not supported in diffusion mode (one choice per request); use n=1 or diffusion_mode=autoregressive".to_string(),
            _ => "n > 1 is not supported in diffusion mode (one choice per request); use n=1".to_string(),
        });
    }
    let mut req = *req;
    req.top_k = sampling.top_k;
    req.top_p = sampling.top_p as f32;
    let sid = runtime.submit_diffusion(request_id, prompt, max_tokens, sampling.temperature as f32, sampling.seed, sampling.timeout_secs, &req, features, prefix_salt)?;
    if let Some(sessions) = runtime.diffusion.as_mut() {
        if let Some(session) = sessions.queue.iter_mut().find(|s| s.job.sid == sid) {
            session.job.stop_strings = stop_strings;
            session.job.stop_tokenizer = Some(std::sync::Arc::clone(stop_decode));
        }
    }
    Ok(sid)
}

fn accept_command(
    command: WorkerCommand,
    runtime: &mut InferenceRuntime,
    outputs: &mut std::collections::HashMap<String, GenerationTx>,
    metrics: &Metrics,
) {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    match command {
        WorkerCommand::Embed {
            tokens,
            pooling,
            output,
        } => {
            if !output.is_closed() {
                let _active = metrics.observability.embedding();
                let result = catch_unwind(AssertUnwindSafe(|| runtime.embedding(&tokens, &pooling)))
                    .unwrap_or_else(|payload| Err(record_panic(metrics, "computing an embedding", payload.as_ref())));
                if result.is_ok() { metrics.observability.processed(tokens.len()); }
                let _ = output.send(result);
            }
        }
        WorkerCommand::Hidden { prompts, output } => {
            if !output.is_closed() {
                let result = catch_unwind(AssertUnwindSafe(|| runtime.hidden_states(&prompts)))
                    .unwrap_or_else(|payload| Err(record_panic(metrics, "reading hidden states", payload.as_ref())));
                if let Ok((_, shared)) = &result {
                    let total: usize = prompts.iter().map(|(tokens, _)| tokens.len()).sum();
                    metrics.observability.processed(total - shared * prompts.len().saturating_sub(1));
                }
                let _ = output.send(result);
            }
        }
        WorkerCommand::DecisionPass { kind, tokens, scopes, backbone_layers, prefix, fill_rows, output } => {
            log_decision_cpu_once(runtime);
            if !output.is_closed() {
                let fresh = tokens.len();
                let result = catch_unwind(AssertUnwindSafe(|| runtime.decision_hidden_prefix(kind, &tokens, &scopes, backbone_layers, prefix.as_ref(), fill_rows)))
                    .unwrap_or_else(|payload| Err(record_panic(metrics, "running a decision pass", payload.as_ref())));
                if let Ok((_, recorded)) = &result {
                    // Tokens actually computed: the whole prompt on a plain/record
                    // pass, only the tail on a continuation.
                    let computed = match &recorded {
                        Some(state) => tokens.len().saturating_sub(state.rows),
                        None if prefix.is_some() => fresh.saturating_sub(prefix.as_ref().map_or(0, |p| p.rows)),
                        None => fresh,
                    };
                    metrics.observability.processed(computed);
                }
                let _ = output.send(result);
            }
        }
        WorkerCommand::DecisionPassSwitch { tokens, slots, switch, prefix, fill_rows, output } => {
            log_decision_cpu_once(runtime);
            if !output.is_closed() {
                let fresh = tokens.len();
                let recycled = prefix.as_ref().map_or(0, |p| p.rows);
                let result = catch_unwind(AssertUnwindSafe(|| runtime.decision_hidden_switch_prefix(&tokens, &slots, &switch, prefix.as_ref(), fill_rows)))
                    .unwrap_or_else(|payload| Err(record_panic(metrics, "running a granite-switch pass", payload.as_ref())));
                if result.is_ok() {
                    metrics.observability.processed(fresh.saturating_sub(recycled));
                }
                let _ = output.send(result);
            }
        }
        WorkerCommand::DecisionLogitsRows { hidden, rows, output } => {
            if !output.is_closed() {
                let result = catch_unwind(AssertUnwindSafe(|| runtime.decision_logits_rows(&hidden, &rows)))
                    .unwrap_or_else(|payload| Err(record_panic(metrics, "computing decision logits", payload.as_ref())));
                let _ = output.send(result);
            }
        }
        WorkerCommand::Stats { output } => {
            let report = runtime.prefix_cache_report();
            // the receiver may be gone (the client hung up); that is not an error
            let _ = output.send(report);
        }
        WorkerCommand::PrefixBlocks { output } => {
            let _ = output.send((runtime.prefix_block_hashes(), runtime.prefix_block_size()));
        }
        WorkerCommand::ClearPrefixCache { output } => {
            let _ = output.send(runtime.clear_prefix_cache());
        }
        WorkerCommand::KvTierStats { output } => {
            let _ = output.send(runtime.kv_tier_stats());
        }
        WorkerCommand::KvExport { tokens, output } => {
            let result = catch_unwind(AssertUnwindSafe(|| runtime.kv_export_prompt(&tokens)))
                .unwrap_or_else(|payload| Err(record_panic(metrics, "exporting KV blocks", payload.as_ref())));
            let _ = output.send(result);
        }
        WorkerCommand::KvImport { chain, output } => {
            let result = catch_unwind(AssertUnwindSafe(|| runtime.kv_import_chain(&chain)))
                .unwrap_or_else(|payload| Err(record_panic(metrics, "importing KV blocks", payload.as_ref())));
            let _ = output.send(result);
        }
        WorkerCommand::ClearKvTier { output } => {
            let _ = output.send(runtime.clear_kv_tier());
        }
        WorkerCommand::Slot { slot, action, filename, output } => {
            let result = catch_unwind(AssertUnwindSafe(|| -> Result<crate::runtime::SlotOutcome, String> {
                match action.as_str() {
                    "save" => {
                        let (n_saved, n_written) = runtime.slot_save(slot, &filename)?;
                        Ok(crate::runtime::SlotOutcome { n_tokens: n_saved, n_bytes: n_written })
                    }
                    "restore" => {
                        let (n_restored, n_read) = runtime.slot_restore(slot, &filename)?;
                        Ok(crate::runtime::SlotOutcome { n_tokens: n_restored, n_bytes: n_read })
                    }
                    "erase" => Ok(crate::runtime::SlotOutcome { n_tokens: runtime.slot_erase(slot)?, n_bytes: 0 }),
                    other => Err(format!("invalid action '{other}'; use save, restore or erase")),
                }
            }))
            .unwrap_or_else(|payload| Err(record_panic(metrics, "slot action", payload.as_ref())));
            let _ = output.send(result);
        }
        WorkerCommand::PinPrefix { tokens, pin, output } => {
            let result = catch_unwind(AssertUnwindSafe(|| runtime.pin_prefix(&tokens, pin)))
                .unwrap_or_else(|payload| Err(record_panic(metrics, "pinning a prefix", payload.as_ref())));
            let _ = output.send(result);
        }
        WorkerCommand::VramResize { target_free_bytes, reserve_mib, output } => {
            if !output.is_closed() {
                let result = match runtime.resize_expert_slots(target_free_bytes, reserve_mib) {
                    Ok(outcome) => Ok(outcome),
                    Err(refused) => Err((refused.status, refused.message)),
                };
                let _ = output.send(result);
            }
        }
        WorkerCommand::VramStatus { output } => {
            if !output.is_closed() {
                let result = match runtime.elastic_status() {
                    Some(status) => Ok(status),
                    None => Err((400u16, "this model has no hot-expert slot pool, so there is no VRAM to give back".to_string())),
                };
                let _ = output.send(result);
            }
        }
        WorkerCommand::VisionUnload { output } => {
            // The generation is the worker's own counter of tower loads; the idle
            // thread compares it before clearing its mirror (see there).
            let dropped = if runtime.unload_vision_idle(std::time::Duration::ZERO) {
                let generation = {
                    let mut g = runtime.vision_generation.lock().unwrap_or_else(|e| e.into_inner());
                    let value = *g;
                    *g = value.wrapping_add(1);
                    value
                };
                Some(generation)
            } else {
                None
            };
            let _ = output.send(dropped);
        }
        WorkerCommand::VisionTower { output } => {
            if !output.is_closed() {
                let was_loaded = runtime.vision_loaded();
                let result = catch_unwind(AssertUnwindSafe(|| runtime.vision_encoder())).unwrap_or_else(|payload| Err(record_panic(metrics, "reloading the vision tower", payload.as_ref())));
                let result = result.map(|encoder| {
                    let generation = if was_loaded {
                        *runtime.vision_generation.lock().unwrap_or_else(|e| e.into_inner())
                    } else {
                        let mut g = runtime.vision_generation.lock().unwrap_or_else(|e| e.into_inner());
                        let value = g.wrapping_add(1);
                        *g = value;
                        value
                    };
                    (encoder, runtime.asr.clone(), generation)
                });
                let _ = output.send(result);
            }
        }
        WorkerCommand::SubmitDiffusion {
            request_id,
            prompt,
            max_tokens,
            sampling,
            stop_strings,
            stop_decode,
            req,
            features,
            prefix_salt,
            output,
        } => {
            metrics.observability.queue_time(output.submitted.elapsed().as_secs_f64());
            let admitted = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
                let features: Vec<(bool, &str)> = features.iter().map(|(on, name)| (*on, name.as_str())).collect();
                // Without stop strings no decoder is attached (apply_stop_strings returns early anyway).
                let fallback: std::sync::Arc<dyn crate::diffusion_lm::generate::StopDecode> =
                    stop_decode.unwrap_or_else(|| std::sync::Arc::new(crate::diffusion_lm::runtime_hook::NoStopDecode));
                submit_diffusion_now(runtime, &fallback, request_id.clone(), prompt, max_tokens, &sampling, stop_strings, &req, &features, prefix_salt)
                    .map(|_| ())
            }));
            match admitted {
                Ok(Ok(())) => {
                    outputs.insert(request_id, output);
                }
                Ok(Err(error)) => {
                    let _ = output.send(Err(error));
                }
                Err(payload) => {
                    let message = record_panic(metrics, "starting a diffusion request", payload.as_ref());
                    let _ = output.send(Err(message));
                }
            }
        }
        WorkerCommand::Submit {
            request_id,
            prompt,
            max_tokens,
            prefix_salt,
            media_hash,
            media_items,
            sampling,
            constraint,
            images,
            beam,
            output,
        } => {
            metrics.observability.queue_time(output.submitted.elapsed().as_secs_f64());
            // A panic in model code while a request is set up fails this request only.
            let admitted = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
                let sequence_id = match beam {
                    Some(beam) => runtime.submit_beam(request_id.clone(), prompt, max_tokens, *sampling, *beam)?,
                    None => runtime.submit_with_sampling(request_id.clone(), prompt, max_tokens, *sampling)?,
                };
                // the salt has to be on the sequence before the first admission computes its prefix chain
                runtime.set_request_prefix_salt(&request_id, prefix_salt);
                runtime.set_request_media_hash(&request_id, media_hash, &media_items);
                let attached = runtime
                    .attach_media(sequence_id, *images)
                    .and_then(|()| match constraint {
                        Some(constraint) => runtime.set_constraint(sequence_id, *constraint),
                        None => Ok(()),
                    });
                if let Err(error) = attached {
                    let _ = runtime.cancel_request(&request_id);
                    return Err(error);
                }
                Ok(())
            }));
            match admitted {
                Ok(Ok(())) => {
                    outputs.insert(request_id, output);
                }
                Ok(Err(error)) => {
                    let _ = output.send(Err(error));
                }
                Err(payload) => {
                    let message = record_panic(metrics, "starting a request", payload.as_ref());
                    let _ = catch_unwind(AssertUnwindSafe(|| runtime.cancel_request(&request_id)));
                    let _ = output.send(Err(message));
                }
            }
        }
    }
}

async fn pooling(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let input = body
        .get("input")
        .or_else(|| body.get("prompt"))
        .unwrap_or(&Value::Null);
    let inputs = match input {
        Value::Array(items) if items.first().is_some_and(|v| v.is_string() || v.is_array()) => {
            items.clone()
        }
        _ => vec![input.clone()],
    };
    if inputs.is_empty() || inputs.len() > 32 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "pooling batch must contain 1 to 32 inputs",
        );
    }
    let mut tokenized = Vec::new();
    for item in &inputs {
        match input_tokens(&state, item) {
            Ok(ids) if ids.len() <= state.max_context => tokenized.push(ids),
            Ok(_) => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "pooling input exceeds model context",
                )
            }
            Err(e) => return api_error(StatusCode::BAD_REQUEST, &e),
        }
    }
    let task = body.get("task").and_then(Value::as_str).unwrap_or("embed");
    let pooling_mode = match task {
        "token_embed" | "last" => "last",
        _ => body.get("pooling").and_then(Value::as_str).unwrap_or("mean"),
    };
    let mode = if matches!(pooling_mode, "last" | "mean") { pooling_mode } else { "mean" };

    // a draining server takes no new work: the load balancer should send it to another one
    if let Some(refusal) = state.draining_response() {
        return refusal;
    }
    let _permit = match state.admission.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "inference request limit reached",
            )
        }
    };
    let mut data = Vec::new();
    let mut total_tokens = 0;
    for (index, tokens) in tokenized.into_iter().enumerate() {
        total_tokens += tokens.len();
        let (tx, rx) = tokio::sync::oneshot::channel();
        if state
            .worker
            .send(WorkerCommand::Embed {
                tokens,
                pooling: mode.into(),
                output: tx,
            })
            .is_err()
        {
            return api_error(StatusCode::SERVICE_UNAVAILABLE, "model worker unavailable");
        }
        let vector = match rx.await {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => return api_error(StatusCode::SERVICE_UNAVAILABLE, &e),
            Err(_) => {
                return api_error(StatusCode::SERVICE_UNAVAILABLE, "embedding worker stopped")
            }
        };
        data.push(json!({
            "object": "embedding",
            "index": index,
            "embedding": vector,
        }));
    }
    Json(json!({
        "object": "list",
        "data": data,
        "model": state.model_name,
        "usage": {
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens
        }
    }))
    .into_response()
}

async fn score(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let (t1, t2s) = if let (Some(t1), Some(t2)) = (
        body.get("text_1").and_then(Value::as_str),
        body.get("text_2"),
    ) {
        let docs = match t2 {
            Value::Array(arr) => arr
                .iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect::<Vec<_>>(),
            Value::String(s) => vec![s.clone()],
            _ => return api_error(StatusCode::BAD_REQUEST, "text_2 must be string or string array"),
        };
        (t1.to_string(), docs)
    } else {
        return api_error(StatusCode::BAD_REQUEST, "request must include text_1 and text_2");
    };

    // a draining server takes no new work: the load balancer should send it to another one
    if let Some(refusal) = state.draining_response() {
        return refusal;
    }
    let _permit = match state.admission.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "inference request limit reached",
            )
        }
    };

    let embed_one = |text: String| {
        let st = state.clone();
        async move {
            let ids = input_tokens(&st, &Value::String(text))
                .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
            let tokens_len = ids.len();
            let (tx, rx) = tokio::sync::oneshot::channel();
            st.worker
                .send(WorkerCommand::Embed {
                    tokens: ids,
                    pooling: "mean".into(),
                    output: tx,
                })
                .map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, "model worker unavailable".into()))?;
            let vec = rx.await
                .map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, "embedding worker stopped".into()))?
                .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e))?;
            Ok::<_, (StatusCode, String)>((vec, tokens_len))
        }
    };

    let (v1, t1_tokens) = match embed_one(t1).await {
        Ok(v) => v,
        Err((sc, msg)) => return api_error(sc, &msg),
    };

    let mut scores = Vec::new();
    let mut total_tokens = t1_tokens;
    for (index, doc) in t2s.into_iter().enumerate() {
        let (v2, d_tokens) = match embed_one(doc).await {
            Ok(v) => v,
            Err((sc, msg)) => return api_error(sc, &msg),
        };
        total_tokens += d_tokens;
        let dot: f32 = v1.iter().zip(&v2).map(|(&a, &b)| a * b).sum();
        let n1: f32 = v1.iter().map(|a| a * a).sum::<f32>().sqrt();
        let n2: f32 = v2.iter().map(|a| a * a).sum::<f32>().sqrt();
        let sim = if n1 > 0.0 && n2 > 0.0 { dot / (n1 * n2) } else { 0.0 };
        scores.push(json!({
            "index": index,
            "object": "score",
            "score": sim,
        }));
    }

    Json(json!({
        "object": "list",
        "model": state.model_name,
        "data": scores,
        "usage": {
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens
        }
    }))
    .into_response()
}

async fn rerank(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let query = match body.get("query").and_then(Value::as_str) {
        Some(q) => q.to_string(),
        None => return api_error(StatusCode::BAD_REQUEST, "missing query"),
    };
    let documents = match body.get("documents").and_then(Value::as_array) {
        Some(arr) => arr
            .iter()
            .filter_map(Value::as_str)
            .map(String::from)
            .collect::<Vec<_>>(),
        None => return api_error(StatusCode::BAD_REQUEST, "missing documents array"),
    };
    let top_n = body
        .get("top_n")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(documents.len())
        .min(documents.len());
    let return_docs = body
        .get("return_documents")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    // a draining server takes no new work: the load balancer should send it to another one
    if let Some(refusal) = state.draining_response() {
        return refusal;
    }
    let _permit = match state.admission.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "inference request limit reached",
            )
        }
    };

    let embed_one = |text: String| {
        let st = state.clone();
        async move {
            let ids = input_tokens(&st, &Value::String(text))
                .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
            let tokens_len = ids.len();
            let (tx, rx) = tokio::sync::oneshot::channel();
            st.worker
                .send(WorkerCommand::Embed {
                    tokens: ids,
                    pooling: "mean".into(),
                    output: tx,
                })
                .map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, "model worker unavailable".into()))?;
            let vec = rx.await
                .map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, "embedding worker stopped".into()))?
                .map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e))?;
            Ok::<_, (StatusCode, String)>((vec, tokens_len))
        }
    };

    let (q_vec, q_tokens) = match embed_one(query).await {
        Ok(v) => v,
        Err((sc, msg)) => return api_error(sc, &msg),
    };

    let mut ranked = Vec::new();
    let mut total_tokens = q_tokens;
    for (index, doc) in documents.into_iter().enumerate() {
        let (d_vec, d_tokens) = match embed_one(doc.clone()).await {
            Ok(v) => v,
            Err((sc, msg)) => return api_error(sc, &msg),
        };
        total_tokens += d_tokens;
        let dot: f32 = q_vec.iter().zip(&d_vec).map(|(&a, &b)| a * b).sum();
        let n1: f32 = q_vec.iter().map(|a| a * a).sum::<f32>().sqrt();
        let n2: f32 = d_vec.iter().map(|a| a * a).sum::<f32>().sqrt();
        let sim = if n1 > 0.0 && n2 > 0.0 { dot / (n1 * n2) } else { 0.0 };
        ranked.push((index, sim, doc));
    }
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    ranked.truncate(top_n);

    let results: Vec<Value> = ranked
        .into_iter()
        .map(|(index, score, doc)| {
            if return_docs {
                json!({
                    "index": index,
                    "relevance_score": score,
                    "document": { "text": doc }
                })
            } else {
                json!({
                    "index": index,
                    "relevance_score": score,
                })
            }
        })
        .collect();

    let id = format!(
        "rerank_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    );
    Json(json!({
        "id": id,
        "results": results,
        "model": state.model_name,
        "usage": {
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens
        },
        "meta": {
            "api_version": { "version": "2" },
            "billed_units": { "search_units": 0, "input_tokens": total_tokens }
        }
    }))
    .into_response()
}

async fn classify(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let input = body.get("input").unwrap_or(&Value::Null);
    let inputs = match input {
        Value::Array(items) => items.clone(),
        _ => vec![input.clone()],
    };
    if inputs.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "input must not be empty");
    }
    // a draining server takes no new work: the load balancer should send it to another one
    if let Some(refusal) = state.draining_response() {
        return refusal;
    }
    let _permit = match state.admission.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "inference request limit reached",
            )
        }
    };
    let mut results = Vec::new();
    for item in inputs {
        let text = match item.as_str() {
            Some(s) => s.to_string(),
            None => return api_error(StatusCode::BAD_REQUEST, "each input must be a string"),
        };
        let ids = match input_tokens(&state, &Value::String(text)) {
            Ok(t) => t,
            Err(e) => return api_error(StatusCode::BAD_REQUEST, &e),
        };
        let (tx, rx) = tokio::sync::oneshot::channel();
        if state
            .worker
            .send(WorkerCommand::Embed {
                tokens: ids,
                pooling: "last".into(),
                output: tx,
            })
            .is_err()
        {
            return api_error(StatusCode::SERVICE_UNAVAILABLE, "model worker unavailable");
        }
        let vec = match rx.await {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => return api_error(StatusCode::SERVICE_UNAVAILABLE, &e),
            Err(_) => return api_error(StatusCode::SERVICE_UNAVAILABLE, "worker stopped"),
        };
        let max_val = vec.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp_sum: f32 = vec.iter().map(|&x| (x - max_val).exp()).sum();
        let probs: Vec<f32> = vec.iter().map(|&x| if exp_sum > 0.0 { (x - max_val).exp() / exp_sum } else { 0.0 }).collect();
        results.push(json!({
            "label": "label_0",
            "probs": probs,
            "logits": vec,
        }));
    }
    Json(json!({
        "object": "list",
        "model": state.model_name,
        "data": results,
    }))
    .into_response()
}

/// Liveness: the process answers HTTP. It stays `ok` while the model loads or drains so that orchestrators do not
/// restart a healthy process; `/ready` says whether requests can be served.
async fn health() -> Json<Value> {
    Json(json!({"status":"ok"}))
}

/// `/health` of the main router: never "ok" with a dead parallel group —
/// a supervisor reading /health must restart the process, not keep routing to it. While the group is
/// being relaunched under supervision the same server answers 503 with `Retry-After`; the dead
/// group's named cause (the rank that was lost, with how often) rides along, so a node in a
/// crash loop is named here as well as in the log.
async fn health_app(state: &AppState) -> Response {
    if state.metrics.group_dead.load(Ordering::Relaxed) {
        let after = state.metrics.restart_after_secs.load(Ordering::Relaxed).max(1).to_string();
        let cause = state.metrics.group_dead_cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            [(axum::http::header::RETRY_AFTER, after)],
            Json(json!({"status": "dead", "reason": "parallel group restarting", "cause": cause})),
        )
            .into_response();
    }
    Json(json!({"status": "ok"})).into_response()
}

/// Readiness: 200 only while the listener is up, the model is loaded and the worker thread keeps making progress
/// (it wakes at least once a second when idle); 503 during start-up, shutdown or when the worker is stuck.
async fn ready_check(State(state): State<Arc<AppState>>) -> Response {
    let now = state.metrics.started.elapsed().as_millis() as u64;
    let idle_ms = now.saturating_sub(state.metrics.heartbeat_ms.load(Ordering::Relaxed));
    let serving = state.ready.load(Ordering::Relaxed) && !state.draining.load(Ordering::Relaxed) && !state.metrics.group_dead.load(Ordering::Relaxed);
    let responsive = idle_ms < state.metrics.stall_ms.load(Ordering::Relaxed);
    let status = if serving && responsive { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    let reason = if state.metrics.group_dead.load(Ordering::Relaxed) {
        "parallel group restarting"
    } else if state.draining.load(Ordering::Relaxed) {
        "draining"
    } else if !serving {
        "starting or shutting down"
    } else if !responsive {
        "worker not responding"
    } else {
        "ready"
    };
    let mut response = (
        status,
        Json(json!({
            "status": if status == StatusCode::OK { "ready" } else { "not_ready" },
            "reason": reason,
            "model": state.model_name,
            "worker_idle_ms": idle_ms,
            "worker_panics": state.metrics.worker_panics.load(Ordering::Relaxed),
        })),
    )
        .into_response();
    if state.metrics.group_dead.load(Ordering::Relaxed) {
        if let Ok(value) = state.metrics.restart_after_secs.load(Ordering::Relaxed).max(1).to_string().parse() {
            response.headers_mut().insert(axum::http::header::RETRY_AFTER, value);
        }
    }
    response
}

/// Active health check (vLLM v0.35 parity): runs a 1-token generation probe against the scheduler.
async fn health_generate(State(state): State<Arc<AppState>>) -> Response {
    if !state.ready.load(Ordering::Relaxed) || state.draining.load(Ordering::Relaxed) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "not_ready"})),
        )
            .into_response();
    }
    let prompt = state
        .tokenizer
        .encode_plain("hi")
        .ok()
        .filter(|ids| !ids.is_empty())
        .map(|ids| vec![i64::from(ids[0])])
        .unwrap_or_else(|| vec![1]);
    let started = Instant::now();
    let seq = state.next_request.fetch_add(1, Ordering::Relaxed);
    let req_id = format!("health-{seq}");
    // A diffusion model answers its one-token probe through the diffusion loop (the route it
    // documents); an ordinary model through the scheduler. Either path proves the worker runs.
    let probe = if let Some(cfg) = state.diffusion.as_ref() {
        let mut req = crate::diffusion_lm::DiffusionRequest::default();
        if req.mode.is_none() {
            req.mode = state.diffusion_mode;
        }
        if req.max_passes.is_none() {
            req.max_passes = state.diffusion_max_passes;
        }
        if req.threshold.is_none() {
            req.threshold = state.diffusion_threshold;
        }
        let (mode, _, _) = req.resolved(cfg);
        if mode == crate::diffusion_lm::DiffusionMode::Autoregressive {
            Admission::ordinary()
        } else {
            Admission { diffusion: Some((req, Vec::new())), stop_strings: Vec::new(), autoregressive: false, caller: None, count_request: true }
        }
    } else {
        Admission::ordinary()
    };
    let mut rx = match submit_request_admitted(
        &state,
        &req_id,
        prompt,
        1,
        crate::sampling::SamplingParams::default(),
        None,
        ImageOverrides::default(),
        0,
        None,
        probe,
    ) {
        Ok(rx) => rx,
        Err(response) => return response,
    };
    if let Some(msg) = rx.recv().await {
        match msg {
            Ok(_) => {
                return (
                    StatusCode::OK,
                    Json(json!({
                        "status": "ok",
                        "model": state.model_name,
                        "latency_ms": started.elapsed().as_millis(),
                    })),
                )
                    .into_response();
            }
            Err(err) => {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({"status": "error", "error": err})),
                )
                    .into_response();
            }
        }
    }
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({"status": "error", "error": "generation stream closed without output"})),
    )
        .into_response()
}

async fn webui(State(state): State<Arc<AppState>>, headers: axum::http::HeaderMap) -> Response {
    crate::webui::page(state.http.security.auth_required(), &headers)
}

async fn catalogue(axum::extract::Path(lang): axum::extract::Path<String>) -> Response {
    crate::webui::catalogue_response(lang.strip_suffix(".json").unwrap_or(&lang))
}

/// Counters of the HTTP layer and the worker that are not part of the inference metrics.
fn server_health_metrics(state: &AppState) -> String {
    let counters = &state.http.counters;
    format!(
        "# HELP fllm_worker_panics_total Panics in model code that were contained and failed the affected requests\n# TYPE fllm_worker_panics_total counter\nfllm_worker_panics_total {}\n\
         # HELP fllm_queue_rejections_total Requests answered with 429 because the admission queue was full\n# TYPE fllm_queue_rejections_total counter\nfllm_queue_rejections_total {}\n\
         # HELP fllm_rate_limited_total Requests answered with 429 because an API key exceeded --rate-limit\n# TYPE fllm_rate_limited_total counter\nfllm_rate_limited_total {}\n\
         # HELP fllm_http_connections Open client connections\n# TYPE fllm_http_connections gauge\nfllm_http_connections {}\n\
         # HELP fllm_http_connections_rejected_total Connections refused because --max-connections was reached\n# TYPE fllm_http_connections_rejected_total counter\nfllm_http_connections_rejected_total {}\n\
         # HELP fllm_http_request_timeouts_total Requests cancelled by --request-timeout\n# TYPE fllm_http_request_timeouts_total counter\nfllm_http_request_timeouts_total {}\n",
        state.metrics.worker_panics.load(Ordering::Relaxed),
        state.metrics.queue_rejections.load(Ordering::Relaxed),
        state.http.security.rejected_total(),
        counters.connections_open.load(Ordering::Relaxed),
        counters.connections_rejected.load(Ordering::Relaxed),
        counters.request_timeouts.load(Ordering::Relaxed),
    )
}

/// `GET /admin/prefix-cache`: the entries the prefix cache holds, their hashes and the hit counter. Goes through the worker,
/// because the cache lives on the inference thread.
async fn admin_prefix_cache(State(state): State<Arc<AppState>>) -> Response {
    let (output, answer) = tokio::sync::oneshot::channel();
    if state.worker.send(WorkerCommand::Stats { output }).is_err() {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, "the inference worker is not running");
    }
    match answer.await {
        Ok(report) => Json(report).into_response(),
        Err(_) => api_error(StatusCode::SERVICE_UNAVAILABLE, "the inference worker did not answer"),
    }
}

/// `GET /admin/prefix-blocks`: the chain hashes of the blocks the prefix cache holds
/// (newest first), for the router's block-aware pick. Off when the cache is off (empty list).
async fn admin_prefix_blocks(State(state): State<Arc<AppState>>) -> Response {
    let (output, answer) = tokio::sync::oneshot::channel();
    if state.worker.send(WorkerCommand::PrefixBlocks { output }).is_err() {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, "the inference worker is not running");
    }
    match answer.await {
        Ok((blocks, block_size)) => Json(json!({"blocks": blocks, "count": blocks.len(), "block_size": block_size})).into_response(),
        Err(_) => api_error(StatusCode::SERVICE_UNAVAILABLE, "the inference worker did not answer"),
    }
}

/// `GET /admin/keys`: the tenant keys (digests and limits only, never a secret).
async fn admin_list_keys(State(state): State<Arc<AppState>>) -> Response {
    Json(json!({"keys": state.http.security.list_keys()})).into_response()
}

/// `POST /admin/keys`: creates a tenant key. The secret is generated when the body carries
/// none (`api_key` absent) and returned once in `api_key`; only its digest is kept.
/// Body: `{label, role: admin|user|telemetry, api_key?, requests_per_minute?,
/// tokens_per_minute?, tenant: {allowed_models?, requests_per_day?, tokens_per_day?,
/// output_tokens_per_minute?, concurrency?, priority?, budget_micro?, expires_at?}}`.
async fn admin_create_key(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    let label = body["label"].as_str().unwrap_or("").to_owned();
    let role = body["role"].as_str().unwrap_or(if body["admin"].as_bool().unwrap_or(false) { "admin" } else { "user" });
    let (admin, telemetry) = match role {
        "admin" => (true, false),
        "telemetry" => (false, true),
        "user" => (false, false),
        other => return api_error(StatusCode::BAD_REQUEST, &format!("unknown role '{other}' (admin, user or telemetry)")),
    };
    let raw = match body["api_key"].as_str() {
        Some(text) if !text.trim().is_empty() => text.to_owned(),
        _ => security::generate_secret(),
    };
    let tenant = security::TenantSpec::from_json_value(&body["tenant"]);
    let actor = security::Security::caller_label();
    match state.http.security.add_key_tenant(&raw, &label, body["requests_per_minute"].as_f64(), body["tokens_per_minute"].as_f64(), admin, telemetry, tenant, &actor) {
        Ok(info) => Json(info).into_response(),
        Err(error) => api_error(StatusCode::BAD_REQUEST, &error),
    }
}

/// `POST /admin/keys/{id}/rotate`: replaces the secret of one key (by id or label); the old
/// secret stops working at once. The new secret is generated and returned once.
async fn admin_rotate_key(State(state): State<Arc<AppState>>, axum::extract::Path(id): axum::extract::Path<String>, body: Option<Json<Value>>) -> Response {
    let raw = body.as_ref().and_then(|b| b.0.get("api_key").and_then(Value::as_str)).filter(|text| !text.trim().is_empty()).map(str::to_owned).unwrap_or_else(security::generate_secret);
    let actor = security::Security::caller_label();
    match state.http.security.rotate_key(&id, &raw, &actor) {
        Ok(info) => Json(info).into_response(),
        Err(error) => api_error(StatusCode::BAD_REQUEST, &error),
    }
}

/// `GET /admin/usage`: the aggregated usage per tenant and model over the last
/// 10,000 records (the tail of the file, read on a blocking thread: the whole-file
/// read used to happen on the async worker).
async fn admin_usage(State(_state): State<Arc<AppState>>) -> Response {
    let Some(log) = usage::shared() else {
        return Json(json!({"enabled": false, "rows": []})).into_response();
    };
    let dropped = log.dropped();
    let written = log.written();
    let read = tokio::task::spawn_blocking(move || log.read_tail(10_000, 16 * 1024 * 1024)).await;
    match read {
        Ok(Ok(records)) => Json(json!({"enabled": true, "rows": usage::aggregate(&records), "dropped": dropped, "written": written, "records_read": records.len()})).into_response(),
        Ok(Err(error)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &error),
        Err(error) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &format!("the usage reader stopped: {error}")),
    }
}

/// `GET /admin/usage/export?format=json|csv`: every usage record. Prompt text is never
/// exported, whichever switch was used when recording.
async fn admin_usage_export(State(state): State<Arc<AppState>>, axum::extract::Query(query): axum::extract::Query<std::collections::HashMap<String, String>>) -> Response {
    let _ = state;
    let Some(log) = usage::shared() else {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, "no usage log is configured (--usage-log)");
    };
    let records = match log.read_back() {
        Ok(records) => records,
        Err(error) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &error),
    };
    if query.get("format").map(String::as_str) == Some("csv") {
        let body = usage::to_csv(&records);
        ([(axum::http::header::CONTENT_TYPE, "text/csv")], body).into_response()
    } else {
        let rows: Vec<Value> = records.iter().map(|record| {
            json!({
                "ts": record.ts, "tenant_id": record.tenant_id, "tenant_label": record.tenant_label, "model": record.model,
                "prompt_tokens": record.prompt_tokens, "completion_tokens": record.completion_tokens, "cached_tokens": record.cached_tokens,
                "latency_ms": record.latency_ms, "status": record.status,
            })
        }).collect();
        Json(json!({"records": rows, "dropped": log.dropped()})).into_response()
    }
}

/// `GET /admin/audit`: the audit log lines (ids and labels only, never a secret).
async fn admin_audit(State(state): State<Arc<AppState>>) -> Response {
    let Some(audit) = state.http.security.audit() else {
        return Json(json!({"enabled": false, "records": []})).into_response();
    };
    let text = match std::fs::read_to_string(audit.path()) {
        Ok(text) => text,
        Err(_) => return Json(json!({"enabled": true, "records": []})).into_response(),
    };
    let records: Vec<Value> = text.lines().filter_map(|line| serde_json::from_str(line).ok()).collect();
    Json(json!({"enabled": true, "records": records})).into_response()
}

/// `DELETE /admin/prefix-cache`: drop every entry and hand the blocks back to the allocator.
async fn admin_prefix_cache_clear(State(state): State<Arc<AppState>>) -> Response {
    let (output, answer) = tokio::sync::oneshot::channel();
    if state.worker.send(WorkerCommand::ClearPrefixCache { output }).is_err() {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, "the inference worker is not running");
    }
    match answer.await {
        Ok(Ok(dropped)) => Json(json!({"dropped": dropped})).into_response(),
        Ok(Err(error)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &error),
        Err(_) => api_error(StatusCode::SERVICE_UNAVAILABLE, "the inference worker did not answer"),
    }
}

/// Largest KV chain the import route takes (a long prompt of a big model is many gigabytes; the limit stops a runaway sender).
const DISAGG_MAX_BODY: u64 = 64 << 30;

/// `POST /admin/disagg/export` `{"tokens":[..], "target":"http://decode:8000"}`: prefill side of disaggregated serving. The prompt must have
/// been prefilled on this server just before (e.g. a completion with `max_tokens` 1); its cached KV blocks go to `target` over the transport
/// the target string names (an HTTP URL, or a shared directory with `dir:PATH`). Without `target` the reply is the encoded chain itself.
async fn admin_disagg_export(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    let Some(tokens) = body.get("tokens").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_i64).collect::<Vec<i64>>()).filter(|t| !t.is_empty()) else {
        return api_error(StatusCode::BAD_REQUEST, "tokens must be a non-empty array of token ids");
    };
    let (output, answer) = tokio::sync::oneshot::channel();
    if state.worker.send(WorkerCommand::KvExport { tokens, output }).is_err() {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, "the inference worker is not running");
    }
    let chain = match answer.await {
        Ok(Ok(chain)) => chain,
        Ok(Err(error)) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &error),
        Err(_) => return api_error(StatusCode::SERVICE_UNAVAILABLE, "the inference worker did not answer"),
    };
    let (blocks, bytes) = (chain.blocks.len(), chain.payload_bytes());
    let started = Instant::now();
    let payload = chain.encode();
    let Some(target) = body.get("target").and_then(Value::as_str).filter(|t| !t.is_empty()).map(str::to_owned) else {
        return ([(axum::http::header::CONTENT_TYPE, "application/octet-stream")], payload).into_response();
    };
    let sent = tokio::task::spawn_blocking(move || {
        let transport = crate::kv_transfer::transport_for(&target);
        let name = transport.name();
        let destination = crate::kv_transfer::strip_dir_prefix(&target).to_owned();
        transport.send(&destination, &payload).map(|()| name)
    })
    .await;
    match sent {
        Ok(Ok(transport)) => Json(json!({"blocks": blocks, "bytes": bytes, "transport": transport, "seconds": started.elapsed().as_secs_f64()})).into_response(),
        Ok(Err(error)) => api_error(StatusCode::BAD_GATEWAY, &error),
        Err(error) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &error.to_string()),
    }
}

/// `POST /admin/disagg/import` (body: an encoded KV chain): decode side of disaggregated serving.
async fn admin_disagg_import(State(state): State<Arc<AppState>>, body: axum::body::Bytes) -> Response {
    let chain = match crate::kv_transfer::KvChain::decode(&body) {
        Ok(chain) => chain,
        Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
    };
    let (output, answer) = tokio::sync::oneshot::channel();
    if state.worker.send(WorkerCommand::KvImport { chain: Box::new(chain), output }).is_err() {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, "the inference worker is not running");
    }
    match answer.await {
        Ok(Ok((imported, present))) => Json(json!({"imported": imported, "already_cached": present})).into_response(),
        Ok(Err(error)) => api_error(StatusCode::CONFLICT, &error),
        Err(_) => api_error(StatusCode::SERVICE_UNAVAILABLE, "the inference worker did not answer"),
    }
}

/// `POST /admin/prefix-cache/pin` `{"messages":[..]}` or `{"prompt":".."}` (or `{"tokens":[..]}`) `[, "pin": false]`: keeps the cached blocks of this
/// prompt, the way the chat route would render it, out of eviction; with `"pin": false` they can go again. A pinned prefix is read back from
/// the memory and disk tiers first when the cache dropped it, so after a restart the same call brings a codebase prefix back. The prompt is
/// rendered exactly like a request's, so the pinned blocks are the ones the next request will look for. Only the default namespace can be
/// pinned (a request with a `cache_salt` has its own blocks that this route does not name).
async fn admin_prefix_pin(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    let pin = body.get("pin").and_then(Value::as_bool).unwrap_or(true);
    let tokens: Vec<i64> = if let Some(ids) = body.get("tokens").and_then(Value::as_array) {
        let ids: Vec<i64> = ids.iter().filter_map(Value::as_i64).collect();
        if ids.iter().any(|id| *id < 0 || (*id as usize) >= state.tokenizer.vocab_size()) {
            return api_error(StatusCode::BAD_REQUEST, "tokens contain an id outside the vocabulary");
        }
        ids
    } else {
        let text = if let Some(messages) = body.get("messages") {
            match render_messages(&state, messages.clone(), body.get("tools").cloned(), body.get("chat_template_kwargs").and_then(Value::as_object).cloned()) {
                Ok(prompt) => prompt,
                Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
            }
        } else if let Some(prompt) = body.get("prompt").and_then(Value::as_str) {
            prompt.to_owned()
        } else {
            return api_error(StatusCode::BAD_REQUEST, "messages, prompt or tokens is required");
        };
        match state.tokenizer.encode(&text) {
            Ok(ids) => ids.into_iter().map(i64::from).collect(),
            Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
        }
    };
    if tokens.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "the prompt has no tokens");
    }
    let total = tokens.len();
    let (output, answer) = tokio::sync::oneshot::channel();
    if state.worker.send(WorkerCommand::PinPrefix { tokens, pin, output }).is_err() {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, "the inference worker is not running");
    }
    match answer.await {
        Ok(Ok(outcome)) => Json(json!({
            "pinned": pin, "blocks": outcome.blocks, "full_blocks": outcome.full_blocks, "prompt_tokens": total,
            "complete": outcome.blocks == outcome.full_blocks,
            // the share of the pool that may be pinned was reached: the rest of the prompt is not pinned
            "limited": outcome.limited, "limit_blocks": outcome.limit_blocks,
        })).into_response(),
        Ok(Err(error)) => api_error(StatusCode::CONFLICT, &error),
        Err(_) => api_error(StatusCode::SERVICE_UNAVAILABLE, "the inference worker did not answer"),
    }
}

/// `GET /admin/kv-tier`: how much the disk tier holds and how often it was used.
async fn admin_kv_tier(State(state): State<Arc<AppState>>) -> Response {
    let (output, answer) = tokio::sync::oneshot::channel();
    if state.worker.send(WorkerCommand::KvTierStats { output }).is_err() {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, "the inference worker is not running");
    }
    match answer.await {
        Ok(stats) => Json(stats).into_response(),
        Err(_) => api_error(StatusCode::SERVICE_UNAVAILABLE, "the inference worker did not answer"),
    }
}

/// `DELETE /admin/kv-tier`: drop every stored block on disk.
async fn admin_kv_tier_clear(State(state): State<Arc<AppState>>) -> Response {
    let (output, answer) = tokio::sync::oneshot::channel();
    if state.worker.send(WorkerCommand::ClearKvTier { output }).is_err() {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, "the inference worker is not running");
    }
    match answer.await {
        Ok(removed) => Json(json!({"removed": removed})).into_response(),
        Err(_) => api_error(StatusCode::SERVICE_UNAVAILABLE, "the inference worker did not answer"),
    }
}

/// `GET /admin/config`: the settings that are actually in force — what the environment and the page decided, in one place.
async fn admin_config(State(state): State<Arc<AppState>>) -> Response {
    let env = |name: &str| std::env::var(name).ok().filter(|value| !value.trim().is_empty());
    Json(json!({
        "model": state.model_name,
        "model_arch": state.model_arch,
        "cache_identity": state.cache_identity,
        "max_context": state.max_context,
        "max_sequences": state.max_sequences,
        "ready": state.ready.load(Ordering::Relaxed),
        "draining": state.draining.load(Ordering::Relaxed),
        "output_cache": state.cache.stats(),
        "prefix_cache": !matches!(
            env("FLLM_PREFIX_CACHE").unwrap_or_default().trim().to_ascii_lowercase().as_str(),
            "off" | "0" | "no" | "false"
        ),
        "prefix_salt_set": env("FLLM_PREFIX_SALT").is_some(),
        "prefix_seed": crate::scheduler::prefix_seed(),
        "preemption": match env("FLLM_PREEMPTION").unwrap_or_default().trim().to_ascii_lowercase().as_str() {
            "swap" => "swap",
            _ => "recompute",
        },
        "telemetry": state.tracer.stats(),
        "coalescing": state.coalesce.stats(),
    }))
    .into_response()
}

/// The engine half of `GET /v1/telemetry` (schema v1): requests, tokens, caches, speculation,
/// the expert cache and the loaded model. Token rates are the last ten seconds from the metrics
/// counters, the same window the Prometheus gauge uses.
fn telemetry_engine_json(state: &AppState) -> serde_json::Map<String, Value> {
    let m = &state.metrics;
    let obs = &m.observability;
    let cache = state.cache.stats();
    let spec = obs.speculative_totals();
    let mut out = serde_json::Map::new();
    out.insert("model".into(), json!(state.model_name));
    out.insert("model_arch".into(), json!(state.model_arch));
    out.insert("max_context".into(), json!(state.max_context));
    out.insert("max_sequences".into(), json!(state.max_sequences));
    out.insert("ready".into(), json!(state.ready.load(Ordering::Relaxed)));
    out.insert("draining".into(), json!(state.draining.load(Ordering::Relaxed)));
    out.insert("uptime_s".into(), json!(m.started.elapsed().as_secs_f64()));
    out.insert("requests_running".into(), json!(m.slots_running.load(Ordering::Relaxed)));
    out.insert("requests_waiting".into(), json!(m.slots_waiting.load(Ordering::Relaxed)));
    out.insert("requests_total".into(), json!(m.requests.load(Ordering::Relaxed)));
    out.insert("prompt_tokens_total".into(), json!(obs.prompt_tokens_total()));
    out.insert("generated_tokens_total".into(), json!(m.generated_tokens.load(Ordering::Relaxed)));
    out.insert("generated_tokens_per_s".into(), json!(obs.tokens_per_second()));
    out.insert("prompt_tokens_per_s".into(), json!(obs.prompt_tokens_per_second()));
    // Time to first token over every request that produced a token (from the Prometheus
    // histogram): count, mean, p50, p95. Before the first token all four are null with the
    // reason, so a monitor says "not available" instead of a made-up 0.
    match obs.ttft_summary() {
        Some((count, mean, p50, p95)) => {
            out.insert("ttft_requests".into(), json!(count));
            out.insert("ttft_mean_s".into(), json!(mean));
            // A percentile above the greatest bucket reads null with the words over 120 s:
            // JSON has no infinity, and a made-up big number would lie just as much.
            if p50.is_finite() {
                out.insert("ttft_p50_s".into(), json!(p50));
            } else {
                out.insert("ttft_p50_s".into(), Value::Null);
                out.insert("ttft_p50_s_unavailable".into(), json!("over 120 s"));
            }
            if p95.is_finite() {
                out.insert("ttft_p95_s".into(), json!(p95));
            } else {
                out.insert("ttft_p95_s".into(), Value::Null);
                out.insert("ttft_p95_s_unavailable".into(), json!("over 120 s"));
            }
        }
        None => {
            out.insert("ttft_requests".into(), Value::Null);
            out.insert("ttft_mean_s".into(), Value::Null);
            out.insert("ttft_mean_s_unavailable".into(), json!("no request has produced its first token yet"));
            out.insert("ttft_p50_s".into(), Value::Null);
            out.insert("ttft_p50_s_unavailable".into(), json!("no request has produced its first token yet"));
            out.insert("ttft_p95_s".into(), Value::Null);
            out.insert("ttft_p95_s_unavailable".into(), json!("no request has produced its first token yet"));
        }
    }
    // The newest finished requests (text-free counters, newest last): what the monitor's
    // Recent requests card lists. Bounded to the last 32 in `Metrics`.
    let recent: Vec<Value> = obs
        .recent_requests()
        .iter()
        .map(|r| {
            json!({
                "prompt_tokens": r.prompt_tokens,
                "generated_tokens": r.generated_tokens,
                "ttft_s": r.ttft_s,
                "duration_s": r.duration_s,
                "finish_reason": r.finish_reason,
                "from_cache": r.from_cache,
            })
        })
        .collect();
    out.insert("recent_requests".into(), json!(recent));
    out.insert("cache_hits".into(), cache.get("hits").cloned().unwrap_or(json!(0)));
    out.insert("cache_misses".into(), cache.get("misses").cloned().unwrap_or(json!(0)));
    out.insert("prefix_cache_hits".into(), json!(obs.prefix_cache_hits()));
    out.insert(
        "speculation".into(),
        json!({
            "steps": spec.steps,
            "proposed": spec.proposed,
            "accepted": spec.accepted,
            "emitted": spec.emitted,
            "acceptance_rate": spec.acceptance_rate(),
            "mean_accepted_length": spec.mean_accepted_length(),
            "mean_tokens_per_step": spec.mean_emitted(),
            "speedup_estimate": spec.speedup_estimate(),
        }),
    );
    out.insert("expert_cache".into(), crate::expert_cache::status_json());
    out.insert("loaded_model".into(), json!(state.model_name));
    // The models list the multi-model server will carry: today the one loaded model, in the
    // same shape, so a monitor already groups by it. Its per-model file size is the facts size
    // (0 where the file carries none, which a monitor reads as not available).
    let model_size = if state.facts.size_bytes > 0 { json!(state.facts.size_bytes) } else { Value::Null };
    out.insert(
        "models".into(),
        json!([{
            "id": state.model_name,
            "arch": state.model_arch,
            "size_bytes": model_size,
            "context": state.max_context,
            "max_sequences": state.max_sequences,
            "requests_running": m.slots_running.load(Ordering::Relaxed),
            "requests_waiting": m.slots_waiting.load(Ordering::Relaxed),
        }]),
    );
    // The parallel group this process belongs to (null on a single device): the ranks of this
    // node, their devices and the layer ranges, from the one layout the start already built.
    match crate::parallel::config::global() {
        Some(cfg) => {
            let local = cfg.local_world_size();
            let ranks: Vec<Value> = (0..local)
                .map(|r| {
                    let world = cfg.world_rank(r);
                    let stage = cfg.stage_of(world);
                    let dev = cfg.rank_device(r).map(|(backend, index)| format!("{backend}:{index}")).unwrap_or_else(|| format!("device {}", cfg.device_of(r)));
                    let range = match cfg.stage_ranges.get(stage) {
                        Some(r) => json!([r.start, r.end]),
                        None => Value::Null,
                    };
                    json!({ "rank": r, "world_rank": world, "device": dev, "stage": stage, "layers": range })
                })
                .collect();
            out.insert(
                "parallel".into(),
                json!({
                    "tensor_parallel": cfg.tp,
                    "pipeline_parallel": cfg.pp,
                    "expert_parallel": cfg.expert_parallel,
                    "world_size": cfg.world_size(),
                    "nnodes": cfg.rendezvous.nnodes,
                    "node_rank": cfg.rendezvous.node_rank,
                    "local_ranks": ranks,
                }),
            );
        }
        None => {
            out.insert("parallel".into(), Value::Null);
        }
    }
    out.insert("tracer".into(), state.tracer.stats());
    // Text-free per-sequence rows (the monitor's Requests view): number, state, token counts,
    // age and rate. No prompt or answer text ever leaves the worker through here.
    let rows = m.slot_rows.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let row_json: Vec<Value> = rows
        .iter()
        .map(|r| {
            json!({
                "slot": r.slot,
                "state": r.state,
                "prompt_tokens": r.prompt_tokens,
                "generated_tokens": r.generated_tokens,
                "age_s": r.age_s,
                "tokens_per_s": r.tokens_per_s,
            })
        })
        .collect();
    out.insert("running_slots".into(), json!(row_json));
    // What the Model view shows: where the layers run, the weight format the file name
    // carries, and the KV cache size with its current use.
    let placement = crate::placement::report().to_json();
    let (kv_used_blocks, kv_total_blocks) = obs.kv_blocks();
    out.insert(
        "placement".into(),
        json!({
            "mode": placement.get("mode").cloned().unwrap_or(Value::Null),
            "device": placement.get("device").cloned().unwrap_or(Value::Null),
            "backend": placement.get("backend").cloned().unwrap_or(Value::Null),
            "layers_total": layers_total_value(&placement),
            "layers_on_card": placement.get("layers_on_device").cloned().unwrap_or(Value::Null),
            "layers_on_cpu": placement.get("layers_on_cpu").cloned().unwrap_or(Value::Null),
            "layers_feed_forward_on_cpu": placement.get("layers_feed_forward_on_cpu").cloned().unwrap_or(Value::Null),
            "layers_mixer_on_cpu": placement.get("layers_mixer_on_cpu").cloned().unwrap_or(Value::Null),
            "whole_model_on_cpu": placement.get("whole_model_on_cpu").cloned().unwrap_or(Value::Null),
            "summary": placement.get("summary").cloned().unwrap_or(Value::Null),
            "weight_format": if state.facts.quantization.is_empty() { crate::hub::quant_of_filename(&state.model_name) } else { Some(state.facts.quantization.clone()) },
            "kv_cache_used_blocks": kv_used_blocks,
            "kv_cache_total_blocks": kv_total_blocks,
        }),
    );
    out
}

/// `GET /admin/diagnostics`: the finished diagnostics bundle text, built by the one builder
/// in `diagnostics` (the desktop app shows and saves exactly this). Admin-gated like the
/// other `/admin/*` routes; a local client reaches it through the local-browser rule.
async fn admin_diagnostics(State(state): State<Arc<AppState>>) -> Response {
    let admin = serde_json::json!({
        "model": state.model_name,
        "max_context": state.max_context,
        "max_sequences": state.max_sequences,
        "ready": state.ready.load(Ordering::Relaxed),
    });
    let log_lines = crate::server::logging::recent_lines(200);
    // the doctor lines read files and ask the devices
    let Ok(text) = tokio::task::spawn_blocking(move || crate::diagnostics::bundle_from_server(log_lines, &admin)).await else {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, "the diagnostics could not be collected");
    };
    ([(axum::http::header::CONTENT_TYPE, "text/plain; charset=utf-8")], text).into_response()
}

/// The placement's layer total: the four place counts summed, or null when the placement
/// reported none of them (a CPU-only load notes no layers, and a 0 would lie).
fn layers_total_value(placement: &Value) -> Value {
    let keys = ["layers_on_device", "layers_on_cpu", "layers_feed_forward_on_cpu", "layers_mixer_on_cpu"];
    if keys.iter().all(|k| placement.get(k).is_none()) {
        return Value::Null;
    }
    json!(keys.iter().filter_map(|k| placement.get(k).and_then(Value::as_u64)).sum::<u64>())
}

/// `GET /v1/telemetry` (schema v1): one hardware sample plus the engine numbers. The sampler
/// thread does the hardware reads. This handler waits at most two seconds for a fresh sample
/// (running on the sampler thread or taken here when no pass is in flight); a slower driver
/// answers with empty sensors and the reason instead of blocking the request without a limit.
async fn telemetry_snapshot(State(state): State<Arc<AppState>>) -> Response {
    let sampler = state.telemetry_sampler.clone();
    let engine = telemetry_engine_json(&state);
    let s2 = sampler.clone();
    let fresh = tokio::task::spawn_blocking(move || { let s3 = s2.clone(); s2.fresh_or_wait(Duration::from_secs(2), move || s3.take_sample()) }).await;
    let (sample, age) = match fresh {
        Ok(Some(v)) => v,
        _ => (crate::live_telemetry::empty_sample("the telemetry sample did not finish within 2 s (a driver call may be slow)"), Duration::ZERO),
    };
    Json(crate::live_telemetry::snapshot_json(&sample, age, &engine)).into_response()
}

/// `GET /admin/telemetry`: whether the OTLP exporter is on and how many spans left the process.
async fn admin_telemetry(State(state): State<Arc<AppState>>) -> Response {
    Json(state.tracer.stats()).into_response()
}


/// The elastic status JSON of `GET`/`POST /v1/vram` (docs/vram-elastic.md).
fn vram_json(status: &crate::rust_decoder::ElasticStatus) -> Value {
    json!({
        "status": "ok",
        "elastic": status.elastic,
        "backend": status.backend,
        "device": status.device,
        "reserve_mib": status.reserve_mib,
        "expert_slots": status.slots_live,
        "expert_slots_total": status.slots_total,
        "expert_cache_mib": status.mapped_bytes >> 20,
        "expert_cache_total_mib": status.total_bytes >> 20,
        "resizes": status.resizes,
        "bytes_freed": status.bytes_freed,
        "bytes_reallocated": status.bytes_reallocated,
    })
}

/// `GET /v1/vram`: the elastic state of the loaded model (what is mapped, what the
/// last call gave back). A model without a slot pool answers 400 with the reason.
async fn vram_status(State(state): State<Arc<AppState>>) -> Response {
    match elastic_via_worker(&state).await {
        Ok(status) => Json(vram_json(&status)).into_response(),
        Err((code, message)) => (StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST), Json(json!({"error": {"message": message, "type": "invalid_request_error"}}))).into_response(),
    }
}

/// Ask the worker thread for the elastic status (the pool lives there; a status
/// read from the HTTP thread would race a resize). Its own command
/// (`VramStatus`), never a resize in disguise.
async fn elastic_via_worker(state: &AppState) -> Result<crate::rust_decoder::ElasticStatus, (u16, String)> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    state
        .worker
        .send(WorkerCommand::VramStatus { output: tx })
        .map_err(|_| (503u16, "the model worker is gone".to_string()))?;
    match rx.await {
        Ok(Ok(status)) => Ok(status),
        Ok(Err(refusal)) => Err(refusal),
        Err(_) => Err((503, "the model worker did not answer".to_string())),
    }
}

/// `POST /v1/vram` with `{"reserve_mib": N[, "device": D]}`: give device memory back
/// (grow the free figure to N MiB by releasing expert-pool segments) or take it again
/// (N = 0 grows back). Runs on the worker thread between steps, so the answer never
/// changes; a call while one runs answers 409. The `device` field, when present, is
/// the ordinal inside the model's backend (the number shown to the user as
/// `cuda:N`), and must equal this server's device (this server serves one device;
/// anything else is refused with its value named). The free figure the resize sizes
/// itself from is asked from the model's backend on the worker thread at the moment
/// of the resize, never from the device inventory here.
async fn vram_resize(State(state): State<Arc<AppState>>, Json(body): Json<Value>) -> Response {
    let reserve = body.get("reserve_mib").and_then(Value::as_u64);
    let Some(reserve_mib) = reserve else {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "reserve_mib must be a whole number of MiB (0 or more)", "type": "invalid_request_error"}}))).into_response();
    };
    if reserve_mib == u64::MAX {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "reserve_mib is out of range (the status question is GET /v1/vram, not a huge reserve)", "type": "invalid_request_error"}}))).into_response();
    }
    if let Some(device) = body.get("device") {
        let Some(device) = device.as_u64() else {
            return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": "device must be a whole device ordinal (the number after the backend colon, as in cuda:N)", "type": "invalid_request_error"}}))).into_response();
        };
        if device as usize != state.device_index {
            return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": format!("device {device} is not this server's device ({})", state.device_index), "type": "invalid_request_error"}}))).into_response();
        }
    }
    // One resize at a time (the worker loop is single-threaded, so this lock only
    // keeps a second HTTP call from queueing a second resize behind the first).
    {
        let mut running = state.vram_resizing.lock().unwrap_or_else(|e| e.into_inner());
        if *running {
            return (StatusCode::CONFLICT, Json(json!({"error": {"message": "a VRAM resize is already running", "type": "model_busy"}}))).into_response();
        }
        *running = true;
    }
    let target_free_bytes = reserve_mib.saturating_mul(1 << 20);
    let (tx, rx) = tokio::sync::oneshot::channel();
    let sent = state.worker.send(WorkerCommand::VramResize { target_free_bytes, reserve_mib, output: tx });
    if sent.is_err() {
        *state.vram_resizing.lock().unwrap_or_else(|e| e.into_inner()) = false;
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": {"message": "the model worker is gone", "type": "server_error"}}))).into_response();
    }
    let answer = rx.await;
    *state.vram_resizing.lock().unwrap_or_else(|e| e.into_inner()) = false;
    match answer {
        Ok(Ok(outcome)) => {
            *state.vram_reserve_mib.lock().unwrap_or_else(|e| e.into_inner()) = reserve_mib;
            let mut body = vram_json(&outcome.status);
            body["delta_bytes"] = json!(outcome.delta_bytes);
            body["slots_affected"] = json!(outcome.slots_affected);
            if let Some(note) = &outcome.note {
                body["note"] = json!(note);
            }
            Json(body).into_response()
        }
        Ok(Err((code, message))) => (StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST), Json(json!({"error": {"message": message, "type": "invalid_request_error"}}))).into_response(),
        Err(_) => (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": {"message": "the model worker did not answer", "type": "server_error"}}))).into_response(),
    }
}

/// `POST /admin/drain`: no new requests, running ones finish (for a rolling restart).
async fn admin_drain(State(state): State<Arc<AppState>>) -> Response {
    state.draining.store(true, Ordering::Relaxed);
    tracing::info!("draining: no new requests are accepted, running work continues");
    Json(json!({"draining": true})).into_response()
}

/// `DELETE /admin/drain`: accept work again.
async fn admin_undrain(State(state): State<Arc<AppState>>) -> Response {
    state.draining.store(false, Ordering::Relaxed);
    tracing::info!("draining cancelled");
    Json(json!({"draining": false})).into_response()
}

/// `POST /admin/exit`: stop the server (after this reply). For the engine-management MCP
/// tool's confirmed `fllm_stop`; the route is admin-only like the other `/admin/*` routes.
/// It fires the same shutdown signal as SIGTERM, so requests in flight finish within
/// `--shutdown-grace` and the caches are flushed before the process ends.
async fn admin_exit(State(state): State<Arc<AppState>>) -> Response {
    tracing::info!("exit requested over /admin/exit");
    // notify_one stores a permit: the shutdown fires even if its waiter has not polled yet
    state.exit_signal.notify_one();
    Json(json!({"status": "exiting"})).into_response()
}

/// `GET /admin/cache`: what the output cache holds and how often it was used.
async fn admin_cache(State(state): State<Arc<AppState>>) -> Response {
    Json(state.cache.stats()).into_response()
}

/// `DELETE /admin/cache`: drops every cached answer (after a model change, or when memory is needed).
async fn admin_cache_clear(State(state): State<Arc<AppState>>) -> Response {
    let cleared = state.cache.clear();
    tracing::info!("output cache cleared ({cleared} answers)");
    Json(json!({"cleared": cleared})).into_response()
}

async fn metrics(State(state): State<Arc<AppState>>) -> Response {
    use options::MetricsStyle;
    let style = state.http.options.metrics_style;
    let mut body = String::new();
    if style != MetricsStyle::Vllm {
        body = format!(
        "# HELP fllm_requests_total Requests accepted by the Rust server\n# TYPE fllm_requests_total counter\nfllm_requests_total {}\n# HELP fllm_completion_tokens_total Tokens emitted by the Rust server\n# TYPE fllm_completion_tokens_total counter\nfllm_completion_tokens_total {}\n# HELP fllm_model_forward_calls_total Model forward calls\n# TYPE fllm_model_forward_calls_total counter\nfllm_model_forward_calls_total {}\n# HELP fllm_model_batch_rows_total Rows passed to the model\n# TYPE fllm_model_batch_rows_total counter\nfllm_model_batch_rows_total {}\n# HELP fllm_model_multirow_calls_total Model calls with multiple rows\n# TYPE fllm_model_multirow_calls_total counter\nfllm_model_multirow_calls_total {}\n# HELP fllm_model_batch_max_rows Largest model batch observed\n# TYPE fllm_model_batch_max_rows gauge\nfllm_model_batch_max_rows {}\n# HELP fllm_prefill_rows_total Prefill token rows submitted to the model\n# TYPE fllm_prefill_rows_total counter\nfllm_prefill_rows_total {}\n# HELP fllm_decode_rows_total Decode token rows submitted to the model\n# TYPE fllm_decode_rows_total counter\nfllm_decode_rows_total {}\n# HELP fllm_scheduler_seconds_total Time spent scheduling\n# TYPE fllm_scheduler_seconds_total counter\nfllm_scheduler_seconds_total {:.9}\n# HELP fllm_batch_build_seconds_total Time spent preparing model batches\n# TYPE fllm_batch_build_seconds_total counter\nfllm_batch_build_seconds_total {:.9}\n# HELP fllm_model_forward_seconds_total Time spent in model forward calls\n# TYPE fllm_model_forward_seconds_total counter\nfllm_model_forward_seconds_total {:.9}\n# HELP fllm_postprocess_seconds_total Time spent applying logits and updating sequences\n# TYPE fllm_postprocess_seconds_total counter\nfllm_postprocess_seconds_total {:.9}\n",
        state.metrics.requests.load(Ordering::Relaxed),
        state.metrics.generated_tokens.load(Ordering::Relaxed),
        state.metrics.forward_calls.load(Ordering::Relaxed),
        state.metrics.rows_total.load(Ordering::Relaxed),
        state.metrics.multi_row_calls.load(Ordering::Relaxed),
        state.metrics.max_rows.load(Ordering::Relaxed),
        state.metrics.prefill_rows.load(Ordering::Relaxed),
        state.metrics.decode_rows.load(Ordering::Relaxed),
        state.metrics.scheduler_ns.load(Ordering::Relaxed) as f64 / 1e9,
        state.metrics.batch_build_ns.load(Ordering::Relaxed) as f64 / 1e9,
        state.metrics.model_forward_ns.load(Ordering::Relaxed) as f64 / 1e9,
        state.metrics.postprocess_ns.load(Ordering::Relaxed) as f64 / 1e9,
        );
    // the output cache reports itself: hits, misses, evictions, bytes
    body.push_str(&state.cache.prometheus());
    body.push_str(&crate::placement::report().prometheus());
    body.push_str(&format!(
        "# HELP fllm_usage_records_dropped_total Usage records dropped because the writer queue was full\n# TYPE fllm_usage_records_dropped_total counter\nfllm_usage_records_dropped_total {}\n# HELP fllm_tenant_rejections_total Requests refused by a tenant limit (rate, concurrency, budget)\n# TYPE fllm_tenant_rejections_total counter\nfllm_tenant_rejections_total {}\n# HELP fllm_max_sequences Sequence slots this server may run at once\n# TYPE fllm_max_sequences gauge\nfllm_max_sequences {}\n",
        usage::shared().map_or(0, |log| log.dropped()),
        state.http.security.rejected_total(),
        state.max_sequences,
    ));
    let (ahead_launched, ahead_used, ahead_discarded) = crate::rust_decoder::async_scheduling_stats();
    body.push_str(&format!(
        "# HELP fllm_async_steps_total Decode steps launched before the host had the previous one, and what became of them\n# TYPE fllm_async_steps_total counter\nfllm_async_steps_total{{result=\"launched\"}} {ahead_launched}\nfllm_async_steps_total{{result=\"used\"}} {ahead_used}\nfllm_async_steps_total{{result=\"discarded\"}} {ahead_discarded}\n"
    ));
    let (leaders, followers) = state.coalesce.counters();
    body.push_str(&format!(
        "# HELP fllm_draining Whether the server refuses new work (1) or not (0)\n# TYPE fllm_draining gauge\nfllm_draining {}\n\
         # HELP fllm_coalescing_leaders_total Requests that computed an answer others waited for\n# TYPE fllm_coalescing_leaders_total counter\nfllm_coalescing_leaders_total {}\n\
         # HELP fllm_coalesced_requests_total Requests that waited for another request's answer\n# TYPE fllm_coalesced_requests_total counter\nfllm_coalesced_requests_total {}\n\
         # HELP fllm_otel_spans_sent_total Spans exported over OTLP\n# TYPE fllm_otel_spans_sent_total counter\nfllm_otel_spans_sent_total {}\n",
        u8::from(state.draining.load(Ordering::Relaxed)),
        leaders,
        followers,
        state.tracer.sent(),
    ));
        body.push_str(&format!("# TYPE fllm_draft_proposed_tokens_total counter\nfllm_draft_proposed_tokens_total {}\n# TYPE fllm_draft_accepted_tokens_total counter\nfllm_draft_accepted_tokens_total {}\n",state.metrics.draft_proposed.load(Ordering::Relaxed),state.metrics.draft_accepted.load(Ordering::Relaxed)));
        body.push_str(&state.metrics.observability.render());
        body.push_str(&format!(
            "# HELP fllm_threads CPU worker counts the model runs with (calibration reads its defaults here)\n# TYPE fllm_threads gauge\nfllm_threads {}\n# TYPE fllm_prefill_threads gauge\nfllm_prefill_threads {}\n# TYPE fllm_num_speculative_tokens gauge\nfllm_num_speculative_tokens {}\n# TYPE fllm_speculative_method gauge\nfllm_speculative_method{{method=\"{}\"}} {}\n# TYPE fllm_on_device gauge\nfllm_on_device {}\n",
            state.threads,
            state.prefill_threads,
            state.num_speculative_tokens,
            state.speculative_method,
            u8::from(state.speculative_method != "off"),
            u8::from(state.on_device),
        ));
        if let Some(side) = state.asr_state.as_ref() {
            body.push_str(&format!(
                "# HELP fllm_asr_engine_loaded Whether an --asr-model sidecar engine is loaded (1) or not (0)\n# TYPE fllm_asr_engine_loaded gauge\nfllm_asr_engine_loaded 1\n# HELP fllm_asr_model_bytes Size of the ASR sidecar model file in bytes\n# TYPE fllm_asr_model_bytes gauge\nfllm_asr_model_bytes {}\n",
                side.facts.size_bytes
            ));
            // A name may appear only once per page, so the second engine has its own.
            body.push_str(&side.metrics.observability.render().replace("fllm_", "fllm_asr_"));
        }
        body.push_str(&state.realtime_state.prometheus());
        body.push_str(&server_health_metrics(&state));
    }
    if style != MetricsStyle::Fllm {
        body.push_str(&state.metrics.observability.render_vllm());
    }
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        body,
    )
        .into_response()
}

impl AppState {
    /// The engine that transcribes: the `--asr-model` sidecar when loaded,
    /// else this state when the main model carries an audio tower.
    pub(in crate::server) fn asr_engine_state(self: &Arc<AppState>) -> Option<Arc<AppState>> {
        if self.asr_state.is_some() {
            return self.asr_state.clone();
        }
        if self.asr.is_some() {
            return Some(self.clone());
        }
        None
    }

    /// `Some(503)` while the server is draining.
    fn draining_response(&self) -> Option<Response> {
        if !self.draining.load(Ordering::Relaxed) {
            return None;
        }
        let mut response = api_error(StatusCode::SERVICE_UNAVAILABLE, "the server is draining: it accepts no new requests");
        response.headers_mut().insert("retry-after", axum::http::HeaderValue::from_static("30"));
        Some(response)
    }

    /// Whether a request's `model` field names this server's model: the served name, an alias (`*` at the end of an
    /// alias matches any suffix), or nothing at all. HOOK(multi-model): the lookup in a model registry goes here.
    fn knows_model(&self, requested: &str) -> bool {
        let requested = requested.trim();
        let aliases = self.aliases.read().unwrap();
        requested.is_empty()
            || requested == self.model_name
            || aliases.iter().any(|alias| match alias.strip_suffix('*') {
                Some(prefix) => requested.starts_with(prefix),
                None => alias == requested,
            })
    }

    /// The `model` of an OpenAI/Anthropic-style request body. `Ok` carries the name to echo back.
    /// The tenant allow list is checked here, once, so every route that resolves a model is
    /// covered (a model the key may not use answers 403 with its name).
    #[allow(clippy::result_large_err)]
    fn resolve_model(&self, body: &Value) -> Result<String, Response> {
        match body.get("model") {
            None | Some(Value::Null) => Ok(self.tenant_gate(&self.model_name)?),
            Some(Value::String(name)) if name.trim().is_empty() => Ok(self.tenant_gate(&self.model_name)?),
            Some(Value::String(name)) if self.knows_model(name) => Ok(self.tenant_gate(name)?),
            Some(Value::String(name)) => Err(model_not_found(name)),
            Some(_) => Err(api_error_with(StatusCode::BAD_REQUEST, "model must be a string", None, Some("model"))),
        }
    }

    #[allow(clippy::result_large_err)]
    fn tenant_gate(&self, name: &str) -> Result<String, Response> {
        if security::Security::model_allowed(name) {
            Ok(name.to_owned())
        } else {
            let label = security::Security::caller_label();
            // the verdict is constructed here (the gate the engine enforces) and rendered
            // by the same helper the HTTP layer uses for a refused key
            match (security::Verdict::ModelForbidden { label: label.clone(), model: name.to_owned() }) {
                security::Verdict::ModelForbidden { .. } => Err(api_error_with(
                    StatusCode::FORBIDDEN,
                    &format!("the API key '{label}' may not use the model '{name}'"),
                    Some("model_forbidden"),
                    Some("model"),
                )),
                _ => unreachable!("the verdict was just built as ModelForbidden"),
            }
        }
    }
}

/// OpenAI's reply for an unknown model.
fn model_not_found(name: &str) -> Response {
    api_error_with(
        StatusCode::NOT_FOUND,
        &format!("The model `{name}` does not exist or you do not have access to it."),
        Some("model_not_found"),
        Some("model"),
    )
}

async fn models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if headers.contains_key("anthropic-version") {
        return api::anthropic::models(&state);
    }
    let created = unix_now();
    // Capabilities are a property of the model, not of the moment: the start's tower
    // snapshot answers while the tower is idle-unloaded (a picture reloads it, so the
    // model still sees). The loaded weak is only a cross-check for a fresh load.
    let (vision, video, audio) = state.vision_markers;
    let mut modalities = vec!["text"];
    modalities.extend(vision.then_some("image"));
    modalities.extend(video.then_some("video"));
    modalities.extend(audio.then_some("audio"));
    let speech = api::studio::speech_status(&state);
    let aliases = state.aliases.read().unwrap();
    let mut data: Vec<Value> = std::iter::once(&state.model_name)
        .chain(aliases.iter().filter(|alias| !alias.ends_with('*')))
        .map(|id| {
            json!({"id":id,"object":"model","created":created,"owned_by":"fllm","root":state.model_name,
                   "parent":null,"max_model_len":state.max_context,
                   "limits":{"max_batched_tokens":state.max_batched_tokens,"threads":state.threads,"prefill_threads":state.prefill_threads,"num_speculative_tokens":state.num_speculative_tokens,"speculative_method":state.speculative_method,"on_device":state.on_device},
                   "capabilities":{"vision":vision,"video":video,"audio":audio,"thinking":state.thinking.to_json()},"modalities":modalities,"speech":speech})
        })
        .collect();
    // The `--asr-model` sidecar is listed under its own id with audio
    // input; it answers transcription (and realtime speech input), not chat.
    if let Some(side) = state.asr_state.as_ref() {
        data.push(json!({"id":side.model_name,"object":"model","created":created,"owned_by":"fllm","root":side.model_name,
               "parent":null,"max_model_len":side.max_context,
               "capabilities":{"vision":false,"video":false,"audio":true,"thinking":side.thinking.to_json()},"modalities":["text","audio"]}));
    }
    Json(json!({"object":"list","data":data})).into_response()
}

async fn ollama_tags(State(state): State<Arc<AppState>>) -> Json<Value> {
    let aliases = state.aliases.read().unwrap();
    let base = api::ollama_extra::model_entry(&state);
    let mut models = vec![base.clone()];
    for alias in aliases.iter().filter(|a| !a.ends_with('*')) {
        let mut entry = base.clone();
        entry["name"] = json!(alias);
        entry["model"] = json!(alias);
        models.push(entry);
    }
    Json(json!({"models": models}))
}

async fn ollama_version() -> Json<Value> {
    Json(json!({"version":"0.4.1-rust", "fllm_version": env!("CARGO_PKG_VERSION"), "build": crate::version::long_version()}))
}


/// A decision-only model answers questions, it does not generate text.
fn decision_only_refusal(state: &AppState) -> Option<Response> {
    match &state.decision {
        Some(Ok(model)) if !model.can_generate_text() => Some(api_error(
            StatusCode::NOT_IMPLEMENTED,
            "this model is a decision model without text generation, use POST /v1/systemone",
        )),
        _ => None,
    }
}

async fn completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(response) = state.resolve_model(&body) {
        return response;
    }
    if let Some(response) = decision_only_refusal(&state) {
        return response;
    }
    let prompt_val = match body.get("prompt") {
        Some(v) => v,
        None => return api_error(StatusCode::BAD_REQUEST, "prompt is required"),
    };
    let prompt_ids = match prompt_val {
        Value::String(s) => match state.tokenizer.encode(s) {
            Ok(ids) => ids.into_iter().map(i64::from).collect::<Vec<_>>(),
            Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
        },
        Value::Array(arr) => {
            let mut ids = Vec::with_capacity(arr.len());
            for item in arr {
                match item.as_i64() {
                    Some(id) => ids.push(id),
                    None => {
                        return api_error(
                            StatusCode::BAD_REQUEST,
                            "prompt array elements must be integer token IDs",
                        )
                    }
                }
            }
            if ids.is_empty() {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "prompt token array cannot be empty",
                );
            }
            ids
        }
        _ => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "prompt must be a string or array of integer token IDs",
            )
        }
    };
    openai_generate(state, headers, body, prompt_ids, false, None, ImageOverrides::default(), 0).await
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(response) = state.resolve_model(&body) {
        return response;
    }
    if let Some(response) = decision_only_refusal(&state) {
        return response;
    }
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "messages must be a non-empty array",
        );
    };
    if messages.is_empty() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "messages must be a non-empty array",
        );
    }
    // The model has a tower (loaded, or idle-unloaded): a picture takes the media path
    // and reloads the tower there. Without a tower the request stays on the text path.
    if state.vision_source.is_some() && media::request_has_media(messages) {
        let (prompt, ids, images) = match media::prepare_media_chat(&state, messages).await {
            Ok(p) => p,
            Err(e) => return api_error(StatusCode::BAD_REQUEST, &e),
        };
        let vision_tools = match tool_spec_for(&state, &body) {
            Ok(spec) => spec,
            Err(e) => return api_error(StatusCode::BAD_REQUEST, &e),
        };
        let reasoning = ReasoningSpec::for_request(&state, &prompt, &vision_tools);
        return openai_generate(state, headers, body, ids, true, Some(reasoning), images, 0).await;
    }
    // Fast path for a router that already tokenized at an engine of this fleet
    // (`x-fllm-prompt-token-ids`): the ids are exactly what the render route produced
    // (chat template included), so neither the template nor the tokenizer runs again.
    // Only trusted when this engine's own render of THIS body decodes to the same
    // text (the template check), so a foreign or stale prefix falls back to the
    // normal render+encode path and never becomes a wrong prompt.
    if body.get("messages").is_some() && !state.stateful {
        if let Some(ids) = prompt_ids_from_header(&headers) {
            let kwargs = body.get("chat_template_kwargs").and_then(Value::as_object).cloned();
            if let Ok(prompt) = render_messages(&state, Value::Array(messages.clone()), body.get("tools").cloned(), kwargs) {
                let ids_u32: Option<Vec<u32>> = ids.iter().map(|id| u32::try_from(*id).ok()).collect();
                if ids_u32.as_deref().is_some_and(|u32_ids| state.tokenizer.decode(u32_ids, true).is_ok_and(|text| text == prompt)) {
                    let tool_spec = match tool_spec_for(&state, &body) {
                        Ok(s) => s,
                        Err(e) => return api_error(StatusCode::BAD_REQUEST, &e),
                    };
                    let reasoning = ReasoningSpec::for_request(&state, &prompt, &tool_spec);
                    return openai_generate_pp(state, headers, body, ids, true, Some(reasoning), ImageOverrides::default(), 0, 0).await;
                }
            }
        }
    }
    let tools = body.get("tools");
    if tools.is_some_and(|v| !v.is_array()) {
        return api_error(StatusCode::BAD_REQUEST, "tools must be an array");
    }
    let tool_spec = match tool_spec_for(&state, &body) {
        Ok(s) => s,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, &e),
    };
    let kwargs = body.get("chat_template_kwargs");
    if kwargs.is_some_and(|v| !v.is_object()) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "chat_template_kwargs must be an object",
        );
    }
    let mut template_kwargs = kwargs
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if tool_spec.forced_schema.is_some()
        || tool_spec.has_native_grammar()
        || body
            .get("response_format")
            .is_some_and(|f| f["type"] != "text")
    {
        template_kwargs.insert("enable_thinking".into(), json!(false));
    }
    if let Some(effort) = body.get("reasoning_effort") {
        if !effort.is_string() {
            return api_error(StatusCode::BAD_REQUEST, "reasoning_effort must be a string");
        }
        template_kwargs.insert("reasoning_effort".into(), effort.clone());
    }
    // thinking budget: `thinking_budget` tokens, or on a model with a thinking switch the budget of a reasoning_effort level
    let thinking_budget = match crate::thinking::request_budget(
        body.get("thinking_budget"),
        body.get("reasoning_effort").and_then(Value::as_str),
        state.thinking.control,
    ) {
        Ok(budget) => budget,
        Err(error) => return api_error_with(StatusCode::BAD_REQUEST, &error, None, Some("thinking_budget")),
    };
    if thinking_budget.is_some() && body.get("thinking_budget").is_some_and(|v| !v.is_null()) && body.get("n").and_then(Value::as_u64).unwrap_or(1) > 1 {
        return api_error_with(StatusCode::BAD_REQUEST, "thinking_budget cannot be combined with n > 1", None, Some("thinking_budget"));
    }
    if state.thinking.control == crate::thinking::Control::Toggle && !state.thinking.variable.is_empty() {
        // asking for an effort or a budget switches thinking on, "none" off, unless the request set the switch itself
        let asked = thinking_budget.is_some() || body.get("reasoning_effort").is_some();
        if asked && !template_kwargs.contains_key(state.thinking.variable) {
            let off = body.get("reasoning_effort").and_then(Value::as_str).is_some_and(crate::thinking::effort_is_off);
            template_kwargs.insert(state.thinking.variable.into(), json!(!off));
        }
    }
    let head_tools = if tool_spec.disabled { None } else { tools.cloned() };
    let head_kwargs = template_kwargs.clone();
    let mut prompt = match render_messages(
        &state,
        Value::Array(messages.clone()),
        head_tools.clone(),
        Some(template_kwargs),
    ) {
        Ok(prompt) => prompt,
        Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
    };
    let mut reasoning = ReasoningSpec::for_request(&state, &prompt, &tool_spec);
    // A constrained reply (forced tool call, response_format) starts with the first generated token. A template that opens
    // the reasoning block itself (Qwen3-Thinking-2507, DeepSeek-R1) cannot be switched off with `enable_thinking`, so the
    // constrained text would land inside the block and be taken for reasoning: the block is closed empty instead.
    if (tool_spec.forced_schema.is_some() || body.get("response_format").is_some_and(|f| f["type"] != "text"))
        && close_open_reasoning(&mut prompt, &reasoning)
    {
        reasoning = ReasoningSpec::for_request(&state, &prompt, &tool_spec);
    }
    let prompt_ids = match state.tokenizer.encode(&prompt) {
        Ok(ids) => ids.into_iter().map(i64::from).collect::<Vec<_>>(),
        Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
    };
    reasoning.budget = thinking_budget;
    let (share_prefix, boundary_prefix) = if state.stateful {
        (
            shared_head_tokens(&state, messages, head_tools.clone(), head_kwargs.clone(), &prompt_ids),
            last_boundary_tokens(&state, messages, head_tools.clone(), head_kwargs.clone(), &prompt_ids),
        )
    } else {
        (0, 0)
    };
    openai_generate_pp(
        state,
        headers,
        body,
        prompt_ids,
        true,
        Some(reasoning),
        ImageOverrides::default(),
        share_prefix,
        boundary_prefix,
    )
    .await
}


/// Token offset of the last block boundary before the last user message of a chat: everything before the content of that message is
/// rendered again with a marker in its place, and what stands before the marker is tokenized. A model with recurrent layers keeps a
/// state checkpoint at the last full block before that point (see `SamplingParams::boundary_prefix_tokens`), so that editing the last
/// message of a long chat resumes there instead of at the shared start. The answer is that many tokens when they are the first tokens
/// of the real prompt, else 0. A hint only; it never changes a result.
fn last_boundary_tokens(
    state: &AppState,
    messages: &[Value],
    tools: Option<Value>,
    kwargs: Map<String, Value>,
    prompt_ids: &[i64],
) -> usize {
    const MARKER: &str = "\u{1}fllm-boundary-marker\u{1}";
    let Some(last_user) = messages.iter().rposition(|m| m.get("role").and_then(Value::as_str) == Some("user")) else { return 0 };
    let mut probe = messages.to_vec();
    probe[last_user]["content"] = Value::String(MARKER.to_owned());
    probe.truncate(last_user + 1);
    let Ok(rendered) = render_messages(state, Value::Array(probe), tools, Some(kwargs)) else { return 0 };
    let Some(at) = rendered.find(MARKER) else { return 0 };
    let Ok(head) = state.tokenizer.encode(&rendered[..at]) else { return 0 };
    let head: Vec<i64> = head.into_iter().map(i64::from).collect();
    if !head.is_empty() && prompt_ids.starts_with(&head) { head.len() } else { 0 }
}

/// How many tokens at the start of a chat prompt every conversation of this kind shares: everything the template writes before the content of
/// the first user message (the system prompt, the tool schemas, the opening of the user turn). The content of that message is replaced by a
/// marker, the prompt is rendered again, and what stands before the marker is tokenized; the answer is that many tokens when they are the
/// first tokens of the real prompt, else 0. A model with recurrent layers keeps a state checkpoint there, so that a new conversation does
/// not read its system prompt again (see `SamplingParams::share_prefix_tokens`); it is a hint and never changes a result.
fn shared_head_tokens(
    state: &AppState,
    messages: &[Value],
    tools: Option<Value>,
    kwargs: Map<String, Value>,
    prompt_ids: &[i64],
) -> usize {
    const MARKER: &str = "\u{1}fllm-head-marker\u{1}";
    let Some(first_user) = messages.iter().position(|m| m.get("role").and_then(Value::as_str) == Some("user")) else { return 0 };
    let mut probe = messages.to_vec();
    probe[first_user]["content"] = Value::String(MARKER.to_owned());
    probe.truncate(first_user + 1);
    let Ok(rendered) = render_messages(state, Value::Array(probe), tools, Some(kwargs)) else { return 0 };
    let Some(at) = rendered.find(MARKER) else { return 0 };
    let Ok(head) = state.tokenizer.encode(&rendered[..at]) else { return 0 };
    let head: Vec<i64> = head.into_iter().map(i64::from).collect();
    if !head.is_empty() && prompt_ids.starts_with(&head) { head.len() } else { 0 }
}

async fn image_embeddings(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(url) = body.get("image_url").and_then(Value::as_str) else {
        return api_error(
            StatusCode::BAD_REQUEST,
            "image_url must contain a PNG/JPEG data URL",
        );
    };
    match media::encode_single_image(&state, url).await {
        Ok(rows) => Json(json!({"model":state.model_name,"engine":"fllm-rust","tokens":rows.len(),"dimensions":state.hidden_size,"data":rows})).into_response(),
        Err(e) => api_error(StatusCode::BAD_REQUEST, &e),
    }
}

type ImageOverrides = crate::vision::pipeline::MediaInputs;
fn input_tokens(state: &AppState, input: &Value) -> Result<Vec<i64>, String> {
    match input {
        Value::String(s) if !s.is_empty() => state
            .tokenizer
            .encode(s)
            .map(|v| v.into_iter().map(i64::from).collect()),
        Value::Array(items) if !items.is_empty() => items
            .iter()
            .map(|v| {
                v.as_i64()
                    .filter(|n| *n >= 0 && (*n as usize) < state.tokenizer.vocab_size())
                    .ok_or_else(|| {
                        "token IDs must be integers within the model vocabulary".to_string()
                    })
            })
            .collect(),
        _ => Err("input must be a non-empty string or token ID array".into()),
    }
}

async fn embeddings(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    if let Err(response) = state.resolve_model(&body) {
        return response;
    }
    let encoding = body
        .get("encoding_format")
        .and_then(Value::as_str)
        .unwrap_or("float");
    if !matches!(encoding, "float" | "base64") {
        return api_error(
            StatusCode::BAD_REQUEST,
            "encoding_format must be float or base64",
        );
    }
    if body
        .get("dimensions")
        .is_some_and(|d| d.as_u64() != Some(state.hidden_size as u64))
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "dimensions must equal the loaded model hidden size",
        );
    }
    let input = body
        .get("input")
        .or_else(|| body.get("prompt"))
        .unwrap_or(&Value::Null);
    let inputs = match input {
        Value::Array(items) if items.first().is_some_and(|v| v.is_string() || v.is_array()) => {
            items.clone()
        }
        _ => vec![input.clone()],
    };
    if inputs.is_empty() || inputs.len() > 32 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "embedding batch must contain 1 to 32 inputs",
        );
    }
    // Ollama (`truncate`, default true) cuts inputs that are too long; OpenAI and vLLM reject them
    let truncate = body.get("truncate").and_then(Value::as_bool).unwrap_or(false);
    let mut tokenized = Vec::new();
    for input in &inputs {
        match input_tokens(&state, input) {
            Ok(ids) if ids.len() <= state.max_context => tokenized.push(ids),
            Ok(mut ids) if truncate => {
                ids.truncate(state.max_context);
                tokenized.push(ids);
            }
            Ok(_) => {
                return api_error_with(
                    StatusCode::BAD_REQUEST,
                    "embedding input exceeds the model context; shorten it or send truncate:true (Ollama API)",
                    Some("context_length_exceeded"),
                    Some("input"),
                )
            }
            Err(e) => return api_error(StatusCode::BAD_REQUEST, &e),
        }
    }
    let pooling = body
        .get("pooling")
        .and_then(Value::as_str)
        .unwrap_or("mean");
    if !matches!(pooling, "mean" | "last") {
        return api_error(StatusCode::BAD_REQUEST, "pooling must be mean or last");
    }
    // a draining server takes no new work: the load balancer should send it to another one
    if let Some(refusal) = state.draining_response() {
        return refusal;
    }
    let _permit = match state.admission.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => return queue_full(&state),
    };
    if let Some(caller) = security::current_caller() {
        let total: usize = tokenized.iter().map(Vec::len).sum();
        caller.stats.prompt_tokens.fetch_add(total as u64, Ordering::Relaxed);
        if let Some(limiter) = &caller.limiter {
            limiter.charge_prompt_tokens(total);
        }
        state.metrics.observability.prompt_tokens(total);
    }
    let started = Instant::now();
    let mut data = Vec::new();
    let mut vectors = Vec::new();
    let mut count = 0;
    for (index, tokens) in tokenized.into_iter().enumerate() {
        count += tokens.len();
        let (tx, rx) = tokio::sync::oneshot::channel();
        state.metrics.observability.queue();
        if state
            .worker
            .send(WorkerCommand::Embed {
                tokens,
                pooling: pooling.into(),
                output: tx,
            })
            .is_err()
        {
            state.metrics.observability.dequeue();
            return api_error(StatusCode::SERVICE_UNAVAILABLE, "model worker unavailable");
        }
        let vector = match rx.await {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => return api_error(StatusCode::SERVICE_UNAVAILABLE, &e),
            Err(_) => {
                return api_error(StatusCode::SERVICE_UNAVAILABLE, "embedding worker stopped")
            }
        };
        let encoded = if encoding == "base64" {
            use base64::Engine;
            let bytes: Vec<u8> = vector
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            json!(base64::engine::general_purpose::STANDARD.encode(bytes))
        } else {
            json!(vector)
        };
        data.push(json!({"object":"embedding","index":index,"embedding":encoded}));
        vectors.push(vector);
    }
    // Both standard API surfaces use the same transformer execution and pooling.
    Json(json!({"object":"list","model":state.model_name,"data":data,"usage":{"prompt_tokens":count,"total_tokens":count},
                "embeddings":vectors,"embedding":vectors.first(),"prompt_eval_count":count,"total_duration":started.elapsed().as_nanos() as u64})).into_response()
}

#[derive(Debug)]
struct StopUpdate {
    delta: String,
    matched: bool,
}

struct StopFilter {
    stops: Vec<String>,
    emitted: String,
    ignore_before: usize,
}

impl StopFilter {
    fn new(stops: Vec<String>) -> Self {
        Self {
            stops: stops.into_iter().filter(|stop| !stop.is_empty()).collect(),
            emitted: String::new(),
            ignore_before: 0,
        }
    }

    fn update_with_minimum(&mut self, full_text: &str, final_chunk: bool, allow_stop: bool) -> StopUpdate {
        if allow_stop { return self.update(full_text, final_chunk); }
        self.ignore_before = full_text.trim_end_matches('\u{fffd}').len();
        let stops = std::mem::take(&mut self.stops);
        let result = self.update(full_text, final_chunk);
        self.stops = stops;
        result
    }
    fn update(&mut self, full_text: &str, final_chunk: bool) -> StopUpdate {
        // A byte-level token can end halfway through a UTF-8 code point. The
        // tokenizer temporarily decodes that suffix as U+FFFD; hold it until
        // the next token completes the bytes, or generation actually ends.
        let full_text = if final_chunk {
            full_text
        } else {
            full_text.trim_end_matches('\u{fffd}')
        };
        let matched_at = self
            .stops
            .iter()
            .filter_map(|stop| full_text.get(self.ignore_before..)?.find(stop).map(|at| at + self.ignore_before))
            .min();
        let visible_end = if let Some(index) = matched_at {
            index
        } else if final_chunk {
            full_text.len()
        } else {
            safe_stop_prefix_end(full_text, &self.stops)
        };
        let visible = &full_text[..visible_end];
        let delta = visible
            .strip_prefix(&self.emitted)
            .unwrap_or(visible)
            .to_owned();
        self.emitted = visible.to_owned();
        StopUpdate {
            delta,
            matched: matched_at.is_some(),
        }
    }

    fn text(&self) -> &str {
        &self.emitted
    }
}

fn request_constraint(
    state: &AppState,
    body: &Value,
) -> Result<Option<llguidance::Matcher>, String> {
    crate::structured::request_grammar(body)?
        .map(|grammar| crate::structured::matcher(&state.grammar_factory, grammar))
        .transpose()
}

fn request_sampling(
    state: &AppState,
    body: &Value,
    defaults: crate::sampling::SamplingParams,
) -> Result<crate::sampling::SamplingParams, String> {
    let mut merged = state.studio_config.read().unwrap().sampling.clone();
    merged.temperature = defaults.temperature;
    merged.top_p = defaults.top_p;
    merged.top_k = defaults.top_k;
    let mut params = crate::parameters::parse_sampling(body, merged, state.tokenizer.vocab_size())?;
    if let Some(words) = body.get("bad_words") {
        let words = words
            .as_array()
            .filter(|w| w.len() <= 64)
            .ok_or("bad_words must be an array of at most 64 strings")?;
        for word in words {
            let word = word.as_str().ok_or("bad_words must contain strings")?;
            // a word is blocked both at the start of a text and after a space, as the tokenizer splits them differently
            for variant in [word.to_owned(), format!(" {word}")] {
                if variant.trim().is_empty() {
                    continue;
                }
                let ids: Vec<i64> = state.tokenizer.encode_without_bos(&variant)?.into_iter().map(i64::from).collect();
                if !ids.is_empty() && !params.bad_word_ids.contains(&ids) {
                    params.bad_word_ids.push(ids);
                }
            }
        }
    }
    if params.dry_multiplier > 0.0 {
        let breakers = match body.get("dry_sequence_breakers") {
            None => vec!["\n", ":", "\"", "*"],
            Some(value) => value
                .as_array()
                .ok_or("dry_sequence_breakers must be an array of strings")?
                .iter()
                .map(|v| {
                    v.as_str()
                        .ok_or("dry_sequence_breakers must contain strings")
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        for breaker in breakers {
            if !breaker.is_empty() {
                params.dry_breakers.push(
                    state
                        .tokenizer
                        .encode_without_bos(breaker)?
                        .into_iter()
                        .map(i64::from)
                        .collect(),
                );
            }
        }
    }
    Ok(params)
}

fn parse_stop_strings(value: Option<&Value>) -> Result<Vec<String>, String> {
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(stop)) => Ok(if stop.is_empty() {
            Vec::new()
        } else {
            vec![stop.clone()]
        }),
        Some(Value::Array(values)) => {
            let mut stops = Vec::with_capacity(values.len());
            for value in values {
                let Some(stop) = value.as_str() else {
                    return Err("stop must be a string or an array of strings".into());
                };
                if !stop.is_empty() {
                    stops.push(stop.to_owned());
                }
            }
            Ok(stops)
        }
        _ => Err("stop must be a string or an array of strings".into()),
    }
}

fn safe_stop_prefix_end(text: &str, stops: &[String]) -> usize {
    let max_stop_chars = stops
        .iter()
        .map(|stop| stop.chars().count())
        .max()
        .unwrap_or(0);
    if max_stop_chars <= 1 || text.is_empty() {
        return text.len();
    }
    let offsets = text
        .char_indices()
        .map(|(offset, _)| offset)
        .chain(std::iter::once(text.len()))
        .collect::<Vec<_>>();
    let char_count = offsets.len() - 1;
    let max_suffix = (max_stop_chars - 1).min(char_count);
    for held_chars in (1..=max_suffix).rev() {
        let start = offsets[char_count - held_chars];
        let suffix = &text[start..];
        if stops.iter().any(|stop| stop.starts_with(suffix)) {
            return start;
        }
    }
    text.len()
}

/// Adds the tokenizer's chat-only end-of-turn tokens to a chat request's stop ids, unless the
/// request asked to ignore stops (`ignore_eos`): bench-serve/bench-agent/calibrate send it and
/// measure full-length answers, so the server's own added id must obey it too (user-named stop
/// ids still survive `ignore_eos`, see `sampling.rs`).
fn add_chat_eot_stops(
    sampling: &mut crate::sampling::SamplingParams,
    eot_ids: &[u32],
    ignore_eos: bool,
) {
    if ignore_eos {
        return;
    }
    for &id in eot_ids {
        let id = i64::from(id);
        if !sampling.stop_token_ids.contains(&id) {
            sampling.stop_token_ids.push(id);
        }
    }
}

fn openai_sampling_controls(
    body: &Value,
    chat: bool,
    vocab: usize,
    max_slots: usize,
    sampling: &mut crate::sampling::SamplingParams,
) -> Result<(), String> {
    let top = body
        .get("top_logprobs")
        .map(|v| {
            v.as_u64()
                .filter(|v| *v <= 20)
                .ok_or("top_logprobs must be an integer from 0 to 20")
        })
        .transpose()?;
    sampling.logprobs = if chat {
        match body.get("logprobs") {
            None | Some(Value::Null) | Some(Value::Bool(false)) if top.is_none() => None,
            Some(Value::Bool(true)) => Some(top.unwrap_or(0) as usize),
            _ => {
                return Err(
                    "chat logprobs must be boolean; top_logprobs requires logprobs:true".into(),
                )
            }
        }
    } else {
        match body.get("logprobs") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_u64()
                    .filter(|n| *n <= 5)
                    .ok_or("logprobs must be an integer from 0 to 5")? as usize,
            ),
        }
    };
    if let Some(v) = body.get("id_slot").filter(|v| !v.is_null()) {
        // llama.cpp: -1/absent lets the server assign a slot; a slot number outside 0..max_slots is refused (400)
        // instead of growing the server with a slot nobody can address
        let hint = v.as_i64().ok_or("id_slot must be an integer")?;
        if hint >= 0 {
            let slot = hint as usize;
            if slot >= max_slots.max(1) {
                return Err(format!("id_slot {slot} is out of range: this server has {} slots (0..{})", max_slots.max(1), max_slots.max(1)));
            }
            sampling.slot_hint = Some(slot);
        } else if hint == -1 {
            sampling.slot_hint = None;
        } else {
            return Err(format!("id_slot {hint} is out of range: use -1 for a server-assigned slot or 0..{}", max_slots.max(1)));
        }
    }
    if let Some(v) = body.get("min_tokens") {
        sampling.min_tokens = usize::try_from(
            v.as_u64()
                .ok_or("min_tokens must be a non-negative integer")?,
        )
        .map_err(|_| "min_tokens is too large")?;
    }
    if let Some(v) = body.get("ignore_eos") {
        sampling.ignore_eos = v.as_bool().ok_or("ignore_eos must be boolean")?;
    }
    if let Some(v) = body.get("echo") {
        v.as_bool().ok_or("echo must be boolean")?;
    }
    if let Some(v) = body.get("stop_token_ids") {
        sampling.stop_token_ids = v
            .as_array()
            .filter(|v| v.len() <= 256)
            .ok_or("stop_token_ids must be an array with at most 256 IDs")?
            .iter()
            .map(|v| {
                v.as_u64()
                    .filter(|id| *id < vocab as u64)
                    .map(|id| id as i64)
                    .ok_or_else(|| "stop_token_ids contains an invalid vocabulary ID".to_string())
            })
            .collect::<Result<_, _>>()?;
    }
    if let Some(v) = body.get("stream_options") {
        if !v.is_object()
            || v.get("include_usage").is_some_and(|v| !v.is_boolean())
            || v.get("continuous_usage_stats").is_some_and(|v| !v.is_boolean())
        {
            return Err("stream_options must be an object with boolean include_usage and continuous_usage_stats".into());
        }
    }
    Ok(())
}

fn openai_usage(prompt: usize, completion: usize, cached: usize, reasoning: usize) -> Value {
    json!({"prompt_tokens":prompt,"completion_tokens":completion,"total_tokens":prompt+completion,
        "prompt_tokens_details":{"cached_tokens":cached.min(prompt)},
        "completion_tokens_details":{"reasoning_tokens":reasoning.min(completion)}})
}

// llguidance prefixes control-token vocabulary entries with an internal 0xff.
// That marker is not a byte produced by the model's textual token representation.
fn probability_token_bytes(trie: &llguidance::toktrie::TokTrie, id: u32) -> &[u8] {
    let bytes = trie.token(id);
    if trie.is_special_token(id) {
        bytes.get(1..).unwrap_or_default()
    } else {
        bytes
    }
}

fn count_reasoning_tokens(state: &AppState, ids: &[u32], reasoning: &str) -> usize {
    if reasoning.is_empty() {
        return 0;
    }
    // Match original generated bytes, rather than counting a second tokenization.
    let trie = state.grammar_factory.tok_env().tok_trie();
    let raw: Vec<u8> = ids
        .iter()
        .flat_map(|id| probability_token_bytes(trie, *id).iter().copied())
        .collect();
    let Some(start) = raw
        .windows(reasoning.len())
        .position(|w| w == reasoning.as_bytes())
    else {
        return 0;
    };
    let end = start + reasoning.len();
    let mut at = 0;
    ids.iter()
        .filter(|id| {
            let a = at;
            at += probability_token_bytes(trie, **id).len();
            a < end && at > start
        })
        .count()
}
fn empty_completion_logprobs() -> Value {
    json!({"tokens":[],"token_logprobs":[],"top_logprobs":[],"text_offset":[]})
}
#[derive(Default)]
struct VisibleLogprobs {
    raw: Vec<u8>,
    records: Vec<(usize, usize, Value, bool)>,
    /// Records of control tokens, which the decoder leaves out of the text (`<|endoftext|>` with `ignore_eos`).
    hidden: std::collections::HashSet<usize>,
}
impl VisibleLogprobs {
    fn push(&mut self, state: &AppState, event: &crate::runtime::TokenEvent) {
        let Some(lp) = &event.logprobs else {
            return;
        };
        let trie = state.grammar_factory.tok_env().tok_trie();
        let bytes = probability_token_bytes(trie, event.token_id as u32);
        let start = self.raw.len();
        self.raw.extend_from_slice(bytes);
        if state.tokenizer.is_hidden(event.token_id as u32) {
            self.hidden.insert(self.records.len());
        }
        let top: Vec<Value> = lp.top.iter().map(|&(id, logprob)| {
            let bytes = probability_token_bytes(trie, id);
            json!({"token":String::from_utf8_lossy(bytes),"logprob":logprob.max(-9999.0),"bytes":bytes})
        }).collect();
        self.records.push((start, self.raw.len(), json!({"token":String::from_utf8_lossy(bytes),"logprob":lp.logprob.max(-9999.0),"bytes":bytes,"top_logprobs":top}), false));
    }
    fn take(&mut self, visible: &str, chat: bool, echo_offset: usize) -> Value {
        let mut content = Vec::new();
        let mut offsets = Vec::new();
        if !visible.is_empty() {
            let find = |raw: &[u8]| raw.windows(visible.len()).rposition(|w| w == visible.as_bytes());
            let mut raw = std::borrow::Cow::Borrowed(&self.raw);
            let mut spans: Vec<(usize, usize)> = self.records.iter().map(|(a, b, ..)| (*a, *b)).collect();
            let mut found = find(&raw);
            if found.is_none() && !self.hidden.is_empty() {
                // A control token inside the answer has no text there: look again without its bytes, or every token would lose its value.
                let mut shown = Vec::with_capacity(self.raw.len());
                for (i, span) in spans.iter_mut().enumerate() {
                    let at = shown.len();
                    if !self.hidden.contains(&i) {
                        shown.extend_from_slice(&self.raw[span.0..span.1]);
                    }
                    *span = (at, shown.len());
                }
                found = find(&shown);
                raw = std::borrow::Cow::Owned(shown);
            }
            if let Some(start) = found {
                let end = start + visible.len();
                for ((a, b), (_, _, lp, sent)) in spans.iter().zip(&mut self.records) {
                    // The text drops the space of the first SentencePiece piece ("\u{2581}Once" is shown as "Once"); the token is still visible.
                    let from_start = *a >= start || (*b > start && raw[*a..start].iter().all(|c| *c == b' '));
                    if !*sent && from_start && *b <= end && b > a {
                        content.push(lp.clone());
                        let mut offset = a.saturating_sub(start);
                        while !visible.is_char_boundary(offset) {
                            offset = offset.saturating_sub(1);
                        }
                        offsets.push(echo_offset + visible[..offset].chars().count());
                        *sent = true;
                    }
                }
            }
        }
        if chat {
            return json!({"content":content,"refusal":null});
        }
        let tops: Vec<Value> = content
            .iter()
            .map(|v| {
                let mut map = Map::new();
                if let Some(top) = v["top_logprobs"].as_array() {
                    for t in top {
                        if let Some(token) = t["token"].as_str() {
                            map.insert(token.to_string(), t["logprob"].clone());
                        }
                    }
                }
                if let Some(token) = v["token"].as_str() {
                    map.insert(token.to_owned(), v["logprob"].clone());
                }
                Value::Object(map)
            })
            .collect();
        json!({"tokens":content.iter().map(|v| v["token"].clone()).collect::<Vec<_>>(),
            "token_logprobs":content.iter().map(|v| v["logprob"].clone()).collect::<Vec<_>>(),
            "top_logprobs":tops,"text_offset":offsets})
    }
}

struct OpenaiChoice {
    ids: Vec<u32>,
    probabilities: VisibleLogprobs,
    cached_tokens: usize,
    id_slot: Option<usize>,
    reasoning_tokens: usize,
    filter: StopFilter,
    sent_reasoning: usize,
    sent_content: usize,
    sent_tools: usize,
    done: bool,
    reason: &'static str,
    /// Cumulative log-probability of the generated tokens (ranks the candidates of best_of).
    score: f64,
}
impl OpenaiChoice {
    fn new(stops: &[String]) -> Self {
        Self {
            ids: Vec::new(),
            probabilities: VisibleLogprobs::default(),
            cached_tokens: 0,
            id_slot: None,
            reasoning_tokens: 0,
            filter: StopFilter::new(stops.to_vec()),
            sent_reasoning: 0,
            sent_content: 0,
            sent_tools: 0,
            done: false,
            reason: "stop",
            score: 0.0,
        }
    }
}

fn priority_from_headers(headers: &HeaderMap) -> Result<Option<i32>, String> {
    let Some(val) = headers.get("x-vllm-priority") else {
        return Ok(None);
    };
    let text = val
        .to_str()
        .map_err(|_| "X-Vllm-Priority header must be a valid integer".to_owned())?
        .trim();
    let n: i64 = text
        .parse()
        .map_err(|_| "X-Vllm-Priority header must be a valid integer".to_owned())?;
    if !(i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&n) {
        return Err("X-Vllm-Priority header is outside the 32-bit signed integer range".into());
    }
    Ok(Some(n as i32))
}

fn truncate_prompt(
    prompt: &mut Vec<i64>,
    share_prefix: &mut usize,
    boundary_prefix: &mut usize,
    body: &Value,
    max_context: usize,
) -> Result<bool, String> {
    let Some(raw_limit) = body.get("truncate_prompt_tokens") else {
        return Ok(false);
    };
    if raw_limit.is_null() {
        return Ok(false);
    }
    let limit_i64 = raw_limit
        .as_i64()
        .ok_or("truncate_prompt_tokens must be an integer")?;
    if limit_i64 == 0 || limit_i64 < -1 {
        return Err("truncate_prompt_tokens must be -1 or positive".into());
    }
    let side = match body.get("truncation_side") {
        None | Some(Value::Null) => "left",
        Some(Value::String(s)) if s == "left" || s == "right" => s.as_str(),
        Some(_) => return Err("truncation_side must be \"left\" or \"right\"".into()),
    };
    let limit = if limit_i64 == -1 {
        max_context
    } else {
        usize::try_from(limit_i64).unwrap_or(max_context).min(max_context)
    };
    if prompt.len() <= limit {
        return Ok(false);
    }
    if side == "right" {
        prompt.truncate(limit);
        *share_prefix = (*share_prefix).min(prompt.len());
        *boundary_prefix = (*boundary_prefix).min(prompt.len());
    } else {
        let drop_n = prompt.len() - limit;
        prompt.drain(..drop_n);
        *share_prefix = 0;
        *boundary_prefix = 0;
    }
    Ok(true)
}

/// Diffusion settings of a request: `diffusion_mode`, `diffusion_max_passes`, `diffusion_threshold`.
fn diffusion_request_of(body: &Value) -> Result<crate::diffusion_lm::DiffusionRequest, String> {
    let mut req = crate::diffusion_lm::DiffusionRequest::default();
    if let Some(v) = body.get("diffusion_mode") {
        let name = v.as_str().ok_or("diffusion_mode must be a string")?;
        req.mode = Some(
            crate::diffusion_lm::DiffusionMode::parse(name)
                .ok_or_else(|| format!("diffusion_mode {name:?} must be autoregressive, diffusion or self_speculation"))?,
        );
    }
    if let Some(v) = body.get("diffusion_max_passes") {
        // 0 is refused, not a silent "model default": a pass count of zero cannot denoise anything.
        let passes = v.as_u64().filter(|n| *n >= 1).ok_or("diffusion_max_passes must be a positive integer (at least 1)")? as usize;
        req.max_passes = Some(passes);
    }
    if let Some(v) = body.get("diffusion_threshold") {
        req.threshold = Some(v.as_f64().ok_or("diffusion_threshold must be a number")? as f32);
    }
    Ok(req)
}

/// The diffusion settings of a request; the start options stand in for what it does not name.
fn diffusion_request_with_defaults(state: &AppState, body: &Value) -> Result<crate::diffusion_lm::DiffusionRequest, String> {
    let mut req = diffusion_request_of(body)?;
    req.mode = req.mode.or(state.diffusion_mode);
    req.max_passes = req.max_passes.or(state.diffusion_max_passes);
    req.threshold = req.threshold.or(state.diffusion_threshold);
    Ok(req)
}

/// Resolve the diffusion admission of one request from its body (the request fields win over the
/// start defaults). `None` for an ordinary model. Callers on every generation route use this so the
/// decision is made identically everywhere; `submit_request_admitted` then runs or refuses it.
fn resolve_diffusion_admission(
    state: &AppState,
    body: &Value,
    sampling: &crate::sampling::SamplingParams,
    stop_strings: &[String],
    has_constraint: bool,
    has_images: bool,
    beam: bool,
) -> Result<Option<Admission>, String> {
    let Some(cfg) = state.diffusion.as_ref() else {
        return Ok(None);
    };
    if has_images {
        return Err(cfg.refuses_images().to_string());
    }
    let req = diffusion_request_with_defaults(state, body)?;
    crate::diffusion_lm::generate::refuse_unsupported(cfg, &req, &[])?;
    let (mode, _, _) = req.resolved(cfg);
    if mode == crate::diffusion_lm::DiffusionMode::Autoregressive {
        return Ok(Some(Admission { diffusion: None, stop_strings: Vec::new(), autoregressive: true, caller: None, count_request: true }));
    }
    let features = diffusion_features(body, sampling, mode, has_constraint, has_images, beam);
    if let Some((_, name)) = features.iter().find(|(on, _)| *on) {
        return Err(diffusion_refusal(cfg, name));
    }
    Ok(Some(Admission { diffusion: Some((req, features)), stop_strings: stop_strings.to_vec(), autoregressive: false, caller: None, count_request: true }))
}

/// Capabilities a diffusion request asked for that block diffusion cannot honour, as (asked, name)
/// pairs for the runtime refusal. This is the complete list of what the ordinary path would have
/// read for this request, marked by what diffusion does with it:
///
/// refused (the block loop cannot honour them): grammar constraints and forced tool calls,
/// logprobs (including `prompt_logprobs` and `echo` with logprobs), a draft model, beam search
/// and `best_of`, penalties and DRY/mirostat/min-p/typical-p (they need a per-token history the
/// block loop does not keep), logit bias, allowed/bad token lists, `min_tokens`, `ignore_eos`,
/// stop token ids (the job stops on eos and stop strings only), a slot hint, the decision-head
/// read tokens, and image input (checked by the caller).
///
/// honoured: temperature, top-k, top-p (per position, see `sampler::filtered_probs`), seed,
/// `stop` strings (cut in the job), `max_tokens`, stream, usage, `cache_salt` (prefix-cache chain).
///
/// without effect on the text (presentation or admission only): `priority`, `timeout` (enforced
/// like the scheduler deadlines), `speculative`, `logprobs_processed` (meaningless
/// without logprobs), `echo` without logprobs (the echo text is prepended by the reply path).
fn diffusion_features(body: &Value, sampling: &crate::sampling::SamplingParams, mode: crate::diffusion_lm::DiffusionMode, has_constraint: bool, has_images: bool, beam: bool) -> Vec<(bool, String)> {
    let grammar = has_constraint
        || body.get("response_format").is_some_and(|v| !v.is_null() && v["type"] != "text");
    let diffusion = mode != crate::diffusion_lm::DiffusionMode::Autoregressive;
    let prompt_logprobs = body.get("prompt_logprobs").is_some_and(|v| !v.is_null())
        || matches!(body.get("echo_prompt"), Some(v) if !v.is_null() && v.as_bool() != Some(false));
    let echo_with_logprobs = sampling.logprobs.is_some()
        && body.get("echo").and_then(Value::as_bool).unwrap_or(false);
    // Any declared tools refuse in diffusion mode: the block loop has no tool-call parser, so a call
    // would come back as ordinary content text (what the probe saw). Tool calls already ride the
    // ordinary path on Nemotron-autoregressive (the grammar feature above covers forced calls there).
    // An empty list declares nothing; several clients always send one.
    let tools = ["tools", "functions"].iter().any(|key| body.get(*key).is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|list| !list.is_empty())));
    // `n` and `best_of` from the request body itself: `sampling.choices` is set from `best_of` on the
    // OpenAI path, but other routes never read those fields into SamplingParams, so the body is the
    // only place that sees them everywhere. The refusal names the field the client sent (a `best_of`
    // request must not be told the problem is `logprobs`, which only the internal ranking enables).
    let n_body = body.get("n").and_then(Value::as_u64).unwrap_or(1);
    let best_of_body = body.get("best_of").and_then(Value::as_u64).unwrap_or(1);
    let choices_from_body = if body.get("best_of").is_some() && best_of_body > 1 {
        "best_of".to_string()
    } else if n_body > 1 || sampling.choices > 1 {
        "n".to_string()
    } else {
        String::new()
    };
    // Route spellings of logprobs that never reach SamplingParams.logprobs: SGLang `return_logprob`,
    // TGI `details` with top-logprobs, llama.cpp `n_probs`. Each is refused here instead of silently
    // answered without log probabilities; the OpenAI route already refuses `logprobs` itself.
    let route_logprobs = body.get("return_logprob").and_then(Value::as_bool).unwrap_or(false)
        || body.get("return_logprobs").and_then(Value::as_bool).unwrap_or(false)
        || body.get("n_probs").and_then(Value::as_i64).is_some_and(|n| n > 0)
        || body.get("logprobs").is_some_and(|v| !v.is_null() && v != &Value::Bool(false));
    vec![
        (grammar, "grammar-constrained output".into()),
        (!choices_from_body.is_empty(), format!("{choices_from_body} > 1 (one choice per request in diffusion mode)")),
        (sampling.logprobs.is_some() || route_logprobs, "logprobs".into()),
        (prompt_logprobs, "prompt_logprobs".into()),
        (echo_with_logprobs, "echo with logprobs".into()),
        (tools, "tools (tool calls come back as ordinary content text in diffusion mode)".into()),
        (body.get("draft_model").is_some_and(|v| !v.is_null()), "a draft model".into()),
        (beam, "beam search (use_beam_search)".into()),
        (diffusion && sampling.repetition_penalty != 1.0, "repetition_penalty".into()),
        (diffusion && sampling.presence_penalty != 0.0, "presence_penalty".into()),
        (diffusion && sampling.frequency_penalty != 0.0, "frequency_penalty".into()),
        (diffusion && sampling.mirostat != 0, "mirostat sampling".into()),
        (diffusion && sampling.dry_multiplier != 0.0, "DRY sampling".into()),
        (diffusion && (sampling.min_p > 0.0 || sampling.typical_p < 1.0), "min_p/typical_p sampling".into()),
        (diffusion && !sampling.logit_bias.is_empty(), "logit_bias".into()),
        (diffusion && !sampling.allowed_token_ids.is_empty(), "allowed_token_ids".into()),
        (diffusion && !sampling.bad_word_ids.is_empty(), "bad_words".into()),
        (diffusion && sampling.min_tokens > 0, "min_tokens".into()),
        (diffusion && sampling.ignore_eos, "ignore_eos".into()),
        (diffusion && !sampling.stop_token_ids.is_empty(), "stop_token_ids".into()),
        (diffusion && sampling.slot_hint.is_some(), "id_slot".into()),
        (diffusion && !sampling.read_tokens.is_empty(), "decision-head read tokens".into()),
        (has_images, "image input".into()),
    ]
}

/// The refusal sentence for a diffusion feature, naming the mode that could honour it when one exists.
pub(crate) fn diffusion_refusal(cfg: &crate::diffusion_lm::DiffusionConfig, name: &str) -> String {
    if cfg.family == "nemotron" {
        format!("block diffusion ({}) cannot honour {name}; use diffusion_mode=autoregressive or drop the setting", cfg.family)
    } else {
        format!("block diffusion ({}) cannot honour {name}; drop the setting", cfg.family)
    }
}



/// Submit a diffusion request to the worker; the reply path is the ordinary OpenAI one (streaming sends the
/// finished blocks as they commit).
#[allow(clippy::too_many_arguments, clippy::result_large_err)]
fn submit_diffusion_request(
    state: &AppState,
    request_id: &str,
    prompt: Vec<i64>,
    max_tokens: usize,
    sampling: &crate::sampling::SamplingParams,
    stop_strings: Vec<String>,
    req: &crate::diffusion_lm::DiffusionRequest,
    features: &[(bool, String)],
    prefix_salt: u64,
) -> Result<GenerationRx, Response> {
    if prompt.is_empty() {
        return Err(api_error(StatusCode::BAD_REQUEST, "prompt must encode to at least one token"));
    }
    if prompt.len().saturating_add(max_tokens) > state.max_context {
        return Err(context_length_error(state.max_context, prompt.len(), max_tokens));
    }
    if prompt.iter().any(|id| *id < 0 || (*id as usize) >= state.tokenizer.vocab_size()) {
        return Err(api_error(StatusCode::BAD_REQUEST, "prompt token IDs are outside the model vocabulary"));
    }
    // The stop decoder wraps the state's tokenizer (parsed once at startup) and is built lazily,
    // only for requests that carry stop strings.
    let stop_decode = if stop_strings.iter().any(|w| !w.is_empty()) {
        Some(state.diffusion_stop_decode.get_or_init(|| {
            std::sync::Arc::new(crate::diffusion_lm::runtime_hook::RuntimeStopDecode::new(state.tokenizer.clone()))
                as std::sync::Arc<dyn crate::diffusion_lm::generate::StopDecode>
        }).clone())
    } else {
        None
    };
    let permit = state
        .admission
        .clone()
        .try_acquire_owned()
        .map_err(|_| queue_full(state))?;
    let (tx, rx) = tokio_mpsc::channel(256);
    let observation = state.metrics.observability.generation_with_prompt(prompt.len());
    let error = Arc::new(std::sync::Mutex::new(None));
    state.metrics.observability.queue();
    state
        .worker
        .send(WorkerCommand::SubmitDiffusion {
            request_id: request_id.into(),
            prompt,
            max_tokens,
            sampling: Box::new(sampling.clone()),
            stop_strings,
            stop_decode,
            req: Box::new(*req),
            features: features.to_vec(),
            prefix_salt,
            output: GenerationTx {
                inner: tx,
                error: error.clone(),
                submitted: Instant::now(),
            },
        })
        .map_err(|_| {
            state.metrics.observability.dequeue();
            api_error(StatusCode::SERVICE_UNAVAILABLE, "model worker unavailable")
        })?;
    Ok(GenerationRx {
        observation,
        inner: rx,
        error,
        _permit: permit,
        caller: std::sync::Arc::new(std::sync::Mutex::new(security::current_caller())),
        generated: Arc::default(),
    })
}

#[allow(clippy::too_many_arguments)]
async fn openai_generate(
    state: Arc<AppState>,
    headers: HeaderMap,
    body: Value,
    prompt: Vec<i64>,
    is_chat: bool,
    reasoning: Option<ReasoningSpec>,
    images: ImageOverrides,
    share_prefix: usize,
) -> Response {
    openai_generate_pp(state, headers, body, prompt, is_chat, reasoning, images, share_prefix, 0).await
}

#[allow(clippy::too_many_arguments)]
async fn openai_generate_pp(
    state: Arc<AppState>,
    headers: HeaderMap,
    mut body: Value,
    mut prompt: Vec<i64>,
    is_chat: bool,
    reasoning: Option<ReasoningSpec>,
    images: ImageOverrides,
    mut share_prefix: usize,
    mut boundary_prefix: usize,
) -> Response {
    // a draining server takes no new inference work, on any route
    if let Some(refusal) = state.draining_response() {
        return refusal;
    }
    let header_priority = match priority_from_headers(&headers) {
        Ok(p) => p,
        Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
    };
    let prompt_truncated = match truncate_prompt(&mut prompt, &mut share_prefix, &mut boundary_prefix, &body, state.max_context) {
        Ok(t) => t,
        Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
    };
    let empty_tool_request = json!({});
    let tool_spec = match tool_spec_for(&state, if is_chat {
        &body
    } else {
        &empty_tool_request
    }) {
        Ok(spec) => spec,
        Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
    };
    if let Some(schema) = &tool_spec.forced_schema {
        if body.get("response_format").is_some() {
            return api_error(
                StatusCode::BAD_REQUEST,
                "required tool calls and response_format cannot be combined",
            );
        }
        body["response_format"] =
            json!({"type":"json_schema","json_schema":{"name":"tool_call","schema":schema}});
    }
    // tool_call_grammar: text or calls in the parser's format. The grammar starts with the first
    // generated token, so it is skipped when the prompt already opened a reasoning block.
    let mut native_grammar = tool_spec.native_grammar();
    if native_grammar.is_some() {
        if body.get("response_format").is_some() || body.get("grammar").is_some() {
            return api_error(
                StatusCode::BAD_REQUEST,
                "tool_call_grammar cannot be combined with response_format or grammar",
            );
        }
        if reasoning.as_ref().is_some_and(ReasoningSpec::starts_in_reasoning) {
            tracing::info!("tool_call_grammar: the prompt opens a reasoning block, generation is unconstrained");
            native_grammar = None;
        }
    }
    let n = match body.get("n") {
        None => 1,
        Some(v) => match v.as_u64().filter(|n| (1..=16).contains(n)) {
            Some(n) => n as usize,
            None => return api_error(StatusCode::BAD_REQUEST, "n must be an integer from 1 to 16"),
        },
    };
    // best_of: sample `best_of` candidates, return the `n` with the highest cumulative log-probability (not with streaming)
    let best_of = match body.get("best_of") {
        None | Some(Value::Null) => n,
        Some(v) => match v.as_u64().filter(|b| (n as u64..=16).contains(b)) {
            Some(b) => b as usize,
            None => return api_error(StatusCode::BAD_REQUEST, "best_of must be an integer from n to 16"),
        },
    };
    if best_of > n && body.get("stream").and_then(Value::as_bool).unwrap_or(false) {
        return api_error(StatusCode::BAD_REQUEST, "best_of cannot be combined with stream");
    }
    let use_beam_search = match body.get("use_beam_search") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => return api_error(StatusCode::BAD_REQUEST, "use_beam_search must be a boolean"),
    };
    let mut beam_rules: Option<(f64, crate::beam::EarlyStopping)> = None;
    if use_beam_search {
        // best_of is the beam width (vLLM), n the number of hypotheses returned
        if body.get("stream").and_then(Value::as_bool).unwrap_or(false) {
            return api_error(
                StatusCode::BAD_REQUEST,
                "use_beam_search cannot be combined with stream: the beams are pruned until the search ends, so no token is final before then",
            );
        }
        if best_of > crate::beam::MAX_BEAMS {
            return api_error(
                StatusCode::BAD_REQUEST,
                &format!("use_beam_search accepts at most {} beams (best_of, or n when best_of is absent)", crate::beam::MAX_BEAMS),
            );
        }
        if !images.is_empty()
            || tool_spec.forced_schema.is_some()
            || native_grammar.is_some()
            || body.get("response_format").is_some_and(|v| !v.is_null())
            || body.get("grammar").is_some_and(|v| !v.is_null())
            || body.get("grammar_type").is_some_and(|v| !v.is_null())
        {
            return api_error(
                StatusCode::BAD_REQUEST,
                "use_beam_search cannot be combined with grammar-constrained generation (response_format, grammar, forced tool calls) or images",
            );
        }
        let length_penalty = match body.get("length_penalty") {
            None | Some(Value::Null) => 1.0,
            Some(value) => match value.as_f64().filter(|v| v.is_finite()) {
                Some(value) => value,
                None => return api_error(StatusCode::BAD_REQUEST, "length_penalty must be a finite number"),
            },
        };
        let early_stopping = match body.get("early_stopping") {
            None | Some(Value::Null) | Some(Value::Bool(false)) => crate::beam::EarlyStopping::Heuristic,
            Some(Value::Bool(true)) => crate::beam::EarlyStopping::Always,
            Some(Value::String(rule)) if rule == "never" => crate::beam::EarlyStopping::Never,
            Some(_) => return api_error(StatusCode::BAD_REQUEST, "early_stopping must be true, false or \"never\""),
        };
        beam_rules = Some((length_penalty, early_stopping));
    }
    if best_of > 1 && !use_beam_search
        && (!state.shared_choices
            || !images.is_empty()
            || tool_spec.forced_schema.is_some()
            || native_grammar.is_some()
            || body.get("response_format").is_some()
            || body.get("grammar").is_some()
            || body.get("grammar_type").is_some())
    {
        return api_error(StatusCode::BAD_REQUEST, "n > 1 and best_of need a stateless model on a backend with KV block copy, no draft/MTP engine, and unconstrained text generation");
    }
    let studio_cfg = state.studio_config.read().unwrap().clone();
    let temperature = body
        .get("temperature")
        .and_then(Value::as_f64)
        .unwrap_or(studio_cfg.override_temperature.unwrap_or(OPENAI_DEFAULT_TEMPERATURE));
    if !temperature.is_finite() || temperature < 0.0 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "temperature must be a non-negative finite number",
        );
    }
    let top_p = body
        .get("top_p")
        .and_then(Value::as_f64)
        .unwrap_or(studio_cfg.override_top_p.unwrap_or(1.0));
    if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "top_p must be a finite number between 0.0 and 1.0",
        );
    }
    let top_k = body
        .get("top_k")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(studio_cfg.override_top_k.unwrap_or(0));
    let repetition_penalty = body
        .get("repetition_penalty")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        // a beam search scores plain log-probabilities: the penalty a model recommends for sampling is not applied to it
        .unwrap_or(if use_beam_search { 1.0 } else { studio_cfg.sampling.repetition_penalty });
    let sampling = crate::sampling::SamplingParams {
        temperature,
        top_p,
        top_k,
        repetition_penalty,
        ..Default::default()
    };
    let mut sampling = match request_sampling(&state, &body, sampling) {
        Ok(params) => params,
        Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
    };
    if let Some(priority) = header_priority {
        sampling.priority = priority;
    }
    sampling.share_prefix_tokens = share_prefix;
    sampling.boundary_prefix_tokens = boundary_prefix;
    if let Err(error) =
        openai_sampling_controls(&body, is_chat, state.tokenizer.vocab_size(), state.max_sequences, &mut sampling)
    {
        return api_error(StatusCode::BAD_REQUEST, &error);
    }
    // End-of-turn tokens end a chat answer (the model's own turn format); a raw completion does not
    // stop on them, so base models can write blank lines and further paragraphs.
    if is_chat {
        let ignore_eos = sampling.ignore_eos;
        add_chat_eot_stops(&mut sampling, state.tokenizer.eot_ids(), ignore_eos);
    }
    if use_beam_search {
        // a beam search scores plain log-probabilities: what the model recommends for sampling (a repetition penalty ...) is not applied to
        // it; a penalty the request itself asks for is still refused by the runtime
        if body.get("repetition_penalty").is_none() {
            sampling.repetition_penalty = 1.0;
        }
        if body.get("presence_penalty").is_none() {
            sampling.presence_penalty = 0.0;
        }
        if body.get("frequency_penalty").is_none() {
            sampling.frequency_penalty = 0.0;
        }
        if body.get("dry_multiplier").is_none() {
            sampling.dry_multiplier = 0.0;
        }
        if body.get("mirostat").is_none() {
            sampling.mirostat = 0;
        }
    }
    sampling.choices = if use_beam_search { 1 } else { best_of };
    let min_tokens = sampling.min_tokens;
    let logprobs_requested = sampling.logprobs.is_some();
    if use_beam_search && logprobs_requested {
        return api_error(StatusCode::BAD_REQUEST, "logprobs are not available with use_beam_search");
    }
    if best_of > n && !use_beam_search && sampling.logprobs.is_none() {
        // the ranking needs the log-probability of every sampled token
        sampling.logprobs = Some(0);
    }
    let include_usage = body["stream_options"]["include_usage"]
        .as_bool()
        .unwrap_or(false);
    let continuous_usage_stats = body["stream_options"]["continuous_usage_stats"]
        .as_bool()
        .unwrap_or(false);
    let echo = !is_chat && body["echo"].as_bool().unwrap_or(false);
    let echo_text = if echo {
        if let Some(text) = body["prompt"].as_str().filter(|_| !prompt_truncated) {
            text.to_owned()
        } else {
            match state.tokenizer.decode(
                &prompt.iter().map(|id| *id as u32).collect::<Vec<_>>(),
                false,
            ) {
                Ok(text) => text,
                Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
            }
        }
    } else {
        String::new()
    };
    let stop_strings = match parse_stop_strings(body.get("stop")) {
        Ok(stops) => stops,
        Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
    };
    let max_tokens = match body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
    {
        // OpenAI and vLLM: without a limit the reply may use the rest of the context window
        None | Some(Value::Null) => {
            let remaining = state.max_context.saturating_sub(prompt.len());
            if remaining == 0 {
                return context_length_error(state.max_context, prompt.len(), 0);
            }
            // a forced tool call is one JSON object: a request without a limit must end in minutes, not fill a 256k context
            if tool_spec.forces_call() {
                remaining.min(FORCED_CALL_DEFAULT_MAX_TOKENS)
            } else {
                remaining
            }
        }
        Some(value) => match value.as_u64().and_then(|n| usize::try_from(n).ok()) {
            Some(n) => n,
            None => {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    "max_completion_tokens/max_tokens must be a non-negative integer",
                )
            }
        },
    };
    // Coding agents ask for a fixed output ceiling (Claude Code sends 32000, OpenCode 32000) that is larger than the
    // context of a small local server. The Messages and Responses routes mark their requests so the ceiling is cut to
    // what the context still holds instead of failing the whole turn; the reply then ends with `length` as usual.
    let max_tokens = if body["x_fllm_clamp_max_tokens"].as_bool() == Some(true) && prompt.len() < state.max_context {
        max_tokens.min(state.max_context - prompt.len())
    } else {
        max_tokens
    };
    if sampling.min_tokens > max_tokens {
        return api_error(
            StatusCode::BAD_REQUEST,
            "min_tokens must not exceed max_completion_tokens/max_tokens",
        );
    }
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let model = match state.resolve_model(&body) {
        Ok(model) => model,
        Err(response) => return response,
    };
    let service_tier = body
        .get("service_tier")
        .and_then(Value::as_str)
        .map_or("default", |tier| if tier == "auto" { "default" } else { tier })
        .to_owned();
    let id = state.next_request.fetch_add(1, Ordering::Relaxed);
    let request_id = format!("req_{id:016x}");
    let created = unix_now();
    let span = crate::telemetry::SpanBuilder::new(if is_chat { "chat.completions" } else { "completions" })
        .text("model", &model)
        .text("traceparent", traceparent_of_request())
        .int("prompt_tokens", prompt.len() as i64)
        .attr("stream", crate::telemetry::Attr::Bool(stream));
    // a deterministic request may have been answered before, or may be running right now: check both before any work starts
    let mut coal_lead: Option<crate::cache::coalescer::Leader> = None;
    // only a *budgeted* reasoning request changes the text; the parser alone is part of the model identity
    let reasoning_budgeted = reasoning.as_ref().is_some_and(|spec| spec.budget.is_some());
    // a request with media never takes part in the output cache or the coalescer: its key
    // would be the placeholder tokens alone, and two different pictures of the same size
    // share those. (The hash now rides in MediaInputs for the prefix cache only.)
    let cache_eligible = n == 1 && best_of == 1 && images.is_empty() && !reasoning_budgeted;
    // The cache key is built once, here, from the resolved inputs (final sampling parameters,
    // clamped ceiling, stop strings, final grammar) and then used for the lookup, the stream
    // replay, the coalescer and the store alike: one value, computed once.
    let grammar_text = match (&native_grammar, crate::structured::grammar_key(&body)) {
        (Some(grammar), _) => serde_json::to_string(grammar).unwrap_or_default(),
        (None, Ok(text)) => text,
        (None, Err(error)) => return api_error(StatusCode::BAD_REQUEST, &error),
    };
    // a block-diffusion model reads three settings of its own, which are not sampling parameters
    let diffusion = match state.diffusion.as_ref().map(|cfg| diffusion_request_with_defaults(&state, &body).map(|req| req.resolved(cfg))).transpose() {
        Ok(diffusion) => diffusion,
        Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
    };
    let cache_key = if cache_eligible {
        cache_gate::key_of(
            &state,
            &body,
            &prompt,
            &cache_gate::Resolved {
                sampling: &sampling,
                max_tokens,
                stop_strings: &stop_strings,
                grammar: grammar_text,
                is_chat,
                reasoning_budget: reasoning.as_ref().and_then(|spec| spec.budget),
                diffusion,
            },
        )
    } else {
        None
    };
    // a streamed request is answered from the cache too: the stored tokens are replayed through the stream code below
    let replay = if stream && cache_eligible && !logprobs_requested { cache_gate::replay(&state, cache_key) } else { None };
    if !stream && cache_eligible {
        if let Some(cached) = cache_gate::lookup(&state, cache_key, is_chat, &request_id, created, &model) {
            let hit = cached.get("usage").and_then(|u| u.get("completion_tokens")).and_then(Value::as_i64).unwrap_or(0);
            state.tracer.record(span.text("cache", "hit").int("completion_tokens", hit).finish());
            return Json(cached).into_response();
        }
        if let Some(key) = cache_key {
            match state.coalesce.join(key) {
                crate::cache::coalescer::Role::Follower(mut rx) => {
                    // somebody is already computing exactly this: wait for the answer instead of a second model run
                    return match rx.recv().await {
                        Ok(Some(payload)) => Json(payload).into_response(),
                        _ => api_error(StatusCode::SERVICE_UNAVAILABLE, "the request this one joined did not finish; try again"),
                    };
                }
                crate::cache::coalescer::Role::Leader(leader) => coal_lead = Some(leader),
            }
        }
    }
    if max_tokens == 0 {
        return empty_openai_response(
            (include_usage, logprobs_requested, &echo_text, n),
            &request_id,
            created,
            &model,
            is_chat,
            stream,
            prompt.len(),
        );
    }
    let constraint = match native_grammar {
        Some(grammar) => crate::structured::matcher(&state.grammar_factory, grammar).map(Some),
        None => request_constraint(&state, &body),
    };
    let constraint = match constraint {
        Ok(c) => c,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, &e),
    };
    // thinking budget: only for one unconstrained, text-only choice
    let budget_plan = reasoning
        .as_ref()
        .and_then(|spec| spec.budget.map(|budget| (spec.clone(), budget)))
        .filter(|_| best_of == 1 && !use_beam_search && constraint.is_none() && images.is_empty());
    let budget_control = budget_plan.map(|(spec, budget)| BudgetControl {
        state: state.clone(),
        request_id: request_id.clone(),
        prompt: prompt.clone(),
        sampling: sampling.clone(),
        max_tokens,
        spec,
        machine: crate::thinking::BudgetMachine::new(budget),
        ids: Vec::new(),
    });
    let beam = beam_rules.map(|(length_penalty, early_stopping)| {
        let mut params = crate::beam::BeamParams::new(best_of, n);
        params.length_penalty = length_penalty;
        params.early_stopping = early_stopping;
        if stop_strings.iter().any(|stop| !stop.is_empty()) {
            // a hypothesis ends where its text first contains a stop string, the same rule the reply is cut by afterwards
            let tokenizer = state.tokenizer.clone();
            let reasoning = reasoning.clone();
            let stops = stop_strings.clone();
            let completion = !is_chat;
            params.stop_check = Some(Arc::new(move |tokens: &[i64]| {
                let ids: Vec<u32> = tokens.iter().map(|id| *id as u32).collect();
                decode_reply_text(&tokenizer, &ids, reasoning.as_ref(), completion)
                    .is_ok_and(|text| StopFilter::new(stops.clone()).update(&text, false).matched)
            }));
        }
        params
    });
    // Block-diffusion models: resolve the diffusion admission here (the one place that owns the
    // request body), then hand it to submit_request_admitted, which decides the path. Image input
    // is refused for every diffusion family in fLLM. The feature refusal is named here as well as
    // in submit_request_admitted, so the 400 lands before any admission permit is spent.
    let diffusion_admission = match resolve_diffusion_admission(&state, &body, &sampling, &stop_strings, constraint.is_some(), !images.is_empty(), beam.is_some()) {
        Ok(Some(admission)) => {
            if let Some(cfg) = state.diffusion.as_ref() {
                let refused = admission.diffusion.as_ref().and_then(|(_, features)| features.iter().find(|(on, _)| *on).map(|(_, name)| name.clone()));
                if let Some(name) = refused {
                    return api_error(StatusCode::BAD_REQUEST, &diffusion_refusal(cfg, &name));
                }
            }
            admission
        }
        Ok(None) => Admission::ordinary(),
        Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
    };
    let replayed = replay.is_some();
    let mut rx = match replay {
        Some(events) => ReasoningRx::replayed(events, &state, prompt.len()),
        None => {
            let rx = match submit_request_admitted(
                &state,
                &request_id,
                prompt.clone(),
                max_tokens,
                sampling,
                constraint,
                images,
                cache_salt_of(&body),
                beam,
                diffusion_admission,
            ) {
                Ok(rx) => rx,
                Err(response) => return response,
            };
            ReasoningRx::new(rx, budget_control)
        }
    };
    state.metrics.requests.fetch_add(1, Ordering::Relaxed);
    // a finished stream of a deterministic request is remembered like a plain answer (not when it was itself a replay)
    let stream_fill = stream && !replayed && cache_eligible && !logprobs_requested;
    if stream {
        let state2 = state.clone();
        let reasoning = reasoning.clone();
        let prompt_len = prompt.len();
        let stream_body = async_stream::stream! {
            let mut choice_states = (0..n).map(|_| OpenaiChoice::new(&stop_strings)).collect::<Vec<_>>();
            let chunk_usage = |states: &[OpenaiChoice]| -> Value {
                if continuous_usage_stats {
                    let completion: usize = states.iter().map(|c| c.ids.len()).sum();
                    let cached = states.iter().map(|c| c.cached_tokens).max().unwrap_or(0);
                    let reasoning_count = states.iter().map(|c| c.reasoning_tokens).sum();
                    openai_usage(prompt_len, completion, cached, reasoning_count)
                } else {
                    Value::Null
                }
            };
            if echo {
              let u = chunk_usage(&choice_states);
              for choice_index in 0..n {
                let mut choice = json!({"index":choice_index,"text":echo_text,"finish_reason":null,"logprobs":null});
                if logprobs_requested { choice["logprobs"] = empty_completion_logprobs(); }
                yield Ok::<Event, Infallible>(Event::default().data(json!({"id":request_id,"object":"text_completion","created":created,"model":model,"choices":[choice],"usage":u}).to_string()));
              }
            }
            while let Some(message) = rx.recv().await {
                match message {
                    Ok(event) => {
                        // The tokenless finish event of an empty failed/finished diffusion request:
                        // an error ends the stream with an error event, a clean finish ends it below
                        // through the finished branch (nothing to decode for token -1).
                        if event.token_id < 0 {
                            if event.timed_out {
                                yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error":json!({"message":"the request exceeded its timeout","type":"invalid_request_error","code":"request_timeout"})}).to_string()));
                                return;
                            }
                            if event.finish_reason == Some("error") {
                                yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error":"the diffusion request failed during generation"}).to_string()));
                                return;
                            }
                            if event.request_finished {
                                // fall through with an empty decode: mark finished via a synthetic path
                                let choice_index = event.choice_index;
                                if choice_index < choice_states.len() {
                                    choice_states[choice_index].done = true;
                                    choice_states[choice_index].reason = event.finish_reason.unwrap_or("stop");
                                }
                                if choice_states.iter().all(|c| c.done) {
                                    if include_usage {
                                        let completion = choice_states.iter().map(|c| c.ids.len()).sum();
                                        let cached = choice_states.iter().map(|c| c.cached_tokens).max().unwrap_or(0);
                                        let reasoning_count = choice_states.iter().map(|c| c.reasoning_tokens).sum();
                                        let usage_chunk = json!({"id":request_id,"object":if is_chat {"chat.completion.chunk"} else {"text_completion"},"created":created,"model":model,"choices":[],"usage":openai_usage(prompt.len(), completion, cached, reasoning_count)});
                                        yield Ok::<Event, Infallible>(Event::default().data(usage_chunk.to_string()));
                                    }
                                    yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
                                    return;
                                }
                            }
                            continue;
                        }
                        let choice_index = event.choice_index;
                        if choice_index >= choice_states.len() {
                            yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error":"invalid runtime choice index"}).to_string())); return;
                        }
                        if choice_states[choice_index].done { continue; }
                        choice_states[choice_index].cached_tokens = choice_states[choice_index].cached_tokens.max(event.cached_prompt_tokens);
                        choice_states[choice_index].id_slot = event.id_slot;
                        if logprobs_requested { choice_states[choice_index].probabilities.push(&state2, &event); }
                        choice_states[choice_index].ids.push(event.token_id as u32);
                        if !replayed {
                            state2.metrics.generated_tokens.fetch_add(1, Ordering::Relaxed);
                        }
                        let full = match decode_reply_text(&state2.tokenizer, &choice_states[choice_index].ids, reasoning.as_ref(), !is_chat) {
                            Ok(full) => full,
                            Err(error) => {
                                yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error":error}).to_string()));
                                return;
                            }
                        };
                        let finished_min = choice_states[choice_index].ids.len() >= min_tokens;
                        let update = choice_states[choice_index].filter.update_with_minimum(&full, event.finished, finished_min);
                        let held_owned = hold_incomplete_utf8(choice_states[choice_index].filter.text(), update.matched || event.finished).to_owned();
                        let tool_text = reasoning.as_ref().map(|spec| spec.split_views(&held_owned, update.matched || event.finished).content).unwrap_or_else(|| held_owned.clone());
                        let (visible_content, tool_calls) = match tool_spec.parse_reply(&tool_text, update.matched || event.finished, &format!("{request_id}_{choice_index}")) {
                            Ok(parts) => parts,
                            Err(error) => { yield Ok::<Event,Infallible>(Event::default().event("error").data(json!({"error":error}).to_string())); return; }
                        };
                        if let Some(spec) = reasoning.as_ref() {
                            let parts = spec.split_views(&held_owned, update.matched || event.finished);
                            choice_states[choice_index].reasoning_tokens = count_reasoning_tokens(&state2, &choice_states[choice_index].ids, &parts.reasoning);
                        }
                        let u = chunk_usage(&choice_states);
                        let current = &mut choice_states[choice_index];
                        if let (true, Some(spec)) = (is_chat, reasoning.as_ref()) {
                            let parts = spec.split_views(&held_owned, update.matched || event.finished);
                            if parts.reasoning.len() > current.sent_reasoning {
                                let delta = parts.reasoning.get(current.sent_reasoning..).unwrap_or("").to_owned();
                                current.sent_reasoning = parts.reasoning.len();
                                let choice = json!({"index":choice_index,"delta":{"reasoning_content":delta},"finish_reason":null,"logprobs":null});
                                let obj = json!({"id":request_id,"object":"chat.completion.chunk","created":created,"model":model,"choices":[choice],"usage":u});
                                yield Ok::<Event, Infallible>(Event::default().data(obj.to_string()));
                            }
                            if visible_content.len() > current.sent_content {
                                let delta = visible_content.get(current.sent_content..).unwrap_or("").to_owned();
                                current.sent_content = visible_content.len();
                                let mut choice = json!({"index":choice_index,"delta":{"content":delta},"finish_reason":null,"logprobs":null});
                                if logprobs_requested { choice["logprobs"] = current.probabilities.take(&visible_content, true, echo_text.chars().count()); }
                                let obj = json!({"id":request_id,"object":"chat.completion.chunk","created":created,"model":model,"choices":[choice],"usage":u});
                                yield Ok::<Event, Infallible>(Event::default().data(obj.to_string()));
                            }
                        } else if !is_chat && !update.delta.is_empty() || is_chat && visible_content.len() > current.sent_content {
                            let delta = if is_chat { let delta = visible_content.get(current.sent_content..).unwrap_or("").to_owned(); current.sent_content = visible_content.len(); delta } else { update.delta.clone() };
                            let mut choice = if is_chat {
                                json!({"index":choice_index,"delta":{"content":delta},"finish_reason":null,"logprobs":null})
                            } else {
                                json!({"index":choice_index,"text":update.delta,"finish_reason":null,"logprobs":null})
                            };
                            if logprobs_requested { choice["logprobs"] = current.probabilities.take(if is_chat { &visible_content } else { &held_owned }, is_chat, echo_text.chars().count()); }
                            let obj = json!({"id":request_id,"object":if is_chat {"chat.completion.chunk"} else {"text_completion"},"created":created,"model":model,"choices":[choice],"usage":u});
                            yield Ok::<Event, Infallible>(Event::default().data(obj.to_string()));
                        }
                        for (index, call) in tool_calls.iter().enumerate().skip(current.sent_tools) {
                            let mut call = call.clone(); call["index"] = json!(index);
                            let obj = json!({"id":request_id,"object":"chat.completion.chunk","created":created,"model":model,"choices":[{"index":choice_index,"delta":{"tool_calls":[call]},"finish_reason":null,"logprobs":null}],"usage":u});
                            yield Ok::<Event,Infallible>(Event::default().data(obj.to_string()));
                        }
                        current.sent_tools = current.sent_tools.max(tool_calls.len());
                        if update.matched || event.finished {
                            let reason = if current.sent_tools > 0 { "tool_calls" } else if update.matched { "stop" } else { event.finish_reason.unwrap_or("stop") };
                            let choice = if is_chat {
                                json!({"index":choice_index,"delta":{},"finish_reason":reason,"logprobs":null})
                            } else {
                                json!({"index":choice_index,"text":"","finish_reason":reason,"logprobs":null})
                            };
                            let mut timings = rx.timings(prompt.len());
                            if let Some(stats) = &event.diffusion_stats {
                                if crate::diffusion_lm::generate::trace_enabled() && !stats.trace.is_empty() {
                                    if let Some(obj) = timings.as_object_mut() {
                                        obj.insert("diffusion_trace".into(), Value::Array(stats.trace.iter().map(|(pass, toks, confs)| json!([pass, toks, confs])).collect()));
                                    }
                                }
                            }
                            let final_obj = json!({"id":request_id,"object":if is_chat {"chat.completion.chunk"} else {"text_completion"},"created":created,"model":model,"service_tier":service_tier,"choices":[choice],"usage":u,"timings":timings});
                            yield Ok::<Event, Infallible>(Event::default().data(final_obj.to_string()));
                            current.done = true;
                            current.reason = reason;
                            if choice_states.iter().all(|choice| choice.done) {
                                if stream_fill {
                                    let text: String = choice_states.iter().map(|c| c.filter.text()).collect();
                                    let tokens: Vec<u32> = choice_states.iter().flat_map(|c| c.ids.iter().copied()).collect();
                                    let finish = choice_states.first().map(|c| c.reason).unwrap_or("stop");
                                    cache_gate::store(&state2, cache_key, cache_gate::Stored { text: &text, tokens, finish_reason: finish, logprobs: None, prompt_tokens: prompt.len() });
                                }
                                if include_usage {
                                    let completion = choice_states.iter().map(|c| c.ids.len()).sum();
                                    let cached = choice_states.iter().map(|c| c.cached_tokens).max().unwrap_or(0);
                                    let reasoning_count = choice_states.iter().map(|c| c.reasoning_tokens).sum();
                                    let usage_chunk = json!({"id":request_id,"object":if is_chat {"chat.completion.chunk"} else {"text_completion"},"created":created,"model":model,"choices":[],"usage":openai_usage(prompt.len(), completion, cached, reasoning_count)});
                                    yield Ok::<Event, Infallible>(Event::default().data(usage_chunk.to_string()));
                                }
                                yield Ok::<Event, Infallible>(Event::default().data("[DONE]"));
                                return;
                            }
                        }
                    }
                    Err(error) => {
                        yield Ok::<Event, Infallible>(Event::default().event("error").data(json!({"error":error}).to_string()));
                        return;
                    }
                }
            }
        };
        Sse::new(stream_body)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let mut choice_states = (0..if use_beam_search { n } else { best_of })
            .map(|_| OpenaiChoice::new(&stop_strings))
            .collect::<Vec<_>>();
        let mut diffusion_trace: Option<Value> = None;
        while let Some(message) = rx.recv().await {
            let event = match message {
                Ok(event) => event,
                Err(error) => return generation_error(&error),
            };
            if event.token_id < 0 {
                // A finished-or-failed diffusion request that produced no token (see emit_chunk):
                // its finish event ends the reply instead of a fabricated token 0.
                if event.timed_out {
                    return generation_error("the request exceeded its timeout");
                }
                if event.finish_reason == Some("error") {
                    return generation_error("the diffusion request failed during generation");
                }
                if event.request_finished {
                    if let Some(stats) = &event.diffusion_stats {
                        if crate::diffusion_lm::generate::trace_enabled() && !stats.trace.is_empty() {
                            diffusion_trace = Some(Value::Array(stats.trace.iter().map(|(pass, toks, confs)| json!([pass, toks, confs])).collect()));
                        }
                    }
                    break;
                }
                continue;
            }
            if let Some(stats) = &event.diffusion_stats {
                if crate::diffusion_lm::generate::trace_enabled() && !stats.trace.is_empty() {
                    diffusion_trace = Some(Value::Array(stats.trace.iter().map(|(pass, toks, confs)| json!([pass, toks, confs])).collect()));
                }
            }
            let Some(current) = choice_states.get_mut(event.choice_index) else {
                return api_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "invalid runtime choice index",
                );
            };
            if current.done {
                continue;
            }
            current.cached_tokens = current.cached_tokens.max(event.cached_prompt_tokens);
            current.id_slot = event.id_slot;
            if logprobs_requested {
                current.probabilities.push(&state, &event);
            }
            current.ids.push(event.token_id as u32);
            current.score += event.logprobs.as_ref().map_or(0.0, |l| l.logprob.max(-9999.0));
            state
                .metrics
                .generated_tokens
                .fetch_add(1, Ordering::Relaxed);
            let visible_ids = &current.ids;
            let full = match decode_reply_text(&state.tokenizer, visible_ids, reasoning.as_ref(), !is_chat) {
                Ok(full) => full,
                Err(error) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &error),
            };
            let update = current.filter.update_with_minimum(&full, event.finished, current.ids.len() >= min_tokens);
            if update.matched || event.finished {
                current.reason = if update.matched {
                    "stop"
                } else {
                    event.finish_reason.unwrap_or("stop")
                };
                current.done = true;
            }
            if choice_states.iter().all(|c| c.done) {
                break;
            }
        }
        if use_beam_search {
            // fewer than n hypotheses can exist (a narrow vocabulary); the ranks that exist are returned
            choice_states.retain(|c| c.done);
        }
        if choice_states.iter().any(|c| !c.done) || choice_states.is_empty() {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "generation ended before all choices completed",
            );
        }
        let completion = choice_states.iter().map(|c| c.ids.len()).sum();
        let cached = choice_states
            .iter()
            .map(|c| c.cached_tokens)
            .max()
            .unwrap_or(0);
        if best_of > n && !use_beam_search {
            // keep the candidates with the highest cumulative log-probability, best first
            choice_states.sort_by(|a, b| b.score.total_cmp(&a.score));
            choice_states.truncate(n);
        }
        let mut reasoning_count = 0;
        let mut choices = Vec::with_capacity(n);
        for (index, current) in choice_states.iter_mut().enumerate() {
            let text = current.filter.text();
            let parts = reasoning.as_ref().map(|spec| spec.split_views(text, true));
            let reasoning_text = parts.as_ref().map(|p| p.reasoning.as_str()).unwrap_or("");
            reasoning_count += count_reasoning_tokens(&state, &current.ids, reasoning_text);
            let mut choice = if is_chat {
                let final_content = parts.as_ref().map(|p| p.content.as_str()).unwrap_or(text);
                let (content, calls) = match tool_spec.parse_reply(
                    final_content,
                    true,
                    &format!("{request_id}_{index}"),
                ) {
                    Ok(parts) => parts,
                    Err(error) => return api_error(StatusCode::UNPROCESSABLE_ENTITY, &error),
                };
                let mut msg = json!({"role":"assistant","content":content});
                if !calls.is_empty() {
                    // whitespace between two calls (a blank line between fenced blocks) is not an answer
                    if content.trim().is_empty() {
                        msg["content"] = Value::Null;
                    }
                    msg["tool_calls"] = json!(calls);
                    current.reason = "tool_calls";
                }
                if parts.as_ref().is_some_and(|p| p.reasoning_found) {
                    msg["reasoning_content"] = json!(reasoning_text);
                }
                json!({"index":index,"message":msg,"finish_reason":current.reason,"logprobs":null})
            } else {
                json!({"index":index,"text":format!("{echo_text}{text}"),"finish_reason":current.reason,"logprobs":null})
            };
            if logprobs_requested {
                let visible = if is_chat {
                    choice["message"]["content"].as_str().unwrap_or("")
                } else {
                    text
                };
                choice["logprobs"] =
                    current
                        .probabilities
                        .take(visible, is_chat, echo_text.chars().count());
            }
            choices.push(choice);
        }
        // The diffusion counters rode the finish event into the observation (GenerationRx::recv);
        // the trace, when recorded, joins them here.
        let mut timings_value = rx.timings(prompt.len());
        if let Some(trace) = diffusion_trace {
            if let Some(obj) = timings_value.as_object_mut() {
                obj.insert("diffusion_trace".into(), trace);
            }
        }
        let mut payload = json!({"id":request_id,"object":if is_chat {"chat.completion"} else {"text_completion"},"created":created,"model":model,"service_tier":service_tier,"choices":choices,
            "usage":openai_usage(prompt.len(), completion, cached, reasoning_count),"timings":timings_value});
        // the slot is named only when the request held one (beam hypotheses and cache replays held none)
        if let Some(slot) = choice_states.first().and_then(|c| c.id_slot) {
            payload["id_slot"] = json!(slot);
        }
        // remember the answer for an identical, deterministic request (a media request is
        // never stored: its tokens alone would not name the picture)
        if !reasoning_budgeted && cache_eligible {
            let text: String = choice_states.iter().map(|c| c.filter.text()).collect();
            let tokens: Vec<u32> = choice_states.iter().flat_map(|c| c.ids.iter().copied()).collect();
            let finish = choice_states.first().map(|c| c.reason).unwrap_or("stop");
            let logprobs = choices.first().and_then(|choice| choice.get("logprobs")).cloned().filter(|v| !v.is_null());
            cache_gate::store(
                &state,
                cache_key,
                cache_gate::Stored { text: &text, tokens, finish_reason: finish, logprobs, prompt_tokens: prompt.len() },
            );
        }
        // wake everyone who joined this request
        if let Some(leader) = coal_lead.take() {
            leader.publish(payload.clone());
        }
        // one span per finished answer: the streaming path reports its own end
        state.tracer.record(span.int("completion_tokens", completion as i64).finish());
        Json(payload).into_response()
    }
}

/// See [`crate::chat_template::normalize`].
fn normalize_chat_template(template: &str) -> String {
    crate::chat_template::normalize(template)
}

/// Instructions one template render may execute. Chat templates come from model repositories; the limit keeps a
/// looping template from stalling a request thread (a normal template needs thousands, a long conversation millions).
const TEMPLATE_FUEL: u64 = 50_000_000;

/// Renders a chat template over a message list with the server's Jinja environment, as the fuzz target `chat_template`
/// does.
#[doc(hidden)]
/// Validates a chat template before rendering to reject malformed or adversarial templates
/// that could trigger infinite recursion or stack overflows.
pub fn validate_chat_template(template: &str) -> Result<(), String> {
    let mut depth = 0usize;
    for c in template.chars() {
        match c {
            '(' | '[' | '{' => {
                depth += 1;
                if depth > 64 {
                    return Err("chat template exceeds maximum nesting depth of 64".into());
                }
            }
            ')' | ']' | '}' => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
    }

    let mut rest = template;
    while let Some(start) = rest.find("{%") {
        let after = &rest[start + 2..];
        let Some(end) = after.find("%}") else { break; };
        let tag = after[..end].trim_matches(|c: char| c == '-' || c == '+' || c.is_whitespace());
        if let Some(set_stmt) = tag.strip_prefix("set ") {
            if let Some((lhs, rhs)) = set_stmt.split_once('=') {
                let lhs = lhs.trim();
                let rhs = rhs.trim();
                if let Some((obj, _)) = lhs.split_once(['.', '[']) {
                    let obj = obj.trim();
                    if !obj.is_empty() {
                        // `set ns.n = ns.n + 1` reads an attribute of the object and is the usual way to count in a template; what
                        // makes a cycle is the object itself as a value (`set ns.n = ns`, `set ns.n = [ns]`)
                        let is_ident_char = |c: char| c.is_ascii_alphanumeric() || c == '_';
                        let chars: Vec<char> = rhs.chars().collect();
                        let mut i = 0;
                        let mut cyclic = false;
                        while i < chars.len() {
                            if is_ident_char(chars[i]) {
                                let start = i;
                                while i < chars.len() && is_ident_char(chars[i]) {
                                    i += 1;
                                }
                                let word: String = chars[start..i].iter().collect();
                                let after_word = chars[i..].iter().find(|c| !c.is_whitespace());
                                let member_of_other = start > 0 && chars[..start].iter().rev().find(|c| !c.is_whitespace()) == Some(&'.');
                                if word == obj && !member_of_other && !matches!(after_word, Some('.') | Some('[')) {
                                    cyclic = true;
                                }
                            } else {
                                i += 1;
                            }
                        }
                        if cyclic {
                            return Err("chat template contains cyclic self-referential assignment".into());
                        }                    }
                }
            }
        }
        rest = &after[end + 2..];
    }

    Ok(())
}

pub fn render_template_for_fuzz(template: &str, messages: &Value) -> Result<String, String> {
    validate_chat_template(template)?;
    chat_environment()
        .render_str(&normalize_chat_template(template), json!({"messages": messages, "add_generation_prompt": true}))
        .map_err(|e| e.to_string())
}

/// See [`crate::chat_template::environment`]; the fuel limit bounds the work of one render.
fn chat_environment() -> Environment<'static> {
    let mut env = crate::chat_template::environment();
    env.set_fuel(Some(TEMPLATE_FUEL));
    env
}

/// A token can end in the middle of a multi-byte character (emoji). The decoder shows that as
/// U+FFFD until the next token completes it; streamed text must only ever grow, so trailing
/// replacement characters are held back while generation is still running.
fn hold_incomplete_utf8(text: &str, done: bool) -> &str {
    if done {
        text
    } else {
        text.trim_end_matches('\u{FFFD}')
    }
}

fn decode_chat_text(
    tokenizer: &TokenizerBundle,
    ids: &[u32],
    spec: Option<&ReasoningSpec>,
) -> Result<String, String> {
    decode_reply_text(tokenizer, ids, spec, false)
}

/// The ids of a chat reply without its trailing chat-only end-of-turn tokens: such a token ends
/// the answer without becoming part of its text, like an EOS. Only the tail is cut — with
/// `ignore_eos` a chat answer that ran past several blank lines keeps the inner ones and loses
/// only a trailing one if generation happened to end on it. Raw completions never call this.
fn strip_trailing_eot<'a>(tokenizer: &TokenizerBundle, ids: &'a [u32]) -> &'a [u32] {
    let eot = tokenizer.eot_ids();
    let mut end = ids.len();
    while end > 0 && eot.contains(&ids[end - 1]) {
        end -= 1;
    }
    &ids[..end]
}

/// Completion variant of [`decode_chat_text`]: a plain completion keeps the leading space of a
/// SentencePiece answer (see `TokenizerBundle::decode_completion`); chat replies pass `false`.
fn decode_reply_text(
    tokenizer: &TokenizerBundle,
    ids: &[u32],
    spec: Option<&ReasoningSpec>,
    completion: bool,
) -> Result<String, String> {
    let ids: &[u32] = if completion { ids } else { strip_trailing_eot(tokenizer, ids) };
    match spec {
        Some(spec) if !spec.keep.is_empty() => tokenizer.decode_keeping(ids, &spec.keep),
        _ if completion => tokenizer.decode_completion(ids),
        _ => tokenizer.decode(ids, true),
    }
}

/// Where chat output switches from reasoning to the answer, plus the marker tokens the chat
/// decoder keeps visible. The format lives in a [`ReasoningParser`] (see `reasoning.rs`);
/// `--reasoning-parser` or the chat template chooses it, the prompt decides whether the
/// thinking block is already open (templates such as K2-Horizon, DeepSeek-R1 or QwQ end the
/// prompt with `<ifm|think>\n` / `<think>\n`).
#[derive(Clone)]
struct ReasoningSpec {
    parser: Arc<dyn ReasoningParser>,
    /// Marker tokens that are special tokens: kept as literal text when decoding. Holds the
    /// reasoning tags and, when the request declares tools, the tool-call markers.
    keep: Vec<(u32, String)>,
    /// Reasoning tokens after which the server ends the reasoning block itself (`thinking_budget`).
    budget: Option<usize>,
}

impl ReasoningSpec {
    fn for_request(state: &AppState, prompt: &str, tools: &crate::tools::ToolSpec) -> Self {
        let parser = state.reasoning_family.parser(prompt);
        let mut literals = parser.markers();
        literals.extend(tools.markers().into_iter().map(str::to_owned));
        Self {
            keep: keep_ids(state, literals),
            parser,
            budget: None,
        }
    }

    /// `true` when the prompt ended inside an open reasoning block (the first generated text is reasoning).
    fn starts_in_reasoning(&self) -> bool {
        !self.parser.split("x", false).reasoning.is_empty()
    }

    #[cfg(test)]
    fn from_prompt(prompt: &str) -> Self {
        Self {
            parser: Family::Think.parser(prompt),
            keep: Vec::new(),
            budget: None,
        }
    }

    /// Splits text produced so far. While generation is running a trailing partial tag is held
    /// back, and outer whitespace of each part is trimmed so streamed deltas never need undoing.
    fn split_views(&self, text: &str, complete: bool) -> ReasoningParts {
        self.parser.split(text, complete)
    }
}

/// When the prompt ends inside an open reasoning block, writes the closing tag after an empty reasoning (the shape of
/// `<think>\n\n</think>\n\n`) and returns `true`; the caller then has to build the reasoning spec again from the new prompt.
fn close_open_reasoning(prompt: &mut String, reasoning: &ReasoningSpec) -> bool {
    if !reasoning.starts_in_reasoning() {
        return false;
    }
    let tail_start = prompt.char_indices().rev().nth(80).map_or(0, |(i, _)| i);
    let Some(close) = reasoning.parser.close_tag(&prompt[tail_start..]) else {
        return false;
    };
    prompt.push_str(&format!("\n{close}\n\n"));
    true
}

/// The token ids of the given literals, for the literals that are special tokens.
fn keep_ids<S: AsRef<str>>(state: &AppState, literals: impl IntoIterator<Item = S>) -> Vec<(u32, String)> {
    let mut keep: Vec<(u32, String)> = Vec::new();
    for literal in literals {
        let literal = literal.as_ref();
        if let Some(id) = state.tokenizer.special_token_id(literal) {
            if !keep.iter().any(|(known, _)| *known == id) {
                keep.push((id, literal.to_owned()));
            }
        }
    }
    keep
}

/// The request's tools, read with the tool-call format of the loaded model.
fn tool_spec_for(state: &AppState, body: &Value) -> Result<crate::tools::ToolSpec, String> {
    crate::tools::ToolSpec::from_request(body).map(|spec| spec.with_parser(state.tool_parser.clone()))
}
async fn sglang_model_info(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "model_path": state.model_name,
        "model_type": state.model_arch,
        "max_total_num_tokens": state.max_context,
        "is_generation": true,
    }))
}

async fn sglang_server_info(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "model_path": state.model_name,
        "model_type": state.model_arch,
        "version": "0.4.3-fllm-sglang",
    }))
}

/// SGLang and Text Generation Inference share `POST /generate`: TGI sends `inputs`, SGLang
/// sends `prompt`, `text` or `input_ids`, so the body decides which handler runs.
async fn sglang_generate(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    if body.get("inputs").is_some() {
        return api::tgi::generate(State(state), Json(body)).await;
    }
    let prompt_text = body
        .get("prompt")
        .or_else(|| body.get("text"))
        .and_then(Value::as_str);
    let Some(prompt_text) = prompt_text else {
        return api_error(StatusCode::BAD_REQUEST, "prompt or text is required");
    };
    let prompt_ids = match state.tokenizer.encode(prompt_text) {
        Ok(ids) => ids.into_iter().map(i64::from).collect::<Vec<_>>(),
        Err(e) => return api_error(StatusCode::BAD_REQUEST, &e),
    };
    let sampling_params = body.get("sampling_params").cloned().unwrap_or(json!({}));
    let max_tokens = sampling_params
        .get("max_new_tokens")
        .or_else(|| body.get("max_new_tokens"))
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(128) as usize;
    let stop = match parse_stop_strings(sampling_params.get("stop").or_else(|| body.get("stop"))) {
        Ok(stops) => stops,
        Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
    };
    let studio_cfg = state.studio_config.read().unwrap().clone();
    let temperature = sampling_params
        .get("temperature")
        .and_then(Value::as_f64)
        .unwrap_or(studio_cfg.override_temperature.unwrap_or(OPENAI_DEFAULT_TEMPERATURE));
    let top_p = sampling_params
        .get("top_p")
        .and_then(Value::as_f64)
        .unwrap_or(studio_cfg.override_top_p.unwrap_or(1.0));
    let top_k = sampling_params
        .get("top_k")
        .and_then(Value::as_u64)
        .map(|k| k as usize)
        .unwrap_or(studio_cfg.override_top_k.unwrap_or(0));
    let repetition_penalty = sampling_params
        .get("repetition_penalty")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let sampling = crate::sampling::SamplingParams {
        temperature,
        top_p,
        top_k,
        repetition_penalty,
        ..Default::default()
    };
    let sampling = match request_sampling(&state, &sampling_params, sampling) {
        Ok(params) => params,
        Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
    };
    let id = state.next_request.fetch_add(1, Ordering::Relaxed);
    let request_id = format!("req_{id:016x}");
    let constraint = match request_constraint(&state, &body) {
        Ok(c) => c,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, &e),
    };
    // SGLang spells the refused wishes inside `sampling_params` (`n`, `return_logprob`) and at the
    // top level (`return_logprob`): fold them into the body the admission reads, so the refusal
    // names the field instead of answering one text without log probabilities.
    let mut admission_body = body.clone();
    if admission_body.get("n").is_none() {
        if let Some(n) = sampling_params.get("n") {
            admission_body["n"] = n.clone();
        }
    }
    if admission_body.get("return_logprob").is_none() {
        if let Some(v) = sampling_params.get("return_logprob").or_else(|| sampling_params.get("return_logprobs")) {
            admission_body["return_logprob"] = v.clone();
        }
    }
    let admission = match resolve_diffusion_admission(&state, &admission_body, &sampling, &stop, constraint.is_some(), false, false) {
        Ok(Some(admission)) => admission,
        Ok(None) => Admission::ordinary(),
        Err(error) => return api_error(StatusCode::BAD_REQUEST, &error),
    };
    let mut rx = match submit_request_admitted(
        &state,
        &request_id,
        prompt_ids.clone(),
        max_tokens,
        sampling,
        constraint,
        ImageOverrides::default(),
        cache_salt_of(&body),
        None,
        admission,
    ) {
        Ok(rx) => rx,
        Err(response) => return response,
    };
    state.metrics.requests.fetch_add(1, Ordering::Relaxed);
    let mut ids = Vec::<u32>::new();
    let mut filter = StopFilter::new(stop);
    let mut finish_reason = "length";
    while let Some(message) = rx.recv().await {
        match message {
            Ok(event) => {
                if event.token_id < 0 {
                    // tokenless finish of an empty diffusion request: nothing to decode
                    if event.timed_out {
                        return api_error(StatusCode::REQUEST_TIMEOUT, "the request exceeded its timeout");
                    }
                    if event.finished {
                        finish_reason = event.finish_reason.unwrap_or("stop");
                        if finish_reason == "error" {
                            return api_error(StatusCode::INTERNAL_SERVER_ERROR, "the diffusion request failed during generation");
                        }
                        break;
                    }
                    continue;
                }
                ids.push(event.token_id as u32);
                state
                    .metrics
                    .generated_tokens
                    .fetch_add(1, Ordering::Relaxed);
                let full = match state.tokenizer.decode(&ids, true) {
                    Ok(full) => full,
                    Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &e),
                };
                let update = filter.update(&full, event.finished);
                if update.matched {
                    finish_reason = "stop";
                    break;
                }
                if event.finished {
                    finish_reason = event.finish_reason.unwrap_or("stop");
                    break;
                }
            }
            Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &e),
        }
    }
    let text = filter.text();
    Json(json!({
        "text": text,
        "meta_info": {
            "id": request_id,
            "finish_reason": {"type": finish_reason},
            "prompt_tokens": prompt_ids.len(),
            "completion_tokens": ids.len(),
        }
    }))
    .into_response()
}

async fn ollama_generate(
    State(state): State<Arc<AppState>>,
    Json(mut body): Json<Value>,
) -> Response {
    if let Err(response) = api::ollama_extra::resolve_model(&state, &body) {
        return response;
    }
    if let Err(response) = api::ollama_extra::note_keep_alive(&state, &body) {
        return response;
    }
    // an empty prompt only loads (or, with keep_alive 0, unloads) the model
    if body.get("prompt").and_then(Value::as_str) == Some("") && body.get("images").is_none() {
        return api::ollama_extra::load_response(&state, &body, false);
    }
    // Ollama can steer the raw prompt with a system message or a FIM suffix; fLLM answers raw
    // completions, so the system text is prefixed and the suffix points at /infill.
    if body
        .get("suffix")
        .and_then(Value::as_str)
        .is_some_and(|suffix| !suffix.is_empty())
    {
        return api::ollama_extra::error(
            StatusCode::BAD_REQUEST,
            "suffix is only supported by POST /infill",
        );
    }
    if let Some(system) = body.get("system").and_then(Value::as_str) {
        if !system.is_empty() {
            let Some(prompt) = body.get("prompt").and_then(Value::as_str).map(str::to_owned) else {
                return api::ollama_extra::error(StatusCode::BAD_REQUEST, "system requires a text prompt");
            };
            body["prompt"] = json!(format!("{system}\n\n{prompt}"));
        }
    }
    let prompt_val = match body.get("prompt") {
        Some(v) => v,
        None => return api::ollama_extra::error(StatusCode::BAD_REQUEST, "prompt is required"),
    };
    let prompt = match prompt_val {
        Value::String(s) => match state.tokenizer.encode(s) {
            Ok(ids) => ids.into_iter().map(i64::from).collect(),
            Err(e) => return api::ollama_extra::error(StatusCode::BAD_REQUEST, &e),
        },
        Value::Array(arr) => {
            let mut ids = Vec::with_capacity(arr.len());
            for item in arr {
                match item.as_i64() {
                    Some(id) => ids.push(id),
                    None => {
                        return api::ollama_extra::error(
                            StatusCode::BAD_REQUEST,
                            "prompt array elements must be integer token IDs",
                        )
                    }
                }
            }
            if ids.is_empty() {
                return api::ollama_extra::error(
                    StatusCode::BAD_REQUEST,
                    "prompt token array cannot be empty",
                );
            }
            ids
        }
        _ => {
            return api::ollama_extra::error(
                StatusCode::BAD_REQUEST,
                "prompt must be a string or array of integer token IDs",
            )
        }
    };
    let images = match body.get("images").and_then(Value::as_array) {
        Some(images) if !images.is_empty() => {
            let Some(prompt) = prompt_val.as_str() else {
                return api::ollama_extra::error(
                    StatusCode::BAD_REQUEST,
                    "token ID prompts cannot be combined with images",
                );
            };
            let chat = [json!({"role":"user","content":prompt,"images":images})];
            let (prompt, overrides) = match ollama_vision_prompt(&state, &chat, None, None).await {
                Ok(vision) => vision,
                Err(error) => return api::ollama_extra::error(StatusCode::BAD_REQUEST, &error),
            };
            return ollama_generate_inner(state, body, prompt, false, overrides).await;
        }
        _ => ImageOverrides::default(),
    };
    ollama_generate_inner(state, body, prompt, false, images).await
}

async fn ollama_chat(
    State(state): State<Arc<AppState>>,
    Json(mut body): Json<Value>,
) -> Response {
    if let Err(response) = api::ollama_extra::resolve_model(&state, &body) {
        return response;
    }
    if let Err(response) = api::ollama_extra::note_keep_alive(&state, &body) {
        return response;
    }
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return api::ollama_extra::error(
            StatusCode::BAD_REQUEST,
            "messages must be a non-empty array",
        );
    };
    if messages.is_empty() {
        return api::ollama_extra::load_response(&state, &body, true);
    }
    let tool_spec = match tool_spec_for(&state, &body) {
        Ok(spec) => spec,
        Err(error) => return api::ollama_extra::error(StatusCode::BAD_REQUEST, &error),
    };
    let messages = Value::Array(messages.clone());
    if let Some(schema) = tool_spec.forced_schema {
        if body.get("format").is_some() {
            return api::ollama_extra::error(
                StatusCode::BAD_REQUEST,
                "required tool calls cannot be combined with format",
            );
        }
        body["format"] = schema;
    }
    let tools = if tool_spec.disabled {
        None
    } else {
        body.get("tools").cloned()
    };
    let kwargs = api::ollama_extra::thinking_kwargs(&body);
    let list = messages.as_array().map_or(&[][..], Vec::as_slice);
    let (prompt, images) = match ollama_vision_prompt(&state, list, tools, kwargs).await {
        Ok(chat) => chat,
        Err(e) => return api::ollama_extra::error(StatusCode::BAD_REQUEST, &e),
    };
    ollama_generate_inner(state, body, prompt, true, images).await
}

/// Renders Ollama chat messages into prompt tokens. Messages that carry base64 images are
/// rewritten into the content parts the native vision encoder understands; requests without
/// images stay on the ordinary chat-template path.
async fn ollama_vision_prompt(
    state: &Arc<AppState>,
    messages: &[Value],
    tools: Option<Value>,
    kwargs: Option<Map<String, Value>>,
) -> Result<(Vec<i64>, ImageOverrides), String> {
    if !messages.iter().any(|m| {
        m.get("images")
            .and_then(Value::as_array)
            .is_some_and(|images| !images.is_empty())
    }) {
        let prompt = render_messages(
            state,
            Value::Array(messages.to_vec()),
            tools,
            kwargs,
        )?;
        return Ok((state.tokenizer.encode(&prompt)?.into_iter().map(i64::from).collect(), ImageOverrides::default()));
    }
    if state.vision_source.is_none() {
        return Err("images require a vision model (a GGUF with an imported vision tower, or --mmproj)".into());
    }
    let mut normalized = Vec::with_capacity(messages.len());
    for message in messages {
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .ok_or("missing chat role")?;
        let mut parts = Vec::new();
        match message.get("content") {
            Some(Value::String(text)) if !text.is_empty() => {
                parts.push(json!({"type":"text","text":text}))
            }
            None | Some(Value::Null) => {}
            Some(_) => return Err("image chat content must be a plain string".into()),
        }
        for image in message
            .get("images")
            .and_then(Value::as_array)
            .map_or(&[][..], Vec::as_slice)
        {
            let encoded = image
                .as_str()
                .ok_or("images must be base64 encoded strings")?;
            if encoded.is_empty() {
                return Err("images must be base64 encoded strings".into());
            }
            parts.push(json!({"type":"image_url","image_url":{"url":format!("data:image/png;base64,{encoded}")}}));
        }
        if parts.is_empty() {
            parts.push(json!({"type":"text","text":""}));
        }
        normalized.push(json!({"role":role,"content":parts}));
    }
    if tools.is_some() {
        return Err("tool use is not supported together with images".into());
    }
    let (_prompt, ids, overrides) = media::prepare_media_chat(state, &normalized).await?;
    Ok((ids, overrides))
}

async fn ollama_generate_inner(
    state: Arc<AppState>,
    body: Value,
    prompt: Vec<i64>,
    is_chat: bool,
    images: ImageOverrides,
) -> Response {
    let tool_spec = match tool_spec_for(&state, &body) {
        Ok(spec) => spec,
        Err(error) => return api::ollama_extra::error(StatusCode::BAD_REQUEST, &error),
    };
    let tool_keep = keep_ids(&state, tool_spec.markers());
    let options = body.get("options").and_then(Value::as_object);
    if body.get("options").is_some_and(|v| !v.is_object()) {
        return api::ollama_extra::error(StatusCode::BAD_REQUEST, "options must be an object");
    }
    let stop_strings = match parse_stop_strings(options.and_then(|opts| opts.get("stop"))) {
        Ok(stops) => stops,
        Err(error) => return api::ollama_extra::error(StatusCode::BAD_REQUEST, &error),
    };
    let studio_cfg = state.studio_config.read().unwrap().clone();
    let temperature = options
        .and_then(|o| o.get("temperature"))
        .and_then(Value::as_f64)
        .unwrap_or(studio_cfg.override_temperature.unwrap_or(OLLAMA_DEFAULT_TEMPERATURE));
    if !temperature.is_finite() || temperature < 0.0 {
        return api::ollama_extra::error(
            StatusCode::BAD_REQUEST,
            "temperature must be a non-negative finite number",
        );
    }
    let top_p = options
        .and_then(|o| o.get("top_p"))
        .and_then(Value::as_f64)
        .unwrap_or(studio_cfg.override_top_p.unwrap_or(OLLAMA_DEFAULT_TOP_P));
    let top_k = options
        .and_then(|o| o.get("top_k"))
        .and_then(Value::as_u64)
        .map(|k| k as usize)
        .unwrap_or(studio_cfg.override_top_k.unwrap_or(OLLAMA_DEFAULT_TOP_K));
    let repetition_penalty = options
        .and_then(|o| {
            o.get("repeat_penalty")
                .or_else(|| o.get("repetition_penalty"))
        })
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(studio_cfg.sampling.repetition_penalty);
    let sampling = crate::sampling::SamplingParams {
        temperature,
        top_p,
        top_k,
        repetition_penalty,
        ..Default::default()
    };
    let mut sampling = match request_sampling(
        &state,
        &Value::Object(options.cloned().unwrap_or_default()),
        sampling,
    ) {
        Ok(params) => params,
        Err(error) => return api::ollama_extra::error(StatusCode::BAD_REQUEST, &error),
    };
    // Chat-shaped Ollama requests stop at the chat-only end-of-turn token too (see openai_generate_pp).
    if is_chat {
        let ignore_eos = sampling.ignore_eos;
        add_chat_eot_stops(&mut sampling, state.tokenizer.eot_ids(), ignore_eos);
    }
    // Ollama: num_predict -1 (the default) generates until the model stops or the context is full, -2 fills the context
    let remaining = state.max_context.saturating_sub(prompt.len());
    let max_tokens = match options.and_then(|o| o.get("num_predict")).and_then(Value::as_i64) {
        Some(n) if n >= 0 => n as usize,
        _ => remaining,
    };
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(true);
    let model = match api::ollama_extra::resolve_model(&state, &body) {
        Ok(model) => model,
        Err(response) => return response,
    };
    let id = state.next_request.fetch_add(1, Ordering::Relaxed);
    let request_id = format!("ollama_{id:016x}");
    if max_tokens == 0 {
        let mut out = Map::new();
        out.insert("model".into(), json!(model));
        out.insert("created_at".into(), json!(iso_now()));
        if is_chat {
            out.insert("message".into(), json!({"role":"assistant","content":""}));
        } else {
            out.insert("response".into(), json!(""));
        }
        out.insert("done".into(), json!(true));
        out.insert("prompt_eval_count".into(), json!(prompt.len()));
        out.insert("eval_count".into(), json!(0));
        out.insert("done_reason".into(), json!("length"));
        return Json(Value::Object(out)).into_response();
    }
    let constraint = match request_constraint(&state, &body) {
        Ok(c) => c,
        Err(e) => return api::ollama_extra::error(StatusCode::BAD_REQUEST, &e),
    };
    // Ollama carries the sampling fields under `options`: fold the refused spellings (`logprobs`,
    // `num_predict` stays a token budget, never a choice count) into the admission body.
    let mut admission_body = body.clone();
    if let Some(opts) = body.get("options").and_then(Value::as_object) {
        for key in ["logprobs", "n", "best_of", "timeout", "seed"] {
            if admission_body.get(key).is_none() {
                if let Some(v) = opts.get(key) {
                    admission_body[key] = v.clone();
                }
            }
        }
    }
    let admission = match resolve_diffusion_admission(&state, &admission_body, &sampling, &stop_strings, constraint.is_some(), !images.is_empty(), false) {
        Ok(Some(admission)) => admission,
        Ok(None) => Admission::ordinary(),
        Err(error) => return api::ollama_extra::error(StatusCode::BAD_REQUEST, &error),
    };
    let mut rx = match submit_request_admitted(
        &state,
        &request_id,
        prompt.clone(),
        max_tokens,
        sampling,
        constraint,
        images,
        cache_salt_of(&body),
        None,
        admission,
    ) {
        Ok(rx) => rx,
        Err(response) => return api::ollama_extra::error_from(response).await,
    };
    state.metrics.requests.fetch_add(1, Ordering::Relaxed);
    if stream {
        let state2 = state.clone();
        let stream_body = async_stream::stream! {
            let mut ids = Vec::<u32>::new();
            let mut filter = StopFilter::new(stop_strings.clone());
            let mut visible_len = 0usize;
            let mut emitted_calls = 0usize;
            let started = Instant::now();
            while let Some(message) = rx.recv().await {
                match message {
                    Ok(event) => {
                        if event.token_id < 0 {
                            if event.timed_out {
                                yield Ok::<Bytes, Infallible>(Bytes::from(format!("{}\n", json!({"error":"the request exceeded its timeout"}))));
                                return;
                            }
                            if event.finished {
                                let reason = event.finish_reason.unwrap_or("stop");
                                let done_obj = if is_chat {
                                    json!({"model":model,"created_at":iso_now(),"message":{"role":"assistant","content":""},"done":true,"total_duration":started.elapsed().as_nanos() as u64,"load_duration":0,"prompt_eval_count":prompt.len(),"eval_count":ids.len(),"done_reason":reason})
                                } else {
                                    json!({"model":model,"created_at":iso_now(),"response":"","done":true,"total_duration":started.elapsed().as_nanos() as u64,"load_duration":0,"prompt_eval_count":prompt.len(),"eval_count":ids.len(),"done_reason":reason})
                                };
                                yield Ok::<Bytes, Infallible>(Bytes::from(format!("{}\n", done_obj)));
                                return;
                            }
                            continue;
                        }
                        ids.push(event.token_id as u32);
                        state2.metrics.generated_tokens.fetch_add(1, Ordering::Relaxed);
                        let visible_ids: &[u32] = if is_chat { strip_trailing_eot(&state2.tokenizer, &ids) } else { &ids };
                        let full = match state2.tokenizer.decode_keeping(visible_ids, &tool_keep) {
                            Ok(full) => full,
                            Err(error) => {
                                yield Ok::<Bytes, Infallible>(Bytes::from(format!("{}\n", json!({"error":error}))));
                                return;
                            }
                        };
                        let update = filter.update(&full, event.finished);
                        let (visible, calls) = match tool_spec.parse_reply(filter.text(), update.matched || event.finished, &request_id) {
                            Ok(result) => result,
                            Err(error) => { yield Ok::<Bytes, Infallible>(Bytes::from(format!("{}\n",json!({"error":error})))); return; }
                        };
                        let delta = visible.get(visible_len..).unwrap_or("").to_string();
                        visible_len = visible.len();
                        if !delta.is_empty() {
                            let obj = if is_chat {
                                json!({"model":model,"created_at":iso_now(),"message":{"role":"assistant","content":delta},"done":false})
                            } else {
                                json!({"model":model,"created_at":iso_now(),"response":update.delta,"done":false})
                            };
                            yield Ok::<Bytes, Infallible>(Bytes::from(format!("{}\n", obj)));
                        }
                        if is_chat && calls.len() > emitted_calls {
                            let fresh = ollama_tool_calls(&calls[emitted_calls..]);
                            emitted_calls = calls.len();
                            yield Ok::<Bytes, Infallible>(Bytes::from(format!("{}\n",json!({"model":model,"created_at":iso_now(),"message":{"role":"assistant","content":"","tool_calls":fresh},"done":false}))));
                        }
                        if update.matched || event.finished {
                            let reason = if update.matched { "stop" } else { event.finish_reason.unwrap_or("stop") };
                            let done_obj = if is_chat {
                                json!({"model":model,"created_at":iso_now(),"message":{"role":"assistant","content":""},"done":true,"total_duration":started.elapsed().as_nanos() as u64,"load_duration":0,"prompt_eval_count":prompt.len(),"eval_count":ids.len(),"done_reason":reason})
                            } else {
                                json!({"model":model,"created_at":iso_now(),"response":"","done":true,"total_duration":started.elapsed().as_nanos() as u64,"load_duration":0,"prompt_eval_count":prompt.len(),"eval_count":ids.len(),"done_reason":reason})
                            };
                            yield Ok::<Bytes, Infallible>(Bytes::from(format!("{}\n", done_obj)));
                            return;
                        }
                    }
                    Err(error) => {
                        yield Ok::<Bytes, Infallible>(Bytes::from(format!("{}\n", json!({"error":error}))));
                        return;
                    }
                }
            }
        };
        Response::builder()
            .status(StatusCode::OK)
            .header(axum::http::header::CONTENT_TYPE, "application/x-ndjson")
            .body(Body::from_stream(stream_body))
            .unwrap()
    } else {
        let started = Instant::now();
        let mut ids = Vec::<u32>::new();
        let mut filter = StopFilter::new(stop_strings);
        let mut reason = "stop";
        while let Some(message) = rx.recv().await {
            match message {
                Ok(event) => {
                    if event.token_id < 0 {
                        if event.timed_out {
                            return api::ollama_extra::error(StatusCode::REQUEST_TIMEOUT, "the request exceeded its timeout");
                        }
                        if event.finished {
                            reason = event.finish_reason.unwrap_or("stop");
                            break;
                        }
                        continue;
                    }
                    ids.push(event.token_id as u32);
                    state
                        .metrics
                        .generated_tokens
                        .fetch_add(1, Ordering::Relaxed);
                    let visible_ids: &[u32] = if is_chat { strip_trailing_eot(&state.tokenizer, &ids) } else { &ids };
                    let full = match state.tokenizer.decode_keeping(visible_ids, &tool_keep) {
                        Ok(full) => full,
                        Err(error) => return api::ollama_extra::error(StatusCode::INTERNAL_SERVER_ERROR, &error),
                    };
                    let update = filter.update(&full, event.finished);
                    if update.matched {
                        reason = "stop";
                        break;
                    }
                    if event.finished {
                        reason = event.finish_reason.unwrap_or("stop");
                        break;
                    }
                }
                Err(error) => return api::ollama_extra::error(StatusCode::INTERNAL_SERVER_ERROR, &error),
            }
        }
        let text = filter.text();
        let (text, calls) = match tool_spec.parse_reply(text, true, &request_id) {
            Ok(result) => result,
            Err(error) => return api::ollama_extra::error(StatusCode::UNPROCESSABLE_ENTITY, &error),
        };
        let out = if is_chat {
            let mut message = json!({"role":"assistant","content":text});
            if !calls.is_empty() {
                message["tool_calls"] = json!(ollama_tool_calls(&calls));
            }
            json!({"model":model,"created_at":iso_now(),"message":message,"done":true,"total_duration":started.elapsed().as_nanos() as u64,"load_duration":0,"prompt_eval_count":prompt.len(),"eval_count":ids.len(),"done_reason":reason})
        } else {
            json!({"model":model,"created_at":iso_now(),"response":text,"done":true,"total_duration":started.elapsed().as_nanos() as u64,"load_duration":0,"prompt_eval_count":prompt.len(),"eval_count":ids.len(),"done_reason":reason})
        };
        Json(out).into_response()
    }
}

fn ollama_tool_calls(calls: &[Value]) -> Vec<Value> {
    calls.iter().map(|call| json!({"function":{"name":call["function"]["name"],"arguments":serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap_or("{}")).unwrap_or(json!({}))}})).collect()
}

/// transformers picks the named `tool_use` template when tools are passed and the checkpoint has one.
fn select_chat_template<'a>(default: &'a str, tool_use: &'a str, has_tools: bool) -> &'a str {
    if has_tools && !tool_use.is_empty() {
        tool_use
    } else {
        default
    }
}

/// The pre-tokenized prompt ids a router sends on (`x-fllm-prompt-token-ids`: comma
/// separated decimal ids). Strict: non-empty, every field a plain non-negative
/// integer; anything else is None and the request renders normally.
fn prompt_ids_from_header(headers: &HeaderMap) -> Option<Vec<i64>> {
    let raw = headers.get("x-fllm-prompt-token-ids")?.to_str().ok()?;
    let mut ids = Vec::new();
    for field in raw.split(',') {
        let field = field.trim();
        if field.is_empty() || !field.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        ids.push(field.parse::<i64>().ok()?);
    }
    (!ids.is_empty()).then_some(ids)
}

fn render_messages(
    state: &AppState,
    mut messages: Value,
    tools: Option<Value>,
    kwargs: Option<Map<String, Value>>,
) -> Result<String, String> {
    normalize_messages(&mut messages)?;
    let list = messages.as_array().unwrap();
    if state.chat_template.is_empty() {
        let mut prompt = String::new();
        for message in list {
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user");
            let content = message.get("content").and_then(Value::as_str).unwrap_or("");
            prompt.push_str(&format!("{role}: {content}\n"));
        }
        prompt.push_str("assistant:");
        return Ok(prompt);
    }
    let mut context = Map::new();
    context.insert("messages".into(), messages);
    context.insert("add_generation_prompt".into(), Value::Bool(true));
    if let Some(tools) = tools {
        context.insert("tools".into(), tools);
    }
    if let Some(bos) = state.tokenizer.bos_ids().first() {
        if let Ok(token) = state.tokenizer.decode(&[*bos], false) {
            context.insert("bos_token".into(), Value::String(token));
        }
    }
    if let Some(eos) = state.tokenizer.eos_ids().first() {
        if let Ok(token) = state.tokenizer.decode(&[*eos], false) {
            context.insert("eos_token".into(), Value::String(token));
        }
    }
    if let Some(kwargs) = kwargs {
        for (key, value) in kwargs {
            context.insert(key, value);
        }
    }
    let has_tools = context.get("tools").is_some_and(|t| t.as_array().is_some_and(|a| !a.is_empty()));
    let template = select_chat_template(&state.chat_template, &state.tool_chat_template, has_tools);
    let env = chat_environment();
    env.render_str(template, Value::Object(context))
        .map_err(|e| format!("chat template failed: {e}"))
}

fn normalize_messages(messages: &mut Value) -> Result<(), String> {
    for message in messages.as_array_mut().ok_or("messages must be an array")? {
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .ok_or("each message needs a role")?;
        if !matches!(
            role,
            "system" | "developer" | "user" | "assistant" | "tool" | "function"
        ) {
            return Err("unsupported message role".into());
        }
        match message.get("content") {
            None | Some(Value::Null)
                if role == "assistant" && message.get("tool_calls").is_some() =>
            {
                message["content"] = json!("");
            }
            Some(Value::String(_)) => {}
            Some(Value::Array(parts)) => {
                let mut content = String::new();
                for part in parts {
                    if part.get("type").and_then(Value::as_str) != Some("text") {
                        return Err("this fLLM model path supports text content; native image/audio inference is not yet implemented".into());
                    }
                    content.push_str(
                        part.get("text")
                            .and_then(Value::as_str)
                            .ok_or("text content part needs text")?,
                    );
                }
                message["content"] = json!(content);
            }
            _ => return Err("each message needs text content, or assistant tool_calls".into()),
        }
        if let Some(calls) = message.get_mut("tool_calls") {
            for call in calls.as_array_mut().ok_or("tool_calls must be an array")? {
                if let Some(arguments) = call
                    .get_mut("function")
                    .and_then(|f| f.get_mut("arguments"))
                {
                    if let Some(raw) = arguments.as_str() {
                        *arguments = serde_json::from_str(raw)
                            .map_err(|e| format!("tool arguments must be JSON: {e}"))?;
                    }
                }
            }
        }
    }
    Ok(())
}

/// OpenAI's `context_length_exceeded` reply, with the numbers a client needs to fix the request.
fn context_length_error(max_context: usize, prompt: usize, max_tokens: usize) -> Response {
    let (message, param) = if prompt >= max_context {
        (
            format!(
                "This model's maximum context length is {max_context} tokens. However, your prompt has {prompt} tokens. Please reduce the length of the messages or prompt."
            ),
            "messages",
        )
    } else {
        (
            format!(
                "This model's maximum context length is {max_context} tokens. However, you requested {} tokens ({prompt} in the prompt, {max_tokens} in the completion). Please reduce the length of the prompt or the number of completion tokens.",
                prompt + max_tokens
            ),
            "max_tokens",
        )
    };
    api_error_with(StatusCode::BAD_REQUEST, &message, Some("context_length_exceeded"), Some(param))
}

/// The admission queue (`--max-queue`) is full: 429 with a Retry-After that grows with the backlog.
fn queue_full(state: &AppState) -> Response {
    state.metrics.queue_rejections.fetch_add(1, Ordering::Relaxed);
    let waiting = state.metrics.slots_waiting.load(Ordering::Relaxed);
    let running = state.metrics.slots_running.load(Ordering::Relaxed).max(1);
    let retry_after = (1 + waiting / running).min(30);
    let mut response = api_error_with(
        StatusCode::TOO_MANY_REQUESTS,
        "the request queue is full (--max-queue); retry later",
        Some("queue_full"),
        None,
    );
    if let Ok(value) = retry_after.to_string().parse() {
        response.headers_mut().insert(axum::http::header::RETRY_AFTER, value);
    }
    response
}

// Axum responses are intentionally returned directly on this error-only path.
#[allow(clippy::result_large_err)]
// Eight arguments is a lot, but this is the one place where a request turns into a worker command; a struct would only move
// the same fields one level down.
#[allow(clippy::too_many_arguments)]
fn submit_constrained(
    state: &AppState,
    request_id: &str,
    prompt: Vec<i64>,
    max_tokens: usize,
    sampling: crate::sampling::SamplingParams,
    constraint: Option<llguidance::Matcher>,
    images: ImageOverrides,
    prefix_salt: u64,
) -> Result<GenerationRx, Response> {
    submit_request(state, request_id, prompt, max_tokens, sampling, constraint, images, prefix_salt, None, None, true)
}

#[allow(clippy::result_large_err, clippy::too_many_arguments)]
fn submit_request(
    state: &AppState,
    request_id: &str,
    prompt: Vec<i64>,
    max_tokens: usize,
    sampling: crate::sampling::SamplingParams,
    constraint: Option<llguidance::Matcher>,
    images: ImageOverrides,
    prefix_salt: u64,
    beam: Option<crate::beam::BeamParams>,
    caller_override: Option<Option<security::Caller>>,
    count_request: bool,
) -> Result<GenerationRx, Response> {
    submit_request_admitted(
        state,
        request_id,
        prompt,
        max_tokens,
        sampling,
        constraint,
        images,
        prefix_salt,
        beam,
        Admission { caller: caller_override, count_request, ..Admission::ordinary() },
    )
}

/// What admitted a request into this function: which Submit command it becomes is decided here,
/// in one place, so no route can bypass the diffusion check.
struct Admission {
    /// Diffusion request resolved by the caller (`None` for ordinary and Nemotron-autoregressive requests).
    diffusion: Option<(crate::diffusion_lm::DiffusionRequest, Vec<(bool, String)>)>,
    /// Stop strings for the diffusion job (the ordinary path carries them in the reply filter).
    stop_strings: Vec<String>,
    /// The caller explicitly resolved `diffusion_mode=autoregressive` for a Nemotron model (only
    /// the OpenAI path can); such a request takes the ordinary scheduler path by design.
    autoregressive: bool,
    /// Explicit caller overriding the task-local one (realtime runs its
    /// jobs outside the HTTP request task); `None` keeps the task-local.
    caller: Option<Option<security::Caller>>,
    /// Count this request's prompt tokens in the observability metrics
    /// (realtime guesses do not count until released).
    count_request: bool,
}

impl Admission {
    fn ordinary() -> Self {
        Admission { diffusion: None, stop_strings: Vec::new(), autoregressive: false, caller: None, count_request: true }
    }
}

/// `submit_constrained`, or a beam search when `beam` is given. This is the one place every
/// generation route passes through (OpenAI chat/completions, Anthropic, Responses, Ollama,
/// SGLang/TGI, llama.cpp completion/infill via the completions handler, batches via the chat
/// handler, the decision head, the thinking-budget continuation and the health probe), so the
/// diffusion decision lives here:
///
/// * a diffusion model in diffusion mode goes to `WorkerCommand::SubmitDiffusion` (refusing, with
///   400, everything the block loop cannot honour: grammar/logprobs/beam/best-of/penalties/...);
/// * a diffusion model in autoregressive mode (Nemotron only; SDAR is refused by validation)
///   takes the ordinary scheduler path like any causal model;
/// * anything else takes the ordinary path unchanged.
///
/// The `diffusion` admission is resolved by the caller that owns the request body (it alone can
/// read `diffusion_mode` and the fields above); callers without a body pass `Admission::ordinary()`
/// and a diffusion model then refuses them with 400 instead of silently running causal decoding
/// the docs forbid for it (the health probe excepted: it asks for one token and accepts either path).
#[allow(clippy::result_large_err, clippy::too_many_arguments)]
fn submit_request_admitted(
    state: &AppState,
    request_id: &str,
    prompt: Vec<i64>,
    max_tokens: usize,
    sampling: crate::sampling::SamplingParams,
    constraint: Option<llguidance::Matcher>,
    images: ImageOverrides,
    prefix_salt: u64,
    beam: Option<crate::beam::BeamParams>,
    admission: Admission,
) -> Result<GenerationRx, Response> {
    // A parallel group that is dead and being relaunched on the worker thread cannot read its
    // queue until it is back: refuse at once with 503 and Retry-After (like /health) instead of
    // queueing the request behind a worker that may wait minutes for a missing node to return.
    if state.metrics.group_restarting.load(Ordering::Relaxed) {
        let cause = state
            .metrics
            .group_dead_cause
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .unwrap_or_else(|| "parallel group restarting".to_owned());
        let after = state.metrics.restart_after_secs.load(Ordering::Relaxed).max(1);
        let mut response = api_error_with(
            StatusCode::SERVICE_UNAVAILABLE,
            &format!("the parallel group is restarting ({cause}); retry later"),
            Some("group_restarting"),
            None,
        );
        if let Ok(value) = after.to_string().parse() {
            response.headers_mut().insert(axum::http::header::RETRY_AFTER, value);
        }
        return Err(response);
    }
    if prompt.is_empty() {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "prompt must encode to at least one token",
        ));
    }
    if prompt.len().saturating_add(max_tokens) > state.max_context {
        return Err(context_length_error(state.max_context, prompt.len(), max_tokens));
    }
    if prompt
        .iter()
        .any(|id| *id < 0 || (*id as usize) >= state.tokenizer.vocab_size())
    {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "prompt token IDs are outside the model vocabulary",
        ));
    }
    if let Some(Ok(model)) = &state.decision {
        if let Some(message) = model.adapter_token_error(&prompt) {
            return Err(api_error(StatusCode::BAD_REQUEST, &message));
        }
    }
    if let Some(cfg) = state.diffusion.as_ref() {
        match &admission.diffusion {
            Some((req, features)) => {
                if let Err(error) = crate::diffusion_lm::generate::refuse_unsupported(cfg, req, &features.iter().map(|(on, name)| (*on, name.as_str())).collect::<Vec<_>>()) {
                    return Err(api_error(StatusCode::BAD_REQUEST, &error));
                }
                if let Some((_, name)) = features.iter().find(|(on, _)| *on) {
                    return Err(api_error(StatusCode::BAD_REQUEST, &diffusion_refusal(cfg, name)));
                }
                return submit_diffusion_request(state, request_id, prompt, max_tokens, &sampling, admission.stop_strings, req, features, prefix_salt);
            }
            None if !admission.autoregressive => {
                // No diffusion request was resolved for this call and none was explicitly
                // autoregressive: a route that cannot express diffusion must refuse a diffusion
                // model with 400 instead of silently running the causal one-token scheduler
                // (forbidden for SDAR, and not what Nemotron diffusion mode asks for).
                return Err(api_error(
                    StatusCode::BAD_REQUEST,
                    "this route cannot run block diffusion for this model; use /v1/chat/completions or /v1/completions (for Nemotron only, diffusion_mode=autoregressive takes the ordinary path)",
                ));
            }
            None => {
                // Explicit Nemotron-autoregressive: validation above (in the OpenAI path) refused
                // AR for every other family; run the ordinary path below.
            }
        }
    }
    let permit = state
        .admission
        .clone()
        .try_acquire_owned()
        .map_err(|_| queue_full(state))?;
    let caller = match &admission.caller {
        Some(Some(c)) => Some(c.clone()),
        Some(None) => None,
        None => security::current_caller(),
    };
    if let Some(caller) = &caller {
        // prompt tokens count against --rate-limit's token budget when the request is admitted, generated ones as they appear
        caller.stats.prompt_tokens.fetch_add(prompt.len() as u64, Ordering::Relaxed);
        if let Some(limiter) = &caller.limiter {
            limiter.charge_prompt_tokens(prompt.len());
        }
    }
    if admission.count_request {
        state.metrics.observability.prompt_tokens(prompt.len());
    }
    if let Some(caller) = &caller {
        tracing::debug!(request_id = %caller.request_id, engine_request = request_id, prompt_tokens = prompt.len(), max_tokens, "request admitted");
    }
    let (tx, rx) = tokio_mpsc::channel(256);
    let observation = state.metrics.observability.generation_with_prompt(prompt.len());
    let error = Arc::new(std::sync::Mutex::new(None));
    state.metrics.observability.queue();
    state
        .worker
        .send(WorkerCommand::Submit {
            request_id: request_id.into(),
            prompt,
            max_tokens,
            prefix_salt,
            media_hash: images.media_hash,
            media_items: images.media_item_hashes.clone(),
            sampling: Box::new(sampling),
            constraint: constraint.map(Box::new),
            images: Box::new(images),
            beam: beam.map(Box::new),
            output: GenerationTx {
                inner: tx,
                error: error.clone(),
                submitted: Instant::now(),
            },
        })
        .map_err(|_| {
            state.metrics.observability.dequeue();
            api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "model scheduler is unavailable",
            )
        })?;
    Ok(GenerationRx {
        observation,
        inner: rx,
        error,
        _permit: permit,
        caller: std::sync::Arc::new(std::sync::Mutex::new(caller)),
        generated: Arc::default(),
    })
}

/// An error the engine reported for a request it accepted: beam-search refusals are the client's to fix (400) or a matter of
/// waiting (503); anything else is ours. A request that exceeded its own `timeout` is 408, like every
/// other timeout in this server (the scheduler's deadline answers the same way through its finish event).
fn generation_error(message: &str) -> Response {
    let status = if message.starts_with(crate::beam::REFUSED) {
        StatusCode::BAD_REQUEST
    } else if message.starts_with(crate::beam::BUSY) || message.contains("parallel group is restarting") {
        StatusCode::SERVICE_UNAVAILABLE
    } else if message.contains("exceeded its timeout") {
        StatusCode::REQUEST_TIMEOUT
    } else {
        StatusCode::INTERNAL_SERVER_ERROR
    };
    api_error(status, message)
}

fn api_error(status: StatusCode, message: &str) -> Response {
    errors::openai(status, message, None, None)
}

/// An OpenAI error object with a machine-readable `code` and the offending request `param`.
fn api_error_with(status: StatusCode, message: &str, code: Option<&str>, param: Option<&str>) -> Response {
    errors::openai(status, message, code, param)
}

fn empty_openai_response(
    options: (bool, bool, &str, usize),
    id: &str,
    created: u64,
    model: &str,
    is_chat: bool,
    stream: bool,
    prompt_tokens: usize,
) -> Response {
    let (include_usage, logprobs, echo_text, n) = options;
    let mut choices = if is_chat && stream {
        json!([{"index":0,"delta":{},"finish_reason":"length","logprobs":null}])
    } else if is_chat {
        json!([{"index":0,"message":{"role":"assistant","content":""},"finish_reason":"length","logprobs":null}])
    } else {
        json!([{"index":0,"text":echo_text,"finish_reason":"length","logprobs":null}])
    };
    if logprobs {
        choices[0]["logprobs"] = if is_chat {
            json!({"content":[],"refusal":null})
        } else {
            empty_completion_logprobs()
        };
    }
    choices = json!((0..n)
        .map(|index| {
            let mut choice = choices[0].clone();
            choice["index"] = json!(index);
            choice
        })
        .collect::<Vec<_>>());
    let mut result = json!({"id":id,"object":if is_chat{if stream{"chat.completion.chunk"}else{"chat.completion"}}else{"text_completion"},"created":created,"model":model,"choices":choices,"usage":{"prompt_tokens":prompt_tokens,"completion_tokens":0,"total_tokens":prompt_tokens}});
    result["usage"] = openai_usage(prompt_tokens, 0, 0, 0);
    if stream {
        let mut usage_chunk = result.clone();
        usage_chunk["choices"] = json!([]);
        result.as_object_mut().map(|v| v.remove("usage"));
        Sse::new(async_stream::stream!{
            yield Ok::<Event,Infallible>(Event::default().data(result.to_string()));
            if include_usage { yield Ok::<Event,Infallible>(Event::default().data(usage_chunk.to_string())); }
            yield Ok::<Event,Infallible>(Event::default().data("[DONE]"));
        }).into_response()
    } else {
        Json(result).into_response()
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
fn iso_now() -> String {
    format!(
        "{}Z",
        chrono::DateTime::<chrono::Utc>::from(SystemTime::now())
            .to_rfc3339_opts(chrono::SecondsFormat::Millis, true)
            .trim_end_matches('Z')
    )
}

#[cfg(test)]
mod stop_filter_tests {
    use super::{parse_stop_strings, StopFilter};
    use serde_json::json;

    #[test]
    fn incomplete_utf8_does_not_leak_replacement_or_duplicate_text() {
        let mut filter = StopFilter::new(vec![]);
        assert_eq!(filter.update("Gr\u{fffd}", false).delta, "Gr");
        assert_eq!(filter.update("Grüße", false).delta, "üße");
        assert_eq!(filter.update("Grüße\u{fffd}", true).delta, "\u{fffd}");
    }

    #[test]
    fn stop_prefix_is_held_across_token_updates_and_never_emitted() {
        let mut filter = StopFilter::new(vec!["<END>".into()]);
        let first = filter.update("answer <EN", false);
        assert_eq!(first.delta, "answer ");
        assert!(!first.matched);
        let second = filter.update("answer <END> ignored", false);
        assert_eq!(second.delta, "");
        assert_eq!(filter.text(), "answer ");
        assert!(second.matched);
    }

    #[test]
    fn stop_at_the_current_end_matches_and_holds_nothing_back() {
        // a stop completed exactly at the end of the text so far matches even
        // though streaming would hold a possible stop prefix back
        let mut filter = StopFilter::new(vec!["!!".into()]);
        let first = filter.update("a!", false);
        assert_eq!(first.delta, "a");
        assert!(!first.matched);
        let second = filter.update("a!!", false);
        assert_eq!(second.delta, "");
        assert_eq!(filter.text(), "a");
        assert!(second.matched);
        // and a stop at the very start leaves no visible text
        let mut filter = StopFilter::new(vec!["!!".into()]);
        let update = filter.update("!!", false);
        assert_eq!(filter.text(), "");
        assert!(update.matched);
    }

    #[test]
    fn final_chunk_flushes_a_partial_stop_prefix() {
        let mut filter = StopFilter::new(vec!["<END>".into()]);
        let first = filter.update("answer <EN", false);
        assert_eq!(first.delta, "answer ");
        let final_update = filter.update("answer <EN", true);
        assert_eq!(final_update.delta, "<EN");
        assert_eq!(filter.text(), "answer <EN");
        assert!(!final_update.matched);
    }

    #[test]
    fn chooses_the_earliest_of_multiple_stop_strings() {
        let mut filter = StopFilter::new(vec!["STOP".into(), "END".into()]);
        let update = filter.update("aENDbSTOP", true);
        assert_eq!(filter.text(), "a");
        assert!(update.matched);
    }

    #[test]
    fn stop_matching_handles_unicode_boundaries() {
        let mut filter = StopFilter::new(vec!["✨done".into()]);
        let first = filter.update("ok✨", false);
        assert_eq!(first.delta, "ok");
        let second = filter.update("ok✨done!", false);
        assert_eq!(filter.text(), "ok");
        assert!(second.matched);
    }

    #[test]
    fn parser_accepts_string_or_string_array_and_rejects_other_values() {
        assert_eq!(
            parse_stop_strings(Some(&json!("END"))).unwrap(),
            vec!["END"]
        );
        assert_eq!(
            parse_stop_strings(Some(&json!(["END", "STOP"]))).unwrap(),
            vec!["END", "STOP"]
        );
        assert!(parse_stop_strings(Some(&json!(["END", 3]))).is_err());
        assert!(parse_stop_strings(Some(&json!(true))).is_err());
    }
}

#[cfg(test)]
mod chat_template_tests {
    use super::*;

    #[test]
    fn tool_history_and_text_parts_are_normalized_without_losing_media() {
        let mut messages = json!([{"role":"assistant","tool_calls":[{"function":{"name":"weather","arguments":"{\"city\":\"Berlin\"}"}}]},
            {"role":"user","content":[{"type":"text","text":"Hi"},{"type":"text","text":" there"}]}]);
        normalize_messages(&mut messages).unwrap();
        assert_eq!(
            messages[0]["tool_calls"][0]["function"]["arguments"]["city"],
            "Berlin"
        );
        assert_eq!(messages[1]["content"], "Hi there");
        assert!(normalize_messages(&mut json!([{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:x"}}]}])).is_err());
    }

    #[tokio::test]
    async fn bounded_output_reports_backpressure_and_disconnect() {
        let (inner, receiver) = tokio_mpsc::channel(2);
        let error = Arc::new(std::sync::Mutex::new(None));
        let sender = GenerationTx {
            inner,
            error: error.clone(),
            submitted: Instant::now(),
        };
        let permit = Arc::new(tokio::sync::Semaphore::new(1))
            .acquire_owned()
            .await
            .unwrap();
        let mut receiver = GenerationRx {
            inner: receiver,
            error,
            observation: Arc::new(crate::metrics::Metrics::new()).generation(),
            _permit: permit,
            caller: std::sync::Arc::new(std::sync::Mutex::new(None)),
            generated: Arc::default(),
        };
        assert!(sender.send(Err("first".into())).is_ok());
        assert!(sender.send(Err("second".into())).is_ok());
        assert!(sender
            .send_with_timeout(Err("overflow".into()), std::time::Duration::from_millis(10))
            .is_err());
        drop(sender);
        assert_eq!(receiver.recv().await.unwrap().unwrap_err(), "first");
        assert_eq!(receiver.recv().await.unwrap().unwrap_err(), "second");
        assert!(receiver
            .recv()
            .await
            .unwrap()
            .unwrap_err()
            .contains("buffer is full"));
        assert!(receiver.recv().await.is_none());

        let (inner, mut rx) = tokio_mpsc::channel(1);
        let sender = GenerationTx {
            inner,
            error: Arc::new(std::sync::Mutex::new(None)),
            submitted: Instant::now(),
        };
        assert!(sender.send(Err("queued".into())).is_ok());
        let sender_thread = sender.clone();
        let handle = thread::spawn(move || sender_thread.send(Err("retried".into())));
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        assert_eq!(rx.recv().await.unwrap().unwrap_err(), "queued");
        assert!(handle.join().unwrap().is_ok());
        assert_eq!(rx.recv().await.unwrap().unwrap_err(), "retried");

        let (inner, receiver) = tokio_mpsc::channel(1);
        let sender = GenerationTx {
            inner,
            error: Arc::new(std::sync::Mutex::new(None)),
            submitted: Instant::now(),
        };
        drop(receiver);
        assert!(sender.is_closed());
        assert!(sender.send(Err("closed".into())).is_err());
    }

    #[test]
    fn generation_tags_become_noop_blocks_and_keep_whitespace_control() {
        let template = "a{%- generation -%}b{% endgeneration %}c{%- endgeneration %}";
        let normalized = normalize_chat_template(template);
        assert_eq!(normalized, "a{%- if true -%}b{% endif %}c{%- endif %}");
        assert_eq!(
            normalize_chat_template("{% if x %}y{% endif %}"),
            "{% if x %}y{% endif %}"
        );
    }

    #[test]
    fn tool_use_template_is_chosen_only_with_tools() {
        assert_eq!(select_chat_template("D", "T", true), "T");
        assert_eq!(select_chat_template("D", "T", false), "D");
        assert_eq!(select_chat_template("D", "", true), "D");
    }

    #[test]
    fn hostile_chat_template_returns_err_cleanly() {
        let hostile = "{% set ns = namespace(n=0) %}{% for fm in messages %}{% set ns.n = ns %}{{ ns.n }}{% endfor %}";
        let res = render_template_for_fuzz(hostile, &json!([{"role": "user", "content": "hello"}]));
        assert!(res.is_err());
        let err = res.unwrap_err();
        assert!(err.contains("cyclic") || err.contains("self-referential"));

        let deep = "(".repeat(65) + &")".repeat(65);
        assert!(validate_chat_template(&deep).is_err());
    }

    #[test]
    fn counting_with_a_namespace_attribute_is_not_a_cycle() {
        let counting = "{% set ns = namespace(n=0, r='') %}{% set ns.n = ns.n + 1 %}{%- set ns.r = ns.r + part.get('x') -%}";
        assert!(validate_chat_template(counting).is_ok());
        assert!(validate_chat_template("{% set ns.n = [ns] %}").is_err());
    }

    #[test]
    fn python_style_helpers_work_in_templates() {
        let env = chat_environment();
        let out = env
            .render_str(
                "{{ 'a b  c'.split()|join('-') }}|{{ 'x\n\n'.rstrip('\n') }}|{{ {'k': [1, 2]}|tojson }}",
                Value::Null,
            )
            .unwrap();
        assert_eq!(out, "a-b-c|x|{\"k\": [1, 2]}");
        let err = env
            .render_str("{{ raise_exception('nope') }}", Value::Null)
            .unwrap_err();
        assert!(err.to_string().contains("nope"));
    }

    #[test]
    fn incomplete_characters_are_held_back_while_streaming() {
        assert_eq!(hold_incomplete_utf8("ok \u{FFFD}", false), "ok ");
        assert_eq!(hold_incomplete_utf8("ok \u{FFFD}", true), "ok \u{FFFD}");
        let spec = ReasoningSpec::from_prompt("x<ifm|think>\n");
        let early = spec.split_views(hold_incomplete_utf8("thinking \u{FFFD}", false), false);
        let late = spec.split_views(
            hold_incomplete_utf8("thinking \u{1F3AE} done", false),
            false,
        );
        assert!(late.reasoning.starts_with(&early.reasoning));
    }

    #[test]
    fn reasoning_split_for_prompts_that_open_the_think_block() {
        let spec = ReasoningSpec::from_prompt("<|ifm|im_start|>assistant\n<ifm|think>\n");
        // The prompt opened the block, so the first text already is reasoning.
        assert!(spec.split_views("so far", false).reasoning_found);
        let parts = spec.split_views("Let me think.\n</ifm|think>\n391", true);
        assert_eq!(parts.reasoning, "Let me think.");
        assert_eq!(parts.content, "391");
        // still thinking: a partial closing tag is held back
        let parts = spec.split_views("Step one\n</ifm|th", false);
        assert_eq!(parts.reasoning, "Step one");
        assert_eq!(parts.content, "");
        let parts = spec.split_views("cut off while thinking", true);
        assert_eq!(parts.reasoning, "cut off while thinking");
        assert_eq!(parts.content, "");
    }

    #[test]
    fn reasoning_split_when_the_model_opens_the_tag_itself() {
        let spec = ReasoningSpec::from_prompt("<|im_start|>assistant\n");
        let parts = spec.split_views("<think>\nhmm\n</think>\n\nAnswer", true);
        assert_eq!(
            (parts.reasoning.as_str(), parts.content.as_str()),
            ("hmm", "Answer")
        );
        let plain = spec.split_views("No thinking here", true);
        assert!(!plain.reasoning_found);
        assert_eq!(plain.content, "No thinking here");
        let closed = ReasoningSpec::from_prompt("x<think>\n\n</think>\n\n");
        assert!(!closed.split_views("Answer", true).reasoning_found);
    }

    #[test]
    fn a_prompt_that_opens_the_reasoning_block_is_closed_for_constrained_replies() {
        // Qwen3-Thinking-2507 / DeepSeek-R1 style: the template writes the opening tag itself
        let mut prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n".to_owned();
        let spec = ReasoningSpec::from_prompt(&prompt);
        assert!(close_open_reasoning(&mut prompt, &spec));
        assert!(prompt.ends_with("<think>\n\n</think>\n\n"), "{prompt:?}");
        let closed = ReasoningSpec::from_prompt(&prompt);
        assert!(!closed.starts_in_reasoning());
        // nothing to close when the prompt did not open a block, or the block is closed already
        let mut plain = "<|im_start|>assistant\n".to_owned();
        let spec = ReasoningSpec::from_prompt(&plain);
        assert!(!close_open_reasoning(&mut plain, &spec));
        assert_eq!(plain, "<|im_start|>assistant\n");
        assert!(!close_open_reasoning(&mut prompt, &closed));
    }
}

#[cfg(test)]
mod openai_field_tests {
    use super::*;
    #[test]
    fn grammar_control_marker_is_not_a_probability_byte() {
        use llguidance::toktrie::{TokRxInfo, TokTrie};
        let trie = TokTrie::from(
            &TokRxInfo::new(3, 2),
            &[b"a".to_vec(), vec![0xc3], b"\xff</think>".to_vec()],
        );
        assert_eq!(probability_token_bytes(&trie, 0), b"a");
        assert_eq!(probability_token_bytes(&trie, 1), &[0xc3]);
        assert_eq!(probability_token_bytes(&trie, 2), b"</think>");
    }
    #[test]
    fn stop_strings_before_minimum_do_not_stop_retroactively() {
        let mut filter = StopFilter::new(vec!["END".into()]);
        assert!(!filter.update_with_minimum("END", false, false).matched);
        assert!(!filter.update_with_minimum("END ok", false, true).matched);
        assert!(
            filter
                .update_with_minimum("END ok END", false, true)
                .matched
        );
        assert_eq!(filter.text(), "END ok ");
    }
    #[test]
    fn validate_logprobs_and_stop_controls() {
        let mut p = crate::sampling::SamplingParams::default();
        assert!(openai_sampling_controls(
            &json!({"logprobs":true,"top_logprobs":20,"min_tokens":2,"stop_token_ids":[1,2]}),
            true,
            8,
            4,
            &mut p
        )
        .is_ok());
        assert_eq!(p.logprobs, Some(20));
        for body in [
            json!({"top_logprobs":21,"logprobs":true}),
            json!({"top_logprobs":1}),
            json!({"stop_token_ids":[8]}),
            json!({"ignore_eos":"yes"}),
        ] {
            assert!(openai_sampling_controls(&body, true, 8, 4, &mut p).is_err());
        }
        // id_slot: -1 assigns, 0..4 pin, anything else (and anything below -1) is refused
        let mut p = crate::sampling::SamplingParams::default();
        assert!(openai_sampling_controls(&json!({"id_slot": -1}), false, 8, 4, &mut p).is_ok());
        assert_eq!(p.slot_hint, None);
        assert!(openai_sampling_controls(&json!({"id_slot": 3}), false, 8, 4, &mut p).is_ok());
        assert_eq!(p.slot_hint, Some(3));
        for body in [json!({"id_slot": 4}), json!({"id_slot": 1000}), json!({"id_slot": -2})] {
            assert!(openai_sampling_controls(&body, false, 8, 4, &mut p).is_err(), "{body}");
        }
    }
    #[test]
    fn visible_logprobs_exclude_hidden_and_partial_tokens() {
        let mut p = VisibleLogprobs {
            raw: b"secretOKSTOP".to_vec(),
            records: vec![
                (
                    0,
                    6,
                    json!({"token":"secret","logprob":-1.0,"top_logprobs":[]}),
                    false,
                ),
                (
                    6,
                    8,
                    json!({"token":"OK","logprob":-2.0,"top_logprobs":[]}),
                    false,
                ),
                (
                    8,
                    12,
                    json!({"token":"STOP","logprob":-3.0,"top_logprobs":[]}),
                    false,
                ),
            ],
            hidden: std::collections::HashSet::new(),
        };
        let lp = p.take("OK", true, 0);
        assert_eq!(lp["content"].as_array().unwrap().len(), 1);
        assert_eq!(lp["content"][0]["token"], "OK");
        assert_eq!(p.take("OK", true, 0)["content"], json!([]));
    }
    /// `ignore_eos` lets a model write `<|endoftext|>` and go on; the text leaves it out.
    #[test]
    fn a_control_token_inside_the_answer_keeps_the_logprobs_of_the_others() {
        let entry = |t: &str| json!({"token": t, "logprob": -1.0, "top_logprobs": []});
        let answer = || VisibleLogprobs {
            raw: b"one<eos> two".to_vec(),
            records: vec![(0, 3, entry("one"), false), (3, 8, entry("<eos>"), false), (8, 12, entry(" two"), false)],
            hidden: std::collections::HashSet::from([1]),
        };
        let lp = answer().take("one two", false, 0);
        assert_eq!((&lp["tokens"], &lp["text_offset"]), (&json!(["one", " two"]), &json!([0, 3])));
        // streamed: each piece on its own, nothing twice
        let mut p = answer();
        assert_eq!(p.take("one", false, 0)["tokens"], json!(["one"]));
        assert_eq!(p.take("one two", false, 0)["tokens"], json!([" two"]));
        // a control token kept in the text (a reasoning or call marker) is found as it stands
        assert_eq!(answer().take("one<eos> two", false, 0)["tokens"], json!(["one", "<eos>", " two"]));
    }
    #[test]
    fn logprobs_keep_the_first_token_when_its_leading_space_is_not_shown() {
        let entry = |t: &str| json!({"token": t, "logprob": -1.0, "top_logprobs": []});
        let mut p = VisibleLogprobs {
            raw: b" Once upon".to_vec(),
            records: vec![(0, 5, entry(" Once"), false), (5, 10, entry(" upon"), false)],
            hidden: std::collections::HashSet::new(),
        };
        assert_eq!(p.take("Once", false, 0)["text_offset"], json!([0]));
        let rest = p.take("Once upon", false, 0);
        assert_eq!((&rest["tokens"], &rest["text_offset"]), (&json!([" upon"]), &json!([4])));
        // hidden text that shares a token with the answer stays hidden
        let mut p = VisibleLogprobs { raw: b"xOK".to_vec(), records: vec![(0, 3, entry("xOK"), false)], hidden: std::collections::HashSet::new() };
        assert_eq!(p.take("OK", false, 0)["tokens"], json!([]));
        // the same token in a completion, where the leading space IS shown: the records
        // carry the literal SentencePiece bytes and the visible text keeps the space, so
        // offsets count from the space and nothing is dropped or doubled
        let mut p = VisibleLogprobs {
            raw: b" Once upon".to_vec(),
            records: vec![(0, 5, entry(" Once"), false), (5, 10, entry(" upon"), false)],
            hidden: std::collections::HashSet::new(),
        };
        let first = p.take(" Once", false, 0);
        assert_eq!((&first["tokens"], &first["text_offset"]), (&json!([" Once"]), &json!([0])));
        let rest = p.take(" Once upon", false, 0);
        assert_eq!((&rest["tokens"], &rest["text_offset"]), (&json!([" upon"]), &json!([5])));
    }
    #[test]
    fn completion_offsets_follow_unicode_characters_and_include_sampled_token() {
        let mut p = VisibleLogprobs {
            raw: vec![0xc3, 0xa9, b'x'],
            records: vec![
                (
                    0,
                    1,
                    json!({"token":"first-byte","logprob":-1.0,"top_logprobs":[]}),
                    false,
                ),
                (
                    1,
                    2,
                    json!({"token":"second-byte","logprob":-2.0,"top_logprobs":[]}),
                    false,
                ),
                (
                    2,
                    3,
                    json!({"token":"x","logprob":-3.0,"top_logprobs":[{"token":"y","logprob":-0.5}]}),
                    false,
                ),
            ],
            hidden: std::collections::HashSet::new(),
        };
        let lp = p.take("\u{e9}x", false, 4);
        assert_eq!(lp["text_offset"], json!([4, 4, 5]));
        assert_eq!(lp["top_logprobs"][2]["x"], -3.0);
        assert_eq!(lp["top_logprobs"][2]["y"], -0.5);
        let mut sampling = crate::sampling::SamplingParams::default();
        assert!(openai_sampling_controls(&json!({"logprobs":6}), false, 8, 4, &mut sampling).is_err());
    }
    #[test]
    fn usage_details_are_bounded_by_totals() {
        let u = openai_usage(4, 3, 99, 10);
        assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 4);
        assert_eq!(u["completion_tokens_details"]["reasoning_tokens"], 3);
    }

    #[test]
    fn chat_text_drops_the_trailing_end_of_turn_token() {
        // RWKV chat: the blank-line token ends the answer and must not appear in its text;
        // a raw completion keeps it.
        let mut tokens: Vec<String> = (0..300).map(|i| format!("t{i}")).collect();
        tokens[0] = "<s>".into();
        tokens[261] = "\n\n".into();
        tokens[262] = " Green".into();
        tokens[263] = ".".into();
        let metadata = serde_json::from_value(json!({
            "tokenizer.ggml.model": "rwkv",
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.token_type": tokens.iter().enumerate().map(|(i, _)| if i == 0 { 3 } else { 1 }).collect::<Vec<i32>>(),
            "tokenizer.ggml.eos_token_id": 0,
            "tokenizer.ggml.eot_token_id": 261,
            "tokenizer.ggml.add_bos_token": false,
        })).unwrap();
        let bundle = TokenizerBundle::from_metadata_for_test(&metadata).unwrap();
        let ids = [262u32, 263, 261];
        assert_eq!(decode_reply_text(&bundle, &ids, None, false).unwrap(), " Green.", "chat text drops the end-of-turn token");
        assert_eq!(decode_reply_text(&bundle, &ids, None, true).unwrap(), " Green.\n\n", "completion text keeps it");
    }

    #[test]
    fn chat_eot_stop_obeys_ignore_eos_on_both_routes() {
        // Both the OpenAI path (openai_generate_pp) and the Ollama path (ollama_generate_inner) add
        // the chat-only end-of-turn token through add_chat_eot_stops; ignore_eos must switch it off
        // on both, or bench-serve/bench-agent/calibrate would measure short answers on RWKV.
        let mut sampling = crate::sampling::SamplingParams::default();
        add_chat_eot_stops(&mut sampling, &[261], false);
        assert_eq!(sampling.stop_token_ids, vec![261], "chat stops at the end-of-turn token");
        let mut sampling = crate::sampling::SamplingParams { ignore_eos: true, ..Default::default() };
        let ignore_eos = sampling.ignore_eos;
        add_chat_eot_stops(&mut sampling, &[261], ignore_eos);
        assert!(sampling.stop_token_ids.is_empty(), "ignore_eos switches the chat stop off");
        // a user-named stop id still survives ignore_eos (sampling.rs rule, unchanged)
        let mut sampling = crate::sampling::SamplingParams { ignore_eos: true, stop_token_ids: vec![42], ..Default::default() };
        let ignore_eos = sampling.ignore_eos;
        add_chat_eot_stops(&mut sampling, &[261], ignore_eos);
        assert_eq!(sampling.stop_token_ids, vec![42]);
    }
}



/// `fllm-rs amd-npu serve --register`: lists the FastFlowLM server of the command line in the Studio as the provider "AMD NPU (FastFlowLM)".
pub fn amd_npu_register(tag: &str, base_url: &str) -> Result<(), String> {
    api::amd_npu::register_for_cli(base_url, tag)
}

/// The end of `fllm-rs amd-npu serve --register`.
pub fn amd_npu_unregister() {
    api::amd_npu::unregister_for_cli();
}
