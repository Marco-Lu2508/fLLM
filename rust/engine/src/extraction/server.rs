//! Extraction HTTP serving: `POST /v1/extract` plus `POST /v1/systemone`
//! (classifications only) for span GLiNER2 models, and the Hub/local
//! resolution used by `fllm-rs --model fastino/gliner2-base-v1`.
//!
//! The requests go through [`super::queue`]: the texts of the open requests are computed in turn, and a panic
//! in the pipeline is answered to its request as a 500 while the server keeps running. In the async handler a
//! panic would unwind into the connection task and drop the connection without a response.
use super::pipeline::{self, Options as PipeOptions};
use super::queue::{Failure, Queue};
use super::schema::{self, ParsedSchema};
use super::types::ExtractionModel;
use crate::server::ServerConfig;
use axum::{
    extract::{rejection::JsonRejection, DefaultBodyLimit, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn err_resp(status: StatusCode, msg: &str) -> Response {
    (
        status,
        Json(json!({"error": {"message": msg, "type": if status.is_server_error() { "server_error" } else { "invalid_request_error" }}})),
    )
        .into_response()
}

struct ExtractState {
    name: String,
    limits: Limits,
    queue: Arc<ModelQueue>,
    context: usize,
}

pub(super) type ModelQueue = Queue<Work, Part>;

/// What a request wants from the model.
pub(super) enum Work {
    /// One unit per text.
    Extract { texts: Vec<String>, parsed: ParsedSchema, opts: PipeOptions },
    /// One unit.
    Questions { text: String, parsed: ParsedSchema, questions: Vec<(String, QuestionV)> },
}

pub(super) enum Part {
    /// The result of a text and the number of its tokens.
    Text(Value, usize),
    Questions(Vec<Vec<f64>>),
}

fn run_unit(model: &ExtractionModel, work: &Work, index: usize, cancelled: &AtomicBool) -> Result<Part, String> {
    match work {
        Work::Extract { texts, parsed, opts } => {
            pipeline::extract_one_cancelled(model, &texts[index], parsed, opts, Some(cancelled)).map(|(value, tokens)| Part::Text(value, tokens))
        }
        Work::Questions { text, parsed, questions } => question_probs(model, text, parsed, questions, cancelled).map(Part::Questions),
    }
}

/// How long a request that is almost done may still run when the server ends.
const FINISH: std::time::Duration = std::time::Duration::from_secs(1);

/// Sets `flag` when dropped: the awaiting future holds it, so a disconnect
/// (future dropped) cancels the queued/running job.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

impl ExtractState {
    async fn submit(&self, work: Work, units: usize) -> Result<Vec<Part>, (StatusCode, String)> {
        let cancelled = Arc::new(AtomicBool::new(false));
        let _guard = CancelOnDrop(cancelled.clone());
        let answer = match self.queue.submit(work, units, cancelled) {
            Ok(receive) => receive.await.unwrap_or_else(|_| Err(Failure::Failed("extraction worker failed".into()))),
            Err(failure) => Err(failure),
        };
        answer.map_err(|failure| match failure {
            Failure::Stopping => (StatusCode::SERVICE_UNAVAILABLE, "the server is shutting down; the request was not finished".to_owned()),
            Failure::Cancelled => (StatusCode::INTERNAL_SERVER_ERROR, "extraction cancelled".to_owned()),
            Failure::Failed(error) => (StatusCode::INTERNAL_SERVER_ERROR, error),
        })
    }

    /// The results in the order of the texts, and the number of encoded tokens.
    async fn submit_extract(&self, texts: Vec<String>, parsed: ParsedSchema, opts: PipeOptions) -> Result<(Vec<Value>, usize), (StatusCode, String)> {
        let units = texts.len();
        let mut data = Vec::with_capacity(units);
        let mut tokens = 0;
        for part in self.submit(Work::Extract { texts, parsed, opts }, units).await? {
            if let Part::Text(value, used) = part {
                data.push(value);
                tokens += used;
            }
        }
        Ok((data, tokens))
    }

    async fn submit_systemone(&self, text: String, parsed: ParsedSchema, questions: Vec<(String, QuestionV)>) -> Result<Vec<Vec<f64>>, (StatusCode, String)> {
        match self.submit(Work::Questions { text, parsed, questions }, 1).await?.pop() {
            Some(Part::Questions(rows)) => Ok(rows),
            _ => Err((StatusCode::INTERNAL_SERVER_ERROR, "extraction worker gave no answer".to_owned())),
        }
    }
}

struct Limits {
    max_inputs: usize,
    max_chars: usize,
}

impl Limits {
    fn from_env() -> Self {
        let number = |key: &str, default: usize| {
            std::env::var(key).ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v > 0).unwrap_or(default)
        };
        Self {
            max_inputs: number("FLLM_EXTRACT_MAX_INPUTS", 32),
            max_chars: number("FLLM_EXTRACT_MAX_CHARS", 200_000),
        }
    }
}

fn text_of(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Null => Some(String::new()),
        Value::Bool(b) => Some(if *b { "True".into() } else { "False".into() }),
        Value::Number(n) => Some(n.to_string()),
        _ => Some(v.to_string()),
    }
}

fn check_model(state: &ExtractState, body: &Value) -> Result<(), String> {
    if body.get("model").is_some_and(|m| m.as_str() != Some(state.name.as_str())) {
        return Err("requested model is not loaded".into());
    }
    Ok(())
}

fn extract_opts(body: &Value) -> Result<PipeOptions, String> {
    let mut opts = PipeOptions::default();
    if let Some(t) = body.get("threshold") {
        opts.threshold = t.as_f64().filter(|f| (0.0..=1.0).contains(f)).ok_or("threshold must be a number in [0, 1]")? as f32;
    }
    if let Some(p) = body.get("overlap_policy").filter(|v| !v.is_null()) {
        let s = p.as_str().ok_or("overlap_policy must be text")?;
        let canon = match s.trim().to_lowercase().replace('-', "_").as_str() {
            "allow" | "all" | "none" => "allow",
            "nested" | "allow_nested" => "nested",
            "flat" | "disallow" | "no_overlap" | "non_overlapping" => "disallow",
            "longest" | "keep_longest" => "longest",
            other => return Err(format!("unknown overlap_policy {other:?}; expected one of: allow, nested, flat/disallow, longest")),
        };
        opts.overlap_policy = Some(canon.to_owned());
    }
    if let Some(c) = body.get("chunk_size") {
        opts.chunk_size = c.as_u64().filter(|&n| n > 0).ok_or("chunk_size must be a positive integer")? as usize;
    }
    if let Some(c) = body.get("chunk_overlap") {
        opts.chunk_overlap = c.as_u64().ok_or("chunk_overlap must be a non-negative integer")? as usize;
    }
    if opts.chunk_overlap >= opts.chunk_size {
        return Err("chunk_overlap must be smaller than chunk_size".into());
    }
    Ok(opts)
}

fn texts_of(body: &Value, limits: &Limits) -> Result<Vec<String>, String> {
    let v = body.get("text").or_else(|| body.get("input")).ok_or("text or input is required")?;
    let texts: Vec<String> = match v {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => {
            if a.is_empty() {
                return Err("text array must not be empty".into());
            }
            let mut out = Vec::new();
            for x in a {
                out.push(x.as_str().ok_or("text array must contain only strings")?.to_owned());
            }
            out
        }
        _ => return Err("text must be a string or an array of strings".into()),
    };
    if texts.len() > limits.max_inputs {
        return Err(format!("at most {} texts per request", limits.max_inputs));
    }
    for t in &texts {
        if t.chars().count() > limits.max_chars {
            return Err(format!("each text must be at most {} characters", limits.max_chars));
        }
    }
    Ok(texts)
}

async fn extract(State(state): State<Arc<ExtractState>>, body: Result<Json<Value>, JsonRejection>) -> Response {
    let body = match body {
        Ok(Json(b)) => b,
        Err(e) => return err_resp(e.status(), &e.body_text()),
    };
    if let Err(m) = check_model(&state, &body) {
        return err_resp(StatusCode::BAD_REQUEST, &m);
    }
    let schema_v = body.get("schema").cloned().unwrap_or(Value::Null);
    let parsed = match schema::parse_schema(&schema_v) {
        Ok(p) => p,
        Err(m) => return err_resp(StatusCode::BAD_REQUEST, &m),
    };
    let opts = match extract_opts(&body) {
        Ok(o) => o,
        Err(m) => return err_resp(StatusCode::BAD_REQUEST, &m),
    };
    let texts = match texts_of(&body, &state.limits) {
        Ok(t) => t,
        Err(m) => return err_resp(StatusCode::BAD_REQUEST, &m),
    };
    match state.submit_extract(texts, parsed, opts).await {
        Ok((data, prompt_tokens)) => Json(json!({
            "object": "list",
            "model": state.name,
            // prompt_tokens counts the encoded subword tokens of every
            // encoder call (schema prompt plus text, choices prefix and
            // chunk overlaps included); see docs/server-api.md.
            "data": data,
            "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
        }))
        .into_response(),
        Err((status, m)) => err_resp(status, &m),
    }
}

// ---------- /v1/systemone over classifications ----------

fn parse_questions_v(body: &Value) -> Result<(String, Vec<(String, QuestionV)>), String> {
    let state_v = body.get("state").ok_or("\"state\" must be provided")?;
    if state_v.is_null() {
        return Err("\"state\" must be provided".into());
    }
    for key in ["files", "images", "audio", "videos"] {
        if body.get(key).is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|a| !a.is_empty())) {
            return Err(format!("\"{key}\" is not supported yet: this server answers questions about text"));
        }
    }
    for key in ["score_readout", "abstain_below", "set_size"] {
        if body.get(key).is_some_and(|v| !v.is_null()) {
            return Err(format!("\"{key}\" is not supported by this model"));
        }
    }
    let map = body.get("questions").and_then(Value::as_object).filter(|m| !m.is_empty())
        .ok_or("\"questions\" must be a non-empty object")?;
    if map.len() > 512 {
        return Err("at most 512 questions per request".into());
    }
    let mut out = Vec::new();
    for (id, q) in map {
        out.push((id.clone(), parse_question_v(id, q)?));
    }
    Ok((text_of(state_v).ok_or("\"state\" must be provided")?, out))
}

#[derive(Clone)]
pub(super) struct QuestionV {
    kind: String,
    instructions: String,
    options: Vec<(String, String)>, // key, description ("" if none)
}

fn parse_question_v(id: &str, q: &Value) -> Result<QuestionV, String> {
    let fail = |m: &str| format!("questions.{id}: {m}");
    let fields = q.as_object().ok_or_else(|| fail("must be an object"))?;
    let instructions_v = fields.get("instructions").filter(|v| !v.is_null())
        .ok_or_else(|| fail("\"instructions\" must be provided"))?;
    let instructions = text_of(instructions_v).ok_or_else(|| fail("\"instructions\" must be text"))?;
    for unsupported in ["multiple", "range", "step", "max"] {
        if fields.get(unsupported).is_some_and(|v| !v.is_null() && *v != json!(false)) {
            return Err(fail(&format!("\"{unsupported}\" is not supported by this model")));
        }
    }
    let criteria = fields.get("criteria").cloned().unwrap_or(Value::Null);
    let ty = fields.get("type").and_then(Value::as_str).unwrap_or("");
    match ty {
        "choice" => {
            let map = criteria.as_object().filter(|m| !m.is_empty())
                .ok_or_else(|| fail("\"criteria\" must be a non-empty object"))?;
            let mut options = Vec::new();
            for (k2, v2) in map {
                options.push((k2.clone(), if v2.is_null() { String::new() } else { text_of(v2).unwrap_or_default() }));
            }
            Ok(QuestionV { kind: "choice".into(), instructions, options })
        }
        "score" => {
            let arr = criteria.as_array().filter(|a| (2..=10).contains(&a.len()))
                .ok_or_else(|| fail("\"criteria\" must be an array of 2 to 10 levels"))?;
            let mut options = Vec::new();
            for (i, v2) in arr.iter().enumerate() {
                options.push((i.to_string(), text_of(v2).unwrap_or_default()));
            }
            Ok(QuestionV { kind: "score".into(), instructions, options })
        }
        "noul" => {
            if !criteria.is_null() && !criteria.is_object() {
                return Err(fail("\"criteria\" must be an object"));
            }
            let describe = |key: &str| -> String {
                criteria.get(key).and_then(text_of).unwrap_or_default()
            };
            Ok(QuestionV {
                kind: "noul".into(),
                instructions,
                options: vec![("false".into(), describe("false")), ("true".into(), describe("true"))],
            })
        }
        _ => Err(fail("\"type\" must be one of: choice, score, noul")),
    }
}

fn choice_confidence(probs: &[f64]) -> f64 {
    if probs.len() < 2 {
        return 1.0;
    }
    let uniform = 1.0 / probs.len() as f64;
    let max = probs.iter().copied().fold(0.0, f64::max);
    ((max - uniform) / (1.0 - uniform)).max(0.0)
}

fn score_confidence(probs: &[f64]) -> f64 {
    let n = probs.len();
    if n < 2 {
        return 1.0;
    }
    let mode = (0..n).fold(0, |best, i| if probs[i] > probs[best] { i } else { best });
    let distance: f64 = probs.iter().enumerate().map(|(i, p)| p * i.abs_diff(mode) as f64).sum();
    let uniform: f64 = (0..n).map(|i| (i as f64 - (n - 1) as f64 / 2.0).abs() / n as f64).sum();
    (1.0 - distance / uniform).max(0.0)
}

async fn systemone(State(state): State<Arc<ExtractState>>, body: Result<Json<Value>, JsonRejection>) -> Response {
    let body = match body {
        Ok(Json(b)) => b,
        Err(e) => return err_resp(e.status(), &e.body_text()),
    };
    if let Err(m) = check_model(&state, &body) {
        return err_resp(StatusCode::BAD_REQUEST, &m);
    }
    if body.get("stream").and_then(Value::as_bool) == Some(true) {
        return err_resp(StatusCode::BAD_REQUEST, "streaming is not supported: a decision is one answer");
    }
    let (state_text, questions) = match parse_questions_v(&body) {
        Ok(v) => v,
        Err(m) => return err_resp(StatusCode::BAD_REQUEST, &m),
    };
    // One classification task per question: task = instructions, labels = options
    // (descriptions become label descriptions), single-label.
    for (id, q) in &questions {
        if q.options.len() < 2 {
            return err_resp(StatusCode::BAD_REQUEST, &format!("questions.{id}: at least two options are required"));
        }
    }
    let mut schema_json = serde_json::Map::new();
    let mut cls_list: Vec<Value> = Vec::new();
    for (_, q) in &questions {
        let mut item = serde_json::Map::new();
        item.insert("task".into(), json!(q.instructions));
        if q.options.iter().any(|(_, d)| !d.is_empty()) {
            let mut m = serde_json::Map::new();
            for (k2, d) in &q.options {
                m.insert(k2.clone(), json!(d));
            }
            item.insert("labels".into(), Value::Object(m));
        } else {
            item.insert("labels".into(), json!(q.options.iter().map(|(k2, _)| k2.clone()).collect::<Vec<_>>()));
        }
        cls_list.push(Value::Object(item));
    }
    schema_json.insert("classifications".into(), Value::Array(cls_list));
    let parsed = match schema::parse_schema(&Value::Object(schema_json)) {
        Ok(p) => p,
        Err(m) => return err_resp(StatusCode::BAD_REQUEST, &m),
    };
    // Duplicate instructions collapse to one task in python's _resolve (longest task
    // wins) but probabilities are identical; we run the classification head directly
    // per question instead of via extract to keep order and duplicates right.
    let probs_per_q: Vec<Vec<f64>> = match state.submit_systemone(state_text.clone(), parsed, questions.clone()).await {
        Ok(v) => v,
        Err((status, m)) => return err_resp(status, &m),
    };
    let mut answers = serde_json::Map::new();
    for ((id, q), probs) in questions.iter().zip(probs_per_q.iter()) {
        if q.kind == "noul" {
            let yes = q.options.iter().position(|(k2, _)| k2 == "true").map_or(0.0, |i| probs[i]);
            answers.insert(id.clone(), json!({"type": "noul", "noul": yes}));
        } else if q.kind == "choice" {
            let best = (0..probs.len()).fold(0, |b, i| if probs[i] > probs[b] { i } else { b });
            let mut pmap = serde_json::Map::new();
            for ((k2, _), p) in q.options.iter().zip(probs.iter()) {
                pmap.insert(k2.clone(), json!(p));
            }
            answers.insert(id.clone(), json!({
                "type": "choice",
                "choice": q.options[best].0,
                "probabilities": Value::Object(pmap),
                "confidence": choice_confidence(probs),
            }));
        } else {
            let score: f64 = probs.iter().enumerate().map(|(i, p)| i as f64 * p).sum();
            let mut pmap = serde_json::Map::new();
            let mut legend = serde_json::Map::new();
            for ((k2, d), p) in q.options.iter().zip(probs.iter()) {
                pmap.insert(k2.clone(), json!(p));
                legend.insert(k2.clone(), json!(d));
            }
            answers.insert(id.clone(), json!({
                "type": "score",
                "score": score,
                "legend": Value::Object(legend),
                "probabilities": Value::Object(pmap),
                "confidence": score_confidence(probs),
            }));
        }
    }
    Json(json!({
        "model": state.name,
        "answers": Value::Object(answers),
        "usage": {"input_tokens": pipeline::word_count(&state_text), "output_tokens": 0, "input_tokens_details": {"cached_tokens": 0}},
    }))
    .into_response()
}

fn question_probs(model: &ExtractionModel, text: &str, parsed: &ParsedSchema, questions: &[(String, QuestionV)], cancelled: &AtomicBool) -> Result<Vec<Vec<f64>>, String> {
    // Reuse the assembled forward: build tasks per question set (instructions may repeat).
    let tasks = schema::build_tasks(parsed);
    let asm = pipeline::assemble(model, text, parsed, &tasks, &[], None)?;
    let probs = pipeline::classification_probs_cancelled(model, &asm, &tasks, Some(cancelled))?;
    // probs align with classification tasks in order; questions are in the
    // same order. A missing or short row is an error, never an empty answer.
    let n_tasks = tasks.iter().filter(|t| matches!(t.kind, crate::extraction::schema::TaskKind::Classification)).count();
    if probs.len() != questions.len() || n_tasks != questions.len() {
        return Err(format!("classification returned {} rows for {} questions", probs.len(), questions.len()));
    }
    let mut out = Vec::new();
    for (i, (_, q)) in questions.iter().enumerate() {
        let row = probs.get(i).ok_or_else(|| format!("missing probabilities for question {}", i))?;
        if row.len() != q.options.len() {
            return Err(format!("question {} returned {} probabilities for {} options", i, row.len(), q.options.len()));
        }
        out.push(row.iter().map(|&x| f64::from(x)).collect());
    }
    Ok(out)
}

// ---------- serving ----------

async fn models(State(state): State<Arc<ExtractState>>) -> Response {
    Json(json!({"object": "list", "data": [{"id": state.name, "object": "model", "owned_by": "fllm", "architecture": "gliner2-span", "max_model_len": state.context}]})).into_response()
}

async fn health() -> Response {
    Json(json!({"status": "ok", "engine": "fllm-rust", "architecture": "gliner2-span"})).into_response()
}

async fn chat_not_supported() -> Response {
    err_resp(
        StatusCode::NOT_IMPLEMENTED,
        "this model does not generate text: it is a GLiNER2 extraction model; use POST /v1/extract (schema extraction) or POST /v1/systemone (typed classifications)",
    )
}

/// Serves until SIGTERM or Ctrl-C.
pub fn serve(model: ExtractionModel, config: ServerConfig) -> Result<(), String> {
    serve_until(Arc::new(ModelQueue::default()), model, config, async {
        #[cfg(unix)]
        {
            let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("SIGTERM handler");
            tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = term.recv() => {} }
        }
        #[cfg(not(unix))]
        tokio::signal::ctrl_c().await.ok();
    })
}

/// Serves until `shutdown` is ready. Then new requests and those with texts still waiting get a 503, and the
/// texts being computed have [`FINISH`] to get done before they are answered the same way.
pub(super) fn serve_until(queue: Arc<ModelQueue>, model: ExtractionModel, config: ServerConfig, shutdown: impl std::future::Future<Output = ()>) -> Result<(), String> {
    let limits = Limits::from_env();
    let context = model.context;
    {
        let queue = queue.clone();
        std::thread::Builder::new()
            .name("extraction-worker".into())
            .spawn(move || {
                if let Err(error) = queue.drive(&model.encoder.pool(), |work, index, cancelled| run_unit(&model, work, index, cancelled)) {
                    eprintln!("[fllm-rs] extraction worker: {error}");
                    queue.stop();
                }
            })
            .map_err(|e| e.to_string())?;
    }
    let metrics = Arc::new(crate::metrics::Metrics::new());
    let state = Arc::new(ExtractState {
        name: config.model_name.clone(),
        limits,
        queue: queue.clone(),
        context,
    });
    let http_context = crate::server::http::HttpContext::new(config.http.clone())?;
    let ready = Arc::new(AtomicBool::new(false));
    let ready_flag = ready.clone();
    let app = Router::new()
        .route("/metrics", get({
            let metrics = metrics.clone();
            let queue = queue.clone();
            move || {
                let metrics = metrics.clone();
                let queue = queue.clone();
                async move {
                    let mut text = metrics.render();
                    text.push_str(&format!("fllm_worker_panics_total {}\n", queue.panics.load(std::sync::atomic::Ordering::Relaxed)));
                    ([(axum::http::header::CONTENT_TYPE, "text/plain; version=0.0.4")], text).into_response()
                }
            }
        }))
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .route("/ready", get(move || {
            let ready = ready_flag.clone();
            async move {
                let up = ready.load(std::sync::atomic::Ordering::Relaxed);
                (
                    if up { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE },
                    Json(json!({"status": if up { "ready" } else { "not_ready" }})),
                )
            }
        }))
        .route("/v1/models", get(models))
        .route("/v1/extract", post(extract))
        .route("/v1/systemone", post(systemone))
        .route("/extract", post(extract))
        .route("/v1/chat/completions", post(chat_not_supported))
        .route("/v1/completions", post(chat_not_supported))
        .layer(DefaultBodyLimit::max(4 * 1024 * 1024))
        .layer(axum::middleware::from_fn_with_state(metrics.clone(), crate::metrics::observe))
        .layer(axum::middleware::from_fn_with_state(http_context.clone(), crate::server::http::layer))
        .with_state(state);
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(|e| e.to_string())?;
    runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind(format!("{}:{}", config.host, config.port)).await.map_err(|e| e.to_string())?;
        ready.store(true, std::sync::atomic::Ordering::Relaxed);
        crate::server::http::serve(listener, app, http_context, ready.clone(), async {
            shutdown.await;
            queue.stop();
            let end = tokio::time::Instant::now() + FINISH;
            while !queue.idle() && tokio::time::Instant::now() < end {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
            queue.abort();
        })
        .await
    })
}

// ---------- resolution (Hub repo id or local directory) ----------

/// What a model reference is, decided from `config.json` alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A GLiNER2 span checkpoint (`extractor`/`gliner2` with architecture `span`).
    Extraction,
    /// Anything else: the ordinary import path decides and reports as before.
    Ordinary,
}

/// Decide the kind of `reference` from its `config.json`.
///
/// A local directory is read directly. A Hub reference (`owner/repo`, `hf://...`,
/// a URL) is classified by opening its repository session (offline: the cached
/// snapshot, no download of weights) and reading `config.json` there; the file
/// is downloaded once and the session is dropped, so the ordinary path does not
/// fetch it a second time beyond that. Every failure to obtain a readable
/// config (no snapshot, no file, invalid JSON, network error) yields
/// [`Kind::Ordinary`], so the ordinary path produces its own errors.
pub fn reference_kind(reference: &str, revision: Option<&str>, offline: bool) -> Result<Kind, String> {
    let trimmed = reference.trim();
    if trimmed.is_empty() {
        return Ok(Kind::Ordinary);
    }
    let path = Path::new(trimmed);
    if path.is_dir() {
        return Ok(if is_extraction_dir(path) { Kind::Extraction } else { Kind::Ordinary });
    }
    let normalized = crate::hub::normalize_reference(trimmed);
    if !normalized.starts_with("hf://") {
        return Ok(Kind::Ordinary);
    }
    let parsed = crate::hub::parse_reference(&normalized)?;
    if parsed.file.is_some() || parsed.quant.is_some() {
        return Ok(Kind::Ordinary);
    }
    let Ok(session) = crate::hub::RepoSession::open(&parsed, revision.unwrap_or("main"), offline) else {
        return Ok(Kind::Ordinary);
    };
    if !session.names().contains(&"config.json") {
        return Ok(Kind::Ordinary);
    }
    if session.download("config.json").is_err() {
        return Ok(Kind::Ordinary);
    }
    let Ok(raw) = std::fs::read(snapshot_config(&session.snapshot)) else {
        return Ok(Kind::Ordinary);
    };
    let Ok(cfg) = serde_json::from_slice::<Value>(&raw) else {
        return Ok(Kind::Ordinary);
    };
    Ok(if super::types::is_span_config(&cfg) { Kind::Extraction } else { Kind::Ordinary })
}

fn snapshot_config(snapshot: &Path) -> PathBuf {
    snapshot.join("config.json")
}

/// Whether `dir` is a GLiNER2 span checkpoint directory. The decision comes
/// from `config.json` (`extractor`/`gliner2` with architecture `span`); a
/// missing or unreadable config means ordinary.
pub fn is_extraction_dir(dir: &Path) -> bool {
    if !dir.join("config.json").is_file() || !dir.join("model.safetensors").is_file() {
        return false;
    }
    let Ok(cfg) = super::dir_config(dir) else { return false };
    super::types::is_span_config(&cfg)
}

pub fn resolve_extraction_dir(reference: &str, revision: Option<&str>, offline: bool) -> Result<PathBuf, String> {
    let trimmed = reference.trim();
    let path = Path::new(trimmed);
    if path.is_dir() {
        if is_extraction_dir(path) {
            return Ok(path.to_path_buf());
        }
        return Err(format!("{trimmed} is not a GLiNER2 span checkpoint directory (needs config.json with model_type extractor/gliner2 and architecture span, plus model.safetensors)"));
    }
    let normalized = crate::hub::normalize_reference(trimmed);
    if !normalized.starts_with("hf://") {
        return Err(format!("cannot resolve extraction model {trimmed:?}: not a local directory and not a Hub owner/repo reference"));
    }
    let parsed = crate::hub::parse_reference(&normalized)?;
    let session = crate::hub::RepoSession::open(&parsed, revision.unwrap_or("main"), offline)?;
    let names: Vec<String> = session.names().into_iter().map(str::to_owned).collect();
    let has = |n: &str| names.iter().any(|x| x == n);
    for required in ["config.json", "model.safetensors", "tokenizer.json"] {
        if !has(required) {
            return Err(format!("{trimmed} cannot be run: repository has no {required}"));
        }
    }
    let snapshot = session.snapshot.clone();
    // Read config first (cheap) and reject non-span checkpoints before downloading weights.
    session.download("config.json")?;
    let cfg: Value = serde_json::from_slice(&std::fs::read(snapshot.join("config.json")).map_err(|e| e.to_string())?)
        .map_err(|e| format!("invalid config.json: {e}"))?;
    if !super::types::is_span_config(&cfg) {
        let arch = cfg.get("architecture").and_then(Value::as_str).unwrap_or("span");
        return Err(format!("{trimmed} cannot be run: unsupported architecture {arch:?}; only GLiNER2 span checkpoints are supported"));
    }
    for f in ["encoder_config/config.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.json", "model.safetensors"] {
        if has(f) {
            session.download(f)?;
        }
    }
    if !snapshot.join("encoder_config/config.json").is_file() && cfg.get("encoder_config").is_none() {
        return Err(format!("{trimmed} cannot be run: repository has no encoder_config/config.json"));
    }
    session.record_revision()?;
    Ok(snapshot)
}
