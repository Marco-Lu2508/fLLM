//! Encoder server for LAYA (modern-bert with a decision head): `POST /v1/systemone` on the
//! independent encoder path. The encoder runs the ModernBERT blocks; the decision head reads
//! the marker scores. This mirrors llama.cpp serving a decision-only encoder model.
//!
//! Encodes run on the blocking pool under an admission limit (the server's `--max-queue`
//! budget, like the scheduler server): a long encode never blocks a network thread, so
//! `/health` keeps answering, and a full queue answers 503 instead of piling up work.
use crate::encoder_laya::LayaModel;
use crate::server::decision;
use crate::server::ServerConfig;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use fllm_gguf_probe::MappedGguf;
use serde_json::{json, Value};
use std::sync::Arc;

struct State_ {
    model: Arc<LayaModel>,
    decision: Arc<decision::DecisionModel>,
    tokenizer: Arc<crate::tokenizer::TokenizerBundle>,
    name: String,
    admission: Arc<tokio::sync::Semaphore>,
}

pub fn serve(mapping: MappedGguf, tokenizer: crate::tokenizer::TokenizerBundle, config: ServerConfig) -> Result<(), String> {
    let spec = config.facts.decision.clone().ok_or("LAYA model has no decision spec")?;
    let model = Arc::new(LayaModel::load(&mapping).map_err(|e| format!("cannot load the LAYA encoder: {e}"))?);
    let decision = Arc::new(decision::DecisionModel::new(&spec, &tokenizer, Some(Arc::new(mapping))).map_err(|e| format!("cannot build the LAYA decision model: {e}"))?);
    // Same admission budget as the scheduler server: running plus waiting requests.
    let queue = config.http.max_queue.unwrap_or(8);
    let state = Arc::new(State_ {
        model,
        decision,
        tokenizer: Arc::new(tokenizer),
        name: config.model_name.clone(),
        admission: Arc::new(tokio::sync::Semaphore::new(1 + queue)),
    });
    let context = crate::server::http::HttpContext::new(config.http.clone())?;
    let ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let ready_flag = ready.clone();
    let app = Router::new()
        .route("/health", get(|| async { Json(json!({"status":"ok","engine":"fllm-rust","architecture":"modern-bert"})) }))
        .route("/ready", get(move || {
            let ready = ready_flag.clone();
            async move {
                let up = ready.load(std::sync::atomic::Ordering::Relaxed);
                (if up { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE }, Json(json!({"status": if up { "ready" } else { "not_ready" }})))
            }
        }))
        .route("/v1/models", get(models))
        .route("/v1/systemone", post(systemone))
        .with_state(state);
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(|e| e.to_string())?;
    runtime.block_on(async {
        let listener = tokio::net::TcpListener::bind(format!("{}:{}", config.host, config.port)).await.map_err(|e| e.to_string())?;
        ready.store(true, std::sync::atomic::Ordering::Relaxed);
        crate::server::http::serve(listener, app, context, ready.clone(), async {
            #[cfg(unix)]
            {
                let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("SIGTERM handler");
                tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = term.recv() => {} }
            }
            #[cfg(not(unix))]
            {
                let _ = tokio::signal::ctrl_c().await;
            }
        })
        .await
    })
}

async fn models(State(state): State<Arc<State_>>) -> Response {
    Json(json!({"object":"list","data":[{"id":state.name,"object":"model"}]})).into_response()
}

async fn systemone(State(state): State<Arc<State_>>, Json(body): Json<Value>) -> Response {
    let permit = match state.admission.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": {"message": "the request queue is full; retry later", "type": "server_error", "param": null, "code": "queue_full"}}))).into_response();
        }
    };
    let model = state.model.clone();
    let decision = state.decision.clone();
    let tokenizer = state.tokenizer.clone();
    let name = state.name.clone();
    let max_context = model.context_len;
    let joined = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        decision::laya_answers(&decision, &model, &tokenizer, &body, &name, max_context)
    })
    .await;
    match joined {
        Ok(r) => r,
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": "the LAYA encode failed", "type": "server_error", "param": null, "code": null}}))).into_response(),
    }
}

impl std::fmt::Debug for State_ {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LayaState({})", self.name)
    }
}
