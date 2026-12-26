//! The server without a model: `fllm-rs studio` on a machine that has not chosen a model yet. It serves the Studio page and the model routes
//! (search, download, delete, load) so that the first model can be picked in the browser. "Load" starts the real server, which takes over the
//! port (see `studio::load_model`).
use super::*;
use axum::routing::{delete, get, post};

static PROBLEM: std::sync::OnceLock<String> = std::sync::OnceLock::new();

fn status() -> Value {
    json!({
        "status": "ok",
        "ready": true,
        "setup": true,
        "setup_error": PROBLEM.get(),
        // the model that loads with the first message (the page offers it instead of sending the user to the model list)
        "last_model": if PROBLEM.get().is_some() { None } else { crate::hub::last_studio_model() },
        "version": env!("CARGO_PKG_VERSION"),
        "build_info": crate::version::long_version(),
        "model": {
            "name": "", "arch": "", "size_bytes": 0, "parameters": 0, "parameter_size": "", "quantization": "",
            "max_context": 4096, "trained_context": 0, "max_sequences": 1, "vocab_size": 0, "aliases": [],
            "capabilities": {}, "chat_template": "", "tool_parser": "",
        },
        "config": {"active_cpu_tier": "-"},
        "http": {"auth_required": false, "keys_count": 0, "rate_limit": {}},
        "metrics": {"uptime_secs": 0, "slots_running": 0, "slots_total": 0, "generated_tokens_total": 0},
    })
}

async fn setup_update_config(Json(_body): Json<Value>) -> Response {
    Json(status()).into_response()
}

async fn setup_connect(
    headers: HeaderMap,
    axum::extract::Query(query): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Response {
    let tool = query.get("tool").map(String::as_str).unwrap_or("claude-code");
    let host = headers.get("host").and_then(|h| h.to_str().ok()).unwrap_or("127.0.0.1:8000");
    let settings = crate::connect_cli::Settings {
        base: format!("http://{host}"),
        model: "your-model".into(),
        key: "fllm".into(),
        key_given: false,
        context: Some(8192),
        live: false,
    };
    let targets = crate::connect_cli::Targets {
        folder: std::path::PathBuf::from("."),
        home: std::path::PathBuf::from("~"),
        global: false,
    };
    match crate::connect_cli::describe(tool, &settings, &targets) {
        Ok(mut plan) => {
            plan["tools"] = json!(crate::connect_cli::TOOLS
                .iter()
                .map(|(name, what)| json!({"id": name, "what": what}))
                .collect::<Vec<_>>());
            Json(plan).into_response()
        }
        Err(message) => api_error(StatusCode::BAD_REQUEST, &message),
    }
}

async fn setup_list_keys(axum::extract::State(context): axum::extract::State<Arc<http::HttpContext>>) -> Response {
    let rl = context.security.rate_limit_spec();
    Json(json!({
        "auth_required": context.security.auth_required(),
        "rate_limit": {
            "requests_per_minute": rl.requests_per_minute,
            "tokens_per_minute": rl.tokens_per_minute,
        },
        "keys": context.security.list_keys(),
    }))
    .into_response()
}

async fn setup_create_key(
    axum::extract::State(context): axum::extract::State<Arc<http::HttpContext>>,
    Json(body): Json<Value>,
) -> Response {
    let mut bytes = [0u8; 24];
    if let Err(e) = getrandom::fill(&mut bytes) {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, &format!("random generator failed: {e}"));
    }
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    let raw_key = format!("fllm-sk-{hex}");
    let label = body.get("label").and_then(Value::as_str).unwrap_or("Studio Key");
    let rpm = body.get("rpm").and_then(Value::as_f64).filter(|&v| v > 0.0);
    let tpm = body.get("tpm").and_then(Value::as_f64).filter(|&v| v > 0.0);
    let admin = body.get("admin").and_then(Value::as_bool).unwrap_or(false);
    match context.security.add_key(&raw_key, label, rpm, tpm, admin) {
        Ok(key_info) => Json(json!({
            "status": "created",
            "secret": raw_key,
            "key": key_info,
            "auth_required": context.security.auth_required(),
            "keys": context.security.list_keys(),
        }))
        .into_response(),
        Err(err) => api_error(StatusCode::BAD_REQUEST, &err),
    }
}

async fn setup_delete_key(
    axum::extract::State(context): axum::extract::State<Arc<http::HttpContext>>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    match context.security.remove_key(&id) {
        true => Json(json!({
            "status": "revoked",
            "auth_required": context.security.auth_required(),
            "keys": context.security.list_keys(),
        }))
        .into_response(),
        false => api_error(StatusCode::NOT_FOUND, "no such key"),
    }
}

async fn setup_no_model() -> Response {
    api_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "no model is loaded yet; choose and load a model first",
    )
}

fn router(context: Arc<http::HttpContext>) -> Router {
    Router::new()
        .route("/", get(|| async { crate::webui::page(false) }))
        .route("/studio/runner.js", get(|| async { crate::webui::runner() }))
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .route("/ready", get(|| async { Json(json!({"status": "ok"})) }))
        .route("/health_generate", get(setup_no_model))
        .route("/version", get(|| async { Json(json!({"version": env!("CARGO_PKG_VERSION")})) }))
        .route("/is_sleeping", get(|| async { Json(json!({"is_sleeping": false})) }))
        .route("/metrics", get(|| async { "fllm_model_loaded 0\n" }))
        .route("/props", get(|| async { Json(json!({"default_generation_settings": {}, "total_slots": 0, "modalities": {"vision": false, "audio": false}, "setup": true})) }))
        .route("/slots", get(|| async { Json(json!([])) }))
        .route("/v1/models", get(|| async { Json(json!({"object": "list", "data": []})) }))
        .route("/v1/chat/completions", post(setup_no_model))
        .route("/v1/chat/completions/render", post(setup_no_model))
        .route("/v1/completions", post(setup_no_model))
        .route("/v1/messages", post(setup_no_model))
        .route("/v1/responses", post(setup_no_model))
        .route("/v1/embeddings", post(setup_no_model))
        .route("/v1/rerank", post(setup_no_model))
        .route("/v1/systemone", post(setup_no_model))
        .route("/tokenize", post(setup_no_model))
        .route("/detokenize", post(setup_no_model))
        .route("/apply-template", post(setup_no_model))
        .route("/admin/config", get(|| async { Json(json!({"model": "", "setup": true, "ready": false, "max_context": 0, "max_sequences": 0})) }))
        .route("/admin/cache", get(|| async { Json(json!({"entries": 0, "bytes": 0, "hits": 0, "misses": 0})) }).delete(|| async { Json(json!({"cleared": true})) }))
        .route("/admin/prefix-cache", get(|| async { Json(json!({"entries": 0, "blocks": 0, "bytes": 0, "hit_rate": 0.0, "setup": true})) }).delete(|| async { Json(json!({"dropped": 0})) }))
        .route("/admin/telemetry", get(|| async { Json(json!({"uptime_secs": 0, "setup": true})) }))
        .route("/admin/kv-tier", get(|| async { Json(json!({"enabled": false, "entries": 0, "setup": true})) }).delete(|| async { Json(json!({"cleared": true})) }))
        .route("/api/studio/status", get(|| async { Json(status()) }))
        .route("/api/studio/config", post(setup_update_config))
        .route("/api/studio/connect", get(setup_connect))
        .route("/api/studio/keys", get(setup_list_keys).post(setup_create_key).with_state(context.clone()))
        .route("/api/studio/keys/{id}", delete(setup_delete_key).with_state(context.clone()))
        .route("/api/studio/models", get(|| api::studio::models_hub_with(Value::Null)))
        .route("/api/studio/hardware", get(api::studio::hardware))
        .route("/api/studio/gpu-check", post(api::studio::gpu_check))
        .route("/api/studio/npu", get(api::npu::state))
        .route("/api/studio/npu/setup", post(api::npu::start_setup).delete(api::npu::remove_runtime))
        .route("/api/studio/hf-account", get(api::studio::hf_account).post(api::studio::hf_login))
        .route("/api/studio/open-url", post(api::studio::open_url))
        .route("/api/studio/extract", post(api::extract::extract).layer(axum::extract::DefaultBodyLimit::max(api::extract::MAX_UPLOAD_BYTES)))
        .route("/api/studio/update", get(api::studio::update_status))
        .route("/api/studio/update/install", post(api::studio::update_install))
        .route("/api/studio/mcp/servers", get(api::mcp::servers).post(api::mcp::upsert).delete(api::mcp::remove))
        .route("/api/studio/mcp/registry", get(api::mcp_registry::search))
        .route("/api/studio/mcp/restart", post(api::mcp::restart))
        .route("/api/studio/mcp/tools", get(api::mcp::tools))
        .route("/api/studio/mcp/call", post(api::mcp::call))
        .route("/tool-media/{file}", get(api::mcp::media_file))
        .route("/api/studio/providers", get(api::providers::list).post(api::providers::upsert).delete(api::providers::remove))
        .route("/api/studio/providers/test", post(api::providers::test_connection))
        .route("/api/studio/providers/models", get(api::providers::models))
        .route("/api/studio/providers/chat", post(api::providers::chat).layer(axum::extract::DefaultBodyLimit::max(api::providers::MAX_CHAT_BODY)))
        .route("/api/studio/hf-files", get(api::studio::hf_files))
        .route("/api/studio/models/pull", post(api::studio::pull_model))
        .route("/api/studio/models/load", post(api::studio::load_model))
        .route("/api/studio/models/unload", post(api::studio_ops::unload_model_setup))
        .route("/api/studio/models/search", get(api::studio::search_models))
        .route("/api/studio/models/progress", get(api::studio::model_progress))
        .route("/api/studio/models/cache", delete(api::studio::delete_cached_model))
        .route("/api/studio/models/local", post(api::studio::add_local_model).delete(api::studio::remove_local_model))
        .route("/api/studio/models/downloads", post(api::studio_ops::download_action))
        .route("/api/studio/memory", get(api::memory::get_memory).put(api::memory::put_memory).layer(axum::extract::DefaultBodyLimit::max(api::memory::MAX_BODY)))
        .route("/api/studio/pick-file", post(api::studio_ops::pick_file))
        .route("/api/studio/models/inspect", post(api::studio::inspect_model))
        .route("/api/studio/fs/browse", get(api::studio::browse_files))
        .route("/api/studio/settings", get(api::studio_ops::get_settings).post(api::studio_ops::update_settings))
        .route("/api/studio/engine", get(api::studio_ops::get_engine).post(api::studio_ops::update_engine))
        .route("/api/studio/restart", post(api::studio_ops::restart_server))
        .route("/api/studio/logs", get(api::studio_ops::logs))
        .route("/api/studio/hf-readme", get(api::studio_ops::hf_readme))
        .route("/api/studio/skills", get(api::skills::list).post(api::skills::write).delete(api::skills::remove))
        .route("/api/studio/skills/read", get(api::skills::read))
        .route("/api/studio/sessions/index", post(api::sessions_index::index).delete(api::sessions_index::remove))
        .route("/api/studio/sessions/search", get(api::sessions_index::search))
        .route("/api/studio/schedule", get(api::schedule::list).post(api::schedule::upsert).delete(api::schedule::remove))
        .route("/api/studio/schedule/run", post(api::schedule::run_now))
        .route("/api/studio/schedule/results", get(api::schedule::results))
        .route("/api/studio/schedule/check", get(api::schedule::check))
        // the settings pages that need no model: the app opens without one now and loads the last model with the first message
        .route("/api/studio/skills/library", get(api::skills::library).post(api::skills::install_builtin))
        .route("/api/studio/skills/import", post(api::skills::import))
        .route("/api/studio/skills/github", get(api::skills::github_list))
        .route("/api/studio/skills/directory", get(api::skills::directory_list))
        .route("/api/studio/skills/directory/install", post(api::skills::directory_install))
        .route("/api/studio/skills/directory/token", post(api::skills::directory_token_save))
        .route("/api/studio/hooks", get(api::hooks::list).post(api::hooks::save_handler))
        .route("/api/studio/hooks/test", post(api::hooks::test))
        .route("/api/studio/agents", get(api::agents::list).post(api::agents::write).delete(api::agents::remove_route))
        .route("/api/studio/prices", get(api::prices::list).post(api::prices::save_handler))
        .route("/api/studio/plugins", get(api::plugins::list).post(api::plugins::install_route).delete(api::plugins::remove_route))
        .route("/api/studio/plugins/commands", get(api::plugins::commands_route))
        .route("/api/studio/plugins/command", get(api::plugins::command_route))
        .route("/api/studio/runtime", get(api::studio_mode::route_status).post(api::studio_mode::route_save))
        .route("/api/studio/embeddings", get(api::studio_embed::route_status).post(api::studio_embed::route_save))
        .route("/api/studio/embed", post(api::studio_embed::route_embed))
        .route("/api/studio/search", post(api::websearch::search_route))
        .route("/api/studio/search/engines", get(api::websearch::engines_route).post(api::websearch::engines_save))
        .route("/api/studio/web/search", post(api::websearch::search_route))
        .route("/api/studio/web/fetch", post(api::agent_net::fetch_route))
        .route("/api/studio/npu/amd", get(api::amd_npu::state).post(api::amd_npu::action))
        .route("/api/studio/selftest-cpu", post(api::studio::selftest_cpu_setup))
        .route("/api/studio/mcp/resources", post(api::mcp::resources))
        .route("/api/studio/mcp/resource", post(api::mcp::resource))
        .route("/api/studio/models/autotune", post(api::studio_ops::auto_tune_options))
        .route("/api/studio/models/convert", post(api::studio_ops::start_convert_job))
        .route("/api/studio/models/convert/status", get(api::studio_ops::convert_job_status))
        .route("/api/studio/media", get(api::media::list_media))
        .route("/api/studio/media/video/status", get(|| async { axum::Json(serde_json::json!({"running": false, "stage": "", "step": 0, "total_steps": 0})) }))
        .route("/api/studio/media/video/cancel", post(|| async { axum::Json(serde_json::json!({"cancelled": false})) }))
        .route("/api/studio/media/file/{name}", get(api::media::get_media_file).delete(api::media::delete_media_file))
        .route("/api/studio/tune/recipe", post(api::media::tune_data_recipe))
        .route("/api/studio/tune/datasets", get(api::media::list_datasets))
        .route("/api/studio/tune/datasets/{name}", get(api::media::get_dataset_file).delete(api::media::delete_dataset_file))
        .route("/api/studio/agent/tools", get(api::agent::tools))
        .route("/api/studio/agent/sandbox", get(api::agent_sandbox::status))
        .route("/api/studio/agent/computer", get(api::agent_computer::route_status))
        .route("/api/studio/agent/computer/stop", post(api::agent_computer::route_stop))
        .route("/api/studio/agent/computer/begin", post(api::agent_computer::route_begin))
        .route("/api/studio/agent/hook", post(setup_no_model))
        .route("/api/studio/learn", get(api::learn::overview))
        .route("/api/studio/learn/settings", post(api::learn::settings))
        .route("/api/studio/learn/log", get(api::learn::log))
        .route("/api/studio/learn/undo", post(api::learn::undo))
        .route("/api/studio/learn/skills", get(api::learn::skills))
        .route("/api/studio/learn/feedback", post(api::learn::feedback))
        .route("/api/studio/learn/memory", get(api::learn::memory).post(api::learn::memory_action))
        .route("/api/studio/learn/profile", get(api::learn::profile).post(api::learn::profile_action))
        .layer(axum::middleware::from_fn_with_state(context, http::layer))
}

/// Serves the page and the model routes on `host:port` until the process is stopped. `problem` is why there is no model (the one
/// that was meant to load failed): the page shows it.
pub fn serve_setup(host: &str, port: u16, problem: Option<String>) -> Result<(), String> {
    if let Some(problem) = problem {
        let _ = PROBLEM.set(problem);
    }
    let address = listen_address(host, port)?;
    let context = http::HttpContext::new(options::HttpOptions::default());
    let ready = Arc::new(AtomicBool::new(false));
    let app = router(context.clone());
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("cannot start HTTP runtime: {e}"))?;
    runtime.block_on(async move {
        let patient = std::env::var_os("FLLM_REPLACE_SERVER").is_some();
        let waiting_since = std::time::Instant::now();
        let listener = loop {
            match tokio::net::TcpListener::bind(address).await {
                Ok(listener) => break listener,
                Err(_) if patient && waiting_since.elapsed() < std::time::Duration::from_secs(90) => {
                    tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                }
                Err(e) => return Err(format!("cannot bind HTTP listener: {e}")),
            }
        };
        println!("{}", crate::version::long_version());
        println!("fllm-rs studio: no model yet, pick one in the browser at http://{address}/");
        ready.store(true, Ordering::Relaxed);
        if std::env::var_os("FLLM_OPEN_BROWSER").is_some() && !patient {
            open_browser(&format!("http://{}:{}/", if address.ip().is_unspecified() { "127.0.0.1".to_owned() } else { address.ip().to_string() }, address.port()));
        }
        let (_keep, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        http::serve(listener, app, context, ready.clone(), shutdown_signal(shutdown_rx, std::sync::Arc::new(tokio::sync::Notify::new()), std::sync::Arc::new(super::api::realtime::RealtimeState::new(8)))).await
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request};
    use tower::ServiceExt;

    async fn get(path: &str) -> (u16, Value) {
        let app = router(http::HttpContext::new(options::HttpOptions::default()));
        let request = Request::builder()
            .uri(path)
            .header("host", "127.0.0.1:8000")
            .extension(http::ClientAddr("127.0.0.1:50000".parse().unwrap()))
            .body(Body::empty())
            .unwrap();
        let response = app.oneshot(request).await.unwrap();
        let code = response.status().as_u16();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        (code, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    #[tokio::test]
    async fn the_server_without_a_model_offers_the_model_page() {
        let (code, status) = get("/api/studio/status").await;
        assert_eq!(code, 200);
        assert_eq!(status["setup"], true);
        let (code, hub) = get("/api/studio/models").await;
        assert_eq!(code, 200);
        assert!(hub["loaded"].is_null());
        assert!(hub["catalog"].as_array().is_some_and(|c| !c.is_empty()));
        for path in [
            "/api/studio/connect",
            "/api/studio/keys",
            "/api/studio/agent/tools",
            "/api/studio/agent/sandbox",
            "/admin/prefix-cache",
            "/admin/config",
            "/v1/models",
            "/props",
            "/slots",
        ] {
            let (c, _) = get(path).await;
            assert_eq!(c, 200, "setup route {path} failed with {c}");
        }
    }

    #[tokio::test]
    async fn setup_router_handles_idempotent_unload_and_no_model_503() {
        let app = router(http::HttpContext::new(options::HttpOptions::default()));
        let request = Request::builder()
            .method("POST")
            .uri("/api/studio/models/unload")
            .header("host", "127.0.0.1:8000")
            .header("content-type", "application/json")
            .extension(http::ClientAddr("127.0.0.1:50000".parse().unwrap()))
            .body(Body::from("{}"))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status().as_u16(), 200);
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["status"], "ok");
        assert_eq!(body["already_unloaded"], true);

        let chat_req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("host", "127.0.0.1:8000")
            .header("content-type", "application/json")
            .extension(http::ClientAddr("127.0.0.1:50000".parse().unwrap()))
            .body(Body::from("{}"))
            .unwrap();
        let chat_resp = app.oneshot(chat_req).await.unwrap();
        assert_eq!(chat_resp.status().as_u16(), 503);
    }
}
