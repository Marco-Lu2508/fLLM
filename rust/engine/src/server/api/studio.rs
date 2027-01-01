//! Studio control plane routes (`/api/studio/*`) for the fLLM WebUI.
//! Exposes live Rust engine telemetry, hardware inventory, CPU SIMD kernel self-testing,
//! runtime sampling & engine configuration, API key management, and GGUF model hub/cache management.
use super::*;
use crate::cpu_kernels::{self, CpuTier};
use axum::extract::{Path as AxumPath, Query};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub(in crate::server) struct StudioRuntimeConfig {
    pub sampling: crate::sampling::SamplingParams,
    pub override_temperature: Option<f64>,
    pub override_top_p: Option<f64>,
    pub override_top_k: Option<usize>,
    pub system_prompt: String,
    pub cpu_tier_cap: Option<String>,
}

fn token_text(state: &AppState, ids: &[u32]) -> String {
    ids.first()
        .and_then(|id| state.tokenizer.decode(&[*id], false).ok())
        .unwrap_or_default()
}

pub(in crate::server) fn build_status_json(state: &AppState) -> Value {
    let cfg = state.studio_config.read().unwrap().clone();
    let aliases = state.aliases.read().unwrap().clone();
    // The model's ability, not the moment's: an idle-unloaded tower still sees
    // (the next picture reloads it), so the snapshot answers here too.
    let (vision, video, _) = state.vision_markers;
    // See server::models: the Whisper encoder has no weight loader, so audio is never reported.
    let audio = false;
    let rate_limit = state.http.security.rate_limit_spec();
    let counters = &state.http.counters;
    let m = &state.metrics;

    let running = m.slots_running.load(Ordering::Relaxed);
    let waiting = m.slots_waiting.load(Ordering::Relaxed);
    let max_seqs = state.max_sequences;

    json!({
        "status": "ok",
        "ready": state.ready.load(Ordering::Relaxed),
        "version": env!("CARGO_PKG_VERSION"),
        "build_info": crate::version::long_version(),
        // what runs on the CPU although a GPU was chosen (layers, feed-forward blocks, whole model, single operations) and why
        "device_fallbacks": crate::placement::report().to_json(),
        "model": {
            "name": state.model_name,
            "arch": state.model_arch,
            "hidden_size": state.hidden_size,
            "max_context": state.max_context,
            "trained_context": state.facts.trained_context,
            "max_sequences": max_seqs,
            "vocab_size": state.tokenizer.vocab_size(),
            "size_bytes": state.facts.size_bytes,
            "expert_streaming": crate::expert_cache::status_json(),
            "gpu_expert_cache": crate::gpu_expert_cache::status_json(),
            "expert_helper": crate::parallel::helper::status_json(),
            "parameters": state.facts.parameters,
            "parameter_size": state.facts.parameter_size(),
            "quantization": state.facts.quantization,
            "digest": state.facts.digest,
            "chat_template": state.chat_template,
            "tool_chat_template": state.tool_chat_template,
            "tool_parser": state.tool_parser.id(),
            "reasoning_family": format!("{:?}", state.reasoning_family),
            "bos_token": token_text(state, state.tokenizer.bos_ids()),
            "eos_token": token_text(state, state.tokenizer.eos_ids()),
            "bos_ids": state.tokenizer.bos_ids(),
            "eos_ids": state.tokenizer.eos_ids(),
            "shared_choices": state.shared_choices,
            "load_options": super::studio_ops::active_options_json(&std::env::args().skip(1).collect::<Vec<_>>()),
            "aliases": aliases,
            "capabilities": {
                "completion": true,
                "chat": true,
                "tools": true,
                "fim_infill": true,
                "embeddings": true,
                "vision": vision,
                "video": video,
                "audio": audio,
                "thinking": state.thinking.to_json(),
            }
        },
        "config": {
            "temperature": cfg.override_temperature.unwrap_or(cfg.sampling.temperature),
            "override_temperature": cfg.override_temperature,
            "top_p": cfg.override_top_p.unwrap_or(cfg.sampling.top_p),
            "override_top_p": cfg.override_top_p,
            "top_k": cfg.override_top_k.unwrap_or(cfg.sampling.top_k),
            "override_top_k": cfg.override_top_k,
            "min_p": cfg.sampling.min_p,
            "typical_p": cfg.sampling.typical_p,
            "repetition_penalty": cfg.sampling.repetition_penalty,
            "repeat_last_n": cfg.sampling.repeat_last_n,
            "presence_penalty": cfg.sampling.presence_penalty,
            "frequency_penalty": cfg.sampling.frequency_penalty,
            "dry_multiplier": cfg.sampling.dry_multiplier,
            "dry_base": cfg.sampling.dry_base,
            "dry_allowed_length": cfg.sampling.dry_allowed_length,
            "dry_penalty_last_n": cfg.sampling.dry_penalty_last_n,
            "mirostat": cfg.sampling.mirostat,
            "mirostat_tau": cfg.sampling.mirostat_tau,
            "mirostat_eta": cfg.sampling.mirostat_eta,
            "seed": cfg.sampling.seed,
            "min_tokens": cfg.sampling.min_tokens,
            "ignore_eos": cfg.sampling.ignore_eos,
            "speculative": cfg.sampling.speculative,
            "priority": cfg.sampling.priority,
            "system_prompt": cfg.system_prompt,
            "cpu_repack": cpu_kernels::repack_enabled(),
            "cpu_tier_cap": cfg.cpu_tier_cap,
            "active_cpu_tier": cpu_kernels::capped_tiers().last().map(|t| t.name()).unwrap_or("scalar"),
        },
        "http": {
            "auth_required": state.http.security.auth_required(),
            "keys_count": state.http.security.list_keys().len(),
            "rate_limit": {
                "requests_per_minute": rate_limit.requests_per_minute,
                "tokens_per_minute": rate_limit.tokens_per_minute,
            },
            "cors_origins": state.http.options.cors_origins,
            "public_routes": state.http.options.public_routes,
            "max_connections": state.http.options.max_connections,
            "max_body_bytes": state.http.options.max_body_bytes,
            "request_timeout_secs": state.http.options.request_timeout.as_secs_f64(),
            "header_read_timeout_secs": state.http.options.header_read_timeout.as_secs_f64(),
            "keep_alive_timeout_secs": state.http.options.keep_alive_timeout.as_secs_f64(),
            "stream_idle_timeout_secs": state.http.options.stream_idle_timeout.as_secs_f64(),
            "shutdown_grace_secs": state.http.options.shutdown_grace.as_secs_f64(),
            "allow_remote_images": state.http.options.allow_remote_images,
            "access_log": state.http.options.access_log,
            "metrics_style": format!("{:?}", state.http.options.metrics_style),
        },
        "metrics": {
            "uptime_secs": m.started.elapsed().as_secs_f64(),
            "heartbeat_ms": m.heartbeat_ms.load(Ordering::Relaxed),
            "requests_total": m.requests.load(Ordering::Relaxed),
            "generated_tokens_total": m.generated_tokens.load(Ordering::Relaxed),
            "forward_calls_total": m.forward_calls.load(Ordering::Relaxed),
            "rows_total": m.rows_total.load(Ordering::Relaxed),
            "multi_row_calls": m.multi_row_calls.load(Ordering::Relaxed),
            "max_rows": m.max_rows.load(Ordering::Relaxed),
            "prefill_rows_total": m.prefill_rows.load(Ordering::Relaxed),
            "decode_rows_total": m.decode_rows.load(Ordering::Relaxed),
            "draft_proposed": m.draft_proposed.load(Ordering::Relaxed),
            "draft_accepted": m.draft_accepted.load(Ordering::Relaxed),
            "slots_running": running,
            "slots_waiting": waiting,
            "slots_total": max_seqs,
            "queue_rejections": m.queue_rejections.load(Ordering::Relaxed),
            "worker_panics": m.worker_panics.load(Ordering::Relaxed),
            "connections_open": counters.connections_open.load(Ordering::Relaxed),
            "connections_rejected": counters.connections_rejected.load(Ordering::Relaxed),
            "request_timeouts": counters.request_timeouts.load(Ordering::Relaxed),
            "rate_limited_total": state.http.security.rejected_total(),
            "scheduler_ms": m.scheduler_ns.load(Ordering::Relaxed) as f64 / 1e6,
            "batch_build_ms": m.batch_build_ns.load(Ordering::Relaxed) as f64 / 1e6,
            "model_forward_ms": m.model_forward_ns.load(Ordering::Relaxed) as f64 / 1e6,
            "postprocess_ms": m.postprocess_ns.load(Ordering::Relaxed) as f64 / 1e6,
        },
        "speech": speech_status(state),
    })
}

pub(in crate::server) async fn status(State(state): State<Arc<AppState>>) -> Response {
    Json(build_status_json(&state)).into_response()
}

pub(in crate::server) fn apply_config_update(state: &AppState, body: &Value) -> Result<(), String> {
    let src = body.get("default_generation_settings").unwrap_or(body);
    let mut cfg = state.studio_config.write().unwrap();

    if let Some(v) = src.get("temperature").and_then(Value::as_f64) {
        if !v.is_finite() || v < 0.0 {
            return Err("temperature must be a non-negative finite number".into());
        }
        cfg.sampling.temperature = v;
        cfg.override_temperature = Some(v);
    }
    if let Some(v) = src.get("top_p").and_then(Value::as_f64) {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err("top_p must be between 0.0 and 1.0".into());
        }
        cfg.sampling.top_p = v;
        cfg.override_top_p = Some(v);
    }
    if let Some(v) = src.get("top_k").and_then(Value::as_u64) {
        cfg.sampling.top_k = v as usize;
        cfg.override_top_k = Some(v as usize);
    }
    if let Some(v) = src.get("min_p").and_then(Value::as_f64) {
        if (0.0..=1.0).contains(&v) {
            cfg.sampling.min_p = v;
        }
    }
    if let Some(v) = src.get("typical_p").and_then(Value::as_f64) {
        if (0.0..=1.0).contains(&v) {
            cfg.sampling.typical_p = v;
        }
    }
    if let Some(v) = src
        .get("repetition_penalty")
        .or_else(|| src.get("repeat_penalty"))
        .and_then(Value::as_f64)
    {
        if v > 0.0 {
            cfg.sampling.repetition_penalty = v as f32;
        }
    }
    if let Some(v) = src.get("repeat_last_n").and_then(Value::as_i64) {
        cfg.sampling.repeat_last_n = v;
    }
    if let Some(v) = src.get("presence_penalty").and_then(Value::as_f64) {
        cfg.sampling.presence_penalty = v as f32;
    }
    if let Some(v) = src.get("frequency_penalty").and_then(Value::as_f64) {
        cfg.sampling.frequency_penalty = v as f32;
    }
    if let Some(v) = src.get("dry_multiplier").and_then(Value::as_f64) {
        if v >= 0.0 {
            cfg.sampling.dry_multiplier = v as f32;
        }
    }
    if let Some(v) = src.get("dry_base").and_then(Value::as_f64) {
        if v >= 1.0 {
            cfg.sampling.dry_base = v as f32;
        }
    }
    if let Some(v) = src.get("dry_allowed_length").and_then(Value::as_u64) {
        cfg.sampling.dry_allowed_length = v as usize;
    }
    if let Some(v) = src.get("dry_penalty_last_n").and_then(Value::as_i64) {
        cfg.sampling.dry_penalty_last_n = v;
    }
    if let Some(v) = src.get("mirostat").and_then(Value::as_u64) {
        if v <= 2 {
            cfg.sampling.mirostat = v as u8;
        }
    }
    if let Some(v) = src.get("mirostat_tau").and_then(Value::as_f64) {
        if v > 0.0 {
            cfg.sampling.mirostat_tau = v as f32;
        }
    }
    if let Some(v) = src.get("mirostat_eta").and_then(Value::as_f64) {
        if v > 0.0 {
            cfg.sampling.mirostat_eta = v as f32;
        }
    }
    if let Some(seed_val) = src.get("seed") {
        if seed_val.is_null() {
            cfg.sampling.seed = None;
        } else if let Some(s) = seed_val.as_i64() {
            cfg.sampling.seed = if s < 0 { None } else { Some(s as u64) };
        } else if let Some(s) = seed_val.as_u64() {
            cfg.sampling.seed = Some(s);
        }
    }
    if let Some(v) = src.get("min_tokens").and_then(Value::as_u64) {
        cfg.sampling.min_tokens = v as usize;
    }
    if let Some(v) = src.get("ignore_eos").and_then(Value::as_bool) {
        cfg.sampling.ignore_eos = v;
    }
    if let Some(v) = src.get("speculative").and_then(Value::as_bool) {
        cfg.sampling.speculative = v;
    }
    if let Some(v) = src.get("priority").and_then(Value::as_i64) {
        cfg.sampling.priority = v.clamp(-1000, 1000) as i32;
    }
    if let Some(v) = body.get("system_prompt").and_then(Value::as_str) {
        cfg.system_prompt = v.to_owned();
    }
    if let Some(repack) = body.get("cpu_repack").and_then(Value::as_bool) {
        cpu_kernels::set_repack(repack);
    }
    if let Some(tier_val) = body.get("cpu_tier_cap") {
        if tier_val.is_null() || tier_val.as_str() == Some("") || tier_val.as_str() == Some("auto") {
            cpu_kernels::set_tier_cap(None);
            cfg.cpu_tier_cap = None;
        } else if let Some(name) = tier_val.as_str() {
            let tier = CpuTier::parse(name.trim()).ok_or_else(|| format!("unknown CPU tier: {name}"))?;
            cpu_kernels::set_tier_cap(Some(tier));
            cfg.cpu_tier_cap = Some(tier.name().to_owned());
        }
    }
    drop(cfg);

    if let Some(aliases) = body.get("aliases").and_then(Value::as_array) {
        let mut guard = state.aliases.write().unwrap();
        *guard = aliases
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
    }

    if let Some(rl) = body.get("rate_limit").and_then(Value::as_object) {
        let rpm = rl.get("requests_per_minute").and_then(Value::as_f64).filter(|&v| v > 0.0);
        let tpm = rl.get("tokens_per_minute").and_then(Value::as_f64).filter(|&v| v > 0.0);
        state.http.security.set_rate_limit(options::RateLimitSpec {
            requests_per_minute: rpm,
            tokens_per_minute: tpm,
        });
    }

    Ok(())
}

pub(in crate::server) async fn update_config(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    if let Err(msg) = apply_config_update(&state, &body) {
        return api_error(StatusCode::BAD_REQUEST, &msg);
    }
    Json(build_status_json(&state)).into_response()
}

/// `POST /api/studio/plan`: what a model needs on *this* computer (the server's own
/// machine), so a remote MCP caller plans against the server's hardware, not its own.
/// Body: `{"model": ..., "context": ..., "device": ...}`.
pub(in crate::server) async fn plan(Json(body): Json<Value>) -> Response {
    let model = body.get("model").and_then(Value::as_str).unwrap_or_default().trim();
    if model.is_empty() {
        return api_error(StatusCode::BAD_REQUEST, "name a model to plan for");
    }
    let context = body.get("context").and_then(Value::as_u64).and_then(|n| usize::try_from(n).ok()).filter(|n| *n > 0);
    let device = body.get("device").and_then(Value::as_str).unwrap_or("auto");
    let machine = match crate::plan::Machine::detect(device) {
        Ok(m) => m,
        Err(_) => crate::plan::Machine::cpu_only(crate::devices::host_free_memory_bytes(), crate::devices::host_total_memory_bytes()),
    };
    match crate::plan::build_report(model, &machine, context, None, false) {
        Ok(report) => Json(report.to_json()).into_response(),
        Err(e) => api_error(StatusCode::BAD_REQUEST, &e),
    }
}

pub(in crate::server) async fn hardware(
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    let run_bench = query.get("benchmark").is_some_and(|v| v == "true" || v == "1");
    let probe = tokio::task::spawn_blocking(move || {
        let devices: Vec<Value> = crate::devices::inventory()
            .into_iter()
            .map(|d| {
                let caps = d.caps();
                json!({
                    "id": d.spec,
                    "backend": d.backend,
                    "api": d.api.as_str(),
                    "index": d.local_index,
                    "name": d.info.name,
                    "description": d.info.description,
                    "dev_type": d.info.dev_type.as_str(),
                    "available": true,
                    "free_memory_bytes": d.info.free_memory_bytes,
                    "total_memory_bytes": d.info.total_memory_bytes,
                    "compute_units": d.info.description,
                    "bandwidth_gbs": Value::Null,
                    "unified_memory": caps.unified_memory,
                    "notes": if caps.notes.is_empty() { d.info.description.clone() } else { caps.notes.join(", ") },
                })
            })
            .collect();
        // NPUs that are found but cannot be used yet ("runtime missing", "not supported yet"); they are listed as unavailable
        let mut devices = devices;
        for notice in crate::backend::npu::status::notices() {
            devices.push(json!({
                "id": "npu-unavailable",
                "backend": "npu",
                "api": "native",
                "index": Value::Null,
                "name": notice.name,
                "description": notice.text,
                "dev_type": "accelerator",
                "available": false,
                "status": notice.status,
                "free_memory_bytes": 0,
                "total_memory_bytes": 0,
                "compute_units": notice.text,
                "bandwidth_gbs": Value::Null,
                "unified_memory": Value::Null,
                "notes": notice.text,
            }));
        }
        // AMD GPUs that are present but cannot run this binary's code (hip/hip_device.cu): listed as unavailable, with the reason
        #[cfg(feature = "hip")]
        for gpu in crate::backend::hip_arch::unusable() {
            let text = format!("present but not usable: {}", gpu.reason);
            devices.push(json!({
                "id": format!("hip:{}", gpu.ordinal),
                "backend": "hip",
                "api": "native",
                "index": gpu.ordinal,
                "name": gpu.name,
                "description": text,
                "dev_type": "gpu",
                "available": false,
                "status": "not_usable",
                "free_memory_bytes": 0,
                "total_memory_bytes": 0,
                "compute_units": text,
                "bandwidth_gbs": Value::Null,
                "unified_memory": Value::Null,
                "notes": text,
            }));
        }
        // a model split over several devices: each device says which layers it holds
        let layout = crate::parallel::config::global().and_then(|c| c.layout_json());
        if let Some(stages) = layout.as_ref().and_then(|l| l["stages"].as_array()) {
            for d in devices.iter_mut() {
                let spec = d["id"].as_str().unwrap_or_default().to_owned();
                let key = |s: &str| s.strip_prefix("wgpu-").unwrap_or(s).to_owned();
                if let Some(stage) = stages.iter().find(|s| s["devices"].as_array().is_some_and(|l| l.iter().any(|x| x.as_str().is_some_and(|x| key(x) == key(&spec))))) {
                    d["split"] = json!({ "stage": stage["stage"], "layers": stage["layers"], "share": stage["share"] });
                }
            }
        }
        let measured_bw = if run_bench {
            Some(crate::devices::measure_cpu_bandwidth_gbs())
        } else {
            None
        };
        let supported_tiers: Vec<&'static str> = cpu_kernels::supported_tiers()
            .into_iter()
            .map(|t| t.name())
            .collect();
        let capped_tiers: Vec<&'static str> = cpu_kernels::capped_tiers()
            .into_iter()
            .map(|t| t.name())
            .collect();
        json!({
            "arch": std::env::consts::ARCH,
            "os": std::env::consts::OS,
            "threads": crate::cpu_threads::active_threads(),
            "available_threads": crate::cpu_topology::detect().logical_count(),
            "threads_source": crate::cpu_threads::current().map_or("policy", |c| c.source),
            "cpu_topology": crate::cpu_topology::detect().to_json(),
            "host_free_memory_bytes": crate::devices::host_free_memory_bytes(),
            "available_memory_bytes": crate::catalog::available_memory_bytes(),
            "compiled_backends": crate::devices::compiled_backends(),
            "cpu_capabilities": crate::devices::cpu_capabilities(),
            "cpu_features": crate::devices::cpu_features(),
            "supported_cpu_tiers": supported_tiers,
            "capped_cpu_tiers": capped_tiers,
            "active_cpu_tier": capped_tiers.last().copied().unwrap_or("scalar"),
            "cpu_repack": cpu_kernels::repack_enabled(),
            "auto_order": crate::devices::auto_order(),
            "auto_choice": crate::devices::device_candidates("auto").ok().and_then(|chain| chain.first().map(|(backend, index)| if backend == "cpu" { "cpu".to_owned() } else { format!("{backend}:{index}") })),
            "measured_cpu_bandwidth_gbs": measured_bw,
            "device_fallbacks": crate::placement::report().to_json(),
            "split": layout,
            "devices": devices,
        })
    });
    // a graphics driver that hangs while it is asked must not leave the page waiting for ever
    match tokio::time::timeout(std::time::Duration::from_secs(60), probe).await {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &format!("the hardware check failed: {e}")),
        Err(_) => api_error(StatusCode::GATEWAY_TIMEOUT, "the hardware check did not finish within 60 seconds (a graphics driver may not answer)"),
    }
}

/// `POST /api/studio/gpu-check {"device": "cuda:0" | "all"}`: the "Test this GPU" button. Runs a quantized matrix product on the GPU and on the CPU
/// (`gpu_check.rs`) and answers one verdict per device.
pub(in crate::server) async fn gpu_check(body: Option<Json<Value>>) -> Response {
    let device = body.and_then(|Json(b)| b.get("device").and_then(Value::as_str).map(str::to_owned)).filter(|d| !d.is_empty());
    let work = tokio::task::spawn_blocking(move || crate::gpu_check::check(device.as_deref()));
    match tokio::time::timeout(std::time::Duration::from_secs(120), work).await {
        Ok(Ok(Ok(verdicts))) => Json(json!({ "results": verdicts.iter().map(crate::gpu_check::Verdict::to_json).collect::<Vec<_>>() })).into_response(),
        Ok(Ok(Err(e))) => api_error(StatusCode::BAD_REQUEST, &e),
        Ok(Err(e)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &format!("the GPU check failed: {e}")),
        Err(_) => api_error(StatusCode::GATEWAY_TIMEOUT, "the GPU check did not finish within 120 seconds (a graphics driver may not answer)"),
    }
}

async fn run_selftest_cpu(tier: Option<String>, saved_cap: Option<String>) -> Response {
    let result = tokio::task::spawn_blocking(move || {
        let out = crate::cpu_selftest::run_json(tier.as_deref());
        if let Some(cap_name) = saved_cap {
            if let Some(t) = CpuTier::parse(&cap_name) {
                cpu_kernels::set_tier_cap(Some(t));
            }
        }
        out
    })
    .await;

    match result {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(msg)) => api_error(StatusCode::BAD_REQUEST, &msg),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

pub(in crate::server) async fn selftest_cpu(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    let tier = body.get("tier").and_then(Value::as_str).map(str::to_owned);
    let saved_cap = state.studio_config.read().unwrap().cpu_tier_cap.clone();
    run_selftest_cpu(tier, saved_cap).await
}

pub(in crate::server) async fn selftest_cpu_setup(Json(body): Json<Value>) -> Response {
    let tier = body.get("tier").and_then(Value::as_str).map(str::to_owned);
    run_selftest_cpu(tier, None).await
}

pub(in crate::server) async fn models_hub(State(state): State<Arc<AppState>>) -> Response {
    let aliases = state.aliases.read().unwrap().clone();
    models_hub_with(json!({
        "name": state.model_name,
        "arch": state.model_arch,
        "size_bytes": state.facts.size_bytes,
        "parameters": state.facts.parameters,
        "parameter_size": state.facts.parameter_size(),
        "quantization": state.facts.quantization,
        "max_context": state.max_context,
        "trained_context": state.facts.trained_context,
        "digest": state.facts.digest,
        "aliases": aliases,
    }))
    .await
}

/// `models_hub_json` off the request thread (looking at the graphics cards can take a moment, or hang on a bad driver).
pub(in crate::server) async fn models_hub_with(loaded: Value) -> Response {
    let work = tokio::task::spawn_blocking(move || models_hub_json(loaded));
    match tokio::time::timeout(std::time::Duration::from_secs(60), work).await {
        Ok(Ok(value)) => Json(value).into_response(),
        Ok(Err(e)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
        Err(_) => api_error(StatusCode::GATEWAY_TIMEOUT, "the hardware check did not finish within 60 seconds (a graphics driver may not answer)"),
    }
}

/// General-purpose chat models that are known to run well, best first: what the Studio suggests when they fit into the memory.
const STARTER_MODELS: &[&str] = &[
    "qwen4:35b-a3b", "minicpm5:15b-a2.5b", "qwen3.5:9b", "qwen3:14b", "gpt-oss:20b", "nemotron3-nano:4b", "lfm3:1.7b", "gemma3:12b", "qwen3:8b", "llama3.1:8b", "qwen3.5:4b", "gemma3:4b", "phi4-mini:3.8b", "llama3.2:3b", "qwen3.5:0.8b",
];

/// The model page data: the loaded model (`Null` when the server runs without one), downloads and suggestions.
pub(in crate::server) fn models_hub_json(loaded: Value) -> Value {
    let avail_mem = crate::catalog::available_memory_bytes();
    let has_discrete_gpu = crate::devices::list_devices().iter().any(|d| d.dev_type == crate::devices::DeviceType::Gpu);
    let cached: Vec<Value> = crate::hub::list_cache()
        .unwrap_or_default()
        .into_iter()
        .map(|c| {
            json!({
                "name": c.reference,
                "revision": c.revision,
                "path": c.path.display().to_string(),
                "size_bytes": c.bytes,
                "note": c.note,
            })
        })
        .collect();

    // model files that are on this computer but not in the Studio's own list (Downloads, LM Studio, Ollama, a file in the models folder)
    let local_list = crate::hub::local_models();
    let known: std::collections::HashSet<String> = local_list.iter().map(|(p, _)| p.clone()).chain(cached.iter().filter_map(|c| c["path"].as_str().map(str::to_owned))).collect();
    let found: Vec<crate::model_scan::Found> = crate::model_scan::scan().into_iter().filter(|f| !known.contains(&f.path.display().to_string())).collect();
    // what is on disk for a catalog model: its cached download, an added file or a found file
    let installed_of = |entry: &crate::catalog::CatalogEntry| -> Option<Value> {
        let repo = format!("hf://{}/", entry.repo.to_ascii_lowercase());
        cached
            .iter()
            .find(|c| c["name"].as_str().is_some_and(|n| n.to_ascii_lowercase().starts_with(&repo)))
            .map(|c| json!({"ref": c["name"], "path": c["path"], "size_bytes": c["size_bytes"], "where": "downloaded"}))
            .or_else(|| {
                local_list
                    .iter()
                    .find(|(p, _)| crate::model_scan::file_is_entry(&file_name_of(p), &entry.name))
                    .map(|(p, s)| json!({"ref": p, "path": p, "size_bytes": s, "where": "added"}))
            })
            .or_else(|| {
                found
                    .iter()
                    .find(|f| crate::model_scan::file_is_entry(&f.name, &entry.name))
                    .map(|f| json!({"ref": f.path.display().to_string(), "path": f.path.display().to_string(), "size_bytes": f.size, "where": f.source}))
            })
    };

    let catalog: Vec<Value> = crate::catalog::catalog()
        .iter()
        .map(|entry| {
            let params_b = entry.parameters_billion().unwrap_or(7.0);
            let rec_quant = crate::catalog::recommend_quant(entry, avail_mem);
            let est_bytes = crate::catalog::estimate_quant_bytes(params_b, &rec_quant);
            // 2-bit and 1-bit quantizations run, but answer badly: a model that fits only that way counts as too large
            let very_low_quality = ["Q2", "IQ2", "IQ1"].iter().any(|p| rec_quant.to_ascii_uppercase().starts_with(p));
            let quants_list = if entry.quants.is_empty() {
                crate::catalog::DEFAULT_QUANTS.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>()
            } else {
                entry.quants.clone()
            };
            let variants: Vec<Value> = quants_list
                .iter()
                .map(|q| {
                    let b = crate::catalog::estimate_quant_bytes(params_b, q);
                    json!({
                        "quant": q,
                        "estimated_bytes": b,
                        "fits_memory": avail_mem == 0 || (b as f64) <= (avail_mem as f64) * 0.85,
                    })
                })
                .collect();
            let arch = entry.name.split([':', '-']).next().unwrap_or("llm").to_owned();
            let is_vision = entry.name.contains("vl") || entry.name.contains("vision") || entry.name.contains("gemma3");
            json!({
                "id": entry.name,
                "display_name": entry.name,
                "architecture": arch,
                "default_repo": entry.repo,
                "gguf_repo": entry.repo,
                "default_quant": entry.default_quant,
                "recommended_quant": rec_quant,
                "estimated_bytes": est_bytes,
                "parameters_billion": params_b,
                "context_length": 32768,
                "vision": is_vision,
                "fits": (avail_mem > 0).then_some(est_bytes as f64 * 1.15 <= avail_mem as f64 && !very_low_quality),
                "tags": quants_list,
                "variants": variants,
                "installed": installed_of(entry),
            })
        })
        .collect();

    // the largest models that run comfortably (at 4 bit they take at most 40 % of the memory, so they also answer quickly), one per family
    let mut picks: Vec<&Value> = Vec::new();
    for wanted in STARTER_MODELS {
        let Some(entry) = catalog.iter().find(|e| e["id"] == *wanted) else { continue };
        let params = entry["parameters_billion"].as_f64().unwrap_or(1000.0);
        let q4 = crate::catalog::estimate_quant_bytes(params, "Q4_K_M");
        // without a discrete graphics card the processor does the work: a model above 10 billion parameters would answer slowly
        let fast_enough = has_discrete_gpu || params <= 10.0;
        if avail_mem > 0 && fast_enough && q4 as f64 * 2.5 <= avail_mem as f64 {
            picks.push(entry);
        }
    }
    let mut families = Vec::new();
    let recommended: Vec<Value> = picks
        .into_iter()
        .filter(|e| {
            let family = e["architecture"].as_str().unwrap_or_default().to_owned();
            !families.contains(&family) && {
                families.push(family);
                true
            }
        })
        .take(3)
        .map(|e| e["id"].clone())
        .collect();
    json!({
        "available_memory_bytes": avail_mem,
        "model_options": super::studio_ops::saved_options_json(),
        "models_dir": crate::hub::cache_root().display().to_string(),
        "recommended": recommended,
        "loaded": loaded,
        "cached": cached,
        "local": crate::hub::local_models()
            .into_iter()
            .map(|(path, size)| json!({"path": path, "name": std::path::Path::new(&path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), "size_bytes": size}))
            .collect::<Vec<_>>(),
        "found": found
            .iter()
            .map(|f| json!({"path": f.path.display().to_string(), "name": f.name, "size_bytes": f.size, "source": f.source}))
            .collect::<Vec<_>>(),
        "catalog": catalog,
        "speech_offers": speech_offers(),
    })
}

fn file_name_of(path: &str) -> String {
    std::path::Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

pub(in crate::server) async fn hf_files(
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    let Some(repo) = query.get("repo").map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()) else {
        return api_error(StatusCode::BAD_REQUEST, "missing ?repo=owner/name query parameter");
    };
    let repo_clone = repo.clone();
    let res = tokio::task::spawn_blocking(move || crate::hub::repository_files(&repo_clone).map(|files| (files, crate::catalog::available_memory_bytes()))).await;
    match res {
        Ok(Ok((files, avail))) => {
            let mut gguf_files: Vec<Value> = files
                .iter()
                .filter(|(name, _)| name.to_ascii_lowercase().ends_with(".gguf"))
                .map(|(name, size)| {
                    json!({
                        "filename": name,
                        "size_bytes": size,
                        "quant": crate::hub::quant_of_filename(name),
                        "fits": (avail > 0 && *size > 0).then_some(*size as f64 * 1.15 <= avail as f64),
                    })
                })
                .collect();
            // what fits first, the largest (best quality) of those on top
            gguf_files.sort_by_key(|f| (f["fits"] != json!(true), std::cmp::Reverse(f["size_bytes"].as_u64().unwrap_or(0))));
            let all_files: Vec<Value> = files
                .into_iter()
                .map(|(name, size)| json!({"filename": name, "size_bytes": size}))
                .collect();
            Json(json!({
                "repo": repo,
                "gguf_files": gguf_files,
                "all_files": all_files,
            }))
            .into_response()
        }
        Ok(Err(err)) => api_error(StatusCode::BAD_GATEWAY, &err),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

pub(in crate::server) use super::studio_ops::{model_progress, pull_model};

/// A catalog name, a Hugging Face reference (`owner/repo[:QUANT]`, `hf://owner/repo/file.gguf`) or a local file, resolved to a file
/// on disk; downloads what is missing.
pub(super) fn resolve_model(spec: &str, quant: Option<&str>) -> Result<(std::path::PathBuf, String), String> {
    if std::path::Path::new(spec).exists() {
        return Ok((std::path::PathBuf::from(spec), spec.to_owned()));
    }
    let reference = if let Some(entry) = crate::catalog::find(spec) {
        let q = quant
            .map(str::to_owned)
            .unwrap_or_else(|| crate::catalog::recommend_quant(&entry, crate::catalog::available_memory_bytes()));
        format!("hf://{}:{}", entry.repo, q)
    } else if let Some(q) = quant.filter(|_| !spec.contains(':')) {
        format!("{spec}:{q}")
    } else {
        spec.to_owned()
    };
    crate::hub::clear_download_progress();
    let path = crate::hub::resolve(&reference, None, false)?;
    Ok((path, reference))
}

/// `POST /api/studio/models/local` with `{path}`: adds a GGUF file (or the GGUF files of a folder) from this computer to the models.
pub(in crate::server) async fn add_local_model(Json(body): Json<Value>) -> Response {
    let path = body.get("path").and_then(Value::as_str).unwrap_or_default().to_owned();
    match tokio::task::spawn_blocking(move || crate::hub::add_local_model(&path)).await {
        Ok(Ok(added)) => Json(json!({"added": added})).into_response(),
        Ok(Err(error)) => api_error(StatusCode::BAD_REQUEST, &error),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

/// `POST /api/studio/models/inspect` with `{path}`: what the path (a file, a folder or a Hugging Face name) is, before it is loaded.
pub(in crate::server) async fn inspect_model(Json(body): Json<Value>) -> Response {
    let path = body.get("path").and_then(Value::as_str).unwrap_or_default().to_owned();
    match tokio::task::spawn_blocking(move || crate::model_inspect::inspect(&path).to_json()).await {
        Ok(found) => Json(found).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

/// `GET /api/studio/fs/browse?path=`: the folders and the model files of a folder of this computer (local requests only).
pub(in crate::server) async fn browse_files(Query(query): Query<HashMap<String, String>>) -> Response {
    let path = query.get("path").cloned().unwrap_or_default();
    match tokio::task::spawn_blocking(move || crate::model_inspect::browse(&path)).await {
        Ok(Ok(listing)) => Json(listing).into_response(),
        Ok(Err(error)) => api_error(StatusCode::BAD_REQUEST, &error),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

/// `DELETE /api/studio/models/local` with `{path}`: takes the file off the list (the file stays on disk).
pub(in crate::server) async fn remove_local_model(Json(body): Json<Value>) -> Response {
    let path = body.get("path").and_then(Value::as_str).unwrap_or_default();
    crate::hub::remove_local_model(path);
    Json(json!({"status": "removed"})).into_response()
}

/// `GET /api/studio/hf-account`: whose Hugging Face token is in use (private and gated models need one).
pub(in crate::server) async fn hf_account() -> Response {
    match tokio::task::spawn_blocking(crate::hub::account).await {
        Ok(Ok(Some((name, source)))) => Json(json!({"signed_in": true, "name": name, "source": source})).into_response(),
        Ok(Ok(None)) => Json(json!({"signed_in": false})).into_response(),
        Ok(Err(error)) => Json(json!({"signed_in": false, "error": error})).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

/// `POST /api/studio/hf-account` with `{token}`: checks the token with Hugging Face and keeps it; an empty token signs out.
pub(in crate::server) async fn hf_login(Json(body): Json<Value>) -> Response {
    let token = body.get("token").and_then(Value::as_str).unwrap_or_default().to_owned();
    match tokio::task::spawn_blocking(move || crate::hub::save_token(&token)).await {
        Ok(Ok(Some(name))) => Json(json!({"signed_in": true, "name": name, "source": "saved"})).into_response(),
        Ok(Ok(None)) => Json(json!({"signed_in": false})).into_response(),
        Ok(Err(error)) => api_error(StatusCode::BAD_REQUEST, &error),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

/// `POST /api/studio/open-url` with `{url}`: opens a page of Hugging Face or of the fLLM project in the browser of the computer (the
/// window of the desktop app cannot open links itself).
pub(in crate::server) async fn open_url(Json(body): Json<Value>) -> Response {
    let url = body.get("url").and_then(Value::as_str).unwrap_or_default();
    let allowed = [
        "https://huggingface.co/",
        "https://github.com/Marco-Lu2508/fLLM",
        "https://registry.modelcontextprotocol.io/",
        "https://smithery.ai/",
        "https://www.skills.sh/",
        "https://skills.sh/",
    ];
    if !allowed.iter().any(|prefix| url.starts_with(prefix)) {
        return api_error(StatusCode::BAD_REQUEST, "only pages of Hugging Face, fLLM, or linked tool/skill directories can be opened");
    }
    super::super::open_browser(url);
    Json(json!({"status": "opened"})).into_response()
}

/// `GET /api/studio/models/search?q=...`: Hugging Face repositories with GGUF files, most downloaded first.
pub(in crate::server) async fn search_models(Query(query): Query<HashMap<String, String>>) -> Response {
    let text = query.get("q").map(|s| s.trim().to_owned()).unwrap_or_default();
    let res = tokio::task::spawn_blocking(move || crate::hub::search_models(&text, 20)).await;
    match res {
        Ok(Ok(found)) => Json(json!({"results": found})).into_response(),
        Ok(Err(err)) => api_error(StatusCode::BAD_GATEWAY, &err),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

/// The arguments this server was started with, but with `model` as its model (and without a fixed `--model-name`).
fn relaunch_args(model: &str) -> Vec<String> {
    relaunch_args_from(&std::env::args().skip(1).collect::<Vec<_>>(), model)
}

/// The arguments without any model flag.
pub(super) fn strip_model_args(given: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < given.len() {
        match given[i].as_str() {
            "--model" | "-m" | "--model-name" => i += 2,
            a if a.starts_with("--model=") || a.starts_with("--model-name=") => i += 1,
            other => {
                out.push(other.to_owned());
                i += 1;
            }
        }
    }
    out
}

/// The arguments for a voice load: the chat model stays, the speech flags change.
pub(super) fn voice_load_args(given: &[String], flag: &str, value: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < given.len() {
        match given[i].as_str() {
            a if a == flag => i += 2,
            a if a.strip_prefix(flag).is_some_and(|rest| rest.starts_with('=')) => i += 1,
            other => {
                out.push(other.to_owned());
                i += 1;
            }
        }
    }
    out.push(flag.to_owned());
    out.push(value.to_owned());
    out
}

/// Which speech models this server has loaded, for `/v1/models` and `/api/studio/status`:
/// the recogniser (the main model with a Qwen3-ASR tower, or the `--asr-model` sidecar) and
/// the voice output (`--tts-model`, or the main model itself). Clients offer a download and
/// load exactly when the matching part is missing; a part that failed to load names its reason
/// instead of reading as absent.
pub(in crate::server) fn speech_status(state: &AppState) -> Value {
    // the recogniser: the --asr-model sidecar when loaded, else this state carrying a tower
    let asr_loaded = state.asr_state.is_some() || state.asr.is_some();
    let asr_name = state.asr_state.as_ref().map(|s| s.model_name.clone()).or_else(|| state.asr.is_some().then(|| state.model_name.clone()));
    let (tts_loaded, tts_error, voices, languages) = match &state.tts {
        Some(Ok(model)) => {
            let voice_names: Vec<String> = model.config.talker.speakers.keys().cloned().collect();
            let langs: Vec<String> = model.config.talker.languages.keys().cloned().collect();
            (true, None, voice_names, langs)
        }
        Some(Err(e)) => (false, Some(e.clone()), Vec::new(), Vec::new()),
        None => (false, None, Vec::new(), Vec::new()),
    };
    json!({
        "asr_loaded": asr_loaded,
        "asr_model": asr_name,
        "tts_loaded": tts_loaded,
        "tts_error": tts_error,
        "voices": voices,
        "languages": languages,
    })
}

/// The speech models the clients offer to download and load, with the size and memory each
/// needs (from the real files on the Hub): the small recogniser and the voice checkpoint.
pub(super) fn speech_offers() -> Value {
    json!([
        {"role": "asr", "name": "qwen3-asr:0.6b", "repo": "Qwen/Qwen3-ASR-0.6B", "size_bytes": 1_876_000_000u64, "memory_bytes": 2_200_000_000u64, "license": "Apache-2.0"},
        {"role": "tts", "name": "qwen3-tts:0.6b", "repo": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "size_bytes": 2_500_000_000u64, "memory_bytes": 3_000_000_000u64, "license": "Apache-2.0"},
    ])
}

fn relaunch_args_from(given: &[String], model: &str) -> Vec<String> {
    let mut out = strip_model_args(given);
    out.push("--model".into());
    out.push(model.to_owned());
    out
}

/// Kills a process by pid (a timed-out probed replacement whose handle
/// sits in the reader thread): SIGKILL on Unix, `taskkill` on Windows.
fn kill_pid(pid: u32) {
    #[cfg(unix)]
    {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        unsafe {
            let _ = kill(pid as i32, 9);
        }
    }
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("taskkill").args(["/PID", &pid.to_string(), "/F"]).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status();
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
    }
}

/// `POST /api/studio/voice/load` with `{role: "asr" | "tts"}`: downloads the speech model for
/// the role (the small recogniser or the voice checkpoint) and restarts this server with it
/// loaded beside the chat model. The chat model and its downloads stay untouched; the reply
/// goes out before the restart, so the client waits for the server to answer again.
pub(in crate::server) async fn load_voice(Json(body): Json<Value>) -> Response {
    let role = body.get("role").and_then(Value::as_str).unwrap_or_default().trim().to_owned();
    let (flag, spec, need): (&str, &str, u64) = match role.as_str() {
        "asr" => ("--asr-model", "hf://Qwen/Qwen3-ASR-0.6B", 2_200_000_000),
        "tts" => ("--tts-model", "hf://Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", 3_000_000_000),
        other => {
            return api_error(
                StatusCode::BAD_REQUEST,
                &format!("unknown voice role {other:?} (use asr for the recogniser or tts for the voice)"),
            )
        }
    };
    // An already-downloaded checkpoint folder may be named directly
    // (`{"role":"tts","path":"/models/tts"}`): the load then skips the
    // download and checks the folder itself. Nothing is downloaded from
    // anywhere else, and the folder check below (TTS config / ASR
    // inspect) still decides whether it can load at all.
    let given_path = body.get("path").and_then(Value::as_str).map(str::trim).filter(|p| !p.is_empty()).map(std::path::PathBuf::from);
    // The replacement loads beside this server before the port changes
    // hands, so both must fit at once. When they do not, say
    // so and offer the restart without the net (the chat model unloads
    // first) instead of pretending the safe way would work.
    let free = crate::catalog::available_memory_bytes();
    let both_fit = free >= need.saturating_mul(2);
    if free < need {
        return api_error(
            StatusCode::BAD_REQUEST,
            &format!("not enough free memory on this machine to load the speech model (needs about {} MB, {} MB free)", need / 1_000_000, free / 1_000_000),
        );
    }
    // The download itself runs on the downloads queue (progress, cancel,
    // resume in the hub); this route waits for that download only, then
    // restarts with the checkpoint beside the chat model. With `path`
    // given, the folder is used as it stands and no download runs.
    let queued: Result<Result<u64, String>, tokio::task::JoinError> = match &given_path {
        Some(_) => Ok(Ok(0u64)),
        None => tokio::task::spawn_blocking(move || super::studio_ops::enqueue_download(spec, None)).await,
    };
    let download_id = match queued {
        Ok(Ok(id)) => id,
        Ok(Err(err)) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &err),
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1800);
    let path: Option<String> = if let Some(given) = given_path {
        Some(given.display().to_string())
    } else { loop {
        if std::time::Instant::now() > deadline {
            return api_error(StatusCode::REQUEST_TIMEOUT, "the speech model download did not finish in time; it continues in the downloads list");
        }
        let state = super::studio_ops::download_state(download_id);
        match state.as_deref() {
            Some("done") => break super::studio_ops::download_path(download_id),
            Some("failed") => {
                let message = super::studio_ops::download_error(download_id).unwrap_or_else(|| "the download failed".into());
                return api_error(StatusCode::BAD_GATEWAY, &message);
            }
            Some(_) => tokio::time::sleep(std::time::Duration::from_secs(1)).await,
            None => {
                // the entry was trimmed (or never queued): fall back to resolving directly
                break None;
            }
        }
    } };
    let path = match path {
        Some(p) => std::path::PathBuf::from(p),
        None => {
            let spec_owned = spec.to_string();
            let resolved = tokio::task::spawn_blocking(move || resolve_model(&spec_owned, None)).await;
            match resolved {
                Ok(Ok((path, _))) => path,
                Ok(Err(err)) => return api_error(StatusCode::BAD_REQUEST, &err),
                Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
            }
        }
    };
    if role == "tts" && !crate::tts::loader::is_tts_dir(&path) {
        return api_error(
            StatusCode::BAD_REQUEST,
            &format!("the downloaded voice is not a Qwen3-TTS checkpoint (no recognisable config.json in {})", path.display()),
        );
    }
    if role == "asr" {
        let checked = path.display().to_string();
        let found = tokio::task::spawn_blocking(move || crate::model_inspect::inspect(&checked)).await;
        let inspected = match found {
            Ok(found) if found.ok => found,
            Ok(found) => {
                let problem = found.problem.unwrap_or_else(|| "fLLM cannot use this recogniser.".into());
                let message = match found.fix {
                    Some(fix) => format!("{problem} {fix}"),
                    None => problem,
                };
                return api_error(StatusCode::BAD_REQUEST, &message);
            }
            Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
        };
        let _ = inspected;
    }
    let current = std::env::args().skip(1).collect::<Vec<_>>();
    let args = voice_load_args(&current, flag, &path.display().to_string());
    // The way back. The replacement is started with a
    // report pipe THIS process created for this load and hands it by
    // fd (never a file beside the program, never a fixed name whose
    // stale file from last time could pass for this load). It loads
    // beside this server at once (no pid wait: this server only leaves
    // after the report, and the report needs the load done) and writes
    // `loaded --tts-model` / `loaded --asr-model` on the pipe once the
    // speech model is loaded, before the bind. Only then does this
    // process exit and free the port for the patient bind. If it fails,
    // dies, or takes too long, this server kills and reaps it, never
    // exited, and answers `restart_failed` with the reason - the way
    // back, because the verdict travels on a pipe this process itself
    // handed out for this load, not whatever its own environment
    // happened to carry.
    if !both_fit {
        // Both at once do not fit: offer the restart without the net
        // (chat model unloads first) as the only honest way, and do not
        // start a replacement that would be OOM-killed beside this one.
        return api_error(
            StatusCode::BAD_REQUEST,
            &format!("both servers at once do not fit in memory (about {} MB free, the speech model needs about {} MB beside the chat model); free memory or restart the server by hand with the speech model so the chat model unloads first", free / 1_000_000, need / 1_000_000),
        );
    }
    let report_dir = std::env::temp_dir().join(format!("fllm-voice-load-{}-{}", std::process::id(), download_id));
    let _ = std::fs::create_dir_all(&report_dir);
    let ready_file = report_dir.join("loaded");
    let _ = std::fs::remove_file(&ready_file);
    let probed = match super::studio_ops::spawn_replacement_with_ready(args.clone(), false, &ready_file) {
        Ok(probed) => probed,
        Err(error) => {
            let _ = std::fs::remove_dir_all(&report_dir);
            return api_error(StatusCode::INTERNAL_SERVER_ERROR, &error);
        }
    };
    // The verdict read, bounded by a deadline, on the blocking pool
    // so that no tokio worker waits for the whole load. spawn_blocking
    // owns the probe; the
    // timeout wrapper still bounds it, and on timeout the child is
    // killed by pid so the blocked read ends.
    let replacement_pid = probed.child.id();
    let expected_flags: Vec<&str> = {
        let mut v: Vec<&str> = Vec::new();
        for f in ["--asr-model", "--tts-model"] {
            if args.iter().any(|a| a == f || a.strip_prefix(f).is_some_and(|r| r.starts_with('='))) {
                v.push(f);
            }
        }
        if v.is_empty() { v.push(flag); }
        v
    };
    let outcome = {
        let joined = tokio::task::spawn_blocking(move || -> (Result<Vec<String>, String>, Option<super::studio_ops::ProbedReplacement>) {
            let mut probed = probed;
            let verdicts = probed.await_outcome_all(&expected_flags);
            (verdicts, Some(probed))
        });
        let mut back_opt: Option<super::studio_ops::ProbedReplacement> = None;
        let verdict = match tokio::time::timeout(std::time::Duration::from_secs(180), joined).await {
            Ok(Ok((verdict, back))) => {
                back_opt = back;
                verdict
            }
            Ok(Err(e)) => Err(format!("the replacement probe failed: {e}")),
            Err(_) => {
                kill_pid(replacement_pid);
                Err("the replacement did not finish loading within 180 seconds".to_string())
            }
        };
        (verdict, back_opt)
    };
    let (outcome, mut probed_opt) = outcome;
    match &outcome {
        Ok(verdicts) if super::studio_ops::ProbedReplacement::accepts(verdicts, flag) => {
            // Loaded beside this server: reply, then exit so its bind
            // takes the port. The drain keeps its stdout pipe open for
            // the rest of its life (its banner prints there).
            if let Some(p) = probed_opt.as_mut() { p.drain_rest(); }
            super::studio_ops::exit_after_reply();
            Json(json!({"status": "restarting", "role": role, "model_path": path.display().to_string(), "download_id": download_id})).into_response()
        }
        Ok(other) => {
            if let Some(mut p) = probed_opt.take() { p.discard(); }
            let _ = std::fs::remove_dir_all(&report_dir);
            Json(json!({"status": "restart_failed", "role": role, "error": format!("the replacement reported {other:?} without loaded {flag}; the old server keeps running")})).into_response()
        }
        Err(reason) => {
            if let Some(mut p) = probed_opt.take() { p.discard(); }
            let log_tail = std::fs::read_to_string(report_dir.join("replacement.log")).unwrap_or_default();
            let _ = std::fs::remove_dir_all(&report_dir);
            let tail_note = if log_tail.trim().is_empty() { String::new() } else { format!(" Replacement log tail: {}", log_tail.trim().lines().rev().take(3).collect::<Vec<_>>().join(" | ")) };
            Json(json!({"status": "restart_failed", "role": role, "error": format!("{reason}{tail_note}; the old server keeps running")})).into_response()
        }
    }
}

/// `POST /api/studio/models/load` with `{model, quant?}`: gets the model (downloading it if needed), starts a new server process
/// with it and ends this one. The new process waits for the port, so the page only has to wait until the server answers again.
pub(in crate::server) async fn load_model(Json(body): Json<Value>) -> Response {
    let Some(spec) = body.get("model").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned) else {
        return api_error(StatusCode::BAD_REQUEST, "model specification is required");
    };
    let quant = body.get("quant").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned);
    // options that cannot work are turned down before anything is downloaded
    let requested = match super::studio_ops::requested_options(&body) {
        Ok(requested) => requested,
        Err(message) => return api_error(StatusCode::BAD_REQUEST, &message),
    };
    let current_args = std::env::args().skip(1).collect::<Vec<_>>();
    if let Some(options) = &requested {
        if let Err(message) = options.check_with_device(&super::studio_ops::device_of(&current_args)) {
            return api_error(StatusCode::BAD_REQUEST, &message);
        }
        // an NPU that is not ready is turned down here, with the reason, instead of after the restart
        if options.wants_npu() {
            let state = tokio::task::spawn_blocking(crate::backend::npu::status::state).await.unwrap_or("no_npu");
            if state != "ready" {
                return api_error(
                    StatusCode::BAD_REQUEST,
                    &format!("The NPU cannot be used yet: {}. See Settings, Hardware.", crate::backend::npu::status::state_text(state)),
                );
            }
        }
    }
    crate::hub::set_download_stop(crate::hub::STOP_NONE);
    let resolved = tokio::task::spawn_blocking(move || resolve_model(&spec, quant.as_deref())).await;
    let path = match resolved {
        Ok(Ok((path, _))) => path,
        Ok(Err(err)) => return api_error(StatusCode::BAD_REQUEST, &err),
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    };
    // a model the engine cannot use is turned down here, while the current one is still running; a folder, a .safetensors file or the
    // part of a split file is turned into what the server is started with
    let checked = path.display().to_string();
    let found = tokio::task::spawn_blocking(move || crate::model_inspect::inspect(&checked)).await;
    let path = match found {
        Ok(found) if found.ok => std::path::PathBuf::from(&found.path),
        Ok(found) => {
            let problem = found.problem.unwrap_or_else(|| "fLLM cannot use this model.".into());
            let message = match found.fix {
                Some(fix) => format!("{problem} {fix}"),
                None => problem,
            };
            return api_error(StatusCode::BAD_REQUEST, &message);
        }
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    };
    let model = path.display().to_string();
    let speculative = {
        let (requested, model, path) = (requested.clone(), model.clone(), path.clone());
        tokio::task::spawn_blocking(move || super::studio_ops::check_speculative(requested.as_ref(), &model, &path)).await
    };
    match speculative {
        Ok(Ok(())) => {}
        Ok(Err(message)) => return api_error(StatusCode::BAD_REQUEST, &message),
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
    let args = super::studio_ops::args_with_options(relaunch_args(&model), &model, requested);
    if let Err(error) = super::studio_ops::spawn_replacement(args, false) {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, &error);
    }
    crate::hub::remember_studio_model(&model);
    super::studio_ops::exit_after_reply();
    Json(json!({"status": "restarting", "model_path": model})).into_response()
}

pub(in crate::server) async fn delete_cached_model(Json(body): Json<Value>) -> Response {
    let Some(name) = body.get("name").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) else {
        return api_error(StatusCode::BAD_REQUEST, "cached reference name is required");
    };
    match crate::hub::remove_cached(name) {
        Ok(removed_count) => Json(json!({
            "status": "deleted",
            "removed": removed_count,
        }))
        .into_response(),
        Err(err) => api_error(StatusCode::BAD_REQUEST, &err),
    }
}

pub(in crate::server) async fn list_keys(State(state): State<Arc<AppState>>) -> Response {
    let rl = state.http.security.rate_limit_spec();
    Json(json!({
        "auth_required": state.http.security.auth_required(),
        "rate_limit": {
            "requests_per_minute": rl.requests_per_minute,
            "tokens_per_minute": rl.tokens_per_minute,
        },
        "keys": state.http.security.list_keys(),
    }))
    .into_response()
}

/// A new secret from the operating system's random source (24 bytes, 192 bits).
fn generate_random_api_key() -> Result<String, String> {
    let mut bytes = [0u8; 24];
    getrandom::fill(&mut bytes).map_err(|e| format!("the system random source is not available: {e}"))?;
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    Ok(format!("fllm-sk-{hex}"))
}

pub(in crate::server) async fn create_key(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> Response {
    // The server makes the secret (192 random bits) and shows it once; a `key` in the request is ignored, nobody has to invent one.
    let raw_key = match generate_random_api_key() {
        Ok(key) => key,
        Err(err) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, &err),
    };
    let label = body
        .get("label")
        .and_then(Value::as_str)
        .unwrap_or("Studio Key");
    let rpm = body.get("rpm").and_then(Value::as_f64).filter(|&v| v > 0.0);
    let tpm = body.get("tpm").and_then(Value::as_f64).filter(|&v| v > 0.0);

    let admin = body.get("admin").and_then(Value::as_bool).unwrap_or(false);
    // A telemetry-only key reads GET /v1/telemetry and nothing else (for `fllm-rs monitor`).
    // It never has the admin right.
    let telemetry_only = body.get("telemetry").and_then(Value::as_bool).unwrap_or(false);
    match state.http.security.add_key_scoped(&raw_key, label, rpm, tpm, admin && !telemetry_only, telemetry_only) {
        Ok(key_info) => Json(json!({
            "status": "created",
            "secret": raw_key,
            "key": key_info,
            "auth_required": state.http.security.auth_required(),
            "keys": state.http.security.list_keys(),
        }))
        .into_response(),
        Err(err) => api_error(StatusCode::BAD_REQUEST, &err),
    }
}

pub(in crate::server) async fn delete_key(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if state.http.security.remove_key(&id) {
        Json(json!({
            "status": "deleted",
            "id": id,
            "auth_required": state.http.security.auth_required(),
            "keys": state.http.security.list_keys(),
        }))
        .into_response()
    } else {
        api_error(StatusCode::NOT_FOUND, &format!("API key '{id}' not found"))
    }
}

// ------------------------------------------------------------------------------------------------------------------------------
// Updates: the app asks GitHub for a newer release and can fetch and start its installer
// ------------------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Default)]
struct UpdateInstall {
    /// `idle`, `downloading`, `started` or `failed`
    state: &'static str,
    written: u64,
    total: u64,
    message: String,
}

static UPDATE_INSTALL: std::sync::Mutex<UpdateInstall> = std::sync::Mutex::new(UpdateInstall { state: "idle", written: 0, total: 0, message: String::new() });

fn version_parts(version: &str) -> Vec<u64> {
    version.trim_start_matches('v').split(['.', '-']).map_while(|part| part.parse().ok()).collect()
}

/// The installer of this system in the assets of a release: `(file name, download URL)`.
fn installer_asset(assets: &[Value]) -> Option<(String, String)> {
    let wanted: &[&str] = if cfg!(windows) {
        &["-setup.exe"]
    } else if cfg!(target_os = "linux") {
        &[".AppImage", ".deb"]
    } else {
        &[]
    };
    wanted.iter().find_map(|suffix| {
        assets.iter().find_map(|asset| {
            let name = asset.get("name")?.as_str()?;
            let url = asset.get("browser_download_url")?.as_str()?;
            name.ends_with(suffix).then(|| (name.to_owned(), url.to_owned()))
        })
    })
}

fn check_update() -> Result<Value, String> {
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(30))
        .user_agent("fllm-rust/0.1")
        .build()
        .map_err(|e| e.to_string())?;
    let releases: Vec<Value> = client
        .get("https://api.github.com/repos/Marco-Lu2508/fLLM/releases?per_page=10")
        .send()
        .and_then(|r| r.error_for_status())
        .map_err(|e| format!("cannot ask GitHub for updates: {e}"))?
        .json()
        .map_err(|e| e.to_string())?;
    let current = env!("CARGO_PKG_VERSION");
    let newest = releases
        .iter()
        .filter(|r| !r.get("draft").and_then(Value::as_bool).unwrap_or(false))
        .max_by_key(|r| version_parts(r.get("tag_name").and_then(Value::as_str).unwrap_or_default()));
    let Some(release) = newest else {
        return Ok(json!({"current": current, "newer": false}));
    };
    let tag = release.get("tag_name").and_then(Value::as_str).unwrap_or_default();
    let newer = version_parts(tag) > version_parts(current);
    let assets = release.get("assets").and_then(Value::as_array).cloned().unwrap_or_default();
    let installer = installer_asset(&assets);
    Ok(json!({
        "current": current,
        "latest": tag.trim_start_matches('v'),
        "newer": newer,
        "page": release.get("html_url"),
        "installer": installer.map(|(name, _)| name),
    }))
}

/// `GET /api/studio/update`: is there a newer release, and how far is the installer download.
pub(in crate::server) async fn update_status() -> Response {
    match tokio::task::spawn_blocking(check_update).await {
        Ok(Ok(mut value)) => {
            let install = UPDATE_INSTALL.lock().unwrap_or_else(|e| e.into_inner()).clone();
            value["install"] = json!({"state": if install.state.is_empty() { "idle" } else { install.state }, "written": install.written, "total": install.total, "error": install.message});
            Json(value).into_response()
        }
        Ok(Err(error)) => Json(json!({"current": env!("CARGO_PKG_VERSION"), "newer": false, "error": error})).into_response(),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

fn set_install(state: &'static str, written: u64, total: u64, message: &str) {
    *UPDATE_INSTALL.lock().unwrap_or_else(|e| e.into_inner()) = UpdateInstall { state, written, total, message: message.to_owned() };
}

fn fetch_installer() -> Result<(), String> {
    let releases: Vec<Value> = reqwest::blocking::Client::builder()
        .user_agent("fllm-rust/0.1")
        .build()
        .map_err(|e| e.to_string())?
        .get("https://api.github.com/repos/Marco-Lu2508/fLLM/releases?per_page=10")
        .send()
        .and_then(|r| r.error_for_status())
        .map_err(|e| format!("cannot ask GitHub for updates: {e}"))?
        .json()
        .map_err(|e| e.to_string())?;
    let release = releases
        .iter()
        .filter(|r| !r.get("draft").and_then(Value::as_bool).unwrap_or(false))
        .max_by_key(|r| version_parts(r.get("tag_name").and_then(Value::as_str).unwrap_or_default()))
        .ok_or("no release found")?;
    let assets = release.get("assets").and_then(Value::as_array).cloned().unwrap_or_default();
    let (name, url) = installer_asset(&assets).ok_or("this release has no installer for this system")?;
    let target = std::env::temp_dir().join(&name);
    let mut response = reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(20))
        .timeout(std::time::Duration::from_secs(3600))
        .user_agent("fllm-rust/0.1")
        .build()
        .map_err(|e| e.to_string())?
        .get(&url)
        .send()
        .and_then(|r| r.error_for_status())
        .map_err(|e| format!("cannot download the installer: {e}"))?;
    let total = response.content_length().unwrap_or(0);
    let mut file = std::fs::File::create(&target).map_err(|e| format!("cannot write {}: {e}", target.display()))?;
    let mut written = 0u64;
    let mut buffer = vec![0u8; 256 * 1024];
    loop {
        let n = std::io::Read::read(&mut response, &mut buffer).map_err(|e| format!("download interrupted: {e}"))?;
        if n == 0 {
            break;
        }
        std::io::Write::write_all(&mut file, &buffer[..n]).map_err(|e| e.to_string())?;
        written += n as u64;
        set_install("downloading", written, total, "");
    }
    drop(file);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755));
    }
    // the installer asks to close the app before it replaces it
    let started = if cfg!(windows) {
        std::process::Command::new(&target).spawn().map(|_| ())
    } else if name.ends_with(".AppImage") {
        std::process::Command::new(&target).spawn().map(|_| ())
    } else {
        std::process::Command::new("xdg-open").arg(&target).spawn().map(|_| ())
    };
    started.map_err(|e| format!("cannot start the installer {}: {e}", target.display()))?;
    set_install("started", written, total, &target.display().to_string());
    Ok(())
}

/// `POST /api/studio/update/install`: downloads the installer of the newest release in the background and starts it.
pub(in crate::server) async fn update_install() -> Response {
    {
        let mut state = UPDATE_INSTALL.lock().unwrap_or_else(|e| e.into_inner());
        if state.state == "downloading" {
            return api_error(StatusCode::CONFLICT, "the installer is already downloading");
        }
        *state = UpdateInstall { state: "downloading", ..UpdateInstall::default() };
    }
    let spawned = std::thread::Builder::new().name("fllm-update".into()).spawn(|| {
        if let Err(error) = fetch_installer() {
            set_install("failed", 0, 0, &error);
        }
    });
    if let Err(e) = spawned {
        set_install("failed", 0, 0, &e.to_string());
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, "cannot start the download");
    }
    Json(json!({"status": "started"})).into_response()
}

#[cfg(test)]
mod tests {
    use super::relaunch_args_from;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn a_model_change_keeps_every_other_option() {
        let out = relaunch_args_from(&args(&["serve", "--model", "old.gguf", "--port", "9000", "--model-name", "old", "--ctx", "8192"]), "new.gguf");
        assert_eq!(out, args(&["serve", "--port", "9000", "--ctx", "8192", "--model", "new.gguf"]));
        let out = relaunch_args_from(&args(&["studio", "--model=old.gguf", "--model-name=x"]), "new.gguf");
        assert_eq!(out, args(&["studio", "--model", "new.gguf"]));
        let out = relaunch_args_from(&args(&["serve"]), "m.gguf");
        assert_eq!(out, args(&["serve", "--model", "m.gguf"]));
    }
}
