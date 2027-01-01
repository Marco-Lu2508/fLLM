//! The proxy of the router: authenticate the tenant, queue fairly, pick the backend
//! (model filter, session stickiness, advertised prefix blocks, weighted prefix
//! hash, load-aware), forward the request, retry exactly once on a second backend
//! *before the first byte* (a connect error or a 5xx before any body byte), and stream
//! the answer through. The tenant slot, the queue place and the backend in-flight
//! count live inside the response body stream: they are released when the stream
//! ends, errors, or the client leaves — never at the headers. The chosen backend,
//! the tenant and the trace id ride back in headers (`x-fllm-backend`,
//! `x-fllm-tenant`, `traceparent`); a caller-supplied traceparent is kept verbatim.
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::backend::Backend;
use super::prefix::{block_hashes, pick_by_blocks};
use super::session::pick_for_new_session;
use super::state::RouterState;
use super::usage::TokenUsage;

/// How many characters of the prompt decide the hash pick (system + first user turn).
pub const PREFIX_CHARS: usize = 2048;

/// The text whose hash decides the backend: system message, then the first user message,
/// then the raw prompt (the rule of the first router, kept).
pub fn prefix_text(body: &Value) -> String {
    if let Some(messages) = body.get("messages").and_then(Value::as_array) {
        let mut out = String::new();
        for message in messages {
            let role = message.get("role").and_then(Value::as_str).unwrap_or("");
            let text = match message.get("content") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(parts)) => parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect::<Vec<_>>().join(" "),
                _ => String::new(),
            };
            if text.is_empty() {
                continue;
            }
            out.push_str(&text);
            out.push('\u{1f}');
            if out.chars().count() >= PREFIX_CHARS {
                break;
            }
            if role == "user" {
                break;
            }
        }
        return out.chars().take(PREFIX_CHARS).collect();
    }
    body.get("prompt").and_then(Value::as_str).map(|p| p.chars().take(PREFIX_CHARS).collect()).unwrap_or_default()
}

/// The session hash of a request: the prefix hash (stable over the turns of a conversation).
pub fn session_hash(prefix: &str) -> u64 {
    let digest = Sha256::digest(prefix.as_bytes());
    let mut slot = [0u8; 8];
    slot.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(slot)
}

/// The backends that may answer users for `model`: decode role, routable, and serving
/// the requested model (a backend with no model serves the fleet's single model; a
/// request without a model may go anywhere decode-capable).
pub fn user_backends(backends: &[Arc<Backend>], model: &str) -> Vec<Arc<Backend>> {
    backends.iter().filter(|b| b.serves_users() && b.is_routable() && b.serves_model(model)).cloned().collect()
}

/// The weighted hash pick over the routable backends (load-aware: a backend under load
/// is skipped when a lighter one is free). Load is the router's own in-flight count plus
/// what the backend reported (waiting + running).
pub fn pick_by_load(backends: &[Arc<Backend>], session: u64) -> Option<Arc<Backend>> {
    pick_by_load_model(backends, session, "")
}

/// The load of one backend for the picks: what it reported (waiting + running)
/// plus the router's own in-flight count.
pub fn backend_load(backend: &Backend) -> f64 {
    let (waiting, running) = backend.reported_load();
    // a gauge reading beyond any possible queue depth is a broken counter
    // (a wrapped u64), not load: ignore it instead of pinning every session
    // to the other backend for ever
    let sane = |value: Option<f64>| match value {
        Some(v) if v.is_finite() && (0.0..1.0e9).contains(&v) => v,
        _ => 0.0,
    };
    sane(waiting) + sane(running) + backend.in_flight() as f64
}

/// As [`pick_by_load`], restricted to backends serving `model` in a user-facing role.
pub fn pick_by_load_model(backends: &[Arc<Backend>], session: u64, model: &str) -> Option<Arc<Backend>> {
    let routable: Vec<Arc<Backend>> = user_backends(backends, model);
    if routable.is_empty() {
        return None;
    }
    let loads: Vec<f64> = routable.iter().map(|backend| backend_load(backend)).collect();
    let lightest = loads.iter().copied().fold(f64::INFINITY, f64::min);
    let candidates: Vec<Arc<Backend>> = routable
        .iter()
        .zip(&loads)
        .filter(|(_, load)| **load <= lightest + 1.0)
        .map(|(backend, _)| backend.clone())
        .collect();
    pick_for_new_session(session, &candidates).or_else(|| routable.first().cloned())
}

fn error_body(message: &str) -> Value {
    json!({"error": {"message": message, "type": "invalid_request_error"}})
}

fn unauthorized() -> Response {
    (StatusCode::UNAUTHORIZED, Json(error_body("missing or wrong API key"))).into_response()
}

fn refused(status: StatusCode, message: &str, retry_after: Option<u64>) -> Response {
    let mut response = (status, Json(error_body(message))).into_response();
    if let Some(seconds) = retry_after {
        if let Ok(value) = HeaderValue::from_str(&seconds.max(1).to_string()) {
            response.headers_mut().insert(axum::http::header::RETRY_AFTER, value);
        }
    }
    response
}

/// The tenant key a request presents (Bearer, then x-api-key) — for the lookup only.
fn presented_key(headers: &HeaderMap) -> Option<String> {
    presented_key_pub(headers)
}

/// As [`presented_key`], visible to the admin routes.
pub fn presented_key_pub(headers: &HeaderMap) -> Option<String> {
    if let Some(value) = headers.get(axum::http::header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        let trimmed = value.trim();
        if trimmed.len() > 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
            return Some(trimmed[7..].trim().to_owned());
        }
    }
    headers.get("x-api-key").and_then(|v| v.to_str().ok()).map(str::trim).filter(|v| !v.is_empty()).map(str::to_owned)
}

/// A JSON POST to `base + path` authenticated with the router's own node key (when
/// configured), never with the tenant's: the caller's key stops at the router.
fn authed_post(state: &RouterState, base: &str, path: &str, _headers: &HeaderMap, payload: Value) -> reqwest::RequestBuilder {
    let mut request = state.client.post(format!("{base}{path}")).json(&payload);
    if let Some(key) = &state.node_key {
        request = request.bearer_auth(key);
    }
    request
}

/// A valid caller traceparent is kept verbatim (one trace id from client to engine,
/// proven by the collector stand-in test); otherwise the router mints one.
fn traceparent_from(headers: &HeaderMap, minted: &str) -> String {
    if let Some(value) = headers.get("traceparent").and_then(|v| v.to_str().ok()) {
        let parts: Vec<&str> = value.split('-').collect();
        let hex = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_hexdigit());
        if parts.len() == 4 && hex(parts[1]) && parts[1].len() == 32 && hex(parts[2]) && parts[2].len() == 16 {
            return value.to_owned();
        }
    }
    minted.to_owned()
}


/// Token ids of a chat body, asked of the engine's render route (the ids the engine
/// would run, chat template included). `None` when the engine does not answer or the
/// body is not a chat body: the block pick then simply does not apply.
async fn prompt_ids(state: &Arc<RouterState>, target: &Arc<Backend>, headers: &HeaderMap, body: &Value) -> Option<Vec<i64>> {
    let mut payload = serde_json::Map::new();
    for field in ["messages", "tools", "chat_template_kwargs", "model"] {
        if let Some(value) = body.get(field) {
            payload.insert(field.to_owned(), value.clone());
        }
    }
    let mut request = state.client.post(format!("{}/v1/chat/completions/render", target.url().trim_end_matches('/'))).json(&Value::Object(payload));
    if let Some(key) = &state.node_key {
        request = request.bearer_auth(key);
    }
    let _ = headers;
    let reply = request.timeout(std::time::Duration::from_millis(100)).send().await.ok()?;
    if !reply.status().is_success() {
        return None;
    }
    let doc: Value = reply.json().await.ok()?;
    let ids = doc.pointer("/1/0/prompt_token_ids")?;
    ids_from(ids)
}

/// Marks the forwarded body so a streamed answer carries its usage chunk even when the
/// client did not ask for one (the router counts tokens itself and strips the chunk
/// again when the client did not want it). Returns whether the client asked.
fn ensure_include_usage(body: &mut Value) -> bool {
    let asked = body.get("stream_options").and_then(|v| v.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
    if body.get("stream").and_then(Value::as_bool).unwrap_or(false) {
        if body.get("stream_options").is_none() {
            body["stream_options"] = json!({"include_usage": true});
        } else if !asked {
            body["stream_options"]["include_usage"] = json!(true);
        }
    }
    asked
}

fn ids_from(value: &Value) -> Option<Vec<i64>> {
    let ids: Vec<i64> = value.as_array()?.iter().map(Value::as_i64).collect::<Option<_>>()?;
    (!ids.is_empty()).then_some(ids)
}

/// Token ids of a request's prompt as the prefill server will see them.
async fn prefill_prompt_ids(state: &RouterState, prefill: &Backend, headers: &HeaderMap, body: &Value) -> Option<Vec<i64>> {
    let post = |path: &str, payload: Value| authed_post(state, &prefill.url(), path, headers, payload);
    if body.get("messages").is_some() {
        let reply: Value = post("/v1/chat/completions/render", body.clone()).send().await.ok()?.json().await.ok()?;
        return ids_from(&reply[1][0]["prompt_token_ids"]);
    }
    match body.get("prompt")? {
        Value::String(text) => {
            let reply: Value = post("/tokenize", json!({"content": text})).send().await.ok()?.json().await.ok()?;
            ids_from(&reply["tokens"])
        }
        array @ Value::Array(_) => ids_from(array),
        _ => None,
    }
}

/// Prefill the prompt on `prefill` and push its KV blocks to `decode`. `true`: arrived.
async fn hand_over(state: &RouterState, prefill: &Backend, decode: &Backend, headers: &HeaderMap, body: &Value) -> bool {
    let Some(ids) = prefill_prompt_ids(state, prefill, headers, body).await else { return false };
    let post = |path: &str, payload: Value| authed_post(state, &prefill.url(), path, headers, payload);
    let mut prefill_request = json!({"prompt": ids, "max_tokens": 1, "temperature": 0, "stream": false});
    if let Some(model) = body.get("model") {
        prefill_request["model"] = model.clone();
    }
    match post("/v1/completions", prefill_request).send().await {
        Ok(r) if r.status().is_success() => {}
        _ => return false,
    }
    match post("/admin/disagg/export", json!({"tokens": ids, "target": decode.url()})).send().await {
        Ok(r) if r.status().is_success() => r.json::<Value>().await.is_ok_and(|v| v["blocks"].as_u64().is_some_and(|n| n > 0)),
        _ => false,
    }
}

/// The main proxy handler (every path that is not a router route).
pub async fn proxy(State(state): State<Arc<RouterState>>, request: Request) -> Response {
    let started = Instant::now();
    let config = state.snapshot();
    if state.shutting_down.load(std::sync::atomic::Ordering::Relaxed) {
        state.metrics.refused.fetch_add(1, Ordering::Relaxed);
        return refused(StatusCode::SERVICE_UNAVAILABLE, "the router is finishing its streams before ending; retry on another router", Some(5));
    }
    let presented = presented_key(request.headers());
    let Some(tenant) = state.lookup_tenant(presented.as_deref()) else {
        state.metrics.refused.fetch_add(1, Ordering::Relaxed);
        return unauthorized();
    };
    // one trace id end to end: a caller's valid traceparent is kept verbatim
    let traceparent = traceparent_from(request.headers(), &state.tracer.traceparent());
    let (parts, body) = request.into_parts();
    let method = parts.method.clone();
    let path = parts.uri.path().to_owned();
    let query = parts.uri.query().map(str::to_owned);
    let bytes = match axum::body::to_bytes(body, config.max_body_bytes).await {
        Ok(bytes) => bytes,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(error_body(&format!("cannot read the body: {e}")))).into_response(),
    };
    let parsed = serde_json::from_slice::<Value>(&bytes).ok();
    // model allow list of the tenant (only for requests that name a model)
    let model = parsed.as_ref().and_then(|body| body.get("model")).and_then(Value::as_str).unwrap_or("").to_owned();
    if !model.is_empty() && !tenant.allows_model(&model) {
        state.metrics.refused.fetch_add(1, Ordering::Relaxed);
        return refused(StatusCode::FORBIDDEN, &format!("the API key '{}' may not use the model '{model}'", tenant.label()), None);
    }
    // /v1/models joins the configured and learned model lists of the decode backends
    if method == axum::http::Method::GET && (path == "/v1/models" || path.starts_with("/v1/models/")) {
        return models_response(&state, &path);
    }
    // places the fleet may run at once (learned from the engines' sequence slots)
    {
        let places: usize = state.backends().iter().filter(|b| b.serves_users()).filter_map(|b| b.places_limit()).sum();
        if places > 0 {
            state.queue.set_places(places);
        }
    }
    // rate limits of the tenant
    if matches!(method, axum::http::Method::POST) {
        if let Err(retry) = tenant.admit() {
            tenant.rejected.fetch_add(1, Ordering::Relaxed);
            state.metrics.refused.fetch_add(1, Ordering::Relaxed);
            return refused(StatusCode::TOO_MANY_REQUESTS, "rate limit reached for this API key; retry after the time in the Retry-After header", Some(retry.as_secs()));
        }
        tenant.accepted.fetch_add(1, Ordering::Relaxed);
    }
    // concurrency place of the tenant (held until the answer ends)
    let tenant_guard = match tenant.clone().acquire() {
        Ok(guard) => guard,
        Err(retry) => {
            state.metrics.refused.fetch_add(1, Ordering::Relaxed);
            return refused(StatusCode::TOO_MANY_REQUESTS, "this key already runs its concurrency limit; retry after the time in the Retry-After header", Some(retry.as_secs()));
        }
    };
    // fair queue between tenants (inference requests wait for their turn).
    // How long a request may wait is a setting, global or per tenant
    // (`queue_timeout_secs` / tenant `queue_timeout_secs`): thirty seconds of
    // waiting are normal under load, so the default is generous.
    let inference = matches!(method, axum::http::Method::POST)
        && (path.starts_with("/v1/chat") || path.starts_with("/v1/completions") || path.starts_with("/v1/messages") || path.starts_with("/v1/responses"));
    let mut _queue_permit = if inference {
        let limit = tenant.queue_timeout().unwrap_or(config.queue_timeout);
        match state.queue.enqueue_within(&tenant.label(), tenant.priority(), limit).await {
            Ok(permit) => Some(permit),
            Err(retry) => {
                state.metrics.refused.fetch_add(1, Ordering::Relaxed);
                return refused(StatusCode::TOO_MANY_REQUESTS, "the request waited too long for a free place in the queue; retry after the time in the Retry-After header", Some(retry.as_secs()));
            }
        }
    } else {
        None
    };

    let prefix = parsed.as_ref().map(prefix_text).unwrap_or_default();
    let session = session_hash(&prefix);
    let backends = state.backends();
    let candidates_pool = user_backends(&backends, &model);
    // a named model nobody serves: 404 with the list of what is served
    if !model.is_empty() && candidates_pool.is_empty() && !backends.iter().any(|b| b.serves_users() && b.serves_model(&model)) {
        let known = known_models(&backends);
        state.metrics.refused.fetch_add(1, Ordering::Relaxed);
        return refused(StatusCode::NOT_FOUND, &format!("unknown model '{model}'; served models: {}", known.join(", ")), None);
    }
    // 1) session stickiness (only inside the model+decode pool; a busy sticky backend
    //    still wins for its own session, which is the point of the cache) — but a
    //    sticky backend that stopped being routable (down, breaker open, draining)
    //    never wins: the session falls through to the load pick instead of pinning
    //    every later request of the conversation to a dead server
    let mut first = {
        let table = state.sessions.lock().unwrap_or_else(|e| e.into_inner());
        table.get(session).filter(|b| candidates_pool.iter().any(|c| c.url() == b.url() && c.is_routable()))
    };
    // ids a render produced for this request, forwarded to the chosen engine so it
    // does not tokenize again (point 8); None when no render happened
    let mut rendered_ids: Option<Vec<i64>> = None;
    // 2) advertised prefix blocks (token ids: from the body, or tokenized at the engine
    //    for chat; never for salted requests; block size learned from the engine)
    if first.is_none() {
        if let Some(body) = parsed.as_ref() {
            let salted = body.get("cache_salt").is_some_and(|v| !v.is_null());
            if !salted {
                // token ids: from the body when given, else tokenized at a candidate
                // engine (the render route: exactly the ids the engine would run), so
                // chat requests — nearly all of them — use the block pick too
                let mut ids = match body.get("prompt").and_then(Value::as_array) {
                    Some(list) => {
                        let ids: Vec<i64> = list.iter().filter_map(Value::as_i64).collect();
                        (ids.len() == list.len()).then_some(ids)
                    }
                    None => None,
                };
                // Render only when it can change the pick: more than one candidate
                // advertises prefix blocks (an index entry exists for it). The render
                // goes to the least-loaded candidate and is capped at 100 ms, so a
                // hanging engine costs at most 100 ms, never seconds; with one
                // backend (or none advertising) the pick is already decided and no
                // request is spent on tokenizing.
                let advertisers: Vec<&std::sync::Arc<Backend>> = candidates_pool
                    .iter()
                    .filter(|backend| state.blocks.has_entries(&backend.url()))
                    .collect();
                if ids.is_none() && body.get("messages").is_some() && advertisers.len() > 1 {
                    let target = advertisers.iter().min_by_key(|b| b.in_flight()).expect("advertisers is non-empty");
                    ids = prompt_ids(&state, target, &parts.headers, body).await;
                    if ids.is_some() {
                        rendered_ids = ids.clone();
                    }
                }
                if let Some(ids) = ids.filter(|ids| ids.len() >= 16) {
                    let size = backends.iter().filter_map(|b| b.block_size()).next().unwrap_or(16);
                    let hashes = block_hashes(&ids, size);
                    first = pick_by_blocks(&state.blocks, &candidates_pool, &hashes, session);
                }
            }
        }
    }
    // 3) weighted, load-aware hash pick over the model+decode pool
    if first.is_none() {
        first = pick_by_load_model(&backends, session, &model);
    }
    let Some(first) = first else {
        state.metrics.refused.fetch_add(1, Ordering::Relaxed);
        return refused(StatusCode::SERVICE_UNAVAILABLE, "no healthy backend", Some(5));
    };
    {
        let mut table = state.sessions.lock().unwrap_or_else(|e| e.into_inner());
        table.put(session, first.clone());
    }
    // disaggregated prefill/decode, when configured (kept working as before)
    let mut disagg_tag: Option<&'static str> = None;
    let prefills = state.prefill_backends();
    if !prefills.is_empty() && method == axum::http::Method::POST && matches!(path.as_str(), "/v1/chat/completions" | "/v1/completions") {
        if let (Some(body), Some(prefill)) = (parsed.as_ref(), prefills.iter().filter(|b| b.is_routable()).min_by_key(|b| b.in_flight()).cloned()) {
            let moved = hand_over(&state, &prefill, &first, &parts.headers, body).await;
            disagg_tag = Some(if moved { "transferred" } else { "fallback" });
        }
    }
    // candidates: the chosen backend first, then exactly one retry candidate from the
    // same model+decode pool. A backend whose breaker is open but whose cool-down
    // passed may be that retry candidate as the single claimed half-open probe.
    let mut candidates = vec![first.clone()];
    let mut claimed_probe: Option<std::sync::Arc<Backend>> = None;
    for backend in &candidates_pool {
        if backend.url() == first.url() {
            continue;
        }
        candidates.push(backend.clone());
        break;
    }
    if candidates.len() < 2 {
        for backend in &backends {
            if backend.url() == first.url() || !backend.serves_users() || !backend.serves_model(&model) {
                continue;
            }
            if backend.try_claim_half_open() {
                claimed_probe = Some(backend.clone());
                candidates.push(backend.clone());
                break;
            }
        }
    }
    // a probe claim that never gets used (the first backend answered) is released at once
    struct ProbeRelease(Option<std::sync::Arc<Backend>>);
    impl Drop for ProbeRelease {
        fn drop(&mut self) {
            if let Some(backend) = &self.0 {
                backend.note_probe_done();
            }
        }
    }
    let probe_release = ProbeRelease(claimed_probe.clone());
    let req_method = reqwest::Method::from_bytes(method.as_str().as_bytes()).unwrap_or(reqwest::Method::POST);
    let window = config.breaker_window;
    let threshold = config.breaker_threshold;
    let open_for = config.breaker_open_for;
    let is_stream = parts.headers.get(axum::http::header::ACCEPT).and_then(|v| v.to_str().ok()).is_some_and(|v| v.contains("text/event-stream"))
        || parsed.as_ref().and_then(|b| b.get("stream")).and_then(Value::as_bool).unwrap_or(false);
    // a computed answer that comes in one piece (not a GET, which answers at once)
    let whole_answer = !is_stream && method == axum::http::Method::POST;
    let mut last_error = "no backend answered".to_owned();
    let mut attempt: u32 = 0;
    let mut response_out: Option<Response> = None;
    for backend in candidates {
        attempt += 1;
        if attempt > 1 {
            backend.retries.fetch_add(1, Ordering::Relaxed);
            state.metrics.retries.fetch_add(1, Ordering::Relaxed);
        }
        let _in_flight = backend.begin_request();
        let mut url = format!("{}{}", backend.url().trim_end_matches('/'), path);
        if let Some(query) = &query {
            url.push('?');
            url.push_str(query);
        }
        let mut headers = HeaderMap::new();
        for (name, value) in parts.headers.iter() {
            // the tenant key stops at the router; the node key (below) talks to engines
            if name == axum::http::header::HOST || name == axum::http::header::CONTENT_LENGTH || name == axum::http::header::AUTHORIZATION || name == "x-api-key" || name == "api-key" {
                continue;
            }
            headers.insert(name.clone(), value.clone());
        }
        if let Some(key) = &state.node_key {
            if let Ok(value) = HeaderValue::from_str(&format!("Bearer {key}")) {
                headers.insert(axum::http::header::AUTHORIZATION, value);
            }
        }
        // send the rendered ids on, only to the engine the render was for: the engine
        // re-renders and compares before trusting them (its template check)
        if let Some(ids) = &rendered_ids {
            let joined: Vec<String> = ids.iter().map(i64::to_string).collect();
            if let Ok(value) = HeaderValue::from_str(&joined.join(",")) {
                headers.insert("x-fllm-prompt-token-ids", value);
            }
        }
        if let Ok(value) = HeaderValue::from_str(&traceparent) {
            headers.insert("traceparent", value);
        }
        // streams always ask the engine for its usage chunk (stripped again below when
        // the client did not ask), so the record counts tokens without include_usage too
        // stream_options.include_usage exists only on chat/completions; /v1/messages
        // and /v1/responses carry their usage anyway and would refuse the field on
        // some engines, so it is added there never
        let usage_path = path == "/v1/chat/completions" || path == "/v1/completions";
        let forward_bytes = match &parsed {
            Some(body) if usage_path && body.get("stream").and_then(Value::as_bool).unwrap_or(false) => {
                let mut modified = body.clone();
                let _ = ensure_include_usage(&mut modified);
                axum::body::Bytes::from(serde_json::to_vec(&modified).unwrap_or_else(|_| bytes.to_vec()))
            }
            _ => bytes.clone(),
        };
        let client_asked_usage = parsed.as_ref().and_then(|b| b.get("stream_options")).and_then(|v| v.get("include_usage")).and_then(Value::as_bool).unwrap_or(false);
        // How long the backend may take for the response head: `request_timeout_secs`, the
        // same span the client's `read_timeout` allows between two pieces of a stream.
        // Without a stream the head comes only with the finished answer, so this is a limit
        // for the whole generation. An answer that is too long says nothing about the
        // backend (the health probe finds one that hangs): it ends with 504, is not computed
        // a second time on another backend and does not count against the breaker. Otherwise
        // four long requests of one user would close healthy backends to everybody.
        let head_limit = config.request_timeout;
        let too_long = || {
            state.metrics.refused.fetch_add(1, Ordering::Relaxed);
            backend.note_probe_done();
            refused(StatusCode::GATEWAY_TIMEOUT, &format!("the answer was not finished within {} seconds (request_timeout_secs); ask with \"stream\": true, for fewer tokens, or raise the limit", head_limit.as_secs()), None)
        };
        let outcome = tokio::time::timeout(head_limit, state.client.request(req_method.clone(), &url).headers(headers).body(forward_bytes).send()).await;
        let outcome = match outcome {
            Err(_) if whole_answer => {
                response_out = Some(too_long());
                break;
            }
            Ok(Err(e)) if whole_answer && e.is_timeout() && !e.is_connect() => {
                response_out = Some(too_long());
                break;
            }
            Ok(result) => result,
            Err(_) => {
                backend.note_outcome(false, window, threshold, open_for);
                last_error = format!("{} did not answer within {} seconds (request_timeout_secs)", backend.url(), head_limit.as_secs());
                continue;
            }
        };
        match outcome {
            Ok(response) => {
                let status = response.status().as_u16();
                if (500..600).contains(&status) {
                    backend.note_outcome(false, window, threshold, open_for);
                    last_error = format!("{} answered {status}", backend.url());
                    continue;
                }
                backend.note_outcome(true, window, threshold, open_for);
                // read the whole body for usage counting when it is small or not streaming;
                // a stream is forwarded chunk by chunk and counted on the way
                // Hop-by-hop headers of the backend response must not ride along: the
                // engine answers with content-length (its exact body size), but the
                // router may strip a usage event from a stream (or the client may
                // hang up mid-answer), so the forwarded length differs. Copying the
                // backend's content-length made hyper close the connection with an
                // empty reply instead of delivering the body (real engine behind
                // the router: every answer cut). The body is streamed without a
                // length (chunked) or set with its exact size below.
                let copied: Vec<(axum::http::HeaderName, HeaderValue)> = response.headers().iter()
                    .filter(|(name, _)| *name != axum::http::header::CONTENT_LENGTH
                        && *name != "transfer-encoding" && *name != "connection")
                    .map(|(name, value)| (name.clone(), value.clone())).collect();
                let mut out = Response::new(Body::empty());
                *out.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY);
                for (name, value) in copied {
                    out.headers_mut().insert(name, value);
                }
                if let Ok(value) = HeaderValue::from_str(&backend.url()) {
                    out.headers_mut().insert("x-fllm-backend", value);
                }
                if let Ok(value) = HeaderValue::from_str(&traceparent) {
                    out.headers_mut().insert("traceparent", value);
                }
                if let Ok(value) = HeaderValue::from_str(&tenant.label()) {
                    out.headers_mut().insert("x-fllm-tenant", value);
                }
                if let Some(tag) = disagg_tag {
                    out.headers_mut().insert("x-fllm-disagg", HeaderValue::from_static(tag));
                }
                state.metrics.routed.fetch_add(1, Ordering::Relaxed);
                let usage = if is_stream {
                    count_stream(&state, response, out, &tenant, &model, &path, status, started, &traceparent, backend.clone(), tenant_guard, _queue_permit.take(), client_asked_usage)
                } else {
                    // the body of an answer in one piece has the same limit once more
                    match tokio::time::timeout(head_limit, response.bytes()).await {
                        Ok(Ok(body_bytes)) => {
                            let usage = count_plain(&body_bytes);
                            finish(&state, &tenant, &model, &path, status, &usage, started, &traceparent, &backend.url());
                            if let Ok(value) = HeaderValue::from_str(&body_bytes.len().to_string()) {
                                out.headers_mut().insert(axum::http::header::CONTENT_LENGTH, value);
                            }
                            *out.body_mut() = Body::from(body_bytes);
                            out
                        }
                        Err(_) if whole_answer => {
                            response_out = Some(too_long());
                            break;
                        }
                        Ok(Err(e)) if whole_answer && e.is_timeout() => {
                            response_out = Some(too_long());
                            break;
                        }
                        Ok(Err(e)) => {
                            // a cut non-streaming answer is a 502, never an empty 200
                            backend.note_outcome(false, window, threshold, open_for);
                            last_error = format!("{} cut its answer: {e}", backend.url());
                            continue;
                        }
                        Err(_) => {
                            backend.note_outcome(false, window, threshold, open_for);
                            last_error = format!("{} did not finish its non-streaming answer within {} seconds (request_timeout_secs)", backend.url(), head_limit.as_secs());
                            continue;
                        }
                    }
                };
                response_out = Some(usage);
                break;
            }
            Err(e) => {
                backend.note_outcome(false, window, threshold, open_for);
                last_error = format!("{} did not answer: {e}", backend.url());
            }
        }
    }
    drop(probe_release);
    match response_out {
        Some(response) => response,
        None => {
            state.metrics.refused.fetch_add(1, Ordering::Relaxed);
            refused(StatusCode::BAD_GATEWAY, &last_error, Some(2))
        }
    }
}


/// The model names the fleet serves (configured first, then learned), de-duplicated.
fn known_models(backends: &[Arc<Backend>]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for backend in backends {
        if !backend.serves_users() {
            continue;
        }
        for model in backend.model_names() {
            if !out.contains(&model) {
                out.push(model);
            }
        }
    }
    out
}

/// `GET /v1/models` (and `/v1/models/{id}`) joined over the decode backends.
fn models_response(state: &RouterState, path: &str) -> Response {
    let backends = state.backends();
    let models = known_models(&backends);
    if let Some(id) = path.strip_prefix("/v1/models/") {
        if models.iter().any(|m| m == id) {
            return Json(json!({"id": id, "object": "model", "created": 0, "owned_by": "fllm"})).into_response();
        }
        return refused(StatusCode::NOT_FOUND, &format!("unknown model '{id}'; served models: {}", models.join(", ")), None);
    }
    let data: Vec<Value> = models.iter().map(|m| json!({"id": m, "object": "model", "created": 0, "owned_by": "fllm"})).collect();
    Json(json!({"object": "list", "data": data})).into_response()
}

/// The usage of a non-streaming answer (its `usage` object).
fn count_plain(bytes: &[u8]) -> TokenUsage {
    match serde_json::from_slice::<Value>(bytes) {
        Ok(value) => TokenUsage::from_value(&value),
        Err(_) => TokenUsage::default(),
    }
}

/// Charges the tenant, writes the usage record and the trace span of a finished request.
#[allow(clippy::too_many_arguments)]
fn finish(state: &RouterState, tenant: &super::tenant::Tenant, model: &str, route: &str, status: u16, usage: &TokenUsage, started: Instant, traceparent: &str, backend_url: &str) {
    tenant.charge_tokens(usage.prompt_tokens + usage.completion_tokens);
    if let Some(log) = &state.usage {
        log.record(crate::server::usage::UsageRecord {
            ts: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
            tenant_id: tenant.label(),
            tenant_label: tenant.label(),
            model: model.to_owned(),
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
            cached_tokens: usage.cached_tokens,
            latency_ms: started.elapsed().as_millis() as u64,
            status,
            prompt_text: None,
        });
    }
    state.tracer.record(traceparent, route, backend_url, &tenant.label(), model, status, usage.prompt_tokens, usage.completion_tokens);
}

/// Owns everything a streamed answer must release at its end: the tenant slot, the
/// queue place and the backend in-flight count. Its `Drop` runs whether the stream
/// finishes, errors, or the client leaves early (the body drops the stream), and only
/// then writes the usage record — a client that leaves mid-stream still pays for the
/// tokens already produced.
struct StreamGuards {
    // held for their Drop side effects (slot/place/in-flight release at stream end)
    #[allow(dead_code)]
    tenant_guard: super::tenant::TenantGuard,
    #[allow(dead_code)]
    queue_permit: Option<super::queue::QueuePermit>,
    #[allow(dead_code)]
    backend_in_flight: super::backend::InFlightOwned,
    usage: std::sync::Arc<std::sync::Mutex<TokenUsage>>,
    finish: Option<FinishJob>,
}

struct FinishJob {
    state: Arc<RouterState>,
    tenant: Arc<super::tenant::Tenant>,
    model: String,
    route: String,
    status: u16,
    started: Instant,
    traceparent: String,
    url: String,
    backend: Arc<Backend>,
    window: usize,
    threshold: f64,
    open_for: std::time::Duration,
}

impl Drop for StreamGuards {
    fn drop(&mut self) {
        if let Some(job) = self.finish.take() {
            let usage = *self.usage.lock().unwrap_or_else(|e| e.into_inner());
            finish(&job.state, &job.tenant, &job.model, &job.route, job.status, &usage, job.started, &job.traceparent, &job.url);
        }
    }
}

/// Forwards a streamed answer chunk by chunk, counts the tokens on the way, and finishes
/// the usage record and the trace when the stream ends (or the client goes away). A
/// backend that dies mid-stream yields an error event to the client (the connection
/// breaks) instead of a silent normal end; the tenant slot, queue place and in-flight
/// count are owned by the body and released on drop.
#[allow(clippy::too_many_arguments)]
fn count_stream(
    state: &Arc<RouterState>,
    response: reqwest::Response,
    mut out: Response,
    tenant: &Arc<super::tenant::Tenant>,
    model: &str,
    route: &str,
    status: u16,
    started: Instant,
    traceparent: &str,
    backend: Arc<Backend>,
    tenant_guard: super::tenant::TenantGuard,
    queue_permit: Option<super::queue::QueuePermit>,
    client_asked_usage: bool,
) -> Response {
    // The in-flight guard for this backend is created here and owned by the body.
    // (begin_request on the chosen backend was already counted by the caller attempt;
    // that guard is dropped before this function returns, so create the body guard now.)
    let backend_in_flight = backend.begin_request_owned();
    let usage_cell: std::sync::Arc<std::sync::Mutex<TokenUsage>> = std::sync::Arc::new(std::sync::Mutex::new(TokenUsage { prompt_tokens: 0, completion_tokens: 0, cached_tokens: 0 }));
    let tenant = tenant.clone();
    let model = model.to_owned();
    let route = route.to_owned();
    let trace = traceparent.to_owned();
    let url = backend.url();
    let state = state.clone();
    let backend_for_job = backend.clone();
    let guards = StreamGuards {
        tenant_guard,
        queue_permit,
        backend_in_flight,
        usage: usage_cell.clone(),
        finish: Some(FinishJob {
            state: state.clone(),
            tenant: tenant.clone(),
            model: model.clone(),
            route: route.clone(),
            status,
            started,
            traceparent: trace.clone(),
            url: url.clone(),
            backend: backend_for_job,
            window: 20,
            threshold: 0.5,
            open_for: std::time::Duration::from_secs(30),
        }),
    };
    let body = Body::from_stream(async_stream::stream! {
        // the guards live in the stream: dropping the stream (client went away) drops them
        let _guards = guards;
        let mut stream = response.bytes_stream();
        // counted and stripped event by event as it passes; nothing is collected whole
        let mut tap = super::usage::SseTap::new(!client_asked_usage);
        let mut backend_cut = false;
        while let Some(chunk) = stream.next().await {
            match chunk {
                Ok(bytes) => {
                    let forward = tap.feed(&bytes);
                    if !forward.is_empty() {
                        yield Ok::<_, std::io::Error>(axum::body::Bytes::from(forward));
                    }
                }
                Err(e) => {
                    backend_cut = true;
                    yield Err::<axum::body::Bytes, std::io::Error>(std::io::Error::new(std::io::ErrorKind::BrokenPipe, format!("backend cut the stream: {e}")));
                    break;
                }
            }
        }
        let tail = tap.finish();
        if !tail.is_empty() {
            yield Ok::<_, std::io::Error>(axum::body::Bytes::from(tail));
        }
        if backend_cut {
            state.metrics.backend_cut.fetch_add(1, Ordering::Relaxed);
        }
        let usage = tap.usage();
        if let Ok(mut cell) = _guards.usage.lock() {
            *cell = usage;
        }
        if backend_cut {
            // a backend that dies mid-answer counts as a failure for its breaker
            if let Some(job) = _guards.finish.as_ref() {
                job.backend.note_outcome(false, job.window, job.threshold, job.open_for);
            }
        }
        // guards drop here (normal end) or when the client drops the body (Drop impl)
    });
    *out.body_mut() = body;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_prefix_always_lands_on_the_same_backend() {
        let a = Arc::new(Backend::new(super::super::config::BackendSpec::plain("http://a")));
        let b = Arc::new(Backend::new(super::super::config::BackendSpec::plain("http://b")));
        let list = vec![a, b];
        let first = pick_by_load(&list, session_hash("You are a helpful assistant")).unwrap();
        for _ in 0..20 {
            assert_eq!(pick_by_load(&list, session_hash("You are a helpful assistant")).unwrap().url(), first.url());
        }
    }

    #[test]
    fn the_prefix_is_system_plus_first_user_turn() {
        let body = json!({"messages": [
            {"role": "system", "content": "short."},
            {"role": "user", "content": "hello?"},
            {"role": "assistant", "content": "hi."},
            {"role": "user", "content": "more?"}
        ]});
        let text = prefix_text(&body);
        assert!(text.contains("short."));
        assert!(text.contains("hello?"));
        assert!(!text.contains("more?"), "later turns must not move the routing: {text}");
    }

    #[test]
    fn different_prefixes_spread_over_the_backends() {
        let list = vec![
            Arc::new(Backend::new(super::super::config::BackendSpec::plain("http://a"))),
            Arc::new(Backend::new(super::super::config::BackendSpec::plain("http://b"))),
            Arc::new(Backend::new(super::super::config::BackendSpec::plain("http://c"))),
        ];
        let mut seen = std::collections::HashMap::new();
        for i in 0..64 {
            let backend = pick_by_load(&list, session_hash(&format!("system prompt number {i}"))).unwrap();
            *seen.entry(backend.url()).or_insert(0) += 1;
        }
        assert_eq!(seen.len(), 3, "all backends are used: {seen:?}");
    }

    #[test]
    fn a_completion_prompt_works_too() {
        assert_eq!(prefix_text(&json!({"prompt": "ein satz"})), "ein satz");
    }

    #[test]
    fn token_ids_are_read_strictly() {
        assert_eq!(ids_from(&json!([1, 2, 3])), Some(vec![1, 2, 3]));
        assert_eq!(ids_from(&json!([])), None);
        assert_eq!(ids_from(&json!([1, "x"])), None);
        assert_eq!(ids_from(&json!(null)), None);
        // the render route answers [conversation, [{prompt_token_ids}]]
        let reply = json!([[], [{"prompt": "x", "prompt_token_ids": [5, 6]}]]);
        assert_eq!(ids_from(&reply[1][0]["prompt_token_ids"]), Some(vec![5, 6]));
    }

    #[test]
    fn a_down_backend_is_never_picked() {
        let down = Arc::new(Backend::new(super::super::config::BackendSpec::plain("http://a")));
        let up = Arc::new(Backend::new(super::super::config::BackendSpec::plain("http://b")));
        down.note_probe(false);
        let list = vec![down, up];
        for i in 0..32 {
            let backend = pick_by_load(&list, session_hash(&format!("prefix {i}"))).unwrap();
            assert_eq!(backend.url(), "http://b");
        }
    }

    #[test]
    fn without_a_healthy_backend_there_is_no_route() {
        let down = Arc::new(Backend::new(super::super::config::BackendSpec::plain("http://a")));
        down.note_probe(false);
        assert!(pick_by_load(&[down], session_hash("x")).is_none());
    }

    /// A server that needs `delay` for every answer and counts its requests.
    async fn slow_engine(delay: std::time::Duration) -> (String, Arc<std::sync::atomic::AtomicUsize>) {
        let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = hits.clone();
        let app = axum::Router::new().fallback(move || {
            let seen = seen.clone();
            async move {
                seen.fetch_add(1, Ordering::Relaxed);
                tokio::time::sleep(delay).await;
                "{}"
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (url, hits)
    }

    #[tokio::test]
    async fn answers_over_the_time_limit_neither_repeat_nor_close_the_backends() {
        let (a, hits_a) = slow_engine(std::time::Duration::from_secs(20)).await;
        let (b, hits_b) = slow_engine(std::time::Duration::from_secs(20)).await;
        let mut config = super::super::config::RouterConfig::default();
        config.backends.push(super::super::config::BackendSpec::plain(&a));
        config.backends.push(super::super::config::BackendSpec::plain(&b));
        config.request_timeout = std::time::Duration::from_millis(300);
        let state = RouterState::new(config).expect("state builds");
        for i in 0..6 {
            let body = json!({"messages": [{"role": "user", "content": format!("write a long story {i}")}]}).to_string();
            let request = Request::builder().method("POST").uri("/v1/chat/completions").header("content-type", "application/json").body(Body::from(body)).unwrap();
            let answer = proxy(State(state.clone()), request).await;
            assert_eq!(answer.status(), StatusCode::GATEWAY_TIMEOUT, "request {i}");
        }
        assert_eq!(hits_a.load(Ordering::Relaxed) + hits_b.load(Ordering::Relaxed), 6, "no answer is computed twice");
        assert!(state.backends().iter().all(|backend| backend.is_routable()), "both healthy backends stay open for everybody");
    }
}
