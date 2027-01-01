//! The admin and observability surface of the router: `/health`, `/ready`, `/router/stats`,
//! `/router/metrics`, and when an admin listener is configured the same routes live there
//! alone (the proxy refuses them on the public listener and vice versa — enforced in
//! `super::serve`). Drain: `POST /router/drain {url}` stops new work on one backend while
//! its streams finish; the backend leaves the pick the moment it drains. Reload:
//! `POST /router/reload` re-reads the config file (path from `--config`, kept in the state
//! by `serve`) and swaps it without dropping a stream.
use std::sync::Arc;

use axum::extract::{Json, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};

use super::state::RouterState;

/// The admin routes need an admin tenant key whenever tenants are configured — on the
/// public port and on the admin listener alike. With NO tenants configured there is no
/// key to check, so the routes belong on the admin listener alone (the loopback one):
/// on the public port they answer 403 to everybody (without an admin
/// key these routes are never public). A request that arrives behind a forwarding proxy
/// (X-Forwarded-For or Forwarded present) with no tenants configured is refused too: a
/// loopback listener behind a proxy on the same machine would otherwise offer the admin
/// routes to the world (see docs/cluster.md). Returns Some(refusal) or None. The gate in
/// `super::serve` calls this BEFORE it takes a permit or reads a body, so a stranger
/// without a key can neither hold a permit nor hold the gate open.
pub fn admin_refusal(state: &RouterState, headers: &HeaderMap) -> Option<Response> {
    if state.snapshot().tenants.is_empty() {
        // behind a forwarding proxy there is no key to sort the caller out: refuse
        if forwarded(headers) {
            return Some((StatusCode::FORBIDDEN, Json(json!({"error": {"message": "the admin routes refuse requests that arrive behind a forwarding proxy (X-Forwarded-For/Forwarded) when no tenant key is configured; configure tenants or serve the proxy from the same loopback without forwarding these routes", "type": "invalid_request_error"}}))).into_response());
        }
        // No tenants are configured, so the router itself has no key to check.
        // The routes are then allowed ONLY where the listener itself is not
        // public: on the loopback admin listener, or on a public listener that
        // is bound to loopback (127.0.0.1/localhost, the single-node form).
        // Where the public listener faces the network (0.0.0.0 or another
        // address), the routes answer 403 to everybody: configure tenants (one
        // of them admin), or move them to a loopback admin listener.
        let admin_listen = state.snapshot().admin_listen;
        let loopback_admin = admin_listen.starts_with("127.0.0.1") || admin_listen.starts_with("localhost") || admin_listen.starts_with("[::1]");
        if state.on_admin_listener.load(std::sync::atomic::Ordering::Relaxed) && loopback_admin {
            return None;
        }
        let listen = state.snapshot().listen;
        let loopback_public = listen.starts_with("127.0.0.1") || listen.starts_with("localhost") || listen.starts_with("[::1]");
        if loopback_public {
            return None;
        }
        return Some((StatusCode::FORBIDDEN, Json(json!({"error": {"message": "the admin routes need an admin listener on loopback (--admin-listen 127.0.0.1:9090) or an admin tenant key; with no tenants they are never public", "type": "invalid_request_error"}}))).into_response());
    }
    let presented = super::proxy::presented_key_pub(headers);
    if state.is_admin_key(presented.as_deref()) {
        None
    } else {
        Some((StatusCode::UNAUTHORIZED, Json(json!({"error": {"message": "the admin routes need an admin API key", "type": "invalid_request_error"}}))).into_response())
    }
}

/// Whether the request arrived behind a forwarding proxy (its headers say so).
pub fn forwarded(headers: &HeaderMap) -> bool {
    headers.contains_key("x-forwarded-for") || headers.contains_key("forwarded")
}

pub async fn health(State(state): State<Arc<RouterState>>) -> Response {
    let backends = state.backends();
    let up = backends.iter().filter(|b| b.is_routable()).count();
    let status = if up == 0 { StatusCode::SERVICE_UNAVAILABLE } else { StatusCode::OK };
    (status, Json(json!({"status": if up == 0 { "down" } else { "ok" }, "backends_routable": up, "backends": backends.len()}))).into_response()
}

pub async fn ready(State(state): State<Arc<RouterState>>) -> Response {
    // From the termination signal on, readiness is gone at once (the listener
    // still accepts for connect_drain_seconds, see `super::serve`), so a load
    // balancer takes the pod out while running streams still finish.
    if state.shutting_down.load(std::sync::atomic::Ordering::Relaxed) {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"status": "draining", "backends_routable": 0, "backends": state.backends().len()}))).into_response();
    }
    health(State(state)).await
}

pub async fn stats(State(state): State<Arc<RouterState>>, headers: HeaderMap) -> Response {
    if let Some(refusal) = admin_refusal(&state, &headers) {
        return refusal;
    }
    let backends = state.backends();
    Json(json!({
        "routed": state.metrics.routed.load(std::sync::atomic::Ordering::Relaxed),
        "refused": state.metrics.refused.load(std::sync::atomic::Ordering::Relaxed),
        "retries": state.metrics.retries.load(std::sync::atomic::Ordering::Relaxed),
        "client_cut": state.metrics.client_cut.load(std::sync::atomic::Ordering::Relaxed),
        "backend_cut": state.metrics.backend_cut.load(std::sync::atomic::Ordering::Relaxed),
        "queue_waiting": state.queue.waiting(),
        "queue_capacity": state.snapshot().queue_capacity,
        "sessions_bound": state.sessions.lock().unwrap_or_else(|e| e.into_inner()).len(),
        "backends": backends.iter().map(|b| b.stats()).collect::<Vec<_>>(),
        "disaggregated": !state.prefill_backends().is_empty(),
    }))
    .into_response()
}

pub async fn metrics(State(state): State<Arc<RouterState>>, headers: HeaderMap) -> Response {
    if let Some(refusal) = admin_refusal(&state, &headers) {
        return refusal;
    }
    let body = state.metrics.render(&state.backends());
    ([(axum::http::header::CONTENT_TYPE, "text/plain; version=0.0.4")], body).into_response()
}

/// `POST /router/drain {"url": "http://a:8000", "drain": true}`: stop new work on one backend.
pub async fn drain(State(state): State<Arc<RouterState>>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if let Some(refusal) = admin_refusal(&state, &headers) {
        return refusal;
    }
    let Some(url) = body["url"].as_str() else {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "a url is required"}))).into_response();
    };
    let draining = body["drain"].as_bool().unwrap_or(true);
    for backend in state.backends() {
        if backend.url() == url {
            backend.set_draining(draining);
            state.audit_record("router.drain", "admin", json!({"url": url, "drain": draining}));
            return Json(json!({"url": url, "draining": draining, "in_flight": backend.in_flight()})).into_response();
        }
    }
    (StatusCode::NOT_FOUND, Json(json!({"error": format!("no backend {url}")}))).into_response()
}

/// `POST /router/reload`: re-reads the configuration file and swaps it in.
pub async fn reload(State(state): State<Arc<RouterState>>, headers: HeaderMap) -> Response {
    if let Some(refusal) = admin_refusal(&state, &headers) {
        return refusal;
    }
    match state.reload_from_file() {
        Ok(()) => {
            state.audit_record("router.reload", "admin", json!({}));
            Json(json!({"reloaded": true})).into_response()
        }
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state_without_tenants(listen: &str, admin_listen: &str) -> Arc<RouterState> {
        let mut config = super::super::config::RouterConfig::default();
        config.backends.push(super::super::config::BackendSpec::plain("http://a:8000"));
        config.listen = listen.to_owned();
        config.admin_listen = admin_listen.to_owned();
        RouterState::new(config).expect("state builds")
    }

    #[tokio::test]
    async fn ready_answers_503_from_the_signal_on() {
        let state = state_without_tenants("127.0.0.1:8080", "");
        let ok = ready(State(state.clone())).await;
        assert_eq!(ok.status(), StatusCode::OK, "ready before the signal (no backend routable means 503 only when shut down or down; up here because health needs a routable backend)");
        state.shutting_down.store(true, std::sync::atomic::Ordering::Relaxed);
        let stopped = ready(State(state)).await;
        assert_eq!(stopped.status(), StatusCode::SERVICE_UNAVAILABLE, "ready answers 503 at once from the signal on");
    }

    #[test]
    fn a_forwarded_request_is_refused_when_no_tenant_is_configured() {
        let state = state_without_tenants("127.0.0.1:8080", "");
        let mut headers = HeaderMap::new();
        headers.insert("x-forwarded-for", axum::http::HeaderValue::from_static("203.0.113.9"));
        let refusal = admin_refusal(&state, &headers).expect("a proxied request is refused without tenants");
        assert_eq!(refusal.status(), StatusCode::FORBIDDEN);
        let mut headers = HeaderMap::new();
        headers.insert("forwarded", axum::http::HeaderValue::from_static("for=203.0.113.9"));
        assert_eq!(admin_refusal(&state, &headers).expect("the Forwarded header refuses too").status(), StatusCode::FORBIDDEN);
        // with a tenant key configured the key decides (a proxy in front is the
        // normal shape then): no refusal for a wrong key beyond the usual 401, and
        // an admin key passes even when forwarded headers are present
        let mut config = super::super::config::RouterConfig::default();
        config.backends.push(super::super::config::BackendSpec::plain("http://a:8000"));
        config.listen = "127.0.0.1:8080".into();
        config.tenants.push(super::super::config::TenantSpec { label: "adm".into(), key: "kadm".into(), admin: true, models: Vec::new(), priority: 0, requests_per_minute: None, tokens_per_minute: None, concurrency: None, queue_timeout: None });
        config.require_tenant_key = true;
        let state = RouterState::new(config).expect("state builds");
        let mut headers = HeaderMap::new();
        headers.insert("x-forwarded-for", axum::http::HeaderValue::from_static("203.0.113.9"));
        headers.insert(axum::http::header::AUTHORIZATION, axum::http::HeaderValue::from_static("Bearer kadm"));
        assert!(admin_refusal(&state, &headers).is_none(), "with tenants, the admin key decides, not the forwarding header");
    }

    #[tokio::test]
    async fn no_tenants_admin_is_loopback_only_and_never_public() {
        // network-facing public listener (0.0.0.0), no admin listener: 403 for everybody
        let state = state_without_tenants("0.0.0.0:8080", "");
        let refusal = admin_refusal(&state, &HeaderMap::new()).expect("a network-facing port refuses admin routes without tenants");
        assert_eq!(refusal.status(), StatusCode::FORBIDDEN);
        // non-loopback admin listener without tenants: still 403 (no key could ever be right)
        let state = state_without_tenants("0.0.0.0:8080", "0.0.0.0:9090");
        state.on_admin_listener.store(true, std::sync::atomic::Ordering::Relaxed);
        let refusal = admin_refusal(&state, &HeaderMap::new()).expect("a public admin listener without tenants refuses too");
        assert_eq!(refusal.status(), StatusCode::FORBIDDEN);
        // loopback admin listener without tenants: allowed there
        let state = state_without_tenants("0.0.0.0:8080", "127.0.0.1:9090");
        state.on_admin_listener.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(admin_refusal(&state, &HeaderMap::new()).is_none(), "the loopback admin listener serves admin routes");
        // single-node form: public listener itself on loopback, no tenants: allowed
        // (the listener is not reachable from the network; the probes rely on this)
        let state = state_without_tenants("127.0.0.1:8080", "");
        assert!(admin_refusal(&state, &HeaderMap::new()).is_none(), "a loopback-bound public listener serves admin routes without tenants");
    }
}
