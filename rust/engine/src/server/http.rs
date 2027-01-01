//! The HTTP layer around the API routes: request ids, CORS, authentication and rate limits, the
//! non-streaming request timeout, uniform error bodies and the access log (all in [`layer`]), and
//! the connection loop with TLS, header/idle timeouts, a connection limit and graceful shutdown
//! ([`serve`]).
use super::{
    errors,
    options::HttpOptions,
    security::{Caller, ConcurrencyGuard, RequestStats, Security, Verdict, CALLER},
    usage,
};
use sha2::{Digest, Sha256};
use std::sync::Arc as StdArc;
use axum::{
    body::Body,
    extract::{Request, State},
    http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
    Router,
};
use http_body::{Frame, SizeHint};
use hyper_util::rt::TokioIo;
use std::{
    convert::Infallible,
    future::Future,
    net::SocketAddr,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncRead, AsyncWrite, AsyncWriteExt, ReadBuf},
    net::{TcpListener, TcpStream},
    sync::{watch, OwnedSemaphorePermit, Semaphore},
    task::JoinSet,
};
use tower::ServiceExt;

/// Peer address of the connection, for the access log.
#[derive(Clone, Copy, Debug)]
pub struct ClientAddr(pub SocketAddr);

#[derive(Default)]
pub struct HttpCounters {
    pub connections_open: AtomicU64,
    pub connections_rejected: AtomicU64,
    pub request_timeouts: AtomicU64,
}

pub struct HttpContext {
    pub options: HttpOptions,
    pub security: StdArc<Security>,
    pub counters: HttpCounters,
    /// Fair admission queue shared by every request of this server (weighted by tenant priority).
    pub fair_queue: Arc<crate::router::queue::FairQueue>,
    /// Whether this context serves the admin listener (`--admin-port`).
    pub admin_listener: bool,
}

impl HttpContext {
    /// Builds the context; `Err` refuses the start (an unreadable JWKS file, see
    /// `Security::new`), so no server of this crate ever starts silently open behind OIDC.
    pub fn new(options: HttpOptions) -> Result<Arc<Self>, String> {
        Ok(Arc::new(Self {
            security: StdArc::new(Security::new(&options)?),
            fair_queue: Arc::new(crate::router::queue::FairQueue::new(options.max_queue.unwrap_or(1024))),
            admin_listener: false,
            options,
            counters: HttpCounters::default(),
        }))
    }
}

const REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");
const TRACEPARENT: HeaderName = HeaderName::from_static("traceparent");
const TENANT_HEADER: HeaderName = HeaderName::from_static("x-fllm-tenant");

/// Whether `path` belongs to the admin surface (kept on its own listener with `--admin-port`).
pub fn is_admin_path(path: &str) -> bool {
    path == "/admin"
        || path.starts_with("/admin/")
        || path == "/api/studio/keys"
        || path.starts_with("/api/studio/keys/")
        || path == "/admin/usage"
        || path.starts_with("/admin/usage")
        || path == "/admin/audit"
        || path.starts_with("/admin/audit")
}

/// The trace context of a request: an incoming valid `traceparent` is kept (same trace id
/// end to end), otherwise a fresh one is minted from the request id.
fn traceparent_of(headers: &HeaderMap, request_id: &str) -> String {
    if let Some(value) = headers.get(TRACEPARENT).and_then(|v| v.to_str().ok()) {
        let parts: Vec<&str> = value.split('-').collect();
        if parts.len() == 4 && parts[0] == "00" && parts[1].len() == 32 && parts[2].len() == 16 && parts[3].len() == 2 {
            return value.to_owned();
        }
    }
    let mut hasher = Sha256::new();
    hasher.update(request_id.as_bytes());
    let digest = hasher.finalize();
    let trace_id: String = digest[..16].iter().map(|byte| format!("{byte:02x}")).collect();
    let span_id: String = digest[16..24].iter().map(|byte| format!("{byte:02x}")).collect();
    format!("00-{trace_id}-{span_id}-01")
}

fn fresh_request_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    format!("req-{:012x}{:04x}", nanos & 0xffff_ffff_ffff, COUNTER.fetch_add(1, Ordering::Relaxed) & 0xffff)
}

/// A client-supplied id is kept when it is short and made of harmless characters (it ends up in logs and headers).
fn request_id_of(headers: &HeaderMap) -> String {
    headers
        .get(&REQUEST_ID)
        .and_then(|v| v.to_str().ok())
        .filter(|v| {
            !v.is_empty()
                && v.len() <= 128
                && v.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b':'))
        })
        .map_or_else(fresh_request_id, str::to_owned)
}

const CORS_METHODS: &str = "GET, POST, PUT, DELETE, OPTIONS, HEAD";
const CORS_HEADERS: &str = "Authorization, x-api-key, api-key, Content-Type, anthropic-version, anthropic-beta, x-request-id, OpenAI-Organization, OpenAI-Project, x-stainless-os, x-stainless-lang, x-stainless-package-version, x-stainless-runtime, x-stainless-runtime-version, x-stainless-arch, x-stainless-retry-count, x-stainless-timeout";
const CORS_EXPOSE: &str = "x-request-id, retry-after, content-type";

fn allowed_origin(options: &HttpOptions, origin: &str) -> Option<String> {
    if options.cors_origins.iter().any(|o| o == "*") {
        return Some("*".into());
    }
    options
        .cors_origins
        .iter()
        .any(|o| o.eq_ignore_ascii_case(origin.trim_end_matches('/')))
        .then(|| origin.to_owned())
}

fn set(headers: &mut HeaderMap, name: &'static str, value: &str) {
    if let Ok(value) = HeaderValue::from_str(value) {
        headers.insert(HeaderName::from_static(name), value);
    }
}

fn preflight(options: &HttpOptions, request_headers: &HeaderMap, origin: &str, id: &str, path: &str) -> Response {
    let Some(allow) = allowed_origin(options, origin) else {
        return errors::for_path(
            path,
            StatusCode::FORBIDDEN,
            "cross-origin requests from this origin are not allowed; start the server with --cors-origins",
            Some("cors_origin_not_allowed"),
            id,
        );
    };
    let mut response = StatusCode::NO_CONTENT.into_response();
    let headers = response.headers_mut();
    set(headers, "access-control-allow-origin", &allow);
    set(headers, "access-control-allow-methods", CORS_METHODS);
    let requested = request_headers
        .get("access-control-request-headers")
        .and_then(|v| v.to_str().ok())
        .filter(|v| !v.is_empty() && v.len() <= 1024);
    set(headers, "access-control-allow-headers", requested.unwrap_or(CORS_HEADERS));
    set(headers, "access-control-max-age", "600");
    if request_headers.get("access-control-request-private-network").is_some_and(|v| v == "true") {
        set(headers, "access-control-allow-private-network", "true");
    }
    set(headers, "vary", "Origin, Access-Control-Request-Headers");
    response
}

/// Gives plain-text rejections of the framework (body too large, bad JSON, unknown route, wrong method) the
/// error shape of the route, and puts the request id into JSON error bodies.
async fn normalize_error(response: Response, path: &str, id: &str) -> Response {
    let status = response.status();
    let is_json = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("application/json"));
    let (mut parts, body) = response.into_parts();
    let bytes = match axum::body::to_bytes(body, 1 << 20).await {
        Ok(bytes) => bytes,
        Err(_) => return errors::for_path(path, status, "error response too large", None, id),
    };
    if is_json {
        if let Ok(mut value) = serde_json::from_slice::<serde_json::Value>(&bytes) {
            let mut changed = false;
            if value["error"].is_object() && value["error"].get("request_id").is_none() {
                value["error"]["request_id"] = serde_json::json!(id);
                changed = true;
            } else if value["type"] == "error" && value.get("request_id").is_none() {
                value["request_id"] = serde_json::json!(id);
                changed = true;
            }
            if changed {
                parts.headers.remove(header::CONTENT_LENGTH);
                return Response::from_parts(parts, Body::from(value.to_string()));
            }
        }
        return Response::from_parts(parts, Body::from(bytes));
    }
    let text = String::from_utf8_lossy(&bytes);
    let message = match status {
        StatusCode::PAYLOAD_TOO_LARGE => "request body too large; raise --max-body-size".to_owned(),
        StatusCode::NOT_FOUND if text.trim().is_empty() => format!("unknown route {path}"),
        StatusCode::METHOD_NOT_ALLOWED if text.trim().is_empty() => "method not allowed for this route".to_owned(),
        _ if text.trim().is_empty() => status.canonical_reason().unwrap_or("error").to_owned(),
        _ => text.trim().to_owned(),
    };
    let mut replacement = errors::for_path(path, status, &message, None, id);
    for name in [header::ALLOW, header::RETRY_AFTER, header::WWW_AUTHENTICATE] {
        if let Some(value) = parts.headers.get(&name) {
            replacement.headers_mut().insert(name, value.clone());
        }
    }
    replacement
}

/// Runs `on_end` when the body is finished or dropped (client gone), without changing the body.
pub struct Watched<F: FnOnce() + Unpin> {
    inner: Body,
    on_end: Option<F>,
}

impl<F: FnOnce() + Unpin> Watched<F> {
    pub fn new(inner: Body, on_end: F) -> Self {
        Self { inner, on_end: Some(on_end) }
    }
}

impl<F: FnOnce() + Unpin> http_body::Body for Watched<F> {
    type Data = bytes::Bytes;
    type Error = axum::Error;

    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let polled = Pin::new(&mut self.inner).poll_frame(cx);
        if let Poll::Ready(None) = polled {
            if let Some(done) = self.on_end.take() {
                done();
            }
        }
        polled
    }
    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

impl<F: FnOnce() + Unpin> Drop for Watched<F> {
    fn drop(&mut self) {
        if let Some(done) = self.on_end.take() {
            done();
        }
    }
}

/// The Studio routes that change the server for everybody who uses it.
fn is_server_change(path: &str) -> bool {
    ["/api/studio/keys", "/api/studio/config", "/api/studio/settings", "/api/studio/engine", "/api/studio/restart", "/api/studio/models", "/api/studio/update", "/api/studio/selftest-cpu", "/api/studio/gpu-check", "/api/studio/open-url", "/api/studio/voice"]
        .iter()
        .any(|p| path == *p || path.strip_prefix(p).is_some_and(|rest| rest.starts_with('/')))
}

fn is_providers_path(path: &str) -> bool {
    path == "/api/studio/providers" || path.starts_with("/api/studio/providers/")
}

/// Skills (files of the user) and the scheduled tasks (prompts and results): personal data and, for tasks, prompts
/// that run on this machine, so even reads stay on this machine.
/// The runtime route switches the permission questions off, the prices change what runs cost, and the embeddings
/// and search-engine settings name addresses the server calls: configuration of the server, so this machine only,
/// reads included, with or without an API key. (The routes of the removed coding agent - hooks, plugins, agents,
/// agent/* - need no rule any more: they answer as unknown routes like every other dead path.)
fn is_agent_config_path(path: &str) -> bool {
    ["/api/studio/runtime", "/api/studio/prices", "/api/studio/embeddings", "/api/studio/embed", "/api/studio/search"]
        .iter()
        .any(|p| path == *p || path.strip_prefix(p).is_some_and(|rest| rest.starts_with('/')))
}

fn is_personal_path(path: &str) -> bool {
    path.starts_with("/api/studio/sessions/")
        || ["/api/studio/skills", "/api/studio/schedule"].iter().any(|p| path == *p || path.strip_prefix(p).is_some_and(|rest| rest.starts_with('/')))
        // the pictures, sound and files of MCP tool results are one session's media: served only
        // to their own caller (the key check in `media_file`), and never to another machine
        || path.starts_with("/tool-media/")
}

/// The Studio routes that change something (settings, model downloads and deletions, API keys) are
/// administration. Without a configured API key they are only open to a client on the same machine:
/// otherwise anybody who can reach the port could delete models or register a key and lock the owner out.
/// The routes that act on this machine (files, providers, MCP, web fetch) additionally refuse every other
/// machine even when a key is configured.
/// A web page in the owner's own browser reaches the port from this machine as well, so the request must
/// also address the server by `localhost` or an IP address (a DNS-rebinding name is refused) and, when the
/// browser names an origin, come from the page of this very server.
#[cfg(test)]
pub fn studio_admin_blocked(auth_required: bool, method: &Method, path: &str, peer: Option<SocketAddr>, headers: &HeaderMap) -> bool {
    studio_admin_blocked_for(auth_required, method, path, peer, headers, false)
}

/// Like [`studio_admin_blocked`], for a caller that may present a key with the admin right (`admin_caller`).
pub fn studio_admin_blocked_for(
    auth_required: bool,
    method: &Method,
    path: &str,
    peer: Option<SocketAddr>,
    headers: &HeaderMap,
    admin_caller: bool,
) -> bool {
    // /admin/* (drain, clear the cache, effective settings): this machine, or any machine with an API key that has the admin right.
    // A key made for the users of the models is never enough.
    if path == "/admin" || path.starts_with("/admin/") {
        return !(admin_caller || local_browser_request(peer, headers));
    }
    // /v1/vram (elastic VRAM resize): it shrinks the running model, so it takes the
    // same rights as the /admin/* routes (this machine, or a key with the admin right).
    if path == "/v1/vram" {
        return !(admin_caller || local_browser_request(peer, headers));
    }
    // with API keys in use, changing the server itself (keys, settings, models, updates) is for admin keys or this machine: otherwise any
    // user of the models could make themselves an admin, delete models or switch what everybody else is using
    if auth_required && is_server_change(path) && !matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS) {
        return !(admin_caller || local_browser_request(peer, headers));
    }
    // these routes act on this machine (read and write files, call out with the server's keys, start programs):
    // never from another machine, with or without a key (the file picker opens a window on this machine's screen)
    let agent = path.starts_with("/api/studio/web/") || path == "/api/studio/pick-file" || path == "/api/studio/models/inspect" || path == "/api/studio/fs/browse"
        // the model providers hold keys of other services and relay requests with them: same rule, reads included
        || is_providers_path(path)
        || is_personal_path(path)
        || is_agent_config_path(path)
        // MCP servers are programs this server starts, and their tools act on this machine: adding, restarting and calling them is for this machine
        // only (listing them is not)
        || (path.starts_with("/api/studio/mcp") && !matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS))
        // the NPU setup downloads a native runtime that the server loads afterwards, and its removal deletes files: never from another machine
        || path == "/api/studio/npu/setup"
        // the AMD NPU routes start FastFlowLM and download models: this machine only, reads included
        || path == "/api/studio/npu/amd"
        // the remembered notes about the user are personal: this machine only, reads included
        || path == "/api/studio/memory";
    // these reads name files or keys of this machine, so even they stay on this machine
    let reads_workspace = path == "/api/studio/fs/browse" || path == "/api/studio/models/inspect" || is_providers_path(path) || is_personal_path(path) || is_agent_config_path(path) || path == "/api/studio/memory" || path == "/api/studio/npu/amd";
    // the media cache route is not under /api/studio/, so the early return below must not
    // exempt it: it carries one session's pictures and sound, this machine only
    if path.starts_with("/tool-media/") {
        return !local_browser_request(peer, headers);
    }
    if (auth_required && !agent)
        || !path.starts_with("/api/studio/")
        || (matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS) && !reads_workspace)
    {
        return false;
    }
    !local_browser_request(peer, headers)
}

/// Whether the request comes from this machine and from the page of this very server: the peer is a loopback address, the server is named
/// by `localhost` or an IP address (a DNS-rebinding name is refused) and the origin, when the browser names one, is the server itself.
fn local_browser_request(peer: Option<SocketAddr>, headers: &HeaderMap) -> bool {
    if !peer.is_some_and(|addr| addr.ip().to_canonical().is_loopback()) {
        return false;
    }
    let host = headers.get(header::HOST).and_then(|v| v.to_str().ok()).unwrap_or_default();
    let name = match host.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or_default(),
        None => host.rsplit_once(':').map_or(host, |(name, _)| name),
    };
    if !(name.eq_ignore_ascii_case("localhost") || name.parse::<std::net::IpAddr>().is_ok()) {
        return false;
    }
    match headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) {
        None => true,
        Some(origin) => origin.split_once("://").is_some_and(|(_, authority)| authority.eq_ignore_ascii_case(host)),
    }
}

/// The middleware of every route. Order: request id, CORS preflight, authentication and rate limit, handler
/// under the request timeout, error normalisation, CORS and id headers, access log.
/// On top of that: the admin-port split (`--admin-port`), the fair tenant queue (a request waits
/// for its turn by priority class; a full queue answers 429 with Retry-After), the tenant
/// concurrency limit, and one usage record per finished inference request.
pub async fn layer(State(ctx): State<Arc<HttpContext>>, mut request: Request, next: Next) -> Response {
    let started = Instant::now();
    let id = request_id_of(request.headers());
    let traceparent = traceparent_of(request.headers(), &id);
    let method = request.method().clone();
    let path = request.uri().path().to_owned();
    let origin = request
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let peer = request.extensions().get::<ClientAddr>().map(|a| a.0);
    let stats = Arc::new(RequestStats::default());
    // the trace context travels down to the handlers (the span of a request carries the same trace id)
    if let Ok(value) = HeaderValue::from_str(&traceparent) {
        request.headers_mut().insert(TRACEPARENT, value);
    }

    // With --admin-port the admin surface lives on its own listener: a request for it on the
    // public listener (or for the public API on the admin listener) is refused with 404, so
    // the two never mix. Without the switch both checks pass (one listener serves everything).
    let admin_split = ctx.options.admin_port != 0;
    let on_admin_listener = ctx.admin_listener;
    let wrong_listener = admin_split && (is_admin_path(&path) != on_admin_listener) && path != "/health" && path != "/ready";

    // (OIDC is configured: the startup path already refused a missing JWKS; nothing to
    // do per request beyond security.check's gate.)
    let _ = (ctx.security.oidc_enabled(), ctx.security.oidc().is_some());
    let mut response = if wrong_listener {
        errors::for_path(&path, StatusCode::NOT_FOUND, "this route is served on the other listener (--admin-port)", Some("not_found"), &id)
    } else if method == Method::OPTIONS
        && origin.is_some()
        && request.headers().contains_key("access-control-request-method")
    {
        preflight(&ctx.options, request.headers(), origin.as_deref().unwrap_or_default(), &id, &path)
    } else if studio_admin_blocked_for(ctx.security.auth_required(), &method, &path, peer, request.headers(), ctx.security.is_admin_request(request.headers())) {
        errors::for_path(
            &path,
            StatusCode::FORBIDDEN,
            "the Studio administration needs an API key when the request does not come from this machine; start the server with --api-key",
            Some("studio_admin_forbidden"),
            &id,
        )
    } else {
        match ctx.security.check(&method, &path, request.headers()) {
            Verdict::Allowed(limiter) => {
                // Fair sharing: inference requests wait for their turn in the tenant queue.
                // A full queue (or a tenant at its concurrency limit) answers 429 with
                // Retry-After before any handler runs.
                let inference = matches!(method, Method::POST)
                    && (path.starts_with("/v1/chat") || path.starts_with("/v1/completions") || path.starts_with("/v1/messages") || path.starts_with("/v1/responses"));
                let mut concurrency_guard: Option<ConcurrencyGuard> = None;
                let mut queue_refusal: Option<Response> = None;
                // The fair tenant queue only engages for tenant traffic (a named key or an
                // OIDC login). An anonymous open server keeps the classic admission path:
                // the scheduler's own queue, with --max-queue answering queue_full. Routing
                // anonymous traffic through the fair queue would cap a free server at its
                // places for no tenant reason (the review's 6-of-8 refusals).
                let tenant_traffic = limiter.is_some();
                if inference {
                    if let Some(state) = &limiter {
                        match state.acquire_slot() {
                            Ok(guard) => concurrency_guard = guard,
                            Err(retry_after) => {
                                let verdict = Verdict::ConcurrencyFull { retry_after, label: state.label.clone() };
                                let Verdict::ConcurrencyFull { retry_after, .. } = verdict else { unreachable!("built as ConcurrencyFull") };
                                queue_refusal = Some(rate_limited_response(&path, &id, retry_after, "tenant concurrency limit reached; retry after the time in the Retry-After header"));
                            }
                        }
                    }
                }
                if queue_refusal.is_none() && inference && tenant_traffic {
                    let tenant = limiter.as_ref().map_or_else(|| "anonymous".to_owned(), |state| state.id.clone());
                    let priority = limiter.as_ref().map_or(0, |state| state.priority());
                    // how long this request may wait for its fair turn (the
                    // --queue-timeout setting; 0 = without a bound)
                    let wait_bound = if ctx.options.queue_timeout.is_zero() {
                        Duration::from_secs(24 * 60 * 60)
                    } else {
                        ctx.options.queue_timeout
                    };
                    let queued = ctx.fair_queue.enqueue_within(&tenant, priority, wait_bound).await;
                    match queued {
                        Ok(permit) => {
                            let caller = Caller { limiter: limiter.clone(), stats: stats.clone(), request_id: id.clone(), guard: concurrency_guard.take().map(Arc::new) };
                            let run = CALLER.scope(caller, next.run(request));
                            let limit = ctx.options.request_timeout;
                            let outcome = if limit.is_zero() {
                                run.await
                            } else {
                                match tokio::time::timeout(limit, run).await {
                                    Ok(response) => response,
                                    Err(_) => {
                                        ctx.counters.request_timeouts.fetch_add(1, Ordering::Relaxed);
                                        tracing::warn!(request_id = %id, %path, "request exceeded --request-timeout of {}s and was cancelled", limit.as_secs());
                                        errors::for_path(
                                            &path,
                                            StatusCode::GATEWAY_TIMEOUT,
                                            &format!("the request did not finish within --request-timeout ({} s)", limit.as_secs()),
                                            Some("request_timeout"),
                                            &id,
                                        )
                                    }
                                }
                            };
                            drop(permit);
                            outcome
                        }
                        Err(retry_after) => rate_limited_response(&path, &id, retry_after, "the request waited too long for a free place in the queue; retry after the time in the Retry-After header"),
                    }
                } else if let Some(refusal) = queue_refusal {
                    refusal
                } else {
                    let caller = Caller { limiter, stats: stats.clone(), request_id: id.clone(), guard: concurrency_guard.take().map(Arc::new) };
                    let run = CALLER.scope(caller, next.run(request));
                    let limit = ctx.options.request_timeout;
                    if limit.is_zero() {
                        run.await
                    } else {
                        match tokio::time::timeout(limit, run).await {
                            Ok(response) => response,
                            Err(_) => {
                                ctx.counters.request_timeouts.fetch_add(1, Ordering::Relaxed);
                                tracing::warn!(request_id = %id, %path, "request exceeded --request-timeout of {}s and was cancelled", limit.as_secs());
                                errors::for_path(
                                    &path,
                                    StatusCode::GATEWAY_TIMEOUT,
                                    &format!("the request did not finish within --request-timeout ({} s)", limit.as_secs()),
                                    Some("request_timeout"),
                                    &id,
                                )
                            }
                        }
                    }
                }
            }
            Verdict::TelemetryOnly => errors::for_path(
                &path,
                StatusCode::FORBIDDEN,
                "this API key may only read GET /v1/telemetry",
                Some("telemetry_key_forbidden"),
                &id,
            ),
            Verdict::Missing => {
                let mut r = errors::for_path(
                    &path,
                    StatusCode::UNAUTHORIZED,
                    "missing API key; send it as 'Authorization: Bearer KEY' or 'x-api-key: KEY'",
                    Some("missing_api_key"),
                    &id,
                );
                r.headers_mut().insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
                r
            }
            Verdict::Invalid => {
                let mut r = errors::for_path(&path, StatusCode::UNAUTHORIZED, "invalid API key", Some("invalid_api_key"), &id);
                r.headers_mut().insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
                r
            }
            Verdict::RateLimited { retry_after, label } => {
                tracing::info!(request_id = %id, key = %label, "rate limit reached");
                rate_limited_response(&path, &id, retry_after, "rate limit reached for this API key; retry after the time in the Retry-After header")
            }
            Verdict::Expired { label } => errors::for_path(
                &path,
                StatusCode::UNAUTHORIZED,
                &format!("the API key '{label}' has expired; ask an administrator for a new one"),
                Some("api_key_expired"),
                &id,
            ),
            Verdict::ModelForbidden { label, model } => errors::for_path(
                &path,
                StatusCode::FORBIDDEN,
                &format!("the API key '{label}' may not use the model '{model}'"),
                Some("model_forbidden"),
                &id,
            ),
            Verdict::ConcurrencyFull { retry_after, label } => {
                tracing::info!(request_id = %id, key = %label, "tenant concurrency limit reached");
                rate_limited_response(&path, &id, retry_after, "this key already runs its concurrency limit; retry after the time in the Retry-After header")
            }
        }
    };

    if response.status().as_u16() >= 400 {
        response = normalize_error(response, &path, &id).await;
    }
    if let Ok(value) = HeaderValue::from_str(&id) {
        response.headers_mut().insert(REQUEST_ID, value);
    }
    if let Ok(value) = HeaderValue::from_str(&traceparent) {
        response.headers_mut().insert(TRACEPARENT, value);
    }
    // the tenant of this request, so a later hop (the router) can name it without the key
    if let Some(limiter) = CALLER.try_with(|c| c.limiter.clone()).ok().flatten() {
        if let Ok(value) = HeaderValue::from_str(&limiter.id) {
            response.headers_mut().insert(TENANT_HEADER, value);
        }
    }
    if let Some(origin) = origin.as_deref() {
        if let Some(allow) = allowed_origin(&ctx.options, origin) {
            let headers = response.headers_mut();
            if !headers.contains_key("access-control-allow-origin") {
                set(headers, "access-control-allow-origin", &allow);
                set(headers, "access-control-expose-headers", CORS_EXPOSE);
                headers.append(header::VARY, HeaderValue::from_static("Origin"));
            }
        }
    }
    // One usage record per finished inference request. The record is written when the
    // body ends (a stream charges its tokens while it runs), not at the headers: the
    // watched body below fires the record at the end of the stream. Requests refused
    // before a handler (401/429/...) keep their counters at zero and are recorded with
    // their status, so the export shows refusals too.
    let record_usage = usage::shared().is_some()
        && matches!(method, Method::POST)
        && (path.starts_with("/v1/chat") || path.starts_with("/v1/completions") || path.starts_with("/v1/messages") || path.starts_with("/v1/responses"));
    if ctx.options.access_log || record_usage {
        let status = response.status().as_u16();
        let (parts, out) = response.into_parts();
        let line_id = id.clone();
        let trace_for_log = traceparent.clone();
        let caller_for_log = CALLER.try_with(Clone::clone).ok();
        let tenant_for_log = caller_for_log.as_ref().and_then(|c| c.limiter.as_ref()).map(|state| (state.id.clone(), state.label.clone()));
        let stats_for_log = caller_for_log.as_ref().map(|c| c.stats.clone());
        let model_for_log = parts.headers.get("x-fllm-model").and_then(|v| v.to_str().ok()).map(str::to_owned);
        let access_log = ctx.options.access_log;
        let body = Body::new(Watched::new(out, move || {
            if access_log {
                tracing::info!(
                    target: "fllm::access",
                    request_id = %line_id,
                    trace_id = %trace_for_log,
                    client = %peer.map(|p| p.ip().to_string()).unwrap_or_default(),
                    method = %method,
                    path = %path,
                    status,
                    latency_ms = started.elapsed().as_millis() as u64,
                    prompt_tokens = stats_for_log.as_ref().map_or(0, |s| s.prompt_tokens.load(Ordering::Relaxed)),
                    completion_tokens = stats_for_log.as_ref().map_or(0, |s| s.completion_tokens.load(Ordering::Relaxed)),
                    "request"
                );
            }
            if record_usage {
                if let Some(log) = usage::shared() {
                    let (tenant_id, tenant_label) = tenant_for_log.clone().unwrap_or_else(|| ("anonymous".to_owned(), "anonymous".to_owned()));
                    log.record(usage::UsageRecord {
                        ts: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
                        tenant_id,
                        tenant_label,
                        model: model_for_log.clone().unwrap_or_default(),
                        prompt_tokens: stats_for_log.as_ref().map_or(0, |s| s.prompt_tokens.load(Ordering::Relaxed)),
                        completion_tokens: stats_for_log.as_ref().map_or(0, |s| s.completion_tokens.load(Ordering::Relaxed)),
                        cached_tokens: stats_for_log.as_ref().map_or(0, |s| s.cached_tokens.load(Ordering::Relaxed)),
                        latency_ms: started.elapsed().as_millis() as u64,
                        status,
                        prompt_text: None,
                    });
                }
            }
        }));
        return Response::from_parts(parts, body);
    }
    response
}

/// The 429 answer of the rate limits and the fair queue, with its Retry-After header.
fn rate_limited_response(path: &str, id: &str, retry_after: Duration, message: &str) -> Response {
    let mut r = errors::for_path(path, StatusCode::TOO_MANY_REQUESTS, message, Some("rate_limit_exceeded"), id);
    set(r.headers_mut(), "retry-after", &retry_after.as_secs().max(1).to_string());
    r
}

/// Per-connection bookkeeping for the idle and header timeouts.
struct ConnState {
    started: Instant,
    in_flight: AtomicUsize,
    requests: AtomicU64,
    /// Milliseconds since `started` when the connection became idle.
    idle_since: AtomicU64,
    /// Milliseconds since `started` plus one when the first byte of a request head arrived; 0 when none is pending.
    head_started: AtomicU64,
}

impl ConnState {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            in_flight: AtomicUsize::new(0),
            requests: AtomicU64::new(0),
            idle_since: AtomicU64::new(0),
            head_started: AtomicU64::new(0),
        }
    }
    fn now(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }
    fn bytes_read(&self) {
        if self.in_flight.load(Ordering::Relaxed) == 0 && self.head_started.load(Ordering::Relaxed) == 0 {
            self.head_started.store(self.now() + 1, Ordering::Relaxed);
        }
    }
    fn request_started(&self) {
        self.in_flight.fetch_add(1, Ordering::Relaxed);
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.head_started.store(0, Ordering::Relaxed);
    }
    fn request_ended(&self) {
        if self.in_flight.fetch_sub(1, Ordering::Relaxed) == 1 {
            self.idle_since.store(self.now(), Ordering::Relaxed);
        }
    }
    /// Why the connection must be closed, if it must.
    fn expired(&self, options: &HttpOptions) -> Option<&'static str> {
        if self.in_flight.load(Ordering::Relaxed) > 0 {
            return None;
        }
        let now = self.now();
        let head = self.head_started.load(Ordering::Relaxed);
        let header_limit = options.header_read_timeout.as_millis() as u64;
        if head > 0 {
            return (!options.header_read_timeout.is_zero() && now.saturating_sub(head - 1) > header_limit)
                .then_some("request headers not received in time");
        }
        let idle = now.saturating_sub(self.idle_since.load(Ordering::Relaxed));
        if self.requests.load(Ordering::Relaxed) == 0 {
            return (!options.header_read_timeout.is_zero() && idle > header_limit).then_some("no request received in time");
        }
        (!options.keep_alive_timeout.is_zero() && idle > options.keep_alive_timeout.as_millis() as u64)
            .then_some("keep-alive timeout")
    }
}

/// Stream wrapper that tells the connection state when bytes arrive.
struct Observed<S> {
    inner: S,
    state: Arc<ConnState>,
}

impl<S: AsyncRead + Unpin> AsyncRead for Observed<S> {
    fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<std::io::Result<()>> {
        let before = buf.filled().len();
        let polled = Pin::new(&mut self.inner).poll_read(cx, buf);
        if matches!(polled, Poll::Ready(Ok(()))) && buf.filled().len() > before {
            self.state.bytes_read();
        }
        polled
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for Observed<S> {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
    fn poll_write_vectored(mut self: Pin<&mut Self>, cx: &mut Context<'_>, bufs: &[std::io::IoSlice<'_>]) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write_vectored(cx, bufs)
    }
    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }
}

async fn drive<S>(io: S, peer: SocketAddr, state: Arc<ConnState>, app: Router, options: Arc<HttpOptions>, mut stop: watch::Receiver<bool>)
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let service_state = state.clone();
    let service = hyper::service::service_fn(move |request: hyper::Request<hyper::body::Incoming>| {
        let app = app.clone();
        let state = service_state.clone();
        async move {
            state.request_started();
            let mut request = request.map(Body::new);
            request.extensions_mut().insert(ClientAddr(peer));
            let response = app.oneshot(request).await.unwrap_or_else(|never: Infallible| match never {});
            let (parts, body) = response.into_parts();
            let body = Body::new(Watched::new(body, move || state.request_ended()));
            Ok::<_, Infallible>(Response::from_parts(parts, body))
        }
    });
    let mut builder = hyper::server::conn::http1::Builder::new();
    // header and idle timeouts are enforced below, where the two can be told apart
    builder.keep_alive(true).header_read_timeout(None);
    let connection = builder.serve_connection(TokioIo::new(Observed { inner: io, state: state.clone() }), service);
    let mut connection = std::pin::pin!(connection.with_upgrades());
    let mut tick = tokio::time::interval(Duration::from_millis(500));
    let mut draining = false;
    loop {
        tokio::select! {
            result = connection.as_mut() => {
                if let Err(error) = result {
                    tracing::debug!(%peer, "connection ended: {error}");
                }
                return;
            }
            _ = tick.tick() => {
                if let Some(reason) = state.expired(&options) {
                    tracing::debug!(%peer, "closing connection: {reason}");
                    return;
                }
            }
            _ = stop.changed(), if !draining => {
                draining = true;
                connection.as_mut().graceful_shutdown();
            }
        }
    }
}

async fn refuse(mut stream: TcpStream) {
    let reply = b"HTTP/1.1 503 Service Unavailable\r\nretry-after: 1\r\nconnection: close\r\ncontent-length: 0\r\n\r\n";
    let _ = tokio::time::timeout(Duration::from_secs(2), async {
        let _ = stream.write_all(reply).await;
        let _ = stream.shutdown().await;
    })
    .await;
}

#[allow(clippy::too_many_arguments)]
async fn connection(
    stream: TcpStream,
    peer: SocketAddr,
    tls: Option<tokio_rustls::TlsAcceptor>,
    app: Router,
    ctx: Arc<HttpContext>,
    stop: watch::Receiver<bool>,
    _permit: OwnedSemaphorePermit,
) {
    struct Open<'a>(&'a AtomicU64);
    impl Drop for Open<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Relaxed);
        }
    }
    ctx.counters.connections_open.fetch_add(1, Ordering::Relaxed);
    let _open = Open(&ctx.counters.connections_open);
    let _ = stream.set_nodelay(true);
    let state = Arc::new(ConnState::new());
    let options = Arc::new(ctx.options.clone());
    match tls {
        None => drive(stream, peer, state, app, options, stop).await,
        Some(acceptor) => {
            let limit = options.header_read_timeout.max(Duration::from_secs(5));
            match tokio::time::timeout(limit, acceptor.accept(stream)).await {
                Ok(Ok(tls_stream)) => drive(tls_stream, peer, state, app, options, stop).await,
                Ok(Err(error)) => tracing::debug!(%peer, "TLS handshake failed: {error}"),
                Err(_) => tracing::debug!(%peer, "TLS handshake timed out"),
            }
        }
    }
}

/// Accepts connections until `shutdown` completes, then stops listening, flips `ready` to false and waits up to
/// `--shutdown-grace` for the requests in flight.
pub async fn serve(
    listener: TcpListener,
    app: Router,
    ctx: Arc<HttpContext>,
    ready: Arc<AtomicBool>,
    shutdown: impl Future<Output = ()>,
) -> Result<(), String> {
    // With --admin-port a second listener carries the admin surface alone; it shares the
    // security context (same key list and limits) and the fair queue, so the public listener
    // never sees /admin/* and the admin listener never sees the inference API.
    if ctx.options.admin_port != 0 && !ctx.admin_listener {
        let admin_ctx = Arc::new(HttpContext {
            options: ctx.options.clone(),
            security: ctx.security.clone(),
            counters: HttpCounters::default(),
            fair_queue: ctx.fair_queue.clone(),
            admin_listener: true,
        });
        let admin_listener = TcpListener::bind(("127.0.0.1", ctx.options.admin_port))
            .await
            .map_err(|e| format!("cannot bind the admin listener on port {}: {e}", ctx.options.admin_port))?;
        let admin_ready = ready.clone();
        let admin_app = app.clone();
        tracing::info!("admin listener on 127.0.0.1:{} (admin routes only, loopback)", ctx.options.admin_port);
        tokio::spawn(async move {
            let _ = serve_inner(admin_listener, admin_app, admin_ctx, admin_ready, std::future::pending::<()>()).await;
        });
    }
    serve_inner(listener, app, ctx, ready, shutdown).await
}

async fn serve_inner(
    listener: TcpListener,
    app: Router,
    ctx: Arc<HttpContext>,
    ready: Arc<AtomicBool>,
    shutdown: impl Future<Output = ()>,
) -> Result<(), String> {
    let tls = match (&ctx.options.tls_cert, &ctx.options.tls_key) {
        (Some(cert), Some(key)) => Some(super::tls::acceptor_with_ca(cert, key, ctx.options.tls_ca.as_deref())?),
        _ => None,
    };
    let (stop_tx, stop_rx) = watch::channel(false);
    let slots = Arc::new(Semaphore::new(ctx.options.max_connections));
    let mut tasks = JoinSet::new();
    let mut shutdown = std::pin::pin!(shutdown);
    loop {
        tokio::select! {
            _ = &mut shutdown => break,
            accepted = listener.accept() => match accepted {
                Ok((stream, peer)) => {
                    while tasks.try_join_next().is_some() {}
                    match slots.clone().try_acquire_owned() {
                        Ok(permit) => {
                            tasks.spawn(connection(stream, peer, tls.clone(), app.clone(), ctx.clone(), stop_rx.clone(), permit));
                        }
                        Err(_) => {
                            ctx.counters.connections_rejected.fetch_add(1, Ordering::Relaxed);
                            tracing::warn!(%peer, "connection refused: --max-connections reached");
                            tasks.spawn(refuse(stream));
                        }
                    }
                }
                Err(error) => {
                    // typically EMFILE: back off instead of spinning
                    tracing::warn!("accept failed: {error}");
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            }
        }
    }
    ready.store(false, Ordering::Relaxed);
    drop(listener);
    let _ = stop_tx.send(true);
    if tasks.is_empty() {
        return Ok(());
    }
    tracing::info!("shutting down: waiting up to {} s for {} connection(s)", ctx.options.shutdown_grace.as_secs(), tasks.len());
    let drain = async { while tasks.join_next().await.is_some() {} };
    if tokio::time::timeout(ctx.options.shutdown_grace, drain).await.is_err() {
        tracing::warn!("shutdown grace period over; closing {} connection(s)", tasks.len());
        tasks.abort_all();
    }
    Ok(())
}

#[cfg(test)]
mod studio_gate_tests {
    use super::*;

    fn addr(text: &str) -> Option<SocketAddr> {
        Some(text.parse().unwrap())
    }

    fn headers(host: &str, origin: Option<&str>) -> HeaderMap {
        let mut map = HeaderMap::new();
        map.insert(header::HOST, HeaderValue::from_str(host).unwrap());
        if let Some(origin) = origin {
            map.insert(header::ORIGIN, HeaderValue::from_str(origin).unwrap());
        }
        map
    }

    const PULL: &str = "/api/studio/models/pull";

    #[test]
    fn studio_administration_is_local_without_an_api_key() {
        let local = headers("127.0.0.1:8000", None);
        let post = Method::POST;
        assert!(!studio_admin_blocked(false, &post, PULL, addr("127.0.0.1:5000"), &local));
        assert!(!studio_admin_blocked(false, &post, PULL, addr("[::1]:5000"), &local));
        assert!(!studio_admin_blocked(false, &post, PULL, addr("[::ffff:127.0.0.1]:5000"), &local));
        assert!(studio_admin_blocked(false, &post, PULL, addr("192.168.1.20:5000"), &local));
        assert!(studio_admin_blocked(false, &Method::DELETE, "/api/studio/keys/key-1", addr("10.7.0.4:1"), &local));
        assert!(studio_admin_blocked(false, &post, "/api/studio/extract", addr("10.7.0.4:1"), &local));
        assert!(!studio_admin_blocked(false, &post, "/api/studio/extract", addr("127.0.0.1:5000"), &local));
        assert!(studio_admin_blocked(false, &post, PULL, None, &local), "an unknown peer counts as remote");
    }

    #[test]
    fn studio_administration_refuses_pages_of_other_sites_and_rebinding_names() {
        let post = Method::POST;
        let peer = addr("127.0.0.1:5000");
        // the page of this server itself, by name or address
        assert!(!studio_admin_blocked(false, &post, PULL, peer, &headers("localhost:8000", Some("http://localhost:8000"))));
        assert!(!studio_admin_blocked(false, &post, PULL, peer, &headers("[::1]:8000", Some("http://[::1]:8000"))));
        // another site's page talking to the local server
        assert!(studio_admin_blocked(false, &post, PULL, peer, &headers("127.0.0.1:8000", Some("https://evil.example"))));
        assert!(studio_admin_blocked(false, &post, PULL, peer, &headers("localhost:8000", Some("http://localhost:3000"))));
        // a name that resolves to 127.0.0.1 (DNS rebinding), even with a matching origin
        assert!(studio_admin_blocked(false, &post, PULL, peer, &headers("rebind.example:8000", Some("http://rebind.example:8000"))));
        assert!(studio_admin_blocked(false, &post, PULL, peer, &headers("rebind.example:8000", None)));
    }

    #[test]
    fn the_admin_routes_need_this_machine_or_a_key_with_the_admin_right() {
        let remote = addr("192.168.1.20:5000");
        let here = addr("127.0.0.1:5000");
        let h = headers("192.168.1.5:8000", None);
        let local = headers("127.0.0.1:8000", None);
        for (method, path) in [(Method::POST, "/admin/drain"), (Method::DELETE, "/admin/cache"), (Method::GET, "/admin/config"), (Method::GET, "/admin/telemetry")] {
            for auth in [false, true] {
                assert!(studio_admin_blocked(auth, &method, path, remote, &h), "{method} {path} from another machine (key: {auth})");
                assert!(!studio_admin_blocked(auth, &method, path, here, &local), "{method} {path} from this machine");
            }
        }
        // a key with the admin right opens them from anywhere, and is the only one that may make or remove keys while keys are in use
        for (method, path) in [(Method::POST, "/admin/drain"), (Method::DELETE, "/admin/cache")] {
            assert!(!studio_admin_blocked_for(true, &method, path, remote, &h, true));
        }
        assert!(studio_admin_blocked_for(true, &Method::POST, "/api/studio/keys", remote, &h, false));
        assert!(studio_admin_blocked_for(true, &Method::DELETE, "/api/studio/keys/key-2", remote, &h, false));
        assert!(!studio_admin_blocked_for(true, &Method::POST, "/api/studio/keys", remote, &h, true));
        assert!(!studio_admin_blocked_for(true, &Method::GET, "/api/studio/keys", remote, &h, false));
        for path in ["/api/studio/settings", "/api/studio/engine", "/api/studio/restart", "/api/studio/models/load", "/api/studio/models/cache", "/api/studio/update/install", "/api/studio/config"] {
            assert!(studio_admin_blocked_for(true, &Method::POST, path, remote, &h, false), "{path} for a user key");
            assert!(!studio_admin_blocked_for(true, &Method::POST, path, remote, &h, true), "{path} for an admin key");
        }
        assert!(!studio_admin_blocked_for(true, &Method::GET, "/api/studio/models", remote, &h, false), "reading the model list stays open");
        assert!(!studio_admin_blocked_for(true, &Method::POST, "/api/studio/keys", here, &local, false), "the owner at this machine");
        // a web page of another site in the owner's browser is refused, a rebinding name too
        assert!(studio_admin_blocked(false, &Method::POST, "/admin/drain", here, &headers("127.0.0.1:8000", Some("https://evil.example"))));
        assert!(studio_admin_blocked(false, &Method::POST, "/admin/drain", here, &headers("rebind.example:8000", None)));
    }

    /// The kept routes, from another machine, with and without an API key configured.
    /// Written before the dead rules for the removed routes (hooks, plugins, agents,
    /// agent/*) came out, so the answers for the routes that are still there are pinned:
    /// this test must pass unchanged before and after that removal.
    #[test]
    fn the_kept_routes_answer_the_same_from_another_machine() {
        let remote = addr("192.168.1.20:5000");
        let h = headers("192.168.1.5:8000", None);
        let local = headers("127.0.0.1:8000", None);
        let here = addr("127.0.0.1:1");
        // blocked from another machine, with and without a key, reads included
        for (method, path) in [
            (Method::GET, "/api/studio/runtime"),
            (Method::POST, "/api/studio/runtime"),
            (Method::GET, "/api/studio/prices"),
            (Method::POST, "/api/studio/prices"),
            (Method::GET, "/api/studio/embeddings"),
            (Method::POST, "/api/studio/search/engines"),
            (Method::GET, "/api/studio/search/engines"),
            (Method::POST, "/api/studio/web/fetch"),
            (Method::POST, "/api/studio/web/search"),
            (Method::POST, "/api/studio/pick-file"),
            (Method::POST, "/api/studio/mcp/servers"),
            (Method::DELETE, "/api/studio/mcp/servers"),
            (Method::POST, "/api/studio/mcp/call"),
            (Method::POST, "/api/studio/mcp/resource"),
            (Method::GET, "/api/studio/providers"),
            (Method::POST, "/api/studio/providers/chat"),
            (Method::GET, "/api/studio/fs/browse"),
            (Method::POST, "/api/studio/models/inspect"),
            (Method::GET, "/tool-media/x/y.png"),
        ] {
            for auth in [false, true] {
                assert!(studio_admin_blocked(auth, &method, path, remote, &h), "{method} {path} from another machine (key: {auth})");
                assert!(!studio_admin_blocked(auth, &method, path, here, &local), "{method} {path} from this machine (key: {auth})");
            }
        }
        // listing MCP servers and reading the model list and the status stay open from another machine;
        // writing to the MCP routes does not (the mcp gate is by method, see the rows above)
        for auth in [false, true] {
            assert!(!studio_admin_blocked(auth, &Method::GET, "/api/studio/mcp/tools", remote, &h), "GET mcp/tools (key: {auth})");
            assert!(studio_admin_blocked(auth, &Method::POST, "/api/studio/mcp/tools", remote, &h), "POST mcp/tools (key: {auth})");
            assert!(!studio_admin_blocked(auth, &Method::GET, "/api/studio/mcp/servers", remote, &h), "GET mcp/servers (key: {auth})");
        }
        assert!(!studio_admin_blocked(false, &Method::GET, "/api/studio/models", remote, &h));
        assert!(!studio_admin_blocked(true, &Method::GET, "/api/studio/models", remote, &h));
        assert!(!studio_admin_blocked(false, &Method::GET, "/api/studio/status", remote, &h));
        assert!(!studio_admin_blocked(true, &Method::GET, "/api/studio/status", remote, &h));
    }

    #[test]
    fn the_server_configuration_stays_on_this_machine_even_with_an_api_key() {
        let remote = addr("192.168.1.20:5000");
        let h = headers("192.168.1.5:8000", None);
        for (method, path) in [
            (Method::POST, "/api/studio/runtime"),
            (Method::POST, "/api/studio/embeddings"),
            (Method::POST, "/api/studio/search/engines"),
            (Method::POST, "/api/studio/mcp/servers"),
            (Method::DELETE, "/api/studio/mcp/servers"),
            (Method::POST, "/api/studio/mcp/call"),
            (Method::POST, "/api/studio/mcp/resource"),
        ] {
            for auth in [false, true] {
                assert!(studio_admin_blocked(auth, &method, path, remote, &h), "{method} {path} auth {auth}");
            }
            let local = headers("127.0.0.1:8000", None);
            assert!(!studio_admin_blocked(false, &method, path, addr("127.0.0.1:1"), &local), "{method} {path}");
        }
    }

    #[test]
    fn mcp_administration_and_calls_are_gated_but_listing_is_not() {
        let remote = addr("192.168.1.20:5000");
        let h = headers("192.168.1.5:8000", None);
        for (method, path) in [
            (Method::POST, "/api/studio/mcp/servers"),
            (Method::DELETE, "/api/studio/mcp/servers"),
            (Method::POST, "/api/studio/mcp/restart"),
            (Method::POST, "/api/studio/mcp/call"),
        ] {
            assert!(studio_admin_blocked(false, &method, path, remote, &h), "{method} {path}");
            let local = headers("127.0.0.1:8000", None);
            assert!(!studio_admin_blocked(false, &method, path, addr("127.0.0.1:1"), &local), "{method} {path}");
        }
        assert!(!studio_admin_blocked(false, &Method::GET, "/api/studio/mcp/tools", remote, &h));
        assert!(!studio_admin_blocked(false, &Method::GET, "/api/studio/mcp/servers", remote, &h));
    }

    #[test]
    fn provider_routes_stay_on_this_machine_even_with_an_api_key() {
        let remote = addr("192.168.1.20:5000");
        let h = headers("192.168.1.5:8000", None);
        let local = headers("127.0.0.1:8000", None);
        let here = addr("127.0.0.1:1");
        for path in ["/api/studio/providers", "/api/studio/providers/test", "/api/studio/providers/models", "/api/studio/providers/chat"] {
            for method in [Method::GET, Method::POST, Method::DELETE] {
                for auth in [false, true] {
                    assert!(studio_admin_blocked(auth, &method, path, remote, &h), "{method} {path} from another machine (key: {auth})");
                    assert!(!studio_admin_blocked(auth, &method, path, here, &local), "{method} {path} from this machine (key: {auth})");
                }
            }
        }
        assert!(studio_admin_blocked(false, &Method::POST, "/api/studio/providers/chat", here, &headers("rebind.example:8000", None)));
    }

    #[test]
    fn studio_reading_and_other_routes_are_not_gated() {
        let remote = addr("192.168.1.20:5000");
        let h = headers("192.168.1.5:8000", None);
        assert!(!studio_admin_blocked(false, &Method::GET, "/api/studio/status", remote, &h));
        assert!(!studio_admin_blocked(false, &Method::POST, "/v1/chat/completions", remote, &h));
        // with an API key configured the normal key check decides (changing the server needs the admin right, see the admin tests; reading a document does not)
        assert!(!studio_admin_blocked(true, &Method::POST, "/api/studio/extract", remote, &h));
        // ... except for the routes that act on this machine, which never leave it
        // ... and the file picker, which opens a window on the screen of this machine
        assert!(studio_admin_blocked(true, &Method::POST, "/api/studio/pick-file", remote, &h));
        // the model-management routes need an admin key like every other change of the server
        for path in ["/api/studio/models/unload", "/api/studio/models/downloads", "/api/studio/settings"] {
            assert!(studio_admin_blocked(false, &Method::POST, path, remote, &h), "{path}");
            assert!(studio_admin_blocked(true, &Method::POST, path, remote, &h), "{path} for a key without the admin right");
            assert!(!studio_admin_blocked_for(true, &Method::POST, path, remote, &h, true), "{path}");
            assert!(!studio_admin_blocked(false, &Method::POST, path, addr("127.0.0.1:5000"), &headers("127.0.0.1:8000", None)), "{path}");
        }
        assert!(!studio_admin_blocked(false, &Method::GET, "/api/studio/logs", remote, &h));
        let local = headers("127.0.0.1:8000", None);
        assert!(!studio_admin_blocked(true, &Method::POST, "/api/studio/pick-file", addr("127.0.0.1:1"), &local));
    }

    #[test]
    fn skills_sessions_and_schedule_stay_on_this_machine_reads_included() {
        let remote = addr("192.168.1.20:5000");
        let h = headers("192.168.1.5:8000", None);
        let local = headers("127.0.0.1:8000", None);
        let here = addr("127.0.0.1:1");
        let other_site = headers("127.0.0.1:8000", Some("https://evil.example"));
        for path in [
            "/api/studio/skills", "/api/studio/skills/read", "/api/studio/sessions/index", "/api/studio/sessions/search",
            "/api/studio/schedule", "/api/studio/schedule/run", "/api/studio/schedule/results", "/api/studio/schedule/check",
        ] {
            for method in [Method::GET, Method::POST, Method::DELETE] {
                for auth in [false, true] {
                    assert!(studio_admin_blocked(auth, &method, path, remote, &h), "{method} {path} from another machine (key: {auth})");
                    assert!(!studio_admin_blocked(auth, &method, path, here, &local), "{method} {path} from this machine (key: {auth})");
                    assert!(studio_admin_blocked(auth, &method, path, here, &other_site), "{method} {path} from a page of another site");
                }
            }
        }
        assert!(!is_personal_path("/api/studio/skillset"));
        assert!(!is_personal_path("/api/studio/scheduled"));
        assert!(!is_personal_path("/api/studio/learned")); // a removed route is no personal path any more
        assert!(!is_personal_path("/api/studio/sessions"));
    }

    #[test]
    fn the_npu_setup_changes_files_and_stays_on_this_machine() {
        let remote = addr("192.168.1.20:5000");
        let h = headers("192.168.1.5:8000", None);
        let local = headers("127.0.0.1:8000", None);
        let here = addr("127.0.0.1:1");
        for method in [Method::POST, Method::DELETE] {
            for auth in [false, true] {
                assert!(studio_admin_blocked(auth, &method, "/api/studio/npu/setup", remote, &h), "{method} from another machine (key: {auth})");
                assert!(!studio_admin_blocked(auth, &method, "/api/studio/npu/setup", here, &local), "{method} from this machine (key: {auth})");
                // a page of another site in the owner's browser, and a rebinding name
                assert!(studio_admin_blocked(auth, &method, "/api/studio/npu/setup", here, &headers("127.0.0.1:8000", Some("https://evil.example"))));
                assert!(studio_admin_blocked(auth, &method, "/api/studio/npu/setup", here, &headers("rebind.example:8000", None)));
            }
        }
        // the state is read-only like the hardware page
        assert!(!studio_admin_blocked(false, &Method::GET, "/api/studio/npu", remote, &h));
    }

    #[test]
    fn the_amd_npu_routes_start_programs_and_stay_on_this_machine() {
        let remote = addr("192.168.1.20:5000");
        let h = headers("192.168.1.5:8000", None);
        let local = headers("127.0.0.1:8000", None);
        let here = addr("127.0.0.1:1");
        for method in [Method::GET, Method::POST] {
            for auth in [false, true] {
                assert!(studio_admin_blocked(auth, &method, "/api/studio/npu/amd", remote, &h), "{method} from another machine (key: {auth})");
                assert!(!studio_admin_blocked(auth, &method, "/api/studio/npu/amd", here, &local), "{method} from this machine (key: {auth})");
            }
        }
        assert!(studio_admin_blocked(false, &Method::POST, "/api/studio/npu/amd", here, &headers("127.0.0.1:8000", Some("https://evil.example"))));
    }

    #[test]
    fn the_memory_stays_on_this_machine_for_reads_and_writes() {
        let remote = addr("192.168.1.20:5000");
        let h = headers("192.168.1.5:8000", None);
        let local = headers("127.0.0.1:8000", None);
        let here = addr("127.0.0.1:1");
        for method in [Method::GET, Method::PUT] {
            for auth in [false, true] {
                assert!(studio_admin_blocked(auth, &method, "/api/studio/memory", remote, &h), "{method} from another machine (key: {auth})");
                assert!(!studio_admin_blocked(auth, &method, "/api/studio/memory", here, &local), "{method} from this machine (key: {auth})");
                assert!(studio_admin_blocked(auth, &method, "/api/studio/memory", here, &headers("127.0.0.1:8000", Some("https://evil.example"))));
            }
        }
    }

    /// The web routes (`/api/studio/web/*`: plain HTTP fetch and search through this machine)
    /// stay on this machine: no other machine may reach them, with or without an API key,
    /// with an admin key, as a read or a write, or through a web page of another site in
    /// the owner's browser.
    #[test]
    fn web_routes_stay_on_this_machine() {
        let remote = addr("192.168.1.20:5000");
        let h = headers("192.168.1.5:8000", None);
        let local = headers("127.0.0.1:8000", None);
        let here = addr("127.0.0.1:1");
        for path in ["/api/studio/web/fetch", "/api/studio/web/search"] {
            for auth in [false, true] {
                assert!(studio_admin_blocked(auth, &Method::POST, path, remote, &h), "POST {path} from another machine (key: {auth})");
                assert!(!studio_admin_blocked(auth, &Method::POST, path, here, &local), "POST {path} from this machine (key: {auth})");
            }
        }
        assert!(studio_admin_blocked(false, &Method::POST, "/api/studio/web/fetch", here, &headers("rebind.example:8000", None)));
    }
}