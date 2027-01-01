//! `fllm-router` as a library module: the proxy, the backends, the tenants and the queues
//! behind it, so the binary (`src/bin/router.rs`) is a thin shell and tests can drive the
//! router in-process.
//!
//! ```text
//! fllm-router --listen 127.0.0.1:8080 --backend http://node1:8000 --backend http://node2:8000
//! fllm-router --config router.json     (backends, tenants, weights, canary, TLS)
//! ```
//!
//! Overhead: per request the router does one JSON parse of the body (needed for the prefix,
//! the model gate and the usage count), one hash, one queue admission and the header copy.
//! Two routers side by side share nothing: all state
//! is per-process (sessions, queues, counters), so they are independent by construction.
pub mod admin;
pub mod backend;
pub mod config;
pub mod health;
pub mod metrics;
pub mod otel;
pub mod prefix;
pub mod proxy;
pub mod queue;
pub mod session;
pub mod state;
pub mod tenant;
pub mod usage;

use std::sync::Arc;

use axum::response::IntoResponse;
use axum::routing::{any, get, post};
use axum::Router;

use state::RouterState;

/// Builds the router application from a state: the public proxy plus, when an admin
/// listener is configured, the admin surface on its own listener (the proxy refuses the
/// admin paths and the admin app refuses everything else).
pub async fn serve(state: Arc<RouterState>) -> Result<(), Box<dyn std::error::Error>> {
    let config = state.snapshot();
    let admin = Router::new()
        .route("/health", get(admin::health))
        .route("/ready", get(admin::ready))
        .route("/router/stats", get(admin::stats))
        .route("/router/metrics", get(admin::metrics))
        .route("/router/drain", post(admin::drain))
        .route("/router/reload", post(admin::reload))
        .with_state(state.clone());
    let admin_listen = config.admin_listen.clone();
    if !admin_listen.is_empty() {
        state.on_admin_listener.store(true, std::sync::atomic::Ordering::Relaxed);
        let admin_listener = tokio::net::TcpListener::bind(&admin_listen).await?;
        println!("fllm-router admin on http://{admin_listen}");
        tokio::spawn(async move {
            let _ = axum::serve(admin_listener, admin).await;
        });
        // the public app refuses the admin paths (they live on the admin listener alone)
        let public = Router::new()
            .fallback(any(proxy::proxy))
            .route("/health", get(admin::health))
            .route("/ready", get(admin::ready))
            .layer(axum::middleware::from_fn_with_state(state.clone(), admin_gate))
            .with_state(state.clone());
        let listener = tokio::net::TcpListener::bind(&config.listen).await?;
        println!("fllm-router listening on http://{}", config.listen);
        serve_with_termination(listener, public, &state).await?;
        return Ok(());
    }
    state.on_admin_listener.store(false, std::sync::atomic::Ordering::Relaxed);
    let app = Router::new()
        .route("/router/stats", get(admin::stats))
        .route("/router/metrics", get(admin::metrics))
        .route("/router/drain", post(admin::drain))
        .route("/router/reload", post(admin::reload))
        .route("/health", get(admin::health))
        .route("/ready", get(admin::ready))
        .fallback(any(proxy::proxy))
        .layer(axum::middleware::from_fn_with_state(state.clone(), admin_gate))
        .with_state(state.clone());
    let listener = tokio::net::TcpListener::bind(&config.listen).await?;
    println!("fllm-router listening on http://{}", config.listen);
    serve_with_termination(listener, app, &state).await
}

/// Serves until a termination signal, then drains in three spans (the order
/// matters to a load balancer and to Kubernetes):
///
/// 1. From the signal on, `/ready` answers 503 at once and new inference work
///    is refused with the "retry on another router" answer — but the listener
///    stays open for `connect_drain_seconds`, so a new connection still learns
///    that instead of "connection refused" (and Kubernetes gets its seconds to
///    take the pod out of the Service endpoints).
/// 2. Then the listener closes and the connections that are open finish their
///    streams, for at most `drain_seconds` in total from the signal.
/// 3. What is still running at the deadline is cut; the last line says how
///    many streams were cut, so the loss is visible in the log.
///
/// `terminationGracePeriodSeconds` in Helm and k8s must be larger than the sum
/// of the two spans plus a margin (see docs/cluster.md).
async fn serve_with_termination(listener: tokio::net::TcpListener, app: Router, state: &Arc<RouterState>) -> Result<(), Box<dyn std::error::Error>> {
    use std::future::IntoFuture;
    let config = state.snapshot();
    let connect_window_secs = config.connect_drain_seconds;
    let drain_secs = config.drain_seconds;
    // Both spans (the connect window and the total deadline) start at the
    // SIGNAL, never at serve start: a healthy router must not end
    // `connect_drain + drain` seconds after it started (that ended a loaded
    // router mid-flight in testing). The two `notified()` futures are created
    // before the signal task runs, so its `notify_waiters` reaches both.
    let notify = std::sync::Arc::new(tokio::sync::Notify::new());
    let mut signalled_for_connect = Box::pin(notify.clone().notified_owned());
    let mut signalled_for_deadline = Box::pin(notify.clone().notified_owned());
    let signal_state = state.clone();
    let signal_notify = notify.clone();
    #[cfg(unix)]
    tokio::spawn(async move {
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("the termination handler registers");
        let mut int = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()).expect("the interrupt handler registers");
        tokio::select! {
            _ = term.recv() => {}
            _ = int.recv() => {}
        }
        signal_state.shutting_down.store(true, std::sync::atomic::Ordering::Relaxed);
        signal_state.in_flight_at_shutdown.store(signal_state.in_flight_total() as u64, std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "fllm-router: termination signal: /ready now answers 503, new connections accepted for {} more seconds, finishing streams for up to {} seconds",
            connect_window_secs.as_secs(),
            drain_secs.as_secs()
        );
        signal_notify.notify_waiters();
    });
    #[cfg(not(unix))]
    tokio::spawn(async move {
        let _ = tokio::signal::ctrl_c().await;
        signal_state.shutting_down.store(true, std::sync::atomic::Ordering::Relaxed);
        signal_state.in_flight_at_shutdown.store(signal_state.in_flight_total() as u64, std::sync::atomic::Ordering::Relaxed);
        signal_notify.notify_waiters();
    });
    let shutting = state.clone();
    let connect_window = async move {
        signalled_for_connect.as_mut().await;
        // the listener stays open (and answers 503 to new work through the
        // shutting_down flag) for this span; then graceful shutdown begins
        tokio::time::sleep(connect_window_secs).await;
        shutting.in_flight_at_shutdown.load(std::sync::atomic::Ordering::Relaxed);
    };
    let serving = axum::serve(listener, app)
        .with_graceful_shutdown(connect_window)
        .into_future();
    let deadline_span = connect_window_secs + drain_secs;
    let deadline = async move {
        signalled_for_deadline.as_mut().await;
        tokio::time::sleep(deadline_span).await;
    };
    let mut serving = std::pin::pin!(serving);
    let mut deadline = std::pin::pin!(deadline);
    match tokio::select! {
        result = &mut serving => result,
        _ = &mut deadline => {
            // the deadline ran out: read the still-running count before the
            // dropped future takes the connections with it (dropping the body
            // decrements the counts again, which would hide the cut)
            let cut = state.in_flight_total() as u64;
            let started_with = state.in_flight_at_shutdown.load(std::sync::atomic::Ordering::Relaxed);
            eprintln!("fllm-router: shutdown deadline of {}s over: {} stream(s) were still running at the signal, {} cut", deadline_span.as_secs(), started_with, if cut == 0 { started_with } else { cut });
            return Ok(());
        }
    } {
        Ok(()) => {
            let cut = state.in_flight_total() as u64;
            let started_with = state.in_flight_at_shutdown.load(std::sync::atomic::Ordering::Relaxed);
            eprintln!("fllm-router: shutdown finished: {} stream(s) were still running at the signal, {} cut at the deadline", started_with, cut);
            Ok(())
        }
        Err(error) => Err(Box::new(error)),
    }
}

/// Gate of the shared listener, before every handler (a service_fn around the
/// whole app).
///
/// An admin request (stats, metrics, drain, reload) is sorted out in this order:
/// first the admin key (or the loopback rule when no tenant is configured) —
/// a refusal costs nothing and holds nothing. Only a checked admin request then
/// takes one of the reserved permits, and its body is read inside
/// `admin_body_timeout`, so a half-sent body holds a permit for that span at
/// most and then ends. A request without the right key never reaches either.
/// Bearer: the admin check reads the headers, which are complete before the
/// body starts; a stranger that sends only the head of `POST /router/drain`
/// is turned away at once and holds no permit at all.
///
/// An inference request is never refused by this gate: the permits reserve
/// connection room for checked admin requests while the fleet runs, and when
/// the permits are all held by checked admin requests the request simply goes
/// to the fair queue like any other — under a full queue it waits there for
/// its turn instead of being refused by an admin holder.
async fn admin_gate(axum::extract::State(state): axum::extract::State<Arc<RouterState>>, request: axum::extract::Request, next: axum::middleware::Next) -> axum::response::Response {
    let path = request.uri().path().to_owned();
    let admin = matches!(path.as_str(), "/router/stats" | "/router/metrics" | "/router/drain" | "/router/reload");
    if !admin {
        return next.run(request).await;
    }
    // 1) the key (or the no-tenant loopback rule): nothing is held yet
    if let Some(refusal) = admin::admin_refusal(&state, request.headers()) {
        return refusal;
    }
    // 2) a reserved permit for this checked admin request, held while its body
    //    arrives (bounded in step 3) and while the handler runs
    let _permit = match state.admin_permits.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            return (axum::http::StatusCode::SERVICE_UNAVAILABLE, "the router is busy; retry the admin request in a second").into_response();
        }
    };
    // 3) the body, inside its own deadline: a half-sent admin body ends here
    let (mut parts, body) = request.into_parts();
    let limit = state.snapshot().admin_body_timeout;
    let bytes = match tokio::time::timeout(limit, axum::body::to_bytes(body, state.snapshot().max_body_bytes)).await {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(error)) => {
            return (axum::http::StatusCode::BAD_REQUEST, format!("cannot read the admin request body: {error}")).into_response();
        }
        Err(_) => {
            return (axum::http::StatusCode::REQUEST_TIMEOUT, format!("the admin request body did not arrive within {} seconds", limit.as_secs())).into_response();
        }
    };
    parts.headers.insert(axum::http::header::CONTENT_LENGTH, axum::http::HeaderValue::from_str(&bytes.len().to_string()).unwrap_or_else(|_| axum::http::HeaderValue::from_static("0")));
    let request = axum::extract::Request::from_parts(parts, axum::body::Body::from(bytes));
    next.run(request).await
}

/// Entry point of the `fllm-router` binary.
pub async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", config::HELP);
        return Ok(());
    }
    let config = config::parse_args(&args)?;
    let mut state = RouterState::new(config)?;
    // remember the config file for reloads (flag form: reload refuses with a reason)
    for (i, arg) in args.iter().enumerate() {
        if arg == "--config" {
            if let Some(path) = args.get(i + 1) {
                if let Some(s) = Arc::get_mut(&mut state) {
                    s.config_file = Some(std::path::PathBuf::from(path));
                }
            }
        }
    }
    if state.backends().is_empty() {
        eprintln!("no backend given: --backend http://host:port (repeat it for every server; with --prefill the servers are --decode)");
        std::process::exit(2);
    }
    health::spawn_health_loop(state.clone());
    // `systemctl reload` (SIGUSR1) re-reads the config file, like POST /router/reload.
    #[cfg(unix)]
    {
        let reload_state = state.clone();
        tokio::spawn(async move {
            let mut signal = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::user_defined1())
                .expect("the SIGUSR1 handler registers");
            while signal.recv().await.is_some() {
                match reload_state.reload_from_file() {
                    Ok(()) => {
                        reload_state.audit_record("router.reload", "signal", serde_json::json!({}));
                        println!("fllm-router: configuration reloaded (SIGUSR1)");
                    }
                    Err(error) => eprintln!("fllm-router: reload refused: {error}"),
                }
            }
        });
    }
    serve(state).await
}
