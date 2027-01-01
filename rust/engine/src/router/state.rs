//! Shared state of the router: the reloadable configuration, the backends, the client,
//! and the health loop. A reload swaps the configuration (backends, tenants, weights)
//! under the lock; requests in flight keep the backend objects they started on, so a
//! reload never drops a stream (the proxy holds its `Arc<Backend>` to the end).
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::backend::Backend;
use super::config::RouterConfig;
use super::{metrics::RouterMetrics, otel::RouterTracer, prefix::BlockIndex, queue::FairQueue, session::{new_sessions, SharedSessions}, tenant::Tenants};

pub struct RouterState {
    /// The reloadable configuration (backends, tenants, weights, limits).
    pub config: Mutex<RouterConfig>,
    /// The config file a reload re-reads (none for the flag form: reload then refuses).
    pub config_file: Option<std::path::PathBuf>,
    /// Backend objects by URL (kept across reloads so counters and breakers survive).
    backends: Mutex<HashMap<String, Arc<Backend>>>,
    /// The client to the backends (built once; TLS settings are fixed at start).
    pub client: reqwest::Client,
    /// The mTLS client identity files (cert, key, ca) when configured.
    pub tls_paths: Option<(std::path::PathBuf, std::path::PathBuf, Option<std::path::PathBuf>)>,
    /// The live tenant table (one for the process lifetime; reload keeps counters).
    pub tenants: Mutex<Tenants>,
    /// The router's own key for the engines (node key), when configured.
    pub node_key: Option<String>,
    /// Set when a termination signal arrives: new work is refused, running streams
    /// finish within drain_seconds, then the process ends (see router::serve).
    pub shutting_down: std::sync::atomic::AtomicBool,
    /// Streams still running when such a signal arrived (the end line of the
    /// drain names how many were cut when the deadline ran out).
    pub in_flight_at_shutdown: std::sync::atomic::AtomicU64,
    /// Whether the admin routes of this process sit on their own (loopback) listener.
    /// Set by `serve` before binding; the snapshot of the same fact for the handlers is
    /// `admin_on_own_listener` below (the field the handlers read).
    pub on_admin_listener: std::sync::atomic::AtomicBool,
    pub queue: Arc<FairQueue>,
    /// Reserved connection permits for the admin routes: stats, drain and reload
    /// must stay reachable while the request handlers sit in the fair queue
    /// (an operator draining a dead backend during an outage is exactly when
    /// the admin routes matter). The public listener the gate in `super::serve`
    /// takes one permit per CHECKED admin request (after the key check, before
    /// the body is read); inference requests never need one and are never
    /// refused because the permits are all held — an unchecked stranger holds
    /// none of them.
    pub admin_permits: Arc<tokio::sync::Semaphore>,
    pub sessions: SharedSessions,
    pub blocks: Arc<BlockIndex>,
    pub metrics: RouterMetrics,
    pub tracer: RouterTracer,
    /// Usage log of the router (append-only file), when configured.
    pub usage: Option<Arc<crate::server::usage::UsageLog>>,
    /// Audit log of administrative actions, when configured.
    pub audit: Option<Arc<crate::server::audit::AuditLog>>,
}

impl RouterState {
    pub fn new(config: RouterConfig) -> Result<Arc<RouterState>, Box<dyn std::error::Error>> {
        let client = build_client(&config)?;
        let usage = config.usage_path.as_ref().map(|path| Arc::new(crate::server::usage::UsageLog::open(path, false)));
        let audit = config.audit_path.as_ref().map(|path| Arc::new(crate::server::audit::AuditLog::open(path)));
        let node_key = config.node_key.clone();
        let queue = Arc::new(FairQueue::new(config.queue_capacity));
        let state = Arc::new(RouterState {
            config: Mutex::new(config.clone()),
            config_file: None,
            backends: Mutex::new(HashMap::new()),
            client,
            tls_paths: tls_paths_of(&config),
            tenants: Mutex::new(Tenants::build(&config.tenants)),
            node_key,
            shutting_down: std::sync::atomic::AtomicBool::new(false),
            in_flight_at_shutdown: std::sync::atomic::AtomicU64::new(0),
            on_admin_listener: std::sync::atomic::AtomicBool::new(false),
            queue,
            admin_permits: Arc::new(tokio::sync::Semaphore::new(16)),
            sessions: new_sessions(1 << 16),
            blocks: Arc::new(BlockIndex::new()),
            metrics: RouterMetrics::default(),
            tracer: RouterTracer::from_env(),
            usage,
            audit,
        });
        state.backends_for(&config);
        Ok(state)
    }

    /// The current configuration (a clone; cheap enough per request).
    pub fn snapshot(&self) -> RouterConfig {
        self.config.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Replaces the configuration: backend specs are refreshed on the live objects
    /// (model, weight, canary, roles take effect at once), removed backends leave the
    /// map (their in-flight requests keep the Arc), and the tenant table is rebuilt
    /// keeping the counters of tenants that stay.
    pub fn reload(&self, config: RouterConfig) {
        self.backends_for(&config);
        {
            let mut table = self.tenants.lock().unwrap_or_else(|e| e.into_inner());
            *table = table.rebuilt(&config.tenants);
        }
        *self.config.lock().unwrap_or_else(|e| e.into_inner()) = config;
    }

    /// Re-reads the configuration file (`--config`) and swaps it in. Streams in flight
    /// keep their backend objects, so nothing is dropped.
    pub fn reload_from_file(&self) -> Result<(), String> {
        let Some(path) = &self.config_file else {
            return Err("this router was started with flags, not --config; a reload needs a config file".into());
        };
        let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let config = RouterConfig::from_json(&text)?;
        self.reload(config);
        Ok(())
    }

    /// The backend objects of a configuration, by URL: existing objects get the new
    /// spec, new URLs get new objects, removed URLs leave the map (in-flight requests
    /// keep their Arc and finish; the map no longer grows without bound).
    fn backends_for(&self, config: &RouterConfig) -> Vec<Arc<Backend>> {
        let mut guard = self.backends.lock().unwrap_or_else(|e| e.into_inner());
        let keep: std::collections::HashSet<&str> = config.backends.iter().map(|spec| spec.url.as_str()).collect();
        guard.retain(|url, _| keep.contains(url.as_str()));
        let mut out = Vec::new();
        for spec in &config.backends {
            let backend = guard.entry(spec.url.clone()).or_insert_with(|| Arc::new(Backend::new(spec.clone())));
            backend.refresh_spec(spec.clone());
            out.push(backend.clone());
        }
        out
    }

    /// The backends of the current configuration, in configuration order.
    pub fn backends(&self) -> Vec<Arc<Backend>> {
        let config = self.snapshot();
        self.backends_for(&config)
    }

    /// Requests currently running on all backends (for the termination drain).
    pub fn in_flight_total(&self) -> usize {
        self.backends().iter().map(|b| b.in_flight() as usize).sum()
    }

    /// The prefill backends of the current configuration.
    pub fn prefill_backends(&self) -> Vec<Arc<Backend>> {
        self.backends().into_iter().filter(|b| b.serves_prefill()).collect()
    }

    /// The live tenant table (shared for the process lifetime; never rebuilt per request).
    pub fn tenant_table(&self) -> std::sync::MutexGuard<'_, Tenants> {
        self.tenants.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The tenant of a presented key from the live table.
    pub fn lookup_tenant(&self, presented: Option<&str>) -> Option<Arc<super::tenant::Tenant>> {
        self.tenants.lock().unwrap_or_else(|e| e.into_inner()).lookup(presented)
    }

    /// Whether the presented key is an admin tenant key.
    pub fn is_admin_key(&self, presented: Option<&str>) -> bool {
        // an open router (no tenants configured) has no admin key: admin routes refuse
        if self.snapshot().tenants.is_empty() {
            return false;
        }
        self.tenants.lock().unwrap_or_else(|e| e.into_inner()).is_admin(presented)
    }

    pub fn audit_record(&self, action: &str, actor: &str, detail: serde_json::Value) {
        if let Some(audit) = &self.audit {
            audit.record(action, actor, detail);
        }
    }
}

fn tls_paths_of(config: &RouterConfig) -> Option<(std::path::PathBuf, std::path::PathBuf, Option<std::path::PathBuf>)> {
    match (&config.tls_cert, &config.tls_key) {
        (Some(cert), Some(key)) => Some((cert.clone(), key.clone(), config.tls_ca.clone())),
        _ => None,
    }
}

/// The HTTP client of the router: 5 s connect timeout and `read_timeout` (the
/// longest gap between two pieces of an answer), never a total time over a
/// whole answer, so a healthy stream of any length survives while a backend
/// that stops answering ends after `request_timeout` without a byte. The time
/// to the response head is bounded per request in the proxy (the same span);
/// `request_timeout_secs` is that span for both, and a non-streaming answer
/// has its own total-time rule there (see docs/cluster.md). A client-level
/// total `.timeout()` must NOT be set here: reqwest would cut every stream at
/// that span no matter how healthy (the review's case (a)). mTLS identity when
/// configured.
pub fn build_client(config: &RouterConfig) -> Result<reqwest::Client, Box<dyn std::error::Error>> {
    let mut builder = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .read_timeout(config.request_timeout)
        .pool_idle_timeout(Duration::from_secs(90))
        .pool_max_idle_per_host(64);
    if let Some((cert, key, ca)) = tls_paths_of(config) {
        let cert_text = std::fs::read_to_string(&cert)?;
        let key_text = std::fs::read_to_string(&key)?;
        let identity = reqwest::Identity::from_pem(format!("{cert_text}\n{key_text}").as_bytes())?;
        builder = builder.identity(identity);
        if let Some(ca) = ca {
            let ca_text = std::fs::read_to_string(&ca)?;
            let certificate = reqwest::Certificate::from_pem(ca_text.as_bytes())?;
            builder = builder.add_root_certificate(certificate);
        }
    }
    Ok(builder.build()?)
}

/// The reconnect deadline of a half-open breaker probe, in seconds (the config value).
pub fn breaker_open_for(config: &RouterConfig) -> Duration {
    config.breaker_open_for
}
