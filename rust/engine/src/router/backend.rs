//! One backend server of the fleet: its health (active probes plus passive failures), the
//! circuit breaker over recent outcomes, the drain switch, and the counters the router
//! reports. A backend is *routable* when it is healthy, its breaker is closed (or half-open
//! with its probe budget left) and it is not draining.
//!
//! Health has two sources, both real: the active probe loop (`GET /health` of the backend,
//! every `health_interval`) and the passive outcomes of forwarded requests (a 5xx or a
//! connect error fails it at once, a success heals it). The breaker is the second line: over
//! the last `window` outcomes (default 20) a failure share at or above the threshold
//! (default 0.5) opens it for `breaker_open_for` (default 30 s); one probe request is let
//! through at a time while open (half-open), and its outcome closes or re-opens it.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant};

use super::config::BackendSpec;

/// Health of one backend, as the active probe and the passive outcomes see it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Health {
    /// Answers probes (and, at start, assumed healthy until the first probe).
    Up,
    /// Fails probes long enough to be skipped.
    Down,
}

pub struct Backend {
    /// The configured shape of this backend. Behind a lock so a reload replaces it
    /// (model, weight, canary, prefill/decode) on the object requests already hold.
    spec: RwLock<BackendSpec>,
    state: Mutex<BackendState>,
    pub requests: AtomicU64,
    pub failures: AtomicU64,
    pub retries: AtomicU64,
    /// Requests the breaker let through as half-open probes.
    pub breaker_probes: AtomicU64,
}

struct BackendState {
    health: Health,
    last_probe: Option<Instant>,
    /// Rolling outcomes (true = success), capped at the breaker window.
    outcomes: std::collections::VecDeque<bool>,
    breaker_open_until: Option<Instant>,
    breaker_half_open_probe: bool,
    draining: bool,
    /// Requests currently running on this backend.
    in_flight: AtomicU64,
    /// Load the backend reported last (waiting+running from its /metrics), if any.
    reported_waiting: Option<f64>,
    reported_running: Option<f64>,
    /// Places this backend may run at once (from its /metrics: max sequences), if known.
    places_limit: Option<usize>,
    /// Prefix block size the engine advertises (from /admin/prefix-blocks), if known.
    block_size: Option<usize>,
    /// Models the engine itself lists (from /v1/models), learned at health time.
    learned_models: Vec<String>,
}

impl Backend {
    pub fn new(spec: BackendSpec) -> Backend {
        Backend {
            spec: RwLock::new(spec),
            state: Mutex::new(BackendState {
                health: Health::Up,
                last_probe: None,
                outcomes: std::collections::VecDeque::new(),
                breaker_open_until: None,
                breaker_half_open_probe: false,
                draining: false,
                in_flight: AtomicU64::new(0),
                reported_waiting: None,
                reported_running: None,
                places_limit: None,
                block_size: None,
                learned_models: Vec::new(),
            }),
            requests: AtomicU64::new(0),
            failures: AtomicU64::new(0),
            retries: AtomicU64::new(0),
            breaker_probes: AtomicU64::new(0),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BackendState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The current spec (a clone; cheap).
    pub fn spec(&self) -> BackendSpec {
        self.spec.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn url(&self) -> String {
        self.spec.read().unwrap_or_else(|e| e.into_inner()).url.clone()
    }

    /// Replaces the spec (reload): model, weight, canary and roles take effect at once.
    pub fn refresh_spec(&self, spec: BackendSpec) {
        *self.spec.write().unwrap_or_else(|e| e.into_inner()) = spec;
    }

    /// Whether this backend may answer users (decode role; prefill-only never does).
    pub fn serves_users(&self) -> bool {
        self.spec.read().unwrap_or_else(|e| e.into_inner()).decode
    }

    /// Whether this backend may take prefill work.
    pub fn serves_prefill(&self) -> bool {
        self.spec.read().unwrap_or_else(|e| e.into_inner()).prefill
    }

    /// The model names of this backend: the configured one (if any) plus every model
    /// its /v1/models listed (an engine serving a LoRA alias and its base beside each
    /// other answers both; the multi-model case is the normal one).
    pub fn model_names(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let spec = self.spec.read().unwrap_or_else(|e| e.into_inner());
        if !spec.model.is_empty() {
            out.push(spec.model.clone());
        }
        drop(spec);
        for model in self.lock().learned_models.iter() {
            if !out.contains(model) {
                out.push(model.clone());
            }
        }
        out
    }

    /// The configured (or first learned) model name of this backend.
    pub fn model_name(&self) -> Option<String> {
        self.model_names().into_iter().next()
    }

    /// Whether this backend may serve `model` (empty model = any; a backend with no
    /// model at all serves the fleet's single model).
    pub fn serves_model(&self, model: &str) -> bool {
        if model.is_empty() {
            return true;
        }
        let names = self.model_names();
        names.is_empty() || names.iter().any(|known| known == model)
    }

    /// Places this backend may run at once, when the engine reported them.
    pub fn places_limit(&self) -> Option<usize> {
        self.lock().places_limit
    }

    pub fn note_places(&self, places: usize) {
        self.lock().places_limit = Some(places.max(1));
    }

    pub fn block_size(&self) -> Option<usize> {
        self.lock().block_size
    }

    pub fn note_block_size(&self, size: usize) {
        if size > 0 {
            self.lock().block_size = Some(size);
        }
    }

    pub fn note_models(&self, models: Vec<String>) {
        if !models.is_empty() {
            self.lock().learned_models = models;
        }
    }

    /// Whether the backend may take new work right now.
    pub fn is_routable(&self) -> bool {
        let state = self.lock();
        if state.draining || state.health == Health::Down {
            return false;
        }
        // past the cool-down the breaker is still open for general traffic: exactly one
        // claimed half-open probe (try_claim_half_open) may go through
        state.breaker_open_until.is_none()
    }

    /// Claims the half-open probe place when the breaker is open but its cool-down passed.
    /// The caller must report the outcome with [`note_probe_done`](Self::note_probe_done).
    pub fn try_claim_half_open(&self) -> bool {
        let mut state = self.lock();
        if state.draining || state.health == Health::Down {
            return false;
        }
        match state.breaker_open_until {
            Some(until) if Instant::now() > until && !state.breaker_half_open_probe => {
                state.breaker_half_open_probe = true;
                self.breaker_probes.fetch_add(1, Ordering::Relaxed);
                true
            }
            _ => false,
        }
    }

    /// Releases a claimed half-open probe (called by the guard's drop and by note_outcome).
    pub fn note_probe_done(&self) {
        self.lock().breaker_half_open_probe = false;
    }

    /// Records the outcome of one forwarded request.
    pub fn note_outcome(&self, success: bool, window: usize, threshold: f64, open_for: Duration) {
        self.requests.fetch_add(1, Ordering::Relaxed);
        if !success {
            self.failures.fetch_add(1, Ordering::Relaxed);
        }
        let mut state = self.lock();
        let was_probe = state.breaker_half_open_probe;
        state.breaker_half_open_probe = false;
        if success {
            state.health = Health::Up;
        }
        // A successful half-open probe closes the breaker at once (its window is cleared);
        // a failed probe re-opens it for another cool-down. Other outcomes only move the
        // rolling window below.
        if was_probe && success {
            state.outcomes.clear();
            state.breaker_open_until = None;
        }
        let was_open = state.breaker_open_until.is_some();
        state.outcomes.push_back(success);
        while state.outcomes.len() > window.max(1) {
            state.outcomes.pop_front();
        }
        if state.outcomes.len() >= 4 {
            let failed = state.outcomes.iter().filter(|ok| !**ok).count();
            if failed as f64 / state.outcomes.len() as f64 >= threshold {
                state.breaker_open_until = Some(Instant::now() + open_for);
            } else if success {
                state.breaker_open_until = None;
            }
        }
        if !success && was_open {
            state.breaker_open_until = Some(Instant::now() + open_for);
        }
    }

    /// The active-probe verdict (from `GET /health` of the backend). A good /health
    /// marks the process up but does NOT clear the breaker: inference outcomes decide
    /// that (a half-open probe), so a process that answers /health while failing every
    /// request stays skipped.
    pub fn note_probe(&self, up: bool) {
        let mut state = self.lock();
        state.last_probe = Some(Instant::now());
        state.health = if up { Health::Up } else { Health::Down };
    }

    pub fn healthy(&self) -> bool {
        self.lock().health == Health::Up
    }

    pub fn set_draining(&self, draining: bool) {
        self.lock().draining = draining;
    }

    pub fn draining(&self) -> bool {
        self.lock().draining
    }

    pub fn in_flight(&self) -> u64 {
        self.lock().in_flight.load(Ordering::Relaxed)
    }

    /// One request started on this backend (the guard decrements on drop).
    pub fn begin_request(&self) -> InFlight<'_> {
        self.lock().in_flight.fetch_add(1, Ordering::Relaxed);
        InFlight { backend: self }
    }

    /// The load the backend last reported (waiting requests, running requests).
    pub fn reported_load(&self) -> (Option<f64>, Option<f64>) {
        let state = self.lock();
        (state.reported_waiting, state.reported_running)
    }

    pub fn note_load(&self, waiting: f64, running: f64) {
        let mut state = self.lock();
        state.reported_waiting = Some(waiting);
        state.reported_running = Some(running);
    }

    /// The breaker state for stats: "closed", "open" or "half_open".
    pub fn breaker_state(&self) -> &'static str {
        let state = self.lock();
        match state.breaker_open_until {
            None => "closed",
            Some(until) if Instant::now() > until => {
                if state.breaker_half_open_probe { "half_open" } else { "half_open_ready" }
            }
            Some(_) => "open",
        }
    }

    /// JSON of this backend for `/router/stats`. Computed from the one locked state:
    /// `routable` and `breaker` are derived inline, never by re-locking (the std Mutex
    /// is not reentrant — re-locking deadlocked the whole router on the first stats call).
    pub fn stats(&self) -> serde_json::Value {
        let spec = self.spec.read().unwrap_or_else(|e| e.into_inner()).clone();
        let state = self.lock();
        let now = Instant::now();
        let breaker = match state.breaker_open_until {
            None => "closed",
            Some(until) if now > until => {
                if state.breaker_half_open_probe { "half_open" } else { "half_open_ready" }
            }
            Some(_) => "open",
        };
        let routable = !state.draining && state.health == Health::Up && match state.breaker_open_until {
            None => true,
            Some(until) => now > until,
        };
        serde_json::json!({
            "url": spec.url,
            "model": spec.model,
            "weight": spec.weight,
            "canary_weight": spec.canary_weight,
            "decode": spec.decode,
            "prefill": spec.prefill,
            "healthy": state.health == Health::Up,
            "routable": routable,
            "breaker": breaker,
            "draining": state.draining,
            "in_flight": state.in_flight.load(Ordering::Relaxed),
            "requests": self.requests.load(Ordering::Relaxed),
            "failures": self.failures.load(Ordering::Relaxed),
            "retries": self.retries.load(Ordering::Relaxed),
            "reported_waiting": state.reported_waiting,
            "reported_running": state.reported_running,
        })
    }
}

/// Owns the in-flight count of one request on a backend it keeps alive (stream bodies
/// move across tasks, so they need the owned form below).
pub struct InFlightOwned {
    backend: std::sync::Arc<Backend>,
}

impl Backend {
    /// One request started on this backend, owned by the caller (a stream body).
    pub fn begin_request_owned(self: &std::sync::Arc<Self>) -> InFlightOwned {
        self.lock().in_flight.fetch_add(1, Ordering::Relaxed);
        InFlightOwned { backend: self.clone() }
    }
}

impl Drop for InFlightOwned {
    fn drop(&mut self) {
        self.backend.lock().in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Decrements the backend's in-flight count when the request ends.
pub struct InFlight<'a> {
    backend: &'a Backend,
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.backend.lock().in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn backend() -> Backend {
        Backend::new(BackendSpec::plain("http://a:8000"))
    }

    #[test]
    fn the_breaker_opens_on_many_failures_and_a_probe_closes_it() {
        let backend = backend();
        for _ in 0..10 {
            backend.note_outcome(false, 20, 0.5, Duration::from_millis(50));
        }
        assert!(!backend.is_routable(), "the breaker is open");
        assert_eq!(backend.breaker_state(), "open");
        std::thread::sleep(Duration::from_millis(70));
        assert!(backend.try_claim_half_open(), "one probe is let through after the cool-down");
        assert!(!backend.try_claim_half_open(), "only one probe at a time");
        backend.note_outcome(true, 20, 0.5, Duration::from_millis(50));
        assert!(backend.is_routable(), "a successful probe closes the breaker");
    }

    #[test]
    fn a_failed_probe_reopens_the_breaker() {
        let backend = backend();
        for _ in 0..10 {
            backend.note_outcome(false, 20, 0.5, Duration::from_millis(30));
        }
        std::thread::sleep(Duration::from_millis(50));
        assert!(backend.try_claim_half_open());
        backend.note_outcome(false, 20, 0.5, Duration::from_millis(30));
        assert!(!backend.is_routable(), "a failed probe re-opens the breaker");
    }

    #[test]
    fn draining_and_down_backends_are_not_routable() {
        let backend = backend();
        assert!(backend.is_routable());
        backend.set_draining(true);
        assert!(!backend.is_routable());
        backend.set_draining(false);
        backend.note_probe(false);
        assert!(!backend.is_routable());
        backend.note_probe(true);
        assert!(backend.is_routable());
    }
}
