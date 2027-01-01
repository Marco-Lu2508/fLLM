//! The router tenants: API keys of the router with rate limits (requests and tokens per
//! minute), concurrency and model allow lists. Keys are compared by digest like the engine
//! (see `server::security`); only the digest is kept. A tenant that presents no key (or a
//! wrong one) gets the same 401 the engine gives. The fair queue (`super::queue`) shares
//! between tenants by priority class; the per-tenant concurrency limit refuses over it.
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::config::TenantSpec;

/// Token bucket refilled per minute (same rule as the engine's buckets).
struct Bucket {
    /// (tokens, last refill, capacity per minute) behind one lock, so a reload can
    /// resize the bucket while requests are admitted.
    state: Mutex<(f64, Instant, f64)>,
}

impl Bucket {
    fn new(per_minute: f64) -> Bucket {
        Bucket { state: Mutex::new((per_minute, Instant::now(), per_minute)) }
    }

    fn set_capacity(&self, per_minute: f64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        // A raised limit admits again at once (the review's reload case: 2 -> 100
        // must not keep refusing from an empty bucket); a lowered limit only
        // shrinks what is there. The refill clock restarts, so the wider bucket
        // starts exactly at the new capacity and gains nothing twice.
        if per_minute > state.2 {
            state.0 = per_minute;
        } else {
            state.0 = state.0.min(per_minute);
        }
        state.2 = per_minute;
        state.1 = Instant::now();
    }

    fn refilled(&self) -> std::sync::MutexGuard<'_, (f64, Instant, f64)> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let gained = now.duration_since(state.1).as_secs_f64() * state.2 / 60.0;
        state.0 = (state.0 + gained).min(state.2);
        state.1 = now;
        state
    }

    fn take(&self, cost: f64) -> Result<(), Duration> {
        let mut state = self.refilled();
        if state.0 >= cost {
            state.0 -= cost;
            Ok(())
        } else {
            Err(Duration::from_secs_f64(((cost - state.0) * 60.0 / state.2.max(0.001)).max(0.0)))
        }
    }

    fn check(&self) -> Result<(), Duration> {
        let state = self.refilled();
        if state.0 > 0.0 {
            Ok(())
        } else {
            Err(Duration::from_secs_f64(((1.0 - state.0) * 60.0 / state.2.max(0.001)).max(0.0)))
        }
    }

    fn charge(&self, cost: f64) {
        let mut state = self.refilled();
        state.0 = (state.0 - cost).max(-state.2);
    }
}

/// One tenant key with its live limits. The spec lives behind a lock so a reload can
/// take a right away (admin, a model, a raised limit) from the live object at once,
/// while its buckets, slots and counters survive untouched.
pub struct Tenant {
    spec: std::sync::RwLock<TenantSpec>,
    requests: std::sync::RwLock<Option<Bucket>>,
    tokens: std::sync::RwLock<Option<Bucket>>,
    slots: Option<Arc<tokio::sync::Semaphore>>,
    in_flight: Arc<AtomicU64>,
    pub accepted: AtomicU64,
    pub rejected: AtomicU64,
}

impl Tenant {
    pub fn new(spec: TenantSpec) -> Tenant {
        Tenant {
            requests: std::sync::RwLock::new(spec.requests_per_minute.filter(|n| *n > 0.0).map(Bucket::new)),
            tokens: std::sync::RwLock::new(spec.tokens_per_minute.filter(|n| *n > 0.0).map(Bucket::new)),
            slots: spec.concurrency.map(|limit| Arc::new(tokio::sync::Semaphore::new(limit.max(1)))),
            in_flight: Arc::new(AtomicU64::new(0)),
            accepted: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
            spec: std::sync::RwLock::new(spec),
        }
    }

    /// The current spec (a clone; cheap).
    pub fn spec(&self) -> TenantSpec {
        self.spec.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Takes effect at once: new models, limits, priority, admin right. Counters and
    /// buckets keep running; a newly configured bucket starts full, a removed one goes.
    pub fn refresh(&self, spec: TenantSpec) {
        {
            let mut requests = self.requests.write().unwrap_or_else(|e| e.into_inner());
            match spec.requests_per_minute.filter(|n| *n > 0.0) {
                Some(per_minute) => match requests.as_mut() {
                    Some(bucket) => bucket.set_capacity(per_minute),
                    None => *requests = Some(Bucket::new(per_minute)),
                },
                None => *requests = None,
            }
        }
        {
            let mut tokens = self.tokens.write().unwrap_or_else(|e| e.into_inner());
            match spec.tokens_per_minute.filter(|n| *n > 0.0) {
                Some(per_minute) => match tokens.as_mut() {
                    Some(bucket) => bucket.set_capacity(per_minute),
                    None => *tokens = Some(Bucket::new(per_minute)),
                },
                None => *tokens = None,
            }
        }
        let mut current = self.spec.write().unwrap_or_else(|e| e.into_inner());
        *current = spec;
    }

    pub fn is_admin(&self) -> bool {
        self.spec.read().unwrap_or_else(|e| e.into_inner()).admin
    }

    pub fn label(&self) -> String {
        self.spec.read().unwrap_or_else(|e| e.into_inner()).label.clone()
    }

    pub fn priority(&self) -> i32 {
        self.spec.read().unwrap_or_else(|e| e.into_inner()).priority
    }

    /// How long this tenant's requests may wait in the fair queue (its own
    /// setting, or None for the router's `queue_timeout_secs`).
    pub fn queue_timeout(&self) -> Option<Duration> {
        self.spec.read().unwrap_or_else(|e| e.into_inner()).queue_timeout
    }

    pub fn allows_model(&self, model: &str) -> bool {
        let spec = self.spec.read().unwrap_or_else(|e| e.into_inner());
        spec.models.is_empty() || spec.models.iter().any(|allowed| allowed == "*" || allowed == model)
    }

    /// Admission of one request (the same order as the engine: token check, request take).
    /// The buckets follow the current spec, so a reload that raises or lowers a limit
    /// applies from the next request on.
    pub fn admit(&self) -> Result<(), Duration> {
        {
            let tokens = self.tokens.read().unwrap_or_else(|e| e.into_inner());
            if let Some(tokens) = tokens.as_ref() {
                tokens.check()?;
            }
        }
        {
            let requests = self.requests.read().unwrap_or_else(|e| e.into_inner());
            if let Some(requests) = requests.as_ref() {
                requests.take(1.0)?;
            }
        }
        Ok(())
    }

    pub fn charge_tokens(&self, count: u64) {
        let tokens = self.tokens.read().unwrap_or_else(|e| e.into_inner());
        if let Some(tokens) = tokens.as_ref() {
            tokens.charge(count as f64);
        }
    }

    /// Reserves one concurrency place; the guard frees it on drop.
    pub fn acquire(self: &Arc<Self>) -> Result<TenantGuard, Duration> {
        let Some(slots) = &self.slots else {
            return Ok(TenantGuard { permit: None, counter: self.in_flight.clone() });
        };
        match slots.clone().try_acquire_owned() {
            Ok(permit) => {
                self.in_flight.fetch_add(1, Ordering::Relaxed);
                Ok(TenantGuard { permit: Some(permit), counter: self.in_flight.clone() })
            }
            Err(_) => Err(Duration::from_secs(2)),
        }
    }

    pub fn in_flight(&self) -> u64 {
        self.in_flight.load(Ordering::Relaxed)
    }
}

pub struct TenantGuard {
    permit: Option<tokio::sync::OwnedSemaphorePermit>,
    counter: Arc<AtomicU64>,
}

impl TenantGuard {
    fn counted(&self) -> bool {
        self.permit.is_some()
    }
}

impl Drop for TenantGuard {
    fn drop(&mut self) {
        if self.counted() {
            self.counter.fetch_sub(1, Ordering::Relaxed);
        }
        let _ = &self.permit;
    }
}

/// The tenant table of the router: digests of the keys, plus the anonymous tenant used when
/// no key is configured at all (an open router, as before).
///
/// One table lives in the router state. A reload rebuilds it from the new specs but keeps
/// the `Arc<Tenant>` of every tenant whose label AND key stayed the same, so its buckets,
/// slots and counters survive; a changed key or a removed tenant starts fresh (and a removed
/// tenant is gone from the table at once).
pub struct Tenants {
    by_digest: HashMap<[u8; 32], Arc<Tenant>>,
    anonymous: Arc<Tenant>,
    /// The tenant labels in the order of the configuration (for stats).
    pub labels: Vec<String>,
}

impl Tenants {
    pub fn build(specs: &[TenantSpec]) -> Tenants {
        let mut by_digest = HashMap::new();
        let mut labels = Vec::new();
        for spec in specs {
            labels.push(spec.label.clone());
            by_digest.insert(crate::server::security::digest_of(&spec.key), Arc::new(Tenant::new(spec.clone())));
        }
        Tenants {
            by_digest,
            anonymous: Arc::new(Tenant::new(TenantSpec { label: "anonymous".into(), key: String::new(), admin: false, models: Vec::new(), priority: 0, requests_per_minute: None, tokens_per_minute: None, concurrency: None, queue_timeout: None })),
            labels,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.by_digest.is_empty()
    }

    /// Rebuilds the table from new specs, keeping the live tenant (buckets, slots,
    /// counters) of every label whose key did not change.
    pub fn rebuilt(&self, specs: &[TenantSpec]) -> Tenants {
        let mut by_digest = HashMap::new();
        let mut labels = Vec::new();
        for spec in specs {
            labels.push(spec.label.clone());
            let digest = crate::server::security::digest_of(&spec.key);
            let kept = self
                .by_digest
                .get(&digest)
                .filter(|old| old.spec().label == spec.label && old.spec().key == spec.key);
            let tenant = match kept {
                // new spec on the old object: limits, models and the admin right of the
                // file win at once; buckets, slots and counters survive
                Some(old) => {
                    old.refresh(spec.clone());
                    old.clone()
                }
                None => Arc::new(Tenant::new(spec.clone())),
            };
            by_digest.insert(digest, tenant);
        }
        Tenants { by_digest, anonymous: self.anonymous.clone(), labels }
    }

    /// The live tenant of a label (for stats), if any.
    pub fn by_label(&self, label: &str) -> Option<Arc<Tenant>> {
        self.by_digest.values().find(|tenant| tenant.spec().label == label).cloned()
    }

    /// Whether a presented key belongs to an admin tenant.
    pub fn is_admin(&self, presented: Option<&str>) -> bool {
        self.lookup(presented).is_some_and(|tenant| tenant.is_admin())
    }

    /// The tenant of a presented key (`None` when the key is wrong; the anonymous tenant
    /// when the router has no key at all).
    pub fn lookup(&self, presented: Option<&str>) -> Option<Arc<Tenant>> {
        if self.by_digest.is_empty() {
            return Some(self.anonymous.clone());
        }
        let key = presented?;
        let digest = crate::server::security::digest_of(key);
        let mut found = None;
        for (known, tenant) in &self.by_digest {
            // no early exit: every configured key is visited (same rule as the engine)
            let mut difference = 0u8;
            for (x, y) in known.iter().zip(digest.iter()) {
                difference |= x ^ y;
            }
            if std::hint::black_box(difference) == 0 && found.is_none() {
                found = Some(tenant.clone());
            }
        }
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tenant(label: &str, key: &str, rpm: Option<f64>) -> TenantSpec {
        TenantSpec { label: label.into(), key: key.into(), admin: false, models: Vec::new(), priority: 0, requests_per_minute: rpm, tokens_per_minute: None, concurrency: None, queue_timeout: None }
    }

    #[test]
    fn keys_are_matched_by_digest_and_open_means_anonymous() {
        let open = Tenants::build(&[]);
        assert!(open.lookup(None).is_some(), "no key configured: the router stays open");
        let tenants = Tenants::build(&[tenant("a", "secret-a", None), tenant("b", "secret-b", None)]);
        assert_eq!(tenants.lookup(Some("secret-a")).unwrap().label(), "a");
        assert!(tenants.lookup(Some("secret-x")).is_none());
        assert!(tenants.lookup(None).is_none());
    }

    #[test]
    fn rate_limits_are_per_tenant() {
        let tenants = Tenants::build(&[tenant("a", "ka", Some(2.0)), tenant("b", "kb", Some(2.0))]);
        let a = tenants.lookup(Some("ka")).unwrap();
        assert!(a.admit().is_ok());
        assert!(a.admit().is_ok());
        assert!(a.admit().is_err(), "the third request of tenant a is limited");
        assert!(tenants.lookup(Some("kb")).unwrap().admit().is_ok(), "tenant b has its own budget");
    }

    #[test]
    fn a_reload_takes_rights_away_at_once_and_keeps_the_counters() {
        // spec v1: limit 2/min, models [m], admin
        let v1 = TenantSpec { label: "t".into(), key: "k1".into(), admin: true, models: vec!["m".into()], priority: 0, requests_per_minute: Some(2.0), tokens_per_minute: None, concurrency: None, queue_timeout: None };
        let table = Tenants::build(&[v1]);
        let tenant = table.lookup(Some("k1")).unwrap();
        assert!(tenant.admit().is_ok());
        assert!(tenant.admit().is_ok());
        assert!(tenant.admit().is_err(), "limit 2 refuses the third");
        assert!(tenant.allows_model("m") && !tenant.allows_model("other"));
        assert!(tenant.is_admin());
        assert_eq!(tenant.accepted.load(Ordering::Relaxed), 0, "admit does not count accepted (the proxy does)");

        // spec v2 (the review's D case): limit 100, models [other], admin gone
        let v2 = TenantSpec { label: "t".into(), key: "k1".into(), admin: false, models: vec!["other".into()], priority: 0, requests_per_minute: Some(100.0), tokens_per_minute: None, concurrency: None, queue_timeout: None };
        let table2 = table.rebuilt(&[v2]);
        let tenant2 = table2.lookup(Some("k1")).unwrap();
        assert!(std::sync::Arc::ptr_eq(&tenant, &tenant2), "same live object (counters survive)");
        assert!(tenant2.admit().is_ok(), "limit 100 admits again at once");
        assert!(!tenant2.allows_model("m") && tenant2.allows_model("other"), "model list of the file wins");
        assert!(!tenant2.is_admin(), "admin right taken away is gone");
        assert!(!table2.is_admin(Some("k1")), "the table agrees: not admin any more");
    }
}
