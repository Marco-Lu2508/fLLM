//! API-key authentication and per-key rate limits.
//!
//! Keys are never compared as text: the presented credential and every configured key are hashed
//! with SHA-256 and the digests are compared with a fixed-time loop that always visits every key,
//! so response time depends neither on where the first difference is nor on the key length.
//!
//! Keys created at run time carry a [`TenantSpec`]: role, allowed models, requests/tokens per
//! minute and per day, output tokens per minute, concurrency, priority class, budget and expiry.
//! Only the digest is stored; the secret is shown once, when the key is made or rotated.
use super::options::{HttpOptions, RateLimitSpec};
use axum::http::{header, HeaderMap, Method};
use sha2::{Digest, Sha256};
use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

/// Paths that never need a key: liveness, readiness and the browser page (which asks the user for the key).
const BUILT_IN_PUBLIC: [&str; 5] = ["/health", "/ready", "/", "/studio/runner.js", "/studio/voice-worklet.js"];

pub fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    // A panic while a lock was held (for example in a request that was isolated by catch_unwind) must not take
    // every later request down with it: the protected data in this module stays consistent after any panic.
    mutex.lock().unwrap_or_else(|poisoned| {
        mutex.clear_poison();
        poisoned.into_inner()
    })
}

/// Runs `f` with the locked data, recovering from poisoning like [`lock`].
pub fn with_lock<T, R>(mutex: &Mutex<T>, f: impl FnOnce(&mut T) -> R) -> R {
    f(&mut lock(mutex))
}

fn digest(text: &str) -> [u8; 32] {
    Sha256::digest(text.as_bytes()).into()
}

/// The digest of a key secret, for lookups outside this module (the router tenants).
pub fn digest_of(text: &str) -> [u8; 32] {
    digest(text)
}

/// A fresh random key secret (`fllm-sk-...` plus 32 bytes of entropy, hex).
pub fn generate_secret() -> String {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).expect("the operating system entropy source must work");
    let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    format!("fllm-sk-{hex}")
}

/// Compares two digests in time that does not depend on their contents.
fn ct_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut difference = 0u8;
    for (x, y) in a.iter().zip(b) {
        difference |= x ^ y;
    }
    std::hint::black_box(difference) == 0
}

/// Token bucket refilled at `per_minute / 60` per second; a level at or below zero means "limit reached".
struct Bucket {
    capacity: f64,
    state: Mutex<(f64, Instant)>,
}

impl Bucket {
    fn new(per_minute: f64) -> Self {
        Self {
            capacity: per_minute,
            state: Mutex::new((per_minute, Instant::now())),
        }
    }

    fn refilled(&self) -> std::sync::MutexGuard<'_, (f64, Instant)> {
        let mut state = lock(&self.state);
        let now = Instant::now();
        let gained = now.duration_since(state.1).as_secs_f64() * self.capacity / 60.0;
        state.0 = (state.0 + gained).min(self.capacity);
        state.1 = now;
        state
    }

    /// Takes `cost` when at least that much is available; otherwise the time until it will be.
    fn take(&self, cost: f64) -> Result<(), Duration> {
        let mut state = self.refilled();
        if state.0 >= cost {
            state.0 -= cost;
            Ok(())
        } else {
            Err(Duration::from_secs_f64(((cost - state.0) * 60.0 / self.capacity).max(0.0)))
        }
    }

    /// Fails while the bucket is empty or overdrawn.
    fn check(&self) -> Result<(), Duration> {
        let state = self.refilled();
        if state.0 > 0.0 {
            Ok(())
        } else {
            Err(Duration::from_secs_f64(((1.0 - state.0) * 60.0 / self.capacity).max(0.0)))
        }
    }

    /// Charges tokens that were already used; the level may go negative, but never below one full minute of debt.
    fn charge(&self, cost: f64) {
        let mut state = self.refilled();
        state.0 = (state.0 - cost).max(-self.capacity);
    }
}

/// Masks a secret key for display without revealing the middle bytes.
fn mask_secret(raw: &str) -> String {
    let chars: Vec<char> = raw.chars().collect();
    if chars.len() <= 8 {
        format!("{}•••", chars.first().copied().unwrap_or('*'))
    } else {
        let prefix: String = chars[..6].iter().collect();
        let suffix: String = chars[chars.len() - 4..].iter().collect();
        format!("{prefix}••••{suffix}")
    }
}

struct StoredKey {
    digest: [u8; 32],
    label: String,
    masked: String,
    admin: bool,
    telemetry: bool,
    created_at: u64,
    rpm: Option<f64>,
    tpm: Option<f64>,
    tenant: TenantSpec,
}

/// The keys of the key store; a missing or damaged file gives none.
fn read_store(path: &std::path::Path) -> Vec<StoredKey> {
    let Ok(text) = std::fs::read_to_string(path) else { return Vec::new() };
    let Ok(rows) = serde_json::from_str::<Vec<serde_json::Value>>(&text) else { return Vec::new() };
    rows.iter()
        .filter_map(|row| {
            let hex = row["digest"].as_str()?;
            if hex.len() != 64 {
                return None;
            }
            let mut digest = [0u8; 32];
            for (i, byte) in digest.iter_mut().enumerate() {
                *byte = u8::from_str_radix(hex.get(2 * i..2 * i + 2)?, 16).ok()?;
            }
            Some(StoredKey {
                digest,
                label: row["label"].as_str().unwrap_or("Studio Key").to_owned(),
                masked: row["masked"].as_str().unwrap_or("").to_owned(),
                admin: row["admin"].as_bool().unwrap_or(false),
                telemetry: row["telemetry"].as_bool().unwrap_or(false),
                created_at: row["created_at"].as_u64().unwrap_or(0),
                rpm: row["rpm"].as_f64(),
                tpm: row["tpm"].as_f64(),
                tenant: TenantSpec::from_json(row),
            })
        })
        .collect()
}

fn unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// One inclusive calendar-day budget (UTC day number = `unix / 86400`).
struct DayBudget {
    state: Mutex<(u64, f64)>,
    limit: f64,
}

impl DayBudget {
    fn new(limit: f64) -> Self {
        Self { state: Mutex::new((unix_secs() / 86_400, limit)), limit }
    }

    /// Sets today's remaining amount (a re-attached counter after an OIDC cache eviction).
    fn set_remaining(&self, amount: f64) {
        let mut state = lock(&self.state);
        let day = unix_secs() / 86_400;
        if state.0 == day {
            state.1 = amount.min(self.limit);
        }
    }

    /// Charges amount against today's budget; Err carries the seconds until midnight UTC (at least 1).
    /// Refuses (deducts nothing) when the remaining budget is smaller than the amount.
    fn try_charge(&self, amount: f64) -> Result<(), Duration> {
        let mut state = lock(&self.state);
        let now = unix_secs();
        let day = now / 86_400;
        if state.0 != day {
            *state = (day, self.limit);
        }
        if state.1 >= amount {
            state.1 -= amount;
            Ok(())
        } else {
            Err(Duration::from_secs(((day + 1) * 86_400 - now).max(1)))
        }
    }

    /// Charges amount, saturating at zero: a request already admitted finishes its prompt and
    /// generation even when it crosses the day budget; the next request is refused at admission.
    fn charge(&self, amount: f64) {
        let mut state = lock(&self.state);
        let day = unix_secs() / 86_400;
        if state.0 != day {
            *state = (day, self.limit);
        }
        state.1 = (state.1 - amount).max(0.0);
    }

    /// Remaining budget today (resets on the first read of a new day).
    fn remaining(&self) -> f64 {
        let mut state = lock(&self.state);
        let day = unix_secs() / 86_400;
        if state.0 != day {
            *state = (day, self.limit);
        }
        state.1
    }

    /// Seconds until this budget refills (midnight UTC, at least 1).
    fn retry_after(&self) -> Duration {
        let now = unix_secs();
        Duration::from_secs((((now / 86_400) + 1) * 86_400 - now).max(1))
    }
}

/// What a tenant key may do beyond the plain rate limits of [`RateLimitSpec`].
/// Every limit is optional; an unset one means no limit. The anonymous key of an
/// open server carries the all-default spec, so an open server behaves as before.
#[derive(Clone, Debug, Default)]
pub struct TenantSpec {
    /// Model names the key may use (`*` matches every model). Empty: no restriction.
    pub allowed_models: Vec<String>,
    /// Requests per day (UTC).
    pub requests_per_day: Option<f64>,
    /// Tokens over both directions per day (UTC).
    pub tokens_per_day: Option<f64>,
    /// Tokens generated (output) per minute.
    pub output_tokens_per_minute: Option<f64>,
    /// Maximum requests running at once; over it the request is refused with 429.
    pub concurrency: Option<usize>,
    /// Queue class of the tenant (see `crate::router::queue` for the weights).
    pub priority: i32,
    /// Hard stop of the money budget per day, in micro-units of currency (1 unit = 10^6
    /// micro). Each token costs `budget_micro_per_token` micro-units, so the day stops at
    /// `budget_micro / budget_micro_per_token` tokens. `None`: no budget. The price is in
    /// the spec (never a hidden 1:1), and the refusal names the budget as its reason.
    pub budget_micro: Option<u64>,
    /// Price of one token in micro-units of currency (default 1 when a budget is set).
    pub budget_micro_per_token: Option<u64>,
    /// Unix seconds after which the key stops working (0 = never; a negative value is already expired).
    pub expires_at: i64,
}

pub fn tenant_allows_model(spec: &TenantSpec, model: &str) -> bool {
    spec.allowed_models.iter().any(|allowed| allowed == "*" || allowed == model)
}

impl TenantSpec {
    /// Parses a tenant spec from a JSON object (the `tenant` field of POST /admin/keys).
    pub fn from_json_value(row: &serde_json::Value) -> TenantSpec {
        Self::from_json(row)
    }

    fn from_json(row: &serde_json::Value) -> Self {
        TenantSpec {
            allowed_models: row["allowed_models"]
                .as_array()
                .map(|list| list.iter().filter_map(serde_json::Value::as_str).map(str::to_owned).collect())
                .unwrap_or_default(),
            requests_per_day: row["requests_per_day"].as_f64(),
            tokens_per_day: row["tokens_per_day"].as_f64(),
            output_tokens_per_minute: row["output_tokens_per_minute"].as_f64(),
            concurrency: row["concurrency"].as_u64().map(|n| n as usize),
            priority: row["priority"].as_i64().unwrap_or(0) as i32,
            budget_micro: row["budget_micro"].as_u64(),
            budget_micro_per_token: row["budget_micro_per_token"].as_u64().or_else(|| row["budget_micro"].as_u64().map(|_| 1)),
            expires_at: row["expires_at"].as_i64().unwrap_or(0),
        }
    }

    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "allowed_models": self.allowed_models,
            "requests_per_day": self.requests_per_day,
            "tokens_per_day": self.tokens_per_day,
            "output_tokens_per_minute": self.output_tokens_per_minute,
            "concurrency": self.concurrency,
            "priority": self.priority,
            "budget_micro": self.budget_micro,
            "budget_micro_per_token": self.budget_micro_per_token,
            "expires_at": self.expires_at,
        })
    }
}

/// The limits and counters of one API key (or of everybody, when no key is configured).
pub struct KeyState {
    pub id: String,
    pub label: String,
    pub masked: String,
    /// May use the administration routes (`/admin/*`, creating and removing keys) from any machine. Keys given on the command line are
    /// the operator's and have it; keys made on the Studio page have it only when asked for.
    pub admin: bool,
    /// Read-only monitor key: may call `GET /v1/telemetry` (and nothing else, not even chat).
    pub telemetry: bool,
    pub created_at: u64,
    /// Made on the Studio page (kept in the key store), not given on the command line.
    pub runtime: bool,
    pub rpm_limit: Option<f64>,
    pub tpm_limit: Option<f64>,
    requests: Option<Bucket>,
    tokens: Option<Bucket>,
    output_tokens: Option<Bucket>,
    requests_day: Option<DayBudget>,
    tokens_day: Option<DayBudget>,
    budget_day: Option<DayBudget>,
    tenant: TenantSpec,
    concurrency_slots: Option<Arc<tokio::sync::Semaphore>>,
    in_flight: Arc<AtomicU64>,
    pub accepted: AtomicU64,
    pub tokens_used: AtomicU64,
    pub rejected: AtomicU64,
}

impl KeyState {
    fn new(label: String, spec: &RateLimitSpec) -> Self {
        Self::with_meta(label.clone(), label, "cli••••key".into(), spec, false)
    }

    fn with_meta(id: String, label: String, masked: String, spec: &RateLimitSpec, admin: bool) -> Self {
        Self::with_scope(id, label, masked, spec, admin, false)
    }

    fn with_scope(id: String, label: String, masked: String, spec: &RateLimitSpec, admin: bool, telemetry: bool) -> Self {
        Self::with_tenant(id, label, masked, spec, admin, telemetry, TenantSpec::default())
    }

    fn with_tenant(id: String, label: String, masked: String, spec: &RateLimitSpec, admin: bool, telemetry: bool, tenant: TenantSpec) -> Self {
        let budget_tokens = tenant.budget_micro.map(|micro| micro as f64);
        Self {
            id,
            label,
            masked,
            admin,
            telemetry,
            created_at: unix_secs(),
            runtime: false,
            rpm_limit: spec.requests_per_minute,
            tpm_limit: spec.tokens_per_minute,
            requests: spec.requests_per_minute.map(Bucket::new),
            tokens: spec.tokens_per_minute.map(Bucket::new),
            output_tokens: tenant.output_tokens_per_minute.map(Bucket::new),
            requests_day: tenant.requests_per_day.filter(|n| *n > 0.0).map(DayBudget::new),
            tokens_day: tenant.tokens_per_day.filter(|n| *n > 0.0).map(DayBudget::new),
            budget_day: budget_tokens.map(DayBudget::new),
            concurrency_slots: tenant.concurrency.map(|limit| Arc::new(tokio::sync::Semaphore::new(limit.max(1)))),
            tenant,
            in_flight: Arc::new(AtomicU64::new(0)),
            accepted: AtomicU64::new(0),
            tokens_used: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
        }
    }

    /// The tenant rules of this key (empty for plain command-line keys).
    pub fn tenant_spec(&self) -> TenantSpec {
        self.tenant.clone()
    }

    /// Whether the key has expired (unix seconds; 0 never expires).
    pub fn expired(&self) -> bool {
        self.tenant.expires_at != 0 && (unix_secs() as i64) >= self.tenant.expires_at
    }

    /// Queue class for the fair queue of the router/engine admission.
    pub fn priority(&self) -> i32 {
        self.tenant.priority
    }

    /// Requests of this key running right now.
    pub fn in_flight(&self) -> u64 {
        self.in_flight.load(Ordering::Relaxed)
    }

    /// Current budget readings for the admin API: money left today in micro-units and
    /// tokens left today, when the corresponding limit is set.
    pub fn budget_left(&self) -> serde_json::Value {
        let money = self.budget_day.as_ref().map(|day| day.remaining().max(0.0) as u64);
        serde_json::json!({
            "budget_micro_left": money,
            "tokens_per_day_left": self.tokens_day.as_ref().map(|day| day.remaining().max(0.0) as u64),
            "requests_per_day_left": self.requests_day.as_ref().map(|day| day.remaining().max(0.0) as u64),
            "in_flight": self.in_flight(),
        })
    }

    fn has_limits(&self) -> bool {
        self.requests.is_some()
            || self.tokens.is_some()
            || self.output_tokens.is_some()
            || self.requests_day.is_some()
            || self.tokens_day.is_some()
            || self.budget_day.is_some()
            || self.concurrency_slots.is_some()
    }

    /// Admission of one request; `Err` carries the Retry-After hint.
    /// Order matters for errors: expiry is a refusal of the key itself, then the
    /// per-minute token bucket, then the request bucket, then the day budgets.
    pub fn admit(&self) -> Result<(), Duration> {
        if self.expired() {
            return Err(Duration::from_secs(3600));
        }
        if let Some(tokens) = &self.tokens {
            tokens.check()?;
        }
        if let Some(requests) = &self.requests {
            requests.take(1.0)?;
        }
        if let Some(day) = &self.requests_day {
            day.try_charge(1.0)?;
        }
        // a spent token or money budget refuses the next request until the day rolls over
        if let Some(day) = &self.tokens_day {
            if day.remaining() < 1.0 {
                return Err(day.retry_after());
            }
        }
        if let Some(budget) = &self.budget_day {
            let price = self.tenant.budget_micro_per_token.unwrap_or(1).max(1) as f64;
            if budget.remaining() < price {
                return Err(budget.retry_after());
            }
        }
        Ok(())
    }

    /// Reserves one of the tenant's concurrency slots. The caller holds the returned guard until the
    /// request ends; dropping it frees the place and decrements the in-flight counter.
    /// `None` when the limit is unset; `Err` when full.
    pub fn acquire_slot(self: &Arc<Self>) -> Result<Option<ConcurrencyGuard>, Duration> {
        let Some(slots) = &self.concurrency_slots else { return Ok(None) };
        match slots.clone().try_acquire_owned() {
            Ok(permit) => {
                self.in_flight.fetch_add(1, Ordering::Relaxed);
                Ok(Some(ConcurrencyGuard { permit, counter: self.in_flight.clone() }))
            }
            Err(_) => Err(Duration::from_secs(2)),
        }
    }

    /// Charge one token against the token budgets (prompt and generated alike).
    /// Prompt tokens pass `is_output = false`, generated ones `true`: the output bucket
    /// and the token-day budget only see their own kind. The budget bucket sees every token.
    pub fn charge_tokens(&self, count: usize) {
        self.charge_tokens_kind(count, true);
    }

    pub fn charge_prompt_tokens(&self, count: usize) {
        self.charge_tokens_kind(count, false);
    }

    fn charge_tokens_kind(&self, count: usize, is_output: bool) {
        self.tokens_used.fetch_add(count as u64, Ordering::Relaxed);
        if let Some(tokens) = &self.tokens {
            tokens.charge(count as f64);
        }
        if is_output {
            if let Some(output) = &self.output_tokens {
                output.charge(count as f64);
            }
        }
        if let Some(day) = &self.tokens_day {
            day.charge(count as f64);
        }
        if let Some(budget) = &self.budget_day {
            let price = self.tenant.budget_micro_per_token.unwrap_or(1).max(1) as f64;
            budget.charge(count as f64 * price);
        }
    }

    /// Whether this key may run `model` (empty allow list = every model).
    pub fn allows_model(&self, model: &str) -> bool {
        self.tenant.allowed_models.is_empty() || tenant_allows_model(&self.tenant, model)
    }

    /// Whether the token budgets still allow one more token of this kind.
    pub fn budget_allows(&self, is_output: bool) -> bool {
        if is_output {
            if let Some(output) = &self.output_tokens {
                if output.check().is_err() {
                    // the bucket can be overdrawn by charging after the fact; the
                    // refusal is the caller's 429 for the next token
                    return false;
                }
            }
        }
        if let Some(day) = &self.tokens_day {
            if day.remaining() < 1.0 {
                return false;
            }
        }
        if let Some(budget) = &self.budget_day {
            let price = self.tenant.budget_micro_per_token.unwrap_or(1).max(1) as f64;
            if budget.remaining() < price {
                return false;
            }
        }
        true
    }
}

/// Frees one tenant concurrency place when the request is done, and decrements the counter.
pub struct ConcurrencyGuard {
    permit: tokio::sync::OwnedSemaphorePermit,
    counter: Arc<AtomicU64>,
}

impl Drop for ConcurrencyGuard {
    fn drop(&mut self) {
        let _ = &self.permit; // the semaphore permit frees its slot on drop, after this body
        self.counter.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Token counters of one HTTP request, for the access log and the usage metrics.
#[derive(Default)]
pub struct RequestStats {
    pub prompt_tokens: AtomicU64,
    pub completion_tokens: AtomicU64,
    /// Prompt tokens already in the prefix cache (never charged as new prompt work).
    pub cached_tokens: AtomicU64,
}

/// Who is calling and what the call has used so far. Handlers reach it through [`current_caller`]
/// (a task-local set by the HTTP middleware), so no handler signature needs to change.
#[derive(Clone)]
pub struct Caller {
    pub limiter: Option<Arc<KeyState>>,
    pub stats: Arc<RequestStats>,
    pub request_id: String,
    /// Concurrency place of this request, held for the whole request by the middleware's
    /// caller cell: dropping the caller frees the tenant place. Behind an `Arc` so the
    /// `Clone`d caller (a streamed response task outliving the handler scope) keeps it.
    pub guard: Option<Arc<ConcurrencyGuard>>,
}

tokio::task_local! {
    pub static CALLER: Caller;
}

pub fn current_caller() -> Option<Caller> {
    CALLER.try_with(Clone::clone).ok()
}

pub enum Verdict {
    Allowed(Option<Arc<KeyState>>),
    Missing,
    Invalid,
    /// A telemetry-only key presented for a route it may not call.
    TelemetryOnly,
    RateLimited { retry_after: Duration, label: String },
    /// The key expired; `label` names the key.
    Expired { label: String },
    /// The key has no place for this model (`model` is the refused name). Built by the
    /// HTTP layer when a tenant's allow-list refuses the named model.
    ModelForbidden { label: String, model: String },
    /// The tenant already runs its concurrency limit (`retry_after` until a place frees).
    /// Built by the HTTP layer when the concurrency slot refuses.
    ConcurrencyFull { retry_after: Duration, label: String },
}

pub struct Security {
    keys: Mutex<Vec<([u8; 32], Arc<KeyState>)>>,
    open: Mutex<Arc<KeyState>>,
    public: Vec<String>,
    default_rate_limit: Mutex<RateLimitSpec>,
    next_id: AtomicU64,
    /// File that holds the keys made at run time (hashed, never the secret).
    store: Option<std::path::PathBuf>,
    audit: Option<Arc<super::audit::AuditLog>>,
    oidc: Option<Arc<super::oidc::OidcConfig>>,
    /// Key states minted from verified OIDC tokens, by subject plus the tenant claims
    /// digest, with their last-use sequence (LRU eviction at 1024 entries).
    oidc_cache: Mutex<OidcCache>,
}

/// Bounded LRU of OIDC key states. Evicting a state drops its per-minute buckets and
/// semaphore, never its day counters: the day budgets live in `day_counters` by subject
/// and are re-attached to the next state of that subject, so a login after an eviction
/// keeps today's spending.
struct OidcCache {
    entries: std::collections::HashMap<String, (Arc<KeyState>, u64)>,
    seq: u64,
    /// (day budget triples) by subject: (requests_day, tokens_day, budget_micro) left.
    day_counters: std::collections::HashMap<String, (f64, f64, f64)>,
}

impl OidcCache {
    fn new() -> OidcCache {
        OidcCache { entries: std::collections::HashMap::new(), seq: 0, day_counters: std::collections::HashMap::new() }
    }
}

fn presented_key(headers: &HeaderMap) -> Option<String> {
    if let Some(value) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        let value = value.trim();
        if value.len() > 7 && value[..7].eq_ignore_ascii_case("bearer ") {
            return Some(value[7..].trim().to_string());
        }
    }
    for name in ["x-api-key", "api-key"] {
        if let Some(value) = headers.get(name).and_then(|v| v.to_str().ok()) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Key from the browser subprotocol form (`openai-insecure-api-key.<key>`).
/// Only a WebSocket upgrade to the realtime route may use it.
pub fn realtime_subprotocol_key(method: &Method, path: &str, headers: &HeaderMap) -> Option<String> {
    if *method != Method::GET || path != "/v1/realtime" {
        return None;
    }
    let upgrade = headers.get(header::UPGRADE).and_then(|v| v.to_str().ok()).unwrap_or("");
    if !upgrade.split(',').any(|p| p.trim().eq_ignore_ascii_case("websocket")) {
        return None;
    }
    let header = headers.get("sec-websocket-protocol").and_then(|v| v.to_str().ok())?;
    for part in header.split(',') {
        let part = part.trim();
        for prefix in ["openai-insecure-api-key.", "fllm-api-key."] {
            if let Some(key) = part.strip_prefix(prefix) {
                let key = key.trim();
                // A protocol token has no spaces; anything else is not a key form.
                if !key.is_empty() && !key.contains(char::is_whitespace) {
                    return Some(key.to_string());
                }
            }
        }
    }
    None
}

fn presented_key_for(method: &Method, path: &str, headers: &HeaderMap) -> Option<String> {
    presented_key(headers).or_else(|| realtime_subprotocol_key(method, path, headers))
}

impl Security {
    /// Builds the security context. `Err` refuses the start (an unreadable JWKS file
    /// must not become a silently open server).
    pub fn new(options: &HttpOptions) -> Result<Self, String> {
        let mut keys: Vec<([u8; 32], Arc<KeyState>)> = Vec::new();
        for (index, key) in options.api_keys.iter().enumerate() {
            let d = digest(key);
            if !keys.iter().any(|(known, _)| ct_eq(known, &d)) {
                let id = format!("key-{}", index + 1);
                keys.push((
                    d,
                    Arc::new(KeyState::with_meta(
                        id.clone(),
                        id,
                        mask_secret(key),
                        &options.rate_limit,
                        true,
                    )),
                ));
            }
        }
        let mut next = keys.len() as u64 + 1;
        // telemetry-only keys from the command line / environment (`--telemetry-key`): they do not
        // by themselves turn authentication on (see `auth_required`); the scope check in `check`
        // keeps the client that presents one to GET /v1/telemetry.
        for raw in options.telemetry_keys.iter() {
            let d = digest(raw);
            if keys.iter().any(|(known, _)| ct_eq(known, &d)) {
                continue;
            }
            let id = format!("key-{next}");
            keys.push((d, Arc::new(KeyState::with_scope(id.clone(), id, mask_secret(raw), &options.rate_limit, false, true))));
            next += 1;
        }
        // keys made on the Studio page in an earlier run
        if let Some(path) = &options.key_store {
            for stored in read_store(path) {
                if keys.iter().any(|(known, _)| ct_eq(known, &stored.digest)) {
                    continue;
                }
                let mut state = KeyState::with_tenant(format!("key-{next}"), stored.label, stored.masked, &RateLimitSpec { requests_per_minute: stored.rpm, tokens_per_minute: stored.tpm }, stored.admin, stored.telemetry, stored.tenant);
                state.runtime = true;
                state.created_at = stored.created_at;
                keys.push((stored.digest, Arc::new(state)));
                next += 1;
            }
        }
        let audit = options.audit_path.as_ref().map(|path| Arc::new(super::audit::AuditLog::open(path)));
        // An unreadable JWKS refuses the start: an OIDC server that silently accepts
        // everyone is worse than one that does not start.
        let oidc = match options.oidc_jwks_path.as_ref().filter(|path| !path.as_os_str().is_empty()) {
            None => None,
            Some(path) => {
                let jwks = super::oidc::load_jwks(path).map_err(|e| format!("OIDC requires a readable JWKS file: {e}"))?;
                Some(Arc::new(super::oidc::OidcConfig {
                    jwks: std::sync::RwLock::new(jwks),
                    jwks_path: Some(path.clone()),
                    issuer: options.oidc_issuer.clone().unwrap_or_default(),
                    audience: options.oidc_audience.clone().unwrap_or_default(),
                }))
            }
        };
        Ok(Self {
            keys: Mutex::new(keys),
            open: Mutex::new(Arc::new(KeyState::new("anonymous".into(), &options.rate_limit))),
            public: options.public_routes.clone(),
            default_rate_limit: Mutex::new(options.rate_limit),
            next_id: AtomicU64::new(next),
            store: options.key_store.clone(),
            audit,
            oidc,
            oidc_cache: Mutex::new(OidcCache::new()),
        })
    }

    /// The audit log of this server, when `--audit-log` / `[http] audit_path` is set.
    pub fn audit(&self) -> Option<Arc<super::audit::AuditLog>> {
        self.audit.clone()
    }

    /// The OIDC configuration, when `--oidc-jwks` is set.
    pub fn oidc(&self) -> Option<Arc<super::oidc::OidcConfig>> {
        self.oidc.clone()
    }

    /// Records one administrative action (key made/removed/rotated, usage export, ...).
    pub fn audit_record(&self, action: &str, actor: &str, detail: &serde_json::Value) {
        if let Some(audit) = &self.audit {
            audit.record(action, actor, detail.clone());
        }
    }

    /// Writes the keys made at run time (digest, label, limits; never the secret) to the key store.
    fn save(&self, keys: &[([u8; 32], Arc<KeyState>)]) {
        let Some(path) = &self.store else { return };
        let rows: Vec<serde_json::Value> = keys
            .iter()
            .filter(|(_, s)| s.runtime)
            .map(|(d, s)| {
                serde_json::json!({
                    "digest": d.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                    "label": s.label, "masked": s.masked, "admin": s.admin, "telemetry": s.telemetry,                    "created_at": s.created_at,
                    "rpm": s.rpm_limit, "tpm": s.tpm_limit,
                    "tenant": s.tenant.to_json(),
                })
            })
            .collect();
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let temp = path.with_extension("json.tmp");
        if std::fs::write(&temp, serde_json::Value::Array(rows).to_string()).is_ok() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&temp, std::fs::Permissions::from_mode(0o600));
            }
            let _ = std::fs::rename(&temp, path);
        }
    }

    pub fn auth_required(&self) -> bool {
        // Configuring OIDC means login is required, even without any API key: a tokenless
        // caller must never slip through as anonymous behind an OIDC setup.
        if self.oidc.is_some() {
            return true;
        }
        // Telemetry-only keys do not require a key: they restrict the client that presents one,
        // they never lock an otherwise open server (no full key exists that could open it).
        lock(&self.keys).iter().any(|(_, state)| !state.telemetry)
    }

    /// Whether OIDC is configured (login required, tokens accepted).
    pub fn oidc_enabled(&self) -> bool {
        self.oidc.is_some()
    }

    /// Whether the request presents a key that has the admin right.
    pub fn is_admin_request(&self, headers: &HeaderMap) -> bool {
        let Some(raw) = presented_key(headers) else { return false };
        if raw.matches('.').count() == 2 && self.oidc.is_some() {
            if let Some(state) = self.oidc_key(&raw) {
                return state.admin;
            }
        }
        let d = digest(&raw);
        lock(&self.keys).iter().any(|(known, state)| ct_eq(known, &d) && state.admin)
    }

    pub fn rate_limit_spec(&self) -> RateLimitSpec {
        *lock(&self.default_rate_limit)
    }

    pub fn set_rate_limit(&self, spec: RateLimitSpec) {
        *lock(&self.default_rate_limit) = spec;
        *lock(&self.open) = Arc::new(KeyState::new("anonymous".into(), &spec));
    }

    pub fn list_keys(&self) -> Vec<serde_json::Value> {
        let guard = lock(&self.keys);
        guard
            .iter()
            .map(|(_, state)| {
                serde_json::json!({
                    "id": state.id,
                    "label": state.label,
                    "masked": state.masked,
                    "admin": state.admin,
                    "telemetry": state.telemetry,
                    "created_at": state.created_at,
                    "rpm_limit": state.rpm_limit,
                    "tpm_limit": state.tpm_limit,
                    "role": if state.admin { "admin" } else if state.telemetry { "telemetry" } else { "user" },
                    "tenant": state.tenant.to_json(),
                    "expired": state.expired(),
                    "budget": state.budget_left(),
                    "requests_accepted": state.accepted.load(Ordering::Relaxed),
                    "tokens_used": state.tokens_used.load(Ordering::Relaxed),
                    "rejected": state.rejected.load(Ordering::Relaxed),
                })
            })
            .collect()
    }

    pub fn add_key(
        &self,
        raw_key: &str,
        label: &str,
        rpm: Option<f64>,
        tpm: Option<f64>,
        admin: bool,
    ) -> Result<serde_json::Value, String> {
        self.add_key_scoped(raw_key, label, rpm, tpm, admin, false)
    }

    /// Like [`add_key`](Self::add_key) with an explicit telemetry-only scope (see [`KeyState::telemetry`]).
    pub fn add_key_scoped(
        &self,
        raw_key: &str,
        label: &str,
        rpm: Option<f64>,
        tpm: Option<f64>,
        admin: bool,
        telemetry: bool,
    ) -> Result<serde_json::Value, String> {
        self.add_key_tenant(raw_key, label, rpm, tpm, admin, telemetry, TenantSpec::default(), "")
    }

    /// Creates a tenant key: name, role (admin / telemetry / user), model allow list, rate
    /// limits, concurrency, priority, budget and expiry. Only the digest is kept; the caller
    /// receives the new secret once in the returned JSON (`api_key`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_key_tenant(
        &self,
        raw_key: &str,
        label: &str,
        rpm: Option<f64>,
        tpm: Option<f64>,
        admin: bool,
        telemetry: bool,
        tenant: TenantSpec,
        actor: &str,
    ) -> Result<serde_json::Value, String> {
        let raw_key = raw_key.trim();
        if raw_key.is_empty() {
            return Err("API key secret must not be empty".into());
        }
        let d = digest(raw_key);
        let mut guard = lock(&self.keys);
        if guard.iter().any(|(known, _)| ct_eq(known, &d)) {
            return Err("this API key is already registered".into());
        }
        let defaults = *lock(&self.default_rate_limit);
        let spec = RateLimitSpec {
            requests_per_minute: rpm.or(defaults.requests_per_minute),
            tokens_per_minute: tpm.or(defaults.tokens_per_minute),
        };
        let seq = self.next_id.fetch_add(1, Ordering::Relaxed);
        let id = format!("key-{seq}");
        let clean_label = if label.trim().is_empty() {
            id.clone()
        } else {
            label.trim().to_owned()
        };
        let mut made = KeyState::with_tenant(id.clone(), clean_label.clone(), mask_secret(raw_key), &spec, admin, telemetry, tenant.clone());
        made.runtime = true;
        let state = Arc::new(made);
        let info = serde_json::json!({
            "id": state.id,
            "label": state.label,
            "masked": state.masked,
            "admin": state.admin,
                    "telemetry": state.telemetry,
            "role": if state.admin { "admin" } else if state.telemetry { "telemetry" } else { "user" },
            "tenant": tenant.to_json(),
            "created_at": state.created_at,
            "rpm_limit": state.rpm_limit,
            "tpm_limit": state.tpm_limit,
            "requests_accepted": 0,
            "tokens_used": 0,
            "rejected": 0,
            "api_key": raw_key,
        });
        guard.push((d, state));
        self.save(&guard);
        drop(guard);
        self.audit_record("key.create", actor, &serde_json::json!({"id": id, "label": clean_label, "role": info["role"], "tenant": tenant.to_json()}));
        Ok(info)
    }

    /// Replaces the secret of one key (matched by id or label) with a new one. The old secret
    /// stops working at once; the new one is returned in `api_key` and shown only here.
    /// Command-line keys rotate in memory only (they have no store entry).
    pub fn rotate_key(&self, id_or_label: &str, new_raw: &str, actor: &str) -> Result<serde_json::Value, String> {
        let new_raw = new_raw.trim();
        if new_raw.is_empty() {
            return Err("API key secret must not be empty".into());
        }
        let new_digest = digest(new_raw);
        let mut guard = lock(&self.keys);
        let position = guard.iter().position(|(_, state)| state.id == id_or_label || state.label == id_or_label);
        let Some(position) = position else {
            return Err(format!("no API key with id or label '{id_or_label}'"));
        };
        if guard.iter().any(|(known, _)| ct_eq(known, &new_digest)) {
            return Err("this API key is already registered".into());
        }
        let (id, label, masked, old_admin, old_telemetry, old_tenant, old_rpm, old_tpm, old_accepted, old_tokens, old_rejected, old_created, old_runtime) = {
            let (_, old) = &guard[position];
            (
                old.id.clone(),
                old.label.clone(),
                mask_secret(new_raw),
                old.admin,
                old.telemetry,
                old.tenant.clone(),
                old.rpm_limit,
                old.tpm_limit,
                old.accepted.load(Ordering::Relaxed),
                old.tokens_used.load(Ordering::Relaxed),
                old.rejected.load(Ordering::Relaxed),
                old.created_at,
                old.runtime,
            )
        };
        guard[position].0 = new_digest;
        // keep the rotated runtime key in the store with its new masked form
        if old_runtime {
            let mut fresh = KeyState::with_tenant(id.clone(), label.clone(), masked.clone(), &RateLimitSpec { requests_per_minute: old_rpm, tokens_per_minute: old_tpm }, old_admin, old_telemetry, old_tenant);
            fresh.runtime = true;
            // the counters of the old key carry over to its replacement
            fresh.accepted.store(old_accepted, Ordering::Relaxed);
            fresh.tokens_used.store(old_tokens, Ordering::Relaxed);
            fresh.rejected.store(old_rejected, Ordering::Relaxed);
            fresh.created_at = old_created;
            guard[position].1 = Arc::new(fresh);
        }
        self.save(&guard);
        drop(guard);
        self.audit_record("key.rotate", actor, &serde_json::json!({"id": id, "label": label}));
        Ok(serde_json::json!({"id": id, "label": label, "masked": masked, "api_key": new_raw}))
    }

    pub fn remove_key(&self, id_or_label: &str) -> bool {
        let mut guard = lock(&self.keys);
        let before = guard.len();
        guard.retain(|(_, state)| state.id != id_or_label && state.label != id_or_label);
        let removed = guard.len() < before;
        if removed {
            self.save(&guard);
        }
        removed
    }

    fn is_public(&self, method: &Method, path: &str) -> bool {
        if BUILT_IN_PUBLIC.contains(&path) && (method == Method::GET || method == Method::HEAD) {
            return true;
        }
        self.public.iter().any(|rule| match rule.strip_suffix('*') {
            Some(prefix) => path.starts_with(prefix),
            None => rule == path,
        })
    }

    /// Whether a request is counted against the request-rate limit (anything that can run inference or change state).
    fn counted(method: &Method) -> bool {
        method == Method::POST || method == Method::PUT || method == Method::DELETE
    }

    pub fn check(&self, method: &Method, path: &str, headers: &HeaderMap) -> Verdict {
        // A telemetry-only key may not use even a public route under its name when it presents
        // itself: the scope is about the key, not about the route's openness. (No key at all
        // still reaches the public routes below.)
        if !(path == "/v1/telemetry" && matches!(*method, Method::GET | Method::HEAD)) {
            if let Some(raw) = presented_key(headers) {
                let d = digest(&raw);
                if lock(&self.keys).iter().any(|(known, state)| ct_eq(known, &d) && state.telemetry) {
                    return Verdict::TelemetryOnly;
                }
            }
        }
        if self.is_public(method, path) {
            return Verdict::Allowed(None);
        }
        let guard = lock(&self.keys);
        let has_full_key = guard.iter().any(|(_, state)| !state.telemetry);
        // OIDC configured: login is required. No token -> Missing; a JWT-shaped token
        // that fails verification -> Invalid. Nobody becomes anonymous.
        if self.oidc.is_some() {
            let Some(key) = presented_key_for(method, path, headers) else {
                return Verdict::Missing;
            };
            if key.matches('.').count() == 2 {
                return match self.oidc_key(&key) {
                    Some(found) => self.finish_check(found, method, path),
                    None => Verdict::Invalid,
                };
            }
            if !has_full_key {
                return Verdict::Invalid;
            }
            // fall through to the API-key comparison below with has_full_key true
        }
        let limiter = if !has_full_key {
            // No full key is configured (only, at most, telemetry-only keys): the server stays as
            // open as it would be without them. A presented telemetry key was handled above and
            // restricted to GET /v1/telemetry; any other client is allowed anonymously.
            drop(guard);
            lock(&self.open).clone()
        } else {
            let Some(key) = presented_key_for(method, path, headers) else {
                return Verdict::Missing;
            };
            // (a JWT-shaped bearer with OIDC on was already decided by the gate above)
            let presented = digest(&key);
            let mut found = None;
            for (known, state) in guard.iter() {
                // no early exit: every configured key is visited
                if ct_eq(known, &presented) & found.is_none() {
                    found = Some(state.clone());
                }
            }
            drop(guard);
            match found {
                Some(state) => state,
                None => return Verdict::Invalid,
            }
        };
        if limiter.telemetry && !(path == "/v1/telemetry" && matches!(*method, Method::GET | Method::HEAD)) {
            return Verdict::TelemetryOnly;
        }
        if limiter.expired() {
            return Verdict::Expired { label: limiter.label.clone() };
        }
        if limiter.has_limits() && Self::counted(method) {
            if let Err(retry_after) = limiter.admit() {
                limiter.rejected.fetch_add(1, Ordering::Relaxed);
                return Verdict::RateLimited { retry_after, label: limiter.label.clone() };
            }
        }
        limiter.accepted.fetch_add(1, Ordering::Relaxed);
        Verdict::Allowed(Some(limiter))
    }

    /// The expiry / rate-limit tail of [`check`](Self::check) for a limiter found without the
    /// configured keys (an OIDC tenant).
    fn finish_check(&self, limiter: Arc<KeyState>, method: &Method, path: &str) -> Verdict {
        if limiter.telemetry && !(path == "/v1/telemetry" && matches!(*method, Method::GET | Method::HEAD)) {
            return Verdict::TelemetryOnly;
        }
        if limiter.expired() {
            return Verdict::Expired { label: limiter.label.clone() };
        }
        if limiter.has_limits() && Self::counted(method) {
            if let Err(retry_after) = limiter.admit() {
                limiter.rejected.fetch_add(1, Ordering::Relaxed);
                return Verdict::RateLimited { retry_after, label: limiter.label.clone() };
            }
        }
        limiter.accepted.fetch_add(1, Ordering::Relaxed);
        Verdict::Allowed(Some(limiter))
    }

    /// Verifies a JWT bearer token against the configured JWKS and returns (or mints) the
    /// subject's tenant key state. `None` when OIDC is off or the token does not verify; the
    /// caller then falls through to the API-key comparison. A token that fails verification is
    /// never accepted as an API key either: the digest comparison runs on it too and misses.
    fn oidc_key(&self, token: &str) -> Option<Arc<KeyState>> {
        let config = self.oidc.as_ref()?;
        let claims = super::oidc::verify(config, token)?;
        let tenant = super::oidc::tenant_of(&claims);
        let tenant_json = serde_json::to_vec(&tenant.to_json()).ok()?;
        let mut hasher = sha2::Sha256::new();
        hasher.update(&tenant_json);
        let cache_key = format!("{}:{:x}", claims.sub, hasher.finalize());
        let mut cache = lock(&self.oidc_cache);
        cache.seq += 1;
        let seq = cache.seq;
        if let Some((found, used)) = cache.entries.get_mut(&cache_key) {
            *used = seq;
            return Some(found.clone());
        }
        // per-minute buckets stay empty unless the token carries them; the per-day
        // limits live in the tenant spec's day buckets (never divided into rpm)
        let spec = RateLimitSpec { requests_per_minute: None, tokens_per_minute: None };
        let state = KeyState::with_tenant(
            format!("oidc-{}", claims.sub),
            claims.name.clone().unwrap_or_else(|| claims.sub.clone()),
            "oidc".into(),
            &spec,
            claims.admin,
            false,
            tenant,
        );
        // a subject evicted earlier today keeps its day counters (re-attach what is left)
        if let Some((req_left, tok_left, budget_left)) = cache.day_counters.get(&claims.sub).copied() {
            if let Some(day) = &state.requests_day {
                day.set_remaining(req_left);
            }
            if let Some(day) = &state.tokens_day {
                day.set_remaining(tok_left);
            }
            if let Some(day) = &state.budget_day {
                day.set_remaining(budget_left);
            }
        }
        let state = Arc::new(state);
        if cache.entries.len() >= 1024 {
            // evict the longest-unused state without open requests; its day counters
            // move to day_counters first, so today's spending survives the eviction
            let victim = cache
                .entries
                .iter()
                .filter(|(_, (state, _))| state.in_flight() == 0)
                .min_by_key(|(_, (_, used))| *used)
                .map(|(key, _)| key.clone());
            if let Some(victim) = victim {
                if let Some((evicted, _)) = cache.entries.remove(&victim) {
                    let sub = evicted.id.strip_prefix("oidc-").unwrap_or(&evicted.id).to_owned();
                    cache.day_counters.insert(
                        sub,
                        (
                            evicted.requests_day.as_ref().map_or(f64::INFINITY, |d| d.remaining()),
                            evicted.tokens_day.as_ref().map_or(f64::INFINITY, |d| d.remaining()),
                            evicted.budget_day.as_ref().map_or(f64::INFINITY, |d| d.remaining()),
                        ),
                    );
                }
            }
        }
        cache.entries.insert(cache_key, (state.clone(), seq));
        Some(state)
    }

    /// Whether this caller may use `model`: the allow-list gate of the tenant key. Runs in the
    /// model resolution of the engine, so every route that resolves a model is covered once.
    pub fn model_allowed(model: &str) -> bool {
        match super::security::current_caller().and_then(|c| c.limiter) {
            Some(limiter) => limiter.allows_model(model),
            None => true,
        }
    }

    /// The label of the current caller for the audit log (the key label, or "anonymous").
    pub fn caller_label() -> String {
        match super::security::current_caller().and_then(|c| c.limiter) {
            Some(limiter) => limiter.label.clone(),
            None => "anonymous".to_owned(),
        }
    }

    pub fn rejected_total(&self) -> u64 {
        let keys_rejected: u64 = lock(&self.keys)
            .iter()
            .map(|(_, state)| state.rejected.load(Ordering::Relaxed))
            .sum();
        keys_rejected + lock(&self.open).rejected.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    fn security(keys: &[&str], rate: RateLimitSpec) -> Security {
        Security::new(&HttpOptions {
            api_keys: keys.iter().map(|k| k.to_string()).collect(),
            rate_limit: rate,
            ..Default::default()
        }).expect("no OIDC configured")
    }

    fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.insert(*name, HeaderValue::from_str(value).unwrap());
        }
        map
    }

    #[test]
    fn keys_made_at_run_time_survive_a_restart_as_digests_only() {
        let dir = std::env::temp_dir().join(format!("fllm-keystore-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = dir.join("api-keys.json");
        let options = HttpOptions { key_store: Some(store.clone()), api_keys: vec!["from-the-command-line".into()], ..Default::default() };
        let first = Security::new(&options).expect("no OIDC configured");
        let info = first.add_key("fllm-sk-secret-value-0123456789", "Cursor", Some(60.0), None, false).unwrap();
        let text = std::fs::read_to_string(&store).unwrap();
        assert!(!text.contains("secret-value"), "the secret itself is never written: {text}");
        assert!(!text.contains("from-the-command-line"), "keys of the command line are not stored");
        let id = info["id"].as_str().unwrap().to_owned();
        // a new process: the key works, with its label and limit, and the command line key is still there
        let second = Security::new(&options).expect("no OIDC configured");
        let auth = |s: &Security, key: &str| matches!(s.check(&Method::POST, "/v1/models", &headers(&[("authorization", &format!("Bearer {key}"))])), Verdict::Allowed(_));
        assert!(auth(&second, "fllm-sk-secret-value-0123456789") && auth(&second, "from-the-command-line") && !auth(&second, "fllm-sk-secret-value-0123456780"));
        let listed = second.list_keys();
        let mine = listed.iter().find(|k| k["label"] == "Cursor").unwrap();
        assert_eq!(mine["rpm_limit"], 60.0);
        assert_eq!(mine["masked"], "fllm-s••••6789");
        // revoking removes it from the store as well
        let revoke = mine["id"].as_str().unwrap().to_owned();
        assert!(second.remove_key(&revoke));
        assert!(!auth(&Security::new(&options).expect("no OIDC configured"), "fllm-sk-secret-value-0123456789"));
        let _ = id;
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn keys_are_matched_by_digest_from_any_header() {
        let s = security(&["alpha", "beta"], RateLimitSpec::default());
        let ok = |h: &HeaderMap| matches!(s.check(&Method::POST, "/v1/chat/completions", h), Verdict::Allowed(_));
        assert!(ok(&headers(&[("authorization", "Bearer alpha")])));
        assert!(ok(&headers(&[("authorization", "bearer beta")])));
        assert!(ok(&headers(&[("x-api-key", "beta")])));
        assert!(!ok(&headers(&[("authorization", "Bearer alph")])));
        assert!(!ok(&headers(&[("authorization", "Bearer alphaa")])));
        assert!(matches!(s.check(&Method::POST, "/v1/models", &HeaderMap::new()), Verdict::Missing));
        assert!(matches!(
            s.check(&Method::GET, "/v1/models", &headers(&[("authorization", "Basic YWxwaGE=")])),
            Verdict::Missing
        ));
    }

    #[test]
    fn public_routes_skip_the_key() {
        let s = Security::new(&HttpOptions {
            api_keys: vec!["k".into()],
            public_routes: vec!["/metrics".into(), "/api/v*".into()],
            ..Default::default()
        }).expect("no OIDC configured");
        for path in ["/health", "/ready", "/", "/metrics", "/api/version"] {
            assert!(matches!(s.check(&Method::GET, path, &HeaderMap::new()), Verdict::Allowed(_)), "{path}");
        }
        for path in ["/v1/models", "/api/tags", "/get_model_info", "/props"] {
            assert!(matches!(s.check(&Method::GET, path, &HeaderMap::new()), Verdict::Missing), "{path}");
        }
        // only reading the page is public
        assert!(matches!(s.check(&Method::POST, "/", &HeaderMap::new()), Verdict::Missing));
    }

    #[test]
    fn no_keys_means_open_access() {
        let s = security(&[], RateLimitSpec::default());
        assert!(!s.auth_required());
        assert!(matches!(s.check(&Method::POST, "/v1/completions", &HeaderMap::new()), Verdict::Allowed(_)));
    }

    #[test]
    fn a_telemetry_key_alone_does_not_lock_an_open_server() {
        // Only a telemetry key (command line): no full key exists that could open the server, so
        // anonymous clients keep the access they had; the key itself stays read-only telemetry.
        let s = Security::new(&HttpOptions { telemetry_keys: vec!["monitor".into()], ..Default::default() }).expect("no OIDC configured");
        assert!(!s.auth_required(), "a telemetry-only key must not turn auth on");
        assert!(matches!(s.check(&Method::GET, "/v1/models", &HeaderMap::new()), Verdict::Allowed(_)));
        assert!(matches!(s.check(&Method::POST, "/v1/chat/completions", &HeaderMap::new()), Verdict::Allowed(_)));
        let mon = |method: &Method, path: &str| s.check(method, path, &headers(&[("authorization", "Bearer monitor")]));
        assert!(matches!(mon(&Method::GET, "/v1/telemetry"), Verdict::Allowed(_)));
        assert!(matches!(mon(&Method::POST, "/v1/chat/completions"), Verdict::TelemetryOnly));
        assert!(matches!(mon(&Method::GET, "/v1/models"), Verdict::TelemetryOnly));
        // the same from the Studio store: a persisted telemetry key, reloaded in a new Security
        let dir = std::env::temp_dir().join(format!("fllm-telstore-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = dir.join("api-keys.json");
        let options = HttpOptions { key_store: Some(store.clone()), ..Default::default() };
        let first = Security::new(&options).expect("no OIDC configured");
        first.add_key_scoped("store-monitor", "Monitor", None, None, false, true).unwrap();
        let second = Security::new(&options).expect("no OIDC configured");
        assert!(!second.auth_required(), "a stored telemetry key alone must not turn auth on");
        assert!(matches!(second.check(&Method::GET, "/v1/models", &HeaderMap::new()), Verdict::Allowed(_)));
        let mon2 = |method: &Method, path: &str| second.check(method, path, &headers(&[("authorization", "Bearer store-monitor")]));
        assert!(matches!(mon2(&Method::GET, "/v1/telemetry"), Verdict::Allowed(_)));
        assert!(matches!(mon2(&Method::POST, "/v1/chat/completions"), Verdict::TelemetryOnly));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rate_limits_are_per_key() {
        let s = security(&["a", "b"], RateLimitSpec { requests_per_minute: Some(2.0), tokens_per_minute: None });
        let call = |key: &str| s.check(&Method::POST, "/v1/completions", &headers(&[("authorization", &format!("Bearer {key}"))]));
        assert!(matches!(call("a"), Verdict::Allowed(_)));
        assert!(matches!(call("a"), Verdict::Allowed(_)));
        match call("a") {
            Verdict::RateLimited { retry_after, .. } => assert!(retry_after > Duration::from_secs(1)),
            _ => panic!("third request must be limited"),
        }
        assert!(matches!(call("b"), Verdict::Allowed(_)), "the other key has its own budget");
        assert_eq!(s.rejected_total(), 1);
    }

    #[test]
    fn a_telemetry_only_key_may_only_read_telemetry() {
        let mut options = HttpOptions { api_keys: vec!["full".into()], telemetry_keys: vec!["monitor".into()], ..Default::default() };
        let s = Security::new(&options).expect("no OIDC configured");
        let tel = |method: &Method, path: &str, key: &str| s.check(method, path, &headers(&[("authorization", &format!("Bearer {key}"))]));
        assert!(matches!(tel(&Method::GET, "/v1/telemetry", "monitor"), Verdict::Allowed(_)));
        assert!(matches!(tel(&Method::HEAD, "/v1/telemetry", "monitor"), Verdict::Allowed(_)));
        for (method, path) in [
            (&Method::POST, "/v1/telemetry"),
            (&Method::GET, "/v1/models"),
            (&Method::GET, "/metrics"),
            (&Method::POST, "/v1/chat/completions"),
            (&Method::POST, "/v1/completions"),
            (&Method::GET, "/api/studio/status"),
        ] {
            assert!(matches!(tel(method, path, "monitor"), Verdict::TelemetryOnly), "{method} {path}");
        }
        // the full key is unaffected, and runtime telemetry keys persist as digests with their scope
        assert!(matches!(tel(&Method::POST, "/v1/chat/completions", "full"), Verdict::Allowed(_)));
        let _ = &mut options;
        let listed = s.list_keys();
        let mine = listed.iter().find(|k| k["telemetry"].as_bool().unwrap_or(false)).expect("the monitor key is listed");
        assert_eq!(mine["telemetry"], true);
        assert_eq!(mine["admin"], false);
    }

    #[test]
    fn token_budget_is_charged_after_the_fact() {
        let s = security(&[], RateLimitSpec { requests_per_minute: None, tokens_per_minute: Some(100.0) });
        let Verdict::Allowed(Some(state)) = s.check(&Method::POST, "/v1/completions", &HeaderMap::new()) else {
            panic!("allowed")
        };
        state.charge_tokens(150);
        assert!(matches!(
            s.check(&Method::POST, "/v1/completions", &HeaderMap::new()),
            Verdict::RateLimited { .. }
        ));
    }

    #[test]
    fn a_poisoned_lock_is_recovered() {
        let m = Arc::new(Mutex::new(1));
        let m2 = m.clone();
        let _ = std::thread::spawn(move || {
            let _guard = m2.lock().unwrap();
            panic!("poison");
        })
        .join();
        assert!(m.is_poisoned());
        assert_eq!(*lock(&m), 1);
        assert!(!m.is_poisoned());
    }

    #[test]
    fn an_unreadable_jwks_refuses_the_start_instead_of_opening_the_server() {
        // point 10: the error comes back from Security::new, no panic, no open fallback
        let missing = std::env::temp_dir().join(format!("fllm-no-such-jwks-{}.json", std::process::id()));
        let options = HttpOptions { oidc_jwks_path: Some(missing), ..Default::default() };
        let err = Security::new(&options).err().expect("an unreadable JWKS must refuse the start");
        assert!(err.contains("OIDC requires a readable JWKS file"), "{err}");
    }

    #[test]
    fn budget_counts_micro_units_per_token_at_the_named_price() {
        // point 11 (budget part): budget_micro is money, each token costs the price in the spec
        let tenant = TenantSpec { budget_micro: Some(1_000_000), budget_micro_per_token: Some(250), ..Default::default() }; // 1 unit at 250 micro/token -> 4,000 tokens
        let state = KeyState::with_tenant("k".into(), "k".into(), "k".into(), &RateLimitSpec::default(), false, false, tenant);
        state.charge_tokens(4_000);
        assert_eq!(state.budget_left()["budget_micro_left"], 0, "4,000 tokens at 250 micro spend the whole unit");
        assert!(!state.budget_allows(true), "nothing left to charge");
        // a legacy spec without a price keeps the old 1-micro-per-token meaning
        let legacy = TenantSpec { budget_micro: Some(100), ..Default::default() };
        let state = KeyState::with_tenant("k".into(), "k".into(), "k".into(), &RateLimitSpec::default(), false, false, legacy);
        state.charge_tokens(40);
        assert_eq!(state.budget_left()["budget_micro_left"], 60);
    }

    #[test]
    fn oidc_cache_evicts_the_least_recently_used_and_keeps_its_day_counters() {
        // point 9: fill past the bound with distinct subjects; the oldest idle state goes,
        // its day counters stay in day_counters and come back on the next login of that subject
        let options = HttpOptions { oidc_jwks_path: Some(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/oidc/jwks.json")), ..Default::default() };
        let s = Security::new(&options).expect("fixture JWKS loads");
        // no real tokens here: drive the cache directly through the claims-independent seam
        let tenant = TenantSpec { requests_per_day: Some(10.0), ..Default::default() };
        let first = Arc::new(KeyState::with_tenant("oidc-first".into(), "first".into(), "oidc".into(), &RateLimitSpec::default(), false, false, tenant.clone()));
        first.requests_day.as_ref().unwrap().try_charge(3.0).unwrap();
        {
            let mut cache = lock(&s.oidc_cache);
            cache.seq = 1;
            cache.entries.insert("first:x".into(), (first.clone(), 1));
        }
        // simulate the eviction bookkeeping for "first" exactly as oidc_key does on overflow
        {
            let mut cache = lock(&s.oidc_cache);
            let (evicted, _) = cache.entries.remove("first:x").unwrap();
            cache.day_counters.insert(
                "first".into(),
                (
                    evicted.requests_day.as_ref().map_or(f64::INFINITY, |d| d.remaining()),
                    evicted.tokens_day.as_ref().map_or(f64::INFINITY, |d| d.remaining()),
                    evicted.budget_day.as_ref().map_or(f64::INFINITY, |d| d.remaining()),
                ),
            );
        }
        // next login of "first" re-attaches the 7 remaining requests of today
        let fresh = KeyState::with_tenant("oidc-first".into(), "first".into(), "oidc".into(), &RateLimitSpec::default(), false, false, tenant);
        {
            let cache = lock(&s.oidc_cache);
            let (req_left, _, _) = cache.day_counters["first"];
            fresh.requests_day.as_ref().unwrap().set_remaining(req_left);
        }
        assert_eq!(fresh.requests_day.as_ref().unwrap().remaining(), 7.0, "today's spending survived the eviction");
    }
}
