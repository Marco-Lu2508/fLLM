//! Router configuration: the file format, the command-line flags that build it, and the
//! reloadable parts. A configuration file is JSON (`--config FILE`):
//!
//! ```json
//! {"listen": "0.0.0.0:8080", "admin_listen": "127.0.0.1:9090",
//!  "backends": [{"url": "http://node1:8000", "model": "llama", "weight": 2, "canary_weight": 0.1}],
//!  "queue_capacity": 2048, "request_timeout_secs": 600, "max_body_bytes": 67108864,
//!  "api_keys": [{"label": "team-a", "key_env": "FLLM_TEAM_A_KEY", "models": ["llama"], "priority": 1}]}
 //! ```
//!
//! Backend weights and health drive the choice; `canary_weight` (0..=1) of a backend sends
//! that share of *new sessions* to it (see `crate::router::session`). Secrets come from the
//! environment (`key_env`) or from a file (`key_file`), never from the config text itself:
//! a `key` field in the file is refused at load.
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

/// One backend server of the fleet.
#[derive(Clone, Debug)]
pub struct BackendSpec {
    pub url: String,
    /// Model this backend serves (empty when the fleet serves one model).
    pub model: String,
    /// Share of the load (at least 1); the prefix pick is weighted by it.
    pub weight: u32,
    /// Share of new sessions sent to this backend (0..=1); 0 = not a canary.
    pub canary_weight: f64,
    /// Whether this backend may take prefill work (disaggregated mode).
    pub prefill: bool,
    /// Whether this backend may take decode work (disaggregated mode).
    pub decode: bool,
}

impl BackendSpec {
    pub fn plain(url: &str) -> BackendSpec {
        BackendSpec { url: url.trim_end_matches('/').to_owned(), model: String::new(), weight: 1, canary_weight: 0.0, prefill: false, decode: true }
    }
}

/// One tenant key of the router (the secret itself lives in the environment or a file).
#[derive(Clone, Debug)]
pub struct TenantSpec {
    pub label: String,
    pub key: String,
    /// Whether this key may call the admin routes (/router/stats, drain, reload, ...).
    pub admin: bool,
    pub models: Vec<String>,
    pub priority: i32,
    pub requests_per_minute: Option<f64>,
    pub tokens_per_minute: Option<f64>,
    pub concurrency: Option<usize>,
    /// How long this tenant's requests may wait in the fair queue (None = the
    /// router's `queue_timeout_secs`).
    pub queue_timeout: Option<Duration>,
}

/// The whole router state that a reload may replace without dropping streams.
#[derive(Clone)]
pub struct RouterConfig {
    pub listen: String,
    pub admin_listen: String,
    pub backends: Vec<BackendSpec>,
    pub queue_capacity: usize,
    /// How long a request may wait in the fair queue before it is refused with
    /// 429 `Retry-After` (a tenant may set its own, see `TenantSpec`).
    pub queue_timeout: Duration,
    pub request_timeout: Duration,
    pub max_body_bytes: usize,
    pub tenants: Vec<TenantSpec>,
    pub health_interval: Duration,
    pub breaker_window: usize,
    pub breaker_threshold: f64,
    pub breaker_open_for: Duration,
    pub drain_seconds: Duration,
    /// Seconds a new connection may still be accepted after SIGTERM while /ready
    /// already answers 503 (so a load balancer can take the pod out first).
    pub connect_drain_seconds: Duration,
    /// How long the body of an admin request may take to arrive (a half-sent
    /// admin body holds its handler until this deadline, never longer).
    pub admin_body_timeout: Duration,
    pub usage_path: Option<PathBuf>,
    pub audit_path: Option<PathBuf>,
    pub tls_cert: Option<PathBuf>,
    pub tls_key: Option<PathBuf>,
    pub tls_ca: Option<PathBuf>,
    /// The router's own key for the engines (from FLLM_NODE_API_KEY / --node-api-key /
    /// the config's node_key_env): presented to backends INSTEAD of the tenant key, so a
    /// tenant key never travels past the router and a keyed engine still answers probes.
    pub node_key: Option<String>,
    /// Whether a tenant key is required at all (false only when no tenant is configured).
    pub require_tenant_key: bool,
}

impl Default for RouterConfig {
    fn default() -> Self {
        RouterConfig {
            listen: "127.0.0.1:8080".into(),
            admin_listen: String::new(),
            backends: Vec::new(),
            queue_capacity: 2048,
            queue_timeout: Duration::from_secs(120),
            request_timeout: Duration::from_secs(600),
            max_body_bytes: 64 << 20,
            tenants: Vec::new(),
            health_interval: Duration::from_secs(5),
            breaker_window: 20,
            breaker_threshold: 0.5,
            breaker_open_for: Duration::from_secs(30),
            drain_seconds: Duration::from_secs(30),
            connect_drain_seconds: Duration::from_secs(5),
            admin_body_timeout: Duration::from_secs(10),
            usage_path: None,
            audit_path: None,
            tls_cert: None,
            tls_key: None,
            tls_ca: None,
            node_key: None,
            require_tenant_key: true,
        }
    }
}

impl RouterConfig {
    /// Parses the JSON configuration file. Secrets in the file are refused.
    pub fn from_json(text: &str) -> Result<RouterConfig, String> {
        let doc: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("router config is not JSON: {e}"))?;
        if doc.get("api_key").is_some() || doc.get("key").is_some() {
            return Err("the router config must not carry a secret: use \"key_env\" (environment) or \"key_file\" (file) per tenant".into());
        }
        let mut config = RouterConfig::default();
        if let Some(listen) = doc["listen"].as_str() {
            config.listen = listen.to_owned();
        }
        if let Some(admin) = doc["admin_listen"].as_str() {
            config.admin_listen = admin.trim().to_owned();
        }
        if let Some(backends) = doc["backends"].as_array() {
            for backend in backends {
                let url = backend["url"].as_str().ok_or("a backend without a url")?;
                let mut spec = BackendSpec::plain(url);
                if let Some(model) = backend["model"].as_str() {
                    spec.model = model.to_owned();
                }
                if let Some(weight) = backend["weight"].as_u64() {
                    spec.weight = (weight as u32).max(1);
                }
                if let Some(canary) = backend["canary_weight"].as_f64() {
                    spec.canary_weight = canary.clamp(0.0, 1.0);
                }
                spec.prefill = backend["prefill"].as_bool().unwrap_or(false);
                spec.decode = backend["decode"].as_bool().unwrap_or(true);
                config.backends.push(spec);
            }
        }
        if let Some(queue) = doc["queue_capacity"].as_u64() {
            config.queue_capacity = (queue as usize).max(1);
        }
        if let Some(queue) = doc["queue_timeout_secs"].as_u64() {
            config.queue_timeout = Duration::from_secs(queue.max(1));
        }
        if let Some(timeout) = doc["request_timeout_secs"].as_u64() {
            config.request_timeout = Duration::from_secs(timeout);
        }
        if let Some(limit) = doc["max_body_bytes"].as_u64() {
            config.max_body_bytes = (limit as usize).max(1);
        }
        if let Some(interval) = doc["health_interval_secs"].as_u64() {
            config.health_interval = Duration::from_secs(interval.max(1));
        }
        if let Some(usage) = doc["usage_path"].as_str() {
            config.usage_path = Some(PathBuf::from(usage));
        }
        if let Some(audit) = doc["audit_path"].as_str() {
            config.audit_path = Some(PathBuf::from(audit));
        }
        if let Some(cert) = doc["tls_cert"].as_str() {
            config.tls_cert = Some(PathBuf::from(cert));
        }
        if let Some(key) = doc["tls_key"].as_str() {
            config.tls_key = Some(PathBuf::from(key));
        }
        if let Some(ca) = doc["tls_ca"].as_str() {
            config.tls_ca = Some(PathBuf::from(ca));
        }
        if let Some(env_name) = doc["node_key_env"].as_str() {
            config.node_key = std::env::var(env_name).ok().filter(|v| !v.is_empty());
        } else if let Some(file) = doc["node_key_file"].as_str() {
            config.node_key = std::fs::read_to_string(file).ok().map(|v| v.trim().to_owned()).filter(|v| !v.is_empty());
        }
        if let Some(drain) = doc["drain_seconds"].as_u64() {
            config.drain_seconds = Duration::from_secs(drain);
        }
        if let Some(connect) = doc["connect_drain_secs"].as_u64() {
            config.connect_drain_seconds = Duration::from_secs(connect);
        }
        if let Some(body) = doc["admin_body_timeout_secs"].as_u64() {
            config.admin_body_timeout = Duration::from_secs(body.max(1));
        }
        if let Some(tenants) = doc["api_keys"].as_array() {
            for tenant in tenants {
                let label = tenant["label"].as_str().unwrap_or("tenant").to_owned();
                let secret = if let Some(env_name) = tenant["key_env"].as_str() {
                    std::env::var(env_name).map_err(|_| format!("tenant '{label}': the environment variable {env_name} is not set"))?
                } else if let Some(file) = tenant["key_file"].as_str() {
                    let text = std::fs::read_to_string(file).map_err(|e| format!("tenant '{label}': cannot read the key file {file}: {e}"))?;
                    text.trim().to_owned()
                } else if tenant.get("key").is_some() {
                    return Err(format!("tenant '{label}' carries its secret in the config file; use key_env or key_file"));
                } else {
                    return Err(format!("tenant '{label}' has no key_env or key_file"));
                };
                if secret.is_empty() {
                    return Err(format!("tenant '{label}' has an empty key"));
                }
                let admin = tenant["admin"].as_bool().unwrap_or(false) || tenant["role"].as_str() == Some("admin");
                config.tenants.push(TenantSpec {
                    label,
                    key: secret,
                    admin,
                    models: tenant["models"].as_array().map(|list| list.iter().filter_map(serde_json::Value::as_str).map(str::to_owned).collect()).unwrap_or_default(),
                    priority: tenant["priority"].as_i64().unwrap_or(0) as i32,
                    requests_per_minute: tenant["requests_per_minute"].as_f64(),
                    tokens_per_minute: tenant["tokens_per_minute"].as_f64(),
                    concurrency: tenant["concurrency"].as_u64().map(|n| n as usize),
                    queue_timeout: tenant["queue_timeout_secs"].as_u64().map(|n| Duration::from_secs(n.max(1))),
                });
            }
        }
        if config.backends.is_empty() {
            return Err("the router config names no backend".into());
        }
        config.require_tenant_key = !config.tenants.is_empty();
        if config.node_key.is_none() {
            if let Ok(key) = std::env::var("FLLM_NODE_API_KEY") {
                let key = key.trim();
                if !key.is_empty() {
                    config.node_key = Some(key.to_owned());
                }
            }
        }
        Ok(config)
    }

    /// The flags of the old single-key form, kept working: `--api-key KEY` becomes one
    /// unrestricted tenant.
    pub fn with_single_key(mut self, key: Option<String>) -> RouterConfig {
        if let Some(key) = key {
            self.tenants.push(TenantSpec { label: "default".into(), key, admin: true, models: Vec::new(), priority: 0, requests_per_minute: None, tokens_per_minute: None, concurrency: None, queue_timeout: None });
        }
        self
    }

    /// Builds the tenant lookup (digest -> tenant) used per request.
    pub fn tenant_digests(&self) -> HashMap<[u8; 32], TenantSpec> {
        let mut out = HashMap::new();
        for tenant in &self.tenants {
            out.insert(crate::server::security::digest_of(&tenant.key), tenant.clone());
        }
        out
    }
}

/// Parses the command line of `fllm-router`. Both forms work: the old flags
/// (`--listen`, repeated `--backend`, `--api-key`) and `--config FILE`.
/// `--flag=value` and `--flag value` are both accepted, as the manifests dress flags
/// in the `=` form.
pub fn parse_args(args: &[String]) -> Result<RouterConfig, String> {
    let mut config = RouterConfig::default();
    let mut single_key: Option<String> = None;
    // normalize --flag=value into --flag value so one match arm serves both forms
    let mut normalized: Vec<String> = Vec::with_capacity(args.len() + 4);
    normalized.push(args.first().cloned().unwrap_or_else(|| "fllm-router".into()));
    for arg in &args[1.min(args.len())..] {
        if let Some((flag, value)) = arg.strip_prefix("--").and_then(|rest| rest.split_once('=')) {
            normalized.push(format!("--{flag}"));
            normalized.push(value.to_owned());
        } else {
            normalized.push(arg.clone());
        }
    }
    let args = &normalized;
    let mut index = 1;
    let next = |args: &[String], index: &mut usize, flag: &str| -> Result<String, String> {
        *index += 1;
        args.get(*index).cloned().ok_or_else(|| format!("missing value for {flag}"))
    };
    while index < args.len() {
        match args[index].as_str() {
            "--listen" => config.listen = next(args, &mut index, "--listen")?,
            "--admin-listen" => config.admin_listen = next(args, &mut index, "--admin-listen")?,
            "--backend" | "--decode" => {
                let url = next(args, &mut index, "--backend")?;
                config.backends.push(BackendSpec::plain(&url));
            }
            "--prefill" => {
                let url = next(args, &mut index, "--prefill")?;
                let mut spec = BackendSpec::plain(&url);
                spec.prefill = true;
                spec.decode = false;
                config.backends.push(spec);
            }
            "--api-key" => single_key = Some(next(args, &mut index, "--api-key")?),
            "--node-api-key" => config.node_key = Some(next(args, &mut index, "--node-api-key")?),
            "--config" => {
                let path = next(args, &mut index, "--config")?;
                let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read the router config {path}: {e}"))?;
                config = RouterConfig::from_json(&text)?;
            }
            "--queue-capacity" => {
                config.queue_capacity = next(args, &mut index, "--queue-capacity")?.parse().map_err(|_| "--queue-capacity must be a number")?;
            }
            "--queue-timeout-secs" => {
                let secs: u64 = next(args, &mut index, "--queue-timeout-secs")?.parse().map_err(|_| "--queue-timeout-secs must be seconds")?;
                config.queue_timeout = Duration::from_secs(secs.max(1));
            }
            "--health-interval" => {
                config.health_interval = Duration::from_secs(next(args, &mut index, "--health-interval")?.parse().map_err(|_| "--health-interval must be seconds")?);
            }
            "--drain-seconds" | "--drain-secs" => {
                config.drain_seconds = Duration::from_secs(next(args, &mut index, "--drain-seconds")?.parse().map_err(|_| "--drain-seconds must be seconds")?);
            }
            "--connect-drain-secs" => {
                config.connect_drain_seconds = Duration::from_secs(next(args, &mut index, "--connect-drain-secs")?.parse().map_err(|_| "--connect-drain-secs must be seconds")?);
            }
            "--admin-body-timeout-secs" => {
                let secs: u64 = next(args, &mut index, "--admin-body-timeout-secs")?.parse().map_err(|_| "--admin-body-timeout-secs must be seconds")?;
                config.admin_body_timeout = Duration::from_secs(secs.max(1));
            }
            "--request-timeout-secs" => {
                let secs: u64 = next(args, &mut index, "--request-timeout-secs")?.parse().map_err(|_| "--request-timeout-secs must be seconds")?;
                config.request_timeout = Duration::from_secs(secs.max(1));
            }
            "--tls-cert" => config.tls_cert = Some(PathBuf::from(next(args, &mut index, "--tls-cert")?)),
            "--tls-key" => config.tls_key = Some(PathBuf::from(next(args, &mut index, "--tls-key")?)),
            "--tls-ca" => config.tls_ca = Some(PathBuf::from(next(args, &mut index, "--tls-ca")?)),
            "--usage-log" => config.usage_path = Some(PathBuf::from(next(args, &mut index, "--usage-log")?)),
            "--audit-log" => config.audit_path = Some(PathBuf::from(next(args, &mut index, "--audit-log")?)),
            "--help" | "-h" => return Err("help".into()),
            other => return Err(format!("unknown router flag '{other}' (see --help)")),
        }
        index += 1;
    }
    if single_key.is_none() {
        // the single-key form may take its key from the environment instead of the
        // command line (argv is visible in `ps`): FLLM_API_KEY, comma separated
        if let Ok(list) = std::env::var("FLLM_API_KEY") {
            let keys: Vec<String> = list.split(',').map(str::trim).filter(|key| !key.is_empty()).map(str::to_owned).collect();
            if !keys.is_empty() {
                config.tenants.extend(keys.into_iter().map(|key| TenantSpec { label: "default".into(), key, admin: true, models: Vec::new(), priority: 0, requests_per_minute: None, tokens_per_minute: None, concurrency: None, queue_timeout: None }));
                config.require_tenant_key = true;
            }
        }
    }
    let mut config = config.with_single_key(single_key);
    if config.node_key.is_none() {
        if let Ok(key) = std::env::var("FLLM_NODE_API_KEY") {
            let key = key.trim();
            if !key.is_empty() {
                config.node_key = Some(key.to_owned());
            }
        }
    }
    config.require_tenant_key = !config.tenants.is_empty();
    Ok(config)
}

pub const HELP: &str = "usage: fllm-router --listen 127.0.0.1:8080 --backend http://host:port [--backend ...] [--api-key KEY]\n       fllm-router --config router.json [--admin-listen 127.0.0.1:9090]\n  --backend / --decode URL   a decode backend (repeatable)
  --prefill URL              a prefill backend for disaggregated serving (repeatable)
  --admin-listen ADDR        admin listener (health, stats, metrics, drain, reload)
  --config FILE              JSON configuration (backends, tenants, weights, canary)
  --queue-capacity N         fair queue size (full queue answers 429 with Retry-After)
  --queue-timeout-secs N     how long a request may wait in the fair queue\n  --request-timeout-secs N   time to a backend answer head and no-gap limit inside a stream
  --drain-seconds N          seconds in flight may finish after SIGTERM
  --connect-drain-secs N     seconds new connections are still accepted after SIGTERM
  --admin-body-timeout-secs N  seconds an admin request body may take to arrive
  --health-interval SECS     active health checks toward every backend
  --tls-cert/--tls-key/--tls-ca FILE   TLS to the clients and mTLS to the backends
  --node-api-key KEY         the router's own key for the engines (or FLLM_NODE_API_KEY)
  --usage-log/--audit-log FILE       append-only usage and audit files";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_config_file_refuses_a_secret_in_the_text() {
        let text = r#"{"backends": [{"url": "http://a:8000"}], "api_keys": [{"label": "x", "key": "abc"}]}"#;
        assert!(RouterConfig::from_json(text).is_err(), "a secret in the config file must be refused");
    }

    #[test]
    fn the_old_flags_still_parse() {
        let args = vec!["fllm-router".into(), "--listen".into(), "127.0.0.1:9999".into(), "--backend".into(), "http://a:8000".into(), "--api-key".into(), "k1".into()];
        let config = parse_args(&args).unwrap();
        assert_eq!(config.listen, "127.0.0.1:9999");
        assert_eq!(config.backends.len(), 1);
        assert_eq!(config.tenants.len(), 1);
        assert_eq!(config.tenants[0].label, "default");
    }

    #[test]
    fn the_single_key_comes_from_the_environment_without_argv() {
        // FLLM_API_KEY in the environment (compose/helm form): one admin tenant,
        // no --api-key on the command line (argv is visible in `ps`). The env var
        // is set only around this parse and removed again right away.
        std::env::set_var("FLLM_API_KEY", "env-key-1, env-key-2");
        let args = vec!["fllm-router".into(), "--listen".into(), "127.0.0.1:9999".into(), "--backend".into(), "http://a:8000".into()];
        let config = parse_args(&args).unwrap();
        std::env::remove_var("FLLM_API_KEY");
        assert_eq!(config.tenants.len(), 2, "both env keys became tenants: {:?}", config.tenants.iter().map(|t| t.label.clone()).collect::<Vec<_>>());
        assert!(config.tenants.iter().all(|t| t.admin), "the single-key form is an admin tenant");
        assert!(!args.iter().any(|a| a.contains("env-key")), "no secret travelled in argv");
    }

    #[test]
    fn the_equals_form_of_the_flags_parses_too() {
        let args = vec!["fllm-router".into(), "--listen=127.0.0.1:9999".into(), "--backend=http://a:8000".into(), "--api-key=k1".into()];
        let config = parse_args(&args).unwrap();
        assert_eq!(config.listen, "127.0.0.1:9999");
        assert_eq!(config.backends.len(), 1);
        assert_eq!(config.tenants[0].key, "k1");
    }
}
