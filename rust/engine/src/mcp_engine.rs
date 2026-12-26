//! Engine-management tools for `fllm-rs mcp-server`: what another assistant can ask and (with
//! the matching flag and a confirmation) change about the running server itself: its status,
//! devices and free memory, the installed models, what fits on this computer (the same plan
//! `fllm-rs launch` builds), the last log lines without secrets, a benchmark of the loaded
//! model, and how a coding tool connects.
//!
//! Reads always run. A change (download, load, unload, stop) first returns a plan and runs
//! only with the confirmation token that plan carries — one token per plan, expiring after
//! ten minutes, refused when the arguments differ from the plan's. The token does not ask a
//! person: the calling model can fetch and redeem it by itself, so the tools carry
//! `destructiveHint`/`readOnlyHint` annotations and a client that asks its user before a
//! destructive tool is the actual human gate. The whole group sits
//! behind `--allow-engine` (off by default: an MCP server started for file access does not
//! also hand its engine to every caller). There is no shell and no free path: a model is
//! named by its reference (a Hub reference, a catalog alias, or a `.gguf` name), never by a
//! folder to write into.

use crate::agent_cli::HttpBackend;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Write as _;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

/// How long a confirmation token stays valid.
pub const CONFIRM_TTL: Duration = Duration::from_secs(600);
/// The most lines `fllm_logs` returns.
const MAX_LOG_LINES: usize = 200;
/// The most models `fllm_models` lists in one answer.
const MAX_MODELS: usize = 100;

/// The engine tools with their schemas (strict clients: every property is typed, the required
/// list is explicit, and no property is left without a description).
pub fn tool_list() -> Vec<Value> {
    let obj = |props: Value, required: &[&str]| json!({"type": "object", "properties": props, "required": required, "additionalProperties": false});
    vec![
        json!({
            "name": "fllm_status",
            "description": "Is fLLM running, which model does it serve, and what can that model do (context, vision, thinking)? Answers from the running server's own status route.",
            "inputSchema": obj(json!({}), &[]),
            "annotations": {"readOnlyHint": true, "destructiveHint": false, "openWorldHint": false},
        }),
        json!({
            "name": "fllm_devices",
            "description": "The devices of this computer (graphics cards and CPU) with free and total memory each, for deciding what fits where.",
            "inputSchema": obj(json!({}), &[]),
            "annotations": {"readOnlyHint": true, "destructiveHint": false, "openWorldHint": false},
        }),
        json!({
            "name": "fllm_models",
            "description": "The models installed on this computer (Hub cache and added files), the one currently loaded, and what else was found on disk.",
            "inputSchema": obj(json!({}), &[]),
            "annotations": {"readOnlyHint": true, "destructiveHint": false, "openWorldHint": false},
        }),
        json!({
            "name": "fllm_plan",
            "description": "What a model needs on this computer before anything is downloaded: device memory for a full placement, what runs on the card, in RAM and from the SSD, the speed class, what a download still has to fetch and the free disk space. Nothing is downloaded or changed.",
            "inputSchema": obj(json!({
                "model": {"type": "string", "description": "A local .gguf file name or Hub reference (owner/repo[:QUANT]), or a catalog alias like qwen3.5:9b."},
                "context": {"type": "integer", "description": "Context length to plan for (default: the context the server would choose)."},
                "device": {"type": "string", "description": "Device to plan for: auto, cpu, or BACKEND[:N] (default auto)."},
            }), &["model"]),
            "annotations": {"readOnlyHint": true, "destructiveHint": false, "openWorldHint": false},
        }),
        json!({
            "name": "fllm_logs",
            "description": "The most recent log lines of the server, oldest first, with secrets (keys and tokens) taken out.",
            "inputSchema": obj(json!({
                "lines": {"type": "integer", "description": "How many lines (default 50, at most 200)."},
            }), &[]),
            "annotations": {"readOnlyHint": true, "destructiveHint": false, "openWorldHint": false},
        }),
        json!({
            "name": "fllm_benchmark",
            "description": "Benchmarks the loaded model with a short prefill and decode run against the running server and returns the rates. Takes about a minute; nothing is changed.",
            "inputSchema": obj(json!({}), &[]),
            "annotations": {"readOnlyHint": true, "destructiveHint": false, "openWorldHint": false},
        }),
        json!({
            "name": "fllm_connect_info",
            "description": "How a coding tool or SDK connects to this server: the address, the model name to send, and the environment variables to set (the key itself is never shown).",
            "inputSchema": obj(json!({}), &[]),
            "annotations": {"readOnlyHint": true, "destructiveHint": false, "openWorldHint": false},
        }),
        json!({
            "name": "fllm_install",
            "description": "Download a model. First call returns a plan with a confirmation token; call again with the same model and the token to download. Nothing is downloaded without the token.",
            "inputSchema": obj(json!({
                "model": {"type": "string", "description": "The model reference to download (owner/repo[:QUANT] or a catalog alias)."},
                "quant": {"type": "string", "description": "Quantization to download when the reference does not name one."},
                "confirm_token": {"type": "string", "description": "The token from the plan this call follows. Without it, only the plan is returned."},
            }), &["model"]),
            "annotations": {"readOnlyHint": false, "destructiveHint": false, "openWorldHint": true},
        }),
        json!({
            "name": "fllm_load",
            "description": "Load a model in the server (replacing the loaded one; the server restarts with it). First call returns a plan with a confirmation token; call again with the same model and the token to load.",
            "inputSchema": obj(json!({
                "model": {"type": "string", "description": "The model reference to load (installed, or a Hub reference)."},
                "quant": {"type": "string", "description": "Quantization to load when the reference does not name one."},
                "confirm_token": {"type": "string", "description": "The token from the plan this call follows. Without it, only the plan is returned."},
            }), &["model"]),
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "openWorldHint": false},
        }),
        json!({
            "name": "fllm_unload",
            "description": "Unload the loaded model (the server restarts without one). First call returns a plan with a confirmation token; call again with the token to unload.",
            "inputSchema": obj(json!({
                "confirm_token": {"type": "string", "description": "The token from the plan this call follows. Without it, only the plan is returned."},
            }), &[]),
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "openWorldHint": false},
        }),
        json!({
            "name": "fllm_stop",
            "description": "Stop the server process. First call returns a plan with a confirmation token; call again with the token to stop. The token must follow within ten minutes.",
            "inputSchema": obj(json!({
                "confirm_token": {"type": "string", "description": "The token from the plan this call follows. Without it, only the plan is returned."},
            }), &[]),
            "annotations": {"readOnlyHint": false, "destructiveHint": true, "openWorldHint": false},
        }),
    ]
}

/// The names of the read tools (always allowed once the group is switched on).
pub const READ_TOOLS: [&str; 7] = ["fllm_status", "fllm_devices", "fllm_models", "fllm_plan", "fllm_logs", "fllm_benchmark", "fllm_connect_info"];

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One open plan: what it would do, and when its token dies.
struct Plan {
    action: String,
    model: String,
    quant: String,
    expires: Instant,
}

fn plans() -> &'static Mutex<HashMap<String, Plan>> {
    static PLANS: OnceLock<Mutex<HashMap<String, Plan>>> = OnceLock::new();
    PLANS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn fresh_token() -> String {
    let mut bytes = [0u8; 16];
    // getrandom is a dependency of the engine; the std fallback mixes time and pid
    match getrandom::fill(&mut bytes) {
        Ok(()) => bytes.iter().map(|b| format!("{b:02x}")).collect(),
        Err(_) => {
            let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |t| t.as_nanos() as u64);
            format!("{:016x}{:016x}", nanos ^ u64::from(std::process::id()), nanos.rotate_left(17))
        }
    }
}

/// Opens a plan and returns its token. Plans for other actions stay open.
fn open_plan(action: &str, model: &str, quant: &str) -> String {
    let token = fresh_token();
    let mut map = lock(plans());
    map.retain(|_, p| p.expires > Instant::now());
    map.insert(token.clone(), Plan { action: action.to_owned(), model: model.to_owned(), quant: quant.to_owned(), expires: Instant::now() + CONFIRM_TTL });
    token
}

/// Checks a confirmation token against the plan it belongs to: one use, the same action and
/// arguments, inside the TTL. A wrong or expired token is refused by name.
fn redeem_plan(token: &str, action: &str, model: &str, quant: &str) -> Result<(), String> {
    let mut map = lock(plans());
    let Some(plan) = map.remove(token) else {
        return Err("the confirmation token is unknown or already used; ask for a plan first".to_owned());
    };
    if plan.expires <= Instant::now() {
        return Err("the confirmation token has expired; ask for a plan again".to_owned());
    }
    if plan.action != action || plan.model != model || plan.quant != quant {
        return Err("the confirmation token belongs to a different plan; ask for a plan for this action".to_owned());
    }
    Ok(())
}

/// The plan answer of a change tool: what would happen, and the token to confirm it with.
fn plan_answer(action: &str, model: &str, quant: &str, summary: &str) -> String {
    let token = open_plan(action, model, quant);
    format!("{summary}\nCall again with the same arguments and confirm_token \"{token}\" to run it (the token is good for ten minutes and works once).")
}

/// Removes keys and tokens from log lines, with the same rules as the diagnostics redactor
/// (`diagnostics.rs`): a field name is judged by exact name and suffix, never by "contains",
/// so `prompt_tokens`, `max_tokens` and `tokenizer` name counts and stay, while `token`,
/// `api_token`, `hf_token`, `api_key`, `Bearer` and a bare `sk-`/`hf_` value are masked. A
/// key id (`key-3`) is not a secret and stays. The two implementations can be joined later by
/// calling the one in `diagnostics` from here.
pub fn scrub_line(line: &str) -> String {
    // bare secret values first (`sk-...`, `hf_...`, `fllm-sk-...`): masked wherever they stand
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    loop {
        let lower = rest.to_ascii_lowercase();
        // a bare key of the shapes the diagnostics redactor names
        let bare = ["sk-", "sk_", "fllm-sk-", "hf_"].iter().filter_map(|p| lower.find(p)).min();
        let mut hit: Option<(usize, usize, usize)> = None;
        // named fields, judged by the exact word before the separator (never "contains"):
        // the word that ends at the separator run is the candidate
        for word in ["authorization", "api-key", "apikey", "api_key", "bearer", "token", "secret", "password", "hf_token", "api_token", "access_token", "refresh_token", "auth_token", "x-api-key", "private_key", "client_secret"] {
            if let Some(at) = lower.find(word) {
                let end = at + word.len();
                let after = &rest[end..];
                let value_off = after.find(|c: char| !c.is_whitespace() && c != ':' && c != '=').unwrap_or(after.len());
                if value_off < after.len() {
                    // the word must stand alone: the char before it is not a word char, and
                    // the separator run begins right after it (so `tokens`/`tokenizer` --
                    // longer words -- never match, and `prompt tokens: 128` -- the word
                    // `tokens`, plural -- is a count, not a credential)
                    let before_ok = at == 0 || !rest[..at].chars().next_back().is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '-');
                    let sep_ok = after[..value_off].chars().all(|c| c == ' ' || c == '\t' || c == ':' || c == '=');
                    let word_ok = if word == "token" {
                        !after.starts_with('s') && !after.starts_with("izer") && !after.starts_with("s_per")
                    } else {
                        true
                    };
                    if before_ok && sep_ok && word_ok {
                        let candidate = (at, end, end + value_off);
                        if hit.is_none_or(|(_a, _e, v)| candidate.2 > v) {
                            hit = Some(candidate);
                        }
                    }
                }
            }
        }
        // a named field wins over a bare key at or after its value: the label stays readable
        // (`hf_token=...` keeps its name) and the value is the masked part either way
        let (word_at, value_at) = match (hit, bare) {
            (Some((w, _e, v)), Some(b)) if v <= b => (w, v),
            (Some((w, _e, v)), _) => (w, v),
            (None, Some(b)) => (b, b),
            (None, None) => break,
        };
        let _ = word_at;
        out.push_str(&rest[..value_at]);
        out.push_str("•••");
        let tail = &rest[value_at..];
        let value_len = tail.find(|c: char| c.is_whitespace()).unwrap_or(tail.len());
        rest = &tail[value_len..];
        if rest.is_empty() {
            break;
        }
    }
    out.push_str(rest);
    out
}

/// Runs one benchmark as a child `fllm-rs bench` in its own process group and returns its
/// JSON report text. The child is polled: when the client leaves (standard input ends), when
/// a `notifications/cancelled` names this call, or when the process group is ended here, the
/// child group gets SIGTERM and then SIGKILL, and the scratch file (a unique name per run)
/// is removed on every path.
///
/// The watch is the server's job: `serve` in `mcp_server.rs` reads the next line while a
/// tool runs and records a cancel (or the end of input) in `cancelled`; this loop only
/// polls that set and its own child, so a client that leaves is noticed within a poll
/// interval instead of after the benchmark ends.
pub fn benchmark_run(base: &str, api_key: &str, cancelled: &std::sync::Arc<std::sync::Mutex<std::collections::HashSet<i64>>>, current: &std::sync::Arc<std::sync::Mutex<i64>>) -> Result<String, String> {
    let scratch = crate::hub::studio_data_file(&format!("mcp-bench-{}.json", fresh_token()[..12].to_owned()));
    let exe = std::env::current_exe().map_err(|e| format!("cannot find own executable: {e}"))?;
    let mut command = std::process::Command::new(&exe);
    command
        .args([
            "bench",
            "--url",
            base,
            "--endpoint",
            "completions",
            "--scenarios",
            "prefill,decode-single",
            "--prompt-lens",
            "128",
            "--gen-len",
            "64",
            "--warmup",
            "0",
            "--repeats",
            "1",
            "--timeout",
            "300",
        ])
        .args(["--json", &scratch.to_string_lossy()])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .env("FLLM_API_KEY", api_key);
    // its own process group, so ending the benchmark ends everything it started
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0000_0200);
    }
    let mut child = command.spawn().map_err(|e| format!("the benchmark could not be started: {e}"))?;
    let pid = child.id() as i64;
    let mut stderr = child.stderr.take();
    let reader = std::thread::spawn(move || {
        let mut text = String::new();
        if let Some(mut s) = stderr.take() {
            use std::io::Read as _;
            let _ = s.read_to_string(&mut text);
        }
        text
    });
    let mut cancelled_by_client = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => {}
            Err(e) => break Err(format!("the benchmark could not be watched: {e}")),
        }
        let rid = *current.lock().unwrap_or_else(|e| e.into_inner());
        if rid >= 0 && cancelled.lock().unwrap_or_else(|e| e.into_inner()).contains(&rid) {
            cancelled_by_client = true;
        }
        if cancelled_by_client {
            end_group(pid, false);
            std::thread::sleep(Duration::from_millis(200));
            end_group(pid, true);
            let _ = child.wait();
            break Err("the benchmark was cancelled and the benchmark process was stopped".to_owned());
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let _ = reader.join();
    let cleanup = || {
        let _ = std::fs::remove_file(&scratch);
    };
    match status {
        Err(e) => {
            cleanup();
            Err(e)
        }
        Ok(status) if !status.success() => {
            cleanup();
            Err(format!("the benchmark failed ({status})"))
        }
        Ok(_) => {
            let text = std::fs::read_to_string(&scratch);
            cleanup();
            text.map_err(|e| format!("the benchmark wrote no result: {e}"))
        }
    }
}

/// Ends the process group of `pid` (SIGTERM, or SIGKILL with `force`); on Windows the child
/// alone (a group kill needs job objects, and the bench starts no grandchildren of its own).
fn end_group(pid: i64, force: bool) {
    #[cfg(unix)]
    {
        let signal = if force { libc::SIGKILL } else { libc::SIGTERM };
        // SAFETY: `pid` is the process group id of the child just spawned (its own group).
        let _ = unsafe { libc::kill(-(pid as libc::pid_t), signal) };
    }
    #[cfg(windows)]
    {
        let _ = (pid, force);
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (pid, force);
    }
}

fn lines_text(v: &Value) -> String {
    let Some(rows) = v.get("lines").and_then(Value::as_array) else { return String::new() };
    rows.iter().filter_map(Value::as_str).map(scrub_line).collect::<Vec<_>>().join("\n")
}

/// A model reference without a free path: a Hub reference (`owner/repo[:QUANT]`, one slash),
/// a catalog alias, or a bare `.gguf` file name. A Windows drive letter, an absolute path,
/// `..`, any backslash, a `.gguf` behind a folder and more than one slash are refused by
/// name; the server resolves the reference itself.
fn clean_model(raw: &str) -> Result<String, String> {
    let model = raw.trim();
    if model.is_empty() {
        return Err("the argument 'model' is missing".to_owned());
    }
    let drive = model.len() >= 2 && model.as_bytes()[1] == b':' && model.as_bytes()[0].is_ascii_alphabetic();
    let slashes = model.matches('/').count();
    let looks_like_path = drive
        || model.contains("..")
        || model.starts_with('/')
        || model.starts_with('\\')
        || model.contains('\\')
        || slashes > 1
        || (slashes == 1 && model.to_ascii_lowercase().ends_with(".gguf"));
    if looks_like_path {
        return Err(format!("'{model}' looks like a path; name the model by its reference (owner/repo[:QUANT]), a catalog alias, or a .gguf file name"));
    }
    Ok(model.to_owned())
}

fn arg_str(args: &Value, key: &str) -> String {
    args.get(key).and_then(Value::as_str).unwrap_or_default().trim().to_owned()
}

/// The management tools over one HTTP connection to the running server.
pub struct Engine {
    http: HttpBackend,
    /// The address as given (for the connect info; the key is never shown).
    pub base: String,
    /// Request ids a `notifications/cancelled` named (shared with the serve loop, which
    /// reads the next line while a tool runs): a benchmark child polls this set.
    pub cancelled: std::sync::Arc<std::sync::Mutex<std::collections::HashSet<i64>>>,
    /// The request id of the call running now (`-1` outside a call): the serve loop sets it
    /// before a tool call, the benchmark child polls the cancel set for it.
    pub current: std::sync::Arc<std::sync::Mutex<i64>>,
}

impl Engine {
    pub(crate) fn new(http: HttpBackend, base: String) -> Self {
        Engine { http, base, cancelled: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashSet::new())), current: std::sync::Arc::new(std::sync::Mutex::new(-1)) }
    }

    fn get(&self, path: &str) -> Result<Value, String> {
        self.http.get_json(path)
    }

    fn post(&self, path: &str, body: Value) -> Result<Value, String> {
        self.http.call(reqwest::Method::POST, path, Some(&body))
    }

    /// Runs one engine tool; the answer is the tool's text (or an error naming the reason).
    pub fn call(&mut self, name: &str, args: &Value) -> Result<String, String> {
        match name {
            "fllm_status" => {
                let s = self.get("/api/studio/status")?;
                let model = &s["model"];
                Ok(format!(
                    "fLLM {} is {}.\nModel: {} ({}), context {}, trained {}, vision {}, thinking {}.\nSlots: {} running of {}, {} waiting. Uptime {} s.",
                    s.get("version").and_then(Value::as_str).unwrap_or("?"),
                    if s.get("ready").and_then(Value::as_bool).unwrap_or(false) { "ready" } else { "not ready" },
                    model.get("name").and_then(Value::as_str).unwrap_or("none loaded"),
                    model.get("quantization").and_then(Value::as_str).unwrap_or(""),
                    model.get("max_context").and_then(Value::as_u64).unwrap_or(0),
                    model.get("trained_context").and_then(Value::as_u64).unwrap_or(0),
                    model.pointer("/capabilities/vision").and_then(Value::as_bool).unwrap_or(false),
                    model.pointer("/capabilities/thinking").map(|t| t.to_string()).unwrap_or_else(|| "-".into()),
                    s.pointer("/metrics/slots_running").and_then(Value::as_u64).unwrap_or(0),
                    s.pointer("/metrics/slots_total").and_then(Value::as_u64).unwrap_or(0),
                    s.pointer("/metrics/slots_waiting").and_then(Value::as_u64).unwrap_or(0),
                    s.pointer("/metrics/uptime_secs").and_then(Value::as_u64).unwrap_or(0),
                ))
            }
            "fllm_devices" => {
                let h = self.get("/api/studio/hardware")?;
                let mut out = String::new();
                let gb = |b: u64| format!("{:.1} GiB", b as f64 / 1_073_741_824.0);
                for d in h.get("devices").and_then(Value::as_array).into_iter().flatten() {
                    out.push_str(&format!(
                        "- {} ({}, {}): free {} of {}{}\n",
                        d.get("name").and_then(Value::as_str).unwrap_or("?"),
                        d.get("id").and_then(Value::as_str).unwrap_or("?"),
                        d.get("dev_type").and_then(Value::as_str).unwrap_or("?"),
                        gb(d.get("free_memory_bytes").and_then(Value::as_u64).unwrap_or(0)),
                        gb(d.get("total_memory_bytes").and_then(Value::as_u64).unwrap_or(0)),
                        if d.get("available").and_then(Value::as_bool) == Some(false) { " (not usable)" } else { "" },
                    ));
                }
                if let Some(host) = h.get("host") {
                    out.push_str(&format!("Host free: {}.\n", gb(host.get("free_memory_bytes").and_then(Value::as_u64).unwrap_or(0))));
                }
                Ok(if out.is_empty() { "No devices reported.".to_owned() } else { out.trim_end().to_owned() })
            }
            "fllm_models" => {
                let s = self.get("/api/studio/status").unwrap_or(Value::Null);
                let loaded = s.pointer("/model/name").and_then(Value::as_str).filter(|n| !n.is_empty()).map(str::to_owned);
                let hub = self.get("/api/studio/models")?;
                let mut rows: Vec<String> = Vec::new();
                let mut seen = std::collections::BTreeSet::new();
                for m in hub.get("cached").and_then(Value::as_array).into_iter().flatten() {
                    let name = m.get("name").and_then(Value::as_str).unwrap_or("?");
                    seen.insert(name.to_owned());
                    rows.push(format!("- {name} ({:.1} MiB){}", m.get("size_bytes").and_then(Value::as_u64).unwrap_or(0) as f64 / 1_048_576.0, if loaded.as_deref() == Some(name) { " [loaded]" } else { "" }));
                }
                for m in hub.get("local").and_then(Value::as_array).into_iter().flatten() {
                    let name = m.get("name").and_then(Value::as_str).unwrap_or("?");
                    if seen.insert(name.to_owned()) {
                        rows.push(format!("- {name} (added file)"));
                    }
                }
                for m in hub.get("found").and_then(Value::as_array).into_iter().flatten() {
                    let name = m.get("name").and_then(Value::as_str).unwrap_or("?");
                    if seen.insert(name.to_owned()) {
                        rows.push(format!("- {name} (found on disk)"));
                    }
                }
                if rows.is_empty() {
                    Ok("No models are installed yet. fllm_plan shows what would fit, fllm_install downloads one.".to_owned())
                } else {
                    let mut out = format!("{} installed model(s):\n{}", rows.len().min(MAX_MODELS), rows.iter().take(MAX_MODELS).cloned().collect::<Vec<_>>().join("\n"));
                    if rows.len() > MAX_MODELS {
                        out.push_str(&format!("\n... and {} more", rows.len() - MAX_MODELS));
                    }
                    Ok(out)
                }
            }
            "fllm_plan" => {
                let model = clean_model(&arg_str(args, "model"))?;
                let context = args.get("context").and_then(Value::as_u64).and_then(|n| usize::try_from(n).ok()).filter(|n| *n > 0);
                let device = arg_str(args, "device");
                // the plan is the server's machine, asked over HTTP: with `--url` on another
                // computer the local numbers would be those of the wrong machine
                let mut body = json!({"model": model});
                if let Some(c) = context {
                    body["context"] = json!(c);
                }
                if !device.is_empty() {
                    body["device"] = json!(device);
                }
                let report = self.post("/api/studio/plan", body)?;
                Ok(serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?)
            }
            "fllm_logs" => {
                let lines = args.get("lines").and_then(Value::as_u64).unwrap_or(50).clamp(1, MAX_LOG_LINES as u64) as usize;
                let v = self.get(&format!("/api/studio/logs?lines={lines}"))?;
                let text = lines_text(&v);
                Ok(if text.is_empty() { "The server has no log lines yet.".to_owned() } else { text })
            }
            "fllm_benchmark" => {
                // the bench prints its table to stdout, which on this transport is the MCP
                // stream itself: run it as a child `fllm-rs bench` and read its JSON report.
                // The child runs in its own process group and is ended when the client leaves
                // or cancels (the server watches standard input and the cancel set), never
                // blocking the loop to its end.
                let (app, cur) = (self.cancelled.clone(), self.current.clone());
                let report = benchmark_run(&self.base, self.http.api_key().unwrap_or_default(), &app, &cur)?;
                let _ = std::io::stdout().flush();
                let Ok(report) = serde_json::from_str::<Value>(&report) else { return Ok(report) };
                let mut lines = Vec::new();
                for case in report.get("results").and_then(Value::as_array).into_iter().flatten() {
                    let label = case.get("id").and_then(Value::as_str).unwrap_or("?");
                    let metrics = &case["metrics"];
                    let rate = |key: &str| metrics.get(key).and_then(|m| m.get("median")).and_then(Value::as_f64).or_else(|| metrics.get(key).and_then(Value::as_f64)).map(|r| format!("{r:.1} tok/s")).unwrap_or_else(|| "-".to_owned());
                    lines.push(format!("- {label}: prefill {}, decode {}", rate("prefill_tokens_per_second"), rate("decode_tokens_per_second")));
                }
                Ok(if lines.is_empty() { "The benchmark produced no cases.".to_owned() } else { format!("Benchmark of the loaded model (short runs):\n{}", lines.join("\n")) })
            }
            "fllm_connect_info" => {
                let s = self.get("/api/studio/status").unwrap_or(Value::Null);
                let model = s.pointer("/model/name").and_then(Value::as_str).unwrap_or("your-model").to_owned();
                let base = self.base.trim_end_matches('/');
                let needs_key = s.pointer("/http/auth_required").and_then(Value::as_bool).unwrap_or(false);
                Ok(format!(
                    "Address: {base}/v1\nModel: {model}\nEnvironment: OPENAI_BASE_URL={base}/v1 OPENAI_API_KEY=<your key>{}\nTools: `fllm-rs connect TOOL --write` writes the config of claude-code, codex, opencode, pi, hermes-agent, openclaw and others; `--check` verifies it against this server.",
                    if needs_key { " (this server needs a key; the value is never shown here)" } else { " (this server needs no key)" },
                ))
            }
            "fllm_install" => {
                let model = clean_model(&arg_str(args, "model"))?;
                let quant = arg_str(args, "quant");
                let token = arg_str(args, "confirm_token");
                if token.is_empty() {
                    // planned on the server's machine over HTTP, like `fllm_plan`
                    let plan_json = self.post("/api/studio/plan", json!({"model": model})).ok().filter(|v| v.is_object());
                    let detail = plan_json
                        .as_ref()
                        .map(|r| {
                            let gb = |b: u64| format!("{:.1} GiB", b as f64 / 1_073_741_824.0);
                            format!(
                                "It would fetch {} ({} to download, disk fits: {}).",
                                r.get("title").and_then(Value::as_str).unwrap_or(&model),
                                gb(r.pointer("/disk/needed_bytes").and_then(Value::as_u64).unwrap_or(0)),
                                r.pointer("/disk/fits").and_then(Value::as_bool).unwrap_or(false),
                            )
                        })
                        .unwrap_or_else(|| format!("Downloading '{model}' from the Hub."));
                    return Ok(plan_answer("install", &model, &quant, &format!("Plan: download {model}{}. {detail}", if quant.is_empty() { String::new() } else { format!(" (quant {quant})") })));
                }
                redeem_plan(&token, "install", &model, &quant)?;
                let body = if quant.is_empty() { json!({"model": model}) } else { json!({"model": model, "quant": quant}) };
                let answer = self.post("/api/studio/models/pull", body)?;
                Ok(format!("Download queued: {}. Watch it with fllm_models.", answer.get("id").and_then(Value::as_u64).map_or_else(|| "started".to_owned(), |id| format!("id {id}"))))
            }
            "fllm_load" => {
                let model = clean_model(&arg_str(args, "model"))?;
                let quant = arg_str(args, "quant");
                let token = arg_str(args, "confirm_token");
                let current = self.get("/api/studio/status").ok().and_then(|s| s.pointer("/model/name").and_then(Value::as_str).map(str::to_owned)).unwrap_or_default();
                if token.is_empty() {
                    return Ok(plan_answer("load", &model, &quant, &format!("Plan: load {model}{} in the server (currently: {}). The server restarts with it; for a model that is not installed yet, download it first (fllm_install).", if quant.is_empty() { String::new() } else { format!(" (quant {quant})") }, if current.is_empty() { "none" } else { &current })));
                }
                redeem_plan(&token, "load", &model, &quant)?;
                let body = if quant.is_empty() { json!({"model": model}) } else { json!({"model": model, "quant": quant}) };
                let answer = self.post("/api/studio/models/load", body)?;
                Ok(format!("Loading. The server restarts with the new model ({})...", answer.get("status").and_then(Value::as_str).unwrap_or("restarting")))
            }
            "fllm_unload" => {
                let token = arg_str(args, "confirm_token");
                let current = self.get("/api/studio/status").ok().and_then(|s| s.pointer("/model/name").and_then(Value::as_str).map(str::to_owned)).unwrap_or_default();
                if token.is_empty() {
                    return Ok(plan_answer("unload", "", "", &format!("Plan: unload {} (the server restarts without a model).", if current.is_empty() { "the loaded model" } else { &current })));
                }
                redeem_plan(&token, "unload", "", "")?;
                self.post("/api/studio/models/unload", json!({}))?;
                Ok("Unloading. The server restarts without a model.".to_owned())
            }
            "fllm_stop" => {
                let token = arg_str(args, "confirm_token");
                if token.is_empty() {
                    return Ok(plan_answer("stop", "", "", "Plan: stop the fLLM server process (it finishes the reply to this call, then exits)."));
                }
                redeem_plan(&token, "stop", "", "")?;
                let answer = self.post("/admin/exit", json!({}))?;
                Ok(format!("Stopping. {}", answer.get("status").and_then(Value::as_str).unwrap_or("the server exits after this reply")))
            }
            other => Err(format!("there is no engine tool '{other}'")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_are_one_time_and_bound_to_their_arguments() {
        let token = open_plan("install", "qwen3.5:9b", "");
        assert_eq!(redeem_plan(&open_plan("load", "a/b", ""), "load", "a/b", ""), Ok(()));
        assert!(redeem_plan(&token, "install", "other", "").unwrap_err().contains("different plan"), "a token for one model does not run another");
        assert!(redeem_plan(&token, "install", "qwen3.5:9b", "").unwrap_err().contains("already used"), "and it is spent");
        assert!(redeem_plan("nope", "install", "qwen3.5:9b", "").unwrap_err().contains("unknown"));
    }

    #[test]
    fn expired_tokens_are_refused() {
        let token = open_plan("unload", "", "");
        lock(plans()).get_mut(&token).unwrap().expires = Instant::now() - Duration::from_secs(1);
        assert!(redeem_plan(&token, "unload", "", "").unwrap_err().contains("expired"));
    }

    #[test]
    fn log_lines_lose_their_secrets() {
        assert_eq!(scrub_line("api-key=sekret123 shut"), "api-key=••• shut");
        assert_eq!(scrub_line("key-3 connected from 127.0.0.1"), "key-3 connected from 127.0.0.1", "a key id is not a secret");
        assert!(scrub_line("token: xyz").ends_with("•••"));
        assert_eq!(lines_text(&json!({"lines": ["api-key=abc", "plain"]})), "api-key=•••\nplain");
        // the secret shapes the diagnostics redactor names, and the counts that must stay
        assert_eq!(scrub_line("Authorization: Bearer sk-abcdef123456"), "Authorization: Bearer •••");
        assert_eq!(scrub_line("hf_token=hf_abcdef123456"), "hf_token=•••");
        assert_eq!(scrub_line("got sk-livekey12345678 from the hub"), "got ••• from the hub", "a bare key is masked");
        assert_eq!(scrub_line("prompt tokens: 128, completion tokens: 42"), "prompt tokens: 128, completion tokens: 42", "counts are not secrets");
        assert_eq!(scrub_line("max_tokens=512 tokenizer=qwen"), "max_tokens=512 tokenizer=qwen");
        assert_eq!(scrub_line("INFO fllm_rs: model=qwen3 ctx=8192"), "INFO fllm_rs: model=qwen3 ctx=8192", "an ordinary server line stays unchanged");
    }

    #[test]
    fn tool_schemas_are_strict_and_typed() {
        let tools = tool_list();
        assert_eq!(tools.len(), 11);
        for tool in &tools {
            let schema = &tool["inputSchema"];
            assert_eq!(schema["type"], "object", "{} must be an object schema", tool["name"]);
            assert_eq!(schema["additionalProperties"], false, "{} forbids unknown properties", tool["name"]);
            for (prop, spec) in schema["properties"].as_object().unwrap() {
                assert!(spec.get("type").is_some(), "{}.{} needs a type", tool["name"], prop);
                assert!(spec.get("description").is_some(), "{}.{} needs a description", tool["name"], prop);
            }
            for req in schema["required"].as_array().unwrap() {
                assert!(schema["properties"].get(req.as_str().unwrap()).is_some(), "{} requires {} but does not declare it", tool["name"], req);
            }
        }
        let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        for read in READ_TOOLS {
            assert!(names.contains(&read), "{read} is listed");
        }
    }

    #[test]
    fn every_change_tool_is_marked_destructive_and_every_read_is_read_only() {
        // clients ask the user before a destructive tool runs; the hints are that question
        for tool in tool_list() {
            let name = tool["name"].as_str().unwrap();
            let ann = &tool["annotations"];
            assert!(ann.get("readOnlyHint").is_some(), "{name} needs readOnlyHint");
            assert!(ann.get("destructiveHint").is_some(), "{name} needs destructiveHint");
            if READ_TOOLS.contains(&name) {
                assert_eq!(ann["readOnlyHint"], true, "{name} only reads");
                assert_eq!(ann["destructiveHint"], false, "{name} changes nothing");
            } else {
                assert_eq!(ann["readOnlyHint"], false, "{name} changes something");
            }
        }
        let by_name = |n: &str| tool_list().into_iter().find(|t| t["name"] == n).unwrap();
        assert_eq!(by_name("fllm_load")["annotations"]["destructiveHint"], true, "loading replaces the served model");
        assert_eq!(by_name("fllm_unload")["annotations"]["destructiveHint"], true);
        assert_eq!(by_name("fllm_stop")["annotations"]["destructiveHint"], true);
        assert_eq!(by_name("fllm_install")["annotations"]["destructiveHint"], false, "a download only adds files");
    }

    #[test]
    fn a_model_must_be_a_reference_not_a_path() {
        assert_eq!(clean_model("qwen3.5:9b").unwrap(), "qwen3.5:9b");
        assert_eq!(clean_model("owner/repo:Q4_K_M").unwrap(), "owner/repo:Q4_K_M");
        assert!(clean_model("/home/marco/model.gguf").unwrap_err().contains("looks like a path"));
        assert!(clean_model("../secret.gguf").unwrap_err().contains("looks like a path"));
        assert!(clean_model("").unwrap_err().contains("missing"));
        // a Windows drive letter and a folder with one slash that is no Hub reference
        assert!(clean_model(r"C:\\models\\m.gguf").unwrap_err().contains("looks like a path"), "a drive letter names a path");
        assert!(clean_model("a/b/c").unwrap_err().contains("looks like a path"), "more than one slash is no Hub reference");
        assert_eq!(clean_model("Qwen/Qwen3-8B-GGUF:Q4_K_M").unwrap(), "Qwen/Qwen3-8B-GGUF:Q4_K_M", "a Hub reference keeps its one slash");
    }
}
