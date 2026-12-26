//! `fllm-rs monitor`: a live terminal view of a running server, over `GET /v1/telemetry`.
//!
//! Seven views (keys 1-7): Overview, Cards, Requests, Model, Caches, Log, Connect. The terminal
//! handling reuses `launch` (raw mode, key parsing, window size, restore-on-signal), so there is
//! one terminal code path in the binary. Colours are used only when the terminal is not `dumb`,
//! `NO_COLOR` is unset and stdout is a terminal, and they stay readable on light and dark
//! backgrounds (bold/reverse for the selected view, no colour-only information). Request names
//! are pseudonymous server-side ids; prompts are never shown (the telemetry snapshot carries
//! none) and log lines pass through the diagnostics redaction before display.
//!
//! `--once` prints one snapshot (text, or JSON with `--json`) for scripts; the interactive view
//! polls every second, tolerates a lost connection with a "reconnecting" line, and always leaves
//! the terminal in order: the alternate screen is dropped and cooked mode restored on `q`,
//! Ctrl-C, EOF, a panic (the launch panic hook) or a signal (its handler).
use std::collections::VecDeque;
use std::io::{IsTerminal, Write};
use std::time::Duration;

use serde_json::Value;

use crate::launch::{Key, Prompt, TerminalPrompt};

pub const HELP: &str = "usage: fllm-rs monitor [--url http://127.0.0.1:8000] [--api-key KEY] [--once] [--json] [--view NAME] [--interval S]\nWatch a running server: cards, processor, memory, requests, caches, the log and how to connect.\nKeys 1-7 switch the view, r refreshes, q quits. --once prints one snapshot and exits; --json with --once prints the telemetry JSON as received. --view: overview|cards|requests|model|caches|log|connect. The key comes from --api-key or FLLM_API_KEY (a telemetry-only key is enough); NO_COLOR and a dumb terminal turn colour off.";

/// The seven views in key order.
pub const VIEWS: [(&str, &str); 7] = [
    ("overview", "Overview"),
    ("cards", "Cards"),
    ("requests", "Requests"),
    ("model", "Model"),
    ("caches", "Caches"),
    ("log", "Log"),
    ("connect", "Connect"),
];

#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    pub url: String,
    pub api_key: Option<String>,
    pub once: bool,
    pub json: bool,
    pub view: usize,
    pub interval_s: f64,
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

pub fn parse_args(args: &[String]) -> Result<Options, String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        return Err(HELP.to_owned());
    }
    let mut view = 0usize;
    if let Some(v) = arg(args, "--view") {
        let lower = v.to_ascii_lowercase();
        view = VIEWS
            .iter()
            .position(|(id, _)| *id == lower)
            .ok_or_else(|| format!("--view {v} is not one of {}", VIEWS.iter().map(|(id, _)| *id).collect::<Vec<_>>().join(", ")))?;
    }
    let interval_s = arg(args, "--interval").map_or(Ok(1.0), |v| v.parse::<f64>().map_err(|_| "--interval is a number of seconds".to_owned()))?;
    if !(0.2..=60.0).contains(&interval_s) {
        return Err("--interval must be between 0.2 and 60 seconds".into());
    }
    Ok(Options {
        url: arg(args, "--url").unwrap_or_else(|| std::env::var("FLLM_URL").unwrap_or_else(|_| "http://127.0.0.1:8000".into())),
        api_key: arg(args, "--api-key").or_else(|| std::env::var("FLLM_API_KEY").ok()).or_else(|| std::env::var("FLLM_TELEMETRY_KEY").ok()).filter(|k| !k.trim().is_empty()),
        once: args.iter().any(|a| a == "--once"),
        json: args.iter().any(|a| a == "--json"),
        view,
        interval_s,
    })
}

// --------------------------------------------------------------------------------------------------
// Fetching
// --------------------------------------------------------------------------------------------------

fn client() -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(10))
        .connect_timeout(Duration::from_secs(5))
        .build()
        .map_err(|e| format!("cannot build the HTTP client: {e}"))
}

/// One telemetry snapshot. Errors name the route and status; a lost server is an error the
/// interactive loop turns into a reconnecting line, not a crash.
pub fn fetch_snapshot(client: &reqwest::blocking::Client, url: &str, api_key: Option<&str>) -> Result<Value, String> {
    let endpoint = format!("{}/v1/telemetry", url.trim_end_matches('/'));
    let mut req = client.get(&endpoint);
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }
    let resp = req.send().map_err(|e| format!("cannot reach {endpoint}: {e}"))?;
    let status = resp.status();
    let text = resp.text().map_err(|e| format!("reading the telemetry answer failed: {e}"))?;
    if !status.is_success() {
        return Err(format!("the server answered {status}: {}", text.trim().chars().take(300).collect::<String>()));
    }
    serde_json::from_str(&text).map_err(|e| format!("the telemetry answer is not JSON ({e}); is this an fLLM server?"))
}

fn fetch_logs(client: &reqwest::blocking::Client, url: &str, api_key: Option<&str>, lines: usize) -> Result<Vec<String>, String> {
    let endpoint = format!("{}/api/studio/logs?lines={lines}", url.trim_end_matches('/'));
    let mut req = client.get(&endpoint);
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }
    let resp = req.send().map_err(|e| format!("cannot reach the log route: {e}"))?;
    if resp.status() == reqwest::StatusCode::FORBIDDEN {
        return Err("the log route refused this key: a telemetry-only key may read GET /v1/telemetry, not the log".to_owned());
    }
    if !resp.status().is_success() {
        return Err(format!("the log route answered {}", resp.status()));
    }
    let body: Value = resp.json().map_err(|e| format!("the log answer is not JSON: {e}"))?;
    Ok(body["lines"].as_array().map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect()).unwrap_or_default())
}

// --------------------------------------------------------------------------------------------------
// Pure rendering (testable without a terminal)
// --------------------------------------------------------------------------------------------------

/// Whether colour is on: a terminal, not dumb, no NO_COLOR. Colour is never the only carrier
/// of meaning (the selected view is also bold/reversed and its number underlined by position).
pub fn use_colour() -> bool {
    if std::env::var_os("NO_COLOR").is_some() {
        return false;
    }
    if std::env::var("TERM").map(|t| t == "dumb").unwrap_or(false) {
        return false;
    }
    std::io::stdout().is_terminal()
}

fn num(v: &Value) -> String {
    match v {
        Value::Null => "--".into(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else if let Some(f) = n.as_f64() {
                if f.fract() == 0.0 && f.abs() < 1e15 {
                    format!("{}", f as i64)
                } else {
                    format!("{f:.1}")
                }
            } else {
                "--".into()
            }
        }
        _ => "--".into(),
    }
}

fn pct(v: &Value) -> String {
    match v {
        Value::Null => "--".into(),
        Value::Number(n) => match n.as_f64() {
            Some(f) => format!("{f:.0}%"),
            None => "--".into(),
        },
        _ => "--".into(),
    }
}

fn mib(bytes: &Value) -> String {
    match bytes.as_u64() {
        Some(b) => {
            let gib = b as f64 / 1_073_741_824.0;
            if gib >= 10.0 {
                format!("{gib:.1} GiB")
            } else {
                format!("{:.0} MiB", b as f64 / 1_048_576.0)
            }
        }
        None => "--".into(),
    }
}

/// One-line sparkline from block characters; `None` values break the line instead of joining.
/// The scale is the acceptance range of the series: utilisation-like values are acceptance
/// percentages, drawn on a fixed 0..100 scale (40..42 % must look like 40..42 %, not 0..100 %).
pub fn sparkline(values: &[Option<f64>], width: usize) -> String {
    const BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    if values.is_empty() || width == 0 {
        return String::new();
    }
    let present: Vec<f64> = values.iter().flatten().copied().collect();
    if present.is_empty() {
        return " ".repeat(width.min(8));
    }
    // Fixed 0..100 for acceptance-like series (all values inside it); otherwise min..max.
    let in_acceptance = present.iter().all(|v| (0.0..=100.0).contains(v));
    let (lo, span) = if in_acceptance {
        (0.0, 100.0)
    } else {
        let lo = present.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = present.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (lo, if hi > lo { hi - lo } else { 1.0 })
    };
    let start = values.len().saturating_sub(width);
    values[start..]
        .iter()
        .map(|v| match v {
            Some(x) => BLOCKS[(((x - lo) / span) * 7.0).round().clamp(0.0, 7.0) as usize],
            None => '·',
        })
        .collect()
}

/// Truncate to `width` columns (chars), cutting on a char boundary.
fn fit(text: &str, width: usize) -> String {
    if width == 0 {
        return String::new();
    }
    let mut out = String::new();
    for c in text.chars() {
        if out.chars().count() >= width {
            break;
        }
        out.push(c);
    }
    if text.chars().count() > width && width > 1 {
        out.pop();
        out.push('…');
    }
    out
}

fn row(label: &str, value: &str, width: usize) -> String {
    fit(&format!("{label:<22} {value}"), width)
}

/// The header line: views with the active one marked, plus the server address.
fn header_lines(view: usize, url: &str, colour: bool, width: usize) -> Vec<String> {
    let mut tabs = String::new();
    for (i, (_, label)) in VIEWS.iter().enumerate() {
        if i > 0 {
            tabs.push_str("  ");
        }
        if i == view {
            tabs.push_str(&format!("[{} {}]", i + 1, label));
        } else {
            tabs.push_str(&format!("{} {}", i + 1, label));
        }
    }
    if colour {
        // Bold the active tab only; a light background keeps bold readable.
        let active = format!("[{} {}]", view + 1, VIEWS[view].1);
        tabs = tabs.replace(&active, &format!("\x1b[1m{active}\x1b[0m"));
    }
    vec![fit(&tabs, width), fit(&format!("{}  ·  schema {}", url, "v1"), width)]
}

fn unavailable_note(card: &Value) -> Vec<String> {
    card["unavailable"]
        .as_array()
        .map(|a| a.iter().filter_map(Value::as_str).map(|s| format!("    {s}")).collect())
        .unwrap_or_default()
}

/// Render one view. `snap` is the telemetry JSON, `logs` the last log lines (Log view only),
/// `history` the retained samples for sparklines (gpu0 utilisation series).
/// Everything one frame needs.
pub struct Frame<'a> {
    pub view: usize,
    pub snap: &'a Value,
    pub logs: &'a [String],
    pub history: &'a [Value],
    pub url: &'a str,
    pub colour: bool,
    pub width: usize,
    pub height: usize,
    /// Why the Log view is empty (a telemetry-only key may not read the server log).
    pub log_note: Option<&'a str>,
}

pub fn render(frame: &Frame<'_>) -> Vec<String> {
    let (view, snap, logs, history, url, colour, width, height) = (frame.view, frame.snap, frame.logs, frame.history, frame.url, frame.colour, frame.width, frame.height);
    let mut lines = header_lines(view, url, colour, width);
    lines.push(String::new());
    match view {
        0 => render_overview(&mut lines, snap, history, width),
        1 => render_cards(&mut lines, snap, history, width),
        2 => render_requests(&mut lines, snap, width),
        3 => render_model(&mut lines, snap, width),
        4 => render_caches(&mut lines, snap, width),
        5 => render_log(&mut lines, logs, height, width, frame.log_note),
        _ => render_connect(&mut lines, snap, url, width),
    }
    lines.truncate(height.max(1));
    lines
}

fn card_line(card: &Value, history: &[Value], idx: usize, width: usize) -> String {
    let name = card["name"].as_str().unwrap_or("(unknown card)");
    let series: Vec<Option<f64>> = history
        .iter()
        .map(|s| s["gpus"].as_array().and_then(|g| g.get(idx)).and_then(|c| c["utilisation_percent"].as_f64()))
        .collect();
    let spark = if series.iter().any(Option::is_some) { format!(" {}", sparkline(&series, 12)) } else { String::new() };
    fit(
        &format!(
            "{name}  util {}  VRAM {} / {}  {}C  {}W  PCIe x{} gen{}{spark}",
            pct(&card["utilisation_percent"]),
            mib(&card["memory_used_bytes"]),
            mib(&card["memory_total_bytes"]),
            num(&card["temperature_c"]),
            num(&card["power_w"]),
            num(&card["pcie_width"]),
            num(&card["pcie_generation"]),
        ),
        width,
    )
}

fn render_overview(lines: &mut Vec<String>, snap: &Value, history: &[Value], width: usize) {
    let engine = &snap["engine"];
    lines.push(fit(
        &format!(
            "model {}  running {}  waiting {}  {} tok/s out, {} tok/s prompt",
            engine["model"].as_str().unwrap_or("--"),
            num(&engine["requests_running"]),
            num(&engine["requests_waiting"]),
            num(&engine["generated_tokens_per_s"]),
            num(&engine["prompt_tokens_per_s"]),
        ),
        width,
    ));
    lines.push(row("processor", &format!("{} (process {})", pct(&snap["cpu"]["utilisation_percent"]), pct(&snap["cpu"]["process_percent"])), width));
    lines.push(row("memory", &format!("{} used of {} available {}", mib(&snap["memory"]["used_bytes"]), mib(&snap["memory"]["total_bytes"]), mib(&snap["memory"]["available_bytes"])), width));
    lines.push(row("disk reads (this process)", &format!("{} total, {}/s", mib(&snap["disk"]["process_read_bytes_total"]), mib(&snap["disk"]["process_read_bytes_per_s"])), width));
    lines.push(String::new());
    match snap["gpus"].as_array() {
        Some(cards) if !cards.is_empty() => {
            for (i, card) in cards.iter().enumerate() {
                lines.push(card_line(card, history, i, width));
            }
        }
        _ => lines.push(fit("no graphics card sensors reported (CPU only, or NVML/sysfs unavailable)", width)),
    }
    lines.push(String::new());
    lines.push(fit(&format!("speculation acceptance {}  cache hits {}  expert cache {}", num(&engine["speculation"]["acceptance_rate"]), num(&engine["cache_hits"]), if engine["expert_cache"].is_null() { "--" } else { "on" }), width));
    if snap["stale"].as_bool() == Some(true) {
        lines.push(fit(&format!("sample is {}s old (the sampler may be waiting on a driver)", num(&snap["age_s"])), width));
    }
}

fn render_cards(lines: &mut Vec<String>, snap: &Value, history: &[Value], width: usize) {
    match snap["gpus"].as_array() {
        Some(cards) if !cards.is_empty() => {
            for (i, card) in cards.iter().enumerate() {
                lines.push(card_line(card, history, i, width));
                lines.push(row("  clock", &format!("{} MHz graphics, {} MHz memory", num(&card["clock_mhz"]), num(&card["memory_clock_mhz"])), width));
                lines.push(row("  PCIe rate", &format!("{} MB/s rx, {} MB/s tx (link x{} gen{}, max x{} gen{})", num(&card["pcie_rx_mb_s"]), num(&card["pcie_tx_mb_s"]), num(&card["pcie_width"]), num(&card["pcie_generation"]), num(&card["pcie_width_max"]), num(&card["pcie_generation_max"])), width));
                lines.push(row("  power limit", &format!("{} W   driver {}", num(&card["power_limit_w"]), card["driver_version"].as_str().unwrap_or("--")), width));
                for note in unavailable_note(card) {
                    lines.push(fit(&note, width));
                }
                lines.push(String::new());
            }
        }
        _ => lines.push(fit("no graphics card sensors reported", width)),
    }
}

fn render_requests(lines: &mut Vec<String>, snap: &Value, width: usize) {
    let engine = &snap["engine"];
    lines.push(row("running", &num(&engine["requests_running"]), width));
    lines.push(row("waiting", &num(&engine["requests_waiting"]), width));
    lines.push(row("slots total", &num(&engine["max_sequences"]), width));
    lines.push(row("requests since start", &num(&engine["requests_total"]), width));
    lines.push(String::new());
    // Per-request rows ride in the snapshot (`engine.running_slots`): number, state, prompt
    // and generated counts, age and rate. No prompt or answer text is ever sent.
    let running_slots = snap["engine"]["running_slots"].as_array();
    match running_slots {
        Some(slots) if !slots.is_empty() => {
            lines.push(fit("  #  state      prompt  generated  age     tok/s", width));
            for s in slots {
                let slot = s["slot"].as_u64().map_or_else(|| "?".to_owned(), |n| n.to_string());
                lines.push(fit(
                    &format!(
                        "{slot:>3}  {:<10} {:>6} {:>9} {:>5}s {:>7}",
                        s["state"].as_str().unwrap_or("--"),
                        num(&s["prompt_tokens"]),
                        num(&s["generated_tokens"]),
                        format!("{:.0}", s["age_s"].as_f64().unwrap_or(0.0)),
                        num(&s["tokens_per_s"]),
                    ),
                    width,
                ));
            }
        }
        _ => lines.push(fit("no requests are running right now (counts above are the server totals)", width)),
    }
}

fn render_model(lines: &mut Vec<String>, snap: &Value, width: usize) {
    let engine = &snap["engine"];
    lines.push(row("loaded model", engine["loaded_model"].as_str().unwrap_or("--"), width));
    lines.push(row("architecture", engine["model_arch"].as_str().unwrap_or("--"), width));
    lines.push(row("context", &num(&engine["max_context"]), width));
    lines.push(row("max sequences", &num(&engine["max_sequences"]), width));
    lines.push(row("ready", if engine["ready"].as_bool() == Some(true) { "yes" } else { "no" }, width));
    lines.push(row("draining", if engine["draining"].as_bool() == Some(true) { "yes" } else { "no" }, width));
    lines.push(row("uptime", &format!("{:.0} s", engine["uptime_s"].as_f64().unwrap_or(0.0)), width));
    lines.push(String::new());
    let placement = &engine["placement"];
    if placement.is_object() {
        lines.push(row("weight format", placement["weight_format"].as_str().unwrap_or("--"), width));
        if placement["layers_total"].is_number() {
            lines.push(row(
                "layers",
                &format!(
                    "{} on the card, {} on the CPU of {}",
                    num(&placement["layers_on_card"]),
                    num(&placement["layers_on_cpu"]),
                    num(&placement["layers_total"])
                ),
                width,
            ));
        } else if placement["whole_model_on_cpu"].as_bool() == Some(true) {
            lines.push(row("layers", "every layer on the CPU", width));
        } else {
            lines.push(row("layers", "-- (no accelerator placement noted)", width));
        }
        if placement["layers_feed_forward_on_cpu"].as_u64().unwrap_or(0) > 0 || placement["layers_mixer_on_cpu"].as_u64().unwrap_or(0) > 0 {
            lines.push(row(
                "split layers",
                &format!("feed-forward on CPU {}, mixer on CPU {}", num(&placement["layers_feed_forward_on_cpu"]), num(&placement["layers_mixer_on_cpu"])),
                width,
            ));
        }
        if let Some(summary) = placement["summary"].as_str() {
            lines.push(fit(summary, width));
        }
        let kv_used = placement["kv_cache_used_blocks"].as_u64();
        let kv_total = placement["kv_cache_total_blocks"].as_u64();
        match (kv_used, kv_total) {
            (Some(u), Some(total)) if total > 0 => {
                lines.push(row("KV cache blocks", &format!("{u} used of {total} ({:.0}%)", u as f64 * 100.0 / total as f64), width));
            }
            _ => lines.push(row("KV cache blocks", &format!("{} used of {}", num(&placement["kv_cache_used_blocks"]), num(&placement["kv_cache_total_blocks"])), width)),
        }
    } else {
        lines.push(fit("placement: not reported by this server", width));
    }
}

fn render_caches(lines: &mut Vec<String>, snap: &Value, width: usize) {
    let engine = &snap["engine"];
    lines.push(row("output cache hits", &num(&engine["cache_hits"]), width));
    lines.push(row("output cache misses", &num(&engine["cache_misses"]), width));
    lines.push(row("prefix cache hits", &num(&engine["prefix_cache_hits"]), width));
    let spec = &engine["speculation"];
    lines.push(String::new());
    lines.push(fit("speculation", width));
    lines.push(row("  steps", &num(&spec["steps"]), width));
    lines.push(row("  proposed / accepted", &format!("{} / {}", num(&spec["proposed"]), num(&spec["accepted"])), width));
    lines.push(row("  acceptance", &num(&spec["acceptance_rate"]), width));
    lines.push(row("  mean tokens/step", &num(&spec["mean_tokens_per_step"]), width));
    lines.push(row("  speedup estimate", &num(&spec["speedup_estimate"]), width));
    lines.push(String::new());
    lines.push(fit("expert cache", width));
    let ec = &engine["expert_cache"];
    if ec.is_null() {
        lines.push(fit("  (no expert layers stream from the host)", width));
    } else {
        lines.push(row("  mode", ec["mode"].as_str().unwrap_or("--"), width));
        lines.push(row("  resident / budget", &format!("{} / {}", mib(&ec["resident_bytes"]), mib(&ec["budget_bytes"])), width));
        lines.push(row("  hit ratio", &num(&ec["hit_ratio"]), width));
        lines.push(row("  read per token", &format!("{} B", num(&ec["read_bytes_per_token"])), width));
    }
}

fn render_log(lines: &mut Vec<String>, logs: &[String], height: usize, width: usize, note: Option<&str>) {
    if logs.is_empty() {
        lines.push(fit(note.unwrap_or("(no log lines yet, or the log route is unreachable)"), width));
        return;
    }
    let spare = height.saturating_sub(lines.len()).max(1);
    let take = logs.len().min(spare);
    for line in &logs[logs.len() - take..] {
        // Redact before display: the redactor is the diagnostics one (keys, tokens, paths).
        lines.push(fit(&crate::diagnostics::redact_line(line), width));
    }
}

fn render_connect(lines: &mut Vec<String>, snap: &Value, url: &str, width: usize) {
    let base = url.trim_end_matches('/');
    lines.push(row("server", base, width));
    lines.push(row("telemetry", &format!("{base}/v1/telemetry"), width));
    lines.push(row("model", snap["engine"]["model"].as_str().unwrap_or("--"), width));
    lines.push(String::new());
    lines.push(fit("point a coding tool at it (OpenAI-compatible):", width));
    for (tool, _desc) in crate::connect_cli::TOOLS {
        lines.push(fit(&format!("  fllm-rs connect {tool} --url {base}"), width));
    }
    lines.push(String::new());
    lines.push(fit("a telemetry-only key (for this monitor) reads only /v1/telemetry:", width));
    lines.push(fit("  fllm-rs monitor --url <addr> --api-key <key>", width));
}

// --------------------------------------------------------------------------------------------------
// Interactive loop
// --------------------------------------------------------------------------------------------------

struct Screen {
    entered: bool,
}

impl Screen {
    fn enter(&mut self, out: &mut dyn Write) {
        if !self.entered {
            let _ = write!(out, "\x1b[?1049h\x1b[2J\x1b[H");
            let _ = out.flush();
            self.entered = true;
        }
    }
    fn leave(&mut self, out: &mut dyn Write) {
        if self.entered {
            let _ = write!(out, "\x1b[?1049l");
            let _ = out.flush();
            self.entered = false;
        }
    }
}

impl Drop for Screen {
    fn drop(&mut self) {
        let mut stdout = std::io::stdout();
        self.leave(&mut stdout);
    }
}

fn draw(out: &mut dyn Write, lines: &[String], height: usize) {
    let mut buf = String::from("\x1b[H");
    for (i, line) in lines.iter().enumerate() {
        if i > 0 {
            buf.push_str("\r\n");
        }
        buf.push_str(line);
        buf.push_str("\x1b[K");
    }
    for _ in lines.len()..height {
        buf.push_str("\r\n\x1b[K");
    }
    buf.push_str("\x1b[0m");
    let _ = out.write_all(buf.as_bytes());
    let _ = out.flush();
}

/// The interactive monitor. Returns the process exit code.
pub fn run(args: &[String]) -> Result<i32, String> {
    let opts = match parse_args(args) {
        Ok(o) => o,
        Err(e) if e == HELP => {
            println!("{HELP}");
            return Ok(0);
        }
        Err(e) => return Err(e),
    };
    let client = client()?;
    if opts.once {
        let snap = fetch_snapshot(&client, &opts.url, opts.api_key.as_deref())?;
        if opts.json {
            println!("{}", serde_json::to_string_pretty(&snap).unwrap_or_else(|_| snap.to_string()));
            return Ok(0);
        }
        let (w, h) = crate::launch::terminal_size();
        let (logs, log_note) = if opts.view == 5 {
            match fetch_logs(&client, &opts.url, opts.api_key.as_deref(), 200) {
                Ok(v) => (v, None),
                Err(e) => (Vec::new(), Some(e)),
            }
        } else {
            (Vec::new(), None)
        };
        let colour = use_colour() && std::io::stdout().is_terminal();
        for line in render(&Frame { view: opts.view, snap: &snap, logs: &logs, history: std::slice::from_ref(&snap), url: &opts.url, colour, width: w, height: h, log_note: log_note.as_deref() }) {
            println!("{line}");
        }
        return Ok(0);
    }
    run_interactive(&opts, &client)
}


fn run_loop(opts: &Options, client: &reqwest::blocking::Client, prompt: &mut TerminalPrompt, out: &mut dyn Write, colour: bool) -> Result<i32, String> {
    let mut view = opts.view;
    let mut history: VecDeque<Value> = VecDeque::new();
    let mut snap: Option<Value> = None;
    let mut error: Option<String> = None;
    let mut logs: Vec<String> = Vec::new();
    let mut log_note: Option<String> = None;
    let mut next_poll = std::time::Instant::now();
        loop {
            let now = std::time::Instant::now();
            if now >= next_poll {
                match fetch_snapshot(client, &opts.url, opts.api_key.as_deref()) {
                    Ok(s) => {
                        snap = Some(s.clone());
                        error = None;
                        history.push_back(s);
                        while history.len() > 60 {
                            history.pop_front();
                        }
                        if view == 5 {
                            match fetch_logs(client, &opts.url, opts.api_key.as_deref(), 200) {
                                Ok(v) => {
                                    logs = v;
                                    log_note = None;
                                }
                                Err(e) => {
                                    logs = Vec::new();
                                    log_note = Some(e);
                                }
                            }
                        }
                    }
                    Err(e) => {
                        error = Some(e);
                    }
                }
                next_poll = now + Duration::from_secs_f64(opts.interval_s);
            }
            let (w, h) = crate::launch::terminal_size();
            if let Some(s) = &snap {
                let hist: Vec<Value> = history.iter().cloned().collect();
                let mut lines = render(&Frame { view, snap: s, logs: &logs, history: &hist, url: &opts.url, colour, width: w, height: h, log_note: log_note.as_deref() });
                if let Some(e) = &error {
                    lines.push(fit(&format!("connection lost ({e}); reconnecting..."), w));
                }
                draw(out, &lines, h);
            } else if let Some(e) = &error {
                draw(out, &[fit(&format!("cannot reach {}: {e}", opts.url), w), fit("retrying... (q to quit)", w)], h);
            } else {
                draw(out, &[fit("waiting for telemetry...", w)], h);
            }
            // Poll keys with a short timeout so the view redraws on the interval even without input.
            match prompt.key() {
                None => {
                    // EOF on stdin: leave cleanly.
                    return Ok(0);
                }
                Some(Key::CtrlC) | Some(Key::Char('q')) | Some(Key::Escape) => break Ok(0),
                Some(Key::Char(c)) if ('1'..='7').contains(&c) => {
                    view = c as usize - '1' as usize;
                    if view == 5 {
                        match fetch_logs(client, &opts.url, opts.api_key.as_deref(), 200) {
                            Ok(v) => {
                                logs = v;
                                log_note = None;
                            }
                            Err(e) => {
                                logs = Vec::new();
                                log_note = Some(e);
                            }
                        }
                    }
                }
                Some(Key::Char('r')) => {
                    next_poll = std::time::Instant::now();
                }
                Some(_) => {}
            }
            // The key read blocks; redraws happen on the next key or poll. To keep the poll
            // interval honest the loop relies on the fetch at the top when a key arrives.
            std::thread::sleep(Duration::from_millis(50));
        }
    }

fn run_interactive(opts: &Options, client: &reqwest::blocking::Client) -> Result<i32, String> {
    let mut prompt = TerminalPrompt::new();
    let stdout_tty = std::io::stdout().is_terminal();
    let stdin_tty = std::io::stdin().is_terminal();
    // Without a terminal on stdin we cannot read keys: say so and exit instead of blocking.
    if !stdin_tty {
        return Err("the monitor needs a terminal; use --once for scripts".into());
    }
    let colour = use_colour() && stdout_tty;
    let mut screen = Screen { entered: false };
    let _guard = prompt.raw_mode();
    let mut out = std::io::stdout();
    if stdout_tty {
        screen.enter(&mut out);
    }
    let result = run_loop(opts, client, &mut prompt, &mut out, colour);
    screen.leave(&mut out);
    drop(_guard);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Value {
        let mut snap = serde_json::json!({
            "telemetry_version": 1,
            "sampled_at": 1700000000.0,
            "age_s": 0.4,
            "stale": false,
            "gpus": [{
                "index": 0, "vendor": "nvidia", "name": "Fake RTX 4096",
                "utilisation_percent": 87, "memory_used_bytes": 12000000000u64, "memory_total_bytes": 25769803776u64, "memory_free_bytes": 13769803776u64,
                "temperature_c": 71.0, "power_w": 231.5, "power_limit_w": 450.0,
                "clock_mhz": 2610, "memory_clock_mhz": 10501,
                "pcie_generation": 4, "pcie_generation_max": 4, "pcie_width": 16, "pcie_width_max": 16,
                "pcie_rx_mb_s": 2.0, "pcie_tx_mb_s": 1.0, "driver_version": "555.42.02", "unavailable": []
            }],
            "cpu": {"utilisation_percent": 42.0, "process_percent": 300.0, "classes": [], "unavailable": []},
            "memory": {"total_bytes": 16000000000u64, "available_bytes": 9000000000u64, "used_bytes": 7000000000u64, "process_rss_bytes": 900000000u64, "container_limited": false, "unavailable": []},
            "disk": {"process_read_bytes_total": 123456789u64, "process_read_bytes_per_s": 42100000.0, "unavailable": []},
            "engine": {
                "model": "tiny", "loaded_model": "tiny", "model_arch": "llama", "max_context": 256, "max_sequences": 4,
                "ready": true, "draining": false, "uptime_s": 12.0,
                "requests_running": 1, "requests_waiting": 0, "requests_total": 3,
                "prompt_tokens_total": 10, "generated_tokens_total": 5,
                "generated_tokens_per_s": 12.3, "prompt_tokens_per_s": 40.0,
                "cache_hits": 2, "cache_misses": 1, "prefix_cache_hits": 1,
                "speculation": {"steps": 2, "proposed": 8, "accepted": 6, "emitted": 8, "acceptance_rate": 0.75, "mean_accepted_length": 3.0, "mean_tokens_per_step": 4.0, "speedup_estimate": 1.5},
                "expert_cache": null
            },
            "running_slots": [
                {"slot": 0, "state": "running", "prompt_tokens": 512, "generated_tokens": 128, "age_s": 3.2, "tokens_per_s": 40.0},
                {"slot": 1, "state": "waiting", "prompt_tokens": 64, "generated_tokens": 0, "age_s": 0.5, "tokens_per_s": 0.0}
            ],
            "placement": {"mode": "device", "device": "Fake RTX", "backend": "cuda", "layers_total": 32, "layers_on_card": 32, "layers_on_cpu": 0, "layers_feed_forward_on_cpu": 0, "layers_mixer_on_cpu": 0, "whole_model_on_cpu": false, "summary": null, "weight_format": "Q4_K_M", "kv_cache_used_blocks": 10, "kv_cache_total_blocks": 100}
        });
        // The rows and the placement live inside the engine object in a real snapshot.
        let slots = snap["running_slots"].take();
        let placement = snap["placement"].take();
        snap["engine"]["running_slots"] = slots;
        snap["engine"]["placement"] = placement;
        snap
    }

    #[test]
    fn every_view_renders_at_80_columns_without_overflowing() {
        let snap = fixture();
        for view in 0..7 {
            for width in [80usize, 40, 24] {
                let lines = render(&Frame { view, snap: &snap, logs: &["log line one".to_string()], history: std::slice::from_ref(&snap), url: "http://127.0.0.1:8000", colour: false, width, height: 24, log_note: None });
                assert!(!lines.is_empty(), "view {view} width {width}");
                for line in &lines {
                    assert!(line.chars().count() <= width, "view {view} width {width}: {line:?}");
                }
            }
        }
    }

    #[test]
    fn the_overview_shows_the_card_and_never_a_prompt() {
        let snap = fixture();
        let text = render(&Frame { view: 0, snap: &snap, logs: &[], history: std::slice::from_ref(&snap), url: "http://127.0.0.1:8000", colour: false, width: 80, height: 24, log_note: None }).join("\n");
        assert!(text.contains("Fake RTX 4096"), "{text}");
        assert!(text.contains("tiny"), "{text}");
        assert!(!text.contains("prompt text") && !text.contains("user"), "{text}");
    }

    #[test]
    fn sparklines_keep_gaps_instead_of_joining_them() {
        let s = sparkline(&[Some(0.0), None, Some(100.0)], 3);
        assert_eq!(s.chars().count(), 3);
        assert!(s.contains('·'), "a missing sample is a gap: {s}");
        assert_eq!(sparkline(&[], 5), "");
    }

    #[test]
    fn parse_args_defaults_and_validation() {
        let o = parse_args(&[]).unwrap();
        assert_eq!(o.url, "http://127.0.0.1:8000");
        assert_eq!(o.view, 0);
        let o = parse_args(&["--once".into(), "--json".into(), "--view".into(), "cards".into()]).unwrap();
        assert!(o.once && o.json);
        assert_eq!(o.view, 1);
        assert!(parse_args(&["--view".into(), "bogus".into()]).is_err());
        assert!(parse_args(&["--interval".into(), "0".into()]).is_err());
    }

    #[test]
    fn the_requests_view_shows_the_slot_rows() {
        let snap = fixture();
        let text = render(&Frame { view: 2, snap: &snap, logs: &[], history: &[], url: "http://127.0.0.1:8000", colour: false, width: 80, height: 24, log_note: None }).join("\n");
        assert!(text.contains("running"), "{text}");
        assert!(text.contains("512"), "{text}");
        assert!(text.contains("generated"), "{text}");
        assert!(!text.contains("no per-request rows"), "{text}");
    }

    #[test]
    fn the_model_view_shows_placement_not_a_detour() {
        let snap = fixture();
        let text = render(&Frame { view: 3, snap: &snap, logs: &[], history: &[], url: "http://127.0.0.1:8000", colour: false, width: 80, height: 24, log_note: None }).join("\n");
        assert!(text.contains("Q4_K_M"), "{text}");
        assert!(text.contains("32 on the card"), "{text}");
        assert!(text.contains("KV cache"), "{text}");
        assert!(!text.contains("doctor --gpu"), "{text}");
    }

    #[test]
    fn sparklines_use_a_fixed_hundred_percent_scale() {
        // 40..42 % must stay in the lower-middle of the blocks, not stretch over the height.
        let flat = sparkline(&[Some(40.0), Some(41.0), Some(42.0)], 3);
        let chars: Vec<char> = flat.chars().collect();
        assert!(chars.iter().all(|c| *c == '▄' || *c == '▅'), "40..42% on a 0..100 scale: {flat:?}");
        assert_eq!(sparkline(&[Some(100.0)], 1), "█");
        assert_eq!(sparkline(&[Some(0.0)], 1), "▁");
    }

    #[test]
    fn the_log_view_names_a_telemetry_key_refusal() {
        let snap = fixture();
        let text = render(&Frame { view: 5, snap: &snap, logs: &[], history: &[], url: "http://127.0.0.1:8000", colour: false, width: 80, height: 24, log_note: Some("the log route refused this key: a telemetry-only key may read GET /v1/telemetry, not the log") }).join("\n");
        assert!(text.contains("telemetry-only key"), "{text}");
    }

    #[test]
    fn a_null_sensor_renders_as_dashes_not_zero() {
        let mut snap = fixture();
        snap["gpus"][0]["temperature_c"] = Value::Null;
        snap["gpus"][0]["unavailable"] = serde_json::json!(["temperature_c: NVML returned 6"]);
        let text = render(&Frame { view: 1, snap: &snap, logs: &[], history: &[], url: "http://127.0.0.1:8000", colour: false, width: 100, height: 24, log_note: None }).join("\n");
        assert!(text.contains("--"), "{text}");
        assert!(text.contains("temperature_c: NVML returned 6"), "{text}");
    }
}
