//! Expert streaming for mixture-of-experts models that do not fit in memory (see docs/moe-streaming.md).
//!
//! The weights of a model file are memory-mapped, so a model of any size starts at once and an expert is read from the file when a token
//! first routes to it. What this module adds on top of that is policy and measurement:
//!
//! * a **budget** for the host memory that expert weights may occupy (`--expert-cache-mb`, by default derived from the free memory and the
//!   cgroup limit): experts beyond it are dropped from memory, least recently used first, and the hottest experts (by a decayed
//!   per-layer activation count) are pinned and never dropped;
//! * **read-ahead**: once the router of a layer has chosen its experts, all of them are requested from the file at once (a deep queue
//!   instead of one page fault at a time), and a background thread requests the experts the *next* layer is expected to use, predicted
//!   from the experts that layer used for the previous token;
//! * **statistics**: how many routed experts were already in memory, how many bytes had to be read, how good the prediction was.
//!
//! The expert bytes themselves are never copied or changed: a [`LayerTable`] only knows the address ranges of the experts inside the
//! mapping and gives the operating system hints (`os.rs`), so the output of the model does not depend on the budget. A batch of tokens
//! routes to the union of the experts of its tokens, which is what `on_route` receives, so many conversations in one batch work like one.

mod os;

use fllm_gguf_probe::TensorBytes;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{mpsc, Arc, Mutex, OnceLock, Weak};

pub use os::disk_read_bytes;

/// Drop the pages of a memory-mapped weight from memory after a copy of it went to a device that shares the host's RAM (an integrated GPU): the
/// copy and the file pages would otherwise both stay resident. Only pages that lie completely inside `bytes` are dropped; a later read of the range
/// returns the same bytes (read from the file again). Linux: `MADV_PAGEOUT`; Windows: the pages leave the working set (and become standby
/// pages the system reclaims first); macOS: no effect. Returns whether the system call was made.
pub fn release_mapped_pages(bytes: &TensorBytes) -> bool {
    bytes.is_mapped() && os::evict(bytes.as_ptr() as usize, bytes.len())
}

/// More rows than this in one routing call are a prompt batch, not decoding: they warm the statistics only a little and are not
/// used to predict the next layer.
const BULK_ROWS: usize = 24;
/// Fraction of the budget that the pinned (hottest) experts may take; the rest is the window of recently used experts.
const PIN_FRACTION: f64 = 0.8;
/// Statistics are rebalanced (hot set recomputed, counts decayed) every this many forward passes.
const REBALANCE_TICKS: u64 = 32;
/// An expert counts as resident when at least this share of its pages is in memory (the full bitmap, one `mincore`
/// call per part; the share tolerates the neighbours a shared page belongs to).
const RESIDENT_SHARE: f64 = 0.9;
/// Smallest automatic budget.
const MIN_AUTO_BUDGET: u64 = 128 << 20;

/// How much host memory expert weights may take.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Budget {
    /// From the free memory of the machine and the limit of its cgroup.
    Auto,
    /// This many bytes.
    Bytes(u64),
    /// No cache layer at all: the experts are plain memory-mapped weights (what earlier versions did).
    Off,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub budget: Budget,
    /// Read ahead the predicted experts of the next layer in the background. Off by default: on the drive it was measured on only about 30 %
    /// of the experts it requested were then used, and it did not make decoding faster.
    pub prefetch: bool,
    /// Request the experts of the current layer from the file as soon as the router has chosen them, instead of faulting them in page
    /// by page while they are computed. Off by default: no measurable gain on the NVMe drive it was tried on.
    pub demand: bool,
    /// Drop experts from memory to stay within an explicit budget, and pin the hottest ones. An automatic budget is never enforced this
    /// way: the operating system already drops the least recently used pages when memory runs short, and doing it earlier measured slower.
    pub evict: bool,
    /// Turn the operating system's own read-ahead off for expert weights when they do not fit in memory. Off by default: measured on an NVMe
    /// drive it halves the speed, because the faults of the compute threads then read 4 KiB at a time.
    pub random_access: bool,
    /// Fill the page cache at start in the background, in large sequential pieces, up to the budget.
    pub warm_start: bool,
    /// How lookup-table rows are read (see `TableMode`).
    pub table: TableMode,
    /// How cold expert ranges are read (see `ExpertRead`); the one switch for experts. `FLLM_EXPERT_QUEUE=1` and
    /// `FLLM_EXPERT_SEQUENTIAL=1` are the old spellings of `direct` and `sequential` here.
    pub experts: ExpertRead,
    /// Run the background work on the calling thread (tests).
    pub inline: bool,
}

impl Options {
    /// Cold experts go through the deep queue (`--expert-io direct`).
    pub fn queue(&self) -> bool {
        matches!(self.experts, ExpertRead::Direct)
    }
    /// Expert ranges get sequential read-ahead advice (`--expert-io sequential`).
    pub fn sequential(&self) -> bool {
        matches!(self.experts, ExpertRead::Sequential)
    }
}

impl Default for Options {
    fn default() -> Self {
        Self { budget: Budget::Auto, prefetch: false, demand: false, evict: true, random_access: false, warm_start: false, table: TableMode::Auto, experts: ExpertRead::Auto, inline: false }
    }
}

/// How the rows of a large lookup table (n-gram table, token embedding with its own head) are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableMode {
    /// Choose by measured facts at load: keep the mapping when the table fits, direct reads (with a hot-row cache) when
    /// it does not fit and the startup probe measured them fast enough, otherwise the page cache. Never a RAM copy.
    Auto,
    /// Rows faulted in through the page cache (the behaviour before this module).
    Cached,
    /// Rows read past the page cache, several in flight, frequent rows cached in RAM.
    Direct,
    /// The whole table copied into RAM at load (user choice only; auto never does this).
    Ram,
}

impl TableMode {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(TableMode::Auto),
            "cached" | "mmap" | "pagecache" => Ok(TableMode::Cached),
            "direct" | "unbuffered" => Ok(TableMode::Direct),
            "ram" | "resident" => Ok(TableMode::Ram),
            other => Err(format!("invalid table io mode '{other}' (use auto, cached, direct, ram)")),
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            TableMode::Auto => "auto",
            TableMode::Cached => "cached",
            TableMode::Direct => "direct",
            TableMode::Ram => "ram",
        }
    }
}

/// How cold expert ranges are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertRead {
    /// Direct queued reads for cold ranges when the layer is known; faults for everything else.
    Auto,
    /// Page faults only (the behaviour before this module).
    Faults,
    /// Direct queued reads for every cold range.
    Direct,
    /// Sequential read-ahead advice on mapped expert ranges, no direct reads.
    Sequential,
}

impl ExpertRead {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(ExpertRead::Auto),
            "faults" | "mmap" => Ok(ExpertRead::Faults),
            "direct" | "queue" => Ok(ExpertRead::Direct),
            "sequential" | "seq" => Ok(ExpertRead::Sequential),
            other => Err(format!("invalid expert io mode '{other}' (use auto, faults, direct, sequential)")),
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            ExpertRead::Auto => "auto",
            ExpertRead::Faults => "faults",
            ExpertRead::Direct => "direct",
            ExpertRead::Sequential => "sequential",
        }
    }
}

static OPTIONS: Mutex<Option<Options>> = Mutex::new(None);
thread_local! {
    static OVERRIDE: std::cell::RefCell<Option<Options>> = const { std::cell::RefCell::new(None) };
}

/// Parse `auto`, `off`, a number of MiB, or a number with a suffix (`512M`, `8G`, `8GiB`, `1.5G`).
pub fn parse_budget(text: &str) -> Result<Budget, String> {
    let t = text.trim().to_ascii_lowercase();
    match t.as_str() {
        "auto" | "" => return Ok(Budget::Auto),
        "off" | "none" | "disabled" => return Ok(Budget::Off),
        _ => {}
    }
    let split = t.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(t.len());
    let (number, unit) = t.split_at(split);
    let n: f64 = number.parse().map_err(|_| format!("invalid expert cache size '{text}' (use auto, off, or a size such as 4096, 512M, 8G)"))?;
    let mib = match unit.trim() {
        "" | "m" | "mb" | "mib" => 1.0,
        "g" | "gb" | "gib" => 1024.0,
        "k" | "kb" | "kib" => 1.0 / 1024.0,
        "t" | "tb" | "tib" => 1024.0 * 1024.0,
        _ => return Err(format!("invalid expert cache size '{text}' (use auto, off, or a size such as 4096, 512M, 8G)")),
    };
    if !n.is_finite() || n < 0.0 {
        return Err(format!("invalid expert cache size '{text}'"));
    }
    Ok(Budget::Bytes((n * mib * 1048576.0) as u64))
}

/// Set the options the models loaded from now on use (`--expert-cache-mb`).
pub fn configure(options: Options) {
    *OPTIONS.lock().unwrap_or_else(|e| e.into_inner()) = Some(options);
}

/// Run `f` with other options for the models loaded on this thread (tests).
pub fn with_options<R>(options: Options, f: impl FnOnce() -> R) -> R {
    let previous = OVERRIDE.with(|o| o.replace(Some(options)));
    let result = f();
    OVERRIDE.with(|o| *o.borrow_mut() = previous);
    result
}

/// The options in force: the thread override, else `configure`, else the environment (`FLLM_EXPERT_CACHE_MB`; `FLLM_EXPERT_PREFETCH=0`,
/// `FLLM_EXPERT_EVICT=0` switches eviction off, `FLLM_EXPERT_DEMAND=1`, `FLLM_EXPERT_PREFETCH=1` and `FLLM_EXPERT_RANDOM_ACCESS=1` switch read-ahead on), else the defaults.
pub fn options() -> Options {
    if let Some(o) = OVERRIDE.with(|o| o.borrow().clone()) {
        return o;
    }
    if let Some(o) = OPTIONS.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        return o;
    }
    let mut o = Options::default();
    if let Some(Ok(b)) = std::env::var("FLLM_EXPERT_CACHE_MB").ok().map(|v| parse_budget(&v)) {
        o.budget = b;
    }
    let off = |name: &str| std::env::var(name).is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
    o.prefetch = std::env::var("FLLM_EXPERT_PREFETCH").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"));
    o.demand = std::env::var("FLLM_EXPERT_DEMAND").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"));
    o.evict = !off("FLLM_EXPERT_EVICT");
    o.random_access = std::env::var("FLLM_EXPERT_RANDOM_ACCESS").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"));
    let on = |name: &str| std::env::var(name).is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"));
    if on("FLLM_EXPERT_QUEUE") {
        o.experts = ExpertRead::Direct;
    }
    if on("FLLM_EXPERT_SEQUENTIAL") {
        o.experts = ExpertRead::Sequential;
    }
    o.warm_start = on("FLLM_EXPERT_WARM_START");
    if let Ok(v) = std::env::var("FLLM_TABLE_IO") {
        if let Ok(m) = TableMode::parse(&v) {
            o.table = m;
        }
    }
    if let Ok(v) = std::env::var("FLLM_EXPERT_IO") {
        if let Ok(m) = ExpertRead::parse(&v) {
            o.experts = m;
        }
    }
    o
}

/// When routing last ran (milliseconds since an arbitrary epoch from `Instant`). Background fills (the warm
/// start) give way to requests: while routing ran within the last `REQUEST_QUIET_MS`, the fill pauses.
static LAST_ROUTE_MS: AtomicU64 = AtomicU64::new(0);
const REQUEST_QUIET_MS: u64 = 50;

/// Whether a request was routed very recently (`on_route` stamps it). Background work polls this and pauses,
/// so requests are read first.
pub fn request_active() -> bool {
    let last = LAST_ROUTE_MS.load(Relaxed);
    if last == 0 {
        return false;
    }
    let now = route_epoch().elapsed().as_millis() as u64;
    now.saturating_sub(last) < REQUEST_QUIET_MS
}

fn route_epoch() -> std::time::Instant {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    *EPOCH.get_or_init(std::time::Instant::now)
}

fn stamp_route() {
    LAST_ROUTE_MS.store(route_epoch().elapsed().as_millis() as u64, Relaxed);
}

/// `FLLM_EXPERT_TRACE=FILE`: one line `tick layer rows e1,e2,...` for every routing event (to replay policies offline).
fn trace(layer: usize, tick: u64, rows: usize, active: &[usize]) {
    use std::io::Write;
    static FILE: OnceLock<Option<Mutex<std::io::BufWriter<std::fs::File>>>> = OnceLock::new();
    let file = FILE.get_or_init(|| std::env::var_os("FLLM_EXPERT_TRACE").and_then(|p| std::fs::File::create(p).ok()).map(|f| Mutex::new(std::io::BufWriter::new(f))));
    if let Some(f) = file {
        let mut f = f.lock().unwrap_or_else(|e| e.into_inner());
        let list: Vec<String> = active.iter().map(usize::to_string).collect();
        let _ = writeln!(f, "{tick} {layer} {rows} {}", list.join(","));
        let _ = f.flush();
    }
}

/// Sequential read-ahead advice for a mapped range (`MADV_SEQUENTIAL`): the kernel reads ahead in large pieces instead of
/// faulting one page at a time. Used by the startup fill and by the sequential expert mode.
pub fn sequential_advice(ptr: usize, len: usize) -> bool {
    len > 0 && os::sequential(ptr, len)
}

/// Ask the operating system to read a range of a mapped file ahead (the dense weights of a model that does not fit in memory).
pub fn will_need(bytes: &[u8]) {
    if !bytes.is_empty() {
        os::will_need(bytes.as_ptr() as usize, bytes.len());
    }
}

/// Turn the operating system's read-ahead off for a memory-mapped gather table (token or n-gram embedding) that is larger than this: a
/// token reads a few rows spread over the table, and a fault would otherwise read the 128 KiB (Linux default) around every row, which at
/// tens of rows per token costs megabytes of storage reads and pushes the experts out of the page cache of a machine that is short of
/// memory. A table that is smaller stays cached after a short time anyway.
const RANDOM_ACCESS_TABLE_BYTES: usize = 64 << 20;

/// One `mincore` call (Windows: one working-set query) over the whole range: one byte per page, 1 when resident.
/// `None` means the answer is unknown; callers treat that as resident, so an unknown range is never re-read.
/// The cost is one byte of output per page, counted by the caller when it matters.
pub fn resident_bitmap(ptr: usize, len: usize) -> Option<Vec<u8>> {
    if len == 0 {
        return Some(Vec::new());
    }
    os::resident_bitmap(ptr, len)
}

/// The missing page runs of a range: `(byte offset inside the range's page-rounded span, byte length)`, merged over
/// consecutive cold pages. The offset is relative to the page-rounded start (the span `resident_bitmap` rounded
/// outward to), so `file_offset_of_part + ptr - rounded_start + run_offset` is the file offset; callers that only
/// have the part offset must subtract the rounding (`ptr % page`). An unknown residency (`None`) or a fully resident
/// range gives no runs, so nothing is read for them.
pub fn missing_runs(ptr: usize, len: usize) -> Vec<(usize, usize)> {
    let Some(bitmap) = resident_bitmap(ptr, len) else { return Vec::new() };
    let page = os::page_size();
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (i, &b) in bitmap.iter().enumerate() {
        if b == 0 {
            let at = i * page;
            match out.last_mut() {
                Some(last) if last.0 + last.1 == at => last.1 += page,
                _ => out.push((at, page)),
            }
        }
    }
    out
}

/// `MADV_RANDOM` for the rows of a large gather table (see `RANDOM_ACCESS_TABLE_BYTES`); nothing for a table that is not file data, and
/// nothing where the platform has no such hint. `FLLM_TABLE_READAHEAD=1` keeps the default read-ahead (for comparisons).
pub fn gather_table(bytes: &fllm_gguf_probe::TensorBytes) {
    if bytes.is_mapped() && bytes.len() >= RANDOM_ACCESS_TABLE_BYTES && !std::env::var("FLLM_TABLE_READAHEAD").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true")) {
        os::random_access(bytes.as_ptr() as usize, bytes.len());
    }
}

/// Memory the machine can give to cached file data: the available physical memory, and under a cgroup memory limit (containers,
/// `systemd-run -p MemoryMax=`) what that limit leaves besides the anonymous memory in use.
pub fn effective_available_bytes() -> u64 {
    let host = crate::devices::host_free_memory_bytes();
    match cgroup_headroom() {
        Some(h) if host > 0 => host.min(h),
        Some(h) => h,
        None => host,
    }
}

#[cfg(target_os = "linux")]
fn cgroup_headroom() -> Option<u64> {
    let own = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    cgroup_memory_limit_and_headroom(&own, std::path::Path::new("/sys/fs/cgroup")).and_then(|(_, headroom)| headroom)
}

#[cfg(not(target_os = "linux"))]
fn cgroup_headroom() -> Option<u64> {
    None
}

/// The cgroup path entries of this process, from `/proc/self/cgroup`: v2 has one `0::/path`
/// line, v1 one `N:memory:/path` line per controller. Returns (v2 path, v1 memory path).
#[cfg(target_os = "linux")]
pub fn cgroup_paths(proc_cgroup: &str) -> (Option<String>, Option<String>) {
    let mut v2 = None;
    let mut v1 = None;
    for line in proc_cgroup.lines() {
        if let Some(p) = line.strip_prefix("0::") {
            v2 = Some(p.trim().trim_start_matches('/').to_owned());
        } else if let Some(rest) = line.splitn(3, ':').nth(2) {
            // `N:memory:/path`: the controllers of entry N include memory (also in combined lines).
            let controllers = line.split(':').nth(1).unwrap_or("");
            if controllers.split(',').any(|c| c == "memory") {
                v1 = Some(rest.trim().trim_start_matches('/').to_owned());
            }
        }
    }
    (v2, v1)
}

/// Memory limit and headroom of this process's cgroup, read by walking from the process's
/// own directory up to the cgroup root. v2: `memory.max` (`max` = unlimited) minus the
/// pinned accounting of `memory.stat`; v1: `memory.limit_in_bytes` (sentinel near 2^63 =
/// unlimited) beside `memory.stat`. `None` when unlimited or unreadable.
#[cfg(target_os = "linux")]
pub fn cgroup_memory_limit_and_headroom(proc_cgroup: &str, cgroup_root: &std::path::Path) -> Option<(u64, Option<u64>)> {
    let (v2, v1) = cgroup_paths(proc_cgroup);
    // The accounting shared with the telemetry sampler: anon + kernel stack + slab + page
    // tables + sockets are the bytes the kernel will not reclaim for us.
    let pinned = |stat: &str| -> u64 {
        let get = |key: &str| stat.lines().find_map(|l| l.strip_prefix(key).and_then(|r| r.trim().parse::<u64>().ok())).unwrap_or(0);
        get("anon ") + get("kernel_stack ") + get("slab ") + get("pagetables ") + get("sock ")
    };
    let mut best: Option<(u64, Option<u64>)> = None;
    let consider = |limit: u64, headroom: Option<u64>, best: &mut Option<(u64, Option<u64>)>| {
        if limit == 0 {
            return;
        }
        let better = match best {
            None => true,
            Some((l, _)) => limit < *l,
        };
        if better {
            *best = Some((limit, headroom));
        }
    };
    if let Some(path) = &v2 {
        let mut dir = Some(cgroup_root.join(path));
        while let Some(d) = dir {
            if !d.starts_with(cgroup_root) {
                break;
            }
            if let Some(v) = std::fs::read_to_string(d.join("memory.max")).ok().and_then(|t| t.trim().parse::<u64>().ok()) {
                let stat = std::fs::read_to_string(d.join("memory.stat")).unwrap_or_default();
                consider(v, Some(v.saturating_sub(pinned(&stat))), &mut best);
            }
            dir = d.parent().map(|p| p.to_path_buf());
        }
    }
    if let Some(path) = &v1 {
        let mut dir = Some(cgroup_root.join(path));
        while let Some(d) = dir {
            if !d.starts_with(cgroup_root) {
                break;
            }
            if let Some(v) = std::fs::read_to_string(d.join("memory.limit_in_bytes")).ok().and_then(|t| t.trim().parse::<u64>().ok()) {
                if v < (1u64 << 62) {
                    let stat = std::fs::read_to_string(d.join("memory.stat")).unwrap_or_default();
                    consider(v, Some(v.saturating_sub(pinned(&stat))), &mut best);
                }
            }
            dir = d.parent().map(|p| p.to_path_buf());
        }
    }
    best
}

#[cfg(not(target_os = "linux"))]
pub fn cgroup_paths(_proc_cgroup: &str) -> (Option<String>, Option<String>) {
    (None, None)
}

#[cfg(not(target_os = "linux"))]
pub fn cgroup_memory_limit_and_headroom(_proc_cgroup: &str, _cgroup_root: &std::path::Path) -> Option<(u64, Option<u64>)> {
    None
}

#[derive(Default)]
struct Stats {
    /// Forward passes seen by the first expert layer, and the rows they carried.
    passes: AtomicU64,
    rows: AtomicU64,
    /// Experts the routers chose (all layers, all rows' union per layer) and their bytes.
    activations: AtomicU64,
    activated_bytes: AtomicU64,
    /// Chosen experts that were probed for residency, how many of them were in memory, and the bytes of the probed ones / those missing.
    probed: AtomicU64,
    probe_hits: AtomicU64,
    probed_bytes: AtomicU64,
    missing_bytes: AtomicU64,
    /// Read-ahead of the next layer: experts requested because they were not in memory, bytes, and how many of them the layer then used.
    prefetch_issued: AtomicU64,
    prefetch_bytes: AtomicU64,
    prefetch_useful: AtomicU64,
    prefetch_wasted: AtomicU64,
    /// Experts requested at routing time because they were not in memory (their reads overlap the computation of the first ones).
    demand_issued: AtomicU64,
    /// Cold expert ranges read with the deep queue (direct reads), and their bytes.
    queued_issued: AtomicU64,
    queued_bytes: AtomicU64,
    /// Queued reads that failed (counted; the first is reported once, then the compute faults as before).
    queue_errors: AtomicU64,
    /// Ranges skipped because they were already resident (no read issued).
    queued_skipped: AtomicU64,
    /// Startup fill: bytes and blocks brought in before the first request.
    warm_bytes: AtomicU64,
    warm_blocks: AtomicU64,
    /// Startup fill progress so far (verified resident bytes), updated per piece so a busy server still shows how far it got.
    warm_progress: AtomicU64,
    /// Milliseconds the startup fill spent paused for requests.
    warm_paused_ms: AtomicU64,
    evicted_experts: AtomicU64,
    evicted_bytes: AtomicU64,
}

/// The sizes the cache works with, fixed by `ExpertCache::finalize`.
#[derive(Clone, Debug)]
pub struct Plan {
    /// Bytes of expert weights that stay in host memory (experts on a device are not counted).
    pub expert_bytes: u64,
    pub budget: u64,
    /// The budget came from the free memory, not from the user.
    pub automatic: bool,
    /// Experts do not all fit: they are read from the file again and again.
    pub streaming: bool,
    /// The cache drops experts itself to stay within the budget (an explicit budget that is smaller than the experts).
    pub enforce: bool,
    pub layers: usize,
    /// Bytes of the experts one token uses in all those layers (average expert size x experts per token x layers).
    pub active_bytes_per_token: u64,
    pub class: &'static str,
}

impl Plan {
    /// Share of the experts that fit in the budget.
    pub fn coverage(&self) -> f64 {
        if self.expert_bytes == 0 {
            1.0
        } else {
            (self.budget as f64 / self.expert_bytes as f64).min(1.0)
        }
    }
    /// Expected bytes read from the file per token when routing is uniform over the experts.
    pub fn cold_bytes_per_token(&self) -> u64 {
        (self.active_bytes_per_token as f64 * (1.0 - self.coverage())) as u64
    }
    pub fn describe(&self) -> String {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        if !self.streaming {
            return format!(
                "MoE experts: {:.1} GiB in {} layers fit in memory (cache budget {:.1} GiB{}), speed class: {}",
                gib(self.expert_bytes),
                self.layers,
                gib(self.budget),
                if self.automatic { ", automatic" } else { "" },
                self.class
            );
        }
        format!(
            "MoE expert streaming: {:.1} GiB of experts in {} layers, cache budget {:.1} GiB{} ({:.0} % of the experts); a token uses {:.0} MiB of experts, \
             up to {:.0} MiB of it is read from storage per token (uniform routing, cold cache); speed class: {}",
            gib(self.expert_bytes),
            self.layers,
            gib(self.budget),
            if self.automatic { ", automatic" } else if self.enforce { ", enforced" } else { "" },
            self.coverage() * 100.0,
            self.active_bytes_per_token as f64 / 1048576.0,
            self.cold_bytes_per_token() as f64 / 1048576.0,
            self.class
        )
    }
}

fn speed_class(streaming: bool, coverage: f64) -> &'static str {
    if !streaming {
        "in-memory"
    } else if coverage >= 0.75 {
        "mostly cached"
    } else if coverage >= 0.30 {
        "streaming"
    } else {
        "disk-bound"
    }
}

enum Job {
    Prefetch { table: Arc<LayerTable>, experts: Vec<u16>, tick: u64 },
    /// Read every cold range of this layer's routed experts together with a deep queue, before they are used.
    QueueLayer { table: Arc<LayerTable>, experts: Vec<u16>, tick: u64 },
    Evict,
    Rebalance,
    /// Answered when every job queued before it is done (tests).
    Barrier(mpsc::Sender<()>),
}

struct Core {
    label: String,
    opts: Options,
    tick: AtomicU64,
    plan: OnceLock<Plan>,
    /// The expert layers in order of registration (ring order of the read-ahead).
    layers: Mutex<Vec<Weak<LayerTable>>>,
    tx: Mutex<Option<mpsc::Sender<Job>>>,
    resident_bytes: AtomicU64,
    hot_bytes: AtomicU64,
    stats: Stats,
    /// `/proc/self/io` read counter when the cache was finalized.
    read_base: AtomicU64,
    /// (mapping base address, file path, file length) of every shard, set once by the decoder at load.
    files: Mutex<Vec<(usize, std::path::PathBuf, u64)>>,
    direct: Mutex<Option<crate::direct_read::Mode>>,
    /// Set when the cache is dropped (or a request is cancelled): background reads stop issuing new blocks.
    cancel: Arc<AtomicBool>,
    warm_handle: Mutex<Option<std::thread::JoinHandle<()>>>,
}

/// Cheap handle kept by the decoder; dropping it ends the background thread.
pub struct ExpertCache {
    core: Arc<Core>,
}

static REGISTRY: Mutex<Vec<Weak<Core>>> = Mutex::new(Vec::new());

impl ExpertCache {
    /// `None` when the cache layer is switched off (`--expert-cache-mb off`).
    pub fn new(label: &str) -> Option<Self> {
        let opts = options();
        if opts.budget == Budget::Off {
            return None;
        }
        let core = Arc::new(Core {
            label: label.to_owned(),
            opts,
            tick: AtomicU64::new(0),
            plan: OnceLock::new(),
            layers: Mutex::new(Vec::new()),
            tx: Mutex::new(None),
            resident_bytes: AtomicU64::new(0),
            hot_bytes: AtomicU64::new(0),
            stats: Stats::default(),
            read_base: AtomicU64::new(0),
            files: Mutex::new(Vec::new()),
            direct: Mutex::new(None),
            cancel: Arc::new(AtomicBool::new(false)),
            warm_handle: Mutex::new(None),
        });
        let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        registry.retain(|w| w.strong_count() > 0);
        registry.push(Arc::downgrade(&core));
        Some(Self { core })
    }

    /// Register the experts of one layer: for every expert the tensors that hold its weights (gate, up, down). Returns `None` when the
    /// weights are not memory-mapped file data (nothing to stream).
    pub fn register_layer(&self, layer: usize, used: usize, experts: &[Vec<TensorBytes>]) -> Option<Arc<LayerTable>> {
        if experts.is_empty() || experts.iter().flatten().any(|t| !t.is_mapped() || t.is_empty()) || experts.len() > u16::MAX as usize {
            return None;
        }
        let entries: Vec<Entry> = experts
            .iter()
            .map(|parts| Entry {
                bytes: parts.iter().map(|p| p.len() as u64).sum(),
                parts: parts.clone(),
                files: Mutex::new(parts.iter().map(|_| None).collect()),
                heat: AtomicU32::new(0),
                last: AtomicU64::new(0),
                resident: AtomicBool::new(false),
                hot: AtomicBool::new(false),
                predicted: AtomicBool::new(false),
            })
            .collect();
        let mut layers = self.core.layers.lock().unwrap_or_else(|e| e.into_inner());
        let table = Arc::new(LayerTable {
            core: Arc::clone(&self.core),
            layer,
            used: used.max(1),
            entries,
            next: OnceLock::new(),
            first: AtomicBool::new(layers.iter().all(|w| w.strong_count() == 0)),
            last: Mutex::new(Vec::new()),
            device: AtomicBool::new(false),
        });
        if let Some(previous) = layers.iter().rev().find_map(Weak::upgrade) {
            let _ = previous.next.set(Arc::downgrade(&table));
        }
        layers.push(Arc::downgrade(&table));
        Some(table)
    }

    /// Fix the plan once all layers are registered (and the ones that run on a device are marked): the budget, the speed class, the
    /// hints for the operating system. Returns the plan, which is also logged by the caller.
    pub fn finalize(&self, dense_host_bytes: u64) -> Plan {
        let core = &self.core;
        if let Some(plan) = core.plan.get() {
            return plan.clone();
        }
        let tables: Vec<Arc<LayerTable>> = core.layers.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade).filter(|t| !t.device.load(Relaxed)).collect();
        let expert_bytes: u64 = tables.iter().flat_map(|t| t.entries.iter()).map(|e| e.bytes).sum();
        let (budget, automatic) = match core.opts.budget {
            Budget::Bytes(b) => (b, false),
            _ => {
                let avail = effective_available_bytes();
                let reserve = (avail / 50).max(128 << 20);
                let b = (avail as f64 * 0.95) as u64;
                (b.saturating_sub(dense_host_bytes).saturating_sub(reserve).max(MIN_AUTO_BUDGET), true)
            }
        };
        let streaming = budget < expert_bytes;
        let active: u64 = tables.iter().map(|t| if t.entries.is_empty() { 0 } else { (t.entries.iter().map(|e| e.bytes).sum::<u64>() / t.entries.len() as u64) * t.used as u64 }).sum();
        let plan = Plan {
            expert_bytes,
            budget,
            automatic,
            streaming,
            enforce: streaming && !automatic && core.opts.evict,
            layers: tables.len(),
            active_bytes_per_token: active,
            class: speed_class(streaming, if expert_bytes == 0 { 1.0 } else { budget as f64 / expert_bytes as f64 }),
        };
        if streaming && core.opts.random_access {
            for e in tables.iter().flat_map(|t| t.entries.iter()) {
                for p in &e.parts {
                    os::random_access(p.as_ptr() as usize, p.len());
                }
            }
        }
        // the first routed layer of every pass counts the passes
        if let Some(first) = tables.first() {
            first.first.store(true, Relaxed);
        }
        for t in tables.iter().skip(1) {
            t.first.store(false, Relaxed);
        }
        if let (Some(first), Some(last)) = (tables.first(), tables.last()) {
            let _ = last.next.set(Arc::downgrade(first));
        }
        if core.opts.sequential() {
            for t in tables.iter() {
                for e in &t.entries {
                    for part in &e.parts {
                        os::sequential(part.as_ptr() as usize, part.len());
                    }
                }
            }
        }
        core.read_base.store(os::disk_read_bytes().unwrap_or(0), Relaxed);
        let _ = core.plan.set(plan.clone());
        if streaming && core.opts.warm_start {
            self.start_warm_start(&tables);
        }
        plan
    }

    /// Which files the mappings came from (set by the decoder at load, one small call): fills the per-expert file
    /// locations the direct reader needs. Each entry is `(mapping base address, path, file length)`.
    pub fn set_files(&self, files: Vec<(usize, std::path::PathBuf, u64)>) {
        let mut slot = self.core.files.lock().unwrap_or_else(|e| e.into_inner());
        *slot = files;
        let files = slot.clone();
        drop(slot);
        // Fill entries from the registered parts: a part's file is the one whose mapping contains its address.
        for table in self.core.layers.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade) {
            for entry in &table.entries {
                let mut locs = entry.files.lock().unwrap_or_else(|e| e.into_inner());
                *locs = entry
                    .parts
                    .iter()
                    .map(|part| {
                        let ptr = part.as_ptr() as usize;
                        files
                            .iter()
                            .filter(|(base, _, _)| ptr >= *base)
                            .max_by_key(|(base, _, _)| *base)
                            .map(|(base, path, _)| (path.clone(), (ptr - base) as u64))
                    })
                    .collect();
            }
        }
    }

    /// Background startup fill: read the expert ranges that fit the budget in large sequential pieces, without
    /// delaying the first request. Each piece is read with the shared buffered reader and waited on, then counted
    /// only for the pages `mincore` actually shows resident; the fill yields to requests (a request flag set by
    /// `on_route` makes it pause) and stops at the budget or on cancel. The thread is a normal thread (never the
    /// step thread); dropping the cache cancels it.
    fn start_warm_start(&self, tables: &[Arc<LayerTable>]) {
        let Some(plan) = self.core.plan.get() else { return };
        let budget = plan.budget.min(plan.expert_bytes);
        if budget == 0 {
            return;
        }
        // File ranges with their mapped addresses in offset order (the collected ranges are used, not dropped).
        let mut ranges: Vec<(std::path::PathBuf, u64, u64, usize)> = tables
            .iter()
            .flat_map(|t| t.entries.iter())
            .flat_map(|e| {
                let locs = e.files.lock().unwrap_or_else(|x| x.into_inner());
                e.parts
                    .iter()
                    .zip(locs.iter())
                    .filter_map(|(part, loc)| loc.as_ref().map(|(path, off)| (path.clone(), *off, part.len() as u64, part.as_ptr() as usize)))
                    .collect::<Vec<_>>()
            })
            .collect();
        ranges.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        if ranges.is_empty() {
            return;
        }
        let cancel = Arc::clone(&self.core.cancel);
        let core = Arc::downgrade(&self.core);
        if let Ok(handle) = std::thread::Builder::new().name("fllm-expert-warm".into()).spawn(move || {
            let mut verified = 0u64;
            let mut blocks = 0u64;
            eprintln!("[fllm-rs] warm start: filling up to {} bytes of the page cache in the background (progress in fllm_expert_cache_warm_progress_bytes; pauses for requests are counted in fllm_expert_cache_warm_paused_ms_total)", budget);
            let mut current_file: Option<std::path::PathBuf> = None;
            let mut reader: Option<Arc<crate::direct_read::DirectReader>> = None;
            for (path, off, len, ptr) in &ranges {
                if cancel.load(Relaxed) || verified >= budget {
                    break;
                }
                if current_file.as_ref() != Some(path) {
                    current_file = Some(path.clone());
                    reader = crate::direct_read::DirectReader::shared(path);
                }
                let Some(reader) = &reader else { continue };
                // Read the missing page runs of this part in pieces; each piece is waited on (read_ranges
                // returns only when the reads are done) and then verified with mincore.
                let mut at = *off;
                let end = off + len;
                while at < end && verified < budget && !cancel.load(Relaxed) {
                    // Give way to requests, but bounded: under steady traffic `request_active` never clears, so the
                    // fill waits at most 2 s per piece and then reads one piece anyway (requests still win every
                    // other piece boundary). Paused milliseconds are counted and reported.
                    let mut waited_ms = 0u64;
                    while crate::expert_cache::request_active() && waited_ms < 2000 {
                        if cancel.load(Relaxed) {
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(10));
                        waited_ms += 10;
                    }
                    if waited_ms > 0 {
                        if let Some(c) = core.upgrade() {
                            c.stats.warm_paused_ms.fetch_add(waited_ms, Relaxed);
                        }
                    }
                    if cancel.load(Relaxed) {
                        break;
                    }
                    let take = ((end - at).min(16 << 20) as usize).min((budget - verified) as usize);
                    if take == 0 {
                        break;
                    }
                    let wanted: Vec<(u64, usize)> = vec![(at, take)];
                    match reader.read_ranges(&wanted, &cancel) {
                        Ok(_) => {
                            blocks += 1;
                            // Count only what mincore shows on the mapped view: the resident pages of this piece.
                            let piece_ptr = ptr + (at - off) as usize;
                            let resident = match resident_bitmap(piece_ptr, take) {
                                Some(bitmap) => bitmap.iter().filter(|&&b| b != 0).count() as u64 * os::page_size() as u64,
                                None => 0,
                            };
                            verified += resident.min(take as u64);
                            if let Some(c) = core.upgrade() {
                                c.stats.warm_progress.store(verified, Relaxed);
                            }
                            at += take as u64;
                        }
                        Err(_) => break,
                    }
                }
            }
            eprintln!("[fllm-rs] warm start done: {} verified resident bytes in {} pieces{}", verified, blocks, if cancel.load(Relaxed) { " (cancelled)" } else { "" });
            if let Some(c) = core.upgrade() {
                c.stats.warm_bytes.fetch_add(verified, Relaxed);
                c.stats.warm_blocks.fetch_add(blocks, Relaxed);
                c.stats.warm_progress.store(verified, Relaxed);
            }
        }) {
            *self.core.warm_handle.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
        }
    }

    pub fn plan(&self) -> Option<Plan> {
        self.core.plan.get().cloned()
    }

    pub fn snapshot(&self) -> Snapshot {
        snapshot_of(&self.core)
    }

    /// Wait until the background work queued so far is done (tests).
    pub fn flush(&self) {
        let (tx, rx) = mpsc::channel();
        self.core.send(Job::Barrier(tx));
        let _ = rx.recv_timeout(std::time::Duration::from_secs(10));
    }
}

struct Entry {
    parts: Vec<TensorBytes>,
    /// (file path, byte offset) of each part, for direct reads; `None` where the part is not file-backed.
    files: Mutex<Vec<Option<(std::path::PathBuf, u64)>>>,
    bytes: u64,
    /// Decayed activation count.
    heat: AtomicU32,
    /// Forward pass of the last use.
    last: AtomicU64,
    resident: AtomicBool,
    hot: AtomicBool,
    /// Requested ahead of its use, because it was not in memory.
    predicted: AtomicBool,
}

impl Entry {
    fn will_need(&self) {
        for p in &self.parts {
            os::will_need(p.as_ptr() as usize, p.len());
        }
    }
    fn evict(&self) {
        for p in &self.parts {
            os::evict(p.as_ptr() as usize, p.len());
        }
    }
    /// `(resident, total)` pages of the expert: one `mincore` call per part over the complete part, not a sample.
    /// `None` (unknown residency) counts as resident, so the caller never re-reads a range it cannot check.
    fn probe(&self) -> (usize, usize) {
        let mut resident = 0usize;
        let mut total = 0usize;
        for p in &self.parts {
            match os::resident_bitmap(p.as_ptr() as usize, p.len()) {
                Some(bitmap) => {
                    total += bitmap.len();
                    resident += bitmap.iter().filter(|&&b| b != 0).count();
                }
                None => {
                    let n = os::pages_of(p.len());
                    total += n;
                    resident += n;
                }
            }
        }
        (resident, total)
    }
}

/// The experts of one routed layer inside the mapped model file.
pub struct LayerTable {
    core: Arc<Core>,
    layer: usize,
    used: usize,
    entries: Vec<Entry>,
    next: OnceLock<Weak<LayerTable>>,
    first: AtomicBool,
    /// Experts of the last decoding pass.
    last: Mutex<Vec<u16>>,
    /// The experts of this layer were uploaded to a device; they are never routed on the host.
    device: AtomicBool,
}

impl LayerTable {
    pub fn layer(&self) -> usize {
        self.layer
    }

    /// The experts of this layer live on a device: they do not count as host expert memory.
    pub fn mark_device_resident(&self) {
        self.device.store(true, Relaxed);
    }

    /// The router of this layer chose `active` experts (the union over `rows` tokens). Called before the experts are computed.
    pub fn on_route(self: &Arc<Self>, active: &[usize], rows: usize) {
        // A request is being computed: background fills give way (see `request_active`).
        stamp_route();
        let core = &self.core;
        let Some(plan) = core.plan.get() else { return };
        let stats = &core.stats;
        let bulk = rows > BULK_ROWS;
        if self.first.load(Relaxed) {
            core.tick.fetch_add(1, Relaxed);
            stats.passes.fetch_add(1, Relaxed);
            stats.rows.fetch_add(rows as u64, Relaxed);
        }
        let tick = core.tick.load(Relaxed);
        trace(self.layer, tick, rows, active);
        // Sampling residency costs a `mincore` call per sampled page (a hundred per layer and token); the statistics need only every
        // fourth pass, unless the answer decides what is read ahead.
        let probe = (plan.streaming && (core.opts.demand || tick.is_multiple_of(4))) || tick <= 32 || tick.is_multiple_of(8);
        let mut bytes_in_use = 0u64;
        let mut queued: Vec<u16> = Vec::new();
        for &e in active {
            let Some(entry) = self.entries.get(e) else { continue };
            bytes_in_use += entry.bytes;
            if entry.predicted.swap(false, Relaxed) {
                stats.prefetch_useful.fetch_add(1, Relaxed);
            }
            if probe {
                let (resident, total) = entry.probe();
                stats.probed.fetch_add(1, Relaxed);
                stats.probed_bytes.fetch_add(entry.bytes, Relaxed);
                if resident as f64 >= RESIDENT_SHARE * total as f64 {
                    stats.probe_hits.fetch_add(1, Relaxed);
                } else {
                    stats.missing_bytes.fetch_add(entry.bytes * (total - resident) as u64 / total.max(1) as u64, Relaxed);
                    if core.opts.queue() && plan.streaming {
                        // cold range of this layer: read it together with the layer's other cold ranges, deep queue
                        queued.push(e as u16);
                    } else if core.opts.demand {
                        // all of its pages at once: the read overlaps the computation of the experts before it
                        entry.will_need();
                        stats.demand_issued.fetch_add(1, Relaxed);
                    }
                }
            }
            if !entry.resident.swap(true, Relaxed) {
                core.resident_bytes.fetch_add(entry.bytes, Relaxed);
            }
            entry.last.store(tick, Relaxed);
            entry.heat.fetch_add(if bulk { 1 } else { 16 }, Relaxed);
        }
        if !queued.is_empty() && plan.streaming {
            core.send(Job::QueueLayer { table: Arc::clone(self), experts: queued, tick });
        }
        stats.activations.fetch_add(active.len() as u64, Relaxed);
        stats.activated_bytes.fetch_add(bytes_in_use, Relaxed);
        // requested ahead of time but not used by this pass
        for entry in &self.entries {
            if entry.predicted.swap(false, Relaxed) {
                stats.prefetch_wasted.fetch_add(1, Relaxed);
            }
        }
        if bulk {
            return;
        }
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = active.iter().map(|&e| e as u16).collect();
        if plan.streaming && core.opts.prefetch {
            if let Some(next) = self.next.get().and_then(Weak::upgrade) {
                // the first layer of the next pass is predicted a pass ahead
                let wraps = next.first.load(Relaxed);
                let experts = next.predict();
                if !experts.is_empty() {
                    core.send(Job::Prefetch { table: next, experts, tick: tick + u64::from(wraps) });
                }
            }
        }
        if self.first.load(Relaxed) {
            if plan.enforce && core.resident_bytes.load(Relaxed) > plan.budget {
                core.send(Job::Evict);
            }
            if plan.enforce && tick.is_multiple_of(REBALANCE_TICKS) {
                core.send(Job::Rebalance);
            }
        }
    }

    /// Experts this layer is expected to use next: those of its last decoding pass, filled up with the hottest ones.
    fn predict(&self) -> Vec<u16> {
        let mut out: Vec<u16> = self.last.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if out.len() < self.used {
            let mut by_heat: Vec<(u32, u16)> = self.entries.iter().enumerate().map(|(i, e)| (e.heat.load(Relaxed), i as u16)).filter(|(h, i)| *h > 0 && !out.contains(i)).collect();
            by_heat.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            out.extend(by_heat.into_iter().take(self.used - out.len()).map(|(_, i)| i));
        }
        out
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        self.cancel.store(true, Relaxed);
    }
}

impl Core {
    fn send(self: &Arc<Self>, job: Job) {
        if self.opts.inline {
            self.run(job);
            return;
        }
        let mut slot = self.tx.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            let (tx, rx) = mpsc::channel::<Job>();
            let core = Arc::downgrade(self);
            let spawned = std::thread::Builder::new().name("fllm-expert-io".into()).spawn(move || {
                // ends when the cache (and with it the sender) is gone; queued jobs hold their tables, so they are done first
                while let Ok(job) = rx.recv() {
                    match core.upgrade() {
                        Some(core) => core.run(job),
                        None => {
                            if let Job::Barrier(done) = job {
                                let _ = done.send(());
                            }
                        }
                    }
                }
            });
            if spawned.is_err() {
                return;
            }
            *slot = Some(tx);
        }
        let _ = slot.as_ref().map(|tx| tx.send(job));
    }

    fn run(&self, job: Job) {
        match job {
            Job::Prefetch { table, experts, tick } => {
                if self.tick.load(Relaxed) > tick {
                    return; // the pass moved on: reading these now would only compete with the experts it needs
                }
                for e in experts {
                    let Some(entry) = table.entries.get(e as usize) else { continue };
                    let (resident, total) = entry.probe();
                    if resident as f64 >= RESIDENT_SHARE * total as f64 {
                        continue;
                    }
                    entry.will_need();
                    entry.predicted.store(true, Relaxed);
                    if !entry.resident.swap(true, Relaxed) {
                        self.resident_bytes.fetch_add(entry.bytes, Relaxed);
                    }
                    self.stats.prefetch_issued.fetch_add(1, Relaxed);
                    self.stats.prefetch_bytes.fetch_add(entry.bytes * (total - resident) as u64 / total.max(1) as u64, Relaxed);
                }
            }
            Job::QueueLayer { table, experts, tick } => {
                if self.tick.load(Relaxed) > tick + 1 {
                    return; // stale: the pass moved on, reading now would compete with the experts it needs
                }
                if self.cancel.load(Relaxed) {
                    return;
                }
                // Group the cold parts by file and read them in one deep queue. Only the missing page runs of a
                // part are read (one `mincore` over the whole part), resident parts are skipped and counted: the
                // warm case must not get slower, and re-reading cached pages would only waste the drive. The
                // reader is the shared buffered one, so the pages stay in the page cache the compute threads
                // fault from (an unbuffered read would be thrown away and faulted a second time).
                let mut by_file: std::collections::HashMap<std::path::PathBuf, Vec<(u64, usize)>> = Default::default();
                let mut experts_in_file: std::collections::HashMap<std::path::PathBuf, std::collections::HashSet<u16>> = Default::default();
                for &eid in &experts {
                    let Some(entry) = table.entries.get(eid as usize) else { continue };
                    for (part, loc) in entry.parts.iter().zip(entry.files.lock().unwrap_or_else(|e| e.into_inner()).iter()) {
                        let Some((path, off)) = loc else { continue };
                        let ptr = part.as_ptr() as usize;
                        let page = os::page_size();
                        let rounding = ptr % page;
                        let missing = missing_runs(ptr, part.len());
                        if missing.is_empty() {
                            self.stats.queued_skipped.fetch_add(1, Relaxed);
                            continue;
                        }
                        for (at, len) in missing {
                            // `at` is relative to the page-rounded span; the part starts `rounding` bytes into it.
                            let file_at = off + (at as i64 - rounding as i64) as u64;
                            by_file.entry(path.clone()).or_default().push((file_at, len));
                            experts_in_file.entry(path.clone()).or_default().insert(eid);
                        }
                    }
                }
                for (path, ranges) in &by_file {
                    if self.cancel.load(Relaxed) {
                        return;
                    }
                    let Some(reader) = crate::direct_read::DirectReader::shared(path) else { continue };
                    let total: usize = ranges.iter().map(|r| r.1).sum();
                    // An error is counted and reported once; the compute then faults the pages as before.
                    if let Err(e) = reader.read_ranges(ranges, &self.cancel) {
                        self.stats.queue_errors.fetch_add(1, Relaxed);
                        if self.stats.queue_errors.load(Relaxed) == 1 {
                            eprintln!("[fllm-rs] queued expert read failed for {} ({e}); the experts are faulted in as before (docs/direct-reads.md)", path.display());
                        }
                        continue;
                    }
                    // Count each expert once for this file (an expert in two files is two reads, not one per file).
                    self.stats.queued_issued.fetch_add(experts_in_file.get(path).map_or(0, |set| set.len()) as u64, Relaxed);
                    self.stats.queued_bytes.fetch_add(total as u64, Relaxed);
                    *self.direct.lock().unwrap_or_else(|e| e.into_inner()) = Some(reader.mode());
                }
            }
            Job::Evict => self.evict(),
            Job::Rebalance => self.rebalance(),
            Job::Barrier(done) => {
                let _ = done.send(());
            }
        }
    }

    fn tables(&self) -> Vec<Arc<LayerTable>> {
        self.layers.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade).filter(|t| !t.device.load(Relaxed)).collect()
    }

    /// Drop the least recently used unpinned experts from memory until the resident bytes are back under the budget.
    fn evict(&self) {
        let Some(plan) = self.plan.get() else { return };
        if !plan.enforce || self.resident_bytes.load(Relaxed) <= plan.budget {
            return;
        }
        let tick = self.tick.load(Relaxed);
        let target = plan.budget - plan.budget / 32;
        let mut candidates: Vec<(u64, Arc<LayerTable>, usize)> = Vec::new();
        for t in self.tables() {
            for (i, e) in t.entries.iter().enumerate() {
                // not the experts of the pass in progress
                if e.resident.load(Relaxed) && !e.hot.load(Relaxed) && e.last.load(Relaxed) + 1 < tick.max(1) {
                    candidates.push((e.last.load(Relaxed), Arc::clone(&t), i));
                }
            }
        }
        candidates.sort_by_key(|(last, t, i)| (*last, t.layer, *i));
        for (_, t, i) in candidates {
            if self.resident_bytes.load(Relaxed) <= target {
                break;
            }
            let e = &t.entries[i];
            if e.resident.swap(false, Relaxed) {
                e.evict();
                self.resident_bytes.fetch_sub(e.bytes, Relaxed);
                self.stats.evicted_experts.fetch_add(1, Relaxed);
                self.stats.evicted_bytes.fetch_add(e.bytes, Relaxed);
            }
        }
    }

    /// Recompute the pinned set from the decayed counts, then decay the counts.
    fn rebalance(&self) {
        let Some(plan) = self.plan.get() else { return };
        let tables = self.tables();
        let mut ranked: Vec<(u32, usize, usize)> = Vec::new();
        for (ti, t) in tables.iter().enumerate() {
            for (i, e) in t.entries.iter().enumerate() {
                ranked.push((e.heat.load(Relaxed), ti, i));
            }
        }
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let allowance = (plan.budget as f64 * PIN_FRACTION) as u64;
        let mut pinned = 0u64;
        for (heat, ti, i) in ranked {
            let e = &tables[ti].entries[i];
            let take = heat > 0 && plan.enforce && pinned + e.bytes <= allowance;
            if take {
                pinned += e.bytes;
                if !e.hot.swap(true, Relaxed) && !e.resident.load(Relaxed) && self.opts.prefetch {
                    e.will_need();
                    e.resident.store(true, Relaxed);
                    self.resident_bytes.fetch_add(e.bytes, Relaxed);
                }
            } else {
                e.hot.store(false, Relaxed);
            }
            let h = e.heat.load(Relaxed);
            e.heat.store(h - h / 8, Relaxed);
        }
        self.hot_bytes.store(pinned, Relaxed);
    }
}

/// What the Studio and `/metrics` show.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub label: String,
    pub configured: bool,
    pub streaming: bool,
    pub automatic: bool,
    pub class: &'static str,
    pub layers: usize,
    pub expert_bytes: u64,
    pub budget_bytes: u64,
    pub resident_bytes: u64,
    pub hot_bytes: u64,
    pub passes: u64,
    pub rows: u64,
    pub activations: u64,
    pub probed: u64,
    pub hits: u64,
    pub hit_ratio: f64,
    /// Estimated bytes read from storage per processed row (token), from the sampled residency of routed experts.
    pub read_bytes_per_token: f64,
    pub missing_bytes: u64,
    pub queued_issued: u64,
    pub queued_bytes: u64,
    pub queued_skipped: u64,
    pub queue_errors: u64,
    pub warm_bytes: u64,
    pub warm_blocks: u64,
    pub warm_progress_bytes: u64,
    pub warm_paused_ms: u64,
    pub demand_issued: u64,
    pub prefetch_issued: u64,
    pub prefetch_bytes: u64,
    pub prefetch_useful: u64,
    pub prefetch_wasted: u64,
    pub evicted_experts: u64,
    pub evicted_bytes: u64,
    /// Bytes the process read from storage since the cache was set up (Linux only).
    pub process_read_bytes: Option<u64>,
    pub expected_cold_bytes_per_token: u64,
}

fn snapshot_of(core: &Core) -> Snapshot {
    let s = &core.stats;
    let plan = core.plan.get();
    let probed = s.probed.load(Relaxed);
    let hits = s.probe_hits.load(Relaxed);
    let probed_bytes = s.probed_bytes.load(Relaxed);
    let missing = s.missing_bytes.load(Relaxed);
    let rows = s.rows.load(Relaxed);
    let miss_ratio = if probed_bytes == 0 { 0.0 } else { missing as f64 / probed_bytes as f64 };
    Snapshot {
        label: core.label.clone(),
        configured: plan.is_some(),
        streaming: plan.is_some_and(|p| p.streaming),
        automatic: plan.is_some_and(|p| p.automatic),
        class: plan.map_or("unknown", |p| p.class),
        layers: plan.map_or(0, |p| p.layers),
        expert_bytes: plan.map_or(0, |p| p.expert_bytes),
        budget_bytes: plan.map_or(0, |p| p.budget),
        resident_bytes: core.resident_bytes.load(Relaxed),
        hot_bytes: core.hot_bytes.load(Relaxed),
        passes: s.passes.load(Relaxed),
        rows,
        activations: s.activations.load(Relaxed),
        probed,
        hits,
        hit_ratio: if probed == 0 { 1.0 } else { hits as f64 / probed as f64 },
        read_bytes_per_token: if rows == 0 { 0.0 } else { miss_ratio * s.activated_bytes.load(Relaxed) as f64 / rows as f64 },
        missing_bytes: missing,
        queued_issued: s.queued_issued.load(Relaxed),
        queued_bytes: s.queued_bytes.load(Relaxed),
        queued_skipped: s.queued_skipped.load(Relaxed),
        queue_errors: s.queue_errors.load(Relaxed),
        warm_bytes: s.warm_bytes.load(Relaxed),
        warm_blocks: s.warm_blocks.load(Relaxed),
        warm_progress_bytes: s.warm_progress.load(Relaxed),
        warm_paused_ms: s.warm_paused_ms.load(Relaxed),
        demand_issued: s.demand_issued.load(Relaxed),
        prefetch_issued: s.prefetch_issued.load(Relaxed),
        prefetch_bytes: s.prefetch_bytes.load(Relaxed),
        prefetch_useful: s.prefetch_useful.load(Relaxed),
        prefetch_wasted: s.prefetch_wasted.load(Relaxed),
        evicted_experts: s.evicted_experts.load(Relaxed),
        evicted_bytes: s.evicted_bytes.load(Relaxed),
        process_read_bytes: os::disk_read_bytes().map(|n| n.saturating_sub(core.read_base.load(Relaxed))),
        expected_cold_bytes_per_token: plan.map_or(0, Plan::cold_bytes_per_token),
    }
}

/// The state of the most recently loaded model that has expert layers on the host.
pub fn snapshot() -> Option<Snapshot> {
    let registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    registry.iter().rev().filter_map(Weak::upgrade).find(|c| c.plan.get().is_some_and(|p| p.layers > 0)).map(|c| snapshot_of(&c))
}

/// The Prometheus lines of `/metrics` (nothing when no loaded model streams experts).
pub fn render_metrics(out: &mut String) {
    use std::fmt::Write;
    let Some(s) = snapshot() else { return };
    let mut line = |name: &str, kind: &str, help: &str, value: String| {
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}");
    };
    line("fllm_expert_cache_budget_bytes", "gauge", "Host memory the expert weights of MoE layers may occupy", s.budget_bytes.to_string());
    line("fllm_expert_cache_expert_bytes", "gauge", "Expert weights of MoE layers that run on the host", s.expert_bytes.to_string());
    line("fllm_expert_cache_resident_bytes", "gauge", "Expert weights believed to be in memory", s.resident_bytes.to_string());
    line("fllm_expert_cache_pinned_bytes", "gauge", "Hottest expert weights that are never dropped", s.hot_bytes.to_string());
    line("fllm_expert_cache_streaming", "gauge", "1 when the experts do not all fit and are read from storage on demand", u8::from(s.streaming).to_string());
    line("fllm_expert_cache_activations_total", "counter", "Experts chosen by the routers (union over the rows of a pass, per layer)", s.activations.to_string());
    line("fllm_expert_cache_probed_total", "counter", "Chosen experts whose residency was sampled", s.probed.to_string());
    line("fllm_expert_cache_hits_total", "counter", "Sampled experts that were already in memory", s.hits.to_string());
    line("fllm_expert_cache_hit_ratio", "gauge", "Share of sampled experts that were in memory when the router chose them", format!("{:.6}", s.hit_ratio));
    line("fllm_expert_cache_missing_bytes_total", "counter", "Estimated expert bytes that had to be read from storage", s.missing_bytes.to_string());
    line("fllm_expert_cache_read_bytes_per_token", "gauge", "Estimated expert bytes read from storage per processed token", format!("{:.0}", s.read_bytes_per_token));
    line("fllm_expert_cache_prefetch_bytes_total", "counter", "Expert bytes requested ahead of time for the next layer", s.prefetch_bytes.to_string());
    line("fllm_expert_cache_prefetch_useful_total", "counter", "Experts requested ahead of time that the layer then used", s.prefetch_useful.to_string());
    line("fllm_expert_cache_prefetch_wasted_total", "counter", "Experts requested ahead of time that the layer did not use", s.prefetch_wasted.to_string());
    line("fllm_expert_cache_evicted_bytes_total", "counter", "Expert bytes dropped from memory to keep within the budget", s.evicted_bytes.to_string());
    line("fllm_expert_cache_queued_experts_total", "counter", "Cold experts read with the deep direct queue", s.queued_issued.to_string());
    line("fllm_expert_cache_queued_bytes_total", "counter", "Bytes read with the deep direct queue", s.queued_bytes.to_string());
    line("fllm_expert_cache_queued_skipped_total", "counter", "Expert ranges skipped because they were already resident", s.queued_skipped.to_string());
    line("fllm_expert_cache_queue_errors_total", "counter", "Queued expert reads that failed (the experts were then faulted in as before)", s.queue_errors.to_string());
    line("fllm_expert_cache_warm_bytes_total", "counter", "Bytes brought into the page cache by the startup fill", s.warm_bytes.to_string());
    line("fllm_expert_cache_warm_progress_bytes", "gauge", "Startup fill progress so far (verified resident bytes)", s.warm_progress_bytes.to_string());
    line("fllm_expert_cache_warm_paused_ms_total", "counter", "Milliseconds the startup fill paused for requests", s.warm_paused_ms.to_string());
    if let Some(n) = s.process_read_bytes {
        line("fllm_expert_cache_process_read_bytes_total", "counter", "Bytes this process read from storage since the model was loaded (Linux)", n.to_string());
    }
}

/// `expert_streaming` of the Studio status: `null` when no expert layer runs on the host.
pub fn status_json() -> serde_json::Value {
    let Some(s) = snapshot() else { return serde_json::Value::Null };
    serde_json::json!({
        "mode": s.class,
        "streaming": s.streaming,
        "budget_automatic": s.automatic,
        "layers": s.layers,
        "expert_bytes": s.expert_bytes,
        "budget_bytes": s.budget_bytes,
        "resident_bytes": s.resident_bytes,
        "pinned_bytes": s.hot_bytes,
        "hit_ratio": s.hit_ratio,
        "probed": s.probed,
        "read_bytes_per_token": s.read_bytes_per_token,
        "expected_cold_bytes_per_token": s.expected_cold_bytes_per_token,
        "prefetch_useful": s.prefetch_useful,
        "prefetch_wasted": s.prefetch_wasted,
        "passes": s.passes,
    })
}

#[cfg(test)]
mod tests;

/// The bytes of a model file by what a token has to have in memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Split {
    /// Routed expert weights (stacked `_exps` tensors).
    pub experts: u64,
    /// Everything every token reads: attention and delta projections, shared experts, routers, mixers, the output head.
    pub dense: u64,
    /// Gather tables (token embedding, n-gram / per-layer embeddings): a token reads a few rows of them, so they need no residency.
    pub lookup: u64,
}

/// Whether a tensor is a table of which a token reads a few rows (`separate_head`: the model has its own `output.weight`; without one the
/// token embedding is also the output head and every token reads all of it).
fn is_lookup_table(name: &str, separate_head: bool) -> bool {
    name.contains("per_layer_token_embd") || name.ends_with(".ple_embd.weight") || (name == "token_embd.weight" && separate_head)
}

/// Split the tensors of a model file into experts, dense weights and lookup tables. Tensors that are views of other tensors (the name
/// aliases and the row slices of a fused tensor that the engine adds for some layouts) are counted once.
pub fn split_mapped(mapping: &fllm_gguf_probe::MappedGguf) -> Split {
    let index = mapping.index();
    let separate_head = index.tensors.iter().any(|t| t.name == "output.weight");
    // (mapping, start, end, class) of every tensor; a range inside an earlier one is a view of it
    let mut ranges: Vec<(usize, u64, u64, u8)> = index
        .tensors
        .iter()
        .map(|t| {
            let owner = mapping.extra_mappings().get(&t.name).unwrap_or(mapping.mapping());
            let class = if t.name.contains("_exps.") {
                0
            } else if is_lookup_table(&t.name, separate_head) {
                2
            } else {
                1
            };
            (std::sync::Arc::as_ptr(owner) as usize, t.data_offset, t.data_offset.saturating_add(t.payload_len), class)
        })
        .collect();
    ranges.sort_by_key(|r| (r.0, r.1, std::cmp::Reverse(r.2)));
    let mut split = Split::default();
    let (mut owner_now, mut covered_end) = (None::<usize>, 0u64);
    for (owner, start, end, class) in ranges {
        // bytes of this range that no earlier tensor of the same file covers
        let from = if owner_now == Some(owner) { start.max(covered_end) } else { start };
        let bytes = end.saturating_sub(from);
        match class {
            0 => split.experts += bytes,
            2 => split.lookup += bytes,
            _ => split.dense += bytes,
        }
        covered_end = if owner_now == Some(owner) { covered_end.max(end) } else { end };
        owner_now = Some(owner);
    }
    split
}
