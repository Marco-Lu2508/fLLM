//! Live hardware and engine telemetry for `GET /v1/telemetry` (schema v1) and `fllm-rs monitor`.
//!
//! Everything here is read-only and lazy: no probe runs until a client asks for telemetry, and then a
//! single background thread samples once per second and keeps the last 60 readings per series. The
//! inference step thread never touches this module, so a hanging driver call can delay only the sampler
//! (its answer carries `sampled_at`, so a monitor sees the age), never a request.
//!
//! Card sensors, all at run time (no link-time dependency, so this file builds without a GPU toolchain):
//! NVIDIA through NVML (`libnvidia-ml.so.1` / `nvml.dll`, the same library `nvidia-smi` uses), AMD through
//! the amdgpu sysfs files on Linux. A value that cannot be read is `null` with a reason in the card's
//! `unavailable` list, never 0; a sensor that reports 0 is reported as 0. Limits of a container count:
//! on Linux the cgroup memory figures replace the host ones when they are smaller.
//!
//! The wire format is documented in `docs/server-api.md`, "Live telemetry".
mod host;

use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The schema this module answers with; bump on any breaking change.
pub const TELEMETRY_VERSION: u64 = 1;
/// One sample per second while somebody polls; 60 samples (one minute) are kept per series.
const SAMPLE_INTERVAL: Duration = Duration::from_secs(1);
const HISTORY: usize = 60;
/// After this long without a telemetry request the sampler stops, so polling nothing costs nothing.
const STOP_AFTER: Duration = Duration::from_secs(10);
/// A sample older than this is not handed out as fresh: a request after a pause takes a new one.
const FRESH_AFTER: Duration = Duration::from_secs(3);
/// A sample older than this is reported with `stale: true` (the sampler may be stuck in a driver call).
const STALE_AFTER: Duration = Duration::from_secs(5);

/// One reading that could not be taken: the value is `null` and this names why.
#[derive(Debug, Clone, PartialEq)]
pub struct Reading<T> {
    pub value: Option<T>,
    pub reason: Option<String>,
}
impl<T> Reading<T> {
    pub fn some(value: T) -> Self {
        Self { value: Some(value), reason: None }
    }
    pub fn none(reason: impl Into<String>) -> Self {
        Self { value: None, reason: Some(reason.into()) }
    }
    pub fn is_some(&self) -> bool {
        self.value.is_some()
    }
    fn to_json_str(&self, out: &mut serde_json::Map<String, Value>, key: &str)
    where
        T: AsRef<str>,
    {
        match &self.value {
            Some(v) => {
                out.insert(key.to_owned(), json!(v.as_ref()));
            }
            None => {
                out.insert(key.to_owned(), Value::Null);
                if let Some(reason) = &self.reason {
                    out.insert(format!("{key}_unavailable"), json!(reason));
                }
            }
        }
    }
    fn to_json_u64(&self, out: &mut serde_json::Map<String, Value>, key: &str)
    where
        T: Clone + Into<u64>,
    {
        match &self.value {
            Some(v) => {
                let n: u64 = (*v).clone().into();
                out.insert(key.to_owned(), json!(n));
            }
            None => {
                out.insert(key.to_owned(), Value::Null);
                if let Some(reason) = &self.reason {
                    out.insert(format!("{key}_unavailable"), json!(reason));
                }
            }
        }
    }
    fn to_json_f64(&self, out: &mut serde_json::Map<String, Value>, key: &str)
    where
        T: std::borrow::Borrow<f64>,
    {
        match &self.value {
            Some(v) if v.borrow().is_finite() => {
                out.insert(key.to_owned(), json!(*v.borrow()));
            }
            _ => {
                out.insert(key.to_owned(), Value::Null);
                if let Some(reason) = &self.reason {
                    out.insert(format!("{key}_unavailable"), json!(reason));
                }
            }
        }
    }
}

/// One graphics card at one moment. Field names and units follow the NVML header (`nvml.h`):
/// utilisation percent, memory in bytes, temperature in degrees Celsius, power in watts.
#[derive(Debug, Clone)]
pub struct GpuSample {
    pub index: usize,
    pub name: Reading<String>,
    pub vendor: &'static str,
    pub utilisation_percent: Reading<u32>,
    pub memory_used_bytes: Reading<u64>,
    pub memory_total_bytes: Reading<u64>,
    pub temperature_c: Reading<f64>,
    pub power_w: Reading<f64>,
    pub power_limit_w: Reading<f64>,
    pub clock_mhz: Reading<u32>,
    pub memory_clock_mhz: Reading<u32>,
    pub pcie_generation: Reading<u32>,
    /// The widest generation the card itself supports.
    pub pcie_generation_max: Reading<u32>,
    pub pcie_width: Reading<u32>,
    pub pcie_width_max: Reading<u32>,
    /// The bottleneck of the whole path root port to card (narrowest/slowest hop), when every
    /// hop could be read; `pcie_generation`/`pcie_width` above stay the card's own link.
    pub pcie_path_generation: Reading<u32>,
    pub pcie_path_width: Reading<u32>,
    /// PCIe throughput in megabytes per second (NVML reports KB/s).
    pub pcie_rx_mb_s: Reading<f64>,
    pub pcie_tx_mb_s: Reading<f64>,
    /// Display driver version, where the vendor reports one.
    pub driver_version: Reading<String>,
    /// Names of the fields that could not be read, each with its reason (`field: reason`).
    pub unavailable: Vec<String>,
}

impl GpuSample {
    fn blank(index: usize, vendor: &'static str, reason: &str) -> Self {
        Self {
            index,
            name: Reading::none(reason),
            vendor,
            utilisation_percent: Reading::none(reason),
            memory_used_bytes: Reading::none(reason),
            memory_total_bytes: Reading::none(reason),
            temperature_c: Reading::none(reason),
            power_w: Reading::none(reason),
            power_limit_w: Reading::none(reason),
            clock_mhz: Reading::none(reason),
            memory_clock_mhz: Reading::none(reason),
            pcie_generation: Reading::none(reason),
            pcie_generation_max: Reading::none(reason),
            pcie_width: Reading::none(reason),
            pcie_width_max: Reading::none(reason),
            pcie_path_generation: Reading::none(reason),
            pcie_path_width: Reading::none(reason),
            pcie_rx_mb_s: Reading::none(reason),
            pcie_tx_mb_s: Reading::none(reason),
            driver_version: Reading::none(reason),
            unavailable: vec![format!("all: {reason}")],
        }
    }

    /// The JSON row of the snapshot. Unreadable fields are `null` plus `<field>_unavailable`.
    pub fn to_json(&self) -> Value {
        let mut out = serde_json::Map::new();
        out.insert("index".into(), json!(self.index));
        out.insert("vendor".into(), json!(self.vendor));
        self.name.to_json_str(&mut out, "name");
        // helper for the u32/u64 readings
        macro_rules! num {
            ($field:ident, $key:literal) => {
                match &self.$field.value {
                    Some(v) => {
                        out.insert($key.into(), json!(*v));
                    }
                    None => {
                        out.insert($key.into(), Value::Null);
                        if let Some(reason) = &self.$field.reason {
                            out.insert(concat!($key, "_unavailable").into(), json!(reason));
                        }
                    }
                }
            };
        }
        num!(utilisation_percent, "utilisation_percent");
        num!(memory_used_bytes, "memory_used_bytes");
        num!(memory_total_bytes, "memory_total_bytes");
        num!(clock_mhz, "clock_mhz");
        num!(memory_clock_mhz, "memory_clock_mhz");
        num!(pcie_generation, "pcie_generation");
        num!(pcie_generation_max, "pcie_generation_max");
        num!(pcie_width, "pcie_width");
        num!(pcie_width_max, "pcie_width_max");
        num!(pcie_path_generation, "pcie_path_generation");
        num!(pcie_path_width, "pcie_path_width");
        self.temperature_c.to_json_f64(&mut out, "temperature_c");
        self.power_w.to_json_f64(&mut out, "power_w");
        self.power_limit_w.to_json_f64(&mut out, "power_limit_w");
        self.pcie_rx_mb_s.to_json_f64(&mut out, "pcie_rx_mb_s");
        self.pcie_tx_mb_s.to_json_f64(&mut out, "pcie_tx_mb_s");
        self.driver_version.to_json_str(&mut out, "driver_version");
        let free = match (&self.memory_used_bytes.value, &self.memory_total_bytes.value) {
            (Some(used), Some(total)) => Some(total.saturating_sub(*used)),
            _ => None,
        };
        out.insert("memory_free_bytes".into(), free.map_or(Value::Null, |v| json!(v)));
        out.insert("unavailable".into(), json!(self.unavailable));
        Value::Object(out)
    }
}

/// Processor use and memory at one moment.
#[derive(Debug, Clone)]
pub struct CpuSample {
    /// Whole-processor use in percent (0..100 over all logical processors), from two readings.
    pub utilisation_percent: Reading<f64>,
    /// Use per core class in percent (rank 0 = slowest class), from the per-processor
    /// `/proc/stat` lines of the same window; empty where no per-processor reading exists.
    pub per_class: Vec<(usize, Reading<f64>)>,
    /// Use of this process only, in percent of one processor (can exceed 100 with several threads).
    pub process_percent: Reading<f64>,
    /// Time of this process (user and system) in hundredths of a second, behind `process_percent`.
    pub process_ticks: Option<u64>,
    /// Elapsed span the two reads covered, in seconds.
    pub span_s: f64,
    pub unavailable: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct MemorySample {
    pub total_bytes: Reading<u64>,
    pub available_bytes: Reading<u64>,
    pub used_bytes: Reading<u64>,
    /// This process's resident set, in bytes.
    pub process_rss_bytes: Reading<u64>,
    /// True when a container (cgroup) limit is smaller than the host total and was used instead.
    pub container_limited: bool,
    pub unavailable: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct DiskSample {
    /// Bytes this process has read from storage since it started (Linux `/proc/self/io`).
    pub process_read_bytes_total: Reading<u64>,
    /// Read rate over the last sample interval, in bytes per second.
    pub process_read_bytes_per_s: Reading<f64>,
    pub unavailable: Vec<String>,
}

/// One whole sample: everything the sampler reads in one pass.
#[derive(Debug, Clone)]
pub struct Sample {
    pub sampled_at_unix_s: f64,
    pub gpus: Vec<GpuSample>,
    pub cpu: CpuSample,
    pub memory: MemorySample,
    pub disk: DiskSample,
    /// How long this sample pass took, in nanoseconds (the monitor's own honesty about cost).
    pub probe_ns: u64,
}

// --------------------------------------------------------------------------------------------------
// Pure parsers (text in, numbers out) so fixtures can be tested without /proc or /sys.
// --------------------------------------------------------------------------------------------------

/// `/proc/stat` first line: `cpu user nice system idle iowait irq softirq steal ...` (jiffies).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuTimes {
    pub total: u64,
    pub idle: u64,
}
pub fn parse_cpu_times(stat: &str) -> Option<CpuTimes> {
    let line = stat.lines().find(|l| l.starts_with("cpu "))?;
    let mut fields = line.split_whitespace().skip(1);
    let next = |s: &mut dyn Iterator<Item = &str>| s.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
    let user = next(&mut fields);
    let nice = next(&mut fields);
    let system = next(&mut fields);
    let idle = next(&mut fields);
    let iowait = next(&mut fields);
    let irq = next(&mut fields);
    let softirq = next(&mut fields);
    let steal = next(&mut fields);
    Some(CpuTimes { total: user + nice + system + idle + iowait + irq + softirq + steal, idle: idle + iowait })
}

/// `/proc/stat` per-processor lines (`cpu0 user nice system idle ...`): one entry per logical
/// processor under its number (processors that are switched off are missing). Same jiffy layout as the aggregate line.
pub fn parse_per_cpu_times(stat: &str) -> std::collections::BTreeMap<usize, CpuTimes> {
    let mut out = std::collections::BTreeMap::new();
    for line in stat.lines() {
        let Some(rest) = line.strip_prefix("cpu") else { continue };
        let Some((number, rest)) = rest.split_once(' ') else { continue };
        let Ok(number) = number.parse::<usize>() else { continue };
        let mut fields = rest.split_whitespace();
        let next = |s: &mut dyn Iterator<Item = &str>| s.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        let user = next(&mut fields);
        let nice = next(&mut fields);
        let system = next(&mut fields);
        let idle = next(&mut fields);
        let iowait = next(&mut fields);
        let irq = next(&mut fields);
        let softirq = next(&mut fields);
        let steal = next(&mut fields);
        out.insert(number, CpuTimes { total: user + nice + system + idle + iowait + irq + softirq + steal, idle: idle + iowait });
    }
    out
}

/// Processor use per core class between two whole `/proc/stat` readings: each logical
/// processor's busy share over the window, averaged over the processors of its class
/// (`cpu_topology` knows the class of each). Processors without a before/after pair are
/// skipped; a class with no usable processor reports null with the reason.
pub fn per_class_utilisation(before: &str, after: &str, topo: &crate::cpu_topology::Topology) -> Vec<(usize, Reading<f64>)> {
    let b = parse_per_cpu_times(before);
    let a = parse_per_cpu_times(after);
    let mut by_rank: std::collections::BTreeMap<usize, (f64, usize, usize)> = std::collections::BTreeMap::new();
    for core in &topo.cores {
        for &cpu in &core.logical {
            let entry = by_rank.entry(core.rank).or_insert((0.0, 0, core.logical.len()));
            if let (Some(bc), Some(ac)) = (b.get(&cpu), a.get(&cpu)) {
                if let Some(u) = cpu_utilisation_between(*bc, *ac).value {
                    entry.0 += u;
                    entry.1 += 1;
                }
            }
        }
    }
    by_rank
        .into_iter()
        .map(|(rank, (sum, used, _))| {
            if used == 0 {
                (rank, Reading::none("no per-processor readings for this class in /proc/stat"))
            } else {
                (rank, Reading::some(sum / used as f64))
            }
        })
        .collect()
}

/// Utilisation percent between two jiffy readings; `None` with a reason text when the span is unusable.
pub fn cpu_utilisation_between(before: CpuTimes, after: CpuTimes) -> Reading<f64> {
    let span = after.total.saturating_sub(before.total);
    if span == 0 {
        return Reading::none("the two processor readings are identical");
    }
    let idle = after.idle.saturating_sub(before.idle);
    Reading::some(span.saturating_sub(idle) as f64 * 100.0 / span as f64)
}

/// `/proc/self/stat` fields 14 and 15 (utime, stime) in clock ticks. The two fields behind them hold the time of ended
/// child processes; it arrives in one jump when a child ends, so it is left out.
/// The comm field (2) is parenthesised and may contain spaces or parens, so fields are counted
/// after the last `)`.
pub fn parse_process_ticks(stat: &str) -> Option<u64> {
    let close = stat.rfind(')')?;
    let rest = stat[close + 1..].trim_start();
    // rest starts at field 3 (state); utime is field 14, i.e. index 11 here.
    let fields: Vec<&str> = rest.split_whitespace().collect();
    let get = |i: usize| fields.get(i).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
    let ticks: u64 = get(11) + get(12);
    (fields.len() > 12).then_some(ticks)
}

/// `/proc/self/io`: the `read_bytes` line (bytes this process read from storage, not page cache).
pub fn parse_process_read_bytes(io: &str) -> Option<u64> {
    io.lines().find_map(|l| l.strip_prefix("read_bytes:")).and_then(|v| v.trim().parse().ok())
}

/// `/proc/self/status`: `VmRSS:` in kB.
pub fn parse_vm_rss_kb(status: &str) -> Option<u64> {
    status.lines().find_map(|l| l.strip_prefix("VmRSS:")).and_then(|v| v.split_whitespace().next()).and_then(|v| v.parse().ok())
}

/// `/proc/meminfo`: total and available memory in bytes (kB times 1024).
pub fn parse_meminfo(meminfo: &str) -> (Option<u64>, Option<u64>) {
    let get = |key: &str| {
        meminfo
            .lines()
            .find_map(|l| l.strip_prefix(key))
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|v| v.parse::<u64>().ok())
            .map(|kib| kib * 1024)
    };
    (get("MemTotal:"), get("MemAvailable:"))
}

/// AMD sysfs: the PCIe generation of a `max_link_speed`/`current_link_speed` file
/// ("16.0 GT/s PCIe" -> 4).
pub fn pcie_generation_of(speed: &str) -> Option<u32> {
    let rate: f64 = speed.split_whitespace().next()?.parse().ok()?;
    match rate {
        r if (r - 2.5).abs() < 0.01 => Some(1),
        r if (r - 5.0).abs() < 0.01 => Some(2),
        r if (r - 8.0).abs() < 0.01 => Some(3),
        r if (r - 16.0).abs() < 0.01 => Some(4),
        r if (r - 32.0).abs() < 0.01 => Some(5),
        r if (r - 64.0).abs() < 0.01 => Some(6),
        _ => None,
    }
}

/// A sysfs BDF device name such as `0000:03:00.0`.
pub fn is_bdf(name: &str) -> bool {
    let b = name.as_bytes();
    b.len() == 12
        && b[4] == b':'
        && b[7] == b':'
        && b[10] == b'.'
        && (b'0'..=b'7').contains(&b[11])
        && name[0..4].bytes().all(|c| c.is_ascii_hexdigit())
        && name[5..7].bytes().all(|c| c.is_ascii_hexdigit())
        && name[8..10].bytes().all(|c| c.is_ascii_hexdigit())
}

/// The sysfs device directories between the root port and `device_dir`, the device last.
/// The path is canonicalised first (render-node `device` entries are symlinks into the PCI tree),
/// so the BDF components of the real device appear; each hop directory itself is a symlink to the
/// same place, which is fine for reading its link files.
pub fn pcie_hops(device_dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let resolved = std::fs::canonicalize(device_dir).unwrap_or_else(|_| device_dir.to_path_buf());
    let mut out = Vec::new();
    let mut prefix = std::path::PathBuf::new();
    for part in resolved.components() {
        prefix.push(part.as_os_str());
        if part.as_os_str().to_str().is_some_and(is_bdf) {
            out.push(prefix.clone());
        }
    }
    out
}

// --------------------------------------------------------------------------------------------------
// AMD through sysfs (Linux). Directory layout follows the amdgpu driver: `gpu_busy_percent`,
// `mem_info_vram_used`/`_total` on the device, `temp1_input` (milli-degrees C), `power1_average`
// or `power1_input` (microwatts) and `power1_cap` under `hwmon/hwmonN`, and the PCIe link files
// `current_link_speed`/`current_link_width`/`max_link_speed`/`max_link_width` on the PCI device.
// Runtime power management: reading the sensor files wakes a suspended card, so a suspended card
// reports util 0 with sensors null, and an awake-but-unused card is read at most every 12 s.
// --------------------------------------------------------------------------------------------------

fn read_trim(path: &std::path::Path) -> Option<String> {
    std::fs::read_to_string(path).ok().map(|t| t.trim().to_owned())
}
fn read_int(path: &std::path::Path) -> Option<i64> {
    read_trim(path).and_then(|t| t.parse().ok())
}

/// The amdgpu device directory of the `index`-th AMD GPU in KFD order (CPU nodes skipped), or `None`
/// with the reason. `sysfs` is `/sys` in production and a fixture tree in tests.
pub fn amd_device_dir(sysfs: &std::path::Path, index: usize) -> Result<std::path::PathBuf, String> {
    let base = sysfs.join("class/kfd/kfd/topology/nodes");
    let mut entries: Vec<String> = match std::fs::read_dir(&base) {
        Ok(rd) => rd.flatten().filter_map(|e| e.file_name().to_str().map(str::to_owned)).filter(|n| n.chars().all(|c| c.is_ascii_digit())).collect(),
        Err(e) => return Err(format!("no KFD topology under {} ({e}); is this an AMD Linux system?", base.display())),
    };
    entries.sort_by_key(|n| n.parse::<usize>().unwrap_or(usize::MAX));
    let mut gpus = Vec::new();
    for n in &entries {
        let Ok(props) = std::fs::read_to_string(base.join(n).join("properties")) else { continue };
        let mut gfx = 0i64;
        let mut simd = 0i64;
        let mut minor: Option<String> = None;
        for line in props.lines() {
            let mut it = line.split_whitespace();
            match (it.next(), it.next()) {
                (Some("gfx_target_version"), Some(v)) => gfx = v.parse().unwrap_or(0),
                (Some("simd_count"), Some(v)) => simd = v.parse().unwrap_or(0),
                (Some("drm_render_minor"), Some(v)) => minor = Some(v.to_owned()),
                _ => {}
            }
        }
        if gfx == 0 || simd == 0 {
            continue;
        }
        gpus.push(minor);
    }
    let Some(minor) = gpus.get(index).cloned().flatten() else {
        return Err(format!("no AMD GPU at index {index} ({} found)", gpus.len()));
    };
    let dev = sysfs.join(format!("class/drm/renderD{minor}/device"));
    if dev.is_dir() {
        Ok(dev)
    } else {
        Err(format!("AMD device directory {} is missing", dev.display()))
    }
}

/// How many AMD GPUs the KFD topology lists (0 when there is no topology).
pub fn amd_gpu_count(sysfs: &std::path::Path) -> usize {
    let base = sysfs.join("class/kfd/kfd/topology/nodes");
    let Ok(rd) = std::fs::read_dir(&base) else { return 0 };
    let mut n = 0;
    for e in rd.flatten() {
        let Ok(props) = std::fs::read_to_string(e.path().join("properties")) else { continue };
        let mut gfx = 0i64;
        let mut simd = 0i64;
        for line in props.lines() {
            let mut it = line.split_whitespace();
            match (it.next(), it.next()) {
                (Some("gfx_target_version"), Some(v)) => gfx = v.parse().unwrap_or(0),
                (Some("simd_count"), Some(v)) => simd = v.parse().unwrap_or(0),
                _ => {}
            }
        }
        if gfx != 0 && simd != 0 {
            n += 1;
        }
    }
    n
}

/// PCIe link of an AMD card, kept apart on purpose: the card's own negotiated link
/// (`current_link_speed`/`current_link_width`) and its capability (`max_link_*`) are the
/// `pcie_generation`/`pcie_width` fields; the bottleneck of the whole path (the slowest/
/// narrowest hop between root port and card, from each hop's `max_link_*`) is separate
/// (`pcie_path_*`) and claimed only when every hop could be read.
/// (generation, width, generation_max, width_max, path_generation, path_width) of a PCIe link.
type PcieLink = (Reading<u32>, Reading<u32>, Reading<u32>, Reading<u32>, Reading<u32>, Reading<u32>);

fn amd_pcie_link(dev: &std::path::Path) -> PcieLink {
    let hops = pcie_hops(dev);
    let mut gens: Vec<u32> = Vec::new();
    let mut widths: Vec<u32> = Vec::new();
    let mut read_hops = 0usize;
    // Every hop except the card itself contributes its capability to the path bottleneck.
    let dev_key = std::fs::canonicalize(dev).unwrap_or_else(|_| dev.to_path_buf());
    for d in &hops {
        if d == &dev_key {
            continue;
        }
        let g = read_trim(&d.join("max_link_speed")).and_then(|t| pcie_generation_of(&t));
        let w = read_int(&d.join("max_link_width")).and_then(|v| u32::try_from(v).ok()).filter(|&v| v > 0);
        if g.is_some() || w.is_some() {
            read_hops += 1;
        }
        if let Some(g) = g {
            gens.push(g);
        }
        if let Some(w) = w {
            widths.push(w);
        }
    }
    let own_gen = read_trim(&dev.join("current_link_speed")).and_then(|t| pcie_generation_of(&t));
    let own_width = read_int(&dev.join("current_link_width")).and_then(|v| u32::try_from(v).ok()).filter(|&v| v > 0);
    // The card itself is the last hop, excluded above by its canonicalised path.
    let upstream = hops.iter().filter(|h| **h != dev_key).count();
    let whole_path = upstream > 0 && read_hops == upstream;
    let path_gen = if whole_path {
        gens.iter().min().copied().map_or_else(|| Reading::none("no PCIe link speed file on an upstream hop"), Reading::some)
    } else if upstream == 0 {
        own_gen.map_or_else(|| Reading::none("no PCIe link speed file"), Reading::some)
    } else {
        Reading::none("not every hop of the PCIe path could be read")
    };
    let path_width = if whole_path {
        widths.iter().min().copied().map_or_else(|| Reading::none("no PCIe link width file on an upstream hop"), Reading::some)
    } else if upstream == 0 {
        own_width.map_or_else(|| Reading::none("no PCIe link width file"), Reading::some)
    } else {
        Reading::none("not every hop of the PCIe path could be read")
    };
    let gen_max = read_trim(&dev.join("max_link_speed")).and_then(|t| pcie_generation_of(&t));
    let width_max = read_int(&dev.join("max_link_width")).and_then(|v| u32::try_from(v).ok());
    (
        own_gen.map_or_else(|| Reading::none("no PCIe link speed file"), Reading::some),
        own_width.map_or_else(|| Reading::none("no PCIe link width file"), Reading::some),
        gen_max.map_or_else(|| Reading::none("no PCIe link speed file"), Reading::some),
        width_max.map_or_else(|| Reading::none("no PCIe link width file"), Reading::some),
        path_gen,
        path_width,
    )
}

/// Graphics and memory clocks of an AMD card from its hwmon folder: `freq1_input` is the
/// graphics clock and `freq2_input` the memory clock, both in Hz. Fallback when a hwmon
/// folder carries neither: the DPM levels of `pp_dpm_sclk`/`pp_dpm_mclk` (the last active
/// level, marked `*`).
fn amd_clocks(dev: &std::path::Path, hwmon: &std::path::Path) -> (Reading<u32>, Reading<u32>) {
    let hz = |name: &str| read_int(&hwmon.join(name)).and_then(|v| u32::try_from(v / 1_000_000).ok()).filter(|&v| v > 0);
    let active_level = |file: &str| -> Option<u32> {
        let text = read_trim(&dev.join(file))?;
        for line in text.lines() {
            let line = line.trim();
            if line.ends_with('*') {
                // `1: 2100MHz *` (index: value*) or `2100MHz *`: the first field that parses
                // once a trailing "MHz" is stripped is the level.
                for token in line.trim_end_matches('*').split_whitespace() {
                    if let Ok(mhz) = token.trim_end_matches("MHz").parse::<u32>() {
                        if mhz > 0 {
                            return Some(mhz);
                        }
                    }
                }
            }
        }
        None
    };
    let clock = hz("freq1_input").map(Reading::some).unwrap_or_else(|| active_level("pp_dpm_sclk").map_or_else(|| Reading::none("no hwmon freq1_input and no active pp_dpm_sclk level"), Reading::some));
    let mem = hz("freq2_input").map(Reading::some).unwrap_or_else(|| active_level("pp_dpm_mclk").map_or_else(|| Reading::none("no hwmon freq2_input and no active pp_dpm_mclk level"), Reading::some));
    (clock, mem)
}

/// The `pcie_bw` file, parsed: sent messages, received messages and the maximum payload
/// size (MPS) of a PCIe packet, as the kernel documents it (`Documentation/gpu/amdgpu`:
/// the driver counts messages in the last second and sleeps one second per read). Throughput
/// in MB/s is only an estimate from the MPS (each message is at most one payload), so the
/// sampler reports the counts with that reason instead of a made-up rate. Returns
/// (sent, received, mps).
pub fn parse_pcie_bw(text: &str) -> (Option<u64>, Option<u64>, Option<i64>) {
    let mut it = text.split_whitespace();
    let sent = it.next().and_then(|v| v.parse().ok());
    let received = it.next().and_then(|v| v.parse().ok());
    let mps = it.next().and_then(|v| v.parse().ok());
    (sent, received, mps)
}

/// One AMD sample from a sysfs tree. `idle_since`/`last` implement the runtime-PM politeness above:
/// pass the previous full reading and the instant it was taken; returns the reading to reuse.
pub fn amd_sample(sysfs: &std::path::Path, index: usize, last: Option<&(GpuSample, Instant)>) -> GpuSample {
    let dev = match amd_device_dir(sysfs, index) {
        Ok(d) => d,
        Err(e) => return GpuSample::blank(index, "amd", &e),
    };
    let status = read_trim(&dev.join("power/runtime_status"));
    let usage = read_int(&dev.join("power/runtime_usage"));
    if matches!(status.as_deref(), Some("suspended" | "suspending")) {
        let mut s = last.map(|(g, _)| g.clone()).unwrap_or_else(|| GpuSample::blank(index, "amd", "card suspended"));
        s.index = index;
        s.utilisation_percent = Reading::some(0);
        s.memory_used_bytes = Reading::none("card suspended (runtime power management)");
        s.temperature_c = Reading::none("card suspended (runtime power management)");
        s.power_w = Reading::none("card suspended (runtime power management)");
        s.clock_mhz = Reading::none("card suspended (runtime power management)");
        s.memory_clock_mhz = Reading::none("card suspended (runtime power management)");
        s.pcie_rx_mb_s = Reading::none("card suspended (runtime power management)");
        s.pcie_tx_mb_s = Reading::none("card suspended (runtime power management)");
        s.unavailable = vec![
            "memory_used_bytes: card suspended (runtime power management)".into(),
            "temperature_c: card suspended (runtime power management)".into(),
            "power_w: card suspended (runtime power management)".into(),
            "clock_mhz: card suspended (runtime power management)".into(),
            "memory_clock_mhz: card suspended (runtime power management)".into(),
            "pcie_rx_mb_s: card suspended (runtime power management)".into(),
            "pcie_tx_mb_s: card suspended (runtime power management)".into(),
        ];
        return s;
    }
    if status.as_deref() == Some("active") && usage == Some(0) {
        if let Some((g, at)) = last {
            if at.elapsed() < Duration::from_secs(12) {
                return g.clone();
            }
        }
    }
    amd_sample_full(&dev, index)
}

fn amd_sample_full(dev: &std::path::Path, index: usize) -> GpuSample {
    let mut unavailable: Vec<String> = Vec::new();
    let mut note = |r: &Reading<u32>, field: &str| {
        if let Some(reason) = &r.reason {
            unavailable.push(format!("{field}: {reason}"));
        }
    };
    let name = read_trim(&dev.join("product_name")).filter(|s| !s.is_empty()).map_or_else(|| Reading::some("AMD Radeon".into()), Reading::some);
    let util = read_int(&dev.join("gpu_busy_percent")).and_then(|v| u32::try_from(v).ok()).map_or_else(|| Reading::none("no gpu_busy_percent file"), Reading::some);
    let mem_used = read_int(&dev.join("mem_info_vram_used")).and_then(|v| u64::try_from(v).ok()).map_or_else(|| Reading::none("no mem_info_vram_used file"), Reading::some);
    let mem_total = read_int(&dev.join("mem_info_vram_total")).and_then(|v| u64::try_from(v).ok()).filter(|&v| v > 0).map_or_else(|| Reading::none("no mem_info_vram_total file"), Reading::some);
    let hwmon = std::fs::read_dir(dev.join("hwmon")).ok().and_then(|mut rd| rd.next()).map(|e| e.map(|e| e.path()).unwrap_or_default());
    let (temp, power, power_limit, clock_mhz, memory_clock_mhz) = match &hwmon {
        Some(hw) => {
            let temp = read_int(&hw.join("temp1_input")).map(|v| v as f64 / 1000.0).map_or_else(|| Reading::none("no hwmon temp1_input file"), Reading::some);
            let p = read_int(&hw.join("power1_average")).or_else(|| read_int(&hw.join("power1_input")));
            let power = p.map(|v| v as f64 / 1e6).map_or_else(|| Reading::none("no hwmon power1 file"), Reading::some);
            let cap = read_int(&hw.join("power1_cap")).map(|v| v as f64 / 1e6).map_or_else(|| Reading::none("no hwmon power1_cap file"), Reading::some);
            let (clock, mem_clock) = amd_clocks(dev, hw);
            (temp, power, cap, clock, mem_clock)
        }
        None => {
            let r = "no hwmon folder under the AMD device";
            (Reading::none(r), Reading::none(r), Reading::none(r), Reading::none(r), Reading::none(r))
        }
    };
    let (gen, width, gen_max, width_max, path_gen, path_width) = amd_pcie_link(dev);
    for (r, f) in [(&util, "utilisation_percent"), (&gen, "pcie_generation"), (&gen_max, "pcie_generation_max"), (&width, "pcie_width"), (&width_max, "pcie_width_max")] {
        note(r, f);
    }
    if let Some(reason) = &mem_used.reason {
        unavailable.push(format!("memory_used_bytes: {reason}"));
    }
    if let Some(reason) = &mem_total.reason {
        unavailable.push(format!("memory_total_bytes: {reason}"));
    }
    if let Some(reason) = &temp.reason {
        unavailable.push(format!("temperature_c: {reason}"));
    }
    if let Some(reason) = &power.reason {
        unavailable.push(format!("power_w: {reason}"));
    }
    if let Some(reason) = &power_limit.reason {
        unavailable.push(format!("power_limit_w: {reason}"));
    }
    if let Some(reason) = &clock_mhz.reason {
        unavailable.push(format!("clock_mhz: {reason}"));
    }
    if let Some(reason) = &memory_clock_mhz.reason {
        unavailable.push(format!("memory_clock_mhz: {reason}"));
    }
    if let Some(reason) = &path_gen.reason {
        unavailable.push(format!("pcie_path_generation: {reason}"));
    }
    if let Some(reason) = &path_width.reason {
        unavailable.push(format!("pcie_path_width: {reason}"));
    }
    // `pcie_bw` exists on pre-RDNA discrete cards (the kernel waits one second per read and
    // counts messages, not bytes), so a throughput in MB/s would be an MPS estimate, never a
    // measurement: the counts stay available in the docs, the rate stays null with this reason.
    unavailable.push("pcie_rx_mb_s: the amdgpu pcie_bw file counts messages, not bytes (kernel documentation, gpu/amdgpu), so no MB/s rate is reported".into());
    unavailable.push("pcie_tx_mb_s: the amdgpu pcie_bw file counts messages, not bytes (kernel documentation, gpu/amdgpu), so no MB/s rate is reported".into());
    unavailable.push("driver_version: the amdgpu sysfs files do not report a driver version".into());
    GpuSample {
        index,
        name,
        vendor: "amd",
        utilisation_percent: util,
        memory_used_bytes: mem_used,
        memory_total_bytes: mem_total,
        temperature_c: temp,
        power_w: power,
        power_limit_w: power_limit,
        clock_mhz,
        memory_clock_mhz,
        pcie_generation: gen,
        pcie_generation_max: gen_max,
        pcie_width: width,
        pcie_width_max: width_max,
        pcie_path_generation: path_gen,
        pcie_path_width: path_width,
        pcie_rx_mb_s: Reading::none("the amdgpu pcie_bw file counts messages, not bytes, so no MB/s rate is reported"),
        pcie_tx_mb_s: Reading::none("the amdgpu pcie_bw file counts messages, not bytes, so no MB/s rate is reported"),
        driver_version: Reading::none("the amdgpu sysfs files do not report a driver version"),
        unavailable,
    }
}

// --------------------------------------------------------------------------------------------------
// NVIDIA through NVML, loaded at run time. Signatures follow the official `nvml.h`:
// `nvmlInit_v2`, `nvmlDeviceGetCount_v2`, `nvmlDeviceGetHandleByIndex_v2`,
// `nvmlDeviceGetName(device, char* name, unsigned int length)`,
// `nvmlDeviceGetUtilizationRates(device, nvmlUtilization_t*)` with `{unsigned int gpu, memory}`,
// `nvmlDeviceGetMemoryInfo(device, nvmlMemory_t*)` with `{unsigned long long total, free, used}`,
// `nvmlDeviceGetTemperature(device, nvmlTemperatureSensors_t=0 /*GPU*/, unsigned int*)`,
// `nvmlDeviceGetPowerUsage`/`nvmlDeviceGetEnforcedPowerLimit` (milliwatts),
// `nvmlDeviceGetCurrPcieLinkGeneration`/`nvmlDeviceGetMaxPcieLinkGeneration` and
// `...LinkWidth` (generation / lanes), `nvmlDeviceGetPcieThroughput(device, counter, unsigned int*)`
// in KB/s with counter 0 = TX, 1 = RX, `nvmlDeviceGetClock(device, clock type 0=graphics, unsigned int*)`
// in MHz, `nvmlDeviceGetClockInfo(device, clock id 0=graphics /*NVML_CLOCK_GRAPHICS*/, unsigned int*)`
// in MHz, and `nvmlSystemGetDriverVersion(char*, unsigned int)`.
// Every call is guarded; a failure leaves the field null with the NVML result code as the reason.
// --------------------------------------------------------------------------------------------------

mod nvml {
    use super::{GpuSample, Reading};
    use std::ffi::{c_char, c_uint, c_ulonglong, c_void, CStr};

    #[repr(C)]
    #[derive(Default)]
    struct Util {
        gpu: c_uint,
        memory: c_uint,
    }
    #[repr(C)]
    #[derive(Default)]
    struct Mem {
        total: c_ulonglong,
        free: c_ulonglong,
        used: c_ulonglong,
    }

    type InitFn = unsafe extern "C" fn() -> std::ffi::c_int;
    type CountFn = unsafe extern "C" fn(*mut c_uint) -> std::ffi::c_int;
    type HandleFn = unsafe extern "C" fn(c_uint, *mut *mut c_void) -> std::ffi::c_int;
    type NameFn = unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> std::ffi::c_int;
    type UtilFn = unsafe extern "C" fn(*mut c_void, *mut Util) -> std::ffi::c_int;
    type MemFn = unsafe extern "C" fn(*mut c_void, *mut Mem) -> std::ffi::c_int;
    type UintDevFn = unsafe extern "C" fn(*mut c_void, *mut c_uint) -> std::ffi::c_int;
    type TempFn = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> std::ffi::c_int;
    type ClockFn = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> std::ffi::c_int;
    type ThroughputFn = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> std::ffi::c_int;
    type DriverFn = unsafe extern "C" fn(*mut c_char, c_uint) -> std::ffi::c_int;
    type ShutdownFn = unsafe extern "C" fn() -> std::ffi::c_int;

    pub struct Nvml {
        _lib: libloading::Library,
        shutdown: Option<ShutdownFn>,
        count: CountFn,
        handle: HandleFn,
        // Every sensor function is looked up on its own: one missing symbol leaves only its
        // field null, never the whole card.
        name: Option<NameFn>,
        util: Option<UtilFn>,
        mem: Option<MemFn>,
        temp: Option<TempFn>,
        power: Option<UintDevFn>,
        power_limit: Option<UintDevFn>,
        pcie_gen: Option<UintDevFn>,
        pcie_gen_max: Option<UintDevFn>,
        pcie_width: Option<UintDevFn>,
        pcie_width_max: Option<UintDevFn>,
        pcie_throughput: Option<ThroughputFn>,
        clock_graphics: Option<ClockFn>,
        clock_memory: Option<ClockFn>,
        driver: Option<DriverFn>,
    }

    fn result_reason(code: std::ffi::c_int) -> String {
        format!("NVML returned {code}")
    }

    impl Nvml {
        /// Loads the driver library (`FLLM_NVML_PATH` overrides the search). `Err` names the file tried.
        pub fn load(path_override: Option<&str>) -> Result<Self, String> {
            let candidates: Vec<String> = match path_override {
                Some(p) if !p.trim().is_empty() => vec![p.trim().to_owned()],
                _ => {
                    if cfg!(windows) {
                        vec!["nvml.dll".into()]
                    } else {
                        vec!["libnvidia-ml.so.1".into(), "libnvidia-ml.so".into()]
                    }
                }
            };
            let mut last_err = String::new();
            let mut lib: Option<libloading::Library> = None;
            for cand in &candidates {
                match unsafe { libloading::Library::new(cand) } {
                    Ok(l) => {
                        lib = Some(l);
                        break;
                    }
                    Err(e) => last_err = format!("{cand}: {e}"),
                }
            }
            let lib = lib.ok_or_else(|| format!("the NVML library ({}) could not be loaded: {last_err}", candidates.join(", ")))?;
            Self::from_lib(lib)
        }

        fn from_lib(lib: libloading::Library) -> Result<Self, String> {
            macro_rules! get {
                ($t:ty, $name:expr) => {
                    unsafe { *lib.get::<$t>($name.as_bytes()).map_err(|e| format!("NVML has no {}: {e}", $name))? }
                };
            }
            macro_rules! opt {
                ($t:ty, $name:expr) => {
                    unsafe { lib.get::<$t>($name.as_bytes()).ok().map(|s| *s) }
                };
            }
            let init: InitFn = get!(InitFn, "nvmlInit_v2");
            let code = unsafe { init() };
            if code != 0 {
                return Err(format!("nvmlInit_v2 returned {code}"));
            }
            Ok(Self {
                count: get!(CountFn, "nvmlDeviceGetCount_v2"),
                handle: get!(HandleFn, "nvmlDeviceGetHandleByIndex_v2"),
                name: opt!(NameFn, "nvmlDeviceGetName"),
                util: opt!(UtilFn, "nvmlDeviceGetUtilizationRates"),
                mem: opt!(MemFn, "nvmlDeviceGetMemoryInfo"),
                temp: opt!(TempFn, "nvmlDeviceGetTemperature"),
                power: opt!(UintDevFn, "nvmlDeviceGetPowerUsage"),
                power_limit: opt!(UintDevFn, "nvmlDeviceGetEnforcedPowerLimit"),
                pcie_gen: opt!(UintDevFn, "nvmlDeviceGetCurrPcieLinkGeneration"),
                pcie_gen_max: opt!(UintDevFn, "nvmlDeviceGetMaxPcieLinkGeneration"),
                pcie_width: opt!(UintDevFn, "nvmlDeviceGetCurrPcieLinkWidth"),
                pcie_width_max: opt!(UintDevFn, "nvmlDeviceGetMaxPcieLinkWidth"),
                pcie_throughput: opt!(ThroughputFn, "nvmlDeviceGetPcieThroughput"),
                clock_graphics: opt!(ClockFn, "nvmlDeviceGetClockInfo"),
                clock_memory: opt!(ClockFn, "nvmlDeviceGetClockInfo"),
                driver: opt!(DriverFn, "nvmlSystemGetDriverVersion"),
                shutdown: opt!(ShutdownFn, "nvmlShutdown"),
                _lib: lib,
            })
        }

        fn missing(name: &str) -> Reading<u32> {
            Reading::none(format!("the NVML library has no {name}"))
        }

        pub fn device_count(&self) -> Result<u32, String> {
            let mut n = 0u32;
            let code = unsafe { (self.count)(&mut n) };
            if code != 0 {
                return Err(result_reason(code));
            }
            Ok(n)
        }

        fn handle(&self, index: usize) -> Result<*mut c_void, String> {
            let mut h: *mut c_void = std::ptr::null_mut();
            let code = unsafe { (self.handle)(index as c_uint, &mut h) };
            if code != 0 || h.is_null() {
                return Err(result_reason(code));
            }
            Ok(h)
        }

        fn uint_reading(&self, f: Option<UintDevFn>, name: &str, dev: *mut c_void) -> Reading<u32> {
            let Some(f) = f else { return Self::missing(name) };
            let mut v = 0u32;
            let code = unsafe { f(dev, &mut v) };
            if code == 0 {
                Reading::some(v)
            } else {
                Reading::none(result_reason(code))
            }
        }

        pub fn sample(&self, index: usize) -> GpuSample {
            let dev = match self.handle(index) {
                Ok(h) => h,
                Err(e) => return GpuSample::blank(index, "nvidia", &e),
            };
            let mut unavailable: Vec<String> = Vec::new();
            let mut note = |r: &str| unavailable.push(r.to_owned());
            let name: Reading<String> = match self.name {
                Some(f) => unsafe {
                    let mut buf = vec![0 as c_char; 96];
                    let code = f(dev, buf.as_mut_ptr(), 96);
                    if code == 0 {
                        let cstr = CStr::from_ptr(buf.as_ptr());
                        Reading::some(cstr.to_string_lossy().trim_matches('\0').trim().to_owned())
                    } else {
                        Reading::none(result_reason(code))
                    }
                },
                None => Reading::none("the NVML library has no nvmlDeviceGetName"),
            };
            let util: Reading<u32> = match self.util {
                Some(f) => unsafe {
                    let mut u = Util::default();
                    let code = f(dev, &mut u);
                    if code == 0 {
                        Reading::some(u.gpu)
                    } else {
                        Reading::none(result_reason(code))
                    }
                },
                None => Self::missing("nvmlDeviceGetUtilizationRates"),
            };
            let (mem_used, mem_total): (Reading<u64>, Reading<u64>) = match self.mem {
                Some(f) => unsafe {
                    let mut m = Mem::default();
                    let code = f(dev, &mut m);
                    if code == 0 {
                        (Reading::some(m.used), Reading::some(m.total))
                    } else {
                        let r = result_reason(code);
                        (Reading::none(r.clone()), Reading::none(r))
                    }
                },
                None => {
                    let r = "the NVML library has no nvmlDeviceGetMemoryInfo".to_owned();
                    (Reading::none(r.clone()), Reading::none(r))
                }
            };
            let temp: Reading<f64> = match self.temp {
                Some(f) => unsafe {
                    let mut v = 0u32;
                    let code = f(dev, 0, &mut v); // NVML_TEMPERATURE_GPU
                    if code == 0 {
                        Reading::some(v as f64)
                    } else {
                        Reading::none(result_reason(code))
                    }
                },
                None => {
                    let r = Self::missing("nvmlDeviceGetTemperature");
                    Reading::none(r.reason.unwrap_or_default())
                }
            };
            let mw = |f: Option<UintDevFn>, sym: &str| -> Reading<f64> {
                let r = self.uint_reading(f, sym, dev);
                match r.value {
                    Some(v) => Reading::some(v as f64 / 1000.0),
                    None => Reading::none(r.reason.unwrap_or_default()),
                }
            };
            let power = mw(self.power, "nvmlDeviceGetPowerUsage");
            let power_limit = mw(self.power_limit, "nvmlDeviceGetEnforcedPowerLimit");
            let gen = self.uint_reading(self.pcie_gen, "nvmlDeviceGetCurrPcieLinkGeneration", dev);
            let gen_max = self.uint_reading(self.pcie_gen_max, "nvmlDeviceGetMaxPcieLinkGeneration", dev);
            let width = self.uint_reading(self.pcie_width, "nvmlDeviceGetCurrPcieLinkWidth", dev);
            let width_max = self.uint_reading(self.pcie_width_max, "nvmlDeviceGetMaxPcieLinkWidth", dev);
            let clock = |id: u32, f: Option<ClockFn>| -> Reading<u32> {
                let Some(f) = f else { return Self::missing("nvmlDeviceGetClockInfo") };
                let mut v = 0u32;
                let code = unsafe { f(dev, id, &mut v) };
                if code == 0 {
                    Reading::some(v)
                } else {
                    Reading::none(result_reason(code))
                }
            };
            // NVML_CLOCK_GRAPHICS = 0, NVML_CLOCK_SM = 1, NVML_CLOCK_MEM = 2; GetClockInfo takes the id.
            let clock_mhz = clock(0, self.clock_graphics);
            let mem_clock_mhz = clock(2, self.clock_memory);
            let throughput = |counter: u32| -> Reading<f64> {
                let Some(f) = self.pcie_throughput else { return Reading::none("the NVML library has no nvmlDeviceGetPcieThroughput") };
                let mut v = 0u32;
                let code = unsafe { f(dev, counter, &mut v) };
                if code == 0 {
                    // KB/s -> MB/s; absurd values (a wrapped counter on some cards) are dropped.
                    let mb = v as f64 / 1024.0;
                    if mb > 150.0 * 1024.0 {
                        Reading::none("PCIe throughput looks wrapped; cannot be trusted")
                    } else {
                        Reading::some(mb)
                    }
                } else {
                    Reading::none(result_reason(code))
                }
            };
            let tx = throughput(0);
            let rx = throughput(1);
            let driver: Reading<String> = match self.driver {
                Some(f) => unsafe {
                    let mut buf = vec![0 as c_char; 80];
                    let code = f(buf.as_mut_ptr(), 80);
                    if code == 0 {
                        Reading::some(CStr::from_ptr(buf.as_ptr()).to_string_lossy().trim_matches('\0').trim().to_owned())
                    } else {
                        Reading::none(result_reason(code))
                    }
                },
                None => Reading::none("the NVML library has no nvmlSystemGetDriverVersion"),
            };
            for (field, reason) in [
                ("name", &name.reason),
                ("utilisation_percent", &util.reason),
                ("memory_used_bytes", &mem_used.reason),
                ("memory_total_bytes", &mem_total.reason),
                ("temperature_c", &temp.reason),
                ("power_w", &power.reason),
                ("power_limit_w", &power_limit.reason),
                ("clock_mhz", &clock_mhz.reason),
                ("memory_clock_mhz", &mem_clock_mhz.reason),
                ("pcie_generation", &gen.reason),
                ("pcie_generation_max", &gen_max.reason),
                ("pcie_width", &width.reason),
                ("pcie_width_max", &width_max.reason),
                ("pcie_rx_mb_s", &rx.reason),
                ("pcie_tx_mb_s", &tx.reason),
                ("driver_version", &driver.reason),
            ] {
                if let Some(r) = reason {
                    note(&format!("{field}: {r}"));
                }
            }
            GpuSample {
                index,
                name,
                vendor: "nvidia",
                utilisation_percent: util,
                memory_used_bytes: mem_used,
                memory_total_bytes: mem_total,
                temperature_c: temp,
                power_w: power,
                power_limit_w: power_limit,
                clock_mhz,
                memory_clock_mhz: mem_clock_mhz,
                pcie_generation: gen.clone(),
                pcie_generation_max: gen_max,
                pcie_width: width.clone(),
                pcie_width_max: width_max,
                pcie_path_generation: gen.clone(),
                pcie_path_width: width.clone(),
                pcie_rx_mb_s: rx,
                pcie_tx_mb_s: tx,
                driver_version: driver,
                unavailable,
            }
        }
    }

    impl Drop for Nvml {
        fn drop(&mut self) {
            if let Some(shutdown) = self.shutdown {
                unsafe {
                    let _ = shutdown();
                }
            }
        }
    }

    /// All NVIDIA cards from a freshly loaded library (tests; the sampler keeps its own
    /// loaded handle instead of opening one per pass).
    #[cfg(test)]
    pub fn samples(path_override: Option<&str>) -> Result<Vec<GpuSample>, String> {
        let nv = Nvml::load(path_override)?;
        let n = nv.device_count()?;
        Ok((0..n as usize).map(|i| nv.sample(i)).collect())
    }
}

/// Ticks per second of `host::process_ticks` on every system.
const TICKS_PER_SECOND: f64 = 100.0;

/// Container memory limit and headroom in bytes, through the one reader `expert_cache`
/// and this sampler share (v2 `memory.max` and v1 `memory.limit_in_bytes`). `None` when
/// unlimited or unreadable. `proc_cgroup`/`cgroup_root` are parameters so tests use a
/// fixture tree.
#[cfg(target_os = "linux")]
fn cgroup_limit_and_headroom(proc_cgroup: &str, cgroup_root: &std::path::Path) -> Option<(u64, Option<u64>)> {
    crate::expert_cache::cgroup_memory_limit_and_headroom(proc_cgroup, cgroup_root)
}
#[cfg(not(target_os = "linux"))]
fn cgroup_limit_and_headroom(_proc_cgroup: &str, _cgroup_root: &std::path::Path) -> Option<(u64, Option<u64>)> {
    None
}

/// Memory use of this container: total (its limit when limited) and available (limit minus use).
/// Falls back to the host figures when no limit exists.
fn memory_sample(host: host::Memory) -> MemorySample {
    let (host_total, host_avail, rss) = (host.total, host.available, host.resident);
    // only Linux has this file: elsewhere there is no limit
    let (limit, headroom) = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .and_then(|mine| cgroup_limit_and_headroom(&mine, std::path::Path::new("/sys/fs/cgroup")))
        .map(|(l, h)| (Some(l), h))
        .unwrap_or((None, None));
    let mut unavailable = Vec::new();
    let (total, avail, limited) = match (host_total, limit) {
        (Some(host), Some(lim)) if lim < host => {
            // the limit is the total, and what is left comes from the accounting of the container
            (Reading::some(lim), headroom.map_or_else(|| Reading::none("container available memory is not exposed"), Reading::some), true)
        }
        (Some(host), _) => (Reading::some(host), host_avail.map_or_else(|| Reading::none("available memory is not exposed on this system"), Reading::some), false),
        (None, Some(lim)) => (Reading::some(lim), headroom.map_or_else(|| Reading::none("container available memory is not exposed"), Reading::some), true),
        (None, None) => (Reading::none("host memory is not exposed on this system"), Reading::none("host memory is not exposed on this system"), false),
    };
    if let Some(r) = &total.reason {
        unavailable.push(format!("memory_total_bytes: {r}"));
    }
    if let Some(r) = &avail.reason {
        unavailable.push(format!("memory_available_bytes: {r}"));
    }
    let used = match (&total.value, &avail.value) {
        (Some(t), Some(a)) => Reading::some(t.saturating_sub(*a)),
        _ => Reading::none("total or available memory is unknown"),
    };
    if let Some(r) = &used.reason {
        unavailable.push(format!("memory_used_bytes: {r}"));
    }
    let rss_reading = rss.map_or_else(|| Reading::none("this process's resident memory is not exposed on this system"), Reading::some);
    if let Some(r) = &rss_reading.reason {
        unavailable.push(format!("process_rss_bytes: {r}"));
    }
    MemorySample { total_bytes: total, available_bytes: avail, used_bytes: used, process_rss_bytes: rss_reading, container_limited: limited, unavailable }
}

/// Previous readings the sampler keeps between passes (for rates over the interval).
#[derive(Default)]
struct Prev {
    cpu: Option<CpuTimes>,
    ticks: Option<u64>,
    ticks_at: Option<Instant>,
    read_bytes: Option<u64>,
    read_at: Option<Instant>,
    amd_last: Vec<Option<(GpuSample, Instant)>>,
    /// The previous whole `/proc/stat` text, for the per-class window of the next pass.
    prev_stat_text: Option<String>,
    /// The loaded NVML library, kept for the sampler's life: opened once, shut down on drop.
    nvml: Option<nvml::Nvml>,
    /// When the last failed NVML load happened; retried at most every 30 s.
    nvml_missing_at: Option<Instant>,
    nvml_missing_reason: Option<String>,
}

/// One full sample pass. Runs on the sampler thread only.
fn sample_once(prev: &mut Prev, nvml_path: &str, sysfs: &std::path::Path) -> Sample {
    let started = Instant::now();
    // Cards.
    let mut gpus: Vec<GpuSample> = Vec::new();
    {
        // NVML is loaded at run time in every build (libloading is always linked), so a Vulkan
        // or CPU build on an NVIDIA card still reports its sensors. The library is opened
        // once and kept in `prev`; a missing library is retried at most every 30 s.
        let retry_due = prev
            .nvml_missing_at
            .is_none_or(|at| at.elapsed() >= Duration::from_secs(30));
        if prev.nvml.is_none() && retry_due {
            match nvml::Nvml::load(Some(nvml_path).filter(|p| !p.is_empty())) {
                Ok(nv) => {
                    prev.nvml = Some(nv);
                    prev.nvml_missing_at = None;
                    prev.nvml_missing_reason = None;
                }
                Err(e) => {
                    prev.nvml_missing_at = Some(Instant::now());
                    prev.nvml_missing_reason = Some(e);
                }
            }
        }
        match &prev.nvml {
            Some(nv) => match nv.device_count() {
                Ok(n) => {
                    for i in 0..n as usize {
                        gpus.push(nv.sample(i));
                    }
                }
                Err(e) => gpus.push(GpuSample::blank(0, "nvidia", &e)),
            },
            None => {
                // No NVML library: only add a blank row when a path was forced or an NVIDIA
                // device is in the inventory (a plain CPU build stays quiet).
                let forced = !nvml_path.is_empty();
                if forced || crate::devices::inventory().iter().any(|d| d.backend == "cuda") {
                    let reason = prev.nvml_missing_reason.clone().unwrap_or_else(|| "the NVML library could not be loaded".into());
                    gpus.push(GpuSample::blank(0, "nvidia", &reason));
                }
            }
        }
    }
    if cfg!(target_os = "linux") {
        let n_amd = amd_gpu_count(sysfs);
        if prev.amd_last.len() < n_amd {
            prev.amd_last.resize_with(n_amd, || None);
        }
        for i in 0..n_amd {
            let s = amd_sample(sysfs, i, prev.amd_last.get(i).and_then(Option::as_ref));
            if s.utilisation_percent.is_some() || s.memory_total_bytes.is_some() {
                prev.amd_last[i] = Some((s.clone(), Instant::now()));
            }
            gpus.push(s);
        }
    }
    // Processor: two readings a short span apart (the span is the previous sample when there is one,
    // else a 100 ms wait inside this sampler pass).
    let (cpu_reading, ticks_now) = {
        let now_times = host::cpu_times();
        let now_ticks = host::process_ticks();
        let now_stat_text = std::fs::read_to_string("/proc/stat").ok();
        let per_class = match (&prev.prev_stat_text, &now_stat_text) {
            (Some(before), Some(after)) => {
                let topo = crate::cpu_topology::detect();
                per_class_utilisation(before, after, topo)
            }
            _ => Vec::new(),
        };
        if let Some(text) = now_stat_text {
            prev.prev_stat_text = Some(text);
        }
        let (span_s, util) = match (prev.cpu, now_times) {
            (Some(before), Some(after)) => {
                let span = prev.ticks_at.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
                (span, cpu_utilisation_between(before, after))
            }
            _ => {
                std::thread::sleep(Duration::from_millis(100));
                let after2 = host::cpu_times();
                let span = 0.1f64;
                let util = match (now_times, after2) {
                    (Some(b), Some(a)) => cpu_utilisation_between(b, a),
                    _ => Reading::none("processor times are not exposed on this system"),
                };
                (span, util)
            }
        };
        let proc_pct = match (prev.ticks, now_ticks, prev.ticks_at) {
            (Some(before), Some(after), Some(at)) => {
                let span = at.elapsed().as_secs_f64();
                if span > 0.0 {
                    Reading::some((after.saturating_sub(before)) as f64 / TICKS_PER_SECOND / span * 100.0)
                } else {
                    Reading::none("zero-length sample span")
                }
            }
            _ => Reading::none("first sample: no earlier process-time reading"),
        };
        (CpuSample {
            utilisation_percent: util,
            per_class,
            process_percent: proc_pct,
            process_ticks: now_ticks,
            span_s,
            unavailable: Vec::new(),
        }, now_ticks)
    };
    if let Some(t) = host::cpu_times() {
        prev.cpu = Some(t);
    }
    prev.ticks = ticks_now;
    prev.ticks_at = Some(Instant::now());
    // Memory.
    let mem = memory_sample(host::memory());
    // Disk reads of this process.
    let read_now = host::process_read_bytes();
    let (rate, unavailable_disk) = match (prev.read_bytes, read_now, prev.read_at) {
        (Some(before), Some(after), Some(at)) => {
            let span = at.elapsed().as_secs_f64();
            if span > 0.0 {
                (Reading::some(after.saturating_sub(before) as f64 / span), Vec::new())
            } else {
                (Reading::none("zero-length sample span"), vec!["process_read_bytes_per_s: zero-length sample span".into()])
            }
        }
        _ => {
            if read_now.is_some() {
                (Reading::none("first sample: no earlier read-bytes reading"), vec!["process_read_bytes_per_s: first sample".into()])
            } else {
                (Reading::none("this process's disk reads are not exposed on this system"), vec!["process_read_bytes_per_s: not exposed on this system".into(), "process_read_bytes_total: not exposed on this system".into()])
            }
        }
    };
    let disk = DiskSample {
        process_read_bytes_total: read_now.map_or_else(|| Reading::none("this process's disk reads are not exposed on this system"), Reading::some),
        process_read_bytes_per_s: rate,
        unavailable: unavailable_disk,
    };
    prev.read_bytes = read_now;
    prev.read_at = Some(Instant::now());
    let mut cpu = cpu_reading;
    if let Some(r) = &cpu.utilisation_percent.reason {
        cpu.unavailable.push(format!("utilisation_percent: {r}"));
    }
    if let Some(r) = &cpu.process_percent.reason {
        cpu.unavailable.push(format!("process_percent: {r}"));
    }
    Sample {
        sampled_at_unix_s: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()),
        gpus,
        cpu,
        memory: mem,
        disk,
        probe_ns: started.elapsed().as_nanos() as u64,
    }
}

// --------------------------------------------------------------------------------------------------
// The lazy sampler: started by the first telemetry request, stopped after 10 s without one.
// One thread; a stuck driver call delays the next sample (visible as `stale`), never a request.
// --------------------------------------------------------------------------------------------------

/// Shared sampler state. One thread samples; `sample_owner` marks whether a sample pass is in
/// flight, so a request that needs a fresh sample joins the running pass instead of starting a
/// second one beside it.
pub struct Sampler {
    history: Mutex<VecDeque<Sample>>,
    last_request: AtomicU64,
    running: AtomicBool,
    sample_owner: AtomicBool,
    samples_taken: AtomicU64,
    started: Instant,
    nvml_path: String,
    sysfs: std::path::PathBuf,
}

static SAMPLER: OnceLock<Arc<Sampler>> = OnceLock::new();

/// The process-wide sampler (created on first use, no thread until [`Sampler::touch`]).
pub fn sampler() -> Arc<Sampler> {
    SAMPLER
        .get_or_init(|| {
            Arc::new(Sampler {
                history: Mutex::new(VecDeque::new()),
                last_request: AtomicU64::new(0),
                running: AtomicBool::new(false),
                sample_owner: AtomicBool::new(false),
                samples_taken: AtomicU64::new(0),
                started: Instant::now(),
                nvml_path: std::env::var("FLLM_NVML_PATH").unwrap_or_default(),
                sysfs: std::env::var("FLLM_SYSFS_ROOT").map(std::path::PathBuf::from).unwrap_or_else(|_| std::path::PathBuf::from("/sys")),
            })
        })
        .clone()
}

/// A second sampler over fixture paths (tests): its own history, thread started by `touch`.
pub fn sampler_at(nvml_path: &str, sysfs: &std::path::Path) -> Arc<Sampler> {
    Arc::new(Sampler {
        history: Mutex::new(VecDeque::new()),
        last_request: AtomicU64::new(0),
        running: AtomicBool::new(false),
        sample_owner: AtomicBool::new(false),
        samples_taken: AtomicU64::new(0),
        started: Instant::now(),
        nvml_path: nvml_path.to_owned(),
        sysfs: sysfs.to_path_buf(),
    })
}

impl Sampler {
    /// A telemetry request arrived: note the time and start the thread when needed (idempotent).
    pub fn touch(self: &Arc<Self>) {
        self.last_request.store(self.started.elapsed().as_millis() as u64, Relaxed);
        if !self.running.swap(true, Relaxed) {
            let me = self.clone();
            std::thread::Builder::new()
                .name("fllm-telemetry".into())
                .spawn(move || me.run_loop())
                .ok();
        }
    }

    fn run_loop(self: Arc<Self>) {
        let mut prev = Prev::default();
        loop {
            let idle_ms = self.started.elapsed().as_millis() as u64;
            let last = self.last_request.load(Relaxed);
            if idle_ms.saturating_sub(last) > STOP_AFTER.as_millis() as u64 && self.samples_taken.load(Relaxed) > 0 {
                self.running.store(false, Relaxed);
                return;
            }
            // One pass at a time: a request that needs a fresh sample joins this pass (see
            // `fresh_or_wait`) instead of sampling beside it.
            if self.sample_owner.swap(true, Relaxed) {
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
            let sample = probe_or_empty(|| sample_once(&mut prev, &self.nvml_path, &self.sysfs));
            self.store_sample(sample);
            self.sample_owner.store(false, Relaxed);
            std::thread::sleep(SAMPLE_INTERVAL);
        }
    }

    fn store_sample(&self, sample: Sample) {
        let mut hist = self.history.lock().unwrap_or_else(|e| e.into_inner());
        hist.push_back(sample);
        while hist.len() > HISTORY {
            hist.pop_front();
        }
        self.samples_taken.fetch_add(1, Relaxed);
    }

    /// The newest sample and its age; `None` before the first one lands.
    pub fn latest(&self) -> Option<(Sample, Duration)> {
        let hist = self.history.lock().unwrap_or_else(|e| e.into_inner());
        let last = hist.back()?;
        let age = Duration::from_secs_f64((unix_now() - last.sampled_at_unix_s).max(0.0));
        Some((last.clone(), age))
    }

    /// Is a sample pass running right now (on the sampler thread or a caller that claimed it)?
    pub fn sample_in_flight(&self) -> bool {
        self.sample_owner.load(Relaxed)
    }

    /// The sample a request is answered with: the newest one when it is fresh (younger than
    /// [`FRESH_AFTER`]), otherwise a new pass. The pass runs on the sampler thread when it is
    /// running; when nobody owns a pass the caller takes it (through `take`), so exactly one
    /// pass runs at a time. Waits at most `wait` in total; on a timeout the answer is `None`
    /// and the caller replies with empty sensors and the reason. This never blocks without a
    /// limit, and while the sampler has stopped (a pause of more than [`STOP_AFTER`]) the
    /// request always takes a new sample instead of the hours-old last one.
    pub fn fresh_or_wait<F: FnOnce() -> Sample + Send + 'static>(self: &Arc<Self>, wait: Duration, take: F) -> Option<(Sample, Duration)> {
        self.touch();
        if let Some((s, age)) = self.latest() {
            if age < FRESH_AFTER {
                return Some((s, age));
            }
        }
        let deadline = Instant::now() + wait;
        // Claim the pass when nobody is sampling; the sampler thread claims it the same way.
        // The claimed pass runs on a helper thread so this caller still honours its limit: a
        // 30 s driver call answers empty sensors with the reason, never an unbounded wait.
        let claimed = !self.sample_owner.swap(true, Relaxed);
        if claimed {
            let me = self.clone();
            let handle = std::thread::Builder::new()
                .name("fllm-telemetry-take".into())
                .spawn(move || {
                    let s = probe_or_empty(take);
                    me.store_sample(s.clone());
                    me.sample_owner.store(false, Relaxed);
                    s
                })
                .ok();
            if let Some(handle) = handle {
                loop {
                    if let Some((s, age)) = self.latest() {
                        if age < FRESH_AFTER {
                            return Some((s, age));
                        }
                    }
                    if handle.is_finished() {
                        let _ = handle.join();
                        return self.latest();
                    }
                    if Instant::now() >= deadline {
                        return None;
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
            self.sample_owner.store(false, Relaxed);
        }
        loop {
            if let Some((s, age)) = self.latest() {
                if age < FRESH_AFTER {
                    return Some((s, age));
                }
            }
            if Instant::now() >= deadline {
                return None;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// The whole retained history, oldest first (for the monitor's graphs).
    pub fn history(&self) -> Vec<Sample> {
        self.history.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect()
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Relaxed)
    }

    /// One sample taken synchronously on the caller's thread (tests, `--once`); never for requests
    /// through HTTP, which go through `fresh_or_wait` so a pass is never duplicated.
    pub fn sample_now(&self) -> Sample {
        let mut prev = Prev::default();
        let s = sample_once(&mut prev, &self.nvml_path, &self.sysfs);
        self.store_sample(s.clone());
        s
    }

    /// One sample pass on the caller's thread (the `fresh_or_wait` claim path).
    pub fn take_sample(&self) -> Sample {
        let mut prev = Prev::default();
        sample_once(&mut prev, &self.nvml_path, &self.sysfs)
    }
}

/// A probe that panics gives an empty sample with the reason: the pass must end, or every later request would wait for it.
fn probe_or_empty(probe: impl FnOnce() -> Sample) -> Sample {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(probe)).unwrap_or_else(|_| empty_sample("a sensor probe failed; the server log has the message"))
}

fn unix_now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// A sample with every sensor null (the answer while the first sample is still running).
pub fn empty_sample(reason: &str) -> Sample {
    Sample {
        sampled_at_unix_s: unix_now(),
        gpus: Vec::new(),
        cpu: CpuSample {
            utilisation_percent: Reading::none(reason),
            per_class: Vec::new(),
            process_percent: Reading::none(reason),
            process_ticks: None,
            span_s: 0.0,
            unavailable: vec![format!("utilisation_percent: {reason}"), format!("process_percent: {reason}")],
        },
        memory: MemorySample {
            total_bytes: Reading::none(reason),
            available_bytes: Reading::none(reason),
            used_bytes: Reading::none(reason),
            process_rss_bytes: Reading::none(reason),
            container_limited: false,
            unavailable: vec![format!("memory: {reason}")],
        },
        disk: DiskSample {
            process_read_bytes_total: Reading::none(reason),
            process_read_bytes_per_s: Reading::none(reason),
            unavailable: vec![format!("process_read_bytes_total: {reason}"), format!("process_read_bytes_per_s: {reason}")],
        },
        probe_ns: 0,
    }
}

fn reading_json_u64(r: &Reading<u64>, out: &mut serde_json::Map<String, Value>, key: &str) {
    r.to_json_u64(out, key);
}

/// The snapshot JSON (schema v1) around one hardware sample. Engine numbers come from the caller
/// (the server state), so this module stays free of server types.
pub fn snapshot_json(sample: &Sample, age: Duration, engine: &serde_json::Map<String, Value>) -> Value {
    let mut out = serde_json::Map::new();
    out.insert("telemetry_version".into(), json!(TELEMETRY_VERSION));
    out.insert("sampled_at".into(), json!(sample.sampled_at_unix_s));
    out.insert("age_s".into(), json!(age.as_secs_f64()));
    out.insert("stale".into(), json!(age > STALE_AFTER));
    out.insert("sampling".into(), json!(sampler().is_running()));
    out.insert("probe_ms".into(), json!(sample.probe_ns as f64 / 1e6));
    out.insert("gpus".into(), json!(sample.gpus.iter().map(GpuSample::to_json).collect::<Vec<_>>()));
    let mut cpu = serde_json::Map::new();
    sample.cpu.utilisation_percent.to_json_f64(&mut cpu, "utilisation_percent");
    sample.cpu.process_percent.to_json_f64(&mut cpu, "process_percent");
    cpu.insert("process_ticks".into(), sample.cpu.process_ticks.map_or(Value::Null, |v| json!(v)));
    cpu.insert("span_s".into(), json!(sample.cpu.span_s));
    // Per-class use from the per-processor /proc/stat lines of the last window, averaged over
    // the processors of each class the topology knows; counts come from the topology too.
    let topo = crate::cpu_topology::detect();
    let by_rank: std::collections::HashMap<usize, &Reading<f64>> = sample.cpu.per_class.iter().map(|(r, v)| (*r, v)).collect();
    cpu.insert(
        "classes".into(),
        json!(topo
            .classes()
            .iter()
            .map(|c| {
                let (value, why) = match by_rank.get(&c.rank) {
                    Some(r) => (r.value.map(|v| json!(v)).unwrap_or(Value::Null), r.reason.clone()),
                    None => (Value::Null, Some("no per-processor window yet (the first sample has none)".to_owned())),
                };
                let mut row = serde_json::Map::new();
                row.insert("rank".into(), json!(c.rank));
                row.insert("cores".into(), json!(c.cores));
                row.insert("threads".into(), json!(c.threads));
                row.insert("utilisation_percent".into(), value);
                if let Some(why) = why {
                    row.insert("utilisation_percent_unavailable".into(), json!(why));
                }
                Value::Object(row)
            })
            .collect::<Vec<_>>()),
    );
    cpu.insert("unavailable".into(), json!(sample.cpu.unavailable));
    out.insert("cpu".into(), Value::Object(cpu));
    let mut mem = serde_json::Map::new();
    reading_json_u64(&sample.memory.total_bytes, &mut mem, "total_bytes");
    reading_json_u64(&sample.memory.available_bytes, &mut mem, "available_bytes");
    reading_json_u64(&sample.memory.used_bytes, &mut mem, "used_bytes");
    reading_json_u64(&sample.memory.process_rss_bytes, &mut mem, "process_rss_bytes");
    mem.insert("container_limited".into(), json!(sample.memory.container_limited));
    mem.insert("unavailable".into(), json!(sample.memory.unavailable));
    out.insert("memory".into(), Value::Object(mem));
    let mut disk = serde_json::Map::new();
    reading_json_u64(&sample.disk.process_read_bytes_total, &mut disk, "process_read_bytes_total");
    sample.disk.process_read_bytes_per_s.to_json_f64(&mut disk, "process_read_bytes_per_s");
    disk.insert("unavailable".into(), json!(sample.disk.unavailable));
    out.insert("disk".into(), Value::Object(disk));
    out.insert("engine".into(), Value::Object(engine.clone()));
    Value::Object(out)
}

#[cfg(test)]
mod tests;
