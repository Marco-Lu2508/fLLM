//! `--threads auto`: which processors the CPU workers run on, chosen from the topology and confirmed by a short measurement.
//!
//! The policy value ([`crate::cpu_topology::Topology::default_threads`]) is right for most machines, but the best count of a hybrid
//! processor also depends on memory speed, power limits and the other work on the machine. At start-up (unless the model is tiny
//! or `FLLM_NO_AUTOTUNE=1`) this module times a decode-like step on the real weights for the thread counts around the policy
//! ([`crate::cpu_topology::candidates`]), takes the smallest count whose time is within 3 % of the fastest, and caches the answer
//! per CPU model, allowed processors, core counts, quota, weight type and matrix shape in `cpu-threads.json` next to the Studio
//! settings, so later starts do not measure and a stored choice from another container limit is never reused. The whole
//! measurement stays under about 2 s and always finishes: a measurement that runs out of its budget decides from the rounds it
//! completed, and the policy count if it completed none.
//!
//! One timed product is the projection set of one layer (attention, gate, up, down and the output projection as the model has
//! them), repeated over layers until a pass reads about 96 MB, with a short gap between the products as a decode step has
//! between its projections (the gap is not timed). Timing one repeated projection instead rates the count that suits that single shape (measured: it
//! chose 11 threads on this machine where the full decode at 11 runs about 13 % slower than at 8 for BF16 and about 8 % for
//! Q4_K_M), so the layer set is what is timed. Each candidate is timed in alternating order (round robin) and its median time
//! over the rounds decides ([`decide`]); a count above the policy is taken only when it is faster by more than the noise.
//!
//! The automatic choice never pins workers. Pinning spinning workers to fast cores won a short measurement on this shared
//! build machine in one start of three and collapsed under other load in the others, and the measured table in
//! `docs/cpu-placement.md` shows pinned layouts slower than the unpinned count. Only `--pool-cores` (and `--pin-cores` for
//! the whole process) pins by default; the layouts of [`crate::cpu_topology::layouts`] stay available for `fllm-rs devices`
//! and for naming cores, but the measurement only chooses the count.
use crate::compute::Linear;
use crate::cpu_placement::{self, Placement};
use crate::cpu_topology::{self as topology, Topology};
use fllm_gguf_probe::MappedGguf;
use serde_json::{json, Value};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// How far below the fastest time a count may lie and still win (fewer threads leave cores to the rest of the system).
const TOLERANCE: f64 = 1.03;
/// Margin a count above the policy must beat the best count at or below it by (above-policy counts only).
const ABOVE_POLICY_MARGIN: f64 = 1.08;
/// Every candidate is timed this many times, interleaved; the median of its rounds decides (drift and turbo ramp-up hit all alike).
const ROUNDS: usize = 3;
/// Time given to all measurements together. With seven candidates and three rounds a candidate gets about 71 ms per round.
/// A pass reads about 96 MB (see `PASS_BYTES`), which is about 5 ms at 20 GB/s and about 20 ms at 5 GB/s, so even the
/// slowest slice holds several passes of a 7B or 30B projection (a 7B gate/up projection is about 40 MB in Q4_K_M,
/// a 30B one about 84 MB; three and two layers make a pass). The first timed batch always completes, so a slice
/// shorter than one batch still returns a time (see `time_candidate`).
const BUDGET: Duration = Duration::from_millis(1500);
/// Hard stop (cold weights, a busy machine): decide from what was measured so far, or keep the policy count, never abort.
const DEADLINE: Duration = Duration::from_millis(2400);
/// Projections smaller than this are served from cache and say nothing about memory bandwidth: no measurement.
const MIN_WEIGHT_BYTES: u64 = 2 << 20;
/// The same projection of the following layers joins the measurement until the weights read per pass exceed this, so a pass streams
/// from memory like a decode step does instead of hitting the cache (a 2B model's largest matrix is 7 MB).
const PASS_BYTES: u64 = 96 << 20;
/// Gap between two timed products, as a decode step has between its projections (norms, activations: work that does not use the
/// workers). It is not part of the measured time: a pass has up to 64 products, and gaps counted with them would hide the
/// difference between the counts. The calling thread keeps running in the gap, like the step thread of a decode does.
const STEP_GAP: Duration = Duration::from_micros(20);

/// What the process runs with, for the logs, `fllm-rs devices` and the Studio's hardware page.
#[derive(Clone, Debug)]
pub struct ThreadChoice {
    pub threads: usize,
    /// Workers for batches of many rows (prompt processing); at least `threads`.
    pub prefill: usize,
    /// The policy value the choice started from.
    pub policy: usize,
    /// `flag` (`--threads N`), `policy`, `cache` or `autotune`.
    pub source: &'static str,
    pub detail: String,
    /// The layout the workers are pinned to, when they are pinned (empty otherwise).
    pub layout_cores: Vec<usize>,
    /// Name of the layout (`policy`, `all-physical`, ...), or `none`.
    pub layout: String,
}

static CHOICE: Mutex<Option<ThreadChoice>> = Mutex::new(None);

/// Records the choice of this process.
pub fn record(choice: ThreadChoice) {
    *CHOICE.lock().unwrap_or_else(|e| e.into_inner()) = Some(choice);
}

pub fn current() -> Option<ThreadChoice> {
    CHOICE.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The thread count in use, or the one this machine would use by default.
pub fn active_threads() -> usize {
    current().map_or_else(|| topology::detect().default_threads(), |c| c.threads)
}

/// `threads`, `source` and the topology as JSON (the hardware page).
pub fn to_json() -> Value {
    let topology = topology::detect();
    let choice = current();
    json!({
        "threads": choice.as_ref().map_or_else(|| topology.default_threads(), |c| c.threads),
        "prefill_threads": choice.as_ref().map_or_else(|| topology.prefill_threads(), |c| c.prefill),
        "available_threads": topology.logical_count(),
        "source": choice.as_ref().map_or("policy", |c| c.source),
        "detail": choice.as_ref().map(|c| c.detail.clone()),
        "layout": choice.as_ref().map_or("none".to_owned(), |c| c.layout.clone()),
        "layout_cores": topology::format_core_list(choice.as_ref().map_or(&[], |c| &c.layout_cores)),
        "cpu_topology": topology.to_json(),
        "placement": cpu_placement::to_json(),
    })
}

/// One line for `fllm-rs devices` and the start-up log.
pub fn summary(threads: usize, topology: &Topology) -> String {
    format!("{threads} of {} threads ({})", topology.logical_count(), topology.describe())
}

/// One line for the start report, including the layout and where the workers are pinned.
pub fn summary_with_layout(choice: &ThreadChoice, topology: &Topology) -> String {
    let base = summary(choice.threads, topology);
    if choice.layout_cores.is_empty() {
        format!("{base}; layout {} (workers not pinned, the OS places them)", choice.layout)
    } else {
        format!(
            "{base}; layout {}: {} workers pinned to cores {}",
            choice.layout,
            choice.layout_cores.len(),
            topology::format_core_list(&choice.layout_cores)
        )
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Decision
// ---------------------------------------------------------------------------------------------------------------------------

/// The outcome of a count measurement. `threads` is the winner; `timings` holds `(threads, median seconds per
/// product)` in candidate order for every candidate that finished at least one round (a measurement that runs out
/// of its budget uses the finished rounds instead of aborting); `completed` counts the rounds that finished for
/// every candidate.
#[derive(Debug, PartialEq)]
pub struct Decision {
    pub threads: usize,
    pub timings: Vec<(usize, f64)>,
    pub completed: usize,
}

/// Times every candidate `rounds` times (round-robin, so slow drift hits all alike) with `measure(threads) -> seconds`
/// (seconds per product of the measured step shape) and returns the smallest count whose median time is within
/// [`TOLERANCE`] of the fastest. The median (not the best round) is what a decode step feels: the best round of a
/// count that only wins when the machine is momentarily quiet overstates it.
///
/// `measure` returning `None` (the budget ran out) or a non-finite time stops the measurement at once; the decision
/// then uses the finished rounds, requiring at least one finished round for every candidate. A real error inside the
/// measurement cannot be told apart from the budget, so the caller treats both the same: the policy count with
/// nothing cached (see `tune`).
pub fn decide(candidates: &[usize], rounds: usize, policy: usize, measure: &mut dyn FnMut(usize) -> Option<f64>) -> Option<Decision> {
    if candidates.is_empty() {
        return None;
    }
    let mut samples: Vec<Vec<f64>> = vec![Vec::new(); candidates.len()];
    let mut finished = 0usize;
    'rounds: for _ in 0..rounds.max(1) {
        for (slot, &threads) in samples.iter_mut().zip(candidates) {
            let Some(seconds) = measure(threads) else { break 'rounds };
            if !seconds.is_finite() || seconds <= 0.0 {
                break 'rounds;
            }
            slot.push(seconds);
        }
        finished += 1;
    }
    // one finished round decides nothing: its median is the round itself, and a single noisy round picked a
    // bad count in measurement (the count whose batch happened to land in a quiet moment). Keep the policy.
    if finished < 2 || samples.iter().any(|s| s.is_empty()) {
        return None;
    }
    let medians: Vec<f64> = samples.iter().map(|s| median(s)).collect();
    let fastest = medians.iter().copied().fold(f64::INFINITY, f64::min);
    // at or below the policy the 3 % tolerance applies; above it a count must beat the fastest at-or-below
    // count by more than the noise (8 %) to be taken: the step shape flattens differences there, and the full
    // decode penalises the extra (slow) cores the shape does not feel (measured BF16 below).
    let best_at_or_below = candidates
        .iter()
        .zip(&medians)
        .filter(|(&n, _)| n <= policy)
        .map(|(_, &t)| t)
        .fold(f64::INFINITY, f64::min);
    let threads = candidates
        .iter()
        .zip(&medians)
        .filter(|(&n, &t)| {
            if n <= policy {
                t <= fastest * TOLERANCE
            } else {
                t <= fastest * TOLERANCE && t <= best_at_or_below / ABOVE_POLICY_MARGIN
            }
        })
        .map(|(&n, _)| n)
        .min()?;
    Some(Decision { threads, timings: candidates.iter().copied().zip(medians).collect(), completed: finished })
}

fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Cache
// ---------------------------------------------------------------------------------------------------------------------------

const CACHE_FILE: &str = "cpu-threads.json";
const CACHE_LIMIT: usize = 64;

/// The cached thread count for `key` in the text of the cache file.
pub fn cache_lookup(text: &str, key: &str) -> Option<usize> {
    let value: Value = serde_json::from_str(text).ok()?;
    let entry = value.get("entries")?.get(key)?;
    let n = entry.get("threads")?.as_u64()?;
    (1..=4096).contains(&n).then_some(n as usize)
}

/// The text of the cache file with `key` set to `threads` (a damaged file starts over; the file holds at most 64 entries).
pub fn cache_store(text: &str, key: &str, threads: usize) -> String {
    let mut entries = serde_json::from_str::<Value>(text)
        .ok()
        .and_then(|v| v.get("entries").and_then(Value::as_object).cloned())
        .unwrap_or_default();
    entries.remove(key);
    while entries.len() >= CACHE_LIMIT {
        let Some(first) = entries.keys().next().cloned() else { break };
        entries.remove(&first);
    }
    let entry = json!({"threads": threads, "layout": "policy"});
    entries.insert(key.to_owned(), entry);
    json!({"version": 1, "entries": entries}).to_string()
}

/// Identifies the machine and the work: CPU model, allowed processors, core counts per class, quota, weight type
/// and matrix shape. The allowed set and the quota are part of the key, so a choice measured in one container limit
/// is never reused under another.
pub fn cache_key(cpu: &str, topology: &Topology, type_id: u32, rows: usize, cols: usize) -> String {
    cache_key_parts(cpu, topology, &topology::allowed_logical(), topology::cgroup_cpu_quota(), type_id, rows, cols)
}

pub fn cache_key_parts(cpu: &str, topology: &Topology, allowed: &[usize], quota: f64, type_id: u32, rows: usize, cols: usize) -> String {
    let classes: Vec<String> = topology.classes().iter().map(|c| format!("{}/{}", c.cores, c.threads)).collect();
    let quota = if quota > 0.0 { format!("quota{quota:.2}") } else { "noquota".to_owned() };
    let nodes = topology.node_count();
    format!(
        "{}|{}|{}|{quota}|nodes{nodes}|type{type_id}|{rows}x{cols}",
        cpu.trim(),
        classes.join("+"),
        topology::format_core_list(allowed)
    )
}

fn cache_path() -> std::path::PathBuf {
    crate::hub::studio_data_file(CACHE_FILE)
}

// ---------------------------------------------------------------------------------------------------------------------------
// Measurement
// ---------------------------------------------------------------------------------------------------------------------------

/// One product of the measurement: a projection and the activation it reads. A decode step does several such
/// products per layer with a pause between them, which is what `step_linears` assembles.
struct StepLinear {
    linear: Linear,
    input: Vec<f32>,
}

/// Fixed pseudo-random activations; the values do not matter for the time, only the shape does.
fn pseudo_input(cols: usize, state: &mut u32) -> Vec<f32> {
    (0..cols)
        .map(|_| {
            *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (*state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

/// The largest 2-D quantized weight of the first layer, as `(name without ".weight", rows, cols, type id, bytes)`.
/// The layer number of `blk.N.name`.
fn representative(mapping: &MappedGguf) -> Option<(String, usize, usize, u32, u64)> {
    let layer_of = |name: &str| -> Option<usize> { name.strip_prefix("blk.")?.split_once('.')?.0.parse().ok() };
    let eligible = |t: &&fllm_gguf_probe::TensorInfo| {
        t.dimensions.len() == 2 && t.name.ends_with(".weight") && crate::compute::quant_layout(t.type_id).is_some()
    };
    let tensors = &mapping.index().tensors;
    let first = tensors.iter().filter(eligible).filter_map(|t| layer_of(&t.name)).min()?;
    let t = tensors
        .iter()
        .filter(eligible)
        .filter(|t| layer_of(&t.name) == Some(first))
        .max_by_key(|t| t.dimensions[0] * t.dimensions[1])?;
    let base = t.name.strip_suffix(".weight")?.to_owned();
    Some((base, t.dimensions[1] as usize, t.dimensions[0] as usize, t.type_id, t.payload_len))
}

/// The projection set of one decode step: every eligible 2-D weight of the first layers (attention q/k/v/o or the
/// fused qkv, gate, up, down, and the output projection), repeated over the following layers until one pass reads
/// about [`PASS_BYTES`]. Returns also the largest projection (for the cache key and the log) and the bytes read.
/// An output projection (`output.weight`, no layer number) joins the set when the model has one separate from the
/// embedding matrix.
fn step_linears(mapping: &MappedGguf) -> Option<(Vec<StepLinear>, String, usize, usize, u32, u64)> {
    let layer_of = |name: &str| -> Option<usize> { name.strip_prefix("blk.")?.split_once('.')?.0.parse().ok() };
    let eligible = |t: &&fllm_gguf_probe::TensorInfo| {
        t.dimensions.len() == 2 && t.name.ends_with(".weight") && crate::compute::quant_layout(t.type_id).is_some()
    };
    let tensors = &mapping.index().tensors;
    let first = tensors.iter().filter(eligible).filter_map(|t| layer_of(&t.name)).min()?;
    let layer_tensors = |layer: usize| -> Vec<&fllm_gguf_probe::TensorInfo> {
        tensors.iter().filter(|t| eligible(t) && layer_of(&t.name) == Some(layer)).collect()
    };
    let mut state = 0x9E37_79B9u32;
    let mut out: Vec<StepLinear> = Vec::new();
    let mut read = 0u64;
    let mut biggest: Option<(String, usize, usize, u32, u64)> = None;
    let mut layer = first;
    loop {
        let mut members = layer_tensors(layer);
        members.sort_by(|a, b| a.name.cmp(&b.name));
        for tensor in &members {
            let Ok(mut linear) = Linear::load(mapping, tensor.name.strip_suffix(".weight")?, tensor.dimensions[1] as usize, tensor.dimensions[0] as usize) else {
                continue;
            };
            linear.enable_fast_cpu();
            let input = pseudo_input(tensor.dimensions[0] as usize, &mut state);
            read += tensor.payload_len;
            if biggest.as_ref().is_none_or(|(_, _, _, _, b)| tensor.payload_len > *b) {
                biggest = Some((
                    tensor.name.strip_suffix(".weight")?.to_owned(),
                    tensor.dimensions[1] as usize,
                    tensor.dimensions[0] as usize,
                    tensor.type_id,
                    tensor.payload_len,
                ));
            }
            out.push(StepLinear { linear, input });
        }
        if read >= PASS_BYTES || out.len() >= 64 {
            break;
        }
        layer += 1;
        if layer_tensors(layer).is_empty() {
            break;
        }
    }
    // the output projection, when separate from the embedding matrix, is read once per token as well
    if let Some(tensor) = tensors.iter().find(|t| eligible(t) && t.name == "output.weight") {
        if let Ok(mut linear) = Linear::load(mapping, "output", tensor.dimensions[1] as usize, tensor.dimensions[0] as usize) {
            linear.enable_fast_cpu();
            let input = pseudo_input(tensor.dimensions[0] as usize, &mut state);
            read += tensor.payload_len;
            out.push(StepLinear { linear, input });
        }
    }
    if out.is_empty() {
        return None;
    }
    let (base, rows, cols, type_id, _) = biggest?;
    Some((out, base, rows, cols, type_id, read))
}

fn time_candidate(pool: &rayon::ThreadPool, linears: &[StepLinear], slice: Duration) -> Option<f64> {
    // seconds spent in the products of one pass, without the gaps between them
    let pass = || -> Option<f64> {
        let mut spent = Duration::ZERO;
        for step in linears {
            let t = Instant::now();
            step.linear.forward(&step.input).ok()?;
            spent += t.elapsed();
            let gap = Instant::now();
            while gap.elapsed() < STEP_GAP {
                std::hint::spin_loop();
            }
        }
        Some(spent.as_secs_f64())
    };
    pool.install(|| {
        pass()?;
        let start = Instant::now();
        let mut passes: Vec<f64> = Vec::new();
        loop {
            passes.push(pass()?);
            if start.elapsed() >= slice {
                return Some(median(&passes));
            }
        }
    })
}

/// Builds a rayon pool whose workers pin themselves to `cores` (thread index i on cores[i]) when pinning is on
/// and the OS accepts it. On macOS the workers ask for user-initiated work instead (the QoS hint), and without
/// pinning they float like any rayon pool. The processes' own spin pool pins the same way (see `cpu_spin`).
pub fn pinned_pool(threads: usize, cores: &[usize]) -> Result<rayon::ThreadPool, String> {
    let pin = !cores.is_empty() && cores.len() >= threads && topology::detect().can_pin() && !topology::pin_disabled();
    let cores: Vec<usize> = cores.iter().take(threads).copied().collect();
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .start_handler(move |index| {
            if pin {
                if let Some(&cpu) = cores.get(index) {
                    topology::pin_current_thread(cpu);
                }
            }
            #[cfg(target_os = "macos")]
            topology::macos_qos_hint();
            #[cfg(not(target_os = "macos"))]
            let _ = index;
        })
        .build()
        .map_err(|e| e.to_string())
}

/// An explicit `--threads n` on a hybrid processor: the same placement as the tuned count (power throttling off, the process kept on the n
/// preferred logical processors, see `pin_first`); without it the operating system spreads the workers over the slow cores as well.
pub fn place_explicit(threads: usize) {
    let topology = topology::detect();
    if topology.is_hybrid() {
        topology::disable_power_throttling();
        topology::pin_first(topology, threads);
    }
}

/// Applies a chosen count to this process: records the placement and, on Windows, keeps the process on its
/// preferred processors. The automatic choice never pins individual workers (see the module documentation), so the
/// layout stays `policy` with no cores; only `--pool-cores` records cores here.
fn apply_policy(topology: &Topology, threads: usize) {
    if cfg!(windows) && topology.is_hybrid() {
        topology::pin_first(topology, threads);
    }
    cpu_placement::record(Placement { layout: "policy".to_owned(), cores: Vec::new(), source: "policy" });
}

/// Chooses the thread count of the CPU workers for the model in `mapping`. `hidden` is the model's hidden size: a pool
/// is never larger than the output rows can feed. The measurement times counts exactly as they will run (on Windows the
/// process is first restricted to the candidate's preferred processors, see the measurement below; elsewhere the counts
/// run unpinned and float as they will afterwards). A count from the cache is used only when it still fits the rows and
/// the automatic cap, so the second start below a quota never exceeds it either.
pub fn tune(mapping: &MappedGguf, hidden: usize) -> ThreadChoice {
    let topology = topology::detect();
    let quota = topology::cgroup_cpu_quota();
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    let policy = topology::automatic_threads(topology, quota, available, Some(hidden), 0);
    let hybrid = topology.is_hybrid();
    if hybrid {
        topology::disable_power_throttling();
    }
    let cap = topology::automatic_cap(topology, quota, available).max(1);
    let settle = |threads: usize, source: &'static str, detail: String| {
        apply_policy(topology, threads);
        ThreadChoice {
            threads,
            prefill: topology::prefill_for(topology, quota, available, threads),
            policy,
            source,
            detail,
            layout_cores: Vec::new(),
            layout: "policy".to_owned(),
        }
    };
    let settle_policy = |detail: String| settle(policy, "policy", detail);
    if std::env::var_os("FLLM_NO_AUTOTUNE").is_some_and(|v| !v.is_empty() && v != "0") {
        return settle_policy("auto-tuning disabled by FLLM_NO_AUTOTUNE".into());
    }
    let Some((base, rows, cols, type_id, bytes)) = representative(mapping) else {
        return settle_policy("no projection to measure".into());
    };
    if bytes < MIN_WEIGHT_BYTES {
        return settle_policy("model too small to measure".into());
    }
    // the step shape is assembled below, after the cache lookup (it loads the weights once)
    let cpu = crate::devices::cpu_name();
    let key = cache_key(&cpu, topology, type_id, rows, cols);
    let cache_text = std::fs::read_to_string(cache_path()).unwrap_or_default();
    if let Some(n) = cache_lookup(&cache_text, &key) {
        // the count must still fit this start (rows, cap), or it is ignored and measured again
        if n <= cap && topology::limit_for_rows(n, hidden) == n {
            return settle(n, "cache", format!("remembered from an earlier start (policy {policy})"));
        }
    }
    let candidates: Vec<usize> = topology::candidates(policy, topology.logical_count())
        .into_iter()
        .filter(|&n| n <= cap && topology::limit_for_rows(n, hidden) == n)
        .collect();
    if candidates.len() < 2 {
        return settle_policy("nothing to choose between".into());
    }
    let measured = (|| {
        let (linears, _, _, _, _, _) = step_linears(mapping)?;
        if linears.is_empty() {
            return None;
        }
        // One pass is the step shape over enough layers to read about PASS_BYTES; a slice shorter than one
        // pass still returns that pass's time (see time_candidate), and the deadline decides from the rounds
        // that finished. Dropping layers to fit a slice was measured to flatten the differences between
        // counts (a short pass is launch overhead, not bandwidth), so the pass stays at full length.
        let slice = BUDGET / (candidates.len() * ROUNDS) as u32;
        // one pool per candidate, sized exactly as it will run afterwards
        let mut pools = Vec::new();
        for &n in &candidates {
            pools.push((n, pinned_pool(n, &[]).ok()?));
        }
        // The deadline clock starts here: loading the step shape and building the pools above is
        // preparation, not measurement, and under load it ate the whole budget before any round finished
        // (the policy count was then kept without a measurement on the busiest starts).
        let started = Instant::now();
        let decision = decide(&candidates, ROUNDS, policy, &mut |n| {
            if started.elapsed() > DEADLINE {
                return None;
            }
            let (_, pool) = pools.iter().find(|(m, _)| *m == n)?;
            // On Windows the process runs on the preferred processors of the chosen count afterwards, so each count is measured there.
            // The restriction holds for the whole process, that is why it is set before each timing and not when the pool is built.
            if cfg!(windows) && hybrid {
                topology::pin_first(topology, n);
            }
            time_candidate(pool, &linears, slice)
        });
        if decision.is_none() && cfg!(windows) && hybrid {
            topology::lift_pin(topology);
        }
        decision.map(|d| (d, started.elapsed().as_secs_f64()))
    })();
    match measured {
        Some((decision, measured_secs)) => {
            // only a complete measurement is cached; a partial one decides this start from what it has
            if decision.completed >= ROUNDS {
                let text = std::fs::read_to_string(cache_path()).unwrap_or_default();
                let path = cache_path();
                if let Some(dir) = path.parent() {
                    let _ = std::fs::create_dir_all(dir);
                }
                let _ = std::fs::write(path, cache_store(&text, &key, decision.threads));
            }
            let timings: Vec<String> = decision.timings.iter().map(|(n, s)| format!("{n}: {:.2} ms", s * 1e3)).collect();
            settle(
                decision.threads,
                "autotune",
                format!("measured {} in {:.1} s ({} of {} rounds); policy {policy}; {}", timings.join(", "), measured_secs, decision.completed, ROUNDS, base),
            )
        }
        None => settle_policy("measurement did not finish".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decision_prefers_the_fewest_threads_within_tolerance() {
        // the shape measured on a hybrid laptop: a clear optimum at 8, much slower beyond it
        let times = |n: usize| match n {
            6 => 1.0 / 17.7,
            8 => 1.0 / 19.6,
            10 => 1.0 / 14.5,
            12 => 1.0 / 15.0,
            _ => 1.0,
        };
        let d = decide(&[6, 8, 10, 12], 2, 8, &mut |n| Some(times(n))).unwrap();
        assert_eq!(d.threads, 8);
        assert_eq!(d.timings.len(), 4);
        // a flat curve resolves to the smallest count, a monotone one to the largest
        let flat = decide(&[4, 5, 6], 2, 6, &mut |n| Some(1.0 + n as f64 * 0.001)).unwrap();
        assert_eq!(flat.threads, 4);
        let scaling = decide(&[4, 8, 16], 2, 4, &mut |n| Some(1.0 / n as f64)).unwrap();
        assert_eq!(scaling.threads, 16);
    }

    #[test]
    fn decision_uses_the_median_and_partial_rounds() {
        let mut calls = 0;
        // 8 is fast once and slow once (a hiccup in round one): the median decides, not the best round, so 6
        // wins. (A best-of-rounds rule took 8 here: the count that only wins when the machine is quiet.)
        let d = decide(&[6, 8], 2, 8, &mut |n| {
            calls += 1;
            Some(if n == 8 && calls == 2 { 5.0 } else if n == 8 { 0.5 } else { 1.0 })
        })
        .unwrap();
        assert_eq!((d.threads, calls, d.completed), (6, 4, 2));
        // no finished round: no decision (the caller keeps the policy count)
        assert!(decide(&[6, 8], 2, 8, &mut |_| None).is_none());
        assert!(decide(&[6, 8], 2, 8, &mut |_| Some(f64::NAN)).is_none());
        // the budget runs out mid-measurement after one finished round: no decision (the caller keeps the
        // policy count) instead of deciding from a single noisy round
        let mut n = 0;
        assert!(decide(&[6, 8, 10], 3, 6, &mut |count| {
            n += 1;
            if n <= 3 { Some(1.0 / count as f64) } else { None }
        })
        .is_none());
        // two finished rounds do decide from what was measured, without aborting
        let mut n = 0;
        let d = decide(&[6, 8, 10], 3, 6, &mut |count| {
            n += 1;
            if n <= 6 { Some(1.0 / count as f64) } else { None }
        })
        .unwrap();
        assert_eq!((d.threads, d.completed), (10, 2));
        assert_eq!(d.timings.len(), 3);
        // an empty candidate list decides nothing
        assert!(decide(&[], 1, 0, &mut |_| Some(1.0)).is_none());
    }

    #[test]
    fn cache_round_trip() {
        let t = Topology::uniform(4, 8, "x");
        let key = cache_key_parts("Some CPU @ 3GHz ", &t, &[0, 1, 2, 3, 4, 5, 6, 7], 0.0, 12, 4096, 14336);
        assert_eq!(key, "Some CPU @ 3GHz|4/8|0-7|noquota|nodes0|type12|4096x14336");
        assert_eq!(cache_lookup("", &key), None);
        let text = cache_store("", &key, 6);
        assert_eq!(cache_lookup(&text, &key), Some(6));
        let other = cache_key("Other", &t, 12, 4096, 14336);
        let text = cache_store(&text, &other, 3);
        assert_eq!((cache_lookup(&text, &key), cache_lookup(&text, &other)), (Some(6), Some(3)));
        // overwrite, damaged files and absurd values
        assert_eq!(cache_lookup(&cache_store(&text, &key, 5), &key), Some(5));
        assert_eq!(cache_lookup("{not json", &key), None);
        assert_eq!(cache_lookup(&cache_store("{not json", &key, 2), &key), Some(2));
        assert_eq!(cache_lookup(&cache_store("", &key, 0), &key), None);
    }

    #[test]
    fn cache_stays_bounded() {
        let mut text = String::new();
        for i in 0..(CACHE_LIMIT + 10) {
            text = cache_store(&text, &format!("k{i}"), 4);
        }
        let entries = serde_json::from_str::<Value>(&text).unwrap()["entries"].as_object().unwrap().len();
        assert_eq!(entries, CACHE_LIMIT);
        assert_eq!(cache_lookup(&text, &format!("k{}", CACHE_LIMIT + 9)), Some(4));
    }

    #[test]
    fn summary_text() {
        let t = Topology::from_levels(&[(8, 8), (4, 4)]);
        assert_eq!(summary(11, &t), "11 of 12 threads (hybrid processor: 8 performance cores, 4 efficiency cores)");
    }

    #[test]
    fn cache_key_separates_allowed_sets_and_quotas() {
        let t = Topology::uniform(32, 64, "x");
        let a = cache_key_parts("CPU", &t, &[0, 1, 2, 3], 4.0, 12, 4096, 1024);
        let b = cache_key_parts("CPU", &t, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], 12.0, 12, 4096, 1024);
        assert_ne!(a, b);
        let same = cache_key_parts("CPU", &t, &[0, 1, 2, 3], 4.0, 12, 4096, 1024);
        assert_eq!(a, same);
    }

    #[test]
    fn the_cache_stores_the_measured_count() {
        let text = cache_store("", "k", 10);
        assert_eq!(cache_lookup(&text, "k"), Some(10));
        assert_eq!(cache_lookup(&cache_store(&text, "k", 3), "k"), Some(3));
        assert_eq!(cache_lookup(&text, "other"), None);
        // a value no machine can have is not used
        assert_eq!(cache_lookup(r#"{"version":1,"entries":{"k":{"threads":0}}}"#, "k"), None);
    }
}
