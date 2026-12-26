//! CPU topology: logical processors grouped into cores, cores grouped into performance classes.
//!
//! Hybrid processors (Intel 12th generation and later, Apple M-series, Snapdragon, big.LITTLE servers) mix fast and slow cores. A
//! decode step is a series of short parallel projections that all wait for their slowest thread, and decoding is limited by memory
//! bandwidth, so "one thread per logical processor" is the worst default there: the slowest cores and the second hardware thread of
//! every core add waiting, not bandwidth. This module only *describes* the machine and derives a default thread count from it
//! ([`Topology::default_threads`]); `cpu_threads` measures and remembers the real optimum.
//!
//! Sources, all parsed by pure functions that the tests feed with sample data:
//! * Windows: `GetSystemCpuSetInformation` (core index and `EfficiencyClass` of every logical processor).
//! * Linux: sysfs `cpu*/topology/thread_siblings_list` and `cpu*/cpu_capacity` (else `cpufreq/cpuinfo_max_freq`).
//! * macOS: `hw.perflevelN.physicalcpu` (Apple Silicon), else `hw.physicalcpu` / `hw.logicalcpu`.
//! * anything else, or a process restricted to fewer processors than the machine has: every logical processor counts as one
//!   core of one class.
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// One physical core: its performance rank (0 = slowest class of this machine) and its logical processors in the OS's numbering
/// (Windows: CPU set ids). `node` is the NUMA node the core sits on, when the OS or the user said so.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Core {
    pub rank: usize,
    pub logical: Vec<usize>,
    /// NUMA node, or `None` when unknown (single node, or the OS did not say).
    pub node: Option<usize>,
}

/// Summary of one performance class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Class {
    pub rank: usize,
    pub cores: usize,
    pub threads: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topology {
    pub cores: Vec<Core>,
    /// Where the data came from (`windows cpu sets`, `linux sysfs`, `macos sysctl`, `flat`).
    pub source: &'static str,
}

/// One logical processor as an OS reports it, before grouping.
#[derive(Clone, Debug)]
pub struct RawCpu {
    pub id: usize,
    /// Identifies the physical core; logical processors with equal keys are SMT siblings.
    pub core: (u32, u32),
    /// Performance value; only the order (and, for `cluster`, the ratio) matters.
    pub perf: u64,
    /// NUMA node, when the source knows it.
    pub node: Option<usize>,
}

/// Dense ranks (0 = slowest) of performance values. With `cluster`, values within 17.6 % of the lowest value of a group count as
/// one class (the cores of one kind differ a little in `cpu_capacity` or boost frequency).
pub fn perf_ranks(values: &[u64], cluster: bool) -> Vec<usize> {
    let mut distinct: Vec<u64> = values.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    // class index of every distinct value
    let mut class_of = Vec::with_capacity(distinct.len());
    let mut class = 0usize;
    let mut base = 0u64;
    for (i, &v) in distinct.iter().enumerate() {
        if i == 0 {
            base = v;
        } else if !cluster || (v as f64) > (base as f64) / 0.85 {
            class += 1;
            base = v;
        }
        class_of.push(class);
    }
    values
        .iter()
        .map(|v| class_of[distinct.binary_search(v).unwrap_or(0)])
        .collect()
}

impl Topology {
    /// Groups raw logical processors into cores (a core's performance is its fastest logical processor's).
    pub fn from_raw(cpus: &[RawCpu], cluster: bool, source: &'static str) -> Self {
        // a core being grouped: its best performance value, its processors, its NUMA node
        struct Group {
            perf: u64,
            logical: Vec<usize>,
            node: Option<usize>,
        }
        let mut by_core: BTreeMap<(u32, u32), Group> = BTreeMap::new();
        for cpu in cpus {
            let entry = by_core.entry(cpu.core).or_insert(Group { perf: 0, logical: Vec::new(), node: None });
            entry.perf = entry.perf.max(cpu.perf);
            entry.logical.push(cpu.id);
            if entry.node.is_none() {
                entry.node = cpu.node;
            }
        }
        let mut grouped: Vec<Group> = by_core.into_values().collect();
        for group in &mut grouped {
            group.logical.sort_unstable();
        }
        grouped.sort_by_key(|g| g.logical[0]);
        let ranks = perf_ranks(&grouped.iter().map(|g| g.perf).collect::<Vec<_>>(), cluster);
        Self {
            cores: grouped
                .into_iter()
                .zip(ranks)
                .map(|(g, rank)| Core { rank, logical: g.logical, node: g.node })
                .collect(),
            source,
        }
    }

    /// `physical` equal cores with `logical / physical` hardware threads each; ids are positions (not usable for pinning).
    pub fn uniform(physical: usize, logical: usize, source: &'static str) -> Self {
        let physical = physical.clamp(1, logical.max(1));
        let smt = (logical / physical).max(1);
        Self {
            cores: (0..physical)
                .map(|c| Core { rank: 0, logical: (c * smt..(c + 1) * smt).collect(), node: None })
                .collect(),
            source,
        }
    }

    /// Performance levels from the highest to the lowest as `(physical cores, logical processors)` (macOS `hw.perflevelN`).
    pub fn from_levels(levels: &[(usize, usize)]) -> Self {
        let mut cores = Vec::new();
        let mut next = 0;
        for (level, &(physical, logical)) in levels.iter().enumerate() {
            let smt = (logical / physical.max(1)).max(1);
            for _ in 0..physical {
                cores.push(Core { rank: levels.len() - 1 - level, logical: (next..next + smt).collect(), node: None });
                next += smt;
            }
        }
        Self { cores, source: "macos sysctl" }
    }

    pub fn logical_count(&self) -> usize {
        self.cores.iter().map(|c| c.logical.len()).sum()
    }

    pub fn physical_cores(&self) -> usize {
        self.cores.len()
    }

    /// Classes from the slowest to the fastest.
    pub fn classes(&self) -> Vec<Class> {
        let mut out: Vec<Class> = Vec::new();
        for core in &self.cores {
            match out.iter_mut().find(|c| c.rank == core.rank) {
                Some(c) => {
                    c.cores += 1;
                    c.threads += core.logical.len();
                }
                None => out.push(Class { rank: core.rank, cores: 1, threads: core.logical.len() }),
            }
        }
        out.sort_by_key(|c| c.rank);
        out
    }

    pub fn is_hybrid(&self) -> bool {
        self.classes().len() > 1
    }

    /// True when the logical ids can be handed to the OS to restrict the process.
    pub fn can_pin(&self) -> bool {
        matches!(self.source, "windows cpu sets" | "linux sysfs")
    }

    /// The default number of decode threads (see the module documentation and docs/cpu-kernels.md).
    ///
    /// * One class (every desktop, laptop and server part without efficiency cores): one thread per physical core. Decoding is
    ///   limited by memory bandwidth, which a few threads per memory channel already saturate; the second hardware thread of a
    ///   core adds no bandwidth and its work contends for the core's load ports.
    /// * Two or more classes: every core of the fastest class, plus three quarters of the cores of the other classes, except that
    ///   the slowest class is left out when there are three (the low-power cores of Intel Core Ultra sit outside the compute tile
    ///   and are several times slower than the rest: with them every parallel step waits for them). The remaining quarter is left
    ///   to the operating system, the HTTP server and the sampler, which compete with spinning workers for the same cores.
    pub fn default_threads(&self) -> usize {
        let classes = self.classes();
        let n = match classes.len() {
            0 => 1,
            1 => classes[0].cores,
            n => {
                let skip = usize::from(n >= 3);
                let (top, rest) = classes[skip..].split_last().map_or((0, 0), |(top, rest)| {
                    (top.cores, rest.iter().map(|c| c.cores).sum::<usize>())
                });
                top + rest * 3 / 4
            }
        };
        n.max(1)
    }

    /// Threads for batches of many rows (prompt processing). That work is compute-bound, so the second hardware thread of a core
    /// helps (typically 10 to 25 %) on a processor whose cores are all alike; on a hybrid processor the decode default also won
    /// for prompts in the one measurement taken (a 2P+8E+2LPE laptop: 8 threads beat 12 and 14), so it is kept there.
    pub fn prefill_threads(&self) -> usize {
        if self.is_hybrid() {
            self.default_threads()
        } else {
            self.logical_count().max(1)
        }
    }

    /// The logical processors in the order in which they are given to a pool: the first thread of every core of the fast classes
    /// (fastest first), then their remaining hardware threads, then the slowest class when there are three or more classes.
    /// The first `n` entries are the processors of an `n`-thread pool.
    pub fn preferred_order(&self) -> Vec<usize> {
        let classes = self.classes();
        let low_rank = if classes.len() >= 3 { Some(classes[0].rank) } else { None };
        let mut cores: Vec<&Core> = self.cores.iter().collect();
        cores.sort_by_key(|c| std::cmp::Reverse(c.rank)); // stable: ties keep the core order
        let (low, high): (Vec<&Core>, Vec<&Core>) = cores.into_iter().partition(|c| Some(c.rank) == low_rank);
        let mut out = Vec::new();
        for group in [&high, &low] {
            for core in group.iter() {
                out.extend(core.logical.first());
            }
            for core in group.iter() {
                out.extend(core.logical.iter().skip(1));
            }
        }
        out
    }

    /// Number of NUMA nodes the cores sit on (0 when no core knows its node).
    pub fn node_count(&self) -> usize {
        let nodes: std::collections::BTreeSet<usize> = self.cores.iter().filter_map(|c| c.node).collect();
        nodes.len()
    }

    /// The NUMA nodes in use, smallest first (empty when unknown).
    pub fn nodes(&self) -> Vec<usize> {
        let mut nodes: Vec<usize> = self.cores.iter().filter_map(|c| c.node).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        nodes.sort_unstable();
        nodes
    }

    /// Keeps only the given logical processors (the process's allowed set), dropping cores that lose every processor.
    /// The ranks are re-densified; a core that keeps only some of its threads keeps its rank.
    pub fn restricted_to(&self, allowed: &[usize]) -> Topology {
        let allowed: std::collections::BTreeSet<usize> = allowed.iter().copied().collect();
        let mut cores: Vec<Core> = self
            .cores
            .iter()
            .filter_map(|c| {
                let logical: Vec<usize> = c.logical.iter().copied().filter(|id| allowed.contains(id)).collect();
                (!logical.is_empty()).then_some(Core { rank: c.rank, logical, node: c.node })
            })
            .collect();
        let mut ranks: Vec<usize> = cores.iter().map(|c| c.rank).collect();
        ranks.sort_unstable();
        ranks.dedup();
        for core in &mut cores {
            core.rank = ranks.binary_search(&core.rank).unwrap_or(0);
        }
        Self { cores, source: self.source }
    }

    /// The logical processors a worker pool would run on: one per physical core of the usable classes, spread over the
    /// NUMA nodes when there is more than one (round robin, so any prefix spans every node), fastest class first. The
    /// Hyper-Thread siblings and, with three or more classes, the slowest class come last. This is the ordered list the
    /// layouts of [`layouts`] pick from.
    pub fn interleaved_primary_order(&self) -> Vec<usize> {
        let classes = self.classes();
        let low_rank = if classes.len() >= 3 { Some(classes[0].rank) } else { None };
        let usable: Vec<&Core> = self.cores.iter().filter(|c| Some(c.rank) != low_rank).collect();
        let low: Vec<&Core> = self.cores.iter().filter(|c| Some(c.rank) == low_rank).collect();
        // round robin over the nodes inside each class, fastest class first
        let mut primaries: Vec<usize> = Vec::new();
        for class in classes.iter().rev().filter(|c| Some(c.rank) != low_rank) {
            let mut by_node: BTreeMap<Option<usize>, Vec<usize>> = BTreeMap::new();
            for core in usable.iter().filter(|c| c.rank == class.rank) {
                if let Some(first) = core.logical.first() {
                    by_node.entry(core.node).or_default().push(*first);
                }
            }
            let lists: Vec<Vec<usize>> = by_node.into_values().collect();
            let mut index = 0;
            loop {
                let mut progressed = false;
                for list in &lists {
                    if let Some(&cpu) = list.get(index) {
                        primaries.push(cpu);
                        progressed = true;
                    }
                }
                if !progressed {
                    break;
                }
                index += 1;
            }
        }
        let mut out = primaries.clone();
        // then the SMT siblings of the usable classes, fastest first
        let mut siblings: Vec<&Core> = usable.iter().copied().filter(|c| c.logical.len() > 1).collect();
        siblings.sort_by_key(|c| std::cmp::Reverse(c.rank));
        for core in siblings {
            out.extend(core.logical.iter().skip(1).copied());
        }
        // then the slowest class: primaries, then siblings
        for core in &low {
            out.extend(core.logical.first());
        }
        for core in &low {
            out.extend(core.logical.iter().skip(1).copied());
        }
        out
    }

    /// "hybrid processor: 2 performance cores, 8 efficiency cores, 2 low-power efficiency cores" or "8 cores, 16 threads".
    pub fn describe(&self) -> String {
        let classes = self.classes();
        if classes.len() < 2 {
            let (cores, threads) = (self.physical_cores(), self.logical_count());
            return if cores == threads {
                format!("{cores} cores")
            } else {
                format!("{cores} cores, {threads} threads")
            };
        }
        let parts: Vec<String> = classes
            .iter()
            .rev()
            .enumerate()
            .map(|(i, c)| {
                let name = if i == 0 {
                    "performance"
                } else if i == classes.len() - 1 && classes.len() >= 3 {
                    "low-power efficiency"
                } else {
                    "efficiency"
                };
                format!("{} {name} core{}", c.cores, if c.cores == 1 { "" } else { "s" })
            })
            .collect();
        format!("hybrid processor: {}", parts.join(", "))
    }

    pub fn to_json(&self) -> serde_json::Value {
        let classes: Vec<_> = self
            .classes()
            .iter()
            .rev()
            .map(|c| serde_json::json!({"rank": c.rank, "cores": c.cores, "threads": c.threads}))
            .collect();
        let nodes = self.node_count();
        serde_json::json!({
            "source": self.source,
            "hybrid": self.is_hybrid(),
            "physical_cores": self.physical_cores(),
            "logical_processors": self.logical_count(),
            "classes": classes,
            "description": self.describe(),
            "default_threads": self.default_threads(),
            "numa_nodes": nodes,
            "allowed_cores": allowed_logical(),
            "cpu_quota": cgroup_cpu_quota(),
        })
    }
}

/// The one limit every worker count must honour: the processors this process may use (`available_parallelism`, which
/// already contains the cgroup quota and the affinity) folded with the quota itself. A quota of 4 CPUs on a 32-core
/// machine (docker `--cpus 4`) leaves the affinity at 32 but the available parallelism at 4; counting only the
/// affinity would start 32 spinning workers under a 4-CPU quota. The result never exceeds the allowed set and never
/// leaves a CPU free by itself (a quota of 4 allows 4); leaving free cores to the rest of the process is the job of
/// the policy and, on hybrid processors, of the measurement.
pub fn effective_limit(allowed: usize, available: usize, quota: f64) -> usize {
    let mut limit = allowed.max(1);
    if available > 0 {
        limit = limit.min(available.max(1));
    }
    if quota > 0.0 {
        limit = limit.min((quota.ceil() as usize).max(1));
    }
    limit.max(1)
}

/// The number of spinning workers a pool is planned with on this machine: the physical cores (on a machine
/// whose layout is unknown, half the logical processors, the usual 2-way SMT), minus one for the thread that
/// feeds them when there are many, never more than the quota (also minus one, so the rest of the process keeps
/// a CPU) or the logical processors. The automatic choice does not stop at this plan: it measures around the
/// policy up to [`effective_limit`] (see [`automatic_cap`]), and the prefill pool uses every logical processor
/// the limit allows. Keeping the plan at or below 32 is a separate decision that needs a measurement on a
/// machine with more cores; it is not applied here.
pub fn planned_workers(topology: &Topology, quota: f64) -> usize {
    let physical = topology.physical_cores();
    let mut n = if physical > 0 { physical } else { topology.logical_count() };
    let layout_known = physical > 0 && topology.source != "flat";
    if !layout_known && topology.logical_count() >= 16 {
        n = topology.logical_count() / 2;
    }
    if n >= 17 {
        n -= 1; // the host thread works beside the workers
    }
    if quota > 0.0 {
        n = n.min((quota as usize).saturating_sub(1).max(1));
    }
    n.clamp(1, usize::MAX).min(topology.logical_count().max(1))
}

/// The cap for automatic choices (the measured decode count and the prefill pool): the effective limit of
/// [`effective_limit`] (quota and `available_parallelism`), and nothing else. Without a quota it is every
/// allowed processor, so no automatic count is lower than the policy or the prefill rule of the topology.
pub fn automatic_cap(topology: &Topology, quota: f64, available: usize) -> usize {
    effective_limit(topology.logical_count(), available, quota).max(1)
}

/// The one automatic thread choice every caller uses: the policy value, raised to at least the measured or
/// explicit count it was paired with, capped by [`automatic_cap`] (and by the rows when a hidden size is
/// given). `devices`, the measured tune and the prefill pool all derive their count from here, so they agree.
pub fn automatic_threads(topology: &Topology, quota: f64, available: usize, hidden: Option<usize>, floor: usize) -> usize {
    let mut n = topology.default_threads().max(floor).max(1);
    if let Some(hidden) = hidden {
        n = limit_for_rows(n, hidden);
    }
    n.min(automatic_cap(topology, quota, available)).max(1)
}

/// The prefill pool count paired with a decode count: the topology's prefill rule (every logical processor,
/// the hybrid rule excepted), at least the decode count, at most the automatic cap (at least the decode
/// count, so an explicit `--threads` count is never cut by the cap). Without a quota this is the number the
/// prefill rule names, never a physical-core count.
pub fn prefill_for(topology: &Topology, quota: f64, available: usize, decode: usize) -> usize {
    let cap = automatic_cap(topology, quota, available).max(decode).max(1);
    decode.max(topology.prefill_threads().min(cap)).max(1)
}

/// The candidate layouts a short measurement compares. Each layout is a named, ordered list of logical processors;
/// the measurement times the whole list (the workers would run on all of them) and the winner also sets the default
/// thread count. `policy` is the layout of [`Topology::default_threads`].
///
/// * `policy`: the first [`Topology::default_threads`] processors of [`Topology::preferred_order`].
/// * `all-physical`: one worker per physical core of the usable classes (the slowest class of three or more left out),
///   spread over the NUMA nodes.
/// * `fast-only`: only the fastest class, one per core (hybrid machines only).
/// * `fast-minus-one`: the fastest class minus one core (leaves a fast core to the rest of the system; hybrid only).
///
/// Hyper-Thread siblings are not offered as an automatic layout: pinning two workers on one physical core was
/// measured to collapse under load on this build machine, so siblings only run when the user names the cores with
/// `--pool-cores` (or the thread count with `--threads`, unpinned).
///
/// Layouts that would be identical are dropped, keeping the earlier (cheaper) name. On a single-class machine with no
/// SMT, `policy`, `all-physical` and `all-logical` coincide and only one candidate survives.
pub fn layouts(topology: &Topology) -> Vec<(String, Vec<usize>)> {
    let classes = topology.classes();
    let low_rank = if classes.len() >= 3 { Some(classes[0].rank) } else { None };
    let top_rank = classes.last().map(|c| c.rank);
    let order = topology.interleaved_primary_order();
    let usable_primaries = topology
        .cores
        .iter()
        .filter(|c| Some(c.rank) != low_rank)
        .filter_map(|c| c.logical.first().copied())
        .collect::<Vec<_>>();
    let mut out: Vec<(String, Vec<usize>)> = Vec::new();
    let mut push = |name: &str, cores: Vec<usize>| {
        if cores.is_empty() || out.iter().any(|(_, c)| *c == cores) {
            return;
        }
        out.push((name.to_owned(), cores));
    };
    let policy_n = topology.default_threads().min(order.len());
    push("policy", order.iter().take(policy_n).copied().collect());
    // every physical core of the usable classes, NUMA-spread
    let primaries: Vec<usize> = order.iter().take(usable_primaries.len()).copied().collect();
    push("all-physical", primaries);
    if classes.len() > 1 {
        let fast: Vec<usize> = topology
            .cores
            .iter()
            .filter(|c| Some(c.rank) == top_rank)
            .filter_map(|c| c.logical.first().copied())
            .collect();
        if fast.len() > 1 {
            push("fast-only", fast.clone());
            push("fast-minus-one", fast[..fast.len() - 1].to_vec());
        } else if !fast.is_empty() {
            push("fast-only", fast);
        }
    }
    out
}

/// The thread counts the start-up measurement tries for `policy`: half, two thirds, three quarters and five sixths of it, the policy
/// itself, and one and two eighths more, limited to `max`, sorted, without duplicates. The range reaches down to half because the memory
/// bandwidth of many processors is used up well before all cores run: on a Core Ultra 5 235U with a policy of 12, 7 or 8 threads decode a
/// BF16 model fastest and 12 are 21 % slower. A single thread is tried only for a policy of 1 or 2.
pub fn candidates(policy: usize, max: usize) -> Vec<usize> {
    let step = (policy / 8).max(1);
    let floor = if policy <= 2 { 1 } else { 2 };
    let part = |num: usize, den: usize| (policy * num + den / 2) / den;
    let mut out: Vec<usize> = [part(1, 2), part(2, 3), part(3, 4), part(5, 6), policy, policy + step, policy + 2 * step]
        .into_iter()
        .filter(|&n| n >= floor && n <= max.max(1))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Fewest rows of output one thread should get; below this a parallel step costs more than it saves.
pub const MIN_ROWS_PER_THREAD: usize = 32;

/// `threads`, but not more than a projection of `rows` output rows can feed.
pub fn limit_for_rows(threads: usize, rows: usize) -> usize {
    threads.min((rows / MIN_ROWS_PER_THREAD).max(1)).max(1)
}

// ---------------------------------------------------------------------------------------------------------------------------
// Core lists, allowed processors and the container quota
// ---------------------------------------------------------------------------------------------------------------------------

/// Parses a user core list such as `0-7,16-23`, `2-14:2` (a range with a step) or `0,2,4,6`. Spaces are allowed. Anything else
/// (an empty list, an empty item, letters, a reversed range, a step of 0, a duplicate) is an error that names the list, so a
/// typo never silently picks different cores.
pub fn parse_core_list(text: &str) -> Result<Vec<usize>, String> {
    let mut out: Vec<usize> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for part in text.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err(format!("core list '{text}': an empty item (write it like 0-7,16-23)"));
        }
        let (range, step) = match part.split_once(':') {
            Some((r, s)) => {
                let step: usize = s.trim().parse().map_err(|_| format!("core list '{text}': item '{part}' has a bad step"))?;
                if step == 0 {
                    return Err(format!("core list '{text}': item '{part}' has a step of 0"));
                }
                (r.trim(), step)
            }
            None => (part, 1),
        };
        let (lo, hi) = match range.split_once('-') {
            Some((a, b)) => {
                let lo: usize = a.trim().parse().map_err(|_| format!("core list '{text}': item '{part}' is not a number range"))?;
                let hi: usize = b.trim().parse().map_err(|_| format!("core list '{text}': item '{part}' is not a number range"))?;
                if hi < lo {
                    return Err(format!("core list '{text}': item '{part}' is a reversed range"));
                }
                (lo, hi)
            }
            None => {
                let n: usize = range.parse().map_err(|_| format!("core list '{text}': item '{part}' is not a number"))?;
                (n, n)
            }
        };
        if hi > 100_000 {
            return Err(format!("core list '{text}': item '{part}' names a core above 100000, which no machine has"));
        }
        let mut cpu = lo;
        while cpu <= hi {
            if !seen.insert(cpu) {
                return Err(format!("core list '{text}': core {cpu} is listed twice"));
            }
            out.push(cpu);
            cpu += step;
        }
    }
    if out.is_empty() {
        return Err(format!("core list '{text}': the list is empty (write it like 0-7,16-23)"));
    }
    Ok(out)
}

/// `0-3,8,10-11` written from a sorted core list (for reports and metrics).
pub fn format_core_list(cores: &[usize]) -> String {
    if cores.is_empty() {
        return "none".to_owned();
    }
    let mut sorted = cores.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut parts = Vec::new();
    let mut start = sorted[0];
    let mut prev = sorted[0];
    for &c in &sorted[1..] {
        if c == prev + 1 {
            prev = c;
            continue;
        }
        parts.push(if prev > start { format!("{start}-{prev}") } else { format!("{start}") });
        start = c;
        prev = c;
    }
    parts.push(if prev > start { format!("{start}-{prev}") } else { format!("{start}") });
    parts.join(",")
}

/// The logical processors this process may run on (its affinity), in OS numbering. On Linux this reads the calling thread's
/// affinity mask; elsewhere the available parallelism is all that is known, so the positions of [`Topology::uniform`] are used.
pub fn allowed_logical() -> Vec<usize> {
    #[cfg(target_os = "linux")]
    if let Some(list) = linux_allowed() {
        return list;
    }
    // `available_parallelism` already respects the process affinity and the processor groups.
    let n = std::thread::available_parallelism().map_or(1, usize::from);
    (0..n).collect()
}

#[cfg(target_os = "linux")]
fn linux_allowed() -> Option<Vec<usize>> {
    extern "C" {
        fn sched_getaffinity(pid: i32, size: usize, mask: *mut u64) -> i32;
    }
    // 1024 cpus are covered by 16 words; that is at least as many as any machine this engine sizes workers for.
    let mut mask = [0u64; 16];
    // SAFETY: the buffer is 128 bytes and the call is told so.
    let rc = unsafe { sched_getaffinity(0, std::mem::size_of_val(&mask), mask.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    let mut out = Vec::new();
    for (word, bits) in mask.iter().enumerate() {
        for bit in 0..64 {
            if bits & (1u64 << bit) != 0 {
                out.push(word * 64 + bit);
            }
        }
    }
    (!out.is_empty()).then_some(out)
}

/// cgroup v2 `cpu.max` of one directory from lines such as `1200000 100000` (`max` means unlimited); `None` for no limit.
pub fn parse_cpu_max(text: &str) -> Option<f64> {
    let mut fields = text.split_whitespace();
    let quota = fields.next()?;
    let period: f64 = fields.next()?.parse().ok()?;
    if quota == "max" || period <= 0.0 {
        return None;
    }
    let quota: f64 = quota.parse().ok()?;
    (quota > 0.0).then_some(quota / period)
}

/// cgroup v2 `cpu.max` ("<quota> <period>", `max` for no limit) and v1 `cpu.cfs_quota_us` / `cpu.cfs_period_us` (a quota of -1
/// is unlimited) of one directory, in CPUs; `None` when there is no limit or the files cannot be read.
pub fn quota_in_dir(dir: &std::path::Path) -> Option<f64> {
    if let Ok(text) = std::fs::read_to_string(dir.join("cpu.max")) {
        if let Some(q) = parse_cpu_max(&text) {
            return Some(q);
        }
    }
    let quota: i64 = std::fs::read_to_string(dir.join("cpu.cfs_quota_us")).ok()?.trim().parse().ok()?;
    let period: i64 = std::fs::read_to_string(dir.join("cpu.cfs_period_us")).ok()?.trim().parse().ok()?;
    (quota > 0 && period > 0).then_some(quota as f64 / period as f64)
}

fn cgroup_parts(path: &str) -> Option<Vec<String>> {
    let mut parts = Vec::new();
    for part in path.split('/') {
        if part.is_empty() || part == "." {
            continue;
        }
        if part == ".." {
            return None;
        }
        parts.push(part.to_owned());
    }
    Some(parts)
}

/// The tightest CPU quota (in CPUs) on the way from the cgroup mount's root to this process's group, walking `self_cgroup`
/// (the text of /proc/self/cgroup) under `root`. `0.0` when no limit applies. The mount's root alone is not enough: without a
/// cgroup namespace of its own the limit sits in the process's group or a parent of it.
pub fn cgroup_quota_at(root: &std::path::Path, self_cgroup: &str) -> f64 {
    let mut best = 0.0f64;
    let mut any_line = false;
    let mut take = |q: Option<f64>| {
        if let Some(q) = q.filter(|q| *q > 0.0) {
            if best <= 0.0 || q < best {
                best = q;
            }
        }
    };
    let walk = |base: &std::path::Path, parts: &[String], take: &mut dyn FnMut(Option<f64>)| {
        let mut dir = base.to_path_buf();
        take(quota_in_dir(&dir));
        for part in parts {
            dir.push(part);
            take(quota_in_dir(&dir));
        }
    };
    for line in self_cgroup.lines() {
        let line = line.trim_end_matches('\r');
        let Some((controllers, path)) = line.split_once("::").or_else(|| {
            // v1: "N:ctrl,ctrl:/path" - the path follows the second colon.
            line.split_once(':').and_then(|(_, rest)| rest.rsplit_once(':'))
        }) else {
            continue;
        };
        // For a v2 line the controllers field is empty and the split above already removed "0::".
        let controllers = if line.contains("::") { "" } else { controllers };
        let Some(parts) = cgroup_parts(path) else { continue };
        any_line = true;
        if controllers.is_empty() {
            walk(root, &parts, &mut take);
        } else if controllers.split(',').any(|c| c == "cpu") {
            for mount in ["cpu", "cpu,cpuacct", "cpuacct,cpu"] {
                walk(&root.join(mount), &parts, &mut take);
            }
        }
    }
    if !any_line {
        take(quota_in_dir(root));
        take(quota_in_dir(&root.join("cpu")));
    }
    best
}

/// The CPU quota of this process's cgroup, in CPUs; `0.0` when there is none. Always 0 off Linux.
pub fn cgroup_cpu_quota() -> f64 {
    #[cfg(target_os = "linux")]
    {
        let self_cgroup = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
        cgroup_quota_at(std::path::Path::new("/sys/fs/cgroup"), &self_cgroup)
    }
    #[cfg(not(target_os = "linux"))]
    {
        0.0
    }
}

/// Checks a user core list against the processors this process may use and the processors `topology` knows. A core that does
/// not exist, or that this process may not run on, is an error that names it; an otherwise valid list is returned unchanged.
pub fn validate_cores(topology: &Topology, allowed: &[usize], cores: &[usize], flag: &str) -> Result<(), String> {
    // existence is checked against the allowed set, not the quota-restricted topology: a core inside the
    // affinity set exists and can be pinned even when the quota keeps it out of the automatic counts
    // (for example `--aux-cpus 1,3` on a host where siblings 1 and 3 are allowed but quota-dropped)
    let known: std::collections::BTreeSet<usize> = allowed.iter().copied().collect();
    for &cpu in cores {
        if !topology.can_pin() {
            return Err(format!(
                "{flag}: cannot pin on this system ({}) - core {cpu} has no processor the OS will accept; \
                 leave {flag} off, or use --threads N",
                topology.source
            ));
        }
        if !known.contains(&cpu) {
            return Err(format!("{flag}: core {cpu} does not exist on this machine ({}: {})", topology.source, topology.describe()));
        }
        if !allowed.contains(&cpu) {
            return Err(format!(
                "{flag}: core {cpu} exists but this process may not run on it (allowed: {}); \
                 widen the container or taskset limit, or drop it from the list",
                format_core_list(allowed)
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------------------
// Parsers
// ---------------------------------------------------------------------------------------------------------------------------

/// A sysfs CPU list such as `0-3,8,10-11`.
pub fn parse_cpu_list(text: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in text.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        match part.split_once('-') {
            Some((a, b)) => {
                if let (Ok(a), Ok(b)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                    out.extend(a..=b.min(a + 4096));
                }
            }
            None => out.extend(part.parse::<usize>()),
        }
    }
    out
}

/// What sysfs says about one logical processor.
#[derive(Clone, Debug, Default)]
pub struct LinuxCpu {
    pub id: usize,
    /// `topology/thread_siblings_list` (empty when missing).
    pub siblings: Vec<usize>,
    /// `cpu_capacity` (ARM and some x86 kernels).
    pub capacity: Option<u64>,
    /// `cpufreq/cpuinfo_max_freq` in kHz.
    pub max_khz: Option<u64>,
    /// NUMA node (`cpu<N>/node<M>` symlink, or the node file).
    pub node: Option<usize>,
}

/// Topology from sysfs data. Capacity wins over frequency, but only when every processor has one.
pub fn from_linux(cpus: &[LinuxCpu]) -> Topology {
    let use_capacity = !cpus.is_empty() && cpus.iter().all(|c| c.capacity.is_some());
    let raw: Vec<RawCpu> = cpus
        .iter()
        .map(|c| RawCpu {
            id: c.id,
            core: (0, c.siblings.iter().copied().chain([c.id]).min().unwrap_or(c.id) as u32),
            perf: if use_capacity { c.capacity.unwrap_or(0) } else { c.max_khz.unwrap_or(0) },
            node: c.node,
        })
        .collect();
    Topology::from_raw(&raw, true, "linux sysfs")
}

/// Topology from the bytes `GetSystemCpuSetInformation` returns: a series of `SYSTEM_CPU_SET_INFORMATION` records (size at 0,
/// type at 4, and for type 0 the CPU set: id at 8, group at 12, logical processor index at 14, core index at 15, efficiency class
/// at 18).
pub fn from_windows_cpu_sets(buffer: &[u8]) -> Topology {
    // (id, group, core, last level cache index, efficiency class)
    let mut sets = Vec::new();
    let mut at = 0usize;
    while at + 8 <= buffer.len() {
        let size = u32::from_le_bytes(buffer[at..at + 4].try_into().unwrap_or([0; 4])) as usize;
        if size < 8 || at + size > buffer.len() {
            break;
        }
        let kind = u32::from_le_bytes(buffer[at + 4..at + 8].try_into().unwrap_or([0; 4]));
        if kind == 0 && size >= 20 {
            let record = &buffer[at..at + size];
            let id = u32::from_le_bytes(record[8..12].try_into().unwrap_or([0; 4])) as usize;
            let group = u16::from_le_bytes(record[12..14].try_into().unwrap_or([0; 2]));
            sets.push((id, u32::from(group), u32::from(record[15]), record[16], record[18]));
        }
        at += size;
    }
    // Windows gives the efficiency cores and the low-power cores of Intel Core Ultra the same efficiency class. The low-power
    // cores sit outside the compute tile and do not share its last level cache, so a core below the top class that does not
    // share a cache with a top class core is ranked under the other efficiency cores.
    let top = sets.iter().map(|s| s.4).max().unwrap_or(0);
    let top_caches: Vec<u8> = sets.iter().filter(|s| s.4 == top).map(|s| s.3).collect();
    let raw: Vec<RawCpu> = sets
        .iter()
        .map(|&(id, group, core, cache, class)| RawCpu {
            id,
            core: (group, core),
            perf: u64::from(class) * 4 + if class == top || top_caches.contains(&cache) { 2 } else { 0 },
            // a plain records buffer carries no NUMA node numbers, so Windows topologies have node None
            node: None,
        })
        .collect();
    Topology::from_raw(&raw, false, "windows cpu sets")
}

// ---------------------------------------------------------------------------------------------------------------------------
// Detection
// ---------------------------------------------------------------------------------------------------------------------------

#[cfg(target_os = "linux")]
fn detect_os() -> Option<Topology> {
    let root = std::path::Path::new("/sys/devices/system/cpu");
    let allowed = linux_allowed()?;
    // read only the allowed processors: their siblings may name processors this process may not use
    let read = |id: usize, file: &str| std::fs::read_to_string(root.join(format!("cpu{id}")).join(file)).ok();
    let cpus: Vec<LinuxCpu> = allowed
        .into_iter()
        .map(|id| LinuxCpu {
            id,
            siblings: read(id, "topology/thread_siblings_list").map(|t| parse_cpu_list(&t)).unwrap_or_default(),
            capacity: read(id, "cpu_capacity").and_then(|t| t.trim().parse().ok()),
            max_khz: read(id, "cpufreq/cpuinfo_max_freq").and_then(|t| t.trim().parse().ok()),
            node: linux_cpu_node(root, id),
        })
        .collect();
    (!cpus.is_empty()).then(|| from_linux(&cpus))
}

#[cfg(target_os = "linux")]
fn linux_cpu_node(root: &std::path::Path, id: usize) -> Option<usize> {
    let dir = root.join(format!("cpu{id}"));
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if let Some(node) = name.to_string_lossy().strip_prefix("node") {
                if let Ok(node) = node.parse::<usize>() {
                    return Some(node);
                }
            }
        }
    }
    // some kernels know nodes but show no symlink: the node directory lists its processors
    let node_root = root.join("..").join("node");
    if let Ok(entries) = std::fs::read_dir(&node_root) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(node) = name.to_string_lossy().strip_prefix("node").and_then(|n| n.parse::<usize>().ok()) else {
                continue;
            };
            if let Ok(list) = std::fs::read_to_string(entry.path().join("cpulist")) {
                if parse_cpu_list(&list).contains(&id) {
                    return Some(node);
                }
            }
        }
    }
    None
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    extern "system" {
        pub fn GetCurrentProcess() -> *mut c_void;
        pub fn GetSystemCpuSetInformation(info: *mut u8, length: u32, returned: *mut u32, process: *mut c_void, flags: u32) -> i32;
        pub fn SetProcessDefaultCpuSets(process: *mut c_void, ids: *const u32, count: u32) -> i32;
        pub fn SetProcessInformation(process: *mut c_void, class: i32, info: *const c_void, size: u32) -> i32;
    }
}

#[cfg(windows)]
fn detect_os() -> Option<Topology> {
    let mut length = 0u32;
    // SAFETY: the first call only asks for the size; the second fills a buffer of that size.
    unsafe {
        let process = win::GetCurrentProcess();
        win::GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut length, process, 0);
        if length == 0 || length > 1 << 20 {
            return None;
        }
        let mut buffer = vec![0u8; length as usize];
        if win::GetSystemCpuSetInformation(buffer.as_mut_ptr(), length, &mut length, process, 0) == 0 {
            return None;
        }
        buffer.truncate(length as usize);
        Some(from_windows_cpu_sets(&buffer))
    }
}

#[cfg(target_os = "macos")]
fn detect_os() -> Option<Topology> {
    extern "C" {
        fn sysctlbyname(name: *const std::ffi::c_char, old: *mut std::ffi::c_void, len: *mut usize, new: *mut std::ffi::c_void, newlen: usize) -> i32;
    }
    let get = |name: &str| -> Option<usize> {
        let name = std::ffi::CString::new(name).ok()?;
        let (mut value, mut len) = (0u32, std::mem::size_of::<u32>());
        // SAFETY: `value` is a 4-byte buffer and `len` says so.
        let rc = unsafe { sysctlbyname(name.as_ptr(), (&raw mut value).cast(), &mut len, std::ptr::null_mut(), 0) };
        (rc == 0).then_some(value as usize)
    };
    let mut levels = Vec::new();
    for level in 0..8 {
        match (get(&format!("hw.perflevel{level}.physicalcpu")), get(&format!("hw.perflevel{level}.logicalcpu"))) {
            (Some(p), Some(l)) if p > 0 => levels.push((p, l.max(p))),
            _ => break,
        }
    }
    if !levels.is_empty() {
        return Some(Topology::from_levels(&levels));
    }
    Some(Topology::uniform(get("hw.physicalcpu")?, get("hw.logicalcpu")?, "macos sysctl"))
}

#[cfg(not(any(target_os = "linux", windows, target_os = "macos")))]
fn detect_os() -> Option<Topology> {
    None
}

/// The topology of this machine, as far as the process may use it.
///
/// A cgroup CPU quota does not shrink the affinity set (docker `--cpus 4` on a 32-core machine still allows 32
/// processors), but it does shrink `available_parallelism`. The topology is therefore restricted to the first
/// [`effective_limit`] processors of the preferred order (fastest cores first) whenever the quota or the available
/// parallelism is smaller than the allowed set, so every count derived from the topology (the policy, the prefill
/// pool, the layouts, the cache key) honours the quota in one place. Explicit `--pool-cores` are not capped.
pub fn detect() -> &'static Topology {
    static TOPOLOGY: OnceLock<Topology> = OnceLock::new();
    TOPOLOGY.get_or_init(|| {
        let available = std::thread::available_parallelism().map_or(1, usize::from);
        let allowed = allowed_logical();
        let quota = cgroup_cpu_quota();
        let base = match detect_os() {
            Some(t) if t.logical_count() > allowed.len() => t.restricted_to(&allowed),
            Some(t) if !t.cores.is_empty() => t,
            _ => Topology::uniform(allowed.len().max(1), allowed.len().max(1), "flat"),
        };
        let limit = effective_limit(base.logical_count(), available, quota);
        if limit < base.logical_count() {
            let keep: std::collections::BTreeSet<usize> = base.preferred_order().into_iter().take(limit).collect();
            let kept: Vec<usize> = keep.into_iter().collect();
            base.restricted_to(&kept)
        } else {
            base
        }
    })
}

// ---------------------------------------------------------------------------------------------------------------------------
// Keeping the process on the chosen cores
// ---------------------------------------------------------------------------------------------------------------------------

/// Restricts the process to the first `n` logical processors of [`Topology::preferred_order`] (Windows CPU sets), so the workers
/// stay on the chosen cores and off the low-power ones. `n` of at least every processor lifts the restriction. Returns whether
/// the operating system accepted it; always `false` where this is not implemented (Linux pins per thread instead, see
/// [`pin_current_thread`], and `--pin-cores` restricts the whole process). `FLLM_NO_PIN=1` disables it.
pub fn pin_first(topology: &Topology, n: usize) -> bool {
    if std::env::var_os("FLLM_NO_PIN").is_some_and(|v| !v.is_empty() && v != "0") || !topology.can_pin() {
        return false;
    }
    pin_ids(&topology.preferred_order(), n, topology.logical_count())
}

/// Whether pinning is turned off by `FLLM_NO_PIN=1` (the escape hatch for a shared machine).
pub fn pin_disabled() -> bool {
    std::env::var_os("FLLM_NO_PIN").is_some_and(|v| !v.is_empty() && v != "0")
}

/// Lifts a restriction made by [`pin_first`] (every logical processor again). Used when a measurement ends
/// without a decision, so the process is not left restricted to a count it did not choose.
pub fn lift_pin(topology: &Topology) {
    if topology.can_pin() && !pin_disabled() {
        let _ = pin_first(topology, topology.logical_count());
    }
}

/// Pins the calling thread to one logical processor. Linux: `sched_setaffinity` for the thread (pid 0). Windows:
/// `SetThreadSelectedCpuSets` with the CPU set id (correct past 64 processors, in every processor group). macOS
/// has no thread affinity: the call fails, and the caller runs unpinned. Returns whether the OS accepted it.
pub fn pin_current_thread(cpu: usize) -> bool {
    if pin_disabled() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
        }
        if cpu >= 1024 {
            return false;
        }
        let mut mask = [0u64; 16];
        mask[cpu / 64] = 1u64 << (cpu % 64);
        // SAFETY: the buffer is 128 bytes and the call is told so.
        unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) == 0 }
    }
    #[cfg(windows)]
    {
        // The topology's ids on Windows are CPU set ids, and `SetThreadSelectedCpuSets` takes exactly those,
        // across every processor group (past 64 processors included). The older affinity mask cannot name a
        // processor outside the thread's group, so it is not used.
        extern "system" {
            fn GetCurrentThread() -> *mut std::ffi::c_void;
            fn SetThreadSelectedCpuSets(thread: *mut std::ffi::c_void, ids: *const u32, count: u32) -> i32;
        }
        let id = cpu as u32;
        // SAFETY: `id` is a CPU set id the topology reported; it lives until the call returns.
        unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), &id, 1) != 0 }
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = cpu;
        false
    }
}

/// Pins the calling thread to a set of logical processors (for threads that should stay off the workers, such as the
/// server's). Linux: one affinity mask. Windows: the CPU set ids of the set. Returns whether it worked.
pub fn pin_current_thread_set(cores: &[usize]) -> bool {
    if cores.is_empty() || pin_disabled() {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
        }
        let mut mask = [0u64; 16];
        for &cpu in cores {
            if cpu >= 1024 {
                return false;
            }
            mask[cpu / 64] |= 1u64 << (cpu % 64);
        }
        // SAFETY: the buffer is 128 bytes and the call is told so.
        unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) == 0 }
    }
    #[cfg(windows)]
    {
        extern "system" {
            fn GetCurrentThread() -> *mut std::ffi::c_void;
            fn SetThreadSelectedCpuSets(thread: *mut std::ffi::c_void, ids: *const u32, count: u32) -> i32;
        }
        let ids: Vec<u32> = cores.iter().map(|&c| c as u32).collect();
        // SAFETY: `ids` lives until the call returns.
        unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), ids.as_ptr(), ids.len() as u32) != 0 }
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = cores;
        false
    }
}

/// On macOS there is no thread affinity. The next best thing is the quality-of-service class: a worker that helps
/// with inference asks for user-initiated work, which keeps it off the efficiency cores while a decode step runs.
/// This is a hint the scheduler may ignore, so the caller treats it as decoration, never as placement. Returns
/// whether the class was set.
#[cfg(target_os = "macos")]
pub fn macos_qos_hint() -> bool {
    extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: i32, relative_priority: i32) -> i32;
    }
    // QOS_CLASS_USER_INITIATED = 25.
    // SAFETY: plain integers.
    unsafe { pthread_set_qos_class_self_np(25, 0) == 0 }
}

#[cfg(windows)]
fn pin_ids(order: &[usize], n: usize, all: usize) -> bool {
    let ids: Vec<u32> = order.iter().take(n).map(|&id| id as u32).collect();
    let (ptr, count) = if n >= all { (std::ptr::null(), 0) } else { (ids.as_ptr(), ids.len() as u32) };
    // SAFETY: `ptr` points to `count` ids that live until the call returns.
    unsafe { win::SetProcessDefaultCpuSets(win::GetCurrentProcess(), ptr, count) != 0 }
}

#[cfg(not(windows))]
fn pin_ids(_order: &[usize], _n: usize, _all: usize) -> bool {
    false
}

/// Windows: opts the process out of power throttling (EcoQoS), which moves the threads of a background-looking process to the
/// efficiency cores. No effect elsewhere. Returns whether the call was accepted.
#[cfg(windows)]
pub fn disable_power_throttling() -> bool {
    #[repr(C)]
    struct State {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }
    let state = State { version: 1, control_mask: 1, state_mask: 0 };
    // SAFETY: `state` is a PROCESS_POWER_THROTTLING_STATE (ProcessPowerThrottling = 4) of the size passed.
    unsafe { win::SetProcessInformation(win::GetCurrentProcess(), 4, (&raw const state).cast(), std::mem::size_of::<State>() as u32) != 0 }
}

#[cfg(not(windows))]
pub fn disable_power_throttling() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linux_cpu(id: usize, siblings: &[usize], capacity: Option<u64>, khz: Option<u64>) -> LinuxCpu {
        LinuxCpu { id, siblings: siblings.to_vec(), capacity, max_khz: khz, node: None }
    }

    /// Core Ultra 5 235U as Linux shows it: 2 P cores with SMT (cpu0-3), 8 E cores (4-11), 2 low-power E cores (12-13).
    fn ultra_235u() -> Topology {
        let mut cpus = Vec::new();
        for core in 0..2 {
            for t in 0..2 {
                cpus.push(linux_cpu(core * 2 + t, &[core * 2, core * 2 + 1], None, Some(4_400_000 - (t as u64) * 10_000)));
            }
        }
        for id in 4..12 {
            cpus.push(linux_cpu(id, &[id], None, Some(3_600_000)));
        }
        for id in 12..14 {
            cpus.push(linux_cpu(id, &[id], None, Some(2_500_000)));
        }
        from_linux(&cpus)
    }

    /// `p` P cores with SMT, `e` E cores, `l` low-power cores, as Windows CPU sets (efficiency classes 2, 1 and, for the
    /// low-power cores, 0 or, as on real Core Ultra parts, 1 again). The low-power cores have a cache of their own.
    fn windows_buffer(p: usize, e: usize, l: usize) -> Vec<u8> {
        windows_buffer_with(p, e, l, 0)
    }

    fn windows_buffer_with(p: usize, e: usize, l: usize, lpe_class: u8) -> Vec<u8> {
        let mut out = Vec::new();
        let mut index = 0u32;
        let mut core = 0u8;
        let push = |class: u8, cache: u8, smt: usize, out: &mut Vec<u8>, index: &mut u32, core: &mut u8| {
            for _ in 0..smt {
                let mut record = [0u8; 32];
                record[0..4].copy_from_slice(&32u32.to_le_bytes());
                record[8..12].copy_from_slice(&(0x100 + *index).to_le_bytes());
                record[14] = *index as u8;
                record[15] = *core;
                record[16] = cache;
                record[18] = class;
                out.extend_from_slice(&record);
                *index += 1;
            }
            *core += 1;
        };
        for _ in 0..p {
            push(2, 0, 2, &mut out, &mut index, &mut core);
        }
        for _ in 0..e {
            push(1, 0, 1, &mut out, &mut index, &mut core);
        }
        for _ in 0..l {
            push(lpe_class, 1, 1, &mut out, &mut index, &mut core);
        }
        out
    }

    #[test]
    fn cpu_lists() {
        assert_eq!(parse_cpu_list("0-3,8,10-11\n"), vec![0, 1, 2, 3, 8, 10, 11]);
        assert_eq!(parse_cpu_list(""), Vec::<usize>::new());
        assert_eq!(parse_cpu_list("5"), vec![5]);
    }

    #[test]
    fn ranks_cluster_similar_values() {
        assert_eq!(perf_ranks(&[1024, 1009, 640, 640, 300], true), vec![2, 2, 1, 1, 0]);
        assert_eq!(perf_ranks(&[2, 1, 0, 2], false), vec![2, 1, 0, 2]);
        assert_eq!(perf_ranks(&[1024, 1009], false), vec![1, 0]);
    }

    #[test]
    fn linux_sample() {
        let t = ultra_235u();
        assert_eq!((t.physical_cores(), t.logical_count()), (12, 14));
        let classes: Vec<_> = t.classes().iter().map(|c| (c.cores, c.threads)).collect();
        assert_eq!(classes, vec![(2, 2), (8, 8), (2, 4)]);
        assert_eq!(t.describe(), "hybrid processor: 2 performance cores, 8 efficiency cores, 2 low-power efficiency cores");
        // capacity is preferred when every processor has one
        let arm: Vec<_> = (0..8).map(|i| linux_cpu(i, &[i], Some(if i < 4 { 430 } else { 1024 }), Some(1))).collect();
        let t = from_linux(&arm);
        assert_eq!(t.classes().iter().map(|c| c.cores).collect::<Vec<_>>(), vec![4, 4]);
        assert_eq!(t.cores[0].rank, 0);
    }

    #[test]
    fn windows_sample() {
        let t = from_windows_cpu_sets(&windows_buffer(2, 8, 2));
        assert_eq!((t.physical_cores(), t.logical_count()), (12, 14));
        assert_eq!(t.classes().iter().map(|c| (c.cores, c.threads)).collect::<Vec<_>>(), vec![(2, 2), (8, 8), (2, 4)]);
        assert_eq!(t.cores[0].logical, vec![0x100, 0x101]);
        // the same classes as Windows reports them on a Core Ultra: efficiency and low-power cores share a class
        let t = from_windows_cpu_sets(&windows_buffer_with(2, 8, 2, 1));
        assert_eq!(t.classes().iter().map(|c| (c.cores, c.threads)).collect::<Vec<_>>(), vec![(2, 2), (8, 8), (2, 4)]);
        assert_eq!(t.default_threads(), 8);
        // a truncated or foreign record ends the walk instead of panicking
        let mut cut = windows_buffer(1, 1, 0);
        cut.truncate(40);
        assert_eq!(from_windows_cpu_sets(&cut).logical_count(), 1);
        assert_eq!(from_windows_cpu_sets(&[]).logical_count(), 0);
    }

    #[test]
    fn apple_levels() {
        let t = Topology::from_levels(&[(8, 8), (4, 4)]);
        assert_eq!(t.describe(), "hybrid processor: 8 performance cores, 4 efficiency cores");
        assert_eq!(t.default_threads(), 11);
        assert_eq!(t.prefill_threads(), 11);
        assert_eq!(Topology::uniform(8, 16, "x").prefill_threads(), 16);
        assert_eq!(ultra_235u().prefill_threads(), 8);
    }

    #[test]
    fn default_thread_policy_table() {
        // (name, topology, expected default)
        let table: Vec<(&str, Topology, usize)> = vec![
            ("core ultra 5 235u", ultra_235u(), 8),
            ("14th gen 6P+8E+2LPE", from_windows_cpu_sets(&windows_buffer(6, 8, 2)), 12),
            ("8 equal cores with SMT", Topology::uniform(8, 16, "x"), 8),
            ("4 equal cores", Topology::uniform(4, 4, "x"), 4),
            ("apple m2 pro 8P+4E", Topology::from_levels(&[(8, 8), (4, 4)]), 11),
            ("64-core server with SMT", Topology::uniform(64, 128, "x"), 64),
            ("flat fallback", Topology::uniform(6, 6, "flat"), 6),
            ("2P+4E (two classes)", from_windows_cpu_sets(&windows_buffer(2, 4, 0)), 5),
        ];
        for (name, topology, expected) in table {
            assert_eq!(topology.default_threads(), expected, "{name}");
            assert!(topology.default_threads() <= topology.logical_count(), "{name}");
            assert!(topology.prefill_threads() >= topology.default_threads(), "{name}");
        }
    }

    #[test]
    fn preferred_order_fills_fast_cores_first() {
        let t = from_windows_cpu_sets(&windows_buffer(2, 8, 2));
        let order = t.preferred_order();
        assert_eq!(order.len(), 14);
        // 8 threads: both P cores and 6 E cores, no hardware thread twice on one core
        let first8: Vec<_> = order.iter().take(8).copied().collect();
        assert_eq!(first8, vec![0x100, 0x102, 0x104, 0x105, 0x106, 0x107, 0x108, 0x109]);
        // then the other E cores, then the P siblings, the low-power cores last
        assert_eq!(&order[8..10], &[0x10a, 0x10b]);
        assert_eq!(&order[10..12], &[0x101, 0x103]);
        assert_eq!(&order[12..], &[0x10c, 0x10d]);
        // equal cores: first threads before siblings
        assert_eq!(Topology::uniform(2, 4, "x").preferred_order(), vec![0, 2, 1, 3]);
    }

    #[test]
    fn candidates_and_row_limit() {
        assert_eq!(candidates(8, 14), vec![4, 5, 6, 7, 8, 9, 10]);
        assert_eq!(candidates(8, 8), vec![4, 5, 6, 7, 8]);
        assert_eq!(candidates(1, 1), vec![1]);
        assert_eq!(candidates(4, 16), vec![2, 3, 4, 5, 6]); // no 1-thread candidate above a policy of 2
        assert_eq!(candidates(64, 128), vec![32, 43, 48, 53, 64, 72, 80]);
        // the 235U policy of 11 must reach the measured best count of 8 (the quarter step missed it)
        assert!(candidates(11, 12).contains(&8), "candidates(11, 12) = {:?}", candidates(11, 12));
        assert_eq!(candidates(12, 12), vec![6, 8, 9, 10, 12]);
        assert_eq!(limit_for_rows(16, 2048), 16);
        assert_eq!(limit_for_rows(16, 128), 4);
        assert_eq!(limit_for_rows(16, 10), 1);
    }

    #[test]
    fn detection_is_consistent_with_this_machine() {
        let t = detect();
        assert!(t.logical_count() >= 1);
        assert!(t.default_threads() >= 1 && t.default_threads() <= t.logical_count());
        assert_eq!(t.to_json()["logical_processors"], t.logical_count());
    }

    #[test]
    fn core_lists_parse_and_reject() {
        assert_eq!(parse_core_list("0-7,16-23").unwrap(), (0..8).chain(16..24).collect::<Vec<_>>());
        assert_eq!(parse_core_list("0,2,4,6").unwrap(), vec![0, 2, 4, 6]);
        assert_eq!(parse_core_list("2-14:2").unwrap(), vec![2, 4, 6, 8, 10, 12, 14]);
        assert_eq!(parse_core_list(" 3 - 5 , 9 ").unwrap(), vec![3, 4, 5, 9]);
        for bad in ["", " ", "0,,1", "5-2", "0-7:0", "a", "0-1x", "1,1", "0-2,2", "-1", "0-"] {
            assert!(parse_core_list(bad).is_err(), "'{bad}' must be rejected");
        }
        let err = parse_core_list("5-2").unwrap_err();
        assert!(err.contains("reversed"), "{err}");
        assert_eq!(format_core_list(&[0, 1, 2, 3, 8]), "0-3,8");
        assert_eq!(format_core_list(&[]), "none");
    }

    #[test]
    fn layout_candidates_describe_the_machine() {
        // hybrid: policy, all physical cores, fast-only, fast minus one, plus SMT, all logical
        let t = ultra_235u();
        let names: Vec<_> = layouts(&t).into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, vec!["policy".to_owned(), "all-physical".to_owned(), "fast-only".to_owned(), "fast-minus-one".to_owned()]);
        let by_name = |n: &str| layouts(&t).iter().find(|(name, _)| name == n).map(|(_, c)| c.clone()).unwrap();
        assert_eq!(by_name("fast-only"), vec![0, 2]);
        assert_eq!(by_name("fast-minus-one"), vec![0]);
        assert_eq!(by_name("all-physical").len(), 10);
        // no automatic layout ever puts two workers on one core (the all-logical arm collapsed under load)
        for (_, cores) in layouts(&t) {
            for core in &t.cores {
                assert!(cores.iter().filter(|c| core.logical.contains(c)).count() <= 1);
            }
        }
        // one thread per physical core, never the same core twice in all-physical
        let ap = by_name("all-physical");
        let mut seen = std::collections::BTreeSet::new();
        for &cpu in &ap {
            let core = t.cores.iter().find(|c| c.logical.contains(&cpu)).unwrap();
            assert!(seen.insert(core.logical[0]), "core {cpu} twice");
        }
        // one class, no SMT: everything coincides, one candidate
        let flat = Topology::uniform(4, 4, "x");
        assert_eq!(layouts(&flat).len(), 1);
        // one class with SMT: policy == all-physical
        let smt = Topology::uniform(8, 16, "x");
        let names: Vec<_> = layouts(&smt).into_iter().map(|(n, c)| (n, c.len())).collect();
        assert_eq!(names, vec![("policy".to_owned(), 8)]);
    }

    /// Two sockets, two NUMA nodes, 8 cores with SMT each (16 logical per node).
    fn dual_socket() -> Topology {
        let mut cpus = Vec::new();
        for node in 0..2usize {
            for core in 0..8usize {
                for thread in 0..2usize {
                    let id = node * 16 + core * 2 + thread;
                    cpus.push(LinuxCpu {
                        id,
                        siblings: vec![node * 16 + core * 2, node * 16 + core * 2 + 1],
                        capacity: None,
                        max_khz: Some(3_000_000),
                        node: Some(node),
                    });
                }
            }
        }
        from_linux(&cpus)
    }

    #[test]
    fn dual_socket_numa_topology() {
        let t = dual_socket();
        assert_eq!(t.node_count(), 2);
        assert_eq!(t.nodes(), vec![0, 1]);
        // the interleaved order spans both nodes in every prefix of 2 or more
        let order = t.interleaved_primary_order();
        assert_eq!(order[..2], [0, 16]);
        assert_eq!(order[..4], [0, 16, 2, 18]);
        let names: Vec<_> = layouts(&t).into_iter().map(|(n, c)| (n, c.len())).collect();
        assert_eq!(names, vec![("policy".to_owned(), 16)]);
        let json = t.to_json();
        assert_eq!(json["numa_nodes"], 2);
    }

    #[test]
    fn restricted_topology_keeps_classes_of_the_allowed_cores() {
        // a container that sees only the 2 P cores and 4 E cores of a 235U
        let allowed: Vec<usize> = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let t = ultra_235u().restricted_to(&allowed);
        assert_eq!((t.physical_cores(), t.logical_count()), (6, 8));
        let classes: Vec<_> = t.classes().iter().map(|c| (c.cores, c.threads)).collect();
        assert_eq!(classes, vec![(4, 4), (2, 4)]);
        assert_eq!(t.default_threads(), 5);
        // a core that loses its second thread stays one core
        let t = ultra_235u().restricted_to(&[1, 3, 4]);
        assert_eq!((t.physical_cores(), t.logical_count()), (3, 3));
    }

    #[test]
    fn quota_walk_reads_v2_and_v1() {
        let dir = std::env::temp_dir().join(format!("fllm-quota-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let group = dir.join("a").join("b");
        std::fs::create_dir_all(&group).unwrap();
        // parent quota 12 (the container limit), own group quota 4: the tightest wins
        std::fs::write(dir.join("cpu.max"), "max 100000\n").unwrap();
        std::fs::write(dir.join("a").join("cpu.max"), "1200000 100000\n").unwrap();
        std::fs::write(group.join("cpu.max"), "400000 100000\n").unwrap();
        assert_eq!(cgroup_quota_at(&dir, "0::/a/b\n"), 4.0);
        // v1: a quota of -1 is unlimited, 1200000/100000 = 12
        let v1 = dir.join("cpu");
        std::fs::create_dir_all(v1.join("x")).unwrap();
        std::fs::write(v1.join("cpu.cfs_quota_us"), "-1\n").unwrap();
        std::fs::write(v1.join("cpu.cfs_period_us"), "100000\n").unwrap();
        std::fs::write(v1.join("x").join("cpu.cfs_quota_us"), "1200000\n").unwrap();
        std::fs::write(v1.join("x").join("cpu.cfs_period_us"), "100000\n").unwrap();
        assert_eq!(cgroup_quota_at(&dir, "3:cpu,cpuacct:/x\n"), 12.0);
        // no self line: the mount root only
        assert_eq!(cgroup_quota_at(&dir, ""), 0.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn planned_workers_respects_quota_and_cap() {
        let server = Topology::uniform(64, 128, "x");
        // no 32 cap in the plan: 64 physical cores plan 63 workers (one to the feeding thread);
        // the automatic choice is capped only by the quota (see automatic_cap / automatic_threads)
        assert_eq!(planned_workers(&server, 0.0), 63);
        assert_eq!(planned_workers(&server, 12.0), 11);
        assert_eq!(planned_workers(&server, 4.0), 3);
        assert_eq!(planned_workers(&ultra_235u(), 0.0), 12);
        assert_eq!(planned_workers(&Topology::uniform(4, 8, "flat"), 0.0), 4);
        assert_eq!(planned_workers(&Topology::uniform(8, 16, "flat"), 0.0), 8);
    }

    /// Without a quota no automatic count may be lower than the policy or the prefill rule names, and the
    /// counts around the policy must stay measurable (8c/16t prompt threads must stay 16, not fall to the physical-core count). With a quota every automatic count honours the effective limit.
    #[test]
    fn machines_without_a_quota_keep_their_threads_and_a_measurement() {
        for (name, t) in [
            ("desktop 8c/16t", Topology::uniform(8, 16, "linux sysfs")),
            ("desktop 16c/32t", Topology::uniform(16, 32, "linux sysfs")),
            ("workstation 32c/64t", Topology::uniform(32, 64, "linux sysfs")),
            ("server 64c/128t", Topology::uniform(64, 128, "linux sysfs")),
            ("flat 8c/16t", Topology::uniform(8, 16, "flat")),
            ("235U 2P+8E+2LPE", ultra_235u()),
        ] {
            let n = t.logical_count();
            let auto = automatic_threads(&t, 0.0, n, None, 0);
            assert_eq!(auto, t.default_threads().min(n), "{name}: automatic {auto} below policy");
            let prefill = prefill_for(&t, 0.0, n, auto);
            assert_eq!(prefill, t.prefill_threads().max(auto), "{name}: prefill {prefill} below the prefill rule {}", t.prefill_threads());
            let measured: Vec<usize> = candidates(auto, n).into_iter().filter(|&c| c <= automatic_cap(&t, 0.0, n)).collect();
            assert!(measured.len() >= 2, "{name}: nothing to measure (cap {}, candidates {:?})", automatic_cap(&t, 0.0, n), candidates(auto, n));
            assert!(measured.contains(&auto), "{name}: policy {auto} not among {measured:?}");
        }
        // with a quota the limit binds the measured count and the prefill pool alike
        let server = Topology::uniform(32, 64, "linux sysfs");
        assert_eq!(automatic_cap(&server, 4.0, 4), 4);
        assert_eq!(automatic_threads(&server, 4.0, 4, None, 0), 4);
        assert_eq!(prefill_for(&server, 4.0, 4, 4), 4);
        assert!(candidates(4, 64).iter().all(|&c| c >= 2), "candidates(4, 64) = {:?} must not offer 1 thread", candidates(4, 64));
    }

    #[test]
    fn validate_cores_names_the_bad_core() {
        let t = ultra_235u();
        let allowed: Vec<usize> = (0..14).collect();
        assert!(validate_cores(&t, &allowed, &[0, 2, 4], "--pool-cores").is_ok());
        let err = validate_cores(&t, &allowed, &[99], "--pool-cores").unwrap_err();
        assert!(err.contains("99") && err.contains("does not exist"), "{err}");
        let subset: Vec<usize> = vec![0, 1, 2, 3];
        let err = validate_cores(&t, &subset, &[8], "--pool-cores").unwrap_err();
        assert!(err.contains("8") && err.contains("does not exist"), "{err}");
        // a core inside the allowed set but outside the (quota-restricted) topology still validates:
        // existence is the allowed set, the quota only caps automatic choices
        let restricted = t.restricted_to(&[0, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
        assert!(validate_cores(&restricted, &allowed, &[1, 3], "--aux-cpus").is_ok());
        let mac = Topology::from_levels(&[(4, 4)]);
        let err = validate_cores(&mac, &[0, 1, 2, 3], &[0], "--pool-cores").unwrap_err();
        assert!(err.contains("cannot pin"), "{err}");
    }

    #[test]
    fn windows_more_than_64_processors() {
        // 2 groups of 64: 40 cores with SMT in group 0, 40 in group 1
        let mut buffer = Vec::new();
        let mut core = 0u8;
        for _group in 0..2u8 {
            for _ in 0..40 {
                for _thread in 0..2 {
                    let mut record = [0u8; 32];
                    record[0..4].copy_from_slice(&32u32.to_le_bytes());
                    record[12..14].copy_from_slice(&u16::to_le_bytes(u16::from(_group)));
                    record[15] = core;
                    record[18] = 1;
                    buffer.extend_from_slice(&record);
                }
                core += 1;
            }
        }
        let t = from_windows_cpu_sets(&buffer);
        assert_eq!((t.physical_cores(), t.logical_count()), (80, 160));
        assert_eq!(t.default_threads(), 80);
        // the group is part of the core key: cores of group 1 are distinct from those of group 0
        assert_eq!(t.cores[40].logical.len(), 2);
    }

    #[test]
    fn quota_limits_every_automatic_count() {
        // the whole automatic choice under a quota: policy, prefill, layouts, cache, planned workers.
        // `detect()` restricts the topology with `effective_limit`; every derived count must respect it.
        // (allowed, available, quota, expected limit)
        let table = [(32usize, 4usize, 4.0f64, 4usize), (14, 12, 12.0, 12), (32, 32, 0.0, 32), (14, 14, 0.0, 14), (32, 1, 0.5, 1)];
        for (allowed, available, quota, limit) in table {
            let linux = Topology::uniform(allowed, allowed, "linux sysfs");
            let t = linux.restricted_to(&linux.preferred_order().into_iter().take(limit).collect::<Vec<_>>());
            assert_eq!(t.logical_count(), limit, "allowed {allowed} available {available} quota {quota}");
            assert!(t.default_threads() <= limit && t.default_threads() >= 1, "policy {} over limit {limit}", t.default_threads());
            assert!(t.prefill_threads() <= t.logical_count(), "prefill over the restricted topology");
            for (name, cores) in layouts(&t) {
                assert!(cores.len() <= limit, "layout {name} of {} over limit {limit}", cores.len());
            }
            assert!(planned_workers(&t, quota) <= limit, "planned workers over limit {limit}");
            assert!(automatic_cap(&t, quota, available) <= limit, "worker cap over limit {limit}");
            assert_eq!(effective_limit(allowed, available, quota), limit, "allowed {allowed} available {available} quota {quota}");
        }
        // a 32-core machine under --cpus 4: the restricted topology used by detect() must not offer more
        // than the limit anywhere (before the restriction the policy there was 32)
        let server = Topology::uniform(32, 32, "linux sysfs");
        let t = server.restricted_to(&server.preferred_order().into_iter().take(effective_limit(32, 4, 4.0)).collect::<Vec<_>>());
        assert_eq!((t.logical_count(), t.default_threads(), t.prefill_threads()), (4, 4, 4));
    }

    /// A CPU quota without an affinity limit (docker --cpus): `detect` must not count the processors of
    /// the whole machine.
    #[test]
    fn a_quota_without_an_affinity_limit_limits_the_workers() {
        let available = std::thread::available_parallelism().map_or(1, usize::from);
        let t = detect();
        assert!(t.logical_count() <= available, "{} processors planned, {available} may run", t.logical_count());
        assert!(automatic_cap(t, cgroup_cpu_quota(), available) <= available);
        // the same steps as in detect() for a server with 32 processors and --cpus 4
        let server = Topology::uniform(32, 32, "x");
        let four = server.restricted_to(&server.preferred_order().into_iter().take(effective_limit(32, 4, 4.0)).collect::<Vec<_>>());
        assert_eq!((four.logical_count(), four.default_threads()), (4, 4));
    }
}
