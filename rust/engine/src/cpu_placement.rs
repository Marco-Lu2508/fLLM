//! Where the CPU workers run: the chosen layout, the `--pool-cores` / `--aux-cpus` lists, and NUMA worker order.
//!
//! The worker pool of a decode step holds rayon threads. This module names the logical processors they are fixed to
//! (one thread index per processor) and the processors every other thread of the process stays on.
//!
//! Pinning is on by default only when the user named cores. The automatic thread choice in `cpu_threads` never
//! pins, so on a shared machine the workers float and the OS places them; `--pool-cores` always pins, and
//! `FLLM_NO_PIN=1` always turns it off.
//!
//! NUMA: weights are file mappings. A page sits on the node of the thread that faulted it in; the loader reads the
//! file from one unpinned thread, so every page lands on that thread's node whatever this module asks for, and
//! pages already resident stay where they were first read. There is therefore no first-touch placement of weights
//! here. What this module offers is the worker order: [`crate::cpu_topology::Topology::interleaved_primary_order`]
//! spreads a prefix of workers over the nodes, which is the part the scheduler can honour. The row dispatch itself
//! is dynamic (`cpu_schedule` claims panels from a shared counter), so no line binds a row range to the workers of
//! one node, and page placement would be useless even if it worked; see `docs/cpu-placement.md`.
use crate::cpu_topology::{self as topology, Topology};
use std::sync::Mutex;

/// The layout this process runs with: the processors of the workers in thread order, or `None` for "the OS places
/// them". Set once, before any pool is built.
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    /// Name of the layout (`policy`, `all-physical`, ...), a `--pool-cores` list, or `none`.
    pub layout: String,
    /// One processor per worker thread, in thread order; empty when unpinned.
    pub cores: Vec<usize>,
    /// Where the choice came from (`--pool-cores`, `autotune`, `policy`, `flag`, `none`).
    pub source: &'static str,
}

static PLACEMENT: Mutex<Option<Placement>> = Mutex::new(None);
static AUX: Mutex<Option<Vec<usize>>> = Mutex::new(None);

/// A process-wide lock that guards the recorded placement and aux set together, so a test that records one can
/// hold the lock while it reads the other back (see the placement tests). Production records once at start-up.
#[cfg(test)]
static PLACEMENT_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
pub(crate) fn placement_lock() -> std::sync::MutexGuard<'static, ()> {
    PLACEMENT_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Records the layout of this process (best called once, before the pools are built).
pub fn record(placement: Placement) {
    *lock(&PLACEMENT) = Some(placement);
}

/// The recorded layout, if any.
pub fn current() -> Option<Placement> {
    lock(&PLACEMENT).clone()
}

/// The processor of worker `index`, when the layout pins workers.
pub fn core_for(index: usize) -> Option<usize> {
    current().and_then(|p| p.cores.get(index).copied())
}

/// Whether workers are pinned at all.
pub fn pinned() -> bool {
    current().is_some_and(|p| !p.cores.is_empty())
}

/// The layout as JSON (the start report, `fllm-rs devices`, the metrics).
pub fn to_json() -> serde_json::Value {
    let topology = topology::detect();
    match current() {
        Some(p) => serde_json::json!({
            "layout": p.layout,
            "source": p.source,
            "cores": topology::format_core_list(&p.cores),
            "workers": p.cores.len(),
            "pinned": !p.cores.is_empty(),
            "aux_cpus": aux_cpus().map(|c| topology::format_core_list(&c)),
            "numa_nodes": topology.node_count(),
        }),
        None => serde_json::json!({
            "layout": "none",
            "source": "unset",
            "cores": "none",
            "workers": 0,
            "pinned": false,
            "aux_cpus": aux_cpus().map(|c| topology::format_core_list(&c)),
            "numa_nodes": topology.node_count(),
        }),
    }
}

/// One line for the start report.
pub fn summary() -> String {
    match current() {
        Some(p) if !p.cores.is_empty() => {
            let nodes = topology::detect().node_count();
            let mut line = format!("layout {} ({}): {} workers on cores {}", p.layout, p.source, p.cores.len(), topology::format_core_list(&p.cores));
            if nodes > 1 {
                line.push_str(&format!(" on {nodes} NUMA nodes"));
            }
            line
        }
        Some(p) => format!("layout {} ({}): workers not pinned, the OS places them", p.layout, p.source),
        None => "layout none: workers not pinned (no choice recorded)".to_owned(),
    }
}

/// Records the `--aux-cpus` set (the processors every thread that is not a worker stays on).
pub fn record_aux(cores: Vec<usize>) {
    *lock(&AUX) = Some(cores);
}

/// The recorded aux set, when any thread was kept off the workers.
pub fn aux_cpus() -> Option<Vec<usize>> {
    lock(&AUX).clone()
}

/// Pins the calling thread to the aux set, when one was chosen. Called first thing by the threads that are not
/// workers: the HTTP runtime thread and its tokio workers, the step thread (see `server::serve`), and any thread a
/// test spawns for the purpose. A thread created by a library without this call (a tokio worker pool built
/// elsewhere, a tokenizer thread) keeps the affinity it inherited at spawn; `--pool-cores` pins workers per
/// thread, the aux set applies only where this is called, which the server does at every spawn it owns.
pub fn pin_aux_thread() {
    if let Some(cores) = aux_cpus() {
        if !cores.is_empty() {
            topology::pin_current_thread_set(&cores);
        }
    }
}

/// The processors for the non-worker threads when the user gave no `--aux-cpus`: whole cores no worker uses first
/// (their own core costs a worker nothing), then the SMT siblings of the worker cores (they share the core, so an
/// aux thread there competes for the worker's load ports; measured slower, see `docs/cpu-placement.md`). Never a
/// processor a worker sits on, and never a sibling of one when a spare core exists. Empty when every core has a
/// worker (then there is nowhere safe to keep the other threads, and they float).
pub fn auto_aux_cores(topology: &Topology, workers: &[usize]) -> Vec<usize> {
    let worker_cores: std::collections::BTreeSet<usize> = topology
        .cores
        .iter()
        .filter(|c| c.logical.iter().any(|id| workers.contains(id)))
        .map(|c| c.logical[0])
        .collect();
    let mut out: Vec<usize> = Vec::new();
    // whole spare cores first: a core no worker uses is free
    for core in &topology.cores {
        if !worker_cores.contains(&core.logical[0]) {
            out.extend(core.logical.iter().copied());
        }
    }
    // then the SMT siblings of the worker cores (last resort: they share the core with a worker)
    if out.is_empty() {
        for core in &topology.cores {
            if worker_cores.contains(&core.logical[0]) {
                out.extend(core.logical.iter().skip(1).copied());
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    // never a worker's own processor
    out.retain(|c| !workers.contains(c));
    out
}

/// Validates the `--pool-cores` and `--aux-cpus` lists together against `allowed` (the processors this process
/// may use) and returns the placement they ask for. A core in both lists is an error that names it; a core that
/// does not exist or that this process may not use is an error from [`topology::validate_cores`]. The overlap is
/// checked first, so it is reported even when a core is also outside the allowed set.
pub fn from_lists(topology: &Topology, pool: Option<&[usize]>, aux: Option<&[usize]>) -> Result<Placement, String> {
    from_lists_allowed(topology, &topology::allowed_logical(), pool, aux)
}

/// [`from_lists`] with the allowed set given (for tests on machines with other limits).
pub fn from_lists_allowed(topology: &Topology, allowed: &[usize], pool: Option<&[usize]>, aux: Option<&[usize]>) -> Result<Placement, String> {
    if let (Some(pool), Some(aux)) = (pool, aux) {
        for &cpu in pool {
            if aux.contains(&cpu) {
                return Err(format!("core {cpu} is in both --pool-cores and --aux-cpus; a processor cannot hold a worker and the server at once"));
            }
        }
    }
    if let Some(cores) = pool {
        topology::validate_cores(topology, allowed, cores, "--pool-cores")?;
    }
    if let Some(cores) = aux {
        topology::validate_cores(topology, allowed, cores, "--aux-cpus")?;
    }
    match pool {
        Some(cores) => Ok(Placement {
            layout: format!("pool-cores {}", topology::format_core_list(cores)),
            cores: cores.to_vec(),
            source: "--pool-cores",
        }),
        None => Ok(Placement { layout: "none".to_owned(), cores: Vec::new(), source: "none" }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_topology::LinuxCpu;

    #[test]
    fn auto_aux_never_takes_a_workers_processor_and_prefers_spare_cores() {
        let t = Topology::uniform(4, 8, "x");
        // workers on the first thread of every core: no spare core, so the siblings are the last resort
        let aux = auto_aux_cores(&t, &[0, 2, 4, 6]);
        assert_eq!(aux, vec![1, 3, 5, 7]);
        // workers on cores 0, 1 and 2 (first threads): core 3 is spare and comes first, no worker sibling
        let aux = auto_aux_cores(&t, &[0, 2, 4]);
        assert_eq!(aux, vec![6, 7]);
        // workers on cores 0 and 1 only: cores 2 and 3 are spare and come first, no sibling of a worker
        let aux = auto_aux_cores(&t, &[0, 1, 2, 3]);
        assert_eq!(aux, vec![4, 5, 6, 7]);
        // workers everywhere: nothing spare, and no sibling left either
        assert!(auto_aux_cores(&t, &[0, 1, 2, 3, 4, 5, 6, 7]).is_empty());
    }

    #[test]
    fn both_lists_may_not_hold_one_core() {
        let t = Topology::uniform(8, 16, "linux sysfs");
        let allowed: Vec<usize> = (0..16).collect();
        let err = from_lists_allowed(&t, &allowed, Some(&[0, 2]), Some(&[2, 4])).unwrap_err();
        assert!(err.contains("both"), "{err}");
        let ok = from_lists_allowed(&t, &allowed, Some(&[0, 2]), Some(&[4, 6])).unwrap();
        assert_eq!(ok.cores, vec![0, 2]);
        assert_eq!(ok.source, "--pool-cores");
    }

    #[test]
    fn record_and_read_back() {
        // hold the placement lock: no other test can change the globals underneath this one
        let _guard = placement_lock();
        record(Placement { layout: "test".to_owned(), cores: vec![0, 2], source: "policy" });
        assert_eq!(current().map(|p| p.cores), Some(vec![0, 2]));
        assert_eq!(core_for(1), Some(2));
        assert_eq!(core_for(usize::MAX / 2), None);
        let json = to_json();
        assert_eq!(json["layout"], "test");
        assert!(summary().contains("layout"));
        record_aux(vec![1]);
        assert_eq!(aux_cpus(), Some(vec![1]));
    }

    #[test]
    fn two_nodes_keep_their_worker_order() {
        // NUMA ordering that remains: a prefix of the interleaved order spans both nodes
        let mut cpus = Vec::new();
        for node in 0..2usize {
            for core in 0..4usize {
                for thread in 0..2usize {
                    let id = node * 8 + core * 2 + thread;
                    cpus.push(LinuxCpu {
                        id,
                        siblings: vec![node * 8 + core * 2, node * 8 + core * 2 + 1],
                        capacity: None,
                        max_khz: Some(3_000_000),
                        node: Some(node),
                    });
                }
            }
        }
        let t = crate::cpu_topology::from_linux(&cpus);
        let order = t.interleaved_primary_order();
        assert_eq!(&order[..2], &[0, 8]);
        assert_eq!(&order[..4], &[0, 8, 2, 10]);
    }
}
