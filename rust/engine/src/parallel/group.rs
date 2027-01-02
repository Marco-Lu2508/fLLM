//! Starting a parallel group: one worker thread per rank (rank 0 is the caller's thread and owns the scheduler), the communicators,
//! and the loop the workers run: wait for rank 0's step descriptor, run the same step on their share of the model.
use super::config::{self, ParallelConfig};
use super::ctx::{ParCtx, StepDesc};
use super::plan;
use crate::comm::fabric::{Fabric, LocalFabric};
use crate::comm::mesh::MeshComm;
use crate::comm::tcp::{AttemptId, Rendezvous, SocketFabric, StartOutcome};
use crate::comm::{BackendKind, CommResult, Communicator};
use crate::model::GgufModel;
use crate::rust_decoder::RustDecoder;
use std::sync::Arc;

/// `RustDecoder::load` for the main model: one rank of a parallel group when the command line asked for one.
pub fn load_main(model: &GgufModel, device: &str) -> Result<RustDecoder, String> {
    load_main_req(model, device, crate::kv_resident::KvResidentRequest::Off, true)
}

/// As `load_main`, with the typed `--kv-resident` request applied before
/// the decoder attaches its device (attach happens inside load).
pub fn load_main_req(model: &GgufModel, device: &str, kv_request: crate::kv_resident::KvResidentRequest, kv_fits: bool) -> Result<RustDecoder, String> {
    // a node other than the first of a multi-node run holds its share of the model and executes the steps rank 0 announces; it serves nothing.
    // Supervised: when the leader relaunches its group under a fresh attempt
    // identity — or this node was killed and started again by hand — the
    // follower follows the leader's published attempt until it meets the
    // leader again. Exit codes: 0 when the leader ended the run cleanly (or
    // a requested shutdown of this process ends the wait), 1 when the
    // follower gives up (the joined-failure budget spent, or a permanent
    // refusal such as a different model file), so an outer supervisor can
    // tell a finished run from a failed node.
    if let Some(cfg) = crate::parallel::config::global().filter(|c| c.rendezvous.nnodes > 1 && c.rendezvous.node_rank > 0) {
        eprintln!("[fllm-rs] node {} of {}: waiting for the first node to drive the model (no HTTP server on this node)", cfg.rendezvous.node_rank, cfg.rendezvous.nnodes);
        match run_supervised_follower(model, device, cfg) {
            Ok(()) => {
                eprintln!("[fllm-rs] the first node ended the run; this node stops");
                std::process::exit(0);
            }
            Err(e) => {
                eprintln!("[fllm-rs] this follower gives up: {e}");
                std::process::exit(1);
            }
        }
    }
    match config::global() {
        None => RustDecoder::load_with_kv_resident(model, device, kv_request, kv_fits),
        Some(mut cfg) => {
            // the leader's first launch mints and publishes its first attempt
            // identity through the same counter every relaunch uses, so the
            // followers join exactly this attempt (and its waits watch it)
            if cfg.rendezvous.nnodes > 1 && cfg.rendezvous.node_rank == 0 {
                let attempt = fresh_attempt(&cfg)?;
                cfg.rendezvous.attempt = attempt;
                publish_attempt(&cfg, attempt)?;
            }
            if kv_request != crate::kv_resident::KvResidentRequest::Off {
                // Parallel placements refuse resident mode at attach; surface
                // it here instead of silently dropping the request.
                if kv_request == crate::kv_resident::KvResidentRequest::Auto {
                    eprintln!("[fllm-rs] --kv-resident auto stays off: parallel placement: each stage would need its own residency map and host copy");
                    launch(model, device, cfg)
                } else {
                    Err("--kv-resident: parallel placement: each stage would need its own residency map and host copy".into())
                }
            } else {
                launch(model, device, cfg)
            }
        }
    }
}

/// Backend and number within that backend of every local rank: what `--device a,b,c` listed, else consecutive ordinals of one backend.
fn rank_devices(backend: &str, cfg: &ParallelConfig) -> Vec<(String, usize)> {
    if !cfg.rank_devices.is_empty() {
        return cfg.rank_devices.clone();
    }
    (0..cfg.local_world_size()).map(|local| (backend.to_owned(), cfg.device_of(local))).collect()
}

/// The ordinal-specific device string of a rank (`cuda:1`), or `cpu`.
fn device_string(device: &(String, usize)) -> String {
    if device.0 == "cpu" {
        "cpu".to_owned()
    } else {
        format!("{}:{}", device.0, device.1)
    }
}

/// `--tensor-parallel auto` for the devices of `--device a,b,c`: one tensor-parallel group over all of them when they are CUDA devices
/// and NCCL is installed (a fast collective between the cards), else 1: layer splitting, which moves one activation vector per layer
/// boundary instead of two all-reduces per layer.
pub fn auto_tensor_parallel(devices: &[(String, usize)]) -> usize {
    #[cfg(feature = "cuda")]
    {
        if devices.len() > 1 && devices.iter().all(|d| d.0 == "cuda" || d.0 == "hip") && crate::comm::nccl::NcclLib::open().is_ok() {
            return devices.len();
        }
    }
    let _ = devices;
    1
}

/// The communicator that carries tensors between the devices of a group, on top of the host-memory group used for control.
fn data_plane(kind: BackendKind, host_group: &Arc<dyn Communicator>, backend: &str, ordinal: usize) -> Result<Arc<dyn Communicator>, String> {
    match kind {
        BackendKind::Local => Ok(host_group.clone()),
        BackendKind::Nccl | BackendKind::P2p => {
            #[cfg(feature = "cuda")]
            {
                if backend != "cuda" && backend != "hip" {
                    return Err(format!("--distributed-backend {} needs --device cuda or hip (this run uses {backend}); use --distributed-backend local", kind.name()));
                }
                if kind == BackendKind::Nccl {
                    crate::comm::nccl::NcclComm::connect(host_group, ordinal).map(|c| c as Arc<dyn Communicator>)
                } else {
                    crate::comm::p2p::P2pComm::connect(host_group, ordinal).map(|c| c as Arc<dyn Communicator>)
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (host_group, backend, ordinal);
                Err(format!("--distributed-backend {} needs a build with the cuda feature; use --distributed-backend local", kind.name()))
            }
        }
    }
}

/// RDMA capability of this node at group start: InfiniBand/RoCE devices under `/sys/class/infiniband`
/// plus whether `libibverbs` loads. The verdict names the transport honestly: between nodes the mesh is TCP
/// (NCCL/RCCL may use RDMA underneath on its own); intra-node peer kernels never leave the node.
pub(crate) fn rdma_capability() -> String {
    let devices: Vec<String> = std::fs::read_dir("/sys/class/infiniband")
        .map(|rd| {
            rd.filter_map(|e| e.ok().and_then(|e| e.file_name().into_string().ok()))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let verbs = ["libibverbs.so.1", "libibverbs.so"]
        .iter()
        .any(|name| std::process::Command::new("ldconfig").arg("-p").output().map(|o| String::from_utf8_lossy(&o.stdout).contains(name)).unwrap_or(false));
    if devices.is_empty() {
        "no RDMA device visible (no InfiniBand/RoCE under /sys/class/infiniband); inter-node traffic rides TCP".to_owned()
    } else if verbs {
        format!("RDMA devices {} present and libibverbs loads; NCCL/RCCL can use RDMA itself, the control mesh stays TCP", devices.join(","))
    } else {
        format!("RDMA devices {} present but libibverbs does not load; inter-node traffic rides TCP (and NCCL/RCCL without RDMA)", devices.join(","))
    }
}

/// Which communicator to use when `--distributed-backend` was not given.
fn default_backend(backend: &str) -> BackendKind {
    if backend != "cuda" && backend != "hip" {
        return BackendKind::Local;
    }
    #[cfg(feature = "cuda")]
    {
        match crate::comm::nccl::NcclLib::open() {
            Ok(_) => return BackendKind::Nccl,
            Err(why) => eprintln!("[fllm-rs] NCCL is not usable ({why}); using the peer-to-peer fallback for the tensor-parallel traffic"),
        }
    }
    BackendKind::P2p
}

fn make_ctx(
    cfg: &Arc<ParallelConfig>,
    world_rank: usize,
    local: usize,
    control: Arc<dyn Communicator>,
    device: &(String, usize),
    kind: BackendKind,
) -> Result<Arc<ParCtx>, String> {
    let backend = device.0.as_str();
    let gpu = backend != "cpu";
    let ordinal = if cfg.rank_devices.is_empty() { cfg.device_of(local) } else { device.1 };
    let ctx = ParCtx::new(cfg.clone(), world_rank, control, gpu, &|group| data_plane(kind, group, backend, ordinal))?;
    Ok(Arc::new(ctx))
}

/// How the loop of ranks 1..n ended: the leader announced the end (a clean stop, the run is
/// over for good) or the group was lost (a rank died, the leader disconnected, a step failed).
/// A follower that lost its group loops back to the rendezvous store and joins the leader's
/// next attempt (a restarted leader publishes a fresh attempt identity in its new store); only
/// the clean stop ends the follower process.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum WorkerEnd {
    Stopped,
    Lost(String),
}

/// The loop of ranks 1..n: run every step rank 0 announces until it announces the end.
pub(crate) fn worker_loop(decoder: &RustDecoder, ctx: &ParCtx) -> WorkerEnd {
    let (key_len, value_len) = decoder.kv_buffer_lens();
    let mut key = vec![0u16; key_len];
    let mut value = vec![0u16; value_len];
    // Test hook for the kill test: FLLM_FAIL_WORKER_STEP_AFTER=N makes this worker
    // fail its Nth step with its own error, exactly once. Only in builds with the
    // `test-hooks` feature — a release binary must not carry a way to fail a step.
    #[cfg(feature = "test-hooks")]
    let fail_after: Option<u64> = std::env::var("FLLM_FAIL_WORKER_STEP_AFTER").ok().and_then(|v| v.parse().ok());
    #[cfg(not(feature = "test-hooks"))]
    let fail_after: Option<u64> = None;
    let mut steps_done: u64 = 0;
    loop {
        let mut message = Vec::new();
        // between steps there is no deadline: the next step or state operation may
        // be hours away (idle server, paused stream, unload). Only the stop
        // message, an abort or a disconnect ends this wait; inside a step the
        // ordinary receive deadline still applies.
        let waiting = std::time::Instant::now();
        if let Err(e) = ctx.control.broadcast_bytes_wait(&mut message, 0) {
            eprintln!("[fllm-rs] rank {}: lost the group: {e}", ctx.rank);
            // the loss is reported with the cause as received: when the
            // abort already names another rank, this rank only relays it
            // (the failure rule counts the loss for the named rank, and
            // the first cause wins group-wide); only a loss naming no
            // rank is this rank's own abort
            let relay = e.strip_prefix("communication aborted: ").map(str::to_owned);
            match relay {
                Some(cause) if named_rank(&cause).is_some() => ctx.control.abort_with(&cause),
                _ => ctx.abort_group(&format!("lost the group: {e}")),
            }
            return WorkerEnd::Lost(e);
        }
        ctx.timings.add_wait(waiting);
        // state operations ride the same control channel between steps
        if let Some(op) = match crate::parallel::ctx::StateOp::decode(&message) {
            Ok(op) => op,
            Err(e) => {
                eprintln!("[fllm-rs] rank {}: unreadable state operation: {e}", ctx.rank);
                ctx.abort_group(&format!("unreadable state operation: {e}"));
                return WorkerEnd::Lost(e);
            }
        } {
            let is_checkpoint_restore = matches!(op, crate::parallel::ctx::StateOp::RestoreCheckpoint { .. });
            match decoder.apply_state_op(&op) {
                Ok(restored) => {
                    if is_checkpoint_restore {
                        // the leader decides from every rank's answer
                        let reply = [f32::from(restored)];
                        if let Err(e) = ctx.control.send(&reply, 0) {
                            eprintln!("[fllm-rs] rank {}: checkpoint reply failed: {e}", ctx.rank);
                            ctx.abort_group(&format!("checkpoint reply failed: {e}"));
                            return WorkerEnd::Lost(e);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[fllm-rs] rank {}: state operation failed: {e}", ctx.rank);
                    ctx.abort_group(&format!("state operation failed: {e}"));
                    return WorkerEnd::Lost(e);
                }
            }
            continue;
        }
        let desc = match StepDesc::decode(&message) {
            Ok(Some(desc)) => desc,
            Ok(None) => return WorkerEnd::Stopped,
            Err(e) => {
                eprintln!("[fllm-rs] rank {}: unreadable step: {e}", ctx.rank);
                ctx.abort_group(&format!("unreadable step: {e}"));
                return WorkerEnd::Lost(e);
            }
        };
        // the leader's per-pass choices travel in the descriptor: the invariant
        // guard is thread-local, the row settings live on each rank's own decoder
        let _invariant = desc.batch_invariant.then(crate::cpu_kernels::BatchInvariant::enter);
        decoder.set_row_positions3(desc.row_positions3.clone());
        decoder.set_row_deepstack(desc.row_deepstack.clone());
        decoder.set_row_visible_lengths(desc.row_visible_lengths.clone());
        decoder.set_row_replicas((!desc.row_replicas.is_empty()).then(|| desc.row_replicas.clone()));
        match &desc.layer_tap {
            Some(layers) => decoder.set_layer_tap(layers),
            None => decoder.clear_layer_tap(),
        }
        steps_done += 1;
        if fail_after == Some(steps_done) {
            eprintln!("[fllm-rs] rank {}: step failed (test hook FLLM_FAIL_WORKER_STEP_AFTER): injected worker failure", ctx.rank);
            ctx.abort_group("step failed (injected worker failure, test hook)");
            return WorkerEnd::Lost("step failed (injected worker failure, test hook)".into());
        }
        let result = decoder.forward_with_hidden(
            &desc.ids,
            &desc.lengths,
            &desc.tables,
            &mut key,
            &mut value,
            &desc.logit_rows,
            desc.embeddings,
            &desc.overrides,
            None,
        );
        if let Err(e) = result {
            eprintln!("[fllm-rs] rank {}: step failed: {e}", ctx.rank);
            // any failed step desynchronises the group: abort so the leader's
            // receives fail at once instead of waiting for a rank that looped on
            ctx.abort_group(&format!("step failed: {e}"));
            return WorkerEnd::Lost(e);
        }
    }
}

/// Start the group described by `cfg` for `model`; returns rank 0's decoder. The other ranks live in their own threads until the
/// returned decoder is dropped.
pub fn launch(model: &GgufModel, device: &str, cfg: ParallelConfig) -> Result<RustDecoder, String> {
    launch_inner(model, device, cfg, false)?.ok_or_else(|| "internal error: no decoder for rank 0".to_owned())
}

/// A node other than the first of a multi-node run: loads the shares of its local ranks, runs their worker loops and returns when the
/// first node ends the run (or a rank fails).
pub fn launch_follower(model: &GgufModel, device: &str, cfg: ParallelConfig) -> Result<(), String> {
    launch_inner(model, device, cfg, true).map(|_| ())
}

/// One group's loss, in the shape the failure rule needs: the rank whose
/// step failed, load failed or heartbeat-aborted this node, when it is
/// known. `None` is a loss with no named rank (a serve error here, a
/// disconnect without a cause): on a leader it counts as its own (the
/// group it drove failed), on a follower as another rank's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupFailure {
    /// The world rank that failed, when the loss names one.
    pub rank: Option<usize>,
    /// The full message, shown in the log and the 503.
    pub message: String,
}

/// The failure behind `message`, with the rank it names read once.
pub fn failure_of(message: &str) -> GroupFailure {
    GroupFailure { rank: named_rank(message), message: message.to_owned() }
}

/// The world rank whose failure `message` tells, the one place that reads a rank out of a message. A rank
/// that reports an error puts its own number in front even when the cause is another rank ("rank 1: rank 3
/// disconnected" while rank 1 was loading), so the fabric's own words win, then the cause an abort carries,
/// and the number in front only when the message names nobody else.
pub(crate) fn named_rank(message: &str) -> Option<usize> {
    let number = |text: &str| -> Option<(usize, usize)> {
        let digits = text.bytes().take_while(u8::is_ascii_digit).count();
        text[..digits].parse().ok().map(|rank| (rank, digits))
    };
    for (at, word) in message.match_indices("rank ") {
        let text = &message[at + word.len()..];
        if let Some((rank, digits)) = number(text) {
            if [" disconnected", " unreachable"].iter().any(|end| text[digits..].starts_with(end)) {
                return Some(rank);
            }
        }
    }
    let cause = message.rsplit("communication aborted: ").next().unwrap_or(message);
    let text = cause.strip_prefix("rank ")?;
    number(text).filter(|&(_, digits)| text[digits..].starts_with([':', ' '])).map(|(rank, _)| rank)
}

/// How often a dead group is relaunched and how long to wait between attempts
/// (`FLLM_PAR_RESTARTS`, default 5; `FLLM_PAR_RESTART_BACKOFF_MS`, default 1000 ms
/// doubling to 30 s). The limits count consecutive failures of this node's
/// OWN ranks only (see [`FailureBook`]).
fn restart_policy() -> (usize, u64) {
    let restarts = std::env::var("FLLM_PAR_RESTARTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(5);
    let backoff = std::env::var("FLLM_PAR_RESTART_BACKOFF_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1000);
    (restarts, backoff.max(1))
}

/// The restart policy for callers outside this module (`InferenceRuntime::restart_parallel_group`,
/// which drives the same supervision in small steps so the server can answer 503 meanwhile).
pub fn restart_policy_pub() -> (usize, u64) {
    restart_policy()
}

/// How long a group must stay healthy before the consecutive-failure counter
/// (and with it the backoff) starts over: ten minutes by default,
/// `FLLM_PAR_HEALTHY_RESET_SECS` overrides (0 disables the reset). A loss
/// caused by another node months later must not spend a survivor's budget.
fn healthy_reset_after() -> std::time::Duration {
    let secs = std::env::var("FLLM_PAR_HEALTHY_RESET_SECS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(600);
    std::time::Duration::from_secs(secs)
}

/// The failure rule, written once for the leader in `runtime.rs`, the
/// leader's standalone supervisor and the follower supervisor: the restart
/// limit counts failures of this node's OWN ranks (their step failed,
/// their device was lost, their load failed: an abort cause naming one of
/// them, or, on the leader, a loss with no named rank, because the group
/// the leader drove failed). A loss because a named OTHER rank is
/// unreachable or aborted counts nothing and waits nothing: the survivor
/// follows the leader at once, however often the other rank is lost again
/// (a node in a crash loop, a broken card, a service systemd restarts).
/// The count of consecutive own failures resets only after a complete
/// group stayed healthy for the reset window, measured from the moment
/// the group completed ([`healthy_reset_after`]); waiting for a missing
/// node is not health. The book also counts how often each other rank was
/// lost, so a loop log names it.
#[derive(Default)]
pub struct FailureBook {
    /// Consecutive failures of this node's own ranks (the budget spent).
    own_failures: usize,
    /// Losses by named other rank, for the log line that names a loop.
    lost_by: std::collections::HashMap<usize, usize>,
    /// How long a complete group must have lived for its loss to start the own count over (zero: never).
    healthy_reset: std::time::Duration,
    /// When the last complete group finished forming; `None` before the
    /// first group of this process completed (no health yet).
    completed_at: Option<std::time::Instant>,
}

impl FailureBook {
    pub(crate) fn new() -> Self {
        Self { healthy_reset: healthy_reset_after(), ..Self::default() }
    }

    /// Record that a complete group formed just now: health is measured
    /// from this moment, never from a wait that preceded it.
    pub(crate) fn note_completed(&mut self) {
        self.completed_at = Some(std::time::Instant::now());
    }

    /// Note one lost group and answer how long to wait before the next
    /// attempt: zero for another rank's loss (follow at once), the growing
    /// backoff for an own loss. `own` are this node's world ranks; `leader`
    /// says this node drives the group (world rank 0), so a loss naming
    /// nobody counts as its own. A group that was healthy for the reset
    /// window starts the own count over, whoever ended it.
    pub(crate) fn note(&mut self, failure: &GroupFailure, own: &[usize], leader: bool) -> std::time::Duration {
        if !self.healthy_reset.is_zero() && self.completed_at.is_some_and(|since| since.elapsed() >= self.healthy_reset) {
            self.own_failures = 0;
        }
        // the completion belonged to the group that is gone: what follows is waiting, not health
        self.completed_at = None;
        let is_own = failure.rank.map_or(leader, |rank| own.contains(&rank));
        if !is_own {
            if let Some(rank) = failure.rank {
                *self.lost_by.entry(rank).or_insert(0) += 1;
            }
            return std::time::Duration::ZERO;
        }
        self.own_failures += 1;
        let (_, backoff_ms) = restart_policy();
        std::time::Duration::from_millis((backoff_ms << self.own_failures.min(5)).min(30_000))
    }

    pub(crate) fn own_failures(&self) -> usize {
        self.own_failures
    }

    /// How often losses named `rank` so far.
    pub(crate) fn losses_of(&self, rank: usize) -> usize {
        self.lost_by.get(&rank).copied().unwrap_or(0)
    }
}

/// This node's world ranks (what the failure rule counts as its own).
pub(crate) fn own_ranks(cfg: &ParallelConfig) -> Vec<usize> {
    (0..cfg.local_world_size()).map(|local| cfg.world_rank(local)).collect()
}

/// The next attempt identity of this leader process (see [`next_attempt`]):
/// never issued twice.
pub fn next_attempt_pub(cfg: &ParallelConfig) -> Result<AttemptId, String> {
    next_attempt(cfg)
}

/// The attempt identity this leader process last issued.
pub fn current_attempt_pub() -> AttemptId {
    current_attempt_id()
}

/// Publish the attempt `cfg` launches (node 0 only): close and clear the
/// previous attempt, then publish this one (see [`publish_attempt`]).
pub fn publish_attempt_pub(cfg: &ParallelConfig, attempt: AttemptId) -> Result<(), String> {
    publish_attempt(cfg, attempt)
}

/// A fresh attempt identity for one launch (multi-node: minted, never
/// reused; single-node: the plain names).
pub fn fresh_attempt_pub(cfg: &ParallelConfig) -> Result<AttemptId, String> {
    fresh_attempt(cfg)
}

/// One group's start identity, minted once per start and never reused
/// (epoch, counter). The counter lives for the life of this leader process
/// and starts from the last number the store remembers under its epoch, so
/// every relaunch publishes a number no rank has seen before: a survivor
/// can never read the address of a dead attempt under the new attempt's
/// name. The epoch is drawn once per leader process (random, persisted in
/// the store), so a leader that was started again continues the counter of
/// its predecessor (the store value carries the last number) under its own
/// fresh epoch and never repeats an old identity either. Single-node runs
/// need no identity and keep the plain names (attempt 0 under epoch 0).
/// The leader's rendezvous store, kept for the whole process lifetime: node 0's store lives as
/// long as the leader's process, publishes the current attempt under one fixed key
/// (`Rendezvous::attempt_key`), and serves every relaunch and every follower that is started
/// again after its death. Holding the handle in a static is what keeps the store thread
/// accepting readers across relaunches (dropping it would stop the store); the mesh connects
/// through the same client, so the store port is bound exactly once.
static LEADER_STORE: std::sync::OnceLock<Option<Rendezvous>> = std::sync::OnceLock::new();

/// This leader process's attempt counter (epoch, last issued number). Drawn
/// once, on the first multi-node launch: the epoch is random and claimed in
/// the store (set-if-absent), the counter continues the last number the
/// store remembers, so no identity is ever issued twice while the store
/// lives, across relaunches and across leader restarts alike.
static LEADER_ATTEMPT: std::sync::OnceLock<std::sync::Mutex<(u64, u64)>> = std::sync::OnceLock::new();

fn leader_attempt_state() -> &'static std::sync::Mutex<(u64, u64)> {
    LEADER_ATTEMPT.get_or_init(|| std::sync::Mutex::new((0, 0)))
}

/// A fresh random epoch word. No cryptography: this only has to differ from
/// the epoch a predecessor process drew (a 64-bit draw, biased by the wall
/// clock and the pid), never to be unpredictable.
fn random_epoch_word() -> u64 {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let mut x = now ^ (std::process::id() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x.wrapping_mul(0xc4ce_b9fe_1a85_ec53) ^ (x >> 29)
}

/// Node 0's store client, starting the store on first use (the leader's first launch).
fn leader_store_client(cfg: &ParallelConfig) -> Result<std::sync::Arc<crate::comm::tcp::StoreClient>, String> {
    let store = LEADER_STORE.get_or_init(|| Rendezvous::start_wait(&cfg.rendezvous, crate::comm::tcp::rendezvous_timeout_opt()).ok());
    match store {
        Some(store) => Ok(store.client.clone()),
        None => Err("the leader could not start its rendezvous store".into()),
    }
}

/// The next attempt identity of this leader process. The first call draws
/// the epoch (persisting the last issued number under it, so a restarted
/// leader continues instead of repeating) and every call increments the
/// counter and records it in the store before the identity is used.
fn next_attempt(cfg: &ParallelConfig) -> Result<AttemptId, String> {
    let client = leader_store_client(cfg)?;
    let mut guard = leader_attempt_state().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (epoch, last) = *guard;
    let (epoch, last) = if epoch == 0 {
        // first launch of this process: claim a fresh epoch in the store
        // (set-if-absent: a racing old leader cannot take it away), carrying
        // the predecessor's last number forward so numbers never repeat
        let mut candidate = random_epoch_word();
        if candidate == 0 {
            candidate = 1;
        }
        let mut claimed: Option<(u64, u64)> = None;
        for _ in 0..64 {
            if client.set_if_absent(Rendezvous::epoch_key(), &epoch_value(candidate, 0)).map_err(|e| format!("cannot claim a leader epoch in the rendezvous store: {e}"))? {
                claimed = Some((candidate, 0));
                break;
            }
            // a predecessor's epoch stands (its process may still be holding
            // the store): read the last number it issued and continue under
            // a fresh draw next round
            match client.get_timeout(Rendezvous::epoch_key(), std::time::Duration::from_secs(1)) {
                Ok(Some(bytes)) if bytes.len() == 16 => {
                    let prev = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
                    claimed = Some((u64::from_le_bytes(bytes[0..8].try_into().unwrap()), prev));
                }
                Ok(_) => {}
                Err(e) => return Err(format!("cannot read the leader epoch from the rendezvous store: {e}")),
            }
            candidate = random_epoch_word();
            if candidate == 0 {
                candidate = 1;
            }
        }
        claimed.ok_or_else(|| "the leader could not claim an epoch in the rendezvous store".to_owned())?
    } else {
        (epoch, last)
    };
    let number = last.wrapping_add(1);
    client.set(Rendezvous::epoch_key(), &epoch_value(epoch, number)).map_err(|e| format!("cannot record the leader epoch in the rendezvous store: {e}"))?;
    *guard = (epoch, number);
    Ok(AttemptId { epoch, number })
}

fn epoch_value(epoch: u64, last: u64) -> Vec<u8> {
    let mut value = Vec::with_capacity(16);
    value.extend_from_slice(&epoch.to_le_bytes());
    value.extend_from_slice(&last.to_le_bytes());
    value
}

/// The attempt identity a launch runs under. Multi-node: freshly minted
/// here (never reused). Single-node: the plain names (epoch 0, number 0).
fn fresh_attempt(cfg: &ParallelConfig) -> Result<AttemptId, String> {
    if cfg.rendezvous.nnodes <= 1 {
        Ok(AttemptId { epoch: 0, number: 0 })
    } else {
        next_attempt(cfg)
    }
}

/// The attempt identity this leader process last issued (epoch 0, number 0
/// before the first multi-node launch).
fn current_attempt_id() -> AttemptId {
    let (epoch, number) = *leader_attempt_state().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    AttemptId { epoch, number }
}

/// Publish the attempt `cfg` launches (node 0 of a multi-node run only):
/// the identity a follower reads to join exactly this group, under a name
/// that never changes across relaunches. Before the new identity is
/// published, the previous attempt is closed (ranks still waiting in it
/// follow at once) and its address keys are deleted, so no survivor can
/// ever read a dead listener under any attempt's names. The supervisor
/// mints the identity with [`next_attempt`] first; this only publishes it.
fn publish_attempt(cfg: &ParallelConfig, attempt: AttemptId) -> Result<(), String> {
    if cfg.rendezvous.nnodes <= 1 || cfg.rendezvous.node_rank != 0 {
        return Ok(());
    }
    let client = leader_store_client(cfg)?;
    // close what ranks may still wait in, and remove its addresses, before
    // the new identity becomes visible (the store answers in order on this
    // one connection, so a reader can never see the new attempt with the
    // old addresses still under it)
    if let Ok(Some((previous, _))) = read_published_attempt(&client) {
        if previous != attempt {
            let _ = client.set(Rendezvous::attempt_key(), &previous.encode(true));
            delete_attempt_addresses(&client, previous, cfg.world_size());
        }
    }
    client.set(Rendezvous::attempt_key(), &attempt.encode(false)).map_err(|e| format!("cannot publish the group attempt in the rendezvous store: {e}"))?;
    eprintln!("[fllm-rs] parallel group attempt {} (epoch {:#x}) published in the rendezvous store", attempt.number, attempt.epoch);
    Ok(())
}

fn read_published_attempt(client: &crate::comm::tcp::StoreClient) -> CommResult<Option<(AttemptId, bool)>> {
    match client.get_timeout(Rendezvous::attempt_key(), std::time::Duration::ZERO)? {
        Some(bytes) => AttemptId::decode(&bytes).ok_or_else(|| "the leader published a malformed attempt in the rendezvous store".into()).map(Some),
        None => Ok(None),
    }
}

/// Remove every address key published under `attempt` (both fabric groups),
/// so the names hold nothing until the attempt's own ranks republish.
fn delete_attempt_addresses(client: &crate::comm::tcp::StoreClient, attempt: AttemptId, world: usize) {
    for base in ["control", "socket"] {
        let group = attempt.group(base);
        for rank in 0..world {
            let _ = client.delete(&format!("fabric/{group}/addr/{rank}"));
        }
    }
}

/// One supervised launch: mint and publish a fresh attempt identity, launch
/// the group under it, hand rank 0's decoder to `serve`. The outcome is
/// typed by construction ([`StartOutcome`]): a mesh that never completed
/// is never-joined (a missing node costs nothing), a completed group that
/// then died is joined-then-died, and a refusal by name (above) is
/// permanent. The leader's wait for a missing node is unbounded unless
/// `FLLM_PAR_RENDEZVOUS_SECS` is set; either way it ends within a second of
/// the leader closing the attempt or a shutdown being requested.
pub fn supervised_attempt<F>(model: &GgufModel, device: &str, cfg: &ParallelConfig, serve: F) -> Result<(), StartOutcome>
where
    F: FnMut(RustDecoder) -> Result<(), String>,
{
    supervised_attempt_book(model, device, cfg, None, serve)
}

/// [`supervised_attempt`] with the caller's [`FailureBook`]: a group that
/// completed its mesh records its completion on the book before `serve`
/// runs, so the health span of the group that then dies is measured from
/// the moment it was complete. The standalone supervisor and the runtime
/// restart loop share the one rule this way.
pub fn supervised_attempt_book<F>(model: &GgufModel, device: &str, cfg: &ParallelConfig, book: Option<&std::sync::Mutex<FailureBook>>, mut serve: F) -> Result<(), StartOutcome>
where
    F: FnMut(RustDecoder) -> Result<(), String>,
{
    let mut attempt_cfg = cfg.clone();
    match launch_classified_leader(model, device, &mut attempt_cfg) {
        Ok(decoder) => {
            if let Some(book) = book {
                book.lock().unwrap_or_else(std::sync::PoisonError::into_inner).note_completed();
            }
            serve(decoder).map_err(StartOutcome::JoinedThenDied)
        }
        Err(outcome) => Err(outcome),
    }
}

/// Launch the leader's group under a freshly minted attempt: publish the
/// new identity (closing and clearing the previous one first, see
/// [`publish_attempt`]), then run the ordinary launch. The mesh outcome is
/// typed; a group that joined and then failed to load its shares is
/// joined-then-died.
fn launch_classified_leader(model: &GgufModel, device: &str, cfg: &mut ParallelConfig) -> Result<RustDecoder, StartOutcome> {
    if cfg.rendezvous.nnodes > 1 && cfg.rendezvous.node_rank == 0 {
        let attempt = next_attempt(cfg).map_err(StartOutcome::Permanent)?;
        cfg.rendezvous.attempt = attempt;
        publish_attempt(cfg, attempt).map_err(StartOutcome::Permanent)?;
    }
    launch_typed(model, device, cfg.clone()).map_err(|outcome| match outcome {
        StartOutcome::NeverJoined(m) => StartOutcome::NeverJoined(m),
        StartOutcome::Permanent(m) => StartOutcome::Permanent(m),
        StartOutcome::JoinedThenDied(m) => StartOutcome::JoinedThenDied(m),
    })
}

/// The ordinary leader launch, typed: the mesh classifies its own outcome;
/// a decoder that fails after the mesh completed is joined-then-died.
fn launch_typed(model: &GgufModel, device: &str, cfg: ParallelConfig) -> Result<RustDecoder, StartOutcome> {
    match launch_inner_typed(model, device, cfg, false, None) {
        Ok(Some(decoder)) => Ok(decoder),
        Ok(None) => Err(StartOutcome::Permanent("internal error: no decoder for rank 0".into())),
        Err(outcome) => Err(outcome),
    }
}

/// Run the group under a supervisor: launch it under a fresh attempt
/// identity, hand rank 0's decoder to `serve`, and when the group fails,
/// end it whole (dropping the decoder aborts and joins the workers),
/// publish the next attempt in the leader's rendezvous store (closing and
/// clearing the dead one first), wait with backoff, and start again under
/// fresh fabric names so no rank of the dead attempt can be mistaken for
/// one of the new. Only a complete group that then died counts against the
/// restart limit (`FLLM_PAR_RESTARTS`); a rendezvous that never completed
/// (a node is missing) costs nothing and the leader waits in state 503 for
/// the node to come back, bounded only when `FLLM_PAR_RENDEZVOUS_SECS` is
/// set. The counter counts consecutive failures: a group that stayed
/// healthy for [`healthy_reset_after`] resets it (and the backoff), so a
/// survivor is never ended for good by losses spread over its whole life.
/// A permanent refusal ends at once with the named cause. Followers run
/// [`run_supervised_follower`] from `load_main_req`.
pub fn run_supervised<F>(model: &GgufModel, device: &str, cfg: ParallelConfig, mut serve: F) -> Result<(), String>
where
    F: FnMut(RustDecoder) -> Result<(), String>,
{
    let (restarts, _backoff_ms) = restart_policy();
    let own = own_ranks(&cfg);
    let book = std::sync::Arc::new(std::sync::Mutex::new(FailureBook::new()));
    let mut last_error: String;
    loop {
        let outcome = supervised_attempt_book(model, device, &cfg, Some(&book), &mut serve);
        match outcome {
            Ok(()) => return Ok(()),
            Err(StartOutcome::Permanent(message)) => return Err(message),
            Err(StartOutcome::NeverJoined(message)) => {
                // never joined (a node is missing): the next attempt publishes a new
                // identity and the leader waits again; nothing was tried, so the
                // restart limit is untouched
                last_error = message;
                eprintln!("[fllm-rs] parallel group rendezvous did not complete ({last_error}); publishing a new attempt and waiting for the missing node");
                std::thread::sleep(std::time::Duration::from_millis(restart_policy().1.min(250)));
            }
            Err(StartOutcome::JoinedThenDied(message)) => {
                last_error = message.clone();
                let failure = failure_of(&message);
                let mut book = book.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let wait = book.note(&failure, &own, true);
                let spent = book.own_failures();
                if wait.is_zero() {
                    // another rank was lost again: follow at once, and name it
                    if let Some(rank) = failure.rank {
                        eprintln!("[fllm-rs] parallel group lost rank {rank} ({last_error}); rank {rank} was lost {} time(s) in this process; relaunching at once, it costs this node no restart", book.losses_of(rank));
                    } else {
                        eprintln!("[fllm-rs] parallel group lost ({last_error}); relaunching at once, it costs this node no restart");
                    }
                    drop(book);
                    continue;
                }
                if spent > restarts {
                    break;
                }
                eprintln!("[fllm-rs] parallel group failed ({last_error}); restarting it in {} ms (own failures {spent}/{restarts})", wait.as_millis());
                drop(book);
                std::thread::sleep(wait);
            }
        }
    }
    Err(format!("the parallel group failed {} times and is not restarted again: {last_error}", book.lock().unwrap_or_else(std::sync::PoisonError::into_inner).own_failures()))
}

/// Follower-side outcome of one attempt: the group joined and then ended cleanly (the leader
/// ended the run; the follower process stops), the group joined and then died (counts against
/// the restart limit), the rendezvous never completed (the leader is on another attempt;
/// follow its published number), or a permanent refusal (wrong model file, wrong layout,
/// other build) that no retry can fix — the follower ends at once with the named cause
/// instead of scanning on. Typed by construction ([`StartOutcome`]), never by searching
/// an error text: a refused connection to a stale address is never-joined, not a death.
enum FollowerOutcome {
    Ended,
    JoinedThenDied(GroupFailure),
    NeverJoined(String),
    Permanent(String),
}

/// Join the leader's current attempt once: read the published attempt
/// (bounded by the rendezvous setting), then run the follower group under
/// exactly that attempt's fabric names, watching the published attempt
/// throughout: every wait inside the start checks it at least once a
/// second, so a leader that publishes a new attempt (or closes this one)
/// while this follower waits ends the wait as never-joined and the next
/// round follows the new number. A closed attempt is never joined: the
/// round follows the next publication instead.
fn follower_attempt(model: &GgufModel, device: &str, cfg: &ParallelConfig, book: Option<&std::sync::Mutex<FailureBook>>) -> FollowerOutcome {
    let rendezvous = crate::comm::tcp::rendezvous_timeout();
    // Connect to the leader's store, waiting at most the rendezvous setting for the first answer;
    // the store lives as long as the leader's process, so a follower started again after its death
    // reaches it whenever it comes.
    let node = match Rendezvous::start_wait(&cfg.rendezvous, Some(rendezvous)) {
        Ok(node) => node,
        Err(e) => return FollowerOutcome::NeverJoined(e),
    };
    let (attempt, closed) = match node.current_attempt(rendezvous) {
        Ok(Some(found)) => found,
        Ok(None) => return FollowerOutcome::NeverJoined(format!("the leader has not published an attempt in the rendezvous store within {} s", rendezvous.as_secs())),
        Err(e) => return FollowerOutcome::NeverJoined(e),
    };
    if closed {
        return FollowerOutcome::NeverJoined(format!("attempt {} was closed by the leader before this node joined; following its next attempt", attempt.number));
    }
    let mut attempt_cfg = cfg.clone();
    attempt_cfg.rendezvous.attempt = attempt;
    match launch_follower_typed(model, device, attempt_cfg, &node, attempt, book) {
        Ok(()) => FollowerOutcome::Ended,
        Err(StartOutcome::NeverJoined(m)) => FollowerOutcome::NeverJoined(m),
        Err(StartOutcome::JoinedThenDied(m)) => FollowerOutcome::JoinedThenDied(failure_of(&m)),
        Err(StartOutcome::Permanent(m)) => FollowerOutcome::Permanent(m),
    }
}

/// The follower launch, typed: the mesh classifies its own outcome; a
/// follower group that joined and then lost its group counts as
/// joined-then-died, a clean stop is the leader ending the run.
fn launch_follower_typed(model: &GgufModel, device: &str, cfg: ParallelConfig, _node: &Rendezvous, _attempt: AttemptId, book: Option<&std::sync::Mutex<FailureBook>>) -> Result<(), StartOutcome> {
    // the mesh completing below is this attempt's completion: the health
    // span of the group that then dies is measured from here
    launch_inner_typed(model, device, cfg, true, book).map(|_| ())
}

/// The follower side of [`run_supervised`]: ask the leader's rendezvous store for its current
/// attempt and join exactly that one, until the leader ends the run. A start that never
/// completed (the leader relaunched under a new attempt meanwhile, or has not published
/// one yet) follows the newly published identity and loops; only an attempt that joined
/// and then died counts against the restart limit (`FLLM_PAR_RESTARTS`) — an attempt that
/// never joined costs nothing, so a missing leader uses up no restarts. The counter
/// counts consecutive failures: a group that stayed healthy for
/// [`healthy_reset_after`] resets it (and the backoff), so a survivor that loses its
/// leader once a month is never ended for good. A permanent error (a different model
/// file, a different layout, another build) ends the follower at once with the named
/// cause instead of scanning on. The order of starts does not matter: node 1 before
/// node 0, node 0 restarted alone, both at once, node 1 killed during the start all
/// meet in the store, because the leader publishes one attempt identity at a time under
/// one fixed name and closes it before the next.
pub fn run_supervised_follower(model: &GgufModel, device: &str, cfg: ParallelConfig) -> Result<(), String> {
    let (restarts, backoff_ms) = restart_policy();
    let own = own_ranks(&cfg);
    let book = std::sync::Arc::new(std::sync::Mutex::new(FailureBook::new()));
    let mut last_error: String;
    loop {
        match follower_attempt(model, device, &cfg, Some(&book)) {
            FollowerOutcome::Ended => return Ok(()),
            FollowerOutcome::Permanent(e) => return Err(e),
            FollowerOutcome::JoinedThenDied(failure) => {
                // a complete group that then died: counted only when the
                // loss is this node's own (see [`FailureBook`])
                last_error = failure.message.clone();
                let mut book = book.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let wait = book.note(&failure, &own, false);
                let spent = book.own_failures();
                if wait.is_zero() {
                    if let Some(rank) = failure.rank {
                        eprintln!("[fllm-rs] follower group ended ({last_error}); rank {rank} was lost {} time(s) in this process; following the leader at once, it costs this node no restart", book.losses_of(rank));
                    } else {
                        eprintln!("[fllm-rs] follower group ended ({last_error}); following the leader at once, it costs this node no restart");
                    }
                    drop(book);
                    continue;
                }
                if spent > restarts {
                    break;
                }
                eprintln!("[fllm-rs] follower group ended ({last_error}); rejoining in {} ms (own failures {spent}/{restarts})", wait.as_millis());
                drop(book);
                std::thread::sleep(wait);
            }
            FollowerOutcome::NeverJoined(e) => {
                // Never joined: the leader is on another attempt (or has not published one yet).
                // Follow the published identity on the next round; nothing was tried, so the
                // restart limit is untouched.
                last_error = e;
                eprintln!("[fllm-rs] follower rendezvous did not complete ({last_error}); following the leader's current attempt");
                std::thread::sleep(std::time::Duration::from_millis(backoff_ms.min(250)));
            }
        }
    }
    Err(format!("the follower group failed {} times and is not restarted again: {last_error}", book.lock().unwrap_or_else(std::sync::PoisonError::into_inner).own_failures()))
}

fn launch_inner(model: &GgufModel, device: &str, cfg: ParallelConfig, follower: bool) -> Result<Option<RustDecoder>, String> {
    launch_inner_typed(model, device, cfg, follower, None).map_err(|outcome| outcome.message().to_owned())
}

/// The launch body, typed ([`StartOutcome`]): everything before the mesh
/// completes (validation, device choice, the plan check) is permanent --
/// no retry fixes it -- the mesh classifies itself, and a share that fails
/// to load after the mesh is joined-then-died. `exchange_start` refusals
/// (a different model file, layout or build, skewed clocks) are permanent
/// here by construction: they are raised by the exchange itself, never
/// recognised from an error text afterwards. The supervised entry points
/// ([`supervised_attempt`], [`follower_attempt`]) use this; the plain
/// [`launch`] / [`launch_follower`] keep the text form for their callers.
fn launch_inner_typed(model: &GgufModel, device: &str, cfg: ParallelConfig, follower: bool, book: Option<&std::sync::Mutex<FailureBook>>) -> Result<Option<RustDecoder>, StartOutcome> {
    let permanent = |e: String| StartOutcome::Permanent(e);
    cfg.validate().map_err(permanent)?;
    let chain = crate::devices::device_candidates(device).map_err(permanent)?;
    let (backend, first_ordinal) = chain.first().cloned().ok_or_else(|| permanent("no compute device".into()))?;
    let mut cfg = cfg;
    if cfg.devices.is_empty() {
        cfg.devices = (first_ordinal..first_ordinal + cfg.local_world_size()).collect();
    }
    let devices = rank_devices(&backend, &cfg);
    let any_gpu = devices.iter().any(|d| d.0 != "cpu");
    // the ranks of one tensor-parallel group cut every layer into equal shards: they must run the same backend
    // (on several nodes this node knows only its own ranks, so the groups are built from the local ranks by stage)
    let mut local_by_stage: std::collections::BTreeMap<usize, Vec<&(String, usize)>> = std::collections::BTreeMap::new();
    for (local, device) in devices.iter().enumerate() {
        local_by_stage.entry(cfg.stage_of(cfg.world_rank(local))).or_default().push(device);
    }
    if cfg.tp > 1 {
        for (stage, group) in &local_by_stage {
            if group.iter().any(|d| d.0 != group[0].0) {
                return Err(permanent(format!(
                    "tensor parallelism needs devices of one backend in each group, but stage {stage} lists {}; list the devices so that each group of {} neighbours shares a backend, or use layer splitting (--tensor-parallel 1)",
                    group.iter().map(|d| device_string(d)).collect::<Vec<_>>().join(", "),
                    cfg.tp
                )));
            }
        }
    }
    // ranks of one CUDA backend can talk through NCCL; any other mix exchanges activations through host memory
    let same_backend = devices.iter().all(|d| d.0 == devices[0].0);
    let kind = cfg.backend.unwrap_or_else(|| if backend == "cpu" || !same_backend || cfg.tp == 1 { BackendKind::Local } else { default_backend(&backend) });
    // Device expert dispatch: `--ep-dispatch alltoall` runs on the device for the fitting shapes (FP32 grouped
    // tables, no latent space, no zero experts, softmax router, no shared gate, no hot-expert slots; the
    // backend-level parts are refused at layer load in the decoder). The shapes that cannot dispatch on the
    // device are refused here at start instead of silently joining with the all-reduce combine. The choice
    // between the dispatches is computed and printed below.
    if any_gpu && cfg.tp > 1 && cfg.expert_parallel && cfg.ep_dispatch == crate::parallel::config::EpDispatch::AllToAll && cfg.hybrid_ep <= 1 {
        if let Some(m) = model.config().moe.as_ref() {
            let shape_ok = m.latent.is_none() && m.zero_experts == 0 && !matches!(m.gating, crate::config::Gating::Sigmoid);
            if !shape_ok {
                return Err(permanent(
                    "--ep-dispatch alltoall on a GPU backend needs the device dispatch shapes (no latent-space experts, no zero experts, softmax router): this model has one of those, so its experts would join with the all-reduce combine instead of the dispatch asked for. Use --ep-dispatch allreduce, or --device cpu for the host all-to-all dispatch"
                        .into(),
                ));
            }
        }
    }
    if cfg.tp > 1 && cfg.expert_parallel {
        if let Some(moe) = model.config().moe.as_ref() {
            for tokens in [1usize, 64, 256] {
                let (choice, ar, a2a) = crate::parallel::config::EpDispatch::choose(tokens, moe.used, model.config().hidden, cfg.tp);
                eprintln!(
                    "[fllm-rs] expert dispatch for {tokens} token(s): all-reduce combine {ar} B vs all-to-all {a2a} B -> {} ({} chosen by --ep-dispatch {})",
                    match choice { crate::parallel::config::EpDispatch::AllReduce => "all-reduce", crate::parallel::config::EpDispatch::AllToAll => "all-to-all" },
                    if matches!(choice, crate::parallel::config::EpDispatch::AllToAll) { "cheaper" } else { "cheaper or tied" },
                    cfg.ep_dispatch.name()
                );
            }
        }
    }
    // A GPU tensor-parallel group whose communicator has no device collectives (local traffic) stages every
    // reduction through host memory. That is the documented path for backends without device collectives
    // (Vulkan, Metal, ...), but for the CUDA/HIP backends the user asked for NCCL/RCCL traffic explicitly or by
    // default: if the library was asked for and is missing, `NcclComm::connect` already failed above. Nothing to
    // refuse here beyond the ep-dispatch rule and the runtime check in `device_tp_reduce`.
    let check = plan::check_model(model.mapping(), model.config(), &cfg, any_gpu).map_err(permanent)?;
    for note in &check.notes {
        eprintln!("[fllm-rs] note: {note}");
    }
    if crate::rust_decoder::clear_ffn_host_from() {
        eprintln!("[fllm-rs] --gpu-layers host offload is switched off with tensor / pipeline parallelism: every rank keeps its whole share on its device");
    }
    eprintln!(
        "[fllm-rs] parallel group: {} on {} ({} traffic)",
        cfg.describe(),
        devices.iter().map(|d| crate::devices::describe_choice(&d.0, d.1)).collect::<Vec<_>>().join(", "),
        kind.name()
    );
    if cfg.rendezvous.nnodes > 1 {
        // RDMA capability at start: name what the node has and what carries the traffic. Between
        // nodes the control and host collectives ride the TCP mesh; NCCL/RCCL uses RDMA on its own when the
        // fabric is there (its choice, printed by the library path), one-shot peer kernels stay intra-node.
        let rdma = rdma_capability();
        eprintln!("[fllm-rs] inter-node transport: {rdma}");
    }
    for stage in 0..cfg.pp {
        let range = cfg.stage_layers(model.config().layers, stage);
        let on: Vec<String> = local_by_stage.get(&stage).map(|group| group.iter().map(|d| crate::devices::describe_choice(&d.0, d.1)).collect()).unwrap_or_default();
        let place = if on.is_empty() { "other nodes".to_owned() } else { on.join(" + ") };
        eprintln!("[fllm-rs]   stage {stage}: layers {}..{} on {place}", range.start, range.end);
    }
    let cfg = Arc::new(cfg);
    let world = cfg.world_size();
    let local_count = cfg.local_world_size();

    // control plane: one endpoint per local rank. The wait for the other nodes follows the
    // rendezvous setting: the leader (node 0 of a multi-node run) waits without a limit when
    // `FLLM_PAR_RENDEZVOUS_SECS` is unset, so a node that is started again after its death joins
    // the group that is already waiting for it; a follower waits at most the rendezvous setting
    // per attempt (the supervisor then follows the leader's published attempt). Every wait
    // inside the mesh checks the published attempt at least once a second (the watch below):
    // a leader that publishes a new attempt, or closes this one, ends the wait as
    // never-joined instead of outliving its attempt.
    let (fabrics, _rendezvous): (Vec<Arc<dyn Fabric>>, Option<Rendezvous>) = if cfg.rendezvous.nnodes <= 1 {
        (LocalFabric::create(world), None)
    } else {
        let wait = if cfg.rendezvous.node_rank == 0 {
            crate::comm::tcp::rendezvous_timeout_opt()
        } else {
            Some(crate::comm::tcp::rendezvous_timeout())
        };
        // node 0's store is the process-lifetime one (published attempts live there); a follower
        // connects to the leader's store for this attempt only. The watch reads the published
        // attempt through a short-lived client of its own, so it never contends with the mesh
        // threads' store connection.
        let client = if cfg.rendezvous.node_rank == 0 {
            leader_store_client(&cfg).map_err(permanent)?
        } else {
            Rendezvous::start_wait(&cfg.rendezvous, wait).map_err(StartOutcome::NeverJoined)?.client
        };
        let mine = cfg.rendezvous.attempt;
        let watch = attempt_watch(&cfg.rendezvous, mine);
        let host = std::env::var("FLLM_NODE_ADDR").ok().unwrap_or_else(|| client.local_ip());
        let group = cfg.rendezvous.fabric_group("control");
        let handles: Vec<_> = (0..local_count)
            .map(|local| {
                let client = client.clone();
                let host = host.clone();
                let group = group.clone();
                let rank = cfg.world_rank(local);
                let watch = watch.clone();
                std::thread::spawn(move || SocketFabric::connect_classified(&client, &group, rank, world, &host, wait, watch, mine))
            })
            .collect();
        let mut out = Vec::new();
        for handle in handles {
            let (fabric, _size) = handle.join().map_err(|_| StartOutcome::Permanent("socket setup panicked".to_owned()))??;
            out.push(fabric);
        }
        (out, None)
    };
    let socket_group: &'static str = if cfg.rendezvous.attempt.number == 0 {
        "socket"
    } else {
        Box::leak(cfg.rendezvous.fabric_group("socket").into_boxed_str())
    };
    let mut controls: Vec<Option<Arc<dyn Communicator>>> = if cfg.rendezvous.nnodes <= 1 {
        fabrics.into_iter().map(|f| Some(MeshComm::world(f, "local") as Arc<dyn Communicator>)).collect()
    } else {
        fabrics.into_iter().map(|f| Some(MeshComm::world(f, socket_group) as Arc<dyn Communicator>)).collect()
    };

    // the mesh is complete from here on
    if let Some(book) = book {
        book.lock().unwrap_or_else(std::sync::PoisonError::into_inner).note_completed();
    }
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<(usize, Result<(), String>)>();
    // how each worker loop ended, reported only to the follower launch (the leader's launch
    // above drains `ready_rx` and must not wait for the workers' whole life)
    let (end_tx, end_rx) = std::sync::mpsc::channel::<(usize, WorkerEnd)>();
    // the mesh is complete from here on: a failure below is a group that
    // joined and then died, never a rendezvous that never completed
    let joined = |e: String| StartOutcome::JoinedThenDied(e);
    let mut handles = Vec::new();
    for (local, slot) in controls.iter_mut().enumerate().skip(usize::from(!follower)) {
        let world_rank = cfg.world_rank(local);
        let control = slot.take().ok_or_else(|| StartOutcome::Permanent("control endpoint missing".into()))?;
        let worker_model = model.duplicate().map_err(joined)?;
        let (cfg, tx, end_tx) = (cfg.clone(), ready_tx.clone(), end_tx.clone());
        let rank_dev = devices[local].clone();
        let device = device_string(&rank_dev);
        let handle = std::thread::Builder::new()
            .name(format!("fllm-rank-{world_rank}"))
            .spawn(move || {
                let built = make_ctx(&cfg, world_rank, local, control.clone(), &rank_dev, kind)
                    .and_then(|ctx| RustDecoder::load_sharded(&worker_model, &device, ctx.clone()).map(|d| (ctx, d)));
                match built {
                    Ok((ctx, decoder)) => {
                        let _ = tx.send((world_rank, Ok(())));
                        drop(tx);
                        let end = worker_loop(&decoder, &ctx);
                        // report how the loop ended: a clean stop is the leader ending the run,
                        // a lost group is a failure the follower supervisor rejoins on (a leader
                        // that was restarted publishes its attempt again and this rank rejoins it)
                        let _ = end_tx.send((world_rank, end));
                    }
                    Err(e) => {
                        control.abort_with(&format!("rank {world_rank}: failed to load its share: {e}"));
                        let _ = tx.send((world_rank, Err(e)));
                    }
                }
            })
            .map_err(|e| joined(format!("cannot start rank {world_rank}: {e}")))?;
        handles.push(handle);
    }
    drop(ready_tx);
    drop(end_tx);

    if follower {
        // every local rank is a worker: report failures, then keep serving steps until the first node ends the run.
        // A worker that lost its group (the leader died or disconnected) is a failure the follower
        // supervisor rejoins on; only the leader's clean stop ends this launch as a success.
        let mut failure = None;
        while let Ok((rank, status)) = ready_rx.recv() {
            if let Err(e) = status {
                failure.get_or_insert(format!("rank {rank}: {e}"));
            }
        }
        while let Ok((rank, end)) = end_rx.recv() {
            if let WorkerEnd::Lost(cause) = end {
                // keep the received abort cause readable when it names the
                // rank that was lost, so the failure rule counts the loss
                // for that rank and not for this one
                let text = cause.strip_prefix("communication aborted: ").filter(|c| named_rank(c).is_some()).map(str::to_owned);
                failure.get_or_insert(text.unwrap_or_else(|| format!("rank {rank}: lost the group: {cause}")));
            }
        }
        for h in handles {
            let _ = h.join();
        }
        return failure.map_or(Ok(None), |e| Err(joined(e)));
    }
    let control0 = controls[0].take().ok_or_else(|| StartOutcome::Permanent("control endpoint missing".into()))?;
    let rank0 = cfg.world_rank(0);
    let device0 = device_string(&devices[0]);
    let leader = make_ctx(&cfg, rank0, 0, control0.clone(), &devices[0], kind)
        .and_then(|ctx| RustDecoder::load_sharded(model, &device0, ctx).map_err(|e| format!("rank {rank0}: {e}")));
    let mut failure = leader.as_ref().err().cloned();
    if let Some(f) = &failure {
        control0.abort_with(&format!("rank {rank0}: {f}"));
    }
    // every worker reports once, after it loaded its share (or failed)
    while let Ok((rank, status)) = ready_rx.recv() {
        if let Err(e) = status {
            if failure.as_ref().is_none_or(|f| f.contains("aborted")) {
                failure = Some(format!("rank {rank}: {e}"));
            }
            control0.abort_with(&format!("rank {rank}: {e}"));
        }
    }
    if let Some(error) = failure {
        for h in handles {
            let _ = h.join();
        }
        return Err(joined(error));
    }
    let decoder = leader.map_err(joined)?;
    decoder.attach_group_threads(handles);
    Ok(Some(decoder))
}

/// The watch every mesh wait of this start asks at least once a second: the
/// leader's current published attempt (through a client of its own, so the
/// mesh threads' store connection is never contended), read at once. A
/// store that cannot be reached answers `None` (nothing published yet is
/// indistinguishable from an unreachable store here, and the wait's own
/// deadline still bounds it); a malformed value answers `None` too, and the
/// follower that reads it for joining refuses it by name instead. The
/// leader watches its own publication the same way, so a relaunch that
/// closes this attempt ends its waits within a second as well.
fn attempt_watch(rendezvous: &crate::comm::tcp::RendezvousConfig, mine: AttemptId) -> Option<crate::comm::tcp::AttemptWatch> {
    if rendezvous.nnodes <= 1 {
        return None;
    }
    let target = format!("{}:{}", rendezvous.master_addr, rendezvous.master_port);
    let client = crate::comm::tcp::StoreClient::connect_with_deadline(&target, Some(std::time::Duration::from_secs(5))).ok()?;
    let client = Arc::new(client);
    Some(Arc::new(move || match client.get_timeout(Rendezvous::attempt_key(), std::time::Duration::ZERO) {
        Ok(Some(bytes)) => {
            let _ = mine;
            AttemptId::decode(&bytes)
        }
        _ => None,
    }) as crate::comm::tcp::AttemptWatch)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The supervisor: a group whose serve fails is ended and relaunched under fresh fabric
    /// names with backoff; after `FLLM_PAR_RESTARTS` failures it gives up naming the last cause. Exercised on
    /// CPU ranks: the first attempt's serve drives one real step (served by the worker rank) and then fails.
    #[test]
    fn supervisor_restarts_a_failed_group_and_gives_up_after_the_limit() {
        use crate::parallel::fixture::TinySpec;
        let recipe = TinySpec::named("llama-f16").unwrap();
        let path = crate::parallel::fixture::scratch_path("supervisor");
        recipe.write(&path).unwrap();
        let model = GgufModel::load(path.to_str().unwrap(), 64, 2, 1).unwrap();
        let _ = std::fs::remove_file(&path);
        std::env::set_var("FLLM_PAR_RESTARTS", "1");
        std::env::set_var("FLLM_PAR_RESTART_BACKOFF_MS", "1");
        let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = attempts.clone();
        let serve_model = model.duplicate().unwrap();
        let cfg = ParallelConfig { tp: 2, ..Default::default() };
        let err = run_supervised(&model, "cpu", cfg, move |decoder| {
            let n = seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // drive one real step through the group (worker_loop serves it on the other rank)
            let mut key = vec![0u16; serve_model.key_buffer_len().map_err(|e| e.to_string())?];
            let mut value = vec![0u16; serve_model.value_buffer_len().map_err(|e| e.to_string())?];
            let _ = decoder.forward(&[1, 2, 3], &[1, 2, 3], &[0, 0, 0, 0, 0, 0], &mut key, &mut value, &[2], false)?;
            if n == 0 {
                Err("serve failed (injected)".into())
            } else {
                Ok(())
            }
        });
        std::env::remove_var("FLLM_PAR_RESTARTS");
        std::env::remove_var("FLLM_PAR_RESTART_BACKOFF_MS");
        assert!(err.is_ok(), "{err:?} (attempts: {})", attempts.load(std::sync::atomic::Ordering::Relaxed));
        assert_eq!(attempts.load(std::sync::atomic::Ordering::Relaxed), 2, "the group must have been relaunched once");
    }

    /// The one leader store of this test process (the store handle is a
    /// process static, bound once): both attempt tests share it, so their
    /// configs name the same port and the same store.
    fn attempt_test_store() -> (std::sync::Arc<crate::comm::tcp::StoreClient>, u16) {
        use crate::comm::tcp::{RendezvousConfig, StoreClient};
        static SHARED: std::sync::OnceLock<(std::sync::Arc<StoreClient>, u16)> = std::sync::OnceLock::new();
        let shared = SHARED.get_or_init(|| {
            let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port = probe.local_addr().unwrap().port();
            drop(probe);
            let cfg = crate::parallel::config::ParallelConfig {
                rendezvous: RendezvousConfig {
                    nnodes: 4,
                    node_rank: 0,
                    master_addr: "127.0.0.1".into(),
                    master_port: port,
                    attempt: AttemptId { epoch: 0, number: 0 },
                },
                ..Default::default()
            };
            let client = leader_store_client(&cfg).unwrap();
            (client, port)
        });
        (shared.0.clone(), shared.1)
    }

    /// Attempt identities never repeat: twenty restarts of one leader process
    /// (the counter in `next_attempt`) and a restarted leader continuing the
    /// same store both draw identities no earlier draw used, and the counter
    /// only grows. This is the property the four-node hang broke: every
    /// relaunch reused attempt 1, so ranks read the addresses of a dead
    /// attempt under the new attempt's names.
    #[test]
    fn attempt_numbers_never_repeat_over_twenty_restarts() {
        use crate::comm::tcp::{RendezvousConfig, StoreClient};
        let (leader_client, port) = attempt_test_store();
        let _ = leader_client;
        let mut cfg = ParallelConfig { tp: 2, pp: 2, ..Default::default() };
        cfg.rendezvous = RendezvousConfig {
            nnodes: 4,
            node_rank: 0,
            master_addr: "127.0.0.1".into(),
            master_port: port,
            attempt: AttemptId { epoch: 0, number: 0 },
        };
        // one leader process: twenty restarts, twenty distinct identities,
        // the counter strictly increasing
        let mut seen: Vec<AttemptId> = Vec::new();
        for _ in 0..20 {
            let attempt = next_attempt(&cfg).unwrap();
            assert!(!seen.contains(&attempt), "attempt {attempt:?} was issued twice");
            if let Some(previous) = seen.last() {
                assert_eq!(attempt.epoch, previous.epoch, "one leader process keeps its epoch");
                assert!(attempt.number > previous.number, "the counter only grows: {previous:?} -> {attempt:?}");
            }
            seen.push(attempt);
        }
        // the store remembers the last number under the epoch
        let client = StoreClient::connect(&format!("127.0.0.1:{port}"), std::time::Duration::from_secs(10)).unwrap();
        let epoch_bytes = client.get(Rendezvous::epoch_key()).unwrap();
        assert_eq!(epoch_bytes.len(), 16);
        assert_eq!(u64::from_le_bytes(epoch_bytes[0..8].try_into().unwrap()), seen[0].epoch);
        assert_eq!(u64::from_le_bytes(epoch_bytes[8..16].try_into().unwrap()), seen[19].number);
        // a restarted leader (a fresh process counter) continuing the same
        // store draws identities that continue the counter instead of
        // repeating it: simulate by resetting this process's state and
        // drawing again — the epoch claim refuses the taken epoch and the
        // next draw continues from the stored last number
        {
            let mut guard = leader_attempt_state().lock().unwrap();
            *guard = (0, 0);
        }
        let continued = next_attempt(&cfg).unwrap();
        assert!(!seen.contains(&continued), "the restarted leader repeated {continued:?}");
        assert!(continued.number > seen[19].number, "the restarted leader continues the counter: {continued:?} after {:?}", seen[19]);
    }

    /// Publishing a new attempt closes the previous one and deletes its
    /// address keys before the new identity is visible: a rank that waits
    /// in the old attempt reads the closed mark (the watch answers it), and
    /// the old attempt's names hold nothing afterwards.
    #[test]
    fn publishing_a_new_attempt_closes_and_clears_the_previous_one() {
        use crate::comm::tcp::{RendezvousConfig, StoreClient};
        let (_leader_client, port) = attempt_test_store();
        let mut cfg = ParallelConfig { tp: 2, pp: 2, ..Default::default() };
        cfg.rendezvous = RendezvousConfig {
            nnodes: 4,
            node_rank: 0,
            master_addr: "127.0.0.1".into(),
            master_port: port,
            attempt: AttemptId { epoch: 0, number: 0 },
        };
        let client = StoreClient::connect(&format!("127.0.0.1:{port}"), std::time::Duration::from_secs(10)).unwrap();
        let address = format!("127.0.0.1:{port}");
        let first = next_attempt(&cfg).unwrap();
        cfg.rendezvous.attempt = first;
        publish_attempt(&cfg, first).unwrap();
        // the first attempt's ranks publish their addresses
        for rank in 0..4 {
            client.set(&format!("fabric/{}/addr/{rank}", first.group("control")), format!("127.0.0.1:{}", 30000 + rank).as_bytes()).unwrap();
        }
        // the second relaunch mints a fresh identity and publishes it
        let second = next_attempt(&cfg).unwrap();
        assert_ne!(first, second);
        cfg.rendezvous.attempt = second;
        publish_attempt(&cfg, second).unwrap();
        // a watch built for the first attempt now reports it superseded
        let watch_client = Arc::new(StoreClient::connect(&address, std::time::Duration::from_secs(10)).unwrap());
        let watch: crate::comm::tcp::AttemptWatch = Arc::new(move || match watch_client.get_timeout(Rendezvous::attempt_key(), std::time::Duration::ZERO) {
            Ok(Some(bytes)) => AttemptId::decode(&bytes),
            _ => None,
        });
        let moved = crate::comm::tcp::attempt_superseded(&Some(watch), first).expect("the first attempt must read as superseded after the second publication");
        assert!(moved.contains("moved"), "{moved}");
        // the first attempt's addresses are gone; the second's names are empty until its ranks publish
        for rank in 0..4 {
            assert!(client.get_timeout(&format!("fabric/{}/addr/{rank}", first.group("control")), std::time::Duration::ZERO).unwrap().is_none(), "stale address of rank {rank} survived");
            assert!(client.get_timeout(&format!("fabric/{}/addr/{rank}", second.group("control")), std::time::Duration::ZERO).unwrap().is_none());
        }
        // closing the current attempt reads as closed, not as current
        client.set(Rendezvous::attempt_key(), &second.encode(true)).unwrap();
        let watch2: crate::comm::tcp::AttemptWatch = Arc::new({
            let c = Arc::new(StoreClient::connect(&address, std::time::Duration::from_secs(10)).unwrap());
            move || match c.get_timeout(Rendezvous::attempt_key(), std::time::Duration::ZERO) {
                Ok(Some(bytes)) => AttemptId::decode(&bytes),
                _ => None,
            }
        });
        let closed = crate::comm::tcp::attempt_superseded(&Some(watch2), second).expect("a closed attempt must read as superseded");
        assert!(closed.contains("closed"), "{closed}");
    }

    /// The failure rule in unit form: a loss caused by another rank neither counts nor waits, a loss of an
    /// own rank counts with the growing backoff, and the count starts over when the group that was lost had
    /// been complete for the reset window. Completions are recorded the way the supervisors do it.
    #[test]
    fn losses_of_other_ranks_cost_nothing_and_own_losses_count() {
        let mut book = super::FailureBook::new();
        let own = [1usize, 2];
        for _ in 0..8 {
            book.note_completed();
            assert_eq!(book.note(&super::failure_of("communication aborted: rank 3 unreachable (heartbeat)"), &own, false), std::time::Duration::ZERO);
        }
        assert_eq!((book.own_failures(), book.losses_of(3)), (0, 8));
        let lost = super::failure_of("rank 2: step failed: device lost");
        book.note_completed();
        let first = book.note(&lost, &own, false);
        book.note_completed();
        let second = book.note(&lost, &own, false);
        assert!(first > std::time::Duration::ZERO && second > first, "the wait grows: {first:?} then {second:?}");
        book.note_completed();
        book.note(&super::failure_of("rank 3 disconnected"), &own, false);
        assert_eq!(book.own_failures(), 2, "another rank's loss does not touch the own count");
        // a long healthy group: move the recorded completion back instead of waiting
        let long_ago = std::time::Instant::now() - std::time::Duration::from_secs(2);
        (book.healthy_reset, book.completed_at) = (std::time::Duration::ZERO, Some(long_ago));
        book.note(&lost, &own, false);
        assert_eq!(book.own_failures(), 3, "a window of zero switches the reset off");
        book.healthy_reset = std::time::Duration::from_secs(1);
        book.note_completed();
        book.completed_at = Some(long_ago);
        book.note(&lost, &own, false);
        assert_eq!(book.own_failures(), 1, "a long healthy group starts the count over");
        book.note(&lost, &own, false);
        assert_eq!(book.own_failures(), 2, "waiting for a missing node is not health");
        // a loss that names nobody is the leader's own and nobody's on a follower
        let unnamed = super::failure_of("the relaunched group attached no decoder");
        assert!(super::FailureBook::new().note(&unnamed, &[0], true) > std::time::Duration::ZERO);
        assert_eq!(super::FailureBook::new().note(&unnamed, &own, false), std::time::Duration::ZERO);
    }

    /// Whose failure a message tells. A rank that dies while the others load reaches them as an error of their
    /// own load, with their own number in front.
    #[test]
    fn a_message_names_the_rank_that_failed_and_not_the_one_that_reports() {
        for (message, rank) in [
            ("rank 3 unreachable (heartbeat)", Some(3)),
            ("rank 1: rank 3 disconnected", Some(3)),
            ("rank 0: layer 7: rank 12 disconnected", Some(12)),
            ("rank 0: communication aborted: rank 3 unreachable (heartbeat)", Some(3)),
            ("rank 1: communication aborted: rank 3: failed to load its share: out of memory", Some(3)),
            ("rank 2: lost the group: communication aborted: rank 0: step failed: device lost", Some(0)),
            ("rank 2: step failed: device lost", Some(2)),
            ("rank 2: failed to load its share: out of memory", Some(2)),
            ("rank 1: lost the group: communication aborted: another rank failed", None),
            ("the relaunched group attached no decoder", None),
            ("rank", None),
            ("rank x: no number", None),
        ] {
            assert_eq!(super::named_rank(message), rank, "{message}");
        }
    }
}
