//! What one rank of a parallel run knows: its place in the tensor / pipeline grid, its communicators, and the step descriptor that
//! rank 0 broadcasts to the others.
use super::config::ParallelConfig;
use crate::comm::Communicator;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Errors of the collectives carry this prefix, so that a worker can tell a broken group from a rejected request.
pub const COMM_ERROR: &str = "[comm] ";

/// Wire protocol of a parallel group (step descriptors, state operations, hand-offs).
/// Ranks of different builds refuse each other at start-up with one sentence instead
/// of desynchronising mid-run: the per-pass choices of protocol 2 (batch-invariant
/// kernels, row settings) are mandatory, and plain kernels on one stage *are* the
/// fault they carry, so there is no safe fallback for a mixed group.
pub const PROTOCOL: u32 = 2;

/// What a group decided about its stages at start-up (exchanged once, see
/// `ParCtx::exchange_start`): the leader must decide recurrent-state handling for
/// the group, not for its own stage.
#[derive(Clone, Copy, Debug, Default)]
pub struct GroupCaps {
    /// Some stage holds recurrent layers.
    pub any_recurrent: bool,
    /// Every stage can leave per-token step checkpoints at once.
    pub all_checkpoints: bool,
    /// Some stage holds RWKV-7 layers (their layer-0 values travel with the hand-off).
    pub any_rwkv7: bool,
}

/// Turns a host-memory group into the communicator that carries tensors.
pub type DataPlane<'a> = &'a dyn Fn(&Arc<dyn Communicator>) -> Result<Arc<dyn Communicator>, String>;

pub struct ParCtx {
    pub cfg: Arc<ParallelConfig>,
    /// World rank.
    pub rank: usize,
    pub stage: usize,
    pub tp_rank: usize,
    /// Group of the `tp` ranks of this stage; this rank's index in it is `tp_rank`.
    pub tp: Arc<dyn Communicator>,
    /// Group of the ranks with the same `tp_rank` in every stage; this rank's index in it is `stage`.
    pub pp: Arc<dyn Communicator>,
    /// All ranks: step descriptors, logits on their way to rank 0, shutdown.
    pub control: Arc<dyn Communicator>,
    /// Attention tensor ranks of one data-parallel replica (`attn_tp` ranks); the same group object as `tp` when
    /// attention data parallelism is off.
    pub attn: Arc<dyn Communicator>,
    /// Data-parallel replicas of one stage (`attention_dp` groups); the same group object as `tp` when it is off.
    pub dp: Arc<dyn Communicator>,
    /// Expert tensor ranks inside one expert-parallel group (`hybrid_ep` ranks); the same group object as `tp` when
    /// hybrid expert parallelism is off.
    pub ep_tp: Arc<dyn Communicator>,
    /// Expert-parallel groups of one stage (`tp / hybrid_ep`); the same group object as `tp` when hybrid is off.
    pub ep_group: Arc<dyn Communicator>,
    /// Device buffers are split with the GPU alignment rules (Marlin tiles).
    pub gpu: bool,
    /// Rank 0 only: the threads of the other local ranks, joined when the group ends.
    workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
    /// Decided at start-up by `exchange_start`; `None` before it ran (a single-device decoder never sets it).
    caps: Mutex<Option<GroupCaps>>,
    /// Measured time shares of this rank (compute / collective / waiting): the numbers `plan-cluster --measured`
    /// prints next to its estimate. Accumulators are atomic so the decoder's step thread and the collective
    /// wrappers on the same rank can add without a lock.
    pub timings: ParTimings,
    /// Group heartbeat: stop flag for `spawn_heartbeat`'s thread, set in `Drop`.
    heartbeat_stop: Arc<std::sync::atomic::AtomicBool>,
    heartbeat: Mutex<Option<std::thread::JoinHandle<()>>>,
}

/// Measured time shares of one rank: nanoseconds spent computing the forward pass, inside collectives, and
/// waiting for the leader's next step descriptor. `plan-cluster --measured` turns a file of these (one line per
/// rank, written when `FLLM_PAR_TIMINGS` names a file) into the measured share next to the roofline estimate.
#[derive(Debug, Default)]
pub struct ParTimings {
    pub compute_ns: AtomicU64,
    pub collective_ns: AtomicU64,
    pub wait_ns: AtomicU64,
    pub steps: AtomicU64,
    /// Attention rows this rank actually computed (under attention DP: only its replica's rows).
    pub attn_rows: AtomicU64,
    /// KV blocks this rank actually wrote/read for attention (under attention DP: only its replica's).
    pub kv_blocks: AtomicU64,
}

impl ParTimings {
    /// One measured step: `step_ns` of wall time of which `collective_ns` ran inside collectives. Compute is the
    /// remainder, so compute + collective + waiting adds up to the step's wall time (no double counting).
    pub fn add_step(&self, step_ns: u64, collective_ns: u64) {
        self.compute_ns.fetch_add(step_ns.saturating_sub(collective_ns), Ordering::Relaxed);
    }
    /// Current collective total in nanoseconds (for a step's before/after difference).
    pub fn collective_now(&self) -> u64 {
        self.collective_ns.load(Ordering::Relaxed)
    }
    pub fn add_collective(&self, started: Instant) {
        self.collective_ns.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    pub fn add_wait(&self, started: Instant) {
        self.wait_ns.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.steps.fetch_add(1, Ordering::Relaxed);
    }
    /// `(compute, collective, waiting)` in milliseconds and the step count of this rank.
    pub fn snapshot_ms(&self) -> (f64, f64, f64, u64) {
        let ms = |v: &AtomicU64| v.load(Ordering::Relaxed) as f64 / 1e6;
        (ms(&self.compute_ns), ms(&self.collective_ns), ms(&self.wait_ns), self.steps.load(Ordering::Relaxed))
    }
    /// One line of the timings file (`rank compute_ms collective_ms wait_ms steps attn_rows kv_blocks`).
    pub fn line(&self, rank: usize) -> String {
        let (c, k, w, s) = self.snapshot_ms();
        format!(
            "{rank} {c:.3} {k:.3} {w:.3} {s} {} {}",
            self.attn_rows.load(Ordering::Relaxed),
            self.kv_blocks.load(Ordering::Relaxed)
        )
    }
}

impl ParCtx {
    /// Collective over the world: every rank builds its context at the same time. `data_plane` turns a host-memory group into the
    /// communicator that carries tensors (the same group for host-only runs).
    pub fn new(
        cfg: Arc<ParallelConfig>,
        rank: usize,
        control: Arc<dyn Communicator>,
        gpu: bool,
        data_plane: DataPlane<'_>,
    ) -> Result<Self, String> {
        let stage = cfg.stage_of(rank);
        let tp_rank = cfg.tp_rank_of(rank);
        // everybody takes part in both splits, in the same order
        let tp_host = control.split(stage, tp_rank)?;
        let pp_host = control.split(tp_rank, stage)?;
        let tp = if cfg.tp > 1 { data_plane(&tp_host)? } else { tp_host };
        let pp = if cfg.pp > 1 { data_plane(&pp_host)? } else { pp_host };
        // attention data parallelism: split the stage group into replicas (`dp_rank`) of `attn_tp` ranks each.
        // The host groups are rebuilt from the control plane so every rank takes part in every split in the same order.
        let dp_size = cfg.attn_dp();
        let (attn, dp) = if dp_size > 1 {
            let a_host = control.split(stage * dp_size + cfg.dp_rank_of(rank), cfg.attn_rank_of(rank))?;
            let d_host = control.split(stage * cfg.attn_tp() + cfg.attn_rank_of(rank), cfg.dp_rank_of(rank))?;
            let a = data_plane(&a_host)?;
            let d = if cfg.tp > 1 { data_plane(&d_host)? } else { d_host };
            (a, d)
        } else {
            (tp.clone(), tp.clone())
        };
        // hybrid expert parallelism: split the stage group into expert groups (`ep_group`) of `hybrid_ep` ranks each
        let hybrid = cfg.hybrid_ep.max(1);
        let (ep_tp, ep_group) = if hybrid > 1 {
            let et_host = control.split(stage * cfg.tp.max(1) / hybrid + cfg.ep_group_of(rank), cfg.ep_rank_of(rank))?;
            let eg_host = control.split(stage * hybrid + cfg.ep_rank_of(rank), cfg.ep_group_of(rank))?;
            let et = data_plane(&et_host)?;
            let eg = if cfg.tp > 1 { data_plane(&eg_host)? } else { eg_host };
            (et, eg)
        } else {
            (tp.clone(), tp.clone())
        };
        Ok(Self { cfg, rank, stage, tp_rank, tp, pp, control, attn, dp, ep_tp, ep_group, gpu, workers: Mutex::new(Vec::new()), caps: Mutex::new(None), timings: ParTimings::default(), heartbeat_stop: Arc::new(std::sync::atomic::AtomicBool::new(false)), heartbeat: Mutex::new(None) })
    }

    /// Host-memory groups only (the CPU simulation).
    pub fn new_host(cfg: Arc<ParallelConfig>, rank: usize, control: Arc<dyn Communicator>) -> Result<Self, String> {
        Self::new(cfg, rank, control, false, &|group| Ok(group.clone()))
    }

    /// Start the group heartbeat on this rank: watches every peer on the control
    /// fabric's heartbeat channel and aborts the group by name when one stops answering, so an idle
    /// group notices a dead rank within seconds and `/health` turns 503 (via `control.aborted()`)
    /// instead of reporting ok until the next request fails. Idempotent; no-op for a world of one or
    /// a communicator without a fabric (the recording stand-ins).
    pub fn start_heartbeat(&self) {
        let mut slot = self.heartbeat.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if slot.is_some() {
            return;
        }
        if let Some(fabric) = self.control.fabric() {
            *slot = crate::comm::fabric::spawn_heartbeat(fabric, self.heartbeat_stop.clone());
        }
    }

    /// Exchange protocol and stage capabilities once at start-up (called by every
    /// rank after its decoder loaded): ranks of different builds refuse each other
    /// here with one sentence, and the group decisions (any recurrent stage, all
    /// stages checkpoint-capable, RWKV-7 anywhere) land in `caps`.
    pub fn exchange_start(&self, local_recurrent: bool, local_checkpoints: bool, local_rwkv7: bool, model_hash: u64, model_path: &str) -> Result<GroupCaps, String> {
        // Records carry, per rank: protocol, the three capability flags, the model identity hash (two words,
        // bit-exact) and the wall clock in milliseconds (two words). A rank that loaded a different file, or a
        // node whose clock is far off, is refused here with its rank named instead of desynchronising mid-run.
        const WORDS: usize = 8;
        let clock = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        let mut send = vec![0.0f32; WORDS];
        send[0] = PROTOCOL as f32;
        send[1] = f32::from(local_recurrent);
        send[2] = f32::from(local_checkpoints);
        send[3] = f32::from(local_rwkv7);
        send[4] = f32::from_bits(model_hash as u32);
        send[5] = f32::from_bits((model_hash >> 32) as u32);
        send[6] = f32::from_bits(clock as u32);
        send[7] = f32::from_bits((clock >> 32) as u32);
        let mut all = vec![0.0f32; WORDS * self.control.size()];
        // wait without the step deadline: a rank may still be loading a big model
        // (ended only by abort/disconnect, like an idle worker between steps)
        self.control.all_gather_wait(&send, &mut all).map_err(|e| e.to_string())?;
        let world = self.control.size();
        let word = |r: usize, i: usize| -> u64 {
            let lo = all[r * WORDS + i].to_bits() as u64;
            let hi = all[r * WORDS + i + 1].to_bits() as u64;
            lo | (hi << 32)
        };
        for r in 0..world {
            let v = all[r * WORDS] as u32;
            if v != PROTOCOL {
                return Err(format!(
                    "parallel ranks run different builds (rank {r} speaks protocol {v}, this rank speaks protocol {PROTOCOL}): start every rank from the same binary"
                ));
            }
        }
        for r in 0..world {
            if word(r, 4) != model_hash {
                // name both files: exchange paths with the offending rank (one message each way; the peer is
                // alive, it just gathered) — best effort, the hashes stand even if a path cannot be read
                let mut other_path = format!("rank {r}'s file (identity {:#018x})", word(r, 4));
                if r != self.rank {
                    let _ = self.control.send_bytes(model_path.as_bytes(), r);
                    if let Ok(bytes) = self.control.recv_bytes(r) {
                        other_path = String::from_utf8_lossy(&bytes).into_owned();
                    }
                }
                return Err(format!(
                    "parallel rank {r} loaded a different model file ({other_path}, identity {:#018x}) than this rank ({model_path}, identity {model_hash:#018x}): start every rank from the same model file",
                    word(r, 4)
                ));
            }
        }
        let mut clock_min = u64::MAX;
        let mut clock_max = 0u64;
        for r in 0..world {
            let c = word(r, 6);
            clock_min = clock_min.min(c);
            clock_max = clock_max.max(c);
        }
        const CLOCK_SKEW_MS: u64 = 10_000;
        if clock_max.saturating_sub(clock_min) > CLOCK_SKEW_MS {
            return Err(format!(
                "the nodes' clocks differ by {} s (limit {} s): reaching across nodes needs synchronised clocks (NTP), or the deadline and log timestamps of the group mean different things on every node",
                (clock_max - clock_min) / 1000,
                CLOCK_SKEW_MS / 1000
            ));
        }
        let caps = GroupCaps {
            any_recurrent: (0..world).any(|r| all[r * WORDS + 1] != 0.0),
            all_checkpoints: (0..world).all(|r| all[r * WORDS + 2] != 0.0),
            any_rwkv7: (0..world).any(|r| all[r * WORDS + 3] != 0.0),
        };
        *self.caps.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(caps);
        // the group is live now: watch it, so a rank that dies while idle is noticed within seconds
        self.start_heartbeat();
        Ok(caps)
    }

    /// The group decisions of `exchange_start` (`None` before it ran).
    pub fn caps(&self) -> Option<GroupCaps> {
        *self.caps.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn attach_workers(&self, handles: Vec<std::thread::JoinHandle<()>>) {
        self.workers.lock().unwrap_or_else(std::sync::PoisonError::into_inner).extend(handles);
    }

    /// Abort the whole group with the named cause: every rank blocked in a collective wakes with this reason
    /// (prefixed with this rank), so the leader's step error names the rank that failed and why, instead of a
    /// generic abort. The first cause wins.
    pub fn abort_group(&self, cause: &str) {
        self.control.abort_with(&format!("rank {}: {cause}", self.rank));
    }

    pub fn tp_size(&self) -> usize {
        self.cfg.tp
    }
    pub fn pp_size(&self) -> usize {
        self.cfg.pp
    }
    /// Attention-data-parallel replica of this rank (0 without attention data parallelism).
    pub fn dp_rank(&self) -> usize {
        self.cfg.dp_rank_of(self.rank)
    }
    /// Attention tensor rank inside its replica (the tensor rank without data parallelism).
    pub fn attn_rank(&self) -> usize {
        self.cfg.attn_rank_of(self.rank)
    }
    /// Attention tensor-parallel size.
    pub fn attn_tp(&self) -> usize {
        self.cfg.attn_tp()
    }
    /// Attention data-parallel size (1 = off).
    pub fn attn_dp(&self) -> usize {
        self.cfg.attn_dp()
    }
    /// Expert-parallel group of this rank.
    pub fn ep_group(&self) -> usize {
        self.cfg.ep_group_of(self.rank)
    }
    /// Expert tensor rank inside its group.
    pub fn ep_rank(&self) -> usize {
        self.cfg.ep_rank_of(self.rank)
    }
    /// Expert tensor-parallel size (`--hybrid-ep`; 1 = off).
    pub fn ep_tp_size(&self) -> usize {
        self.cfg.hybrid_ep.max(1)
    }
    /// Experts this rank holds under expert parallelism (with hybrid cutting).
    pub fn my_experts(&self, total: usize) -> Range<usize> {
        self.cfg.ep_range(total, self.rank)
    }
    pub fn is_leader(&self) -> bool {
        self.rank == 0
    }
    pub fn is_first_stage(&self) -> bool {
        self.stage == 0
    }
    pub fn is_last_stage(&self) -> bool {
        self.stage + 1 == self.cfg.pp
    }
    /// The rank that holds the logits of a step (last stage, first tensor rank).
    pub fn output_rank(&self) -> usize {
        (self.cfg.pp - 1) * self.cfg.tp
    }
    pub fn layer_range(&self, layers: usize) -> Range<usize> {
        self.cfg.stage_layers(layers, self.stage)
    }

    /// Whether the device forward pass may reduce through the group's device-pointer collectives. On by default for communicators that have
    /// them (NCCL / RCCL, the peer-to-peer reducer); `FLLM_HOST_ALLREDUCE=1` forces the old path through host memory.
    pub fn device_collectives_enabled(&self) -> bool {
        self.gpu && self.tp.device().is_some() && !matches!(std::env::var("FLLM_HOST_ALLREDUCE").ok().as_deref().map(str::trim), Some("1" | "on" | "true" | "yes"))
    }

    /// Sum `data` over `group`: a two-shot all-reduce when the buffer divides evenly by the group size
    /// (reduce-scatter, then all-gather — point 9 of the cluster review), a plain all-reduce otherwise.
    /// Both compute the same sum; the two-shot form moves the same bytes with the reduction spread over
    /// the group instead of serialised at every rank.
    fn group_sum(group: &Arc<dyn crate::comm::Communicator>, data: &mut [f32]) -> Result<(), String> {
        let size = group.size();
        if size > 1 && data.len().is_multiple_of(size) && !data.is_empty() {
            let block = data.len() / size;
            let mut part = vec![0.0f32; block];
            group.reduce_scatter(data, &mut part).map_err(|e| e.to_string())?;
            group.all_gather(&part, data).map_err(|e| e.to_string())
        } else {
            group.all_reduce(data).map_err(|e| e.to_string())
        }
    }

    /// Sum of the partial results of the tensor-parallel group, in place; a no-op for a group of one.
    pub fn tp_reduce(&self, data: &mut [f32]) -> Result<(), String> {
        if self.cfg.tp > 1 {
            let started = Instant::now();
            let out = Self::group_sum(&self.tp, data);
            self.timings.add_collective(started);
            out
        } else {
            Ok(())
        }
    }

    /// Sum over the attention tensor ranks of one replica (the attention output of a layer under attention DP).
    pub fn attn_reduce(&self, data: &mut [f32]) -> Result<(), String> {
        if self.attn_tp() > 1 {
            let started = Instant::now();
            let out = Self::group_sum(&self.attn, data);
            self.timings.add_collective(started);
            out
        } else {
            Ok(())
        }
    }

    /// Sum over the expert tensor ranks of one expert-parallel group (a hybrid expert's partial output).
    pub fn ep_tp_reduce(&self, data: &mut [f32]) -> Result<(), String> {
        if self.ep_tp_size() > 1 {
            let started = Instant::now();
            let out = Self::group_sum(&self.ep_tp, data);
            self.timings.add_collective(started);
            out
        } else {
            Ok(())
        }
    }

    /// Sum over the expert-parallel groups of a stage (the routed experts of every group, full expert width).
    pub fn ep_group_reduce(&self, data: &mut [f32]) -> Result<(), String> {
        if self.cfg.expert_parallel && self.cfg.hybrid_ep > 1 {
            let started = Instant::now();
            let out = Self::group_sum(&self.ep_group, data);
            self.timings.add_collective(started);
            out
        } else {
            Ok(())
        }
    }

    /// Experts `start..end` of `total` held by tensor rank `rank` under expert parallelism: contiguous, the first ranks take the remainder.
    pub fn expert_range(total: usize, tp: usize, rank: usize) -> Range<usize> {
        let base = total / tp;
        let extra = total % tp;
        let start = rank * base + rank.min(extra);
        start..start + base + usize::from(rank < extra)
    }
}

impl Drop for ParCtx {
    fn drop(&mut self) {
        // stop the heartbeat thread first (every rank): it watches the control fabric and must not
        // abort the group while the leader is cleanly stopping it below
        self.heartbeat_stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Ok(mut handle) = self.heartbeat.lock() {
            if let Some(handle) = handle.take() {
                let _ = handle.join();
            }
        }
        // measured shares for `plan-cluster --measured`: one line per rank, appended when the file is named
        if let Ok(path) = std::env::var("FLLM_PAR_TIMINGS") {
            if !path.trim().is_empty() {
                use std::io::Write;
                if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                    let _ = writeln!(file, "{}", self.timings.line(self.rank));
                }
            }
        }
        if self.rank != 0 {
            return;
        }
        // end of the group: tell the workers, wake any that is stuck, wait for them
        let mut stop = StepDesc::encode_stop();
        let _ = self.control.broadcast_bytes(&mut stop, 0);
        let handles = std::mem::take(&mut *self.workers.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        if !handles.is_empty() {
            self.control.abort();
            for handle in handles {
                let _ = handle.join();
            }
        }
    }
}

/// DeepStack features of one pass: per level, (row, values) pairs.
pub type DeepstackLevels = Vec<Vec<(usize, Vec<f32>)>>;

/// The per-pass row settings of the leader (positions3, DeepStack, visible
/// lengths, layer tap), carried in every step descriptor.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RowSettings {
    pub positions3: Option<Vec<[u32; 3]>>,
    pub deepstack: Option<DeepstackLevels>,
    pub visible_lengths: Option<Vec<usize>>,
    pub layer_tap: Option<Vec<usize>>,
    /// Attention-data-parallel replica of every row (empty: no partition).
    pub replicas: Vec<u32>,
}

/// Everything a forward step needs besides the weights and the KV cache.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepDesc {
    pub ids: Vec<i64>,
    pub lengths: Vec<i64>,
    pub tables: Vec<i64>,
    pub logit_rows: Vec<usize>,
    pub embeddings: bool,
    pub overrides: Vec<(usize, Vec<f32>)>,
    /// The leader entered a `BatchInvariant` guard for this pass (draft verification or
    /// an accepted-prefix replay): every rank must run the batch-invariant kernels, so
    /// the choice travels with the step instead of living on the leader's thread.
    pub batch_invariant: bool,
    /// Row positions3 / DeepStack / visible lengths / layer tap of this pass, when the
    /// leader set them: applied on every rank before its forward pass (the leader's
    /// per-call decoder settings reach only its own stage otherwise).
    pub row_positions3: Option<Vec<[u32; 3]>>,
    pub row_deepstack: Option<DeepstackLevels>,
    pub row_visible_lengths: Option<Vec<usize>>,
    pub layer_tap: Option<Vec<usize>>,
    /// Attention-data-parallel replica of every row of this step (empty: no partition): a request keeps its
    /// replica for its whole life, so the assignment is made by the leader's scheduler and travels with the step.
    pub row_replicas: Vec<u32>,
    // Device-sampling, greedy-id and ahead requests are leader-local by design:
    // the device steps they steer are refused with parallelism (see the audit in
    // `docs/multi-gpu.md`), so nothing about them is carried.
}

const TAG_STEP: u8 = 1;
const TAG_STOP: u8 = 0;
const TAG_SNAPSHOT: u8 = 3;
const TAG_RESTORE: u8 = 4;
const TAG_CHECKPOINTS: u8 = 5;
const TAG_RELEASE: u8 = 6;
const TAG_SNAPSHOT_STATE: u8 = 7;
const TAG_RESTORE_STATE: u8 = 8;
const TAG_RELEASE_STATE: u8 = 9;
const TAG_EXPERT_PLACEMENT: u8 = 10;
const TAG_PLAN_EXPERT_PLACEMENT: u8 = 11;

/// A state operation every rank performs on its own decoder: snapshot,
/// restore and release of one sequence's recurrent state, and its step
/// checkpoints. The state itself never travels: each rank keeps its snapshot
/// locally and the message only names the sequence (first KV block).
#[derive(Clone, Debug, PartialEq)]
pub enum StateOp {
    /// Snapshot before a verify pass (kept per rank until restore/release).
    Snapshot { first: i64 },
    /// Put the snapshot back (after a rejection). A held `None` is right only on
    /// a rank without recurrent layers; a recurrent rank with no state here errors.
    Restore { first: i64 },
    /// Release the held snapshot without restoring (accepted whole).
    Release { first: i64 },
    /// Keep per-token copies at `points` during the next pass.
    WantCheckpoints { first: i64, points: Vec<usize> },
    /// Restore the checkpoint copy at `tokens` (the accepted length). Every
    /// non-leader rank replies with one float (1.0 = copy restored); a rank
    /// without the copy aborts the group instead of keeping a wrong state.
    RestoreCheckpoint { first: i64, tokens: usize },
    /// Drop the checkpoint request of the sequence.
    ClearCheckpoints { first: i64 },
    /// Snapshot the whole sequence state (shared-prefix reads): kept per rank
    /// until `RestoreState`/`ReleaseState`; the bytes never travel.
    SnapshotState { first: i64 },
    /// Put the held sequence snapshot back on every rank.
    RestoreState { first: i64 },
    /// Release the held sequence snapshot without restoring.
    ReleaseState { first: i64 },
    /// Install this expert placement between steps (`--expert-rebalance`): one
    /// sorted expert list per tensor rank. Each rank fetches the whole experts
    /// it lacks from a current holder; hosts that lose their last replica clear
    /// the slot. The descriptor travels before any weight bytes, so every rank
    /// agrees on the placement even if a fetch then fails (the group aborts).
    ExpertPlacement { placement: Vec<Vec<u32>> },
    /// Plan and install a fresh placement (`--expert-rebalance`): the leader broadcasts this when its counted
    /// window is ripe; every rank then sums the windows over the tensor group (the same all-reduce on every
    /// rank), plans the same placement deterministically, and installs it. No payload: the counts are local.
    PlanExpertPlacement,
}

impl StateOp {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            StateOp::Snapshot { first } => {
                out.push(TAG_SNAPSHOT);
                out.extend_from_slice(&first.to_le_bytes());
            }
            StateOp::Restore { first } => {
                out.push(TAG_RESTORE);
                out.extend_from_slice(&first.to_le_bytes());
            }
            StateOp::Release { first } => {
                out.push(TAG_RELEASE);
                out.extend_from_slice(&first.to_le_bytes());
            }
            StateOp::WantCheckpoints { first, points } => {
                out.push(TAG_CHECKPOINTS);
                out.push(0);
                out.extend_from_slice(&first.to_le_bytes());
                out.extend_from_slice(&(points.len() as u64).to_le_bytes());
                for point in points {
                    out.extend_from_slice(&(*point as u64).to_le_bytes());
                }
            }
            StateOp::RestoreCheckpoint { first, tokens } => {
                out.push(TAG_CHECKPOINTS);
                out.push(1);
                out.extend_from_slice(&first.to_le_bytes());
                out.extend_from_slice(&(*tokens as u64).to_le_bytes());
            }
            StateOp::ClearCheckpoints { first } => {
                out.push(TAG_CHECKPOINTS);
                out.push(2);
                out.extend_from_slice(&first.to_le_bytes());
            }
            StateOp::SnapshotState { first } => {
                out.push(TAG_SNAPSHOT_STATE);
                out.extend_from_slice(&first.to_le_bytes());
            }
            StateOp::RestoreState { first } => {
                out.push(TAG_RESTORE_STATE);
                out.extend_from_slice(&first.to_le_bytes());
            }
            StateOp::ReleaseState { first } => {
                out.push(TAG_RELEASE_STATE);
                out.extend_from_slice(&first.to_le_bytes());
            }
            StateOp::ExpertPlacement { placement } => {
                out.push(TAG_EXPERT_PLACEMENT);
                out.extend_from_slice(&(placement.len() as u64).to_le_bytes());
                for list in placement {
                    out.extend_from_slice(&(list.len() as u64).to_le_bytes());
                    for expert in list {
                        out.extend_from_slice(&expert.to_le_bytes());
                    }
                }
            }
            StateOp::PlanExpertPlacement => {
                out.push(TAG_PLAN_EXPERT_PLACEMENT);
            }
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Option<StateOp>, String> {
        let bad = || "truncated state operation".to_owned();
        match bytes.first() {
            Some(&TAG_SNAPSHOT) => {
                let raw = bytes.get(1..9).ok_or_else(bad)?;
                Ok(Some(StateOp::Snapshot { first: i64::from_le_bytes(raw.try_into().unwrap()) }))
            }
            Some(&TAG_RESTORE) => {
                let raw = bytes.get(1..9).ok_or_else(bad)?;
                Ok(Some(StateOp::Restore { first: i64::from_le_bytes(raw.try_into().unwrap()) }))
            }
            Some(&TAG_RELEASE) => {
                let raw = bytes.get(1..9).ok_or_else(bad)?;
                Ok(Some(StateOp::Release { first: i64::from_le_bytes(raw.try_into().unwrap()) }))
            }
            Some(&TAG_SNAPSHOT_STATE) => {
                let raw = bytes.get(1..9).ok_or_else(bad)?;
                Ok(Some(StateOp::SnapshotState { first: i64::from_le_bytes(raw.try_into().unwrap()) }))
            }
            Some(&TAG_RESTORE_STATE) => {
                let raw = bytes.get(1..9).ok_or_else(bad)?;
                Ok(Some(StateOp::RestoreState { first: i64::from_le_bytes(raw.try_into().unwrap()) }))
            }
            Some(&TAG_RELEASE_STATE) => {
                let raw = bytes.get(1..9).ok_or_else(bad)?;
                Ok(Some(StateOp::ReleaseState { first: i64::from_le_bytes(raw.try_into().unwrap()) }))
            }
            Some(&TAG_EXPERT_PLACEMENT) => {
                let count_len = bytes.get(1..9).ok_or_else(bad)?;
                let ranks = u64::from_le_bytes(count_len.try_into().unwrap()) as usize;
                if ranks == 0 || ranks > 4096 {
                    return Err(format!("expert placement for {ranks} ranks is out of range"));
                }
                let mut at = 9usize;
                let mut placement = Vec::with_capacity(ranks);
                for _ in 0..ranks {
                    let raw = bytes.get(at..at + 8).ok_or_else(bad)?;
                    let n = u64::from_le_bytes(raw.try_into().unwrap()) as usize;
                    at += 8;
                    if n > 1 << 20 || at.checked_add(n * 4).is_none_or(|end| end > bytes.len()) {
                        return Err("truncated expert placement".into());
                    }
                    let mut list = Vec::with_capacity(n);
                    for _ in 0..n {
                        list.push(u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()));
                        at += 4;
                    }
                    placement.push(list);
                }
                if at != bytes.len() {
                    return Err("trailing bytes in expert placement".into());
                }
                Ok(Some(StateOp::ExpertPlacement { placement }))
            }
            Some(&TAG_PLAN_EXPERT_PLACEMENT) => {
                if bytes.len() != 1 {
                    return Err("trailing bytes in plan-placement operation".into());
                }
                Ok(Some(StateOp::PlanExpertPlacement))
            }
            Some(&TAG_CHECKPOINTS) => {
                let sub = *bytes.get(1).ok_or_else(bad)?;
                let raw = bytes.get(2..10).ok_or_else(bad)?;
                let first = i64::from_le_bytes(raw.try_into().unwrap());
                Ok(Some(match sub {
                    0 => {
                        let nraw = bytes.get(10..18).ok_or_else(bad)?;
                        let n = u64::from_le_bytes(nraw.try_into().unwrap()) as usize;
                        let mut points = Vec::with_capacity(n);
                        for i in 0..n {
                            let at = 18 + i * 8;
                            let raw = bytes.get(at..at + 8).ok_or_else(bad)?;
                            points.push(u64::from_le_bytes(raw.try_into().unwrap()) as usize);
                        }
                        StateOp::WantCheckpoints { first, points }
                    }
                    1 => {
                        let raw = bytes.get(10..18).ok_or_else(bad)?;
                        StateOp::RestoreCheckpoint { first, tokens: u64::from_le_bytes(raw.try_into().unwrap()) as usize }
                    }
                    2 => StateOp::ClearCheckpoints { first },
                    other => return Err(format!("unknown checkpoint operation {other}")),
                }))
            }
            _ => Ok(None),
        }
    }
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_i64s(out: &mut Vec<u8>, values: &[i64]) {
    put_u64(out, values.len() as u64);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.bytes.len()).ok_or("truncated step descriptor")?;
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }
    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn count(&mut self, item: usize) -> Result<usize, String> {
        let n = self.u64()? as usize;
        if n.checked_mul(item).is_none_or(|bytes| bytes > self.bytes.len() - self.at) {
            return Err("corrupt step descriptor".into());
        }
        Ok(n)
    }
    fn i64s(&mut self) -> Result<Vec<i64>, String> {
        let n = self.count(8)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.u64()? as i64);
        }
        Ok(out)
    }
}

impl StepDesc {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = vec![TAG_STEP, u8::from(self.embeddings)];
        put_i64s(&mut out, &self.ids);
        put_i64s(&mut out, &self.lengths);
        put_i64s(&mut out, &self.tables);
        put_u64(&mut out, self.logit_rows.len() as u64);
        for r in &self.logit_rows {
            put_u64(&mut out, *r as u64);
        }
        put_u64(&mut out, self.overrides.len() as u64);
        for (row, values) in &self.overrides {
            put_u64(&mut out, *row as u64);
            put_u64(&mut out, values.len() as u64);
            for v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        //Everything after the overrides is mandatory on the wire (protocol 2): a
        //descriptor that ends here is from an older build and is refused in decode.
        //Mixed builds of a group refuse each other at start-up (see `ParCtx::new`).
        put_u64(&mut out, u64::from(self.batch_invariant));
        match &self.row_positions3 {
            Some(rows) => {
                put_u64(&mut out, 1);
                put_u64(&mut out, rows.len() as u64);
                for [a, b, c] in rows {
                    put_u64(&mut out, *a as u64);
                    put_u64(&mut out, *b as u64);
                    put_u64(&mut out, *c as u64);
                }
            }
            None => put_u64(&mut out, 0),
        }
        put_u64(&mut out, self.row_deepstack.as_ref().map_or(0, |levels| levels.len()) as u64);
        if let Some(levels) = &self.row_deepstack {
            for level in levels {
                put_u64(&mut out, level.len() as u64);
                for (row, values) in level {
                    put_u64(&mut out, *row as u64);
                    put_u64(&mut out, values.len() as u64);
                    for v in values {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        match &self.row_visible_lengths {
            Some(rows) => {
                put_u64(&mut out, 1);
                put_u64(&mut out, rows.len() as u64);
                for v in rows {
                    put_u64(&mut out, *v as u64);
                }
            }
            None => put_u64(&mut out, 0),
        }
        match &self.layer_tap {
            Some(layers) => {
                put_u64(&mut out, 1);
                put_u64(&mut out, layers.len() as u64);
                for v in layers {
                    put_u64(&mut out, *v as u64);
                }
            }
            None => put_u64(&mut out, 0),
        }
        put_u64(&mut out, self.row_replicas.len() as u64);
        for v in &self.row_replicas {
            put_u64(&mut out, *v as u64);
        }
        out
    }

    /// The message that ends the workers' loop.
    pub fn encode_stop() -> Vec<u8> {
        vec![TAG_STOP]
    }

    /// `None` for the stop message.
    pub fn decode(bytes: &[u8]) -> Result<Option<StepDesc>, String> {
        match bytes.first() {
            Some(&TAG_STOP) | None => return Ok(None),
            Some(&TAG_STEP) => {}
            Some(other) => return Err(format!("unknown control message {other}")),
        }
        let mut r = Reader { bytes, at: 2 };
        let embeddings = bytes.get(1) == Some(&1);
        let ids = r.i64s()?;
        let lengths = r.i64s()?;
        let tables = r.i64s()?;
        let n = r.count(8)?;
        let mut logit_rows = Vec::with_capacity(n);
        for _ in 0..n {
            logit_rows.push(r.u64()? as usize);
        }
        let n = r.count(16)?;
        let mut overrides = Vec::with_capacity(n);
        for _ in 0..n {
            let row = r.u64()? as usize;
            let len = r.count(4)?;
            let raw = r.take(len * 4)?;
            overrides.push((row, raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()));
        }
        // mandatory tail (protocol 2): a truncated descriptor is an older build's
        let batch_invariant = r.u64().map_err(|_| "step descriptor from an older build (missing per-pass choices): ranks must run the same build".to_owned())? != 0;
        let mut row_positions3 = None;
        if r.u64()? != 0 {
            let n = r.count(24)?;
            let mut rows = Vec::with_capacity(n);
            for _ in 0..n {
                rows.push([r.u64()? as u32, r.u64()? as u32, r.u64()? as u32]);
            }
            row_positions3 = Some(rows);
        }
        let mut row_deepstack = None;
        let levels = r.u64()? as usize;
        if levels > 0 {
            let mut all = Vec::with_capacity(levels);
            for _ in 0..levels {
                let rows = r.u64()? as usize;
                let mut level = Vec::with_capacity(rows);
                for _ in 0..rows {
                    let row = r.u64()? as usize;
                    let len = r.count(4)?;
                    let raw = r.take(len * 4)?;
                    level.push((row, raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()));
                }
                all.push(level);
            }
            row_deepstack = Some(all);
        }
        let mut row_visible_lengths = None;
        if r.u64()? != 0 {
            let n = r.count(8)?;
            let mut rows = Vec::with_capacity(n);
            for _ in 0..n {
                rows.push(r.u64()? as usize);
            }
            row_visible_lengths = Some(rows);
        }
        let mut layer_tap = None;
        if r.u64()? != 0 {
            let n = r.count(8)?;
            let mut layers = Vec::with_capacity(n);
            for _ in 0..n {
                layers.push(r.u64()? as usize);
            }
            layer_tap = Some(layers);
        }
        let n = r.count(8)?;
        let mut row_replicas = Vec::with_capacity(n);
        for _ in 0..n {
            row_replicas.push(r.u64()? as u32);
        }
        Ok(Some(StepDesc {
            ids,
            lengths,
            tables,
            logit_rows,
            embeddings,
            overrides,
            batch_invariant,
            row_positions3,
            row_deepstack,
            row_visible_lengths,
            layer_tap,
            row_replicas,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_descriptors_round_trip() {
        let d = StepDesc {
            ids: vec![5, -1, 7],
            lengths: vec![1, 2, 3],
            tables: vec![0, 1, 2, 3, 4, 5],
            logit_rows: vec![2, 0],
            embeddings: true,
            overrides: vec![(1, vec![0.5, -0.25]), (2, vec![])],
            batch_invariant: true,
            row_positions3: Some(vec![[1, 2, 3], [4, 5, 6]]),
            row_deepstack: Some(vec![vec![(0, vec![0.5])], vec![]]),
            row_visible_lengths: Some(vec![3, 9]),
            layer_tap: Some(vec![0, 2]),
            row_replicas: vec![0, 1, 1],
        };
        assert_eq!(StepDesc::decode(&d.encode()).unwrap(), Some(d));
        assert_eq!(StepDesc::decode(&StepDesc::encode_stop()).unwrap(), None);
        assert!(StepDesc::decode(&[9]).is_err());
        let mut bad = StepDesc::default().encode();
        bad.truncate(5);
        assert!(StepDesc::decode(&bad).is_err());
        // a descriptor that ends after the overrides is from an older build: refused,
        // never silently run with plain kernels (the fault protocol 2 exists for)
        let mut old = Vec::new();
        old.push(TAG_STEP);
        old.push(0);
        put_i64s(&mut old, &[5]);
        put_i64s(&mut old, &[1]);
        put_i64s(&mut old, &[0]);
        put_u64(&mut old, 0);
        put_u64(&mut old, 0);
        let err = StepDesc::decode(&old).unwrap_err();
        assert!(err.contains("older build"), "{err}");
    }

    /// A fake communicator that answers the start exchange with another build's
    /// protocol number: `exchange_start` must refuse with one clear sentence.
    #[test]
    fn mixed_builds_refuse_each_other_at_start() {
        use std::sync::Arc;
        struct AlienComm;
        impl crate::comm::Communicator for AlienComm {
            fn rank(&self) -> usize {
                0
            }
            fn size(&self) -> usize {
                2
            }
            fn backend(&self) -> &'static str {
                "alien"
            }
            fn all_reduce(&self, _d: &mut [f32]) -> Result<(), String> {
                Ok(())
            }
            fn all_gather(&self, _s: &[f32], recv: &mut [f32]) -> Result<(), String> {
                // rank 0 speaks our protocol, rank 1 an older one (8 words per rank: the protocol word of
                // rank 1 sits at index 8)
                recv[0] = PROTOCOL as f32;
                recv[8] = 1.0;
                Ok(())
            }
            fn reduce_scatter(&self, _s: &[f32], _r: &mut [f32]) -> Result<(), String> {
                Ok(())
            }
            fn broadcast(&self, _d: &mut [f32], _root: usize) -> Result<(), String> {
                Ok(())
            }
            fn all_to_all(&self, _s: &[f32], _sc: &[usize], _r: &mut [f32], _rc: &[usize]) -> Result<(), String> {
                Ok(())
            }
            fn send(&self, _d: &[f32], _p: usize) -> Result<(), String> {
                Ok(())
            }
            fn recv(&self, _d: &mut [f32], _p: usize) -> Result<(), String> {
                Ok(())
            }
            fn barrier(&self) -> Result<(), String> {
                Ok(())
            }
            fn broadcast_bytes(&self, _d: &mut Vec<u8>, _root: usize) -> Result<(), String> {
                Ok(())
            }
            fn send_bytes(&self, _d: &[u8], _p: usize) -> Result<(), String> {
                Ok(())
            }
            fn recv_bytes(&self, _p: usize) -> Result<Vec<u8>, String> {
                Ok(Vec::new())
            }
            fn exchange_counts(&self, sc: &[usize]) -> Result<Vec<usize>, String> {
                Ok(sc.to_vec())
            }
            fn split(&self, _c: usize, _k: usize) -> Result<Arc<dyn crate::comm::Communicator>, String> {
                Ok(Arc::new(AlienComm))
            }
        }
        let cfg = Arc::new(super::super::config::ParallelConfig { tp: 1, pp: 2, ..Default::default() });
        let ctx = ParCtx {
            cfg,
            rank: 0,
            stage: 0,
            tp_rank: 0,
            tp: Arc::new(AlienComm),
            pp: Arc::new(AlienComm),
            control: Arc::new(AlienComm),
            attn: Arc::new(AlienComm),
            dp: Arc::new(AlienComm),
            ep_tp: Arc::new(AlienComm),
            ep_group: Arc::new(AlienComm),
            gpu: false,
            workers: Mutex::new(Vec::new()),
            caps: Mutex::new(None),
            timings: ParTimings::default(),
            heartbeat_stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            heartbeat: Mutex::new(None),
        };
        let err = ctx.exchange_start(true, false, false, 0x1234, "ours.gguf").unwrap_err();
        assert!(err.contains("different builds") && err.contains("protocol 1"), "{err}");
    }

    /// A rank that loaded a different model file (same build, same protocol) is refused at start with both
    /// identities named, instead of desynchronising in the first collective.
    #[test]
    fn a_different_model_file_refuses_at_start() {
        use std::sync::Arc;
        struct OtherModelComm;
        impl crate::comm::Communicator for OtherModelComm {
            fn rank(&self) -> usize {
                0
            }
            fn size(&self) -> usize {
                2
            }
            fn backend(&self) -> &'static str {
                "other-model"
            }
            fn all_reduce(&self, _d: &mut [f32]) -> Result<(), String> {
                Ok(())
            }
            fn all_gather(&self, send: &[f32], recv: &mut [f32]) -> Result<(), String> {
                // rank 0: us; rank 1: same protocol/caps, a different model identity
                recv[..8].copy_from_slice(&send[..8]);
                recv[8..16].copy_from_slice(&send[..8]);
                recv[12] = f32::from_bits(0xbeefu32);
                recv[13] = f32::from_bits(0xdeadf00du32);
                Ok(())
            }
            fn all_gather_wait(&self, send: &[f32], recv: &mut [f32]) -> Result<(), String> {
                self.all_gather(send, recv)
            }
            fn reduce_scatter(&self, _s: &[f32], _r: &mut [f32]) -> Result<(), String> {
                Ok(())
            }
            fn broadcast(&self, _d: &mut [f32], _root: usize) -> Result<(), String> {
                Ok(())
            }
            fn all_to_all(&self, _s: &[f32], _sc: &[usize], _r: &mut [f32], _rc: &[usize]) -> Result<(), String> {
                Ok(())
            }
            fn send(&self, _d: &[f32], _p: usize) -> Result<(), String> {
                Ok(())
            }
            fn recv(&self, _d: &mut [f32], _p: usize) -> Result<(), String> {
                Ok(())
            }
            fn barrier(&self) -> Result<(), String> {
                Ok(())
            }
            fn broadcast_bytes(&self, _d: &mut Vec<u8>, _root: usize) -> Result<(), String> {
                Ok(())
            }
            fn broadcast_bytes_wait(&self, _d: &mut Vec<u8>, _root: usize) -> Result<(), String> {
                Ok(())
            }
            fn send_bytes(&self, _d: &[u8], _p: usize) -> Result<(), String> {
                Ok(())
            }
            fn recv_bytes(&self, _p: usize) -> Result<Vec<u8>, String> {
                Ok(Vec::new())
            }
            fn exchange_counts(&self, sc: &[usize]) -> Result<Vec<usize>, String> {
                Ok(sc.to_vec())
            }
            fn split(&self, _c: usize, _k: usize) -> Result<Arc<dyn crate::comm::Communicator>, String> {
                Ok(Arc::new(OtherModelComm))
            }
        }
        let cfg = Arc::new(super::super::config::ParallelConfig { tp: 1, pp: 2, ..Default::default() });
        let ctx = ParCtx {
            cfg,
            rank: 0,
            stage: 0,
            tp_rank: 0,
            tp: Arc::new(OtherModelComm),
            pp: Arc::new(OtherModelComm),
            control: Arc::new(OtherModelComm),
            attn: Arc::new(OtherModelComm),
            dp: Arc::new(OtherModelComm),
            ep_tp: Arc::new(OtherModelComm),
            ep_group: Arc::new(OtherModelComm),
            gpu: false,
            workers: Mutex::new(Vec::new()),
            caps: Mutex::new(None),
            timings: ParTimings::default(),
            heartbeat_stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            heartbeat: Mutex::new(None),
        };
        let err = ctx.exchange_start(false, true, false, 0x1234, "ours.gguf").unwrap_err();
        assert!(err.contains("loaded a different model file") && err.contains("rank 1") && err.contains("ours.gguf"), "{err}");
    }

    #[test]
    fn experts_are_dealt_out_contiguously() {
        let ranges: Vec<_> = (0..3).map(|r| ParCtx::expert_range(8, 3, r)).collect();
        assert_eq!(ranges, vec![0..3, 3..6, 6..8]);
        assert_eq!(ParCtx::expert_range(64, 8, 5), 40..48);
    }
}
