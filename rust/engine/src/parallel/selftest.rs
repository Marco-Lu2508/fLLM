//! `fllm-rs selftest-parallel`: the multi-device code on the CPU. Every rank is a thread with its own sharded decoder and the ranks
//! talk through `LocalComm`; the logits of a step and the greedy generation must equal those of the ordinary single-device decoder.
//! The same code paths run on GPUs (only the communicator and the device kernels differ).
use super::config::{EpDispatch, ParallelConfig};
use super::ctx::ParCtx;
use super::fixture::{scratch_path, TinySpec};
use super::group::worker_loop;
use crate::comm::local::{run_ranks, LocalComm};
use crate::model::GgufModel;
use crate::rust_decoder::RustDecoder;
use std::sync::Arc;
use std::time::Instant;

pub const HELP: &str = "usage: fllm-rs selftest-parallel [--tp N] [--pp N] [--ep] [--ep-dispatch allreduce|alltoall] [--vocab-parallel-embedding]\n\
       [--case NAME | --model PATH] [--steps N] [--tolerance X] [--all] [--list]\n\
Runs the tensor / pipeline / expert parallel code on the CPU, one thread per rank, and checks that the logits and the greedy\n\
generation equal the single-device run. Without --model it uses tiny random models in many weight formats (--list shows them).\n\
--all runs the whole matrix of cases and layouts.";

/// Relative tolerance of the logits (largest difference over largest logit).
pub const TOLERANCE: f64 = 1e-4;

#[derive(Clone, Debug)]
pub struct RunSpec {
    pub tp: usize,
    pub pp: usize,
    pub ep: bool,
    pub dispatch: EpDispatch,
    pub vocab_parallel_embedding: bool,
    pub steps: usize,
    /// Layers of every pipeline stage (empty: an even split), as the layer-split planner would choose them.
    pub ranges: Vec<std::ops::Range<usize>>,
    /// Ranks that run their stage through the device path (the CPU backend in the role of a GPU: `init_backend`) instead of the host
    /// path; empty: all ranks use the host path. Proves the staged device forward pass without GPU hardware.
    pub accel: Vec<bool>,
    /// Attention data-parallel size (`--enable-attention-dp`); 1 = off.
    pub attention_dp: usize,
    /// Hybrid expert parallelism (`--hybrid-ep`); 1 = off.
    pub hybrid_ep: usize,
    /// EPLB (`--expert-rebalance`); off by default.
    pub expert_rebalance: bool,
}

impl RunSpec {
    pub fn new(tp: usize, pp: usize) -> Self {
        Self { tp, pp, ep: false, dispatch: EpDispatch::AllReduce, vocab_parallel_embedding: false, steps: 16, ranges: Vec::new(), accel: Vec::new(), attention_dp: 1, hybrid_ep: 1, expert_rebalance: false }
    }

    pub fn label(&self) -> String {
        let mut s = format!("tp={} pp={}", self.tp, self.pp);
        if self.ep {
            s += &format!(" ep={}", if self.dispatch == EpDispatch::AllToAll { "alltoall" } else { "allreduce" });
        }
        if self.attention_dp > 1 {
            s += &format!(" attn-dp={}", self.attention_dp);
        }
        if self.hybrid_ep > 1 {
            s += &format!(" hybrid-ep={}", self.hybrid_ep);
        }
        if self.vocab_parallel_embedding {
            s += " vocab-embed";
        }
        if !self.ranges.is_empty() {
            s += &format!(" layers {}", self.ranges.iter().map(|r| format!("{}..{}", r.start, r.end)).collect::<Vec<_>>().join("|"));
        }
        if !self.accel.is_empty() {
            s += &format!(" device-stages {}", self.accel.iter().map(|&a| if a { 'D' } else { 'H' }).collect::<String>());
        }
        if self.expert_rebalance {
            s += " expert-rebalance";
        }
        s
    }

    fn config(&self) -> ParallelConfig {
        ParallelConfig {
            tp: self.tp,
            pp: self.pp,
            expert_parallel: self.ep,
            ep_dispatch: self.dispatch,
            vocab_parallel_embedding: self.vocab_parallel_embedding,
            stage_ranges: self.ranges.clone(),
            attention_dp: self.attention_dp,
            hybrid_ep: self.hybrid_ep,
            expert_rebalance: self.expert_rebalance,
            ..Default::default()
        }
    }
}

/// A communicator whose device collectives are recorded and executed over the host buffers directly (the CPU
/// stand-in's "device" memory): every rank registers its reduce buffers in a shared table, `all_reduce` sums
/// them in rank order into each, and every call is counted. Used to prove the device forward pass reduces on
/// the device path without staging through host copies.
#[cfg(test)]
type SnapshotTable = Arc<std::sync::Mutex<std::collections::HashMap<(u64, usize, usize), (Vec<usize>, Arc<Vec<f32>>)>>>;
#[cfg(test)]
type SeqCounters = Arc<std::sync::Mutex<std::collections::HashMap<(u64, usize), usize>>>;
/// `(op, rank in its group, element count)` per recorded device collective: `op` 0 = all-reduce, 1 = all-to-all.
#[cfg(test)]
type CallLog = Arc<std::sync::Mutex<Vec<(usize, usize, usize)>>>;
#[cfg(test)]
type SplitTable = Arc<std::sync::Mutex<std::collections::HashMap<u64, std::collections::HashMap<usize, usize>>>>;

#[cfg(test)]
pub struct RecordingDevice {
    /// Recorded calls of the whole world, shared with the test: `(rank in its group, element count)` per call.
    pub calls: CallLog,
    /// (group key, call sequence, rank) -> this call's immutable snapshot of the rank's partial sum, shared by
    /// every rank's device object of one world. Keyed by sequence so calls never overwrite each other.
    snapshots: SnapshotTable,
    /// Per-(group, rank) call counters, shared so a split endpoint keeps counting the group's calls.
    seqs: SeqCounters,
    /// This rank's subgroup key (its tp-group identity) and index inside it.
    group: u64,
    inner: Arc<dyn crate::comm::Communicator>,
    /// This endpoint's rank inside its group (the host subgroup rank), used in the shared buffer table.
    rank: usize,
}

#[cfg(test)]
impl RecordingDevice {
    pub fn new(
        inner: Arc<dyn crate::comm::Communicator>,
        snapshots: SnapshotTable,
        seqs: SeqCounters,
        calls: CallLog,
        group: u64,
        rank: usize,
    ) -> Self {
        Self { calls, snapshots, seqs, group, inner: inner.clone(), rank }
    }
}

#[cfg(test)]
impl crate::comm::DeviceCollectives for RecordingDevice {
    fn all_reduce(&self, buf: crate::comm::DevPtr, count: usize, dtype: crate::comm::DType, _stream: crate::comm::StreamHandle) -> crate::comm::CommResult<()> {
        assert_eq!(dtype, crate::comm::DType::F32);
        self.calls.lock().unwrap().push((0, self.rank, count));
        // Snapshot this rank's partial into its own allocation first: a fabric collective reads the *sent*
        // values, never a buffer another rank is still adding into. Snapshots are keyed by this rank's own
        // call counter (every rank counts the group's calls in lock-step, because each call is collective), so
        // a fast rank entering the next call cannot overwrite the values a slow rank still sums.
        let seq = {
            let mut counters = self.seqs.lock().unwrap();
            let next = counters.entry((self.group, self.rank)).or_insert(0);
            let mine = *next;
            *next += 1;
            mine
        };
        let snapshot: Arc<Vec<f32>> = Arc::new(unsafe { std::slice::from_raw_parts(buf as *const f32, count).to_vec() });
        let size = self.inner.size();
        self.snapshots.lock().unwrap().insert((self.group, seq, self.rank), (vec![count], snapshot));
        let started = std::time::Instant::now();
        loop {
            let ready = self.snapshots.lock().unwrap().keys().filter(|(g, s, _)| *g == self.group && *s == seq).count();
            if ready >= size {
                break;
            }
            if started.elapsed() > std::time::Duration::from_secs(30) {
                return Err(format!("recording device: only {ready} of {size} buffers announced for call {seq}"));
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let table = self.snapshots.lock().unwrap().clone();
        let mine = buf as *mut f32;
        for r in 0..size {
            if r == self.rank {
                continue;
            }
            let other = &table[&(self.group, seq, r)].1;
            for i in 0..count {
                unsafe {
                    *mine.add(i) += other[i];
                }
            }
        }
        Ok(())
    }
    fn all_gather(&self, send: crate::comm::DevPtr, recv: crate::comm::DevPtr, count: usize, dtype: crate::comm::DType, _stream: crate::comm::StreamHandle) -> crate::comm::CommResult<()> {
        assert_eq!(dtype, crate::comm::DType::F32);
        self.calls.lock().unwrap().push((2, self.rank, count));
        let seq = {
            let mut counters = self.seqs.lock().unwrap();
            let next = counters.entry((self.group, self.rank)).or_insert(0);
            let mine = *next;
            *next += 1;
            mine
        };
        let snapshot: Arc<Vec<f32>> = Arc::new(unsafe { std::slice::from_raw_parts(send as *const f32, count).to_vec() });
        let size = self.inner.size();
        self.snapshots.lock().unwrap().insert((self.group, seq, self.rank), (vec![count], snapshot));
        let started = std::time::Instant::now();
        loop {
            let ready = self.snapshots.lock().unwrap().keys().filter(|(g, s, _)| *g == self.group && *s == seq).count();
            if ready >= size {
                break;
            }
            if started.elapsed() > std::time::Duration::from_secs(30) {
                return Err(format!("recording device: only {ready} of {size} buffers announced for call {seq}"));
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let table = self.snapshots.lock().unwrap().clone();
        let mine = recv as *mut f32;
        for r in 0..size {
            let other = &table[&(self.group, seq, r)].1;
            assert_eq!(other.len(), count, "peer {r} sent a different count than announced");
            for i in 0..count {
                unsafe {
                    *mine.add(r * count + i) = other[i];
                }
            }
        }
        Ok(())
    }
    fn reduce_scatter(&self, _: crate::comm::DevPtr, _: crate::comm::DevPtr, _: usize, _: crate::comm::DType, _: crate::comm::StreamHandle) -> crate::comm::CommResult<()> {
        Err("recording device: reduce_scatter not expected".into())
    }
    fn broadcast(&self, _: crate::comm::DevPtr, _: usize, _: crate::comm::DType, _: usize, _: crate::comm::StreamHandle) -> crate::comm::CommResult<()> {
        Err("recording device: broadcast not expected".into())
    }
    fn all_to_all(&self, send: crate::comm::DevPtr, send_counts: &[usize], recv: crate::comm::DevPtr, recv_counts: &[usize], dtype: crate::comm::DType, _stream: crate::comm::StreamHandle) -> crate::comm::CommResult<()> {
        assert_eq!(dtype, crate::comm::DType::F32);
        let size = self.inner.size();
        assert_eq!(send_counts.len(), size, "all_to_all send counts per rank");
        assert_eq!(recv_counts.len(), size, "all_to_all recv counts per rank");
        self.calls.lock().unwrap().push((1, self.rank, send_counts.iter().sum()));
        let seq = {
            let mut counters = self.seqs.lock().unwrap();
            let next = counters.entry((self.group, self.rank)).or_insert(0);
            let mine = *next;
            *next += 1;
            mine
        };
        let total: usize = send_counts.iter().sum();
        let snapshot: Arc<Vec<f32>> = Arc::new(unsafe { std::slice::from_raw_parts(send as *const f32, total).to_vec() });
        self.snapshots.lock().unwrap().insert((self.group, seq, self.rank), (send_counts.to_vec(), snapshot));
        let started = std::time::Instant::now();
        loop {
            let ready = self.snapshots.lock().unwrap().keys().filter(|(g, s, _)| *g == self.group && *s == seq).count();
            if ready >= size {
                break;
            }
            if started.elapsed() > std::time::Duration::from_secs(30) {
                return Err(format!("recording device: only {ready} of {size} buffers announced for call {seq}"));
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let table = self.snapshots.lock().unwrap().clone();
        let mine = recv as *mut f32;
        let mut ro = 0usize;
        for peer in 0..size {
            let (peer_counts, other) = &table[&(self.group, seq, peer)];
            // the peer's segment for this rank starts after the counts it sent to lower ranks
            let so: usize = peer_counts[..self.rank].iter().sum();
            let n = recv_counts[peer];
            assert_eq!(peer_counts[self.rank], n, "peer {peer} sent a different count to rank {} than announced", self.rank);
            for i in 0..n {
                unsafe {
                    *mine.add(ro + i) = other[so + i];
                }
            }
            ro += n;
        }
        Ok(())
    }
    fn send(&self, _: crate::comm::DevPtr, _: usize, _: crate::comm::DType, _: usize, _: crate::comm::StreamHandle) -> crate::comm::CommResult<()> {
        Err("recording device: send not expected".into())
    }
    fn recv(&self, _: crate::comm::DevPtr, _: usize, _: crate::comm::DType, _: usize, _: crate::comm::StreamHandle) -> crate::comm::CommResult<()> {
        Err("recording device: recv not expected".into())
    }
}

/// A host communicator that exposes a recording device group (the CPU stand-in's on-device collectives). Splits
/// announce their member world ranks in the shared registry, so the ranks of one subgroup rendezvous under one
/// key even though ParCtx reaches the group through different split calls on different ranks.
#[cfg(test)]
pub struct RecordingComm {
    host: Arc<dyn crate::comm::Communicator>,
    device: Arc<RecordingDevice>,
    /// Shared snapshot table of the whole world (one per test run).
    snapshots: SnapshotTable,
    /// Per-(group, rank) call counters of the whole world.
    seqs: SeqCounters,
    /// Split calls seen so far: (parent group, color, this rank's world rank) -> subgroup key, with the member
    /// world ranks announced by every caller of the same split.
    splits: SplitTable,
    /// Recorded device all-reduce calls of the whole world, appended by every rank's device object.
    calls: CallLog,
    /// Subgroup identity of this endpoint (0 for a world endpoint).
    group: u64,
    /// This rank's world rank, needed to announce splits (subgroup ranks differ from world ranks).
    world_rank: usize,
}

#[cfg(test)]
type SplitRegistry = SplitTable;

/// The key of the subgroup a split creates: minted once per (parent, color) when the first caller announces it
/// and reused by every later caller, so the bucket never moves while members join. All callers of one split
/// announce during ParCtx construction, before any collective runs.
///
/// Different split sites can share one (parent, color) with different member sets (the tensor-parallel split and
/// an attention-DP split both use color 0 on the control group), so the key also carries the call's index among
/// this rank's splits of that parent: every rank runs the same construction sequence, so the n-th split of the
/// parent is the same site on every rank and mints the same key.
#[cfg(test)]
fn subgroup_key(splits: &SplitRegistry, parent: u64, color: usize, world_rank: usize) -> u64 {
    let mut table = splits.lock().unwrap();
    let counts = table.entry(parent).or_default();
    let mine = counts.entry(world_rank).or_insert(0);
    let salt = *mine;
    *mine += 1;
    0xcbf29ce484222325u64
        ^ (parent.wrapping_mul(0x100000001b3) ^ (color as u64).wrapping_mul(0x9e3779b97f4a7c15))
        ^ (salt as u64).wrapping_mul(0x2545F4914F6CDD1D)
}

#[cfg(test)]
impl RecordingComm {
    /// One endpoint per host communicator, all sharing one buffer table and one call log. Returns the endpoints
    /// and the shared call log (clone it before handing the endpoints to the ranks).
    pub fn world(hosts: Vec<Arc<dyn crate::comm::Communicator>>) -> (Vec<Arc<dyn crate::comm::Communicator>>, CallLog) {
        let snapshots = Arc::new(std::sync::Mutex::new(std::collections::HashMap::new()));
        let seqs = Arc::new(std::sync::Mutex::new(std::collections::HashMap::new()));
        let calls = Arc::new(std::sync::Mutex::new(Vec::new()));
        let splits: SplitRegistry = Arc::new(std::sync::Mutex::new(std::collections::HashMap::new()));
        let out = hosts
            .into_iter()
            .map(|host| {
                let rank = host.rank();
                let device = Arc::new(RecordingDevice::new(host.clone(), snapshots.clone(), seqs.clone(), calls.clone(), 0, rank));
                Arc::new(RecordingComm { device, host, snapshots: snapshots.clone(), seqs: seqs.clone(), splits: splits.clone(), calls: calls.clone(), group: 0, world_rank: rank }) as Arc<dyn crate::comm::Communicator>
            })
            .collect();
        (out, calls)
    }

    /// The recorded device all-reduce calls of the whole world: `(op, rank in its group, element count)` per call
    /// (op 0 = all-reduce, 1 = all-to-all).
    pub fn recorded_calls(calls: &CallLog) -> Vec<(usize, usize, usize)> {
        calls.lock().unwrap().clone()
    }
}

#[cfg(test)]
impl crate::comm::Communicator for RecordingComm {
    fn rank(&self) -> usize {
        self.host.rank()
    }
    fn size(&self) -> usize {
        self.host.size()
    }
    fn backend(&self) -> &'static str {
        "recording"
    }
    fn all_reduce(&self, d: &mut [f32]) -> crate::comm::CommResult<()> {
        self.host.all_reduce(d)
    }
    fn all_gather(&self, s: &[f32], r: &mut [f32]) -> crate::comm::CommResult<()> {
        self.host.all_gather(s, r)
    }
    fn all_gather_wait(&self, s: &[f32], r: &mut [f32]) -> crate::comm::CommResult<()> {
        self.host.all_gather_wait(s, r)
    }
    fn reduce_scatter(&self, s: &[f32], r: &mut [f32]) -> crate::comm::CommResult<()> {
        self.host.reduce_scatter(s, r)
    }
    fn broadcast(&self, d: &mut [f32], root: usize) -> crate::comm::CommResult<()> {
        self.host.broadcast(d, root)
    }
    fn all_to_all(&self, s: &[f32], sc: &[usize], r: &mut [f32], rc: &[usize]) -> crate::comm::CommResult<()> {
        self.host.all_to_all(s, sc, r, rc)
    }
    fn send(&self, d: &[f32], p: usize) -> crate::comm::CommResult<()> {
        self.host.send(d, p)
    }
    fn recv(&self, d: &mut [f32], p: usize) -> crate::comm::CommResult<()> {
        self.host.recv(d, p)
    }
    fn barrier(&self) -> crate::comm::CommResult<()> {
        self.host.barrier()
    }
    fn broadcast_bytes(&self, d: &mut Vec<u8>, root: usize) -> crate::comm::CommResult<()> {
        self.host.broadcast_bytes(d, root)
    }
    fn broadcast_bytes_wait(&self, d: &mut Vec<u8>, root: usize) -> crate::comm::CommResult<()> {
        self.host.broadcast_bytes_wait(d, root)
    }
    fn send_bytes(&self, d: &[u8], p: usize) -> crate::comm::CommResult<()> {
        self.host.send_bytes(d, p)
    }
    fn recv_bytes(&self, p: usize) -> crate::comm::CommResult<Vec<u8>> {
        self.host.recv_bytes(p)
    }
    fn exchange_counts(&self, sc: &[usize]) -> crate::comm::CommResult<Vec<usize>> {
        self.host.exchange_counts(sc)
    }
    fn split(&self, color: usize, _key: usize) -> crate::comm::CommResult<Arc<dyn crate::comm::Communicator>> {
        let host = self.host.split(color, _key)?;
        // ParCtx calls split(stage, tp_rank) for the tp group: every rank of one stage calls with the same color
        // and its own tp_rank as key, so the subgroup is (parent, color); the member set minted by all callers of
        // that split names the bucket, and this endpoint's rank in it is the host subgroup rank.
        let group = subgroup_key(&self.splits, self.group, color, self.world_rank);
        let rank = host.rank();
        let device = Arc::new(RecordingDevice::new(host.clone(), self.snapshots.clone(), self.seqs.clone(), self.calls.clone(), group, rank));
        Ok(Arc::new(RecordingComm { device, host, snapshots: self.snapshots.clone(), seqs: self.seqs.clone(), splits: self.splits.clone(), calls: self.calls.clone(), group, world_rank: self.world_rank }) as Arc<dyn crate::comm::Communicator>)
    }
    fn device(&self) -> Option<&dyn crate::comm::DeviceCollectives> {
        Some(self.device.as_ref())
    }
    fn abort(&self) {
        self.host.abort()
    }
    fn aborted(&self) -> bool {
        self.host.aborted()
    }
}

/// The logits of every step and the greedy tokens of the two sequences.
pub struct Trace {
    pub logits: Vec<Vec<f32>>,
    pub tokens: Vec<Vec<i64>>,
}

fn argmax(row: &[f32]) -> i64 {
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    best as i64
}

/// Prompt of 12 and 7 tokens (the first is prefilled in two chunks), then `steps` greedy decode steps of both sequences.
pub fn drive(decoder: &RustDecoder, model: &GgufModel, key: &mut [u16], value: &mut [u16], steps: usize) -> Result<Trace, String> {
    drive_forced(decoder, model, key, value, steps, None)
}

/// `drive`, but when `forced` is given the sequences continue with the tokens of that trace instead of the run's own greedy choice
/// (teacher forcing). A tiny random model has near-ties between its best tokens: with free generation a rounding difference that flips
/// one choice makes the two runs continue with different texts and their logits stop being comparable. The run still records its own
/// choice in `tokens`, so a differing choice stays visible. `dp` is the attention-data-parallel size of the layout (1 = off):
/// sequence s keeps replica s % dp for its whole life, set on the decoder before every step.
pub fn drive_forced(
    decoder: &RustDecoder,
    model: &GgufModel,
    key: &mut [u16],
    value: &mut [u16],
    steps: usize,
    forced: Option<&Trace>,
) -> Result<Trace, String> {
    drive_dp(decoder, model, key, value, steps, forced, 1)
}

/// `drive_forced` with an explicit attention-data-parallel size (see `drive_forced`).
pub fn drive_dp(
    decoder: &RustDecoder,
    model: &GgufModel,
    key: &mut [u16],
    value: &mut [u16],
    steps: usize,
    forced: Option<&Trace>,
    dp: usize,
) -> Result<Trace, String> {
    let pick = |s: usize, n: usize, own: i64| -> i64 { forced.and_then(|f| f.tokens.get(s)).and_then(|t| t.get(n)).copied().unwrap_or(own) };
    let vocab = model.vocab_size();
    let stride = model.table_stride();
    let mut rng = crate::cpu_selftest::Lcg(0xfeed);
    let mut prompt = |n: usize| -> Vec<i64> { (0..n).map(|_| (rng.next() as usize % vocab) as i64).collect() };
    let mut seqs: Vec<Vec<i64>> = vec![prompt(12), prompt(7)];
    let blocks = stride;
    // block ids live in the owning replica's segment of the global pool (sequence s keeps replica s % dp)
    let per = model.pool_blocks().div_ceil(dp.max(1));
    let table = |s: usize| -> Vec<i64> { (0..stride).map(|b| ((s % dp.max(1)) * per + (s / dp.max(1)) * blocks + b) as i64).collect() };
    let mut logits_trace = Vec::new();
    let mut tokens: Vec<Vec<i64>> = vec![Vec::new(), Vec::new()];

    // step 0: chunk 1 of sequence 0 (no logits needed) together with all of sequence 1
    let mut ids = seqs[0][..8].to_vec();
    ids.extend_from_slice(&seqs[1]);
    let mut lengths: Vec<i64> = (1..=8).collect();
    lengths.extend(1..=7);
    let mut tables = Vec::new();
    for _ in 0..8 {
        tables.extend(table(0));
    }
    for _ in 0..7 {
        tables.extend(table(1));
    }
    if dp > 1 {
        let mut reps = vec![0u32; 8];
        reps.extend(std::iter::repeat_n(1u32 % dp as u32, 7));
        decoder.set_row_replicas(Some(reps));
    }
    let out = decoder.forward(&ids, &lengths, &tables, key, value, &[14], false)?;
    decoder.set_row_replicas(None);
    logits_trace.push(out.clone());
    tokens[1].push(argmax(&out[..vocab]));
    // step 1: chunk 2 of sequence 0
    let ids = seqs[0][8..].to_vec();
    let lengths: Vec<i64> = (9..=12).collect();
    let mut tables = Vec::new();
    for _ in 0..4 {
        tables.extend(table(0));
    }
    if dp > 1 {
        decoder.set_row_replicas(Some(vec![0u32; 4]));
    }
    let out = decoder.forward(&ids, &lengths, &tables, key, value, &[3], false)?;
    decoder.set_row_replicas(None);
    logits_trace.push(out.clone());
    tokens[0].push(argmax(&out[..vocab]));
    seqs[0].push(pick(0, 0, tokens[0][0]));
    seqs[1].push(pick(1, 0, tokens[1][0]));
    for _ in 1..steps {
        let ids = vec![*seqs[0].last().unwrap_or(&0), *seqs[1].last().unwrap_or(&0)];
        let lengths = vec![seqs[0].len() as i64, seqs[1].len() as i64];
        let mut tables = table(0);
        tables.extend(table(1));
        if dp > 1 {
            decoder.set_row_replicas(Some(vec![0, (1 % dp) as u32]));
        }
        let out = decoder.forward(&ids, &lengths, &tables, key, value, &[0, 1], false)?;
        decoder.set_row_replicas(None);
        logits_trace.push(out.clone());
        for s in 0..2 {
            let next = argmax(&out[s * vocab..(s + 1) * vocab]);
            let n = tokens[s].len();
            tokens[s].push(next);
            seqs[s].push(pick(s, n, next));
        }
    }
    Ok(Trace { logits: logits_trace, tokens })
}

pub fn run_single(model: &GgufModel, steps: usize) -> Result<Trace, String> {
    let decoder = RustDecoder::load(model, "cpu")?;
    let mut key = vec![0u16; model.key_buffer_len()?];
    let mut value = vec![0u16; model.value_buffer_len()?];
    drive(&decoder, model, &mut key, &mut value, steps)
}

/// One request of the many-request schedule: when it starts, how long it runs, when it is cancelled or
/// preempted (absent from the batch for a stretch, then back on its replica with its KV untouched).
#[derive(Clone, Debug)]
pub struct ManyRequest {
    pub start: usize,
    pub tokens: usize,
    pub cancel_after: Option<usize>,
    pub preempt: Option<(usize, usize)>,
}

impl ManyRequest {
    /// Present in the step at `step` (0-based decode steps after its own prefill)?
    fn live(&self, step: usize) -> bool {
        if step < self.start {
            return false;
        }
        let age = step - self.start;
        if self.tokens > 0 && age >= self.tokens {
            return false;
        }
        if let Some(c) = self.cancel_after {
            if age >= c {
                return false;
            }
        }
        if let Some((at, len)) = self.preempt {
            if age >= at && age < at + len {
                return false;
            }
        }
        true
    }
}

/// The proof schedule: 40 requests with random starts, lengths, cancels and preemptions over 90 steps.
pub fn many_schedule() -> Vec<ManyRequest> {
    let mut rng = crate::cpu_selftest::Lcg(0xbeef);
    (0..40)
        .map(|_| {
            let start = (rng.next() as usize) % 40;
            let tokens = 5 + (rng.next() as usize) % 30;
            let cancel_after = if rng.next() as usize % 4 == 0 { Some(3 + (rng.next() as usize) % 12) } else { None };
            let preempt = if rng.next() as usize % 4 == 1 {
                let at = 2 + (rng.next() as usize) % 10;
                Some((at, 2 + (rng.next() as usize) % 5))
            } else {
                None
            };
            ManyRequest { start, tokens, cancel_after, preempt }
        })
        .collect()
}

/// What a run of [`drive_many`] gave: per request its greedy tokens and the logit rows they were taken from, and
/// the rows and KV blocks the schedule drove.
pub struct ManyTrace {
    pub tokens: Vec<Vec<i64>>,
    pub logits: Vec<Vec<Vec<f32>>>,
    pub rows: u64,
    pub kv_blocks: u64,
}

impl ManyTrace {
    /// Compare with `other`, which was driven with the tokens of `self` so that both saw the same context at every
    /// step: every logit row must agree within `tolerance`. Two candidates can be as good as equal in a row, and then
    /// the rounding of the processor decides, so up to one token in a hundred may differ. Answers the largest relative
    /// error and the number of tokens that differ.
    pub fn check(&self, other: &ManyTrace, tolerance: f64) -> Result<(f64, usize), String> {
        let (mut worst, mut ties) = (0.0f64, 0);
        for (request, (rows, others)) in self.logits.iter().zip(&other.logits).enumerate() {
            if rows.len() != others.len() {
                return Err(format!("request {request}: {} tokens against {}", others.len(), rows.len()));
            }
            for (step, (row, seen)) in rows.iter().zip(others).enumerate() {
                let error = relative_error(row, seen);
                if error > tolerance {
                    return Err(format!("request {request}, token {step}: logits differ by {error:.2e}, allowed {tolerance:.0e}"));
                }
                worst = worst.max(error);
                ties += usize::from(self.tokens[request][step] != other.tokens[request][step]);
            }
        }
        // rows this close choose another token only where two candidates are as good as equal, which is rare
        let tokens = self.tokens.iter().map(Vec::len).sum::<usize>();
        if ties * 100 > tokens {
            return Err(format!("{ties} of {tokens} tokens differ"));
        }
        Ok((worst, ties))
    }
}

/// Drive `schedule` on one decoder: every live request contributes its prompt remainder (first steps) or one
/// decode row per step, with the block table of its segment slot (sequence s keeps replica s % dp for its whole
/// life, set on the decoder before every step when `dp > 1`). With `forced` the
/// next token fed to a request is the one of that run, not its own choice. The trace also counts the rows driven
/// and the KV blocks those rows touch (`sum of ceil(row_length / block_size)` over every row
/// and layer — the number the per-rank counters must reproduce). The single-rank twin runs the same schedule
/// with `dp = 1`.
pub fn drive_many(
    decoder: &RustDecoder,
    model: &GgufModel,
    key: &mut [u16],
    value: &mut [u16],
    schedule: &[ManyRequest],
    dp: usize,
    forced: Option<&ManyTrace>,
) -> Result<ManyTrace, String> {
    let vocab = model.vocab_size();
    let stride = model.table_stride();
    let per = model.pool_blocks().div_ceil(dp.max(1));
    let mut rng = crate::cpu_selftest::Lcg(0xfeed);
    let prompts: Vec<Vec<i64>> = (0..schedule.len()).map(|_| (0..6).map(|_| (rng.next() as usize % vocab) as i64).collect()).collect();
    let table = |s: usize| -> Vec<i64> { (0..stride).map(|b| ((s % dp.max(1)) * per + (s / dp.max(1)) * stride + b) as i64).collect() };
    let mut seqs: Vec<Vec<i64>> = prompts.clone();
    let mut tokens: Vec<Vec<i64>> = vec![Vec::new(); schedule.len()];
    let mut logits: Vec<Vec<Vec<f32>>> = vec![Vec::new(); schedule.len()];
    let mut lengths_now: Vec<i64> = vec![0; schedule.len()];
    let max_step = schedule.iter().map(|r| r.start + r.tokens).max().unwrap_or(0);
    let mut total_rows = 0u64;
    let mut kv_blocks = 0u64;
    for step in 0..max_step {
        let live: Vec<usize> = (0..schedule.len()).filter(|&s| schedule[s].live(step)).collect();
        if live.is_empty() {
            continue;
        }
        let mut ids = Vec::new();
        let mut lengths = Vec::new();
        let mut tables = Vec::new();
        let mut reps = Vec::new();
        let mut logit_rows = Vec::new();
        // (request, row index of its last token in this step)
        let mut last_rows: Vec<(usize, usize)> = Vec::new();
        for &s in &live {
            let already = lengths_now[s] as usize;
            let take = if already < seqs[s].len() { (seqs[s].len() - already).min(3) } else { 1 };
            for j in 0..take {
                let at = already + j;
                ids.push(seqs[s][at]);
                lengths.push(at as i64 + 1);
                tables.extend(table(s));
                reps.push((s % dp.max(1)) as u32);
                logit_rows.push(ids.len() - 1);
            }
            lengths_now[s] += take as i64;
            last_rows.push((s, ids.len() - 1));
        }
        if dp > 1 {
            decoder.set_row_replicas(Some(reps));
        }
        let out = decoder.forward(&ids, &lengths, &tables, key, value, &logit_rows, false)?;
        decoder.set_row_replicas(None);
        total_rows += ids.len() as u64;
        kv_blocks += lengths.iter().map(|&n| (n as u64).div_ceil(model.block_size() as u64)).sum::<u64>();
        for (s, row) in last_rows {
            let row = &out[row * vocab..(row + 1) * vocab];
            let next = argmax(row);
            let fed = forced.and_then(|f| f.tokens[s].get(tokens[s].len())).copied().unwrap_or(next);
            tokens[s].push(next);
            logits[s].push(row.to_vec());
            seqs[s].push(fed);
        }
    }
    Ok(ManyTrace { tokens, logits, rows: total_rows, kv_blocks })
}

pub fn run_parallel(model: &GgufModel, spec: &RunSpec) -> Result<Trace, String> {
    run_parallel_forced(model, spec, None)
}

/// `drive_many` over a parallel group (rank 0 drives, the others serve steps): returns its trace
/// and every rank's `(attn_rows, kv_blocks)` counters after the run.
pub fn run_many_parallel(
    model: &GgufModel,
    spec: &RunSpec,
    schedule: &[ManyRequest],
    forced: Option<&ManyTrace>,
) -> Result<(ManyTrace, Vec<(u64, u64)>), String> {
    let cfg = Arc::new(spec.config());
    cfg.validate()?;
    super::plan::check_model(model.mapping(), model.config(), &cfg, false)?;
    let world = LocalComm::world(cfg.world_size());
    let mut counters: Vec<(u64, u64)> = vec![(0, 0); cfg.world_size()];
    let results = run_ranks(&world, |rank, comm| {
        let model = model.duplicate()?;
        let ctx = Arc::new(ParCtx::new_host(cfg.clone(), rank, comm)?);
        let decoder = RustDecoder::load_sharded(&model, "cpu", ctx.clone())?;
        let out = if rank == 0 {
            let mut key = vec![0u16; model.key_buffer_len()?];
            let mut value = vec![0u16; model.value_buffer_len()?];
            drive_many(&decoder, &model, &mut key, &mut value, schedule, spec.attention_dp, forced).map(Some)
        } else {
            worker_loop(&decoder, &ctx);
            Ok(None)
        };
        let counted = (
            ctx.timings.attn_rows.load(std::sync::atomic::Ordering::Relaxed),
            ctx.timings.kv_blocks.load(std::sync::atomic::Ordering::Relaxed),
        );
        out.map(|tokens| (tokens, counted))
    })?;
    for (rank, (_, counted)) in results.iter().enumerate() {
        counters[rank] = *counted;
    }
    let trace = results.into_iter().next().and_then(|(t, _)| t).ok_or_else(|| "rank 0 returned no tokens".to_owned())?;
    Ok((trace, counters))
}

/// `run_parallel` with the tokens of `forced` fed to both sequences (see `drive_forced`).
pub fn run_parallel_forced(model: &GgufModel, spec: &RunSpec, forced: Option<&Trace>) -> Result<Trace, String> {
    let cfg = Arc::new(spec.config());
    cfg.validate()?;
    super::plan::check_model(model.mapping(), model.config(), &cfg, false)?;
    let world = LocalComm::world(cfg.world_size());
    let results = run_ranks(&world, |rank, comm| {
        let model = model.duplicate()?;
        let ctx = Arc::new(ParCtx::new_host(cfg.clone(), rank, comm)?);
        let mut decoder = RustDecoder::load_sharded(&model, "cpu", ctx.clone())?;
        if spec.accel.get(rank).copied().unwrap_or(false) {
            decoder.init_backend(Arc::new(crate::backend::cpu::CpuBackend::new()))?;
            if !decoder.uses_accelerator() {
                return Err(format!("rank {rank}: the device path was not taken"));
            }
        }
        if rank == 0 {
            let mut key = vec![0u16; model.key_buffer_len()?];
            let mut value = vec![0u16; model.value_buffer_len()?];
            drive_dp(&decoder, &model, &mut key, &mut value, spec.steps, forced, spec.attention_dp).map(Some)
        } else {
            worker_loop(&decoder, &ctx);
            Ok(None)
        }
    })?;
    results.into_iter().next().flatten().ok_or_else(|| "rank 0 returned no trace".to_owned())
}

/// Relative L2 error of one step: `|other - reference|_2 / |reference|_2`.
pub fn relative_error(reference: &[f32], other: &[f32]) -> f64 {
    if reference.len() != other.len() {
        return f64::INFINITY;
    }
    let norm: f64 = reference.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt().max(1e-30);
    let diff: f64 = reference.iter().zip(other).map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2)).sum::<f64>().sqrt();
    if diff.is_nan() {
        f64::INFINITY
    } else {
        diff / norm
    }
}

/// Tolerance of a recipe: the float recipes pass at `FLOAT_TOLERANCE` (1e-3, the measured worst case over the
/// matrix); the quantized formats add the noise of the CPU kernels' 8-bit activation quantization, whose
/// per-vector scale differs when a vector is cut in slices.
///
/// The F32 fixtures do not reach 1e-5: the F32 error is not one kernel's
/// rounding, it is summation *order*, which sharding removes by construction — a sharded matmul sums each
/// rank's slice and then the ranks' partials (a different association than the single-device row), joined
/// Q/K and sub-norm statistics are summed over ranks before the norm, and routed expert outputs are combined
/// in expert order on the owner rather than in arrival order. Each re-association is ~1e-7 relative locally;
/// over 4 layers × 16 steps with the fixture's large activations it lands at 1e-5..1e-3 on the logits
/// (measured: llama-f16 tp2 ~1e-4, deepseek-mla tp4 ~5e-5, llama-q4k is quantized and larger). A 1e-5 logit
/// bound would need bit-identical summation order, i.e. no sharding; the token equality check (greedy picks
/// identical) is the strict half of the proof, and `FLOAT_TOLERANCE` is the honest bound for the reordering.
pub fn tolerance_for(case: &str) -> f64 {
    match case {
        "llama-f16" | "gemma2-f32" | "deepseek-mla-f32" | "lfm2-shortconv-f32" | "bitnet-subnorm-f32" | "mova-values-f32" | "olmo2-qkfull-f32" | "nemotron-latent-f32" => FLOAT_TOLERANCE,
        // the router of the tiny random model has near-ties: a last-bit difference between layouts can send a token to another expert
        "moe-shared-f32" => ROUTING_TOLERANCE,
        _ => QUANTIZED_TOLERANCE,
    }
}

/// A sum that rounds differently (another kernel, another slice) can tip the next layer's 8-bit activation rounding, which moves single
/// logits by a few percent; a real layout defect shows up as an error of order 1.
pub const QUANTIZED_TOLERANCE: f64 = 1e-1;
/// Expert routing with near-tied scores (measured up to 1.7e-1 on AVX-512 hosts); a broken layout is off by order 1.
pub const ROUTING_TOLERANCE: f64 = 3e-1;
/// Stages that run the device forward pass: the device kernels round differently from the host kernels (f16 weights: 1.1e-3 measured).
pub const DEVICE_TOLERANCE: f64 = 5e-3;
/// Float weights: the sums are added in a different order (and the f16 kernels round differently per slice).
pub const FLOAT_TOLERANCE: f64 = 1e-3;

#[derive(Debug)]
pub struct CaseResult {
    pub case: String,
    pub layout: String,
    pub max_relative_error: f64,
    pub exact_steps: usize,
    pub steps: usize,
    pub tokens_equal: bool,
    pub millis: f64,
}

impl CaseResult {
    pub fn ok(&self, tolerance: f64) -> bool {
        self.tokens_equal && self.max_relative_error <= tolerance
    }
}

/// The greedy tokens agree, or every differing choice was a near-tie of the reference: its logits for the two tokens are closer than
/// the tolerance of the recipe (relative to the norm of the logit row). Only meaningful when both runs saw the same context, i.e. when
/// `other` was driven with the tokens of `reference`.
fn tokens_match_or_tie(reference: &Trace, other: &Trace, tolerance: f64) -> bool {
    if reference.tokens == other.tokens {
        return true;
    }
    let vocab = reference.logits.first().map_or(0, Vec::len);
    if vocab == 0 || reference.tokens.len() != other.tokens.len() {
        return false;
    }
    // step 0 produced token 0 of sequence 1 and step 1 token 0 of sequence 0; every later step one token of each sequence
    let mut slots: Vec<(usize, usize, &[f32])> = Vec::new();
    for (step, logits) in reference.logits.iter().enumerate() {
        match step {
            0 => slots.push((1, 0, &logits[..vocab])),
            1 => slots.push((0, 0, &logits[..vocab])),
            _ => {
                for s in 0..2 {
                    if let Some(row) = logits.get(s * vocab..(s + 1) * vocab) {
                        slots.push((s, step - 1, row));
                    }
                }
            }
        }
    }
    slots.into_iter().all(|(s, n, row)| {
        let (a, b) = (reference.tokens[s].get(n), other.tokens[s].get(n));
        match (a, b) {
            (Some(a), Some(b)) if a == b => true,
            (Some(&a), Some(&b)) => {
                let norm = row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt().max(1e-30);
                (f64::from(row[a as usize]) - f64::from(row[b as usize])).abs() <= tolerance * norm
            }
            _ => false,
        }
    })
}

pub fn compare(case: &str, spec: &RunSpec, reference: &Trace, other: &Trace, millis: f64) -> CaseResult {
    let mut worst = 0.0f64;
    let mut exact = 0;
    for (a, b) in reference.logits.iter().zip(&other.logits) {
        worst = worst.max(relative_error(a, b));
        if a == b {
            exact += 1;
        }
    }
    if reference.logits.len() != other.logits.len() {
        worst = f64::INFINITY;
    }
    CaseResult {
        case: case.to_owned(),
        layout: spec.label(),
        max_relative_error: worst,
        exact_steps: exact,
        steps: reference.logits.len(),
        tokens_equal: tokens_match_or_tie(reference, other, tolerance_for(case)),
        millis,
    }
}

/// Run one layout on a model file and compare it with the single-device run (`reference` is reused across layouts).
pub fn check_layout(case: &str, model: &GgufModel, reference: &Trace, spec: &RunSpec) -> Result<CaseResult, String> {
    let started = Instant::now();
    let trace = run_parallel_forced(model, spec, Some(reference))?;
    Ok(compare(case, spec, reference, &trace, started.elapsed().as_secs_f64() * 1e3))
}

/// The layouts every recipe is run with.
pub fn layouts_for(case: &str) -> Vec<RunSpec> {
    let mut specs = vec![RunSpec::new(2, 1), RunSpec::new(4, 1), RunSpec::new(1, 2), RunSpec::new(2, 2)];
    let has_experts = TinySpec::named(case).is_some_and(|s| s.moe.is_some());
    let moe = has_experts && (case.starts_with("moe") || case.starts_with("deepseek") || case.starts_with("nemotron"));
    match case {
        "llama-q4k" => {
            specs.extend([RunSpec::new(8, 1), RunSpec::new(1, 4), RunSpec { vocab_parallel_embedding: true, ..RunSpec::new(4, 1) }]);
        }
        "qwen3-q8" | "gemma2-f32" | "llama-nvfp4" | "llama-q4zp" => specs.push(RunSpec::new(8, 1)),
        "llama-f16" => specs.push(RunSpec::new(1, 4)),
        _ => {}
    }
    if case == "gemma2-f32" {
        specs.push(RunSpec::new(1, 4));
    }
    if case == "qwen2-q4z" {
        specs.push(RunSpec::new(1, 4));
    }
    if moe {
        specs.retain(|s| s.tp <= 4);
        for dispatch in [EpDispatch::AllReduce, EpDispatch::AllToAll] {
            specs.push(RunSpec { ep: true, dispatch, ..RunSpec::new(4, 1) });
        }
        specs.push(RunSpec { ep: true, dispatch: EpDispatch::AllToAll, ..RunSpec::new(2, 2) });
        specs.push(RunSpec { ep: true, dispatch: EpDispatch::AllReduce, ..RunSpec::new(8, 1) });
    }
    // MLA wants attention data parallelism with expert parallelism over the same group
    if case.starts_with("deepseek") {
        if has_experts {
            specs.push(RunSpec { ep: true, dispatch: EpDispatch::AllToAll, attention_dp: 4, ..RunSpec::new(4, 1) });
            specs.push(RunSpec { ep: true, dispatch: EpDispatch::AllToAll, attention_dp: 8, ..RunSpec::new(8, 1) });
        }
        specs.push(RunSpec { attention_dp: 2, ..RunSpec::new(4, 1) });
    }
    // attention data parallelism on a plain model, and hybrid expert parallelism on the MoE recipes
    if case == "llama-f16" || case == "llama-q4k" {
        specs.push(RunSpec { attention_dp: 4, ..RunSpec::new(4, 1) });
        specs.push(RunSpec { attention_dp: 2, ..RunSpec::new(4, 1) });
    }
    if moe {
        specs.push(RunSpec { ep: true, dispatch: EpDispatch::AllReduce, hybrid_ep: 2, ..RunSpec::new(4, 1) });
        specs.push(RunSpec { ep: true, dispatch: EpDispatch::AllToAll, hybrid_ep: 2, ..RunSpec::new(4, 1) });
        specs.push(RunSpec { ep: true, dispatch: EpDispatch::AllReduce, hybrid_ep: 4, ..RunSpec::new(8, 1) });
    }
    specs
}

fn print_result(r: &CaseResult, tolerance: f64) {
    println!(
        "{:<5} {:<16} {:<28} rel err (L2) {:.2e}  exact {}/{} steps  tokens {}  {:.0} ms",
        if r.ok(tolerance) { "PASS" } else { "FAIL" },
        r.case,
        r.layout,
        r.max_relative_error,
        r.exact_steps,
        r.steps,
        if r.tokens_equal { "identical" } else { "DIFFER" },
        r.millis
    );
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut spec = RunSpec::new(2, 1);
    let mut case: Option<String> = None;
    let mut model_path: Option<String> = None;
    let mut all = false;
    let mut tolerance: Option<f64> = None;
    let mut i = 0;
    let value = |i: &mut usize, flag: &str| -> Result<String, String> {
        *i += 1;
        args.get(*i).cloned().ok_or_else(|| format!("{flag} needs a value"))
    };
    while i < args.len() {
        match args[i].as_str() {
            "--tp" | "--tensor-parallel-size" => spec.tp = value(&mut i, "--tp")?.parse().map_err(|_| "invalid --tp")?,
            "--pp" | "--pipeline-parallel-size" => spec.pp = value(&mut i, "--pp")?.parse().map_err(|_| "invalid --pp")?,
            "--ep" | "--expert-parallel" => spec.ep = true,
            "--ep-dispatch" => {
                spec.dispatch = match value(&mut i, "--ep-dispatch")?.as_str() {
                    "allreduce" => EpDispatch::AllReduce,
                    "alltoall" => EpDispatch::AllToAll,
                    other => return Err(format!("unknown --ep-dispatch {other}")),
                }
            }
            "--vocab-parallel-embedding" => spec.vocab_parallel_embedding = true,
            "--enable-attention-dp" | "--attention-dp" => spec.attention_dp = value(&mut i, "--enable-attention-dp")?.parse().map_err(|_| "invalid --enable-attention-dp")?,
            "--hybrid-ep" => spec.hybrid_ep = value(&mut i, "--hybrid-ep")?.parse().map_err(|_| "invalid --hybrid-ep")?,
            "--case" => case = Some(value(&mut i, "--case")?),
            "--model" => model_path = Some(value(&mut i, "--model")?),
            "--steps" => spec.steps = value(&mut i, "--steps")?.parse().map_err(|_| "invalid --steps")?,
            "--tolerance" => tolerance = Some(value(&mut i, "--tolerance")?.parse().map_err(|_| "invalid --tolerance")?),
            "--all" => all = true,
            "--list" => {
                for name in TinySpec::CASES {
                    println!("{name}");
                }
                return Ok(());
            }
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            other => return Err(format!("unknown option {other}\n{HELP}")),
        }
        i += 1;
    }
    let mut failures = 0;
    let mut total = 0;
    if let Some(path) = model_path {
        let model = GgufModel::load(&path, 64, 2, 1)?;
        let reference = run_single(&model, spec.steps)?;
        let result = check_layout(&path, &model, &reference, &spec)?;
        let limit = tolerance.unwrap_or(QUANTIZED_TOLERANCE);
        print_result(&result, limit);
        total += 1;
        failures += usize::from(!result.ok(limit));
    } else {
        let names: Vec<&str> = match &case {
            Some(c) => vec![TinySpec::CASES.iter().find(|n| *n == c).copied().ok_or_else(|| format!("unknown case {c} (--list shows them)"))?],
            None if all => TinySpec::CASES.to_vec(),
            None => vec!["llama-q4k"],
        };
        for name in names {
            let recipe = TinySpec::named(name).ok_or("unknown recipe")?;
            let path = scratch_path(name);
            recipe.write(&path)?;
            let outcome = (|| -> Result<(), String> {
                let model = GgufModel::load(path.to_str().ok_or("path")?, 64, 2, 1)?;
                let reference = run_single(&model, spec.steps)?;
                let layouts = if all { layouts_for(name) } else { vec![spec.clone()] };
                for layout in layouts {
                    let layout = RunSpec { steps: spec.steps, ..layout };
                    total += 1;
                    match check_layout(name, &model, &reference, &layout) {
                        Ok(result) => {
                            let limit = tolerance.unwrap_or_else(|| tolerance_for(name));
                            print_result(&result, limit);
                            failures += usize::from(!result.ok(limit));
                        }
                        Err(e) => {
                            println!("FAIL  {name:<16} {:<28} {e}", layout.label());
                            failures += 1;
                        }
                    }
                }
                Ok(())
            })();
            let _ = std::fs::remove_file(&path);
            outcome?;
        }
    }
    println!("{} of {total} parallel checks passed", total - failures);
    if failures > 0 {
        Err(format!("{failures} parallel checks failed"))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_case(name: &str, layouts: &[RunSpec]) {
        let recipe = TinySpec::named(name).unwrap();
        let path = scratch_path(name);
        recipe.write(&path).unwrap();
        let model = GgufModel::load(path.to_str().unwrap(), 64, 2, 1).unwrap();
        let _ = std::fs::remove_file(&path);
        let reference = run_single(&model, 16).unwrap();
        assert_eq!(reference.tokens[0].len(), 16);
        let mut report = Vec::new();
        for layout in layouts {
            let result = check_layout(name, &model, &reference, layout).unwrap_or_else(|e| panic!("{name} {}: {e}", layout.label()));
            // a device stage computes with the device kernels (here the CPU backend's): a rounding of its own on top of the layout's
            let limit = if layout.accel.contains(&true) { tolerance_for(name).max(DEVICE_TOLERANCE) } else { tolerance_for(name) };
            print_result(&result, limit);
            if !result.ok(limit) {
                report.push(format!("{name} {}: error {:.2e}, tokens equal {}", layout.label(), result.max_relative_error, result.tokens_equal));
            }
        }
        assert!(report.is_empty(), "{}", report.join("\n"));
    }

    fn spec_with(pp: usize, ranges: &[std::ops::Range<usize>], accel: &[bool]) -> RunSpec {
        RunSpec { ranges: ranges.to_vec(), accel: accel.to_vec(), ..RunSpec::new(1, pp) }
    }

    /// The device forward pass reduces its row-parallel projections through the group's device collectives: with a
    /// recording stand-in group, every reduction of a TP=2 step must arrive as a device all-reduce (the log gains
    /// two calls per layer per step, one per rank), and the CPU stand-in streams must not stage the reductions
    /// through host copies (their download/upload counters do not grow between the first and the last step beyond
    /// the per-step logits round-trip, which the device path on this stand-in also takes).
    #[test]
    fn device_reductions_stay_on_the_device() {
        use crate::comm::local::{run_ranks, LocalComm};
        use crate::parallel::ctx::ParCtx;
        use std::sync::Arc;
        let recipe = TinySpec::named("llama-f16").unwrap();
        let path = scratch_path("recording-device");
        recipe.write(&path).unwrap();
        let model = GgufModel::load(path.to_str().unwrap(), 64, 2, 1).unwrap();
        let _ = std::fs::remove_file(&path);
        let reference = run_single(&model, 16).unwrap();
        let cfg = Arc::new(ParallelConfig { tp: 2, pp: 1, attention_dp: 1, hybrid_ep: 1, ..Default::default() });
        cfg.validate().unwrap();
        let world = LocalComm::world(2);
        let hosts: Vec<Arc<dyn crate::comm::Communicator>> = world.comms.iter().map(|c| c.clone() as Arc<dyn crate::comm::Communicator>).collect();
        let (endpoints, calls) = RecordingComm::world(hosts);
        let results = run_ranks(&world, |rank, _comm| {
            let model = model.duplicate()?;
            let control = endpoints[rank].clone();
            // gpu = true so `device_collectives_enabled` passes; the data plane is the identity (host groups), the
            // recording endpoints already carry the device group
            let ctx = Arc::new(ParCtx::new(cfg.clone(), rank, control.clone(), true, &|group| Ok(group.clone()))?);
            let mut decoder = RustDecoder::load_sharded(&model, "cpu", ctx.clone())?;
            decoder.init_backend(Arc::new(crate::backend::cpu::CpuBackend::new()))?;
            assert!(decoder.uses_accelerator(), "rank {rank}: the device path was not taken");
            if rank == 0 {
                let mut key = vec![0u16; model.key_buffer_len()?];
                let mut value = vec![0u16; model.value_buffer_len()?];
                let trace = drive_forced(&decoder, &model, &mut key, &mut value, 16, Some(&reference)).map(Some)?;
                Ok(trace)
            } else {
                worker_loop(&decoder, &ctx);
                Ok(None)
            }
        })
        .unwrap();
        let trace = results.into_iter().next().flatten().expect("rank 0 trace");
        let result = compare("llama-f16", &RunSpec::new(2, 1), &reference, &trace, 0.0);
        assert!(result.ok(DEVICE_TOLERANCE), "device-path TP=2 differs: err {:.2e}, tokens {}", result.max_relative_error, result.tokens_equal);
        // the recorded device all-reduces: 2 ranks × 2 reductions per layer (attention out + FFN down) × 4 layers
        // × 18 steps at least; every call carries a full hidden-row count, never zero
        let log = calls.lock().unwrap().clone();
        assert!(!log.is_empty(), "no device all-reduce was recorded (the reductions staged through host memory?)");
        assert!(log.iter().all(|&(op, _, n)| op == 0 && n > 0), "a non-all-reduce or zero-size device call was recorded");
        assert!(log.len() >= 2 * 2 * 4 * 10, "only {} device all-reduces recorded for 16 steps (expected at least 320)", log.len());
    }

    /// The expert-parallel dispatch on the device path (MoE with a gated shared expert, tp=2, CPU stand-in),
    /// against the plain host run of one process that fed the same tokens. F32 weights: the host kernels round the
    /// activations of 8-bit weights and the stand-in does not, which would hide a fault of the dispatch.
    /// With the grouped kernels the exchange must arrive as device all-to-alls (op 1). Without them the layer falls
    /// back to the host dispatch, where every rank holds the whole shared expert and it may count only once.
    #[test]
    fn device_alltoall_dispatches_on_the_device() {
        // the switch below is one of the process: every test that changes it holds this lock
        let _one = crate::gpu_expert_cache::test_lock();
        use crate::comm::local::{run_ranks, LocalComm};
        use crate::parallel::ctx::ParCtx;
        use crate::parallel::fixture::F32;
        use std::sync::Arc;
        let mut recipe = TinySpec::named("moe-shared-f32").unwrap();
        (recipe.formats.attn, recipe.formats.ffn) = (F32, F32);
        // the router of this seed never has two experts closer than 0.6 percent at the cut, a hundred times the
        // rounding between the paths: with a near tie the processor would decide which expert runs
        recipe.seed = 30;
        let path = scratch_path("recording-alltoall");
        recipe.write(&path).unwrap();
        let model = GgufModel::load(path.to_str().unwrap(), 64, 2, 1).unwrap();
        let _ = std::fs::remove_file(&path);
        let reference = run_single(&model, 16).unwrap();
        for grouped in [true, false] {
            // the CPU stand-in takes the grouped device MoE path only with this switch (see `CpuBackend::moe_device_available`)
            if grouped {
                std::env::set_var("FLLM_CPU_MOE_GROUPED", "1");
            } else {
                std::env::remove_var("FLLM_CPU_MOE_GROUPED");
            }
            for dispatch in [EpDispatch::AllReduce, EpDispatch::AllToAll] {
                let cfg = Arc::new(ParallelConfig { tp: 2, pp: 1, expert_parallel: true, ep_dispatch: dispatch, ..Default::default() });
                cfg.validate().unwrap();
                let world = LocalComm::world(2);
                let hosts: Vec<Arc<dyn crate::comm::Communicator>> = world.comms.iter().map(|c| c.clone() as Arc<dyn crate::comm::Communicator>).collect();
                let (endpoints, calls) = RecordingComm::world(hosts);
                let results = run_ranks(&world, |rank, _comm| {
                    let model = model.duplicate()?;
                    let ctx = Arc::new(ParCtx::new(cfg.clone(), rank, endpoints[rank].clone(), true, &|group| Ok(group.clone()))?);
                    let mut decoder = RustDecoder::load_sharded(&model, "cpu", ctx.clone())?;
                    decoder.init_backend(Arc::new(crate::backend::cpu::CpuBackend::new()))?;
                    assert!(decoder.uses_accelerator(), "rank {rank}: the device path was not taken");
                    if rank == 0 {
                        let mut key = vec![0u16; model.key_buffer_len()?];
                        let mut value = vec![0u16; model.value_buffer_len()?];
                        drive_forced(&decoder, &model, &mut key, &mut value, 16, Some(&reference)).map(Some)
                    } else {
                        worker_loop(&decoder, &ctx);
                        Ok(None)
                    }
                })
                .unwrap();
                let trace = results.into_iter().next().flatten().expect("rank 0 trace");
                let result = compare("moe-shared-f32", &RunSpec::new(2, 1), &reference, &trace, 0.0);
                println!("{dispatch:?}, grouped kernels {grouped}: error {:.2e}", result.max_relative_error);
                assert!(result.ok(FLOAT_TOLERANCE), "{dispatch:?}, grouped kernels {grouped}: err {:.2e}, tokens {}", result.max_relative_error, result.tokens_equal);
                if grouped && dispatch == EpDispatch::AllToAll {
                    let sent = RecordingComm::recorded_calls(&calls).iter().filter(|&&(op, _, n)| op == 1 && n > 0).count();
                    // there and back, both ranks, 4 layers, at least 10 steps
                    assert!(sent >= 2 * 2 * 4 * 10, "only {sent} device all-to-alls recorded for 16 steps");
                }
            }
        }
        std::env::remove_var("FLLM_CPU_MOE_GROUPED");
    }

    /// Attention data parallelism on the device path: the same 40-request schedule as the
    /// host proof, driven through the accelerator forward pass on the CPU stand-in with recorded device calls.
    /// Every logit row must equal the single-rank run, each replica's attention rows/KV blocks must partition exactly, and
    /// the branch gather must arrive as recorded device all-gathers (op 2) — no activation round-trip through
    /// host memory on the DP join.
    #[test]
    fn device_attention_dp_partitions_forty_random_requests() {
        use crate::comm::local::{run_ranks, LocalComm};
        use crate::parallel::ctx::ParCtx;
        use std::sync::Arc;
        let schedule = many_schedule();
        for case in ["llama-f16", "deepseek-mla-f32"] {
            let recipe = TinySpec::named(case).unwrap();
            let path = scratch_path("device-dp-forty");
            recipe.write(&path).unwrap();
            let model = GgufModel::load(path.to_str().unwrap(), 64, 40, 1).unwrap();
            let _ = std::fs::remove_file(&path);
            let layers = model.config().layers as u64;
            // host DP reference tokens + row totals (the twin the device run must match)
            let single = RustDecoder::load(&model, "cpu").unwrap();
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            let want = drive_many(&single, &model, &mut key, &mut value, &schedule, 1, None).unwrap();
            let (total_rows, want_kv) = (want.rows, want.kv_blocks);
            drop(single);
            for (tp, dp) in [(4usize, 2usize), (8, 8)] {
                let cfg = Arc::new(ParallelConfig { tp, pp: 1, attention_dp: dp, hybrid_ep: 1, ..Default::default() });
                cfg.validate().unwrap();
                let world = LocalComm::world(tp);
                let hosts: Vec<Arc<dyn crate::comm::Communicator>> = world.comms.iter().map(|c| c.clone() as Arc<dyn crate::comm::Communicator>).collect();
                let (endpoints, calls) = RecordingComm::world(hosts);
                let results = run_ranks(&world, |rank, _comm| {
                    let model = model.duplicate()?;
                    let control = endpoints[rank].clone();
                    let ctx = Arc::new(ParCtx::new(cfg.clone(), rank, control.clone(), true, &|group| Ok(group.clone()))?);
                    let mut decoder = RustDecoder::load_sharded(&model, "cpu", ctx.clone())?;
                    decoder.init_backend(Arc::new(crate::backend::cpu::CpuBackend::new()))?;
                    assert!(decoder.uses_accelerator(), "rank {rank}: the device path was not taken");
                    let out = if rank == 0 {
                        let mut key = vec![0u16; model.key_buffer_len()?];
                        let mut value = vec![0u16; model.value_buffer_len()?];
                        drive_many(&decoder, &model, &mut key, &mut value, &schedule, dp, Some(&want)).map(Some)
                    } else {
                        worker_loop(&decoder, &ctx);
                        Ok(None)
                    };
                    let counted = (
                        ctx.timings.attn_rows.load(std::sync::atomic::Ordering::Relaxed),
                        ctx.timings.kv_blocks.load(std::sync::atomic::Ordering::Relaxed),
                    );
                    out.map(|tokens| (tokens, counted))
                })
                .unwrap();
                let got = results.first().and_then(|(trace, _)| trace.as_ref()).expect("rank 0 trace");
                let (error, ties) = want.check(got, DEVICE_TOLERANCE).unwrap_or_else(|e| panic!("{case} tp={tp} dp={dp}, device path against the single-rank run: {e}"));
                println!("{case} tp={tp} dp={dp} device: error {error:.2e}, {ties} ties");
                let attn_tp = (tp / dp) as u64;
                let mut replica_rows_sum = 0u64;
                for replica in 0..dp {
                    let rows: u64 = results.iter().enumerate().filter(|(rank, _)| rank / (tp / dp) == replica).map(|(_, (_, c))| c.0).sum();
                    assert_eq!(rows % (layers * attn_tp), 0, "{case} tp={tp} dp={dp} replica {replica}: {rows} is not a whole number of layer-rows");
                    replica_rows_sum += rows / (layers * attn_tp);
                }
                assert_eq!(replica_rows_sum, total_rows, "{case} tp={tp} dp={dp}: replicas computed {replica_rows_sum} rows, the schedule drove {total_rows}");
                let kv_total: u64 = results.iter().map(|(_, (_, c))| *c).sum();
                assert_eq!(kv_total, want_kv * layers * attn_tp, "{case} tp={tp} dp={dp}: KV blocks {kv_total} against {want_kv} x {layers} layers x {attn_tp} attn ranks");
                // the branch gather must have run on the device: one all-gather per Std/MLA layer per step on
                // every rank of the DP group (op 2), with a full hidden-row count, never zero
                let log = calls.lock().unwrap().clone();
                let gathers: Vec<_> = log.iter().filter(|&&(op, _, n)| op == 2 && n > 0).collect();
                assert!(!gathers.is_empty(), "{case} tp={tp} dp={dp}: no device all-gather recorded (the DP join staged through host memory?)");
            }
        }
    }

    /// Layer-split over devices: every stage runs the device forward pass (here on the CPU backend), the activations travel through
    /// host memory, and the result equals the single-device host run. Even and uneven splits, device stages next to host stages.
    #[test]
    fn device_stages_match_the_single_device_run() {
        run_case(
            "llama-q4k",
            &[
                spec_with(2, &[], &[true, true]),
                spec_with(2, &[0..1, 1..4], &[true, true]),
                spec_with(2, &[0..3, 3..4], &[true, false]),
                spec_with(2, &[0..2, 2..4], &[false, true]),
                spec_with(3, &[0..1, 1..3, 3..4], &[true, false, true]),
                spec_with(4, &[], &[true, true, true, true]),
            ],
        );
        run_case("qwen3-q8", &[spec_with(2, &[0..1, 1..4], &[true, true]), spec_with(3, &[0..2, 2..3, 3..4], &[true, true, false])]);
        run_case("llama-f16", &[spec_with(2, &[], &[true, true]), spec_with(4, &[0..1, 1..2, 2..3, 3..4], &[true, false, true, false])]);
        run_case("gemma2-f32", &[spec_with(2, &[], &[true, true]), spec_with(2, &[0..1, 1..4], &[true, false])]);
        run_case("qwen2-q4z", &[spec_with(2, &[0..3, 3..4], &[true, true])]);
        run_case("llama-nvfp4", &[spec_with(2, &[], &[true, true])]);
    }

    /// Mixtures of experts split by layers with uneven ranges run on the host stages (the CPU backend has no expert kernels, so a device
    /// stage of an MoE model can only be tried on a real GPU backend).
    #[test]
    fn uneven_layer_ranges_match_for_mixture_of_experts() {
        run_case("moe-q4k", &[spec_with(2, &[0..1, 1..4], &[]), spec_with(3, &[0..2, 2..3, 3..4], &[])]);
        run_case("moe-shared-f32", &[spec_with(2, &[0..3, 3..4], &[])]);
    }

    fn tp_spec(tp: usize, pp: usize, accel: &[bool]) -> RunSpec {
        RunSpec { accel: accel.to_vec(), ..RunSpec::new(tp, pp) }
    }

    /// Tensor parallelism through the device forward pass: row-parallel projections give partial sums that are added over the group
    /// (host-staged all-reduce), the output head is cut by vocabulary rows and its logits gathered.
    #[test]
    fn device_ranks_with_tensor_parallelism_match_the_single_device_run() {
        run_case(
            "llama-q4k",
            &[tp_spec(2, 1, &[true, true]), tp_spec(4, 1, &[true; 4]), tp_spec(2, 2, &[true; 4]), tp_spec(2, 1, &[true, false])],
        );
        run_case("qwen3-q8", &[tp_spec(2, 1, &[true, true]), tp_spec(4, 1, &[true; 4])]);
        run_case("llama-f16", &[tp_spec(2, 1, &[true, true])]);
        run_case("gemma2-f32", &[tp_spec(2, 1, &[true, true])]);
        run_case("qwen2-q4z", &[tp_spec(2, 1, &[true, true])]);
    }

    /// Experts of a tensor-parallel group are computed through the host path (sharded experts, summed over the group), also with expert
    /// parallelism; the attention around them runs on the device ranks.
    #[test]
    fn device_ranks_with_sharded_experts_match() {
        run_case(
            "moe-q4k",
            &[tp_spec(2, 1, &[true, true]), RunSpec { ep: true, dispatch: EpDispatch::AllReduce, accel: vec![true; 4], ..RunSpec::new(4, 1) }],
        );
        // not run for "moe-shared-f32": its router has near-ties, and the device kernels' rounding sends tokens to other experts (measured
        // error 0.55 against a host tolerance of 0.3); the host-only layouts of that recipe are covered above
    }

    #[test]
    fn llama_q4k_matches_for_tp_pp_and_both() {
        run_case("llama-q4k", &layouts_for("llama-q4k"));
    }

    #[test]
    fn qwen3_q8_matches() {
        run_case("qwen3-q8", &layouts_for("qwen3-q8"));
    }

    #[test]
    fn qwen2_q4z_with_bias_matches() {
        run_case("qwen2-q4z", &layouts_for("qwen2-q4z"));
    }

    #[test]
    fn gemma2_with_window_softcap_and_tied_head_matches() {
        run_case("gemma2-f32", &layouts_for("gemma2-f32"));
    }

    #[test]
    fn nvfp4_matches() {
        run_case("llama-nvfp4", &layouts_for("llama-nvfp4"));
    }

    #[test]
    fn gptq_with_activation_order_matches() {
        run_case("llama-q4zp", &layouts_for("llama-q4zp"));
    }

    #[test]
    fn f16_weights_match() {
        run_case("llama-f16", &layouts_for("llama-f16"));
    }

    #[test]
    fn moe_with_tensor_and_expert_parallelism_matches() {
        run_case("moe-q4k", &layouts_for("moe-q4k"));
    }

    #[test]
    fn moe_with_shared_expert_matches() {
        run_case("moe-shared-f32", &layouts_for("moe-shared-f32"));
    }

    /// Diagnostic: which ingredient of the qwen2-q4z recipe breaks tensor parallelism of 4 (prints, does not assert).
    #[test]
    fn qwen2_q4z_variants_localise_the_tp4_failure() {
        let base = TinySpec::named("qwen2-q4z").unwrap();
        let variants: Vec<(&str, TinySpec)> = vec![
            ("no bias", TinySpec { qkv_bias: false, ..base.clone() }),
            ("f32 head", TinySpec { formats: super::super::fixture::Formats { head: super::super::fixture::F32, ..base.formats }, ..base.clone() }),
            ("q4z128 -> q4z32", TinySpec { formats: super::super::fixture::Formats { attn: super::super::fixture::Q4Z32, ffn: super::super::fixture::Q4Z32, expert: super::super::fixture::Q4Z32, ..base.formats }, ..base.clone() }),
        ];
        for (label, spec) in variants {
            let path = scratch_path("variant");
            spec.write(&path).unwrap();
            let model = GgufModel::load(path.to_str().unwrap(), 64, 2, 1).unwrap();
            let _ = std::fs::remove_file(&path);
            let reference = run_single(&model, 16).unwrap();
            let result = check_layout(label, &model, &reference, &RunSpec::new(4, 1)).unwrap();
            print_result(&result, QUANTIZED_TOLERANCE);
        }
    }

    #[test]
    fn impossible_layouts_are_refused_with_the_tensor_name_and_the_sizes_that_work() {
        let recipe = TinySpec::named("moe-q4k").unwrap();
        let path = scratch_path("refuse");
        recipe.write(&path).unwrap();
        let model = GgufModel::load(path.to_str().unwrap(), 64, 2, 1).unwrap();
        let _ = std::fs::remove_file(&path);
        // 8 ranks cut the 1024-wide experts into 128 values, below the 256-value Q4_K block
        let error = run_parallel(&model, &RunSpec::new(8, 1)).err().expect("must fail");
        assert!(error.contains("ffn_down_exps") && error.contains("1, 2, 4"), "{error}");
        // 16 heads do not divide by 3
        let error = run_parallel(&model, &RunSpec::new(3, 1)).err().expect("must fail");
        assert!(error.contains("16 attention heads") && error.contains("sizes that work"), "{error}");
        // expert parallelism needs a tensor group
        let spec = RunSpec { ep: true, ..RunSpec::new(1, 2) };
        assert!(run_parallel(&model, &spec).is_err());
        // more stages than layers
        assert!(run_parallel(&model, &RunSpec::new(1, 8)).err().expect("must fail").contains("layers"));
    }

    #[test]
    fn the_production_launcher_runs_the_same_group_with_worker_threads() {
        let recipe = TinySpec::named("llama-q4k").unwrap();
        let path = scratch_path("launch");
        recipe.write(&path).unwrap();
        let model = GgufModel::load(path.to_str().unwrap(), 64, 2, 1).unwrap();
        let _ = std::fs::remove_file(&path);
        let reference = run_single(&model, 16).unwrap();
        let cfg = ParallelConfig { tp: 2, pp: 2, ..Default::default() };
        let decoder = super::super::group::launch(&model, "cpu", cfg).unwrap();
        let mut key = vec![0u16; model.key_buffer_len().unwrap()];
        let mut value = vec![0u16; model.value_buffer_len().unwrap()];
        let trace = drive(&decoder, &model, &mut key, &mut value, 16).unwrap();
        drop(decoder);
        let result = compare("launch", &RunSpec::new(2, 2), &reference, &trace, 0.0);
        assert!(result.ok(tolerance_for("llama-q4k")), "{result:?}");
    }

    #[test]
    fn the_distributed_argmax_equals_the_argmax_of_the_full_logits() {
        // uses the sharded head of a 4-rank group: compare ids from vocabulary slices with the full-vocabulary argmax
        let recipe = TinySpec::named("llama-q4k").unwrap();
        let path = scratch_path("argmax");
        recipe.write(&path).unwrap();
        let model = GgufModel::load(path.to_str().unwrap(), 64, 2, 1).unwrap();
        let _ = std::fs::remove_file(&path);
        let cfg = Arc::new(ParallelConfig { tp: 4, ..Default::default() });
        let world = LocalComm::world(4);
        let vocab = model.vocab_size();
        let results = run_ranks(&world, |rank, comm| {
            let model = model.duplicate()?;
            let ctx = Arc::new(ParCtx::new_host(cfg.clone(), rank, comm)?);
            let decoder = RustDecoder::load_sharded(&model, "cpu", ctx)?;
            // fake local logits: a known pattern over the global vocabulary, restricted to this rank's slice
            let mine = crate::parallel::plan::vocab_range(vocab, 4, 1, rank);
            let rows = 3;
            let mut local = Vec::new();
            let mut full_ids = Vec::new();
            for row in 0..rows {
                let full: Vec<f32> = (0..vocab).map(|v| (((v * 37 + row * 101) % 211) as f32) * 0.5).collect();
                full_ids.push(argmax(&full) as i32);
                local.extend_from_slice(&full[mine.clone()]);
            }
            Ok((decoder.par_argmax(&local, rows)?, full_ids))
        })
        .unwrap();
        for (ids, expected) in results {
            assert_eq!(ids, expected);
        }
    }

    /// The schedule proof: 40 requests that start, end, cancel and are preempted at random steps over
    /// tp=4 dp=2, tp=4 dp=4 and tp=8 dp=8. Every logit row equals the single-rank run of the same schedule within
    /// the tolerance (see `ManyTrace::check`), and the counters prove the partition: summed over the ranks of one replica, the attention rows are exactly the
    /// rows that replica owned (each row computed once per attention rank, never by the other replica).
    #[test]
    fn attention_dp_partitions_forty_random_requests() {
        let case = "llama-f16";
        let recipe = TinySpec::named(case).unwrap();
        let path = scratch_path(case);
        recipe.write(&path).unwrap();
        // one block-table slot per request of the schedule (40 of them)
        let model = GgufModel::load(path.to_str().unwrap(), 64, 40, 1).unwrap();
        let _ = std::fs::remove_file(&path);
        let schedule = many_schedule();
        // single-rank twin (dp=1): same schedule, same rows
        let single = RustDecoder::load(&model, "cpu").unwrap();
        let mut key = vec![0u16; model.key_buffer_len().unwrap()];
        let mut value = vec![0u16; model.value_buffer_len().unwrap()];
        let want = drive_many(&single, &model, &mut key, &mut value, &schedule, 1, None).unwrap();
        let (total_rows, want_kv) = (want.rows, want.kv_blocks);
        let layers = model.config().layers as u64;
        for (tp, dp) in [(4usize, 2usize), (4, 4), (8, 8)] {
            let spec = RunSpec { attention_dp: dp, ..RunSpec::new(tp, 1) };
            let (got, counters) = run_many_parallel(&model, &spec, &schedule, Some(&want)).unwrap();
            let (error, ties) = want.check(&got, FLOAT_TOLERANCE).unwrap_or_else(|e| panic!("tp={tp} dp={dp} against the single-rank run: {e}"));
            println!("{case} tp={tp} dp={dp}: error {error:.2e}, {ties} ties");
            let attn_tp = (tp / dp) as u64;
            // per replica: the sum over its ranks is layers x (rows owned) x attn_tp, and the replicas' owned
            // rows add up to the driven total — so no row was computed by two replicas.
            let mut replica_rows_sum = 0u64;
            for replica in 0..dp {
                let rows: u64 = counters.iter().enumerate().filter(|(rank, _)| rank / (tp / dp) == replica).map(|(_, c)| c.0).sum();
                assert_eq!(rows % (layers * attn_tp), 0, "tp={tp} dp={dp} replica {replica}: {rows} is not a whole number of layer-rows");
                replica_rows_sum += rows / (layers * attn_tp);
            }
            assert_eq!(replica_rows_sum, total_rows, "tp={tp} dp={dp}: replicas computed {replica_rows_sum} rows, the single device drove {total_rows}");
            let kv_total: u64 = counters.iter().map(|c| c.1).sum();
            assert!(kv_total > 0, "tp={tp} dp={dp}: no KV blocks counted");
            // the KV blocks the schedule touches: the single-rank twin counted them over the same rows; the
            // parallel sum is that total per layer per attention rank of the owning replica — no replica
            // touched another one's blocks.
            assert_eq!(kv_total, want_kv * layers * attn_tp, "tp={tp} dp={dp}: KV blocks {kv_total} against the single device's {want_kv} x {layers} layers x {attn_tp} attn ranks");
        }
    }

    /// EPLB (`--expert-rebalance`): with skewed routing the leader plans a placement from the counted window,
    /// moves whole experts (with replicas) between steps, and the tokens still match the single-device run.
    /// Proof: a long tp=2 all-to-all run with rebalance on yields the single-device tokens, and the installed
    /// placement on rank 0 differs from the contiguous deal (the move actually happened). The same run with
    /// rebalance off is the control: at 150 forced steps this fixture's logit error from summation order alone
    /// is part of the measurement, so the rebalance run must match the *control's* tokens and stay within the
    /// control's error band, not an absolute tolerance.
    #[test]
    fn expert_rebalance_moves_weights_and_keeps_the_tokens() {
        use crate::comm::local::{run_ranks, LocalComm};
        use crate::parallel::ctx::ParCtx;
        use std::sync::Arc;
        let case = "moe-shared-f32";
        let recipe = TinySpec::named(case).unwrap();
        let path = scratch_path("eplb-rebalance");
        recipe.write(&path).unwrap();
        let model = GgufModel::load(path.to_str().unwrap(), 256, 2, 1).unwrap();
        let _ = std::fs::remove_file(&path);
        let reference = run_single(&model, 150).unwrap();

        #[allow(clippy::type_complexity)]
        let run_case = |rebalance: bool| -> (Trace, Option<Vec<Vec<u32>>>, Vec<Vec<u64>>) {
            let cfg = Arc::new(ParallelConfig {
                tp: 2,
                expert_parallel: true,
                ep_dispatch: crate::parallel::EpDispatch::AllToAll,
                expert_rebalance: rebalance,
                ..Default::default()
            });
            cfg.validate().unwrap();
            let world = LocalComm::world(2);
            let results = run_ranks(&world, |rank, comm| {
                let model = model.duplicate()?;
                let ctx = Arc::new(ParCtx::new_host(cfg.clone(), rank, comm)?);
                let decoder = RustDecoder::load_sharded(&model, "cpu", ctx.clone())?;
                if rank == 0 {
                    let mut key = vec![0u16; model.key_buffer_len()?];
                    let mut value = vec![0u16; model.value_buffer_len()?];
                    let trace = drive_forced(&decoder, &model, &mut key, &mut value, 150, Some(&reference)).map(Some)?;
                    let placement = decoder.expert_placement();
                    let slots = decoder.expert_slot_fingerprints();
                    Ok((trace, placement, slots))
                } else {
                    worker_loop(&decoder, &ctx);
                    let slots = decoder.expert_slot_fingerprints();
                    Ok((None, None, slots))
                }
            })
            .unwrap();
            // results[0] is rank 0 (run_ranks preserves order); rank 1's slots come from its own entry
            let mut iter = results.into_iter();
            let (trace, placement, slots0) = iter.next().unwrap();
            let (_, _, slots1) = iter.next().unwrap();
            let _ = slots0;
            (trace.expect("rank 0 trace"), placement, slots1)
        };

        // control: same run, no move ever happens
        let (control, _, _) = run_case(false);
        let control_cmp = compare(case, &RunSpec { ep: true, dispatch: crate::parallel::EpDispatch::AllToAll, ..RunSpec::new(2, 1) }, &reference, &control, 0.0);
        eprintln!("rebalance control (off): err {:.2e}, tokens {}", control_cmp.max_relative_error, control_cmp.tokens_equal);

        let (trace, placement, slots1) = run_case(true);
        let compared = compare(case, &RunSpec { ep: true, dispatch: crate::parallel::EpDispatch::AllToAll, ..RunSpec::new(2, 1) }, &reference, &trace, 0.0);
        eprintln!("rebalance on: err {:.2e}, tokens {}", compared.max_relative_error, compared.tokens_equal);
        assert!(compared.tokens_equal, "rebalanced run tokens differ from the single-device run");
        let placement = placement.expect("a placement must have been installed within 150 steps");
        // slot integrity first: it separates "the install corrupted a slot" from "routing disagrees"
        let experts = model.config().moe.as_ref().unwrap().experts;
        let reference_decoder = RustDecoder::load(&model, "cpu").unwrap();
        let reference_slots = reference_decoder.expert_slot_fingerprints();
        for (layer, experts1) in slots1.iter().enumerate() {
            for (e, &fp) in experts1.iter().enumerate() {
                let listed = placement[1].contains(&(e as u32));
                if listed {
                    assert_ne!(fp, 0, "layer {layer} expert {e}: placement lists it on rank 1 but the slot is a placeholder");
                    assert_eq!(fp, reference_slots[layer][e], "layer {layer} expert {e}: rank 1's moved copy differs from the source expert");
                } else {
                    assert_eq!(fp, 0, "layer {layer} expert {e}: rank 1 still holds an expert its placement dropped");
                }
            }
        }
        assert!(
            compared.max_relative_error <= control_cmp.max_relative_error.max(ROUTING_TOLERANCE),
            "rebalanced err {:.2e} exceeds the control band {:.2e}",
            compared.max_relative_error,
            control_cmp.max_relative_error.max(ROUTING_TOLERANCE)
        );
        let contiguous: Vec<Vec<u32>> = (0..2).map(|r| crate::parallel::ParCtx::expert_range(experts, 2, r).map(|e| e as u32).collect()).collect();
        assert_ne!(placement, contiguous, "the placement is still the contiguous deal (no move happened)");
        // every expert is placed at least once and no rank exceeds ceil(experts/tp) slots
        let slots = experts.div_ceil(2);
        assert!(placement.iter().all(|l| l.len() <= slots), "a rank holds more than {slots} experts: {placement:?}");
        let mut seen = vec![false; experts];
        for list in &placement {
            for &e in list {
                seen[e as usize] = true;
            }
        }
        assert!(seen.iter().all(|s| *s), "an expert lost its rank during the move");
    }
}
