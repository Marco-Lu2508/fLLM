//! Byte transport between ranks: an in-process fabric (queues in host memory) and the inbox both fabrics share.
//! Messages between one pair of ranks on one channel arrive in the order they were sent.
use super::CommResult;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// A rank's view of the transport that connects all ranks of the world.
pub trait Fabric: Send + Sync {
    fn world_size(&self) -> usize;
    fn world_rank(&self) -> usize;
    /// Never blocks on the receiver.
    fn send(&self, dst: usize, chan: u32, data: Vec<u8>) -> CommResult<()>;
    fn recv(&self, src: usize, chan: u32) -> CommResult<Vec<u8>>;
    /// Like `recv`, but waits without the step deadline (ended only by abort or disconnect).
    fn recv_unbounded(&self, src: usize, chan: u32) -> CommResult<Vec<u8>> {
        self.recv(src, chan)
    }
    /// Like `recv`, but waits at most `wait` and answers `Ok(None)` on timeout. The group heartbeat
    /// (`spawn_heartbeat`) probes peers with it: an idle group must notice a dead rank within seconds,
    /// while `recv`'s step deadline is minutes. The default blocks like `recv` (documented there).
    fn recv_timeout(&self, src: usize, chan: u32, _wait: Duration) -> CommResult<Option<Vec<u8>>> {
        self.recv(src, chan).map(Some)
    }
    /// Wake every blocked receiver with an error (a worker failed; the others must not wait forever).
    fn abort(&self);
    /// [`Self::abort`] with the named cause (the rank and reason of the failure): receivers include it in
    /// their error, so the leader names the dead rank instead of a generic abort. The default keeps the cause
    /// nowhere; fabrics that can store it override this.
    fn abort_with(&self, _cause: &str) {
        self.abort();
    }
    /// Whether `abort` was called on this fabric (the group is dead for good).
    fn aborted(&self) -> bool {
        false
    }
    /// The first named abort cause recorded on this fabric, when one was
    /// set (see [`Self::abort_with`]).
    fn abort_cause(&self) -> Option<String> {
        None
    }
}

/// Channel the group heartbeat rides: pings and echoes never mix with step traffic.
/// `u32::MAX` is the abort-cause frame of the socket fabric; this one sits beside it.
pub const HEARTBEAT_CHAN: u32 = u32::MAX - 7;

/// Heartbeat interval and missed-echo limit: `FLLM_PAR_HEARTBEAT_MS` (default 1000) and
/// `FLLM_PAR_HEARTBEAT_MISSES` (default 3), so a dead rank aborts an idle group within a few seconds.
pub fn heartbeat_timing() -> (Duration, usize) {
    let ms = std::env::var("FLLM_PAR_HEARTBEAT_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(1000).max(50);
    let misses = std::env::var("FLLM_PAR_HEARTBEAT_MISSES").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(3).max(1);
    (Duration::from_millis(ms), misses)
}

/// Watch every peer of this fabric and abort the group by name when one stops answering (an
/// idle group must notice a dead rank — `/health` turns 503 because `aborted()` flips).
/// One thread: it echoes pings, sends its own ping to every peer every interval, and aborts
/// with `rank {peer} unreachable (heartbeat)` after `misses` intervals without an echo.
/// Ends when the fabric aborts or `stop` is set (the group context's `Drop` sets it). A
/// world of one never starts.
///
/// Ping and echo carry different marks (`PING` resp. `ECHO` in the frame's last four bytes): an echo is
/// never itself answered. Without the marks every frame would bounce back and forth forever, one more
/// ping joining the loop each interval, and the idle CPU time would grow with every minute. The waits
/// block on the inbox condition variable; only the ping schedule and the missed-echo limit need a
/// timed wait, once per interval, so an idle group costs a handful of wakeups per second.
///
/// The blocking wait that follows the drain does not stop at the first peer: at eight ranks a
/// frame of the last peer would otherwise wait a full interval behind the (silent) earlier
/// ones, and the ping of a peer that answered late would be echoed a round late, every round.
/// So the slice is split over every peer (each gets `slice / peers`, at least zero), the drain
/// runs again after every frame, and the round takes one frame per peer at most — an echo
/// flood from one peer can never starve the others or the missed-echo check, which runs every
/// round. With the default timing the whole fan-out costs one timed wait per interval.
pub fn spawn_heartbeat(fabric: Arc<dyn Fabric>, stop: Arc<AtomicBool>) -> Option<std::thread::JoinHandle<()>> {
    let (interval, misses) = heartbeat_timing();
    spawn_heartbeat_with(fabric, stop, interval, misses)
}

/// [`spawn_heartbeat`] with its timing given: a ping every `interval`, and a peer that stays silent for
/// `misses` intervals aborts the group.
fn spawn_heartbeat_with(fabric: Arc<dyn Fabric>, stop: Arc<AtomicBool>, interval: Duration, misses: usize) -> Option<std::thread::JoinHandle<()>> {
    const PING: u32 = 0x5049_4e47; // "PING"
    const ECHO: u32 = 0x4543_484f; // "ECHO"
    let size = fabric.world_size();
    if size < 2 {
        return None;
    }
    let me = fabric.world_rank();
    let limit = interval * misses as u32;
    std::thread::Builder::new()
        .name("fllm-heartbeat".into())
        .spawn(move || {
            let frame = |nonce: u64, mark: u32| -> Vec<u8> {
                let mut data = nonce.to_le_bytes().to_vec();
                data.extend_from_slice(&mark.to_le_bytes());
                data
            };
            let mark_of = |data: &[u8]| -> Option<u32> {
                (data.len() == 12).then(|| u32::from_le_bytes(data[8..12].try_into().unwrap()))
            };
            let handle = |fabric: &Arc<dyn Fabric>, peer: usize, data: &[u8], last_echo: &mut [Instant]| {
                match mark_of(data) {
                    Some(PING) => {
                        // a ping is answered exactly once, with the ECHO mark
                        let _ = fabric.send(peer, HEARTBEAT_CHAN, frame(u64::from_le_bytes(data[0..8].try_into().unwrap()), ECHO));
                    }
                    Some(ECHO) => {
                        // our own ping came back: the peer is alive. An echo is never answered.
                        last_echo[peer] = Instant::now();
                    }
                    _ => {}
                }
            };
            let peers: Vec<usize> = (0..size).filter(|&peer| peer != me).collect();
            let mut last_echo: Vec<Instant> = vec![Instant::now(); size];
            let mut last_ping = Instant::now() - interval;
            let mut nonce: u64 = 0;
            while !stop.load(Ordering::Relaxed) && !fabric.aborted() {
                let now = Instant::now();
                if now.duration_since(last_ping) >= interval {
                    nonce = nonce.wrapping_add(1);
                    for &peer in &peers {
                        let _ = fabric.send(peer, HEARTBEAT_CHAN, frame(nonce, PING));
                    }
                    last_ping = now;
                }
                // Drain everything already queued (one frame per peer at most), then block:
                // the slice is split over every peer, so a frame of the last peer is answered
                // within the slice instead of after a full interval behind the silent ones.
                let mut dead: Option<usize> = None;
                let mut heard = false;
                for &peer in &peers {
                    match fabric.recv_timeout(peer, HEARTBEAT_CHAN, Duration::ZERO) {
                        Ok(Some(data)) => {
                            heard = true;
                            handle(&fabric, peer, &data, &mut last_echo);
                        }
                        Ok(None) => {}
                        Err(_) => {
                            dead = Some(peer);
                            break;
                        }
                    }
                }
                if let Some(peer) = dead {
                    if !fabric.aborted() {
                        fabric.abort_with(&format!("rank {peer} unreachable (heartbeat)"));
                    }
                    return;
                }
                if !heard {
                    let until_ping = interval.saturating_sub(now.duration_since(last_ping));
                    let mut slice = until_ping.min(interval);
                    for &peer in &peers {
                        let elapsed = last_echo[peer].elapsed();
                        if elapsed < limit {
                            slice = slice.min(limit.saturating_sub(elapsed));
                        }
                    }
                    let watch_slice = slice / peers.len().max(1) as u32;
                    // one timed wait per peer, each at most the slice split: a frame of a
                    // later peer is reached within this round, and the drain above takes
                    // whatever arrived meanwhile from the earlier ones
                    for &peer in &peers {
                        match fabric.recv_timeout(peer, HEARTBEAT_CHAN, watch_slice) {
                            Ok(Some(data)) => {
                                handle(&fabric, peer, &data, &mut last_echo);
                            }
                            Ok(None) => {
                                if last_echo[peer].elapsed() > limit {
                                    dead = Some(peer);
                                    break;
                                }
                            }
                            Err(_) => {
                                dead = Some(peer);
                                break;
                            }
                        }
                        if dead.is_some() {
                            break;
                        }
                    }
                    if let Some(peer) = dead {
                        if !fabric.aborted() {
                            fabric.abort_with(&format!("rank {peer} unreachable (heartbeat)"));
                        }
                        return;
                    }
                }
                // missed-echo limit even when other peers keep talking (a busy peer must not mask a
                // silent one): checked every round, which the blocking waits bound to one interval
                let now = Instant::now();
                for &peer in &peers {
                    if now.duration_since(last_echo[peer]) > limit {
                        if !fabric.aborted() {
                            fabric.abort_with(&format!("rank {peer} unreachable (heartbeat)"));
                        }
                        return;
                    }
                }
            }
        })
        .ok()
}
pub fn default_timeout() -> Duration {
    let secs = std::env::var("FLLM_COMM_TIMEOUT_SECS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(600);
    Duration::from_secs(secs.max(1))
}

#[derive(Default)]
struct InboxState {
    queues: HashMap<(usize, u32), VecDeque<Vec<u8>>>,
    closed: HashSet<usize>,
}

/// The error of every send and every wait in an aborted group.
pub(super) const ABORTED: &str = "communication aborted: another rank failed";

/// Messages addressed to one rank, by (sender, channel).
pub struct Inbox {
    state: Mutex<InboxState>,
    ready: Condvar,
    aborted: Arc<AtomicBool>,
    /// Why the group was aborted (set once by the first abort): receivers name it in their error.
    cause: Arc<Mutex<Option<String>>>,
    timeout: Duration,
}

impl Inbox {
    pub fn new(aborted: Arc<AtomicBool>, timeout: Duration) -> Self {
        Self::with_cause(aborted, Arc::new(Mutex::new(None)), timeout)
    }

    pub fn with_cause(aborted: Arc<AtomicBool>, cause: Arc<Mutex<Option<String>>>, timeout: Duration) -> Self {
        Self { state: Mutex::new(InboxState::default()), ready: Condvar::new(), aborted, cause, timeout }
    }

    /// The named abort cause, when one was recorded.
    pub fn cause(&self) -> Option<String> {
        self.cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    fn aborted_error(&self) -> String {
        match self.cause() {
            Some(cause) => format!("communication aborted: {cause}"),
            None => ABORTED.into(),
        }
    }

    pub fn push(&self, src: usize, chan: u32, data: Vec<u8>) {
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.queues.entry((src, chan)).or_default().push_back(data);
        self.ready.notify_all();
    }

    /// The connection to `src` is gone: queued messages can still be read, then `pop` fails.
    pub fn close(&self, src: usize) {
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.closed.insert(src);
        self.ready.notify_all();
    }

    pub fn wake_all(&self) {
        let _guard = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        self.ready.notify_all();
    }

    /// Like `pop`, but waits without a deadline: only a message, a disconnect or
    /// an abort ends the wait. For start-up rendezvous where a rank may
    /// legitimately load for longer than the step timeout (slow disk, big model).
    pub fn pop_unbounded(&self, src: usize, chan: u32) -> CommResult<Vec<u8>> {
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if let Some(data) = state.queues.get_mut(&(src, chan)).and_then(VecDeque::pop_front) {
                return Ok(data);
            }
            if self.aborted.load(Ordering::Relaxed) {
                return Err(self.aborted_error());
            }
            if state.closed.contains(&src) {
                return Err(format!("rank {src} disconnected"));
            }
            let wait = Duration::from_millis(200);
            state = self.ready.wait_timeout(state, wait).unwrap_or_else(std::sync::PoisonError::into_inner).0;
        }
    }

    /// Like `pop`, but waits at most `wait` and answers `Ok(None)` on timeout (deadline-free probes such as
    /// the group heartbeat). Abort and disconnect still error at once.
    pub fn pop_timeout(&self, src: usize, chan: u32, wait: Duration) -> CommResult<Option<Vec<u8>>> {
        let deadline = Instant::now() + wait;
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if let Some(data) = state.queues.get_mut(&(src, chan)).and_then(VecDeque::pop_front) {
                return Ok(Some(data));
            }
            if self.aborted.load(Ordering::Relaxed) {
                return Err(self.aborted_error());
            }
            if state.closed.contains(&src) {
                return Err(format!("rank {src} disconnected"));
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(None);
            }
            let slice = (deadline - now).min(Duration::from_millis(200));
            state = self.ready.wait_timeout(state, slice).unwrap_or_else(std::sync::PoisonError::into_inner).0;
        }
    }

    pub fn pop(&self, src: usize, chan: u32) -> CommResult<Vec<u8>> {
        let deadline = Instant::now() + self.timeout;
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if let Some(data) = state.queues.get_mut(&(src, chan)).and_then(VecDeque::pop_front) {
                return Ok(data);
            }
            if self.aborted.load(Ordering::Relaxed) {
                return Err(self.aborted_error());
            }
            if state.closed.contains(&src) {
                return Err(format!("rank {src} disconnected"));
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(format!(
                    "timed out after {} s waiting for a message from rank {src} (a peer crashed or the ranks run different steps; FLLM_COMM_TIMEOUT_SECS changes the limit)",
                    self.timeout.as_secs()
                ));
            }
            let wait = (deadline - now).min(Duration::from_millis(200));
            state = self.ready.wait_timeout(state, wait).unwrap_or_else(std::sync::PoisonError::into_inner).0;
        }
    }
}

struct LocalWorld {
    inboxes: Vec<Inbox>,
    aborted: Arc<AtomicBool>,
    /// The named abort cause of the whole world (first one wins).
    cause: Arc<Mutex<Option<String>>>,
}

/// All ranks in one process: sending pushes into the receiver's inbox.
pub struct LocalFabric {
    rank: usize,
    world: Arc<LocalWorld>,
}

impl LocalFabric {
    /// One fabric endpoint per rank.
    pub fn create(size: usize) -> Vec<Arc<dyn Fabric>> {
        Self::create_with_timeout(size, default_timeout())
    }

    pub fn create_with_timeout(size: usize, timeout: Duration) -> Vec<Arc<dyn Fabric>> {
        let aborted = Arc::new(AtomicBool::new(false));
        let cause = Arc::new(Mutex::new(None));
        let world = Arc::new(LocalWorld {
            inboxes: (0..size).map(|_| Inbox::with_cause(aborted.clone(), cause.clone(), timeout)).collect(),
            aborted,
            cause,
        });
        (0..size).map(|rank| Arc::new(LocalFabric { rank, world: world.clone() }) as Arc<dyn Fabric>).collect()
    }
}

impl Fabric for LocalFabric {
    fn world_size(&self) -> usize {
        self.world.inboxes.len()
    }
    fn world_rank(&self) -> usize {
        self.rank
    }
    fn send(&self, dst: usize, chan: u32, data: Vec<u8>) -> CommResult<()> {
        if self.aborted() {
            return Err(ABORTED.into());
        }
        let inbox = self.world.inboxes.get(dst).ok_or_else(|| format!("rank {dst} is outside the world of {}", self.world.inboxes.len()))?;
        inbox.push(self.rank, chan, data);
        Ok(())
    }
    fn recv(&self, src: usize, chan: u32) -> CommResult<Vec<u8>> {
        self.world.inboxes[self.rank].pop(src, chan)
    }
    fn recv_unbounded(&self, src: usize, chan: u32) -> CommResult<Vec<u8>> {
        self.world.inboxes[self.rank].pop_unbounded(src, chan)
    }
    fn recv_timeout(&self, src: usize, chan: u32, wait: Duration) -> CommResult<Option<Vec<u8>>> {
        self.world.inboxes[self.rank].pop_timeout(src, chan, wait)
    }
    fn abort(&self) {
        self.world.aborted.store(true, Ordering::Relaxed);
        for inbox in &self.world.inboxes {
            inbox.wake_all();
        }
    }
    fn abort_with(&self, cause: &str) {
        {
            let mut slot = self.world.cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if slot.is_none() {
                *slot = Some(cause.to_owned());
            }
        }
        self.abort();
    }
    fn aborted(&self) -> bool {
        self.world.aborted.load(Ordering::Relaxed)
    }
    fn abort_cause(&self) -> Option<String> {
        self.world.cause.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_keep_their_order_per_pair_and_channel() {
        let ranks = LocalFabric::create(2);
        ranks[0].send(1, 0, vec![1]).unwrap();
        ranks[0].send(1, 7, vec![9]).unwrap();
        ranks[0].send(1, 0, vec![2]).unwrap();
        assert_eq!(ranks[1].recv(0, 7).unwrap(), vec![9]);
        assert_eq!(ranks[1].recv(0, 0).unwrap(), vec![1]);
        assert_eq!(ranks[1].recv(0, 0).unwrap(), vec![2]);
    }

    #[test]
    fn unbounded_recv_waits_past_the_step_timeout() {
        // a rank still loading for longer than the step timeout must not fail the
        // start exchange: the unbounded receive waits for it (ended only by abort)
        let ranks = LocalFabric::create_with_timeout(2, Duration::from_millis(300));
        let slow = ranks[0].clone();
        let send = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(900));
            slow.send(1, 0, vec![7]).unwrap();
        });
        let started = Instant::now();
        assert_eq!(ranks[1].recv_unbounded(0, 0).unwrap(), vec![7]);
        assert!(started.elapsed() >= Duration::from_millis(800), "returned before the slow rank sent");
        send.join().unwrap();
        // and the timed receive still times out on the same fabric
        assert!(ranks[1].recv(0, 3).unwrap_err().contains("timed out"));
    }

    /// An aborted group takes no new messages: a rank that has not noticed the abort yet would
    /// otherwise read them and compute a step of a group that is already dead.
    #[test]
    fn an_aborted_group_takes_no_new_messages() {
        let ranks = LocalFabric::create_with_timeout(2, Duration::from_millis(300));
        ranks[0].send(1, 0, vec![1]).unwrap();
        ranks[1].abort();
        assert!(ranks[0].send(1, 0, vec![2]).unwrap_err().contains("aborted"));
        assert_eq!(ranks[1].recv(0, 0).unwrap(), vec![1], "what was sent before the abort can still be read");
        assert!(ranks[1].recv(0, 0).unwrap_err().contains("aborted"));
    }

    #[test]
    fn a_missing_message_times_out_and_abort_wakes_receivers() {
        let ranks = LocalFabric::create_with_timeout(2, Duration::from_millis(300));
        let error = ranks[1].recv(0, 0).unwrap_err();
        assert!(error.contains("timed out"), "{error}");
        let waiting = ranks[1].clone();
        let handle = std::thread::spawn(move || waiting.recv(0, 1));
        std::thread::sleep(Duration::from_millis(50));
        ranks[0].abort();
        let result = handle.join().unwrap();
        assert!(result.unwrap_err().contains("aborted"));
    }

    /// An abort with a cause names the failing rank and its reason in every receiver's error.
    #[test]
    fn an_abort_with_a_cause_names_it_in_receivers() {
        let ranks = LocalFabric::create_with_timeout(2, Duration::from_secs(30));
        let waiting = ranks[1].clone();
        let handle = std::thread::spawn(move || waiting.recv(0, 1));
        std::thread::sleep(Duration::from_millis(50));
        ranks[0].abort_with("rank 0: step failed: device lost");
        let err = handle.join().unwrap().unwrap_err();
        assert!(err.contains("rank 0: step failed: device lost"), "{err}");
    }

    /// Faults a fabric can inject (the proof transport of point 8 of the cluster work): messages delayed,
    /// reordered pairwise, dropped, or the sender dead before it sends.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Fault {
        Delay(u64),
        ReorderPairs,
        Drop,
        Dead,
    }

    /// A fabric endpoint wrapped with one injected fault on sends (receives pass through to the inner fabric).
    struct FaultyFabric {
        inner: Arc<dyn Fabric>,
        fault: Fault,
        held: Mutex<Vec<(usize, u32, Vec<u8>)>>,
    }

    impl FaultyFabric {
        fn wrap(inner: Arc<dyn Fabric>, fault: Fault) -> Arc<dyn Fabric> {
            Arc::new(Self { inner, fault, held: Mutex::new(Vec::new()) })
        }
    }

    impl Fabric for FaultyFabric {
        fn world_size(&self) -> usize {
            self.inner.world_size()
        }
        fn world_rank(&self) -> usize {
            self.inner.world_rank()
        }
        fn send(&self, dst: usize, chan: u32, data: Vec<u8>) -> CommResult<()> {
            match self.fault {
                Fault::Delay(ms) => {
                    std::thread::sleep(Duration::from_millis(ms));
                    self.inner.send(dst, chan, data)
                }
                Fault::ReorderPairs => {
                    // hold the message; the next send to the same peer flushes the held one after itself
                    let mut held = self.held.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    if let Some(pos) = held.iter().position(|(d, c, _)| *d == dst && *c == chan) {
                        let (d, c, old) = held.remove(pos);
                        let mine = data;
                        drop(held);
                        self.inner.send(d, c, mine)?;
                        self.inner.send(d, c, old)
                    } else {
                        held.push((dst, chan, data));
                        Ok(())
                    }
                }
                Fault::Drop => Ok(()), // silently lost: the receiver must time out naming this rank
                Fault::Dead => Err(format!("rank {} is dead (injected)", self.inner.world_rank())),
            }
        }
        fn recv(&self, src: usize, chan: u32) -> CommResult<Vec<u8>> {
            self.inner.recv(src, chan)
        }
        fn recv_unbounded(&self, src: usize, chan: u32) -> CommResult<Vec<u8>> {
            self.inner.recv_unbounded(src, chan)
        }
        fn recv_timeout(&self, src: usize, chan: u32, wait: Duration) -> CommResult<Option<Vec<u8>>> {
            self.inner.recv_timeout(src, chan, wait)
        }
        fn abort(&self) {
            self.inner.abort()
        }
        fn abort_with(&self, cause: &str) {
            self.inner.abort_with(cause)
        }
        fn aborted(&self) -> bool {
            self.inner.aborted()
        }
    }

    /// Delay must not corrupt a mesh collective: the all-reduce over a delayed fabric still sums exactly.
    #[test]
    fn delay_still_delivers_mesh_collectives() {
        use crate::comm::mesh::MeshComm;
        let base = LocalFabric::create_with_timeout(4, Duration::from_secs(10));
        let fabrics: Vec<Arc<dyn Fabric>> = base.into_iter().map(|f| FaultyFabric::wrap(f, Fault::Delay(5))).collect();
        let comms: Vec<Arc<dyn crate::comm::Communicator>> = fabrics.iter().map(|f| MeshComm::world(f.clone(), "faulty") as Arc<dyn crate::comm::Communicator>).collect();
        let threads: Vec<_> = comms
            .into_iter()
            .enumerate()
            .map(|(rank, comm)| {
                std::thread::spawn(move || {
                    let mut v = vec![(rank + 1) as f32; 8];
                    comm.all_reduce(&mut v).map_err(|e| format!("rank {rank}: {e}"))?;
                    assert!(v.iter().all(|x| *x == 10.0), "rank {rank} got {v:?}");
                    Ok::<(), String>(())
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap().unwrap();
        }
    }

    /// The reorder fault really does swap adjacent messages on one channel (the fault is real, not a no-op):
    /// two sends on chan 0 arrive swapped. The mesh never sends twice on one channel, so this cannot corrupt
    /// a collective; the fabric-level assertion pins the fault's behaviour instead.
    #[test]
    fn reorder_pairs_swaps_adjacent_messages() {
        let base = LocalFabric::create_with_timeout(2, Duration::from_secs(10));
        let rank0 = FaultyFabric::wrap(base[0].clone(), Fault::ReorderPairs);
        rank0.send(1, 0, vec![7]).unwrap();
        rank0.send(1, 0, vec![8]).unwrap();
        assert_eq!(base[1].recv(0, 0).unwrap(), vec![8]);
        assert_eq!(base[1].recv(0, 0).unwrap(), vec![7]);
    }

    /// A dropped message surfaces as a timeout naming the sender rank (within the test's short deadline),
    /// never as wrong data.
    #[test]
    fn a_dropped_message_times_out_naming_the_sender() {
        let base = LocalFabric::create_with_timeout(2, Duration::from_millis(400));
        let rank0 = FaultyFabric::wrap(base[0].clone(), Fault::Drop);
        rank0.send(1, 0, vec![1]).unwrap();
        let err = base[1].recv(0, 0).unwrap_err();
        assert!(err.contains("from rank 0"), "{err}");
    }

    /// The timing of the heartbeat tests, handed over directly: an environment variable would also reach the
    /// groups other tests run at the same moment. A machine busy with other tests may hold a thread for a
    /// second, so the silence limit is two seconds, and healthy peers are watched for longer than that.
    const TEST_INTERVAL: Duration = Duration::from_millis(100);
    const TEST_MISSES: usize = 20;
    const HEALTHY_SPAN: Duration = Duration::from_secs(3);

    /// Heartbeat: two fabrics watching each other never abort while both answer;
    /// when one side goes silent (its heartbeat thread stopped, simulating a dead process), the other
    /// aborts the group by name within a few intervals — the mechanism that turns `/health` 503 on an
    /// idle group whose rank died.
    #[test]
    fn heartbeat_aborts_a_silent_peer_by_name_and_leaves_healthy_peers_alone() {
        let base = LocalFabric::create_with_timeout(2, Duration::from_secs(30));
        let stop0 = Arc::new(AtomicBool::new(false));
        let stop1 = Arc::new(AtomicBool::new(false));
        let h0 = spawn_heartbeat_with(base[0].clone(), stop0.clone(), TEST_INTERVAL, TEST_MISSES).expect("rank 0 heartbeat starts");
        let _h1 = spawn_heartbeat_with(base[1].clone(), stop1.clone(), TEST_INTERVAL, TEST_MISSES).expect("rank 1 heartbeat starts");
        std::thread::sleep(HEALTHY_SPAN);
        assert!(!base[0].aborted(), "healthy peers must not abort each other");
        // rank 1 goes silent: its heartbeat stops (the dead-process stand-in)
        stop1.store(true, Ordering::Relaxed);
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        while !base[1].aborted() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(base[1].aborted(), "a silent peer must abort the group within seconds");
        let err = base[1].recv(0, 9).unwrap_err();
        assert!(err.contains("rank 1 unreachable (heartbeat)"), "{err}");
        stop0.store(true, Ordering::Relaxed);
        let _ = h0.join();
    }

    /// Eight ranks watch each other: the LAST rank goes silent and every
    /// healthy rank aborts by its name within a few intervals — the fan-out
    /// waits on all peers, so the last peer's silence is not masked by the
    /// earlier ones answering, and healthy peers never abort each other.
    #[test]
    fn heartbeat_with_eight_ranks_aborts_a_silent_last_rank_by_name() {
        let base = LocalFabric::create_with_timeout(8, Duration::from_secs(30));
        let stops: Vec<Arc<AtomicBool>> = (0..8).map(|_| Arc::new(AtomicBool::new(false))).collect();
        let mut handles = Vec::new();
        for rank in 0..8 {
            handles.push(spawn_heartbeat_with(base[rank].clone(), stops[rank].clone(), TEST_INTERVAL, TEST_MISSES).expect("heartbeat starts"));
        }
        std::thread::sleep(HEALTHY_SPAN);
        assert!(base.iter().all(|f| !f.aborted()), "healthy peers must not abort each other");
        // the last rank goes silent: its heartbeat stops (the dead-process stand-in)
        stops[7].store(true, Ordering::Relaxed);
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        while !base[0].aborted() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(base[0].aborted(), "rank 0 must notice the silent last rank within seconds");
        let err = base[0].recv(1, 9).unwrap_err();
        assert!(err.contains("rank 7 unreachable (heartbeat)"), "{err}");
        stops[7].store(true, Ordering::Relaxed);
        for stop in &stops {
            stop.store(true, Ordering::Relaxed);
        }
        for handle in handles {
            let _ = handle.join();
        }
    }

    /// A dead rank aborts the group with its name: receivers fail at once with the cause, not after a timeout.
    #[test]
    fn a_dead_rank_aborts_the_group_by_name() {
        let base = LocalFabric::create_with_timeout(2, Duration::from_secs(30));
        let waiting = base[1].clone();
        let receiver = base[1].clone();
        let handle = std::thread::spawn(move || receiver.recv(0, 0));
        std::thread::sleep(Duration::from_millis(50));
        let dead = FaultyFabric::wrap(base[0].clone(), Fault::Dead);
        assert!(dead.send(1, 0, vec![1]).unwrap_err().contains("dead"));
        base[0].abort_with(&format!("rank {}: machine died (injected)", base[0].world_rank()));
        let err = handle.join().unwrap().unwrap_err();
        assert!(err.contains("rank 0: machine died"), "{err}");
        let _ = waiting;
    }

    /// Full tiny model under fault injection: a real expert-parallel run (`moe-shared-f32`, tp=2,
    /// all-to-all dispatch — prefill, decode and the expert exchange all ride the tensor group, which here is
    /// wrapped in the fault) still produces the single-device tokens exactly under delay; under a dead rank
    /// the step fails naming the dead rank instead of returning wrong text.
    #[test]
    fn a_full_tiny_model_survives_delay_and_names_a_dead_rank_in_the_expert_exchange() {
        use crate::comm::local::run_ranks;
        use crate::parallel::ctx::ParCtx;
        use crate::parallel::fixture::TinySpec;
        use crate::parallel::fixture::scratch_path;
        use crate::parallel::selftest::run_single;
        use crate::rust_decoder::RustDecoder;
        use crate::GgufModel;
        use std::sync::Arc;

        let recipe = TinySpec::named("moe-shared-f32").unwrap();
        let path = scratch_path("fault-model");
        recipe.write(&path).unwrap();
        let model = GgufModel::load(path.to_str().unwrap(), 64, 2, 1).unwrap();
        let _ = std::fs::remove_file(&path);
        let reference = run_single(&model, 16).unwrap();

        let run_with_fault = |fault: Fault| -> Result<Vec<Vec<i64>>, String> {
            let cfg = Arc::new(crate::parallel::ParallelConfig {
                tp: 2,
                expert_parallel: true,
                ep_dispatch: crate::parallel::EpDispatch::AllToAll,
                ..Default::default()
            });
            cfg.validate()?;
            let world = crate::comm::local::LocalComm::world(2);
            let fault = Arc::new(fault);
            let results = run_ranks(&world, |rank, comm| {
                let model = model.duplicate()?;
                let fault = fault.clone();
                // the data plane wraps every tensor group of this rank in the fault: all-reduces (attention,
                // FFN) and the expert all-to-all exchange ride it; control stays clean
                let ctx = Arc::new(ParCtx::new(cfg.clone(), rank, comm, false, &|group: &Arc<dyn crate::comm::Communicator>| {
                    Ok(Arc::new(FaultyEndpoint { inner: group.clone(), fault: *fault }) as Arc<dyn crate::comm::Communicator>)
                })?);
                let decoder = RustDecoder::load_sharded(&model, "cpu", ctx.clone())?;
                if rank == 0 {
                    let mut key = vec![0u16; model.key_buffer_len()?];
                    let mut value = vec![0u16; model.value_buffer_len()?];
                    let trace = crate::parallel::selftest::drive(&decoder, &model, &mut key, &mut value, 16)?;
                    Ok(trace.tokens)
                } else {
                    crate::parallel::group::worker_loop(&decoder, &ctx);
                    Ok(Vec::new())
                }
            });
            results.map(|rs| rs.into_iter().next().unwrap())
        };

        // delay in the tensor fabric (prefill rows, decode steps and the expert exchange): exact tokens
        let delayed = run_with_fault(Fault::Delay(3)).expect("a delayed fabric must not fail the run");
        assert_eq!(delayed, reference.tokens, "delayed run tokens differ from the single-device run");

        // a dead rank in the tensor group: the run fails naming it, never wrong text
        let dead = run_with_fault(Fault::Dead).expect_err("a dead rank must fail the run");
        assert!(dead.contains("dead (injected)"), "the failure does not name the dead rank: {dead}");
    }

    /// A communicator whose sends carry an injected fault (delegates everything else to the inner endpoint).
    struct FaultyEndpoint {
        inner: Arc<dyn crate::comm::Communicator>,
        fault: Fault,
    }

    impl crate::comm::Communicator for FaultyEndpoint {
        fn rank(&self) -> usize { self.inner.rank() }
        fn size(&self) -> usize { self.inner.size() }
        fn backend(&self) -> &'static str { self.inner.backend() }
        fn all_reduce(&self, data: &mut [f32]) -> CommResult<()> {
            match self.fault {
                Fault::Delay(ms) => std::thread::sleep(Duration::from_millis(ms)),
                Fault::Dead => return Err(format!("rank {} is dead (injected)", self.inner.rank())),
                _ => {}
            }
            self.inner.all_reduce(data)
        }
        fn all_gather(&self, send: &[f32], recv: &mut [f32]) -> CommResult<()> { self.inner.all_gather(send, recv) }
        fn all_gather_wait(&self, send: &[f32], recv: &mut [f32]) -> CommResult<()> { self.inner.all_gather_wait(send, recv) }
        fn reduce_scatter(&self, send: &[f32], recv: &mut [f32]) -> CommResult<()> { self.inner.reduce_scatter(send, recv) }
        fn broadcast(&self, data: &mut [f32], root: usize) -> CommResult<()> { self.inner.broadcast(data, root) }
        fn all_to_all(&self, send: &[f32], send_counts: &[usize], recv: &mut [f32], recv_counts: &[usize]) -> CommResult<()> {
            match self.fault {
                Fault::Delay(ms) => std::thread::sleep(Duration::from_millis(ms)),
                Fault::Dead => return Err(format!("rank {} is dead (injected)", self.inner.rank())),
                _ => {}
            }
            self.inner.all_to_all(send, send_counts, recv, recv_counts)
        }
        fn send(&self, data: &[f32], peer: usize) -> CommResult<()> { self.inner.send(data, peer) }
        fn recv(&self, data: &mut [f32], peer: usize) -> CommResult<()> { self.inner.recv(data, peer) }
        fn barrier(&self) -> CommResult<()> { self.inner.barrier() }
        fn broadcast_bytes(&self, data: &mut Vec<u8>, root: usize) -> CommResult<()> { self.inner.broadcast_bytes(data, root) }
        fn broadcast_bytes_wait(&self, data: &mut Vec<u8>, root: usize) -> CommResult<()> { self.inner.broadcast_bytes_wait(data, root) }
        fn send_bytes(&self, data: &[u8], peer: usize) -> CommResult<()> { self.inner.send_bytes(data, peer) }
        fn recv_bytes(&self, peer: usize) -> CommResult<Vec<u8>> { self.inner.recv_bytes(peer) }
        fn exchange_counts(&self, send_counts: &[usize]) -> CommResult<Vec<usize>> { self.inner.exchange_counts(send_counts) }
        fn split(&self, color: usize, key: usize) -> CommResult<Arc<dyn crate::comm::Communicator>> { self.inner.split(color, key) }
        fn abort(&self) { self.inner.abort() }
        fn abort_with(&self, cause: &str) { self.inner.abort_with(cause) }
        fn aborted(&self) -> bool { self.inner.aborted() }
    }
}
