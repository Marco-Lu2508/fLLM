//! Fair queue of tenant requests with priority classes (deficit round robin).
//!
//! Every tenant (key id) has its own queue. One picker decides, in exactly one place:
//! when a place frees (or a waiter arrives to a free place), it gives the place to the
//! tenant whose turn it is. A turn is as many admissions as the tenant's weight
//! (`priority + 2`, clamped 1..=8), so weight 4 against weight 2 runs two to one while
//! both wait, and the lower class still runs in every round. The credit of a turn lasts
//! over many calls of the picker, because a loaded fleet frees one place at a time. A
//! tenant arriving behind twenty waiting requests of another is served after at most one
//! turn of the others, and a tenant that goes idle loses its credit.
//!
//! The queue **limits what runs**: at most `places` requests run at once (the backends'
//! sequence slots, learned from the engines). Each waiter sleeps on its own oneshot,
//! completed by the picker — no broadcast notification (which a release between the
//! check and the sleep could lose), no polling. `capacity` bounds the waiting room
//! only: a request that arrives at a full waiting room is refused at once with the
//! caller's 429 + Retry-After. Dropping a waiter (the client left) withdraws its
//! entry and closes its channel, so a dead head never blocks the tenants behind it.
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

struct Entry {
    id: u64,
    priority: i32,
    enqueued: Instant,
    admit: oneshot::Sender<()>,
    /// Set by the pump when it counts this entry as running; the waiting guard
    /// reads it on drop, so a cancel that races the admission returns the place
    /// instead of losing it (running stays exact under random cancels).
    admitted: Arc<std::sync::atomic::AtomicBool>,
}

pub struct FairQueue {
    capacity: usize,
    state: Mutex<QueueState>,
    next_id: AtomicU64,
}

struct QueueState {
    waiting: HashMap<String, VecDeque<Entry>>,
    deficit: HashMap<String, i64>,
    /// Tenant admitted last (the next turn goes to the one after it, see `pump_locked`).
    last_served: Option<String>,
    /// Tenant whose turn is running: it goes on while it has credit. A refill ends the turn.
    turn: Option<String>,
    /// The round order of the previous pass (for the rotation successor).
    prev_round: Vec<String>,
    running: usize,
    /// Places that may run at once (learned from the backends; None = nobody told us yet).
    places: Option<usize>,
    /// Completions of the last 60 seconds (the measured rate behind a
    /// `Retry-After`: with W waiters ahead and R completions per second, a
    /// waiter's fair share comes after about W/R seconds).
    completions: VecDeque<Instant>,
}

impl FairQueue {
    /// A queue whose waiting room holds `capacity` requests (0 = 1024).
    pub fn new(capacity: usize) -> FairQueue {
        FairQueue { capacity: capacity.max(1), state: Mutex::new(QueueState { waiting: HashMap::new(), deficit: HashMap::new(), last_served: None, turn: None, prev_round: Vec::new(), running: 0, places: None, completions: VecDeque::new() }), next_id: AtomicU64::new(1) }
    }

    pub fn weight(priority: i32) -> u64 {
        (i64::from(priority) + 2).clamp(1, 8) as u64
    }

    /// Sets how many requests may run at once (the fleet's sequence slots) and admits
    /// as many waiters as the new places allow.
    pub fn set_places(&self, places: usize) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.places = Some(places.max(1));
        self.pump_locked(&mut state);
    }

    fn places_open(&self, state: &QueueState) -> bool {
        match state.places {
            None => true,
            Some(places) => state.running < places,
        }
    }

    /// Registers a request and sleeps on its own channel until the picker admits it,
    /// the waiting room is full (`Err(retry_after)`), or the caller goes away (the
    /// registration is withdrawn by the guard's drop). The wait is bounded by
    /// `wait` (the caller's queue-timeout setting); a request that waited that
    /// long is refused with a `Retry-After` from the measured completion rate
    /// (the queue never says "full" about a queue with one waiter in it).
    pub async fn enqueue(self: &Arc<Self>, tenant: &str, priority: i32) -> Result<QueuePermit, Duration> {
        self.enqueue_within(tenant, priority, Duration::from_secs(120)).await
    }

    /// As [`FairQueue::enqueue`], with the wait bound the caller chose.
    pub async fn enqueue_within(self: &Arc<Self>, tenant: &str, priority: i32, wait: Duration) -> Result<QueuePermit, Duration> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (admit_tx, admit_rx) = oneshot::channel();
        let admitted = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let withdrawn = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let guard = WaitingGuard { queue: self.clone(), tenant: tenant.to_owned(), entry_id: id, admitted: admitted.clone(), withdrawn: withdrawn.clone() };
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let waiting: usize = state.waiting.values().map(VecDeque::len).sum();
            if waiting >= self.capacity {
                return Err(Self::retry_after_locked(&state, waiting));
            }
            state.waiting.entry(tenant.to_owned()).or_default().push_back(Entry { id, priority, enqueued: Instant::now(), admit: admit_tx, admitted });
            // arriving may itself open a round (a free place and nobody else waiting)
            self.pump_locked(&mut state);
        }
        // Wait bound: a waiter that stands behind a full fleet for longer than
        // the caller's setting is refused with the caller's 429 instead of
        // holding its connection (and handler task) without bound. The guard
        // drops with this future, so the entry leaves the queue and the place
        // it would have taken goes to the next waiter.
        let admitted = match tokio::time::timeout(wait, admit_rx).await {
            Ok(inner) => inner,
            Err(_) => {
                let retry = {
                    let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    let waiting: usize = state.waiting.values().map(VecDeque::len).sum();
                    Self::retry_after_locked(&state, waiting)
                };
                return Err(retry);
            }
        };
        match admitted {
            Ok(()) => {
                // Cancel race: the pump counted this place and set the flag, the
                // owning future was cancelled before it could poll again, and the
                // guard dropped (withdraw returned the place exactly once). The
                // value still arrives here, but no live caller owns the permit:
                // refuse instead of handing out a permit whose place was already
                // returned (that would leak a phantom running place).
                if guard.withdrawn.load(Ordering::Relaxed) {
                    return Err(Duration::from_secs(0));
                }
                std::mem::forget(guard);
                Ok(QueuePermit { queue: self.clone(), tenant: tenant.to_owned(), entry_id: id })
            }
            Err(_) => {
                // the entry was withdrawn under us (we were dropped) or the queue is gone
                let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                let waiting: usize = state.waiting.values().map(VecDeque::len).sum();
                Err(Self::retry_after_locked(&state, waiting))
            }
        }
    }

    /// Seconds a refused waiter should wait before retrying: the time its fair
    /// share takes at the measured completion rate (waiters ahead divided by
    /// completions per second over the last minute), at least 1 second and at
    /// most 30. With no measured rate yet (a cold queue) the honest answer is
    /// a short pause, never a claim about a full queue.
    fn retry_after_locked(state: &QueueState, waiting: usize) -> Duration {
        let now = Instant::now();
        let window = Duration::from_secs(60);
        let recent = state.completions.iter().filter(|t| now.duration_since(**t) <= window).count() as f64;
        if recent >= 1.0 {
            let rate = recent / 60.0;
            let secs = (waiting as f64 / rate).ceil().clamp(1.0, 30.0);
            Duration::from_secs(secs as u64)
        } else {
            Duration::from_secs(1)
        }
    }

    /// Admits while places are free: weighted round robin, decided in this one place.
    ///
    /// A refill gives every waiting tenant as many admissions as its weight
    /// (`priority + 2`, clamped 1..=8), and the next refill comes only when no waiting
    /// tenant has credit left. The credit therefore outlives the call: a loaded fleet
    /// frees one place at a time, and a pump that started a new round at every call gave
    /// each tenant one admission in turn, whatever its weight. The tenant whose turn it is
    /// goes on until its credit is spent, then the next one with credit in round order follows,
    /// so a tenant that arrives behind twenty waiting requests of another is served after
    /// at most one quantum of the others. A tenant whose queue empties loses its credit.
    ///
    /// The loop ends: every step fills a place, removes the entry of a waiter that left,
    /// or refills, and after a refill every waiting tenant can pay, so a fill or a removal
    /// follows. It ends with no place free or nobody waiting.
    fn pump_locked(&self, state: &mut QueueState) {
        while self.places_open(state) {
            // tenants with waiting work, in the order their heads arrived
            let mut heads: Vec<(Instant, u64, String)> = state
                .waiting
                .iter()
                .filter_map(|(tenant, queue)| queue.front().map(|head| (head.enqueued, head.id, tenant.clone())))
                .collect();
            if heads.is_empty() {
                state.prev_round.clear();
                state.deficit.clear();
                break;
            }
            heads.sort();
            let round: Vec<String> = heads.into_iter().map(|(_, _, tenant)| tenant).collect();
            let has_credit = |tenant: &String| state.deficit.get(tenant).is_some_and(|credit| *credit >= 1);
            let current = state.turn.as_ref().filter(|tenant| round.contains(tenant) && has_credit(tenant)).cloned();
            let start = Self::successor_start(&state.prev_round, &round, state.last_served.as_deref());
            let next = current.or_else(|| (0..round.len()).map(|step| &round[(start + step) % round.len()]).find(|tenant| has_credit(tenant)).cloned());
            let Some(tenant) = next else {
                for tenant in &round {
                    let weight = state.waiting.get(tenant).and_then(|queue| queue.front()).map_or(1, |head| Self::weight(head.priority) as i64);
                    state.deficit.insert(tenant.clone(), weight);
                }
                state.turn = None; // nobody takes two turns in a row while others wait
                continue;
            };
            if self.admit_head_locked(state, &tenant) {
                state.last_served = Some(tenant.clone());
            }
            state.turn = Some(tenant);
            state.prev_round = round;
        }
    }

    /// Where the next round starts: the successor of `last` in the previous
    /// round if still waiting, else the successor of `last` in this round,
    /// else the front. A tenant served last never opens two rounds in a row
    /// while another waits.
    fn successor_start(prev: &[String], round: &[String], last: Option<&str>) -> usize {
        let Some(last) = last else { return 0 };
        if let Some(pos) = prev.iter().position(|t| t == last) {
            for step in 1..=prev.len() {
                let candidate = &prev[(pos + step) % prev.len()];
                if let Some(at) = round.iter().position(|t| t == candidate) {
                    return at;
                }
            }
        }
        if let Some(at) = round.iter().position(|t| t == last) {
            return (at + 1) % round.len();
        }
        0
    }

    /// Admits the head of one tenant when it has credit and a live channel:
    /// counts the place, spends the credit, and hands the place back (with the
    /// credit) when the waiter is already gone. `true`: a place was given.
    fn admit_head_locked(&self, state: &mut QueueState, tenant: &str) -> bool {
        let entry = match state.waiting.get_mut(tenant) {
            Some(queue) => match queue.pop_front() {
                Some(entry) => entry,
                None => return false,
            },
            None => return false,
        };
        entry.admitted.store(true, Ordering::Relaxed);
        let emptied = state.waiting.get(tenant).is_none_or(|queue| queue.is_empty());
        if emptied {
            state.waiting.remove(tenant);
            state.deficit.insert(tenant.to_owned(), 0);
        } else {
            *state.deficit.entry(tenant.to_owned()).or_insert(0) -= 1;
        }
        state.running += 1;
        if entry.admit.send(()).is_err() {
            // the waiter was gone: give the place (and the spent credit) back
            state.running -= 1;
            if state.waiting.contains_key(tenant) {
                *state.deficit.entry(tenant.to_owned()).or_insert(0) += 1;
            }
            return false;
        }
        true
    }

    /// Number of requests waiting right now (all tenants).
    pub fn waiting(&self) -> usize {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.waiting.values().map(VecDeque::len).sum()
    }

    pub fn running(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).running
    }

    fn release(&self, _tenant: &str) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.running = state.running.saturating_sub(1);
        // the measured completion rate (for Retry-After): one place came back
        state.completions.push_back(Instant::now());
        let cutoff = Instant::now() - Duration::from_secs(60);
        while state.completions.front().is_some_and(|t| *t < cutoff) {
            state.completions.pop_front();
        }
        self.pump_locked(&mut state);
    }

    fn withdraw(&self, tenant: &str, entry_id: u64, admitted: &Arc<std::sync::atomic::AtomicBool>, withdrawn: &Arc<std::sync::atomic::AtomicBool>) {
        withdrawn.store(true, Ordering::Relaxed);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(queue) = state.waiting.get_mut(tenant) {
            queue.retain(|entry| entry.id != entry_id);
            if queue.is_empty() {
                state.waiting.remove(tenant);
            }
        }
        // A cancel can race the admission: the pump popped the entry and counted
        // the running place, but the waiter was dropped before it could take the
        // permit. The flag says the place is ours to return; without this the
        // place would leak and every later waiter would stand behind a dead head.
        if admitted.load(Ordering::Relaxed) {
            state.running = state.running.saturating_sub(1);
        }
        // a withdrawn head may unblock the next tenant's round
        self.pump_locked(&mut state);
    }
}

/// Removes a still-waiting entry when its owner goes away (client left). The entry's
/// oneshot closes with it, so a concurrent pump hands the place to the next head.
struct WaitingGuard {
    queue: Arc<FairQueue>,
    tenant: String,
    entry_id: u64,
    admitted: Arc<std::sync::atomic::AtomicBool>,
    /// Set by `withdraw` when this guard's drop ran: the enqueue future checks
    /// it on the Ok path so a cancel that raced the admission cannot hand out
    /// a permit whose place was already returned.
    withdrawn: Arc<std::sync::atomic::AtomicBool>,
}

impl Drop for WaitingGuard {
    fn drop(&mut self) {
        self.queue.withdraw(&self.tenant, self.entry_id, &self.admitted, &self.withdrawn);
    }
}

/// Guard of one admitted request; also the running-place counter of the queue.
pub struct QueuePermit {
    queue: Arc<FairQueue>,
    tenant: String,
    #[allow(dead_code)]
    entry_id: u64,
}

impl Drop for QueuePermit {
    fn drop(&mut self) {
        self.queue.release(&self.tenant);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_follow_the_priority_class() {
        assert_eq!(FairQueue::weight(-5), 1);
        assert_eq!(FairQueue::weight(0), 2);
        assert_eq!(FairQueue::weight(2), 4);
        assert_eq!(FairQueue::weight(99), 8);
    }

    #[tokio::test]
    async fn places_limit_what_runs_and_a_full_room_refuses() {
        let queue = Arc::new(FairQueue::new(2));
        queue.set_places(1);
        let first = queue.enqueue("x", 0).await.unwrap();
        let queue2 = queue.clone();
        let waiting = tokio::spawn(async move { queue2.enqueue("y", 0).await.map(|_| ()) });
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(queue.waiting(), 1, "one waits while the only place runs");
        drop(first);
        assert!(tokio::time::timeout(Duration::from_secs(2), waiting).await.unwrap().is_ok(), "the waiter runs once the place frees");

        let tiny = Arc::new(FairQueue::new(1));
        tiny.set_places(1);
        let _held = tiny.enqueue("x", 0).await.unwrap();
        let second = tokio::spawn({ let q = tiny.clone(); async move { q.enqueue("y", 0).await } });
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(tiny.enqueue("z", 0).await.is_err(), "the waiting room holds one");
        drop(second);
    }

    #[tokio::test]
    async fn dropping_a_waiter_withdraws_its_entry() {
        let queue = Arc::new(FairQueue::new(8));
        queue.set_places(1);
        let _held = queue.enqueue("a", 0).await.unwrap();
        let queue2 = queue.clone();
        let waiter = tokio::spawn(async move { queue2.enqueue("b", 0).await });
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(queue.waiting(), 1);
        waiter.abort();
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(queue.waiting(), 0, "the aborted waiter's entry is gone");
    }

    /// Review point 1A: one place, twenty waiting of one tenant, then one of another —
    /// the second tenant is served at its share, not as number 21.
    #[tokio::test]
    async fn a_late_tenant_is_not_number_21_of_21() {
        let queue = Arc::new(FairQueue::new(64));
        queue.set_places(1);
        let held = queue.enqueue("big", 0).await.unwrap();
        // The order is recorded at admission, inside each task: with one
        // place the next admission can only follow this task's permit drop,
        // so this is the admission order itself (a watcher awaiting the
        // handle records completion order, which lags admissions behind it).
        let order = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let mut handles = Vec::new();
        for i in 0..20 {
            let queue = queue.clone();
            let order = order.clone();
            handles.push(tokio::spawn(async move {
                let _permit = queue.enqueue("big", 0).await.unwrap();
                order.lock().unwrap().push(format!("big{i}"));
            }));
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        let small = {
            let queue = queue.clone();
            let order = order.clone();
            tokio::spawn(async move {
                let _permit = queue.enqueue("small", 0).await.unwrap();
                order.lock().unwrap().push("SMALL".to_owned());
            })
        };
        let mut watchers = Vec::new();
        for handle in handles {
            watchers.push(tokio::spawn(async move {
                handle.await.unwrap();
            }));
        }
        watchers.push(tokio::spawn(async move {
            small.await.unwrap();
        }));
        drop(held);
        for watcher in watchers {
            watcher.await.unwrap();
        }
        let order = order.lock().unwrap().clone();
        let position = order.iter().position(|name| name == "SMALL").expect("small was served") + 1;
        assert!(position <= 3, "SMALL served as number {position} of 21, order: {order:?}");
        assert_eq!(order.len(), 21);
    }

    /// Review point 1B: weight 4 against weight 2 — two to one while both wait, and the
    /// lower class runs (no starvation).
    #[tokio::test]
    async fn higher_priority_runs_twice_as_often_and_never_starves_the_lower() {
        let queue = Arc::new(FairQueue::new(64));
        queue.set_places(1);
        let held = queue.enqueue("vip", 2).await.unwrap();
        // 10 normal first, then 20 vip (the review's B shape, reversed arrival)
        // admission order, recorded inside each task (see the test above)
        let order = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let mut handles = Vec::new();
        for i in 0..10 {
            let queue = queue.clone();
            let order = order.clone();
            handles.push(tokio::spawn(async move {
                let _permit = queue.enqueue("normal", 0).await.unwrap();
                order.lock().unwrap().push(format!("n{i}"));
            }));
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        for i in 0..20 {
            let queue = queue.clone();
            let order = order.clone();
            handles.push(tokio::spawn(async move {
                let _permit = queue.enqueue("vip", 2).await.unwrap();
                order.lock().unwrap().push(format!("v{i}"));
            }));
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let mut watchers = Vec::new();
        for handle in handles {
            watchers.push(tokio::spawn(async move {
                handle.await.unwrap();
            }));
        }
        drop(held);
        for watcher in watchers {
            watcher.await.unwrap();
        }
        let order = order.lock().unwrap().clone();
        assert_eq!(order.len(), 30);
        let first_vip_run = order.iter().position(|name| name.starts_with('v')).unwrap();
        let first_normal = order.iter().position(|name| name.starts_with('n')).unwrap();
        assert!(first_normal < 30, "the normal class ran: {order:?}");
        assert!(first_vip_run <= 2, "vip leads by its weight, order starts {order:?}");
        // no run of 20 vip before the first normal (starvation), and normals interleave
        let vip_before_first_normal = order[..first_normal].iter().filter(|name| name.starts_with('v')).count();
        assert!(vip_before_first_normal <= 4, "vip ran {vip_before_first_normal} before the first normal: {order:?}");
    }

    /// Review point 2: nobody waits while a place is free, under random cancels.
    #[tokio::test]
    async fn nobody_waits_while_a_place_is_free_under_random_cancels() {
        let queue = Arc::new(FairQueue::new(256));
        queue.set_places(4);
        let mut handles = Vec::new();
        for i in 0..120 {
            let queue = queue.clone();
            let hold = Duration::from_millis((i % 7) as u64);
            handles.push(tokio::spawn(async move {
                let permit = queue.enqueue(&format!("t{}", i % 5), 0).await;
                if let Ok(permit) = permit {
                    tokio::time::sleep(hold).await;
                    drop(permit);
                    true
                } else {
                    false
                }
            }));
            if i % 11 == 5 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        }
        // cancel a random third of the waiters mid-flight
        let mut results = Vec::new();
        for (index, handle) in handles.into_iter().enumerate() {
            if index % 3 == 0 {
                handle.abort();
            }
            results.push(handle);
        }
        for handle in results {
            let _ = tokio::time::timeout(Duration::from_secs(10), handle).await;
        }
        assert_eq!(queue.waiting(), 0, "no waiter is stranded with free places");
        assert_eq!(queue.running(), 0, "all places came back");
    }
    /// Property: after every operation either no place is free or nobody waits.
    /// A randomised run with enqueues, releases and cancels checks the statement
    /// at quiescent points (after settling, a stranded waiter would show as
    /// waiting > 0 with running < places): the pump never stops with a free
    /// place and a live waiter behind it.
    #[tokio::test]
    async fn after_every_operation_either_no_place_is_free_or_nobody_waits() {
        let queue = Arc::new(FairQueue::new(512));
        queue.set_places(3);
        // xorshift: deterministic pseudo-random operations without a rng crate
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut handles: Vec<tokio::task::JoinHandle<bool>> = Vec::new();
        let mut held: Vec<QueuePermit> = Vec::new();
        for round in 0..400 {
            match next() % 3 {
                0 => {
                    let q = queue.clone();
                    let tenant = format!("t{}", next() % 4);
                    let priority = (next() % 3) as i32;
                    handles.push(tokio::spawn(async move {
                        match q.enqueue(&tenant, priority).await {
                            Ok(permit) => {
                                tokio::time::sleep(Duration::from_millis(next() % 3)).await;
                                drop(permit);
                                true
                            }
                            Err(_) => false,
                        }
                    }));
                }
                1 => {
                    if !handles.is_empty() {
                        let at = (next() as usize) % handles.len();
                        handles.swap_remove(at).abort();
                    }
                }
                _ => {
                    if let Some(permit) = held.pop() {
                        drop(permit);
                    } else if let Ok(permit) = queue.clone().enqueue("direct", 0).await {
                        held.push(permit);
                    }
                }
            }
            if round % 40 == 39 {
                // quiescent point: let the pump settle, then the property must hold
                tokio::time::sleep(Duration::from_millis(20)).await;
                let waiting = queue.waiting();
                let running = queue.running();
                assert!(waiting == 0 || running >= 3, "round {round}: {waiting} waiting with only {running} of 3 places used");
            }
        }
        for handle in handles {
            let _ = tokio::time::timeout(Duration::from_secs(10), handle).await;
        }
        drop(held);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(queue.waiting(), 0, "no waiter is stranded with free places");
        assert_eq!(queue.running(), 0, "all places came back");
    }

    #[tokio::test]
    async fn a_waiter_past_its_bound_is_refused_with_a_measured_retry_after() {
        let queue = Arc::new(FairQueue::new(64));
        queue.set_places(1);
        let held = queue.enqueue("a", 0).await.unwrap();
        // no completion yet: the cold answer is a short pause, never "full"
        let cold = tokio::spawn({
            let q = queue.clone();
            async move { q.enqueue_within("b", 0, Duration::from_millis(150)).await }
        });
        let cold_retry = tokio::time::timeout(Duration::from_secs(3), cold).await.unwrap().unwrap().err().expect("refused past the bound");
        assert_eq!(cold_retry, Duration::from_secs(1), "a cold queue answers a one-second pause: {cold_retry:?}");
        // measure a rate: free the held place, then complete 6 short runs
        // (6 completions in well under a minute) so a measured rate exists
        drop(held);
        for _ in 0..6 {
            let permit = queue.enqueue("a", 0).await.unwrap();
            drop(permit);
        }
        let held = queue.enqueue("a", 0).await.unwrap();
        let started = Instant::now();
        let timed = queue.enqueue_within("b", 0, Duration::from_millis(120)).await;
        let retry = timed.err().expect("the bound refuses the second waiter");
        assert!(started.elapsed() >= Duration::from_millis(100), "it waited its bound, not refused early");
        assert!(retry >= Duration::from_secs(1) && retry <= Duration::from_secs(30), "retry-after from the measured rate: {retry:?}");
        assert_eq!(queue.waiting(), 0, "the refused waiter left the queue");
        drop(held);
        assert_eq!(queue.running(), 0, "all places came back");
    }

    /// Shares of two tenants that both wait, while places come back one at a time.
    async fn shares(places: usize, first: i32, second: i32) -> (usize, usize) {
        let queue = Arc::new(FairQueue::new(4096));
        queue.set_places(places);
        let order = Arc::new(Mutex::new(Vec::<usize>::new()));
        let mut tasks = Vec::new();
        for (tenant, priority) in [first, second].into_iter().enumerate() {
            for _ in 0..150 {
                let (queue, order) = (queue.clone(), order.clone());
                tasks.push(tokio::spawn(async move {
                    let permit = queue.enqueue(&format!("t{tenant}"), priority).await.expect("admitted");
                    order.lock().unwrap().push(tenant);
                    tokio::time::sleep(Duration::from_millis(3)).await;
                    drop(permit);
                }));
            }
        }
        for task in tasks {
            task.await.unwrap();
        }
        let order = order.lock().unwrap();
        // the places given before the second tenant arrived do not count
        let window = &order[places..places + 90];
        let of_first = window.iter().filter(|tenant| **tenant == 0).count();
        (of_first, window.len() - of_first)
    }

    #[tokio::test]
    async fn the_weight_decides_the_share_while_places_free_one_by_one() {
        for (places, first, second) in [(1, 2, 0), (1, 6, 0), (1, 0, 0), (4, 2, 0), (16, 6, 0), (1, 6, -1), (1, 0, 2)] {
            let (a, b) = shares(places, first, second).await;
            let (wa, wb) = (FairQueue::weight(first) as f64, FairQueue::weight(second) as f64);
            let want = 90.0 * wa / (wa + wb);
            assert!((a as f64 - want).abs() <= wa.max(wb), "{places} places, weight {wa} against {wb}: {a} to {b}, expected about {want:.0} of 90");
        }
    }
}
