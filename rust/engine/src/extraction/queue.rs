//! The queue of the extraction server.
//!
//! A job is a request with one or more units (one text of a batch, or one set of questions). The units of the
//! open jobs are handed out in turn, one per job, so a short request does not wait for a long batch.
//!
//! A unit that is alone uses every thread. As soon as several units are open each thread computes a unit of its
//! own: many short matrix products share badly between threads, whole texts share well. A request that arrives
//! then waits until the first of these threads is free.
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use tokio::sync::oneshot;

/// Why a job has no result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Failure {
    /// The server ends before the job was finished.
    Stopping,
    /// The client is gone.
    Cancelled,
    /// The unit reported an error or panicked.
    Failed(String),
}

type Reply<P> = oneshot::Sender<Result<Vec<P>, Failure>>;

struct Progress<P> {
    parts: Vec<Option<P>>,
    left: usize,
    reply: Option<Reply<P>>,
}

struct Job<W, P> {
    work: W,
    units: usize,
    cancelled: Arc<AtomicBool>,
    progress: Mutex<Progress<P>>,
}

impl<W, P> Job<W, P> {
    /// Answers the job with `failure` (once) and ends its running units at their next check.
    fn fail(&self, failure: Failure) {
        self.cancelled.store(true, Ordering::Relaxed);
        if let Some(reply) = lock(&self.progress).reply.take() {
            // The receiver is gone when the client left: nobody to tell.
            reply.send(Err(failure)).ok();
        }
    }

    fn finish(&self, index: usize, part: P) {
        let mut progress = lock(&self.progress);
        progress.parts[index] = Some(part);
        progress.left -= 1;
        if progress.left == 0 {
            let parts = progress.parts.iter_mut().filter_map(Option::take).collect();
            if let Some(reply) = progress.reply.take() {
                reply.send(Ok(parts)).ok();
            }
        }
    }

    fn abandoned(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed) || lock(&self.progress).reply.as_ref().is_none_or(|r| r.is_closed())
    }
}

struct State<W, P> {
    /// Jobs with units nobody has taken yet, and the index of the next one.
    waiting: VecDeque<(Arc<Job<W, P>>, usize)>,
    /// One entry per unit that is being computed.
    running: Vec<Arc<Job<W, P>>>,
    stopping: bool,
}

type Unit<W, P> = (Arc<Job<W, P>>, usize);

impl<W, P> State<W, P> {
    /// The next unit, one job after the other.
    fn claim(&mut self) -> Option<Unit<W, P>> {
        while let Some((job, index)) = self.waiting.pop_front() {
            if job.abandoned() {
                job.fail(Failure::Cancelled);
                continue;
            }
            if index + 1 < job.units {
                self.waiting.push_back((job.clone(), index + 1));
            }
            self.running.push(job.clone());
            return Some((job, index));
        }
        None
    }
}

pub(super) struct Queue<W, P> {
    state: Mutex<State<W, P>>,
    changed: Condvar,
    /// Units that panicked.
    pub panics: AtomicU64,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

impl<W, P> Default for Queue<W, P> {
    fn default() -> Self {
        Self {
            state: Mutex::new(State { waiting: VecDeque::new(), running: Vec::new(), stopping: false }),
            changed: Condvar::new(),
            panics: AtomicU64::new(0),
        }
    }
}

impl<W: Send + Sync, P: Send> Queue<W, P> {
    /// Adds a job of `units` units. The parts of the answer have the order of the units.
    pub fn submit(&self, work: W, units: usize, cancelled: Arc<AtomicBool>) -> Result<oneshot::Receiver<Result<Vec<P>, Failure>>, Failure> {
        let (reply, receive) = oneshot::channel();
        if units == 0 {
            reply.send(Ok(Vec::new())).ok();
            return Ok(receive);
        }
        let progress = Mutex::new(Progress { parts: (0..units).map(|_| None).collect(), left: units, reply: Some(reply) });
        let mut state = lock(&self.state);
        if state.stopping {
            return Err(Failure::Stopping);
        }
        state.waiting.push_back((Arc::new(Job { work, units, cancelled, progress }), 0));
        drop(state);
        self.changed.notify_all();
        Ok(receive)
    }

    /// Takes no more jobs and answers those that still have units waiting. Jobs whose last units are being
    /// computed may finish (see [`Self::abort`]).
    pub fn stop(&self) {
        let mut state = lock(&self.state);
        state.stopping = true;
        for (job, _) in std::mem::take(&mut state.waiting) {
            job.fail(Failure::Stopping);
        }
        drop(state);
        self.changed.notify_all();
    }

    /// Answers what is still being computed and ends it at its next check (one layer of the encoder).
    pub fn abort(&self) {
        for job in &lock(&self.state).running {
            job.fail(Failure::Stopping);
        }
    }

    pub fn idle(&self) -> bool {
        let state = lock(&self.state);
        state.waiting.is_empty() && state.running.is_empty()
    }

    /// Computes units until [`Self::stop`]. `run` works on the rayon pool it is called in.
    pub fn drive(&self, pool: &rayon::ThreadPool, run: impl Fn(&W, usize, &AtomicBool) -> Result<P, String> + Sync) -> Result<(), String> {
        let threads = pool.current_num_threads();
        let singles = (0..if threads > 1 { threads } else { 0 })
            .map(|_| rayon::ThreadPoolBuilder::new().num_threads(1).thread_name(|_| "fllm-extract".into()).build())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        while let Some((unit, alone)) = self.first() {
            if alone || threads == 1 {
                pool.install(|| self.perform(unit, &run));
                continue;
            }
            let first = Mutex::new(Some(unit));
            pool.broadcast(|context| {
                let mut unit = lock(&first).take().or_else(|| self.next());
                while let Some(claimed) = unit {
                    singles[context.index()].install(|| crate::cpu_spin::serial(|| self.perform(claimed, &run)));
                    unit = self.next();
                }
            });
        }
        Ok(())
    }

    /// Waits for work; the flag says that no other unit is waiting. `None` when the queue stops.
    fn first(&self) -> Option<(Unit<W, P>, bool)> {
        let mut state = lock(&self.state);
        loop {
            if let Some(unit) = state.claim() {
                return Some((unit, state.waiting.is_empty()));
            }
            if state.stopping {
                return None;
            }
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The next unit for a thread that works on its own. `None` when nothing is open any more; as long as
    /// another thread computes, this one waits for new jobs.
    fn next(&self) -> Option<Unit<W, P>> {
        let mut state = lock(&self.state);
        loop {
            if let Some(unit) = state.claim() {
                return Some(unit);
            }
            if state.stopping || state.running.is_empty() {
                return None;
            }
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn perform(&self, (job, index): Unit<W, P>, run: &(impl Fn(&W, usize, &AtomicBool) -> Result<P, String> + Sync)) {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&job.work, index, &job.cancelled)));
        match outcome {
            Ok(Ok(part)) => job.finish(index, part),
            // A unit that was told to end reports an error as well; the client is gone or has its answer.
            Ok(Err(_)) if job.cancelled.load(Ordering::Relaxed) => job.fail(Failure::Cancelled),
            Ok(Err(error)) => job.fail(Failure::Failed(error)),
            Err(_) => {
                self.panics.fetch_add(1, Ordering::Relaxed);
                job.fail(Failure::Failed("extraction worker panicked".into()));
            }
        }
        let mut state = lock(&self.state);
        if let Some(at) = state.running.iter().position(|other| Arc::ptr_eq(other, &job)) {
            state.running.swap_remove(at);
        }
        drop(state);
        self.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn pool(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
    }

    fn flag() -> Arc<AtomicBool> {
        Arc::new(AtomicBool::new(false))
    }

    /// Units are handed out one per job, also to a job that arrives while a batch is running, and the parts
    /// of an answer keep their order.
    #[test]
    fn a_short_job_is_next_after_the_running_unit() {
        let queue = Arc::new(Queue::<&'static str, String>::default());
        let batch = queue.submit("batch", 6, flag()).unwrap();
        let order = Arc::new(Mutex::new(Vec::new()));
        let (started_tx, started) = mpsc::channel();
        let (go, go_rx) = mpsc::channel::<()>();
        let go_rx = Mutex::new(go_rx);
        let worker = {
            let (queue, order) = (queue.clone(), order.clone());
            std::thread::spawn(move || {
                queue.drive(&pool(1), |name, index, _| {
                    started_tx.send(()).unwrap();
                    if *name == "batch" && index == 1 {
                        go_rx.lock().unwrap().recv().unwrap();
                    }
                    order.lock().unwrap().push(format!("{name}{index}"));
                    Ok(format!("{name}{index}"))
                })
            })
        };
        started.recv().unwrap();
        started.recv().unwrap(); // the second text of the batch is running
        let short = queue.submit("short", 1, flag()).unwrap();
        go.send(()).unwrap();
        assert_eq!(short.blocking_recv().unwrap().unwrap(), ["short0"]);
        assert_eq!(batch.blocking_recv().unwrap().unwrap(), ["batch0", "batch1", "batch2", "batch3", "batch4", "batch5"]);
        queue.stop();
        worker.join().unwrap().unwrap();
        // One text of the batch was in front of the short job at most.
        let place = order.lock().unwrap().iter().position(|n| n == "short0").unwrap();
        assert!(place <= 3, "{:?}", order.lock().unwrap());
    }

    /// Several open texts are computed at the same time, each on a pool of one thread; a text that is alone
    /// has the whole pool.
    #[test]
    fn a_batch_runs_one_text_per_thread_and_a_single_text_on_all() {
        let queue = Arc::new(Queue::<usize, usize>::default());
        let batch = queue.submit(3, 3, flag()).unwrap();
        let worker = {
            let queue = queue.clone();
            std::thread::spawn(move || {
                let together = std::sync::Barrier::new(3);
                queue.drive(&pool(3), |units, _, _| {
                    if *units == 3 {
                        together.wait(); // passes only when three units run at once
                    }
                    Ok(rayon::current_num_threads())
                })
            })
        };
        assert_eq!(batch.blocking_recv().unwrap().unwrap(), [1, 1, 1]);
        while !queue.idle() {
            std::thread::yield_now();
        }
        // The threads of the batch leave their round before the next job is taken.
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(queue.submit(1, 1, flag()).unwrap().blocking_recv().unwrap().unwrap(), [3]);
        queue.stop();
        worker.join().unwrap().unwrap();
    }

    /// Errors and panics end their own job only.
    #[test]
    fn a_failing_unit_ends_its_job_and_nothing_else() {
        let queue = Arc::new(Queue::<&'static str, usize>::default());
        let jobs = ["panic", "error", "good"].map(|name| queue.submit(name, 4, flag()).unwrap());
        let worker = {
            let queue = queue.clone();
            std::thread::spawn(move || {
                queue.drive(&pool(2), |name, index, _| match (*name, index) {
                    ("panic", 1) => panic!("expected by the test"),
                    ("error", 2) => Err("no".into()),
                    _ => Ok(index),
                })
            })
        };
        let [panicked, error, good] = jobs.map(|job| job.blocking_recv().unwrap());
        assert_eq!(panicked, Err(Failure::Failed("extraction worker panicked".into())));
        assert_eq!(error, Err(Failure::Failed("no".into())));
        assert_eq!(good, Ok(vec![0, 1, 2, 3]));
        assert_eq!(queue.panics.load(Ordering::Relaxed), 1);
        queue.stop();
        worker.join().unwrap().unwrap();
    }

    /// `stop` answers what waits and lets the last running unit finish; `abort` ends that one too.
    #[test]
    fn stopping_answers_every_open_job() {
        let queue = Arc::new(Queue::<&'static str, usize>::default());
        let (started_tx, started) = mpsc::channel();
        let worker = {
            let queue = queue.clone();
            std::thread::spawn(move || {
                queue.drive(&pool(1), |_, index, cancelled| {
                    started_tx.send(()).unwrap();
                    while !cancelled.load(Ordering::Relaxed) {
                        std::thread::yield_now();
                    }
                    Err(format!("unit {index} cancelled"))
                })
            })
        };
        let running = queue.submit("running", 1, flag()).unwrap();
        started.recv().unwrap();
        let waiting = queue.submit("waiting", 5, flag()).unwrap();
        queue.stop();
        assert_eq!(waiting.blocking_recv().unwrap(), Err(Failure::Stopping));
        assert_eq!(queue.submit("late", 1, flag()).err(), Some(Failure::Stopping));
        assert!(!queue.idle(), "the running unit goes on after stop");
        queue.abort();
        assert_eq!(running.blocking_recv().unwrap(), Err(Failure::Stopping));
        worker.join().unwrap().unwrap();
        assert!(queue.idle());
    }

    /// The units of a client that left are skipped.
    #[test]
    fn a_client_that_left_is_not_computed_for() {
        let queue = Arc::new(Queue::<&'static str, usize>::default());
        drop(queue.submit("dropped", 8, flag()).unwrap());
        let left = flag();
        let gone = queue.submit("flagged", 8, left.clone()).unwrap();
        left.store(true, Ordering::Relaxed);
        let stays = queue.submit("stays", 2, flag()).unwrap();
        let worker = {
            let queue = queue.clone();
            std::thread::spawn(move || {
                queue.drive(&pool(2), |name, index, _| {
                    assert_eq!(*name, "stays");
                    Ok(index)
                })
            })
        };
        assert_eq!(stays.blocking_recv().unwrap(), Ok(vec![0, 1]));
        assert_eq!(gone.blocking_recv().unwrap(), Err(Failure::Cancelled));
        assert_eq!(queue.panics.load(Ordering::Relaxed), 0);
        queue.stop();
        worker.join().unwrap().unwrap();
    }
}
