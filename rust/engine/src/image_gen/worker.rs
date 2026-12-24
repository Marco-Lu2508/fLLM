//! The thread that runs image models.
//!
//! The matrix products of the CUDA backend keep their buffers and plans per thread. A server that takes any thread of its pool for a request would leave
//! them behind on the device whenever that thread ends (a few hundred MB per picture), so every picture is computed on this one.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{channel, Sender};
use std::sync::{LazyLock, Mutex, PoisonError};

type Job = Box<dyn FnOnce() + Send>;

/// Runs `job` on the image thread and waits for its result. The jobs run one after the other; a job that panics is an error and does not end the thread.
/// A job must not call this function itself.
pub fn on_image_thread<T: Send + 'static>(job: impl FnOnce() -> T + Send + 'static) -> Result<T, String> {
    static JOBS: LazyLock<Mutex<Option<Sender<Job>>>> = LazyLock::new(|| {
        let (jobs, queue) = channel::<Job>();
        let thread = std::thread::Builder::new().name("fllm-image".into()).stack_size(8 << 20).spawn(move || {
            for job in queue {
                job();
            }
        });
        Mutex::new(thread.is_ok().then_some(jobs))
    });
    let (done, result) = channel();
    let job: Job = Box::new(move || {
        let _ = done.send(catch_unwind(AssertUnwindSafe(job)));
    });
    let jobs = JOBS.lock().unwrap_or_else(PoisonError::into_inner).clone();
    jobs.ok_or("the image thread could not be started")?.send(job).map_err(|_| "the image thread has ended")?;
    match result.recv() {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(panic)) => {
            let text = panic.downcast_ref::<String>().map(String::as_str).or_else(|| panic.downcast_ref::<&str>().copied());
            Err(format!("the image model stopped with an internal error: {}", text.unwrap_or("no message")))
        }
        Err(_) => Err("the image thread has ended".to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use super::on_image_thread;

    #[test]
    fn every_job_runs_on_the_same_thread_whoever_asks_for_it() {
        let id = || on_image_thread(|| std::thread::current().id()).unwrap();
        let first = id();
        assert_ne!(first, std::thread::current().id());
        let others: Vec<_> = (0..4).map(|_| std::thread::spawn(move || on_image_thread(|| std::thread::current().id()).unwrap())).collect();
        assert!(others.into_iter().all(|t| t.join().unwrap() == first));
        // a panic is reported and the thread goes on
        let err = on_image_thread(|| -> u32 { panic!("tile {} is missing", 7) }).unwrap_err();
        assert!(err.contains("tile 7 is missing"), "{err}");
        assert_eq!(id(), first);
    }
}
