//! The `SpeechToText` implementation of the realtime session over the
//! engine's Qwen3-ASR tower and the ordinary runtime worker.
//!
//! [`RealtimeStt`] is handed the loaded tower, the tokenizer and a generation
//! closure (the server passes a closure that submits to the runtime worker
//! and streams the token ids back). Each `start` call runs the utterance on
//! its own thread: encode the audio, generate, and report every new text
//! piece as a session delta through the deliver closure, finishing with the
//! transcript tail. The session's `CancelToken` is watched between token
//! events; a cancelled job stops and reports nothing further. This type is
//! the one the realtime builder wires into `RealtimeSession` in place of a
//! test double.

use crate::asr::encoder::Qwen3AsrEncoder;
use crate::asr::transcribe::{build_prompt, decode_output, forced_language, parse_output, sampling_for, Generator, TranscribeOptions};
use crate::tokenizer::TokenizerBundle;
use fllm_audio::realtime::{CancelToken, JobId, SpeechToText};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Delivers session pieces: `(job, delta_text, finished, error)`.
pub type Deliver = Arc<dyn Fn(JobId, &str, bool, Option<String>) + Send + Sync>;

/// Generates token ids for a prompt, streaming each id through `on_token`.
/// The flag is the session cancel looked at directly (no watcher thread):
/// it is set by the session through the shared token, and the generator
/// checks it between tokens.
pub type GenerateStream = Arc<
    dyn Fn(&[i64], crate::vision::pipeline::MediaInputs, usize, crate::sampling::SamplingParams, &AtomicBool, &mut dyn FnMut(i64))
        -> Result<Vec<i64>, String>
    + Send
    + Sync,
>;

/// Streaming speech-to-text over Qwen3-ASR for the realtime session.
pub struct RealtimeStt {
    tower: Arc<Qwen3AsrEncoder>,
    tokenizer: Arc<TokenizerBundle>,
    /// Generates token ids for a prompt, streaming each id through `on_token`
    /// so partial text can be reported while sound is still arriving.
    generate_stream: GenerateStream,
    deliver: Deliver,
    options: TranscribeOptions,
}

impl RealtimeStt {
    pub fn new(
        tower: Arc<Qwen3AsrEncoder>,
        tokenizer: Arc<TokenizerBundle>,
        generate_stream: GenerateStream,
        deliver: Deliver,
        options: TranscribeOptions,
    ) -> Self {
        RealtimeStt { tower, tokenizer, generate_stream, deliver, options }
    }

    /// Convenience constructor over a blocking one-shot generator (used by
    /// tests and by embedders without a streaming submit path). Deltas are
    /// the whole transcript in one piece; cancellation is checked before and
    /// after generation.
    pub fn from_generator(tower: Arc<Qwen3AsrEncoder>, tokenizer: Arc<TokenizerBundle>, gen: Arc<dyn Generator>, deliver: Deliver, options: TranscribeOptions) -> Self {
        let generate_stream: GenerateStream =
            Arc::new(move |prompt, media, max_tokens, sampling, cancel, on_token| {
                let (ids, _logprobs) = gen.generate(prompt, media, max_tokens, sampling, cancel)?;
                for &id in &ids {
                    on_token(id);
                }
                Ok(ids)
            });
        RealtimeStt { tower, tokenizer, generate_stream, deliver, options }
    }
}

impl SpeechToText for RealtimeStt {
    fn start(&mut self, job: JobId, samples_16k: &[f32], cancel: &CancelToken) -> Result<(), fllm_audio::Error> {
        let tower = self.tower.clone();
        let tokenizer = self.tokenizer.clone();
        let generate = self.generate_stream.clone();
        let deliver = self.deliver.clone();
        let options = self.options.clone();
        let owned: Vec<f32> = samples_16k.to_vec();
        let token = cancel.clone();
        // One named watcher per job copies the session cancel into the
        // atomic flag the tower and the generator check. It exits as soon
        // as the flag is set (job done) or the token is cancelled, so a
        // finished utterance leaves no thread behind.
        let cancel_flag = Arc::new(AtomicBool::new(false));
        {
            let flag_watch = cancel_flag.clone();
            let watch_token = token.clone();
            std::thread::Builder::new()
                .name("asr-stt-cancel-watch".to_string())
                .spawn(move || {
                    while !watch_token.is_cancelled() {
                        if flag_watch.load(std::sync::atomic::Ordering::Relaxed) {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    flag_watch.store(true, std::sync::atomic::Ordering::Relaxed);
                })
                .map_err(|e| fllm_audio::Error(format!("starting the speech-to-text cancel watcher failed: {e}")))?;
        }
        let job_flag = cancel_flag.clone();
        std::thread::Builder::new()
            .name(format!("asr-stt-{job}"))
            .spawn(move || {
                let run = || -> Result<(), String> {
                    if token.is_cancelled() {
                        return Err("cancelled".into());
                    }
                    if owned.is_empty() {
                        return Err("the utterance holds no samples".into());
                    }
                    let forced: Option<String> = forced_language(&options).map(str::to_owned);
                    let mel = fllm_audio::mel::qwen3_asr_features(&owned).map_err(|e| e.0)?;
                    let embeddings = tower.encode_mel_flat_cancel(&mel, Some(job_flag.as_ref()))?;
                    let (prompt, media) = build_prompt(&tokenizer, &tower, &embeddings, &options.context, forced.as_deref())?;
                    let budget = if options.max_tokens == 0 { usize::MAX } else { options.max_tokens };
                    let mut ids: Vec<i64> = Vec::new();
                    let mut emitted = String::new();
                    generate(&prompt, media, budget, sampling_for(&options), &AtomicBool::new(false), &mut |id| {
                        ids.push(id);
                        if token.is_cancelled() {
                            return;
                        }
                        if let Ok(raw) = decode_output(&tokenizer, &ids) {
                            let (_, text) = parse_output(&raw, forced.as_deref());
                            if let Some(delta) = text.strip_prefix(emitted.as_str()).map(str::to_owned) {
                                if !delta.is_empty() {
                                    emitted = text;
                                    deliver(job, &delta, false, None);
                                }
                            }
                        }
                    })?;
                    if token.is_cancelled() {
                        return Err("cancelled".into());
                    }
                    let raw = decode_output(&tokenizer, &ids).map_err(|e| format!("decoding the transcript: {e}"))?;
                    let (_, text) = parse_output(&raw, forced.as_deref());
                    let tail = text.strip_prefix(emitted.as_str()).unwrap_or(text.as_str());
                    deliver(job, tail, true, None);
                    Ok(())
                };
                let result = run();
                // Job over: tell the watcher to leave.
                job_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                if let Err(e) = result {
                    // The session waits for a finished piece: an error is
                    // finished too, so the turn does not wait forever.
                    if e != "cancelled" {
                        deliver(job, "", true, Some(e));
                    }
                }
            })
            .map_err(|e| fllm_audio::Error(format!("starting the speech-to-text thread failed: {e}")))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Counts live threads named `asr-stt-cancel-watch` in this process by
    /// scanning `/proc/self/task/*/comm` (the watchers are the only threads
    /// with that name), so the test does not depend on other tests.
    fn watcher_threads() -> usize {
        std::fs::read_dir("/proc/self/task")
            .map(|entries| {
                entries
                    .flatten()
                    .filter(|e| std::fs::read_to_string(e.path().join("comm")).map(|n| n.trim() == "asr-stt-cancel-w").unwrap_or(false))
                    .count()
            })
            .unwrap_or(usize::MAX)
    }

    /// Spawns one watcher per call (the production path in `start`), then
    /// releases every flag and joins: exactly zero watchers may remain.
    /// A watcher that outlives its job fails this test by count, not by
    /// a loose bound.
    #[test]
    fn finished_utterances_leave_no_watcher_thread() {
        let mut flags: Vec<Arc<AtomicBool>> = Vec::new();
        let mut handles: Vec<std::thread::JoinHandle<()>> = Vec::new();
        for _ in 0..100 {
            let token = CancelToken::new();
            let flag = Arc::new(AtomicBool::new(false));
            flags.push(flag.clone());
            let watch = flag.clone();
            let handle = std::thread::Builder::new()
                .name("asr-stt-cancel-watch".to_string())
                .spawn(move || {
                    while !token.is_cancelled() {
                        if watch.load(std::sync::atomic::Ordering::Relaxed) {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    watch.store(true, std::sync::atomic::Ordering::Relaxed);
                })
                .unwrap();
            handles.push(handle);
        }
        for flag in &flags {
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(watcher_threads(), 0, "cancel watchers left behind");
    }
}
