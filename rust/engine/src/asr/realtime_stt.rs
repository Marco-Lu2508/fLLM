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
use crate::asr::transcribe::{build_prompt, parse_output, sampling_for, Generator, TranscribeOptions};
use crate::tokenizer::TokenizerBundle;
use fllm_audio::realtime::{CancelToken, JobId, SpeechToText};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Delivers session pieces: `(job, delta_text, finished, error)`.
pub type Deliver = Arc<dyn Fn(JobId, &str, bool, Option<String>) + Send + Sync>;

/// Streaming speech-to-text over Qwen3-ASR for the realtime session.
pub struct RealtimeStt {
    tower: Arc<Qwen3AsrEncoder>,
    tokenizer: Arc<TokenizerBundle>,
    /// Generates token ids for a prompt, streaming each id through `on_token`
    /// so partial text can be reported while sound is still arriving.
    generate_stream: Arc<dyn Fn(&[i64], crate::vision::pipeline::MediaInputs, usize, crate::sampling::SamplingParams, &AtomicBool, &mut dyn FnMut(i64)) -> Result<(), String> + Send + Sync>,
    deliver: Deliver,
    options: TranscribeOptions,
}

impl RealtimeStt {
    pub fn new(
        tower: Arc<Qwen3AsrEncoder>,
        tokenizer: Arc<TokenizerBundle>,
        generate_stream: Arc<dyn Fn(&[i64], crate::vision::pipeline::MediaInputs, usize, crate::sampling::SamplingParams, &AtomicBool, &mut dyn FnMut(i64)) -> Result<(), String> + Send + Sync>,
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
        let generate_stream: Arc<dyn Fn(&[i64], crate::vision::pipeline::MediaInputs, usize, crate::sampling::SamplingParams, &AtomicBool, &mut dyn FnMut(i64)) -> Result<(), String> + Send + Sync> =
            Arc::new(move |prompt, media, max_tokens, sampling, cancel, on_token| {
                let ids = gen.generate(prompt, media, max_tokens, sampling, cancel)?;
                for id in ids {
                    on_token(id);
                }
                Ok(())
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
        let flag = cancel_flag(cancel);
        std::thread::Builder::new()
            .name(format!("asr-stt-{job}"))
            .spawn(move || {
                let run = || -> Result<(), String> {
                    if flag.load(Ordering::Relaxed) {
                        return Err("cancelled".into());
                    }
                    if owned.is_empty() {
                        return Err("the utterance holds no samples".into());
                    }
                    let forced = if options.translate { Some("English".to_owned()) } else { options.language.clone() };
                    let mel = fllm_audio::mel::qwen3_asr_features(&owned).map_err(|e| e.0)?;
                    let embeddings = tower.encode_mel(&mel)?;
                    let (prompt, media) = build_prompt(&tokenizer, &tower, &embeddings, &options.context, forced.as_deref())?;
                    let budget = if options.max_tokens == 0 { usize::MAX } else { options.max_tokens };
                    let mut ids: Vec<i64> = Vec::new();
                    let mut emitted = String::new();
                    generate(&prompt, media, budget, sampling_for(&options), &flag, &mut |id| {
                        ids.push(id);
                        if flag.load(Ordering::Relaxed) {
                            return;
                        }
                        if let Ok(raw) = tokenizer.decode(&ids.iter().map(|&i| i as u32).collect::<Vec<_>>(), true) {
                            let (_, text) = parse_output(&raw, forced.as_deref());
                            if let Some(delta) = text.strip_prefix(emitted.as_str()).map(str::to_owned) {
                                if !delta.is_empty() {
                                    emitted = text;
                                    deliver(job, &delta, false, None);
                                }
                            }
                            // Replacement (the language tag resolved, or the
                            // parse changed): deliver the full text once;
                            // the session accumulates, so only send the
                            // suffix beyond what it already has is wrong
                            // here. Send nothing: the final piece below
                            // carries the complete transcript minus what
                            // was emitted as a prefix-compatible tail.
                        }
                    })?;
                    if flag.load(Ordering::Relaxed) {
                        return Err("cancelled".into());
                    }
                    let raw = tokenizer.decode(&ids.iter().map(|&i| i as u32).collect::<Vec<_>>(), true).map_err(|e| format!("decoding the transcript: {e}"))?;
                    let (_, text) = parse_output(&raw, forced.as_deref());
                    let tail = text.strip_prefix(emitted.as_str()).unwrap_or(text.as_str());
                    deliver(job, tail, true, None);
                    Ok(())
                };
                if let Err(e) = run() {
                    if e != "cancelled" {
                        deliver(job, "", false, Some(e));
                    }
                }
            })
            .map_err(|e| fllm_audio::Error(format!("starting the speech-to-text thread failed: {e}")))?;
        Ok(())
    }
}

/// Bridges the session cancel token into the atomic flag the generator path
/// watches. The thread polls the token directly through this adapter.
fn cancel_flag(token: &CancelToken) -> Arc<AtomicBool> {
    let flag = Arc::new(AtomicBool::new(false));
    let watch = flag.clone();
    let t = token.clone();
    std::thread::spawn(move || loop {
        if t.is_cancelled() {
            watch.store(true, Ordering::Relaxed);
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    });
    flag
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_token_stops_the_watcher() {
        let token = CancelToken::new();
        let flag = cancel_flag(&token);
        token.cancel();
        let mut waited = 0;
        while !flag.load(Ordering::Relaxed) && waited < 100 {
            std::thread::sleep(std::time::Duration::from_millis(10));
            waited += 1;
        }
        assert!(flag.load(Ordering::Relaxed));
    }
}
