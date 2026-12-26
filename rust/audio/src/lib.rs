//! Audio foundation for realtime voice conversations: a small crate that does not
//! depend on the engine, so it builds and tests quickly on its own.
//!
//! What exists here (see `docs/audio.md` for the exact state):
//! - WAV and raw PCM in and out (16 and 24 bit, float), mono downmix, mono out.
//! - A band-limited streaming resampler for any rate from 8 to 192 kHz.
//! - G.711 mu-law and A-law encode/decode.
//! - Log-mel front ends matching the transformers Whisper and Qwen3-ASR feature
//!   extractors (radix-2 FFT, streaming form included).
//! - The Qwen3-TTS 12 Hz speech codec decoder (and encoder) in FP32, multithreaded,
//!   with a streaming form whose chunks join to the one-shot result.
//! - A native Silero VAD (weights from the MIT upstream ONNX file, no ONNX runtime)
//!   plus a pure turn controller state machine.
//! - Echo handling: a partitioned-block frequency-domain adaptive filter.
//! - The OpenAI Realtime API protocol as types plus a pure session state machine,
//!   driven by three streaming, cancellable traits (speech-to-text, language
//!   model, text-to-speech). Test doubles for those traits live in the tests only.

#![allow(
    clippy::chunks_exact_to_as_chunks,
    clippy::too_many_arguments,
    clippy::needless_range_loop
)]

pub mod aec;
pub mod codec;
pub mod g711;
pub mod mel;
pub mod realtime;
pub mod resample;
pub mod vad;
pub mod wav;

/// Every error this crate reports names its reason; there is no silent fallback.
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, PartialEq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<String> for Error {
    fn from(s: String) -> Self {
        Error(s)
    }
}

impl From<&str> for Error {
    fn from(s: &str) -> Self {
        Error(s.to_string())
    }
}

pub(crate) fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error(msg.into()))
}
