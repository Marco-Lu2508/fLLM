//! Native speech recognition with Qwen3-ASR (`Qwen/Qwen3-ASR-0.6B`, and the
//! 1.7B size with the same code): the audio tower ([`encoder`]), audio file
//! decoding and VAD segmentation ([`decode`]), the shared transcription core
//! over the engine's Qwen3 decoder ([`transcribe`]) and the realtime
//! `SpeechToText` adapter ([`realtime_stt`]).
//!
//! The old Whisper encoder in `vision/audio.rs` is untouched by this work: it
//! stays a documented stub with no loader, and nothing here calls it.
//!
//! Entry points:
//! - REST `/v1/audio/transcriptions` and `/v1/audio/translations`
//!   (`server/api/audio.rs`) drive [`transcribe::transcribe_decoded`] through the
//!   runtime worker.
//! - The realtime builder connects `/v1/realtime` to
//!   [`realtime_stt::RealtimeStt`], which implements
//!   `fllm_audio::realtime::SpeechToText` over the same core: each job
//!   transcribes the buffered utterance and reports incremental deltas as the
//!   generation proceeds, honouring the session's cancel token.

pub mod decode;
pub mod encoder;
pub mod profile;
pub mod realtime_stt;
pub mod transcribe;

pub use decode::{decode_audio, DecodedAudio, Segment, SegmentConfig};
pub use encoder::{Qwen3AsrConfig, Qwen3AsrEncoder};
pub use transcribe::{language_name, parse_output, TranscribeOptions, TranscriptResult};
