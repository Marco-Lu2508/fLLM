//! Native speech recognition with Qwen3-ASR (`Qwen/Qwen3-ASR-0.6B`, and the
//! 1.7B size with the same code): the audio tower ([`encoder`]), audio file
//! decoding and VAD segmentation ([`decode`]) and the transcription core over
//! the engine's Qwen3 decoder ([`transcribe`]).
//!
//! The old Whisper encoder in `vision/audio.rs` is untouched by this work: it
//! stays a documented stub with no loader, and nothing here calls it.
//!
//! Entry points:
//! - REST `/v1/audio/transcriptions` and `/v1/audio/translations`
//!   (`server/api/audio.rs`) drive [`transcribe::transcribe_decoded`] through the
//!   runtime worker.

pub mod decode;
pub mod encoder;
pub mod profile;
pub mod transcribe;

pub use decode::{decode_audio, DecodedAudio, Segment, SegmentConfig};
pub use encoder::{Qwen3AsrConfig, Qwen3AsrEncoder};
pub use transcribe::{language_name, parse_output, TranscribeOptions, TranscriptResult};
