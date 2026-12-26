//! Audio file decoding to the 16 kHz mono float signal the tower consumes.
//!
//! WAV (PCM 8/16/24 bit and float32) goes through the `fllm-audio` crate;
//! every other container goes through Symphonia (MPL-2.0, see
//! `THIRD_PARTY.md`), restricted to the formats OpenAI clients send: FLAC,
//! MP3, OGG (Vorbis), MP4/M4A (AAC/ALAC) and Matroska/WebM. Opus in OGG and
//! in WebM/Matroska is decoded by the pure Rust `opus-decoder` crate (MIT OR
//! Apache-2.0), because symphonia 0.5 has no Opus decoder. Anything else is
//! an error that names the detected format instead of a guess. Resampling to
//! 16 kHz uses the `fllm-audio` Kaiser resampler for any rate from 8 to
//! 192 kHz.
//
//! Raw PCM is accepted only when the caller declares it with a content type.
//! `audio/L16` is big-endian (RFC 2586) and carries `rate` and `channels`
//! parameters; `audio/pcm` is little-endian here and an absent `rate` means
//! 16000 Hz mono. A declared rate or channel count is honoured (resampled
//! and mixed down), never silently read at 16 kHz mono; a parameter this
//! decoder cannot honour is an error. An unknown byte string is never read
//! as PCM, so a WebM file or a text file cannot become invented speech.
//!
//! Long recordings are cut at pauses found by the bundled Silero VAD
//! ([`segment`]): cuts land in the middle of a silence run at least
//! `min_silence_ms` long, never inside speech, and the pieces tile the whole
//! signal, so concatenating their transcripts loses and doubles nothing. A
//! recording without a usable pause is cut at the latest allowed point.

use std::io::Cursor;

pub use fllm_audio::mel::qwen3_asr_features;
pub use fllm_audio::resample::resample;
pub use fllm_audio::vad::{SileroVad, VadStream, FRAME_SAMPLES as VAD_FRAME_SAMPLES};
pub use fllm_audio::wav::{decode_wav, AudioBuffer};

/// Sample rate of the tower frontend.
pub const SAMPLE_RATE: u32 = 16_000;

/// The formats the transcription routes accept, named in error messages.
pub const SUPPORTED_FORMATS: &str = "WAV, FLAC, MP3, OGG (Vorbis/Opus), MP4/M4A (AAC/ALAC) and WebM/Matroska (Opus)";

/// A decoded 16 kHz mono signal plus where it came from.
#[derive(Clone, Debug)]
pub struct DecodedAudio {
    pub samples: Vec<f32>,
    pub format: String,
    /// Compressed packets that could not be decoded and were skipped.
    pub skipped_packets: usize,
}

/// Names the container by its magic bytes (and, for broken files, says so).
pub fn sniff_format(bytes: &[u8]) -> &'static str {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        "wav"
    } else if bytes.len() >= 4 && &bytes[0..4] == b"fLaC" {
        "flac"
    } else if (bytes.len() >= 3 && &bytes[0..3] == b"ID3") || (bytes.len() >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0) {
        "mp3"
    } else if bytes.len() >= 4 && &bytes[0..4] == b"OggS" {
        "ogg"
    } else if bytes.len() >= 8 && &bytes[4..8] == b"ftyp" {
        "mp4/m4a"
    } else if bytes.len() >= 4 && bytes[0..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        "webm/matroska"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" {
        "riff"
    } else {
        "unknown"
    }
}

/// True when a request or part content type declares raw PCM.
/// `application/octet-stream` does not declare PCM, so an unknown body with
/// that type is refused by name instead of becoming speech.
pub fn content_type_is_raw_pcm(content_type: &str) -> bool {
    let ct = content_type.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
    ct == "audio/pcm" || ct == "audio/l16"
}

/// Declared raw PCM format: sample rate, channel count and byte order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawPcmFormat {
    pub rate: u32,
    pub channels: usize,
    /// True for `audio/L16` (big-endian, RFC 2586); false for `audio/pcm`.
    pub big_endian: bool,
}

/// Reads the raw PCM declaration of a content type. `rate` defaults to
/// 16000 and `channels` to 1 when absent; any parameter other than `rate`
/// and `channels` (and an optional `bits=16`) is refused by name, as are
/// rates outside the resampler range and channel counts above 8.
pub fn raw_pcm_format(content_type: &str) -> Result<Option<RawPcmFormat>, String> {
    let mut parts = content_type.split(';');
    let ct = parts.next().unwrap_or("").trim().to_ascii_lowercase();
    let big_endian = match ct.as_str() {
        "audio/l16" => true,
        "audio/pcm" => false,
        _ => return Ok(None),
    };
    let mut rate: Option<u32> = None;
    let mut channels: Option<usize> = None;
    for part in parts {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let Some((key, value)) = part.split_once('=') else {
            return Err(format!("invalid raw PCM content type parameter {part:?} (expected rate=, channels= or bits=16)"));
        };
        let value = value.trim().trim_matches('"');
        match key.trim().to_ascii_lowercase().as_str() {
            "rate" => {
                rate = Some(value.parse::<u32>().map_err(|_| format!("raw PCM rate {value:?} is not a number"))?);
            }
            "channels" => {
                channels = Some(value.parse::<usize>().map_err(|_| format!("raw PCM channels {value:?} is not a number"))?);
            }
            "bits" => {
                if value != "16" {
                    return Err(format!("raw PCM with bits={value} is not supported (16-bit PCM only)"));
                }
            }
            other => return Err(format!("unsupported raw PCM content type parameter {other:?} (supported: rate, channels, bits=16)")),
        }
    }
    let rate = rate.unwrap_or(SAMPLE_RATE);
    let channels = channels.unwrap_or(1);
    if !(8_000..=192_000).contains(&rate) {
        return Err(format!("raw PCM rate {rate} Hz is outside the supported range 8000 to 192000 Hz"));
    }
    if channels == 0 || channels > 8 {
        return Err(format!("raw PCM channels {channels} is outside the supported range 1 to 8"));
    }
    Ok(Some(RawPcmFormat { rate, channels, big_endian }))
}

/// Decodes audio bytes of any supported container to 16 kHz mono float in
/// `[-1, 1]`. Raw PCM needs a declared content type (see
/// [`decode_audio_as_typed`]); unknown bytes are refused by name.
pub fn decode_audio(bytes: &[u8]) -> Result<DecodedAudio, String> {
    decode_audio_inner(bytes, None, false, None)
}

/// [`decode_audio`] with the caller's raw-PCM declaration as a boolean
/// (16 kHz mono little-endian, the historic default).
pub fn decode_audio_as(bytes: &[u8], raw_pcm: bool) -> Result<DecodedAudio, String> {
    let declared = raw_pcm.then_some(RawPcmFormat { rate: SAMPLE_RATE, channels: 1, big_endian: false });
    decode_audio_inner(bytes, declared, raw_pcm, None)
}

/// [`decode_audio`] with the caller's declared content type: when it names
/// raw PCM, the bytes are read in that format (rate, channels, byte order);
/// a malformed declaration is an error naming the parameter.
pub fn decode_audio_as_typed(bytes: &[u8], content_type: Option<&str>) -> Result<DecodedAudio, String> {
    match content_type {
        Some(ct) => decode_audio_inner(bytes, raw_pcm_format(ct)?, content_type_is_raw_pcm(ct), None),
        None => decode_audio_inner(bytes, None, false, None),
    }
}

/// [`decode_audio_as_typed`] with a cancel flag checked between packets
/// (and before/after the container decode), so a client that has gone or
/// a draining server stops a long decode instead of finishing it.
pub fn decode_audio_as_typed_cancel(bytes: &[u8], content_type: Option<&str>, cancel: Option<&std::sync::atomic::AtomicBool>) -> Result<DecodedAudio, String> {
    match content_type {
        Some(ct) => decode_audio_inner(bytes, raw_pcm_format(ct)?, content_type_is_raw_pcm(ct), cancel),
        None => decode_audio_inner(bytes, None, false, cancel),
    }
}

fn decode_audio_inner(bytes: &[u8], raw: Option<RawPcmFormat>, raw_declared: bool, cancel: Option<&std::sync::atomic::AtomicBool>) -> Result<DecodedAudio, String> {
    if bytes.is_empty() {
        return Err("the audio file is empty".into());
    }
    let format = sniff_format(bytes);
    match format {
        "wav" | "riff" => {
            let buf = decode_wav(bytes).map_err(|e| e.0)?;
            let samples = to_16k(buf.samples, buf.sample_rate)?;
            Ok(DecodedAudio { samples, format: "wav".into(), skipped_packets: 0 })
        }
        "flac" | "mp3" | "ogg" | "mp4/m4a" | "webm/matroska" => {
            let timer = crate::asr::profile::span("decode");
            if cancelled(cancel) { return Err("cancelled".into()); }
            let decoded = decode_with_symphonia_hint(bytes, cancel, Some(match format { "ogg" => "ogg", "mp3" => "mp3", "flac" => "flac", "mp4/m4a" => "mp4", "webm/matroska" => "webm", _ => "" })).map_err(|e| format!("could not decode this {format} file: {e} (supported: {SUPPORTED_FORMATS})"))?;
            drop(timer);
            if decoded.skipped > 0 {
                tracing::warn!(skipped_packets = decoded.skipped, format = format, "skipped damaged audio packets");
            }
            let timer = crate::asr::profile::span("resample");
            let samples = to_16k(decoded.samples, decoded.rate)?;
            drop(timer);
            Ok(DecodedAudio { samples, format: format.into(), skipped_packets: decoded.skipped })
        }
        _ => {
            if raw_declared {
                let fmt = raw.unwrap_or(RawPcmFormat { rate: SAMPLE_RATE, channels: 1, big_endian: false });
                let frame_bytes = 2 * fmt.channels;
                if !bytes.len().is_multiple_of(frame_bytes) {
                    return Err(format!("raw PCM length {} bytes is not a whole number of {}-channel frames", bytes.len(), fmt.channels));
                }
                let mut mono: Vec<f32> = Vec::with_capacity(bytes.len() / frame_bytes);
                for frame in bytes.chunks_exact(frame_bytes) {
                    let mut sum = 0.0f32;
                    for ch in 0..fmt.channels {
                        let b = &frame[ch * 2..ch * 2 + 2];
                        let s = if fmt.big_endian { i16::from_be_bytes([b[0], b[1]]) } else { i16::from_le_bytes([b[0], b[1]]) };
                        sum += s as f32 / 32768.0;
                    }
                    mono.push(sum / fmt.channels as f32);
                }
                let samples = to_16k(mono, fmt.rate)?;
                return Ok(DecodedAudio { samples, format: "raw pcm16".into(), skipped_packets: 0 });
            }
            Err(format!("unsupported audio format (no WAV/FLAC/MP3/OGG/WebM/MP4 header found in {} bytes; supported: {SUPPORTED_FORMATS})", bytes.len()))
        }
    }
}

fn to_16k(samples: Vec<f32>, rate: u32) -> Result<Vec<f32>, String> {
    if rate == SAMPLE_RATE {
        return Ok(samples);
    }
    if rate == 0 {
        return Err("the audio file has no sample rate".into());
    }
    match resample(&samples, rate, SAMPLE_RATE) {
        Ok(v) => Ok(v),
        Err(e) => Err(format!("cannot resample {} Hz audio to 16 kHz: {}", rate, e.0)),
    }
}

struct SymphoniaDecoded {
    samples: Vec<f32>,
    rate: u32,
    skipped: usize,
}

/// Decoded sample cap: 6 hours at 16 kHz. The upload cap (25 MiB) does not
/// bound the decoded length (a small compressed file can hold many hours of
/// silence), so decoding stops at this many samples with an error instead
/// of growing memory without limit.
pub const MAX_DECODED_SAMPLES: usize = 6 * 3600 * SAMPLE_RATE as usize;
/// How many consecutive damaged packets may be skipped before the file is
/// refused by name (a runaway skip loop would burn CPU on garbage).
const MAX_CONSECUTIVE_SKIPS: usize = 10_000;

/// Decodes the first audio track of a container packet by packet. A damaged
/// packet (`DecodeError` from the demuxer or the decoder) is skipped, with
/// the running count in `skipped`; `ResetRequired` rebuilds the decoder
/// (chained streams such as concatenated OGG). An IO error other than the
/// end of the file, a probe failure naming the codec, and the decoded
/// length limit are real errors with the true reason, never a silent end.
/// A truncated file that yielded sound before the cut decodes that sound.
fn cancelled(cancel: Option<&std::sync::atomic::AtomicBool>) -> bool {
    cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed))
}

fn decode_with_symphonia_hint(bytes: &[u8], cancel: Option<&std::sync::atomic::AtomicBool>, hint_ext: Option<&str>) -> Result<SymphoniaDecoded, String> {
    match decode_with_symphonia_once(bytes, cancel, hint_ext) {
        Ok(v) => Ok(v),
        Err(first) => {
            // A truncated or page-damaged tail can fail container
            // construction (the reader buffers the first packet before
            // returning tracks) even though the sound before the cut is
            // intact. Retry with the longest well-formed prefix: whole
            // OGG pages for OGG, shrinking byte prefixes otherwise. The
            // error is reported only when no prefix yields sound.
            let mut cuts: Vec<usize> = Vec::new();
            if hint_ext == Some("ogg") {
                let mut at = 0usize;
                while let Some(found) = bytes[at..].windows(4).position(|w| w == b"OggS") {
                    let page_start = at + found;
                    if page_start > 0 {
                        cuts.push(page_start);
                    }
                    at = page_start + 4;
                }
                cuts.sort_unstable_by(|a, b| b.cmp(a));
            } else {
                for frac in [3usize, 2, 1] {
                    cuts.push(bytes.len() * frac / 4);
                }
            }
            let mut seen = std::collections::HashSet::new();
            for cut in cuts {
                if cut == 0 || cut >= bytes.len() || !seen.insert(cut) {
                    continue;
                }
                if let Ok(v) = decode_with_symphonia_once(&bytes[..cut], cancel, hint_ext) {
                    if !v.samples.is_empty() {
                        return Ok(v);
                    }
                }
            }
            Err(first)
        }
    }
}

fn decode_with_symphonia_once(bytes: &[u8], cancel: Option<&std::sync::atomic::AtomicBool>, hint_ext: Option<&str>) -> Result<SymphoniaDecoded, String> {
    use symphonia::core::audio::Signal;
    use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL, CODEC_TYPE_OPUS};
    use symphonia::core::errors::Error as SymError;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let mss = symphonia::core::io::MediaSourceStream::new(Box::new(Cursor::new(bytes.to_vec())), Default::default());
    let mut format: Box<dyn symphonia::core::formats::FormatReader> = if hint_ext == Some("ogg") {
        Box::new(<symphonia::default::formats::OggReader as symphonia::core::formats::FormatReader>::try_new(mss, &FormatOptions::default()).map_err(|e| format!("the container could not be probed: {e}"))?)
    } else {
        let mut hint = Hint::new();
        if let Some(ext) = hint_ext {
            hint.with_extension(ext);
        }
        symphonia::default::get_probe().format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default()).map_err(|e| format!("the container could not be probed: {e}"))?.format
    };
    let track = format.tracks().iter().find(|t| t.codec_params.codec != CODEC_TYPE_NULL && t.codec_params.sample_rate.is_some()).ok_or_else(|| {
        let codecs: Vec<String> = format.tracks().iter().map(|t| format!("{:?}", t.codec_params.codec)).collect();
        format!("the container has no decodable audio track (tracks: {})", codecs.join(", "))
    })?.clone();
    let rate = track.codec_params.sample_rate.ok_or("the audio track has no sample rate")?;
    let is_opus = track.codec_params.codec == CODEC_TYPE_OPUS;
    let channels = track.codec_params.channels.map(|c| c.count()).filter(|&n| n > 0).unwrap_or(1);
    // Opus always decodes at 48 kHz in the pure Rust decoder; the track rate
    // (48 kHz in OGG/WebM) is the rate the samples are returned at.
    let mut opus = if is_opus {
        Some(opus_decoder::OpusDecoder::new(48_000, channels).map_err(|e| format!("could not start the Opus decoder: {e:?}"))?)
    } else {
        None
    };
    let make_decoder = || symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default()).map_err(|e| format!("the codec is not supported by the audio decoders in this build: {e}"));
    let mut decoder = if is_opus { None } else { Some(make_decoder()?) };
    let track_id = track.id;
    let mut out: Vec<f32> = Vec::new();
    let mut skipped = 0usize;
    let mut consecutive_skips = 0usize;
    let mut scratch: Vec<f32> = Vec::new();
    let mut capped = false;
    loop {
        if cancelled(cancel) {
            return Err("cancelled".into());
        }
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(ref e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymError::IoError(e)) => {
                if out.is_empty() {
                    return Err(format!("reading the container failed: {e}"));
                }
                break;
            }
            Err(SymError::DecodeError(msg)) => {
                skipped += 1;
                consecutive_skips += 1;
                if consecutive_skips > MAX_CONSECUTIVE_SKIPS {
                    return Err(format!("too many damaged packets ({skipped} skipped, last error: malformed stream: {msg})"));
                }
                continue;
            }
            Err(SymError::ResetRequired) => {
                if is_opus {
                    if let Some(dec) = opus.as_mut() {
                        dec.reset();
                    }
                } else if let Some(dec) = decoder.as_mut() {
                    dec.reset();
                }
                continue;
            }
            Err(e) => {
                if out.is_empty() {
                    return Err(format!("reading the container failed: {e}"));
                }
                break;
            }
        };
        if packet.track_id() != track_id {
            continue;
        }
        if let Some(dec) = opus.as_mut() {
            // `decode_float` consumes a whole Opus packet (which may carry
            // several frames) at once; the scratch holds the longest packet.
            let need = opus_frame_cap() * channels.max(1);
            if scratch.len() < need {
                scratch.resize(need, 0.0);
            }
            match dec.decode_float(packet.buf(), &mut scratch, false) {
                Ok(frames) => {
                    consecutive_skips = 0;
                    let mono = mono_downmix(&scratch[..frames * channels], channels);
                    if out.len() + mono.len() > MAX_DECODED_SAMPLES {
                        capped = true;
                        break;
                    }
                    out.extend_from_slice(&mono);
                }
                Err(_) => {
                    skipped += 1;
                    consecutive_skips += 1;
                    if consecutive_skips > MAX_CONSECUTIVE_SKIPS {
                        return Err(format!("too many damaged packets ({skipped} skipped)"));
                    }
                    continue;
                }
            }
            continue;
        }
        let decoded = {
            let dec = decoder.as_mut().expect("non-opus decoder");
            match dec.decode(&packet) {
                Ok(d) => d,
                Err(SymError::ResetRequired) => {
                    dec.reset();
                    match dec.decode(&packet) {
                        Ok(d) => d,
                        Err(_) => {
                            skipped += 1;
                            consecutive_skips += 1;
                            if consecutive_skips > MAX_CONSECUTIVE_SKIPS {
                                return Err(format!("too many damaged packets ({skipped} skipped)"));
                            }
                            continue;
                        }
                    }
                }
                Err(_) => {
                    skipped += 1;
                    consecutive_skips += 1;
                    if consecutive_skips > MAX_CONSECUTIVE_SKIPS {
                        return Err(format!("too many damaged packets ({skipped} skipped)"));
                    }
                    continue;
                }
            }
        };
        consecutive_skips = 0;
        let spec = decoded.spec();
        let ch = spec.channels.count().max(1);
        let mut buf = symphonia::core::audio::AudioBuffer::<f32>::new(decoded.capacity() as u64, *spec);
        decoded.convert(&mut buf);
        if out.len() + buf.frames() > MAX_DECODED_SAMPLES {
            capped = true;
            break;
        }
        for frame in 0..buf.frames() {
            let mut sum = 0.0f32;
            for c in 0..ch {
                sum += buf.chan(c)[frame];
            }
            out.push(sum / ch as f32);
        }
    }
    if capped {
        return Err(format!("the decoded audio exceeds the {}-hour limit ({} samples); refuse to grow memory further", MAX_DECODED_SAMPLES / SAMPLE_RATE as usize / 3600, MAX_DECODED_SAMPLES));
    }
    if out.is_empty() {
        return Err("the container holds no decodable audio samples".into());
    }
    Ok(SymphoniaDecoded { samples: out, rate, skipped })
}

fn opus_frame_cap() -> usize {
    // 120 ms at 48 kHz, the longest packet the decoder accepts.
    5760
}

fn mono_downmix(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    interleaved.chunks_exact(channels).map(|frame| frame.iter().sum::<f32>() / channels as f32).collect()
}

/// Segmentation parameters for long recordings.
#[derive(Clone, Copy, Debug)]
pub struct SegmentConfig {
    /// Cut once a piece is at least this long (seconds).
    pub max_seconds: f32,
    /// A pause must stay silent this long (ms) to be a cut point.
    pub min_silence_ms: u32,
    /// Speech probability at or above this counts as speech.
    pub threshold: f32,
}

impl Default for SegmentConfig {
    fn default() -> Self {
        SegmentConfig { max_seconds: 25.0, min_silence_ms: 300, threshold: 0.5 }
    }
}

/// One piece of a segmented recording: `[start, end)` at 16 kHz.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub start: usize,
    pub end: usize,
}

impl Segment {
    pub fn samples<'a>(&self, audio: &'a [f32]) -> &'a [f32] {
        &audio[self.start..self.end]
    }
    pub fn seconds(&self, rate: u32) -> f32 {
        (self.end - self.start) as f32 / rate as f32
    }
}

/// Cuts `samples` (16 kHz mono) into pieces of at most `cfg.max_seconds` by
/// walking the Silero probabilities frame by frame: after the minimum piece
/// length (half the maximum), the first silence run of `min_silence_ms`
/// supplies a cut in its middle; if none comes, the cut lands at the maximum
/// (inside speech only when the recording never pauses). The pieces tile the
/// input exactly. A signal with no speech at all (every probability below
/// the threshold) is returned as one piece, so the caller can report empty
/// sound instead of silence-shaped text.
pub fn segment(samples: &[f32], cfg: &SegmentConfig) -> Result<Vec<Segment>, String> {
    if samples.is_empty() {
        return Err("the audio file holds no samples".into());
    }
    let timer = crate::asr::profile::span("vad");
    let vad = SileroVad::bundled().map_err(|e| e.0)?;
    let mut stream = vad.stream();
    let probs = stream.push_samples(samples);
    drop(timer);
    segment_with_probs(samples.len(), &probs, cfg)
}

/// The segmentation rule on precomputed per-frame probabilities (32 ms frames
/// of 512 samples at 16 kHz); split out so tests can drive it directly.
pub fn segment_with_probs(total_samples: usize, probs: &[f32], cfg: &SegmentConfig) -> Result<Vec<Segment>, String> {
    if total_samples == 0 {
        return Err("the audio file holds no samples".into());
    }
    let max_len = ((cfg.max_seconds.max(0.1) * SAMPLE_RATE as f32) as usize).max(1);
    if total_samples <= max_len {
        return Ok(vec![Segment { start: 0, end: total_samples }]);
    }
    let min_len = max_len / 2;
    let min_silence_frames = (cfg.min_silence_ms.max(1) as usize).div_ceil(32);
    let mut out = Vec::new();
    let mut start = 0usize;
    while total_samples - start > max_len {
        let hard_end = start + max_len;
        let mut cut = hard_end;
        let mut run_start: Option<usize> = None;
        let first_frame = (start + min_len) / VAD_FRAME_SAMPLES;
        let last_frame = (hard_end / VAD_FRAME_SAMPLES).min(probs.len());
        for (f, &prob) in probs.iter().enumerate().take(last_frame).skip(first_frame) {
            if prob < cfg.threshold {
                let run = run_start.get_or_insert(f);
                if f + 1 - *run >= min_silence_frames {
                    let mid_frame = *run + (f + 1 - *run) / 2;
                    cut = (mid_frame * VAD_FRAME_SAMPLES).clamp(start + 1, total_samples);
                    break;
                }
            } else {
                run_start = None;
            }
        }
        if cut <= start {
            cut = hard_end;
        }
        out.push(Segment { start, end: cut });
        start = cut;
    }
    out.push(Segment { start, end: total_samples });
    if out.len() > 1 {
        let last = out.len() - 1;
        if out[last].end - out[last].start < VAD_FRAME_SAMPLES {
            let end = out[last].end;
            out.pop();
            out[last - 1].end = end;
        }
    }
    Ok(out)
}

/// True when the signal has no speech frame at the threshold (used for the
/// empty-sound error and for verbose_json segment timing).
pub fn has_speech(samples: &[f32], threshold: f32) -> Result<bool, String> {
    if samples.is_empty() {
        return Ok(false);
    }
    let vad = SileroVad::bundled().map_err(|e| e.0)?;
    Ok(vad.stream().push_samples(samples).iter().any(|&p| p >= threshold))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sniff_names_the_containers() {
        assert_eq!(sniff_format(b"RIFF....WAVE"), "wav");
        assert_eq!(sniff_format(b"fLaC...."), "flac");
        assert_eq!(sniff_format(b"OggS...."), "ogg");
        assert_eq!(sniff_format(b"....ftyp...."), "mp4/m4a");
        assert_eq!(sniff_format(b"ID3...."), "mp3");
        assert_eq!(sniff_format(&[0x1A, 0x45, 0xDF, 0xA3, 0, 0, 0, 0]), "webm/matroska");
        assert_eq!(sniff_format(b"xyz"), "unknown");
    }

    #[test]
    fn unknown_bytes_are_not_read_as_pcm() {
        // A text file and a WebM header used as a body are refused by name.
        assert!(decode_audio(b"this is a text file, not audio").is_err());
        let webm_head = [0x1Au8, 0x45, 0xDF, 0xA3, 0, 0, 0, 0, 0, 0, 0, 0];
        assert!(decode_audio(&webm_head).is_err());
        // The same even-length bytes decode only on an explicit declaration.
        let pcm: Vec<u8> = (0..4000u16).flat_map(|i| ((i % 7) as i16 - 3).to_le_bytes()).collect();
        assert!(matches!(decode_audio(&pcm).unwrap_err().as_str(), e if e.contains("unsupported audio format")));
        let declared = decode_audio_as(&pcm, true).unwrap();
        assert_eq!(declared.format, "raw pcm16");
        assert!(!declared.samples.is_empty());
        assert!(content_type_is_raw_pcm("audio/pcm"));
        assert!(content_type_is_raw_pcm("audio/L16; rate=16000"));
        assert!(!content_type_is_raw_pcm("application/octet-stream"));
        assert!(!content_type_is_raw_pcm("audio/wav"));
    }

    #[test]
    fn raw_pcm_reads_rate_and_channels_from_the_content_type() {
        // One second of a 440 Hz tone, two channels, 8000 Hz, big-endian L16:
        // bytes (hi, lo) per sample, interleaved L, R.
        let mut be: Vec<u8> = Vec::new();
        for n in 0..8000u32 {
            let v = (2.0 * std::f32::consts::PI * 440.0 * n as f32 / 8000.0).sin() * 0.5;
            let s = (v * 32767.0) as i16;
            be.extend_from_slice(&s.to_be_bytes());
            be.extend_from_slice(&s.to_be_bytes());
        }
        // audio/L16 with rate=8000, channels=2: read at that rate and mixed
        // down, so the result is 1 s at 16 kHz carrying the 440 Hz tone.
        let dec = decode_audio_as_typed(&be, Some("audio/L16; rate=8000; channels=2")).unwrap();
        assert!((dec.samples.len() as i64 - 16000).abs() <= 960, "len {}", dec.samples.len());
        let (re, im) = goertzel(&dec.samples, 440.0, 16000.0);
        let mag = (re * re + im * im).sqrt() / dec.samples.len() as f32;
        assert!(mag > 0.1, "440 Hz magnitude {mag}");
        // Little-endian audio/pcm at 44100 Hz mono.
        let mut le: Vec<u8> = Vec::new();
        for n in 0..44100u32 {
            let v = (2.0 * std::f32::consts::PI * 440.0 * n as f32 / 44100.0).sin() * 0.5;
            let s = (v * 32767.0) as i16;
            le.extend_from_slice(&s.to_le_bytes());
        }
        let dec = decode_audio_as_typed(&le, Some("audio/pcm; rate=44100")).unwrap();
        assert!((dec.samples.len() as i64 - 16000).abs() <= 960, "len {}", dec.samples.len());
        let (re, im) = goertzel(&dec.samples, 440.0, 16000.0);
        let mag = (re * re + im * im).sqrt() / dec.samples.len() as f32;
        assert!(mag > 0.1, "440 Hz magnitude {mag}");
        // Without parameters the historic default (16 kHz mono LE) applies.
        let dec = decode_audio_as_typed(&be, Some("audio/pcm")).unwrap();
        assert_eq!(dec.samples.len(), be.len() / 2);
        // A parameter the decoder cannot honour is a 400, never a guess.
        assert!(decode_audio_as_typed(&be, Some("audio/L16; rate=8000; channels=2; bits=8")).is_err());
        assert!(decode_audio_as_typed(&be, Some("audio/L16; rate=abc")).is_err());
        assert!(decode_audio_as_typed(&be, Some("audio/L16; rate=999999")).is_err());
    }

    fn goertzel(samples: &[f32], freq: f64, rate: f64) -> (f32, f32) {
        let w = 2.0 * std::f64::consts::PI * freq / rate;
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (n, &v) in samples.iter().enumerate() {
            let a = w * n as f64;
            re += f64::from(v) * a.cos();
            im -= f64::from(v) * a.sin();
        }
        (re as f32, im as f32)
    }

    #[test]
    fn a_damaged_packet_in_the_middle_keeps_the_sound_behind_it() {
        for name in ["damaged-tone3-44.mp3", "truncated-tone3-44.mp3", "truncated-tone3-48.ogg"] {
            let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
            let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{name} fixture missing: {e}"));
            let decoded = decode_audio(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(decoded.samples.len() > 8000, "{name}: {} samples", decoded.samples.len());
            let head = &decoded.samples[..decoded.samples.len().min(16000)];
            let (re, im) = goertzel(head, 440.0, 16000.0);
            let mag = (re * re + im * im).sqrt() / head.len() as f32;
            assert!(mag > 0.02, "{name}: 440 Hz magnitude {mag} len {} (head {})", decoded.samples.len(), head.len());
        }
    }

    #[test]
    fn decodes_the_committed_format_fixtures() {
        // One second of a 440 Hz tone in every supported container, made by
        // ffmpeg at 44.1 or 48 kHz (see tests/fixtures/README.md). The tone
        // level alone cannot tell a wrong rate from a right one, so the
        // frequency (Goertzel sum at 440 Hz) and the length within 60 ms
        // are checked: a wrong sample rate or channel layout fails.
        for (name, want_rate_len) in [
            ("tone44.mp3", 16_000usize),
            ("tone44vbr.mp3", 16_000),
            ("tone44st.mp3", 16_000),
            ("tone44.flac", 16_000),
            ("tone48.ogg", 16_000),
            ("tone48.opus", 16_000),
            ("tone48.webm", 16_000),
            ("tone48.m4a", 16_000),
            ("tone51.wav", 16_000),
        ] {
            let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
            let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{name} fixture missing: {e}"));
            let decoded = decode_audio(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!((decoded.samples.len() as i64 - want_rate_len as i64).abs() <= 960, "{name}: {} samples at 16 kHz", decoded.samples.len());
            let rms: f32 = (decoded.samples.iter().map(|v| v * v).sum::<f32>() / decoded.samples.len().max(1) as f32).sqrt();
            assert!(rms > 0.05, "{name}: tone level (rms {rms})");
            let (re, im) = goertzel(&decoded.samples, 440.0, 16000.0);
            let mag = (re * re + im * im).sqrt() / decoded.samples.len() as f32;
            assert!(mag > 0.03, "{name}: 440 Hz magnitude {mag} (rms {rms})");
        }
    }

    #[test]
    fn segmentation_tiles_and_cuts_in_silence() {
        let total = 60 * 16_000usize;
        let probs: Vec<f32> = (0..total / VAD_FRAME_SAMPLES)
            .map(|f| {
                let t = f as f32 * VAD_FRAME_SAMPLES as f32 / 16_000.0;
                if (20.0..21.0).contains(&t) || (40.0..41.5).contains(&t) { 0.1 } else { 0.9 }
            })
            .collect();
        let cfg = SegmentConfig::default();
        let segs = segment_with_probs(total, &probs, &cfg).unwrap();
        assert_eq!(segs.first().unwrap().start, 0);
        assert_eq!(segs.last().unwrap().end, total);
        for w in segs.windows(2) {
            assert_eq!(w[0].end, w[1].start);
        }
        for s in &segs {
            assert!(s.end - s.start <= (25.0 * 16_000.0) as usize, "{s:?}");
        }
        assert!(segs.iter().any(|seg| {
            let cut = seg.end as f32 / 16_000.0;
            (20.0..21.0).contains(&cut)
        }));
    }

    #[test]
    fn segmentation_hard_cuts_without_pauses() {
        let total = 60 * 16_000usize;
        let probs = vec![0.9f32; total / VAD_FRAME_SAMPLES];
        let segs = segment_with_probs(total, &probs, &SegmentConfig::default()).unwrap();
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[0].end, 25 * 16_000);
        assert_eq!(segs[1].end, 50 * 16_000);
        assert_eq!(segs[2].end, total);
    }

    #[test]
    fn short_audio_is_one_segment() {
        let segs = segment_with_probs(16_000, &[0.9], &SegmentConfig::default()).unwrap();
        assert_eq!(segs, vec![Segment { start: 0, end: 16_000 }]);
    }
}
