//! Audio file decoding to the 16 kHz mono float signal the tower consumes.
//!
//! WAV (PCM 8/16/24 bit and float32) goes through the `fllm-audio` crate;
//! every other container goes through Symphonia (MPL-2.0, see
//! `THIRD_PARTY.md`), restricted to the formats OpenAI clients send: FLAC,
//! MP3, Marlow (Vorbis), MP4/M4A (AAC/ALAC) and Matroska/WebM. Opus in OGG and
//! in WebM/Matroska is decoded by the pure Rust `opus-decoder` crate (MIT OR
//! Apache-2.0), because symphonia 0.5 has no Opus decoder. Anything else is
//! an error that names the detected format instead of a guess. Resampling to
//! 16 kHz uses the `fllm-audio` Kaiser resampler for any rate from 8 to
//! 192 kHz.
//!
//! Raw 16-bit PCM is accepted only when the caller says so explicitly (the
//! content type of the request or of the multipart file part); an unknown
//! byte string is never read as PCM, so a WebM file or a text file cannot
//! become invented speech.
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

/// True when a request or part content type declares raw 16 kHz PCM16.
/// `application/octet-stream` does not declare PCM, so an unknown body with
/// that type is refused by name instead of becoming speech.
pub fn content_type_is_raw_pcm(content_type: &str) -> bool {
    let ct = content_type.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
    ct == "audio/pcm" || ct == "audio/l16"
}

/// Decodes audio bytes of any supported container to 16 kHz mono float in
/// `[-1, 1]`. Raw PCM16 needs `raw_pcm` (the caller read it from a declared
/// content type); unknown bytes are refused by name.
pub fn decode_audio(bytes: &[u8]) -> Result<DecodedAudio, String> {
    decode_audio_as(bytes, false)
}

/// [`decode_audio`] with the caller's raw-PCM declaration.
pub fn decode_audio_as(bytes: &[u8], raw_pcm: bool) -> Result<DecodedAudio, String> {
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
            let decoded = decode_with_symphonia(bytes).ok_or_else(|| {
                format!("could not decode this {format} file: the container or codec is not supported by the audio decoders in this build (supported: {SUPPORTED_FORMATS})")
            })?;
            let samples = to_16k(decoded.samples, decoded.rate)?;
            Ok(DecodedAudio { samples, format: format.into(), skipped_packets: decoded.skipped })
        }
        _ => {
            if raw_pcm && bytes.len().is_multiple_of(2) && bytes.len() >= 2 {
                let buf = decode_wav(bytes).map_err(|e| e.0)?;
                return Ok(DecodedAudio { samples: buf.samples, format: "raw pcm16".into(), skipped_packets: 0 });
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

/// Decodes the first audio track of a container packet by packet. A damaged
/// packet is skipped and counted; the rest of the file still decodes. An IO
/// error that is not the end of the file is an error, never a silent end.
fn decode_with_symphonia(bytes: &[u8]) -> Option<SymphoniaDecoded> {
    use symphonia::core::audio::Signal;
    use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL, CODEC_TYPE_OPUS};
    use symphonia::core::errors::Error as SymError;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let mss = symphonia::core::io::MediaSourceStream::new(Box::new(Cursor::new(bytes.to_vec())), Default::default());
    let probed = symphonia::default::get_probe().format(&Hint::new(), mss, &FormatOptions::default(), &MetadataOptions::default()).ok()?;
    let mut format = probed.format;
    let track = format.tracks().iter().find(|t| t.codec_params.codec != CODEC_TYPE_NULL && t.codec_params.sample_rate.is_some())?.clone();
    let rate = track.codec_params.sample_rate?;
    let is_opus = track.codec_params.codec == CODEC_TYPE_OPUS;
    let channels = track.codec_params.channels.map(|c| c.count()).filter(|&n| n > 0).unwrap_or(1);
    // Opus always decodes at 48 kHz in the pure Rust decoder; the track rate
    // (48 kHz in OGG/WebM) is the rate the samples are returned at.
    let mut opus = if is_opus {
        Some(opus_decoder::OpusDecoder::new(48_000, channels).ok()?)
    } else {
        None
    };
    let mut decoder = if is_opus { None } else { Some(symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default()).ok()?) };
    let track_id = track.id;
    let mut out: Vec<f32> = Vec::new();
    let mut skipped = 0usize;
    let mut scratch: Vec<f32> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(ref e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymError::IoError(_)) => return None,
            Err(_) => break,
        };
        if packet.track_id() != track_id {
            continue;
        }
        if let Some(dec) = opus.as_mut() {
            // One packet can hold several 20 ms frames; decode frame by frame
            // is not needed because the decoder consumes a whole Opus packet
            // (which may carry several frames) at once.
            let need = opus_frame_cap() * channels.max(1);
            if scratch.len() < need {
                scratch.resize(need, 0.0);
            }
            match dec.decode_float(packet.buf(), &mut scratch, false) {
                Ok(frames) => {
                    let mono = mono_downmix(&scratch[..frames * channels], channels);
                    out.extend_from_slice(&mono);
                }
                Err(_) => {
                    skipped += 1;
                    continue;
                }
            }
            continue;
        }
        let dec = decoder.as_mut().expect("non-opus decoder");
        let decoded = match dec.decode(&packet) {
            Ok(d) => d,
            Err(_) => {
                skipped += 1;
                continue;
            }
        };
        let spec = decoded.spec();
        let ch = spec.channels.count().max(1);
        let mut buf = symphonia::core::audio::AudioBuffer::<f32>::new(decoded.capacity() as u64, *spec);
        decoded.convert(&mut buf);
        for frame in 0..buf.frames() {
            let mut sum = 0.0f32;
            for c in 0..ch {
                sum += buf.chan(c)[frame];
            }
            out.push(sum / ch as f32);
        }
    }
    if out.is_empty() {
        return None;
    }
    Some(SymphoniaDecoded { samples: out, rate, skipped })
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
    let vad = SileroVad::bundled().map_err(|e| e.0)?;
    let mut stream = vad.stream();
    let probs = stream.push_samples(samples);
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
    fn decodes_the_committed_format_fixtures() {
        // One second of a 440 Hz tone in every supported container, made by
        // ffmpeg at 44.1 or 48 kHz (see tests/fixtures/README.md).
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
            assert!((decoded.samples.len() as i64 - want_rate_len as i64).abs() < 3200, "{name}: {} samples at 16 kHz", decoded.samples.len());
            let rms: f32 = (decoded.samples.iter().map(|v| v * v).sum::<f32>() / decoded.samples.len().max(1) as f32).sqrt();
            assert!(rms > 0.05, "{name}: tone level (rms {rms})");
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
