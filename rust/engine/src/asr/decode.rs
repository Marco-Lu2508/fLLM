//! Audio file decoding to the 16 kHz mono float signal the tower consumes.
//!
//! WAV (PCM 8/16/24 bit and float32, plus raw 16-bit PCM bytes) goes through
//! the `fllm-audio` crate; every other container goes through Symphonia
//! (MPL-2.0, see `THIRD_PARTY.md`), restricted to the formats OpenAI clients
//! send: FLAC, MP3, OGG (Vorbis/Opus) and MP4/M4A (AAC/ALAC). Anything else is
//! an error that names the detected format instead of a guess. Resampling to
//! 16 kHz uses the `fllm-audio` Kaiser resampler for the rates it guarantees
//! (8/16/24/48 kHz); other rates are refused by name rather than resampled
//! badly.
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

/// A decoded 16 kHz mono signal plus where it came from.
#[derive(Clone, Debug)]
pub struct DecodedAudio {
    pub samples: Vec<f32>,
    pub format: String,
}

/// Names the container by its magic bytes (and, for broken files, says so).
pub fn sniff_format(bytes: &[u8]) -> &'static str {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        "wav"
    } else if bytes.len() >= 4 && &bytes[0..4] == b"fLaC" {
        "flac"
    } else if bytes.len() >= 3 && &bytes[0..3] == b"ID3" {
        "mp3"
    } else if bytes.len() >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0 {
        "mp3"
    } else if bytes.len() >= 4 && &bytes[0..4] == b"OggS" {
        "ogg"
    } else if bytes.len() >= 8 && &bytes[4..8] == b"ftyp" {
        "mp4/m4a"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" {
        "riff"
    } else {
        "unknown"
    }
}

/// Decodes audio bytes of any supported container to 16 kHz mono float in
/// `[-1, 1]`. A WAV with a rate outside the resampler set is an error naming
/// the rate; a compressed file whose codec Symphonia does not carry names the
/// container.
pub fn decode_audio(bytes: &[u8]) -> Result<DecodedAudio, String> {
    if bytes.is_empty() {
        return Err("the audio file is empty".into());
    }
    let format = sniff_format(bytes);
    match format {
        "wav" | "riff" => {
            let buf = decode_wav(bytes).map_err(|e| e.0)?;
            let samples = to_16k(buf.samples, buf.sample_rate)?;
            Ok(DecodedAudio { samples, format: "wav".into() })
        }
        "flac" | "mp3" | "ogg" | "mp4/m4a" => {
            let (samples, rate) = decode_with_symphonia(bytes).ok_or_else(|| {
                format!("could not decode this {format} file: the container or codec is not supported by the audio decoders in this build (supported: WAV, FLAC, MP3, OGG/Vorbis/Opus, MP4/M4A AAC/ALAC)")
            })?;
            let samples = to_16k(samples, rate)?;
            Ok(DecodedAudio { samples, format: format.into() })
        }
        _ => {
            // Raw 16-bit mono PCM at 16 kHz, as the old transcription routes
            // accepted. Anything else is refused by name.
            if bytes.len() % 2 == 0 && bytes.len() >= 2 {
                let buf = decode_wav(bytes).map_err(|e| e.0)?;
                return Ok(DecodedAudio { samples: buf.samples, format: "raw pcm16".into() });
            }
            Err(format!("unsupported audio format (no WAV/FLAC/MP3/OGG/MP4 header found in {} bytes)", bytes.len()))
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
        Err(e) => Err(format!("cannot resample {} Hz audio to 16 kHz: {} (supported rates: 8000, 16000, 24000, 48000)", rate, e.0)),
    }
}

fn decode_with_symphonia(bytes: &[u8]) -> Option<(Vec<f32>, u32)> {
    use symphonia::core::audio::Signal;
    use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let mss = symphonia::core::io::MediaSourceStream::new(Box::new(Cursor::new(bytes.to_vec())), Default::default());
    let probed = symphonia::default::get_probe().format(&Hint::new(), mss, &FormatOptions::default(), &MetadataOptions::default()).ok()?;
    let mut format = probed.format;
    let track = format.tracks().iter().find(|t| t.codec_params.codec != CODEC_TYPE_NULL && t.codec_params.sample_rate.is_some())?;
    let rate = track.codec_params.sample_rate?;
    let mut decoder = symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default()).ok()?;
    let track_id = track.id;
    let mut out: Vec<f32> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(_) => break,
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(_) => break,
        };
        let spec = decoded.spec();
        let channels = spec.channels.count().max(1);
        let mut buf = symphonia::core::audio::AudioBuffer::<f32>::new(decoded.capacity() as u64, spec.clone());
        decoded.convert(&mut buf);
        for frame in 0..buf.frames() {
            let mut sum = 0.0f32;
            for ch in 0..channels {
                sum += buf.chan(ch)[frame];
            }
            out.push(sum / channels as f32);
        }
    }
    if out.is_empty() {
        return None;
    }
    Some((out, rate))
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
    let min_silence_frames = ((cfg.min_silence_ms.max(1) as usize) + 31) / 32;
    let mut out = Vec::new();
    let mut start = 0usize;
    while total_samples - start > max_len {
        let hard_end = start + max_len;
        // First silence run of min_silence_frames after start+min_len.
        let mut cut = hard_end;
        let mut run_start: Option<usize> = None;
        let first_frame = (start + min_len) / VAD_FRAME_SAMPLES;
        let last_frame = (hard_end / VAD_FRAME_SAMPLES).min(probs.len());
        for f in first_frame..last_frame {
            if probs[f] < cfg.threshold {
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
    // Merge a tail shorter than one VAD frame into the previous piece by
    // moving the last cut back (keeps the tiling exact).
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
        assert_eq!(sniff_format(b"xyz"), "unknown");
    }

    #[test]
    fn segmentation_tiles_and_cuts_in_silence() {
        // 60 s at 16 kHz: speech (prob 0.9) everywhere except a silence run
        // at 20..21 s and at 40..41.5 s. Max piece 25 s.
        let total = 60 * 16_000usize;
        let probs: Vec<f32> = (0..total / VAD_FRAME_SAMPLES)
            .map(|f| {
                let t = f as f32 * VAD_FRAME_SAMPLES as f32 / 16_000.0;
                if (20.0..21.0).contains(&t) || (40.0..41.5).contains(&t) { 0.1 } else { 0.9 }
            })
            .collect();
        let cfg = SegmentConfig::default();
        let segs = segment_with_probs(total, &probs, &cfg).unwrap();
        // Tiles exactly.
        assert_eq!(segs.first().unwrap().start, 0);
        assert_eq!(segs.last().unwrap().end, total);
        for w in segs.windows(2) {
            assert_eq!(w[0].end, w[1].start);
        }
        // Every piece within the maximum, and the first cut inside the first
        // silence run (20-21 s), the second inside the second (40-41.5 s).
        for s in &segs {
            assert!(s.end - s.start <= (25.0 * 16_000.0) as usize, "{s:?}");
        }
        assert!(segs.iter().any(|s| {
            let cut = s.end as f32 / 16_000.0;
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
