//! WAV and raw PCM in and out: 16-bit and 24-bit integer PCM and 32-bit float,
//! mono downmix on input, mono on output. Anything else is an error that names
//! the format, never a guess.

use crate::{err, Result};

/// A decoded mono signal with its sample rate.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioBuffer {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// Decodes a WAV file (PCM 16/24 bit or IEEE float 32, any channel count) or raw
/// 16-bit little-endian mono PCM when the bytes carry no RIFF header. Multi-channel
/// input is averaged to mono. The sample rate is kept as stored; resampling is the
/// caller's explicit step (see `resample`).
pub fn decode_wav(bytes: &[u8]) -> Result<AudioBuffer> {
    if bytes.len() < 12 {
        return err("audio data is too short (fewer than 12 bytes)");
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        // Raw 16-bit LE mono PCM, as the engine's transcription routes accepted.
        let mut samples = Vec::with_capacity(bytes.len() / 2);
        for c in bytes.chunks_exact(2) {
            samples.push(i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0);
        }
        return Ok(AudioBuffer { samples, sample_rate: 16_000 });
    }
    let mut pos = 12usize;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut audio_format = 0u16;
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + len > bytes.len() {
            return err(format!("WAV chunk {id:?} runs past the end of the file"));
        }
        if id == b"fmt " && len >= 16 {
            audio_format = u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap());
            channels = u16::from_le_bytes(bytes[pos + 2..pos + 4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(bytes[pos + 14..pos + 16].try_into().unwrap());
        } else if id == b"data" {
            data = Some(&bytes[pos..pos + len]);
        }
        pos += len;
        if len % 2 == 1 {
            pos += 1;
        }
    }
    let data = match data {
        Some(d) => d,
        None => return err("WAV file has no data chunk"),
    };
    if channels == 0 || sample_rate == 0 {
        return err("WAV file has no fmt chunk");
    }
    let ch = channels as usize;
    let bytes_per_sample = match (audio_format, bits_per_sample) {
        (1, 16) => 2usize,
        (1, 24) => 3,
        (3, 32) => 4,
        (1, 8) => 1,
        _ => {
            return err(format!(
                "unsupported WAV format: format {audio_format}, {bits_per_sample} bits per sample \
                 (supported: PCM 8/16/24 bit and IEEE float 32 bit)"
            ))
        }
    };
    let frame = ch * bytes_per_sample;
    let n_frames = data.len() / frame;
    let mut samples = Vec::with_capacity(n_frames);
    for i in 0..n_frames {
        let base = i * frame;
        let mut sum = 0.0f32;
        for c in 0..ch {
            let p = base + c * bytes_per_sample;
            let v = match bytes_per_sample {
                1 => data[p] as f32 / 128.0 - 1.0,
                2 => i16::from_le_bytes([data[p], data[p + 1]]) as f32 / 32768.0,
                3 => {
                    let v = i32::from(data[p]) | (i32::from(data[p + 1]) << 8) | (i32::from(data[p + 2]) << 16);
                    let v = if v & 0x80_0000 != 0 { v - 0x1_000_000 } else { v };
                    v as f32 / 8_388_608.0
                }
                _ => f32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]),
            };
            sum += v;
        }
        samples.push(sum / ch as f32);
    }
    Ok(AudioBuffer { samples, sample_rate })
}

/// Decodes raw PCM bytes: 16-bit or 24-bit little-endian integers, or 32-bit
/// little-endian floats, with `channels` interleaved channels averaged to mono.
pub fn decode_pcm(bytes: &[u8], format: PcmFormat, channels: usize) -> Result<AudioBuffer> {
    if channels == 0 {
        return err("channel count must be at least 1");
    }
    let bps = format.bytes_per_sample();
    let frame = bps * channels;
    if frame == 0 || !bytes.len().is_multiple_of(frame) {
        return err(format!(
            "PCM data length {} is not a multiple of the frame size {} ({} bytes per sample x {channels} channels)",
            bytes.len(),
            frame,
            bps
        ));
    }
    let mut samples = Vec::with_capacity(bytes.len() / frame);
    for chunk in bytes.chunks_exact(frame) {
        let mut sum = 0.0f32;
        for c in 0..channels {
            let p = c * bps;
            let v = match format {
                PcmFormat::I16 => i16::from_le_bytes([chunk[p], chunk[p + 1]]) as f32 / 32768.0,
                PcmFormat::I24 => {
                    let v = i32::from(chunk[p]) | (i32::from(chunk[p + 1]) << 8) | (i32::from(chunk[p + 2]) << 16);
                    let v = if v & 0x80_0000 != 0 { v - 0x1_000_000 } else { v };
                    v as f32 / 8_388_608.0
                }
                PcmFormat::F32 => f32::from_le_bytes([chunk[p], chunk[p + 1], chunk[p + 2], chunk[p + 3]]),
                PcmFormat::U8 => chunk[p] as f32 / 128.0 - 1.0,
            };
            sum += v;
        }
        samples.push(sum / channels as f32);
    }
    Ok(AudioBuffer { samples, sample_rate: 0 })
}

/// Raw PCM sample formats this crate reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcmFormat {
    U8,
    I16,
    I24,
    F32,
}

impl PcmFormat {
    pub fn bytes_per_sample(self) -> usize {
        match self {
            PcmFormat::U8 => 1,
            PcmFormat::I16 => 2,
            PcmFormat::I24 => 3,
            PcmFormat::F32 => 4,
        }
    }
}

/// Encodes mono samples as raw PCM bytes in the given format (little-endian).
/// Values outside [-1, 1] are clamped for the integer formats.
pub fn encode_pcm(samples: &[f32], format: PcmFormat) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * format.bytes_per_sample());
    for &s in samples {
        match format {
            PcmFormat::U8 => out.push(((s.clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8),
            PcmFormat::I16 => {
                let v = (s.clamp(-1.0, 1.0 - 1.0 / 32768.0) * 32768.0).round() as i32;
                out.extend_from_slice(&(v.clamp(-32768, 32767) as i16).to_le_bytes());
            }
            PcmFormat::I24 => {
                let v = (s.clamp(-1.0, 1.0 - 1.0 / 8_388_608.0) * 8_388_608.0).round() as i32;
                let v = v.clamp(-8_388_608, 8_388_607);
                out.push((v & 0xff) as u8);
                out.push(((v >> 8) & 0xff) as u8);
                out.push(((v >> 16) & 0xff) as u8);
            }
            PcmFormat::F32 => out.extend_from_slice(&s.to_le_bytes()),
        }
    }
    out
}

/// Encodes mono samples as a WAV file (PCM 16 or 24 bit, or float 32).
pub fn encode_wav(samples: &[f32], sample_rate: u32, format: PcmFormat) -> Vec<u8> {
    let (fmt_tag, bits) = match format {
        PcmFormat::I16 => (1u16, 16u16),
        PcmFormat::I24 => (1, 24),
        PcmFormat::F32 => (3, 32),
        PcmFormat::U8 => (1, 8),
    };
    let data = encode_pcm(samples, format);
    let block = format.bytes_per_sample() as u16;
    let mut out = Vec::with_capacity(44 + data.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + data.len()) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&fmt_tag.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * block as u32).to_le_bytes());
    out.extend_from_slice(&block.to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, n: usize, freq: f32) -> Vec<f32> {
        (0..n).map(|i| 0.5 * ((i as f32 / rate as f32) * freq * 2.0 * std::f32::consts::PI).sin()).collect()
    }

    #[test]
    fn wav_round_trip_16_24_and_float() {
        let sig = tone(24_000, 24_000, 440.0);
        for fmt in [PcmFormat::I16, PcmFormat::I24, PcmFormat::F32] {
            let bytes = encode_wav(&sig, 24_000, fmt);
            let back = decode_wav(&bytes).unwrap();
            assert_eq!(back.sample_rate, 24_000);
            assert_eq!(back.samples.len(), sig.len());
            let tol = match fmt {
                PcmFormat::I16 => 1.0 / 32768.0 + 1e-6,
                PcmFormat::I24 => 1.0 / 8_388_608.0 + 1e-7,
                _ => 0.0,
            };
            let d = back.samples.iter().zip(&sig).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(d <= tol, "{fmt:?} round trip diff {d} > {tol}");
        }
    }

    #[test]
    fn stereo_downmix_and_raw_pcm() {
        // Left 0.4, right -0.2 constant: mono mean is 0.1.
        let mut bytes = Vec::new();
        for _ in 0..100 {
            bytes.extend_from_slice(&((0.4f32 * 32767.0) as i16).to_le_bytes());
            bytes.extend_from_slice(&((-0.2f32 * 32767.0) as i16).to_le_bytes());
        }
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&((36 + bytes.len()) as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16_000u32.to_le_bytes());
        wav.extend_from_slice(&64_000u32.to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        wav.extend_from_slice(&bytes);
        let b = decode_wav(&wav).unwrap();
        assert!((b.samples[0] - 0.1).abs() < 1e-4, "{}", b.samples[0]);
        let raw = decode_pcm(&bytes, PcmFormat::I16, 2).unwrap();
        assert!((raw.samples[0] - 0.1).abs() < 1e-4);
        assert!(decode_pcm(&bytes, PcmFormat::I16, 3).is_err(), "misaligned frame must be an error");
    }

    #[test]
    fn unsupported_wav_is_an_error_not_a_guess() {
        let mut wav = encode_wav(&[0.0; 8], 16_000, PcmFormat::I16);
        wav[20] = 6; // format tag 6 (mu-law in a WAV) with 16 bits: unsupported here
        let e = decode_wav(&wav).unwrap_err();
        assert!(e.0.contains("unsupported WAV format"), "{e}");
        assert!(decode_wav(b"short").is_err());
    }
}
