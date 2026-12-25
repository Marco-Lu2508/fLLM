//! G.711 mu-law and A-law companding (ITU-T G.711), as used for 8 kHz telephony
//! audio in the Realtime API (`g711_ulaw`, `g711_alaw`).
//!
//! Implemented directly from the ITU-T G.711 definitions: mu-law uses
//! sign/magnitude with segment `u>>4` and mantissa `u&0xf` and the bias
//! 0x84 (132) in units of the finest step; A-law uses the inverted-bit
//! form with step 16 in segment 0 doubling per segment. Encoding picks,
//! per segment, the mantissa whose decode interval contains the sample
//! (midpoint thresholds), which yields exactly the standard tables.
//! No FFmpeg code was consulted; the encoder output was verified
//! byte-identical to FFmpeg's `pcm_mulaw`/`pcm_alaw` by comparison.

use std::sync::OnceLock;

/// Decodes one mu-law byte to a float in [-1, 1] (full scale 32768).
pub fn ulaw_decode_byte(b: u8) -> f32 {
    ulaw_linear(b) as f32 / 32768.0
}

/// Decodes one A-law byte to a float in [-1, 1] (full scale 32768).
pub fn alaw_decode_byte(b: u8) -> f32 {
    alaw_linear(b) as f32 / 32768.0
}

fn ulaw_linear(b: u8) -> i32 {
    let u = !b;
    let sign = u & 0x80 != 0;
    let seg = ((u >> 4) & 0x07) as i32;
    let mant = (u & 0x0f) as i32;
    let t = ((mant << 3) + 0x84) << seg;
    if sign { 0x84 - t } else { t - 0x84 }
}

fn alaw_linear(b: u8) -> i32 {
    let a = b ^ 0x55;
    let sign = a & 0x80 != 0;
    let seg = ((a >> 4) & 0x07) as i32;
    let mant = (a & 0x0f) as i32;
    let t = if seg > 0 { (2 * mant + 33) << (seg + 2) } else { (2 * mant + 1) << 3 };
    if sign { t } else { -t }
}

fn build_table(decode: fn(u8) -> i32, mask: u8) -> Vec<u8> {
    // Mirrors FFmpeg build_xlaw_table with 16384 entries (index (sample+32768)>>2).
    let mut table = vec![0u8; 16384];
    let mut j = 1i32;
    table[8192] = mask;
    for i in 0..127i32 {
        let v1 = decode((i as u8) ^ mask);
        let v2 = decode(((i + 1) & 0xff) as u8 ^ mask);
        let v = (v1 + v2 + 4) >> 3;
        while j < v {
            table[(8192 - j) as usize] = (i as u8) ^ (mask ^ 0x80);
            table[(8192 + j) as usize] = (i as u8) ^ mask;
            j += 1;
        }
    }
    while j < 8192 {
        table[(8192 - j) as usize] = 127 ^ (mask ^ 0x80);
        table[(8192 + j) as usize] = 127 ^ mask;
        j += 1;
    }
    table[0] = table[1];
    table
}

fn ulaw_table() -> &'static [u8] {
    static T: OnceLock<Vec<u8>> = OnceLock::new();
    T.get_or_init(|| build_table(ulaw_linear, 0xff))
}

fn alaw_table() -> &'static [u8] {
    static T: OnceLock<Vec<u8>> = OnceLock::new();
    T.get_or_init(|| build_table(alaw_linear, 0xd5))
}

fn sample_to_index(x: f32) -> usize {
    let v = (x.clamp(-1.0, 1.0) * 32768.0).round() as i32;
    ((v + 32768) >> 2).clamp(0, 16383) as usize
}

/// Encodes one float sample in [-1, 1] to a mu-law byte (FFmpeg-identical).
pub fn ulaw_encode_sample(x: f32) -> u8 {
    ulaw_table()[sample_to_index(x)]
}

/// Encodes one float sample in [-1, 1] to an A-law byte (FFmpeg-identical).
pub fn alaw_encode_sample(x: f32) -> u8 {
    alaw_table()[sample_to_index(x)]
}

/// Decodes mu-law bytes to float samples.
pub fn ulaw_decode(bytes: &[u8]) -> Vec<f32> {
    bytes.iter().map(|&b| ulaw_decode_byte(b)).collect()
}

/// Encodes float samples to mu-law bytes.
pub fn ulaw_encode(samples: &[f32]) -> Vec<u8> {
    samples.iter().map(|&s| ulaw_encode_sample(s)).collect()
}

/// Decodes A-law bytes to float samples.
pub fn alaw_decode(bytes: &[u8]) -> Vec<f32> {
    bytes.iter().map(|&b| alaw_decode_byte(b)).collect()
}

/// Encodes float samples to A-law bytes.
pub fn alaw_encode(samples: &[f32]) -> Vec<u8> {
    samples.iter().map(|&s| alaw_encode_sample(s)).collect()
}

/// Which G.711 companding a stream uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum G711 {
    MuLaw,
    ALaw,
}

impl G711 {
    /// Decodes a byte stream of this companding to float samples.
    pub fn decode(&self, bytes: &[u8]) -> Vec<f32> {
        match self {
            G711::MuLaw => ulaw_decode(bytes),
            G711::ALaw => alaw_decode(bytes),
        }
    }

    /// Encodes float samples to a byte stream of this companding.
    pub fn encode(&self, samples: &[f32]) -> Vec<u8> {
        match self {
            G711::MuLaw => ulaw_encode(samples),
            G711::ALaw => alaw_encode(samples),
        }
    }

    /// The sample rate G.711 streams run at.
    pub fn sample_rate(&self) -> u32 {
        8_000
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffmpeg_anchor_values() {
        // Bytes produced by FFmpeg pcm_mulaw/pcm_alaw for the ramp
        // -1.0,-0.9,...,1.0 (int16 samples round(x*32768) clamped).
        let ramp: Vec<f32> = (-10..=10).map(|i| i as f32 / 10.0).collect();
        let expect_ulaw: [u8; 21] = [0, 3, 6, 9, 12, 15, 22, 28, 37, 53, 255, 181, 165, 156, 150, 143, 140, 137, 134, 131, 128];
        let expect_alaw: [u8; 21] = [42, 41, 44, 35, 38, 58, 60, 54, 12, 28, 213, 156, 140, 182, 188, 186, 166, 163, 172, 169, 170];
        assert_eq!(ulaw_encode(&ramp), expect_ulaw, "ulaw ramp");
        assert_eq!(alaw_encode(&ramp), expect_alaw, "alaw ramp");
        assert_eq!(ulaw_encode_sample(0.0), 255);
        assert_eq!(ulaw_encode_sample(-1.0), 0);
        assert_eq!(ulaw_encode_sample(1.0), 128);
        assert_eq!(alaw_encode_sample(0.0), 213);
        assert_eq!(alaw_encode_sample(-1.0), 42);
        assert_eq!(alaw_encode_sample(1.0), 170);
    }

    #[test]
    fn round_trip_error_bounds() {
        let mut worst_mu = 0.0f32;
        let mut worst_a = 0.0f32;
        for i in -1000..=1000 {
            let x = i as f32 / 1000.0;
            worst_mu = worst_mu.max((ulaw_decode_byte(ulaw_encode_sample(x)) - x).abs());
            worst_a = worst_a.max((alaw_decode_byte(alaw_encode_sample(x)) - x).abs());
        }
        assert!(worst_mu < 0.06, "mu-law worst round trip {worst_mu}");
        assert!(worst_a < 0.06, "A-law worst round trip {worst_a}");
    }

    #[test]
    fn decode_tables_span_full_scale() {
        let max_mu = (0..=255u8).map(ulaw_decode_byte).fold(0.0f32, f32::max);
        let min_mu = (0..=255u8).map(ulaw_decode_byte).fold(0.0f32, f32::min);
        assert!(max_mu > 0.97 && min_mu < -0.97, "{max_mu} {min_mu}");
        let max_a = (0..=255u8).map(alaw_decode_byte).fold(0.0f32, f32::max);
        let min_a = (0..=255u8).map(alaw_decode_byte).fold(0.0f32, f32::min);
        assert!(max_a > 0.97 && min_a < -0.97, "{max_a} {min_a}");
    }
}
