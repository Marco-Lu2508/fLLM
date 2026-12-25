//! A band-limited streaming resampler between 8, 16, 24 and 48 kHz.
//!
//! The kernel is a Kaiser-windowed sinc (beta 8.6) cut off at 0.92 of the lower
//! Nyquist, with enough zero crossings (24 per side at the input rate) for
//! speech work. Upsampling, downsampling and rational rates all go through the
//! same polyphase-style evaluation over the input history, so a streaming
//! resampler fed in chunks produces exactly the one-shot result (with the usual
//! group delay: the first outputs need `lookahead` future samples, which
//! `finish` supplies as zeros at the end of a stream).

use crate::{err, Result};

/// Sample rates the resampler guarantees band-limited behaviour for.
pub const RATES: [u32; 4] = [8_000, 16_000, 24_000, 48_000];

fn is_supported(rate: u32) -> bool {
    RATES.contains(&rate)
}

/// Zero crossings of the sinc kernel on each side (at the input rate).
const ZEROS: usize = 24;
/// Kaiser beta; gives roughly -90 dB stopband for the lengths used here.
const BETA: f64 = 8.6;

fn bessel_i0(x: f64) -> f64 {
    // Modified Bessel function I0 by its power series; x <= 8.6 here.
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let quarter = x * x / 4.0;
    for k in 1..60 {
        term *= quarter / (k as f64 * k as f64);
        sum += term;
        if term < 1e-15 * sum {
            break;
        }
    }
    sum
}

/// Builds the resampling kernel: `taps` in units of input samples spacing
/// `step` (in input samples) per output sample. The kernel is sampled on a
/// grid of `phase_steps` per input sample and normalized to unit DC gain.
#[allow(dead_code)]
struct Kernel {
    half: Vec<f32>, // distances 0..=ZEROS input samples, `phase_steps` per sample
    phase_steps: usize,
    cutoff: f64, // fraction of input Nyquist
}

impl Kernel {
    fn new(src_rate: u32, dst_rate: u32) -> Kernel {
        let cutoff = 0.92 * (dst_rate.min(src_rate) as f64 / src_rate as f64);
        let phase_steps = 1024usize;
        let denom = bessel_i0(BETA);
        // Full kernel over [-ZEROS, +ZEROS] input samples at phase resolution,
        // normalized so the full sum is 1 (unity DC gain).
        let half_len = ZEROS * phase_steps + 1;
        let mut half = Vec::with_capacity(half_len);
        for i in 0..half_len {
            let x = i as f64 / phase_steps as f64;
            let arg = std::f64::consts::PI * cutoff * x;
            let sinc = if arg.abs() < 1e-12 { 1.0 } else { arg.sin() / arg };
            let r = x / ZEROS as f64;
            let win = if r >= 1.0 { 0.0 } else { bessel_i0(BETA * (1.0 - r * r).sqrt()) / denom };
            half.push((cutoff * sinc * win) as f32);
        }
        let full_sum: f32 = 2.0 * half.iter().sum::<f32>() - half[0];
        let scale = phase_steps as f32 / full_sum;
        for v in &mut half {
            *v *= scale;
        }
        Kernel { half, phase_steps, cutoff }
    }

    fn tap(&self, dist_in_input_samples: f64) -> f32 {
        if dist_in_input_samples < 0.0 {
            return 0.0;
        }
        let pos = dist_in_input_samples * self.phase_steps as f64;
        let idx = pos.floor() as usize;
        if idx >= self.half.len() - 1 {
            return 0.0;
        }
        let frac = (pos - idx as f64) as f32;
        self.half[idx] * (1.0 - frac) + self.half[idx + 1] * frac
    }
}

/// One-shot band-limited resample. The output length is `round(n * dst / src)`.
pub fn resample(input: &[f32], src_rate: u32, dst_rate: u32) -> Result<Vec<f32>> {
    let mut r = StreamingResampler::new(src_rate, dst_rate)?;
    let mut out = r.push(input)?;
    out.extend(r.finish()?);
    Ok(out)
}

/// Streaming resampler: feed chunks with `push`, end with `finish`. Joining the
/// outputs of any chunking equals the one-shot `resample` of the whole input.
pub struct StreamingResampler {
    src_rate: u32,
    dst_rate: u32,
    kernel: Kernel,
    /// Input history not yet consumed, starting at absolute sample `base`.
    history: Vec<f32>,
    base: u64,
    /// Next output index.
    next_out: u64,
    finished: bool,
}

impl StreamingResampler {
    pub fn new(src_rate: u32, dst_rate: u32) -> Result<Self> {
        if !is_supported(src_rate) {
            return err(format!("unsupported source rate {src_rate} Hz (supported: 8000, 16000, 24000, 48000)"));
        }
        if !is_supported(dst_rate) {
            return err(format!("unsupported destination rate {dst_rate} Hz (supported: 8000, 16000, 24000, 48000)"));
        }
        Ok(StreamingResampler {
            src_rate,
            dst_rate,
            kernel: Kernel::new(src_rate, dst_rate),
            history: Vec::new(),
            base: 0,
            next_out: 0,
            finished: false,
        })
    }

    pub fn src_rate(&self) -> u32 {
        self.src_rate
    }

    pub fn dst_rate(&self) -> u32 {
        self.dst_rate
    }

    /// Input samples that must be available around an output before it can be
    /// emitted (the kernel half width at the input rate).
    pub fn lookahead(&self) -> usize {
        ZEROS
    }

    fn eval(&self, out_index: u64, total_in: u64, padded_tail: &[f32]) -> f32 {
        // Output `out_index` sits at input position out_index * src/dst.
        let pos = out_index as f64 * self.src_rate as f64 / self.dst_rate as f64;
        let centre = pos.floor() as i64;
        let mut acc = 0.0f64;
        let radius = ZEROS as i64 + 1;
        for k in (centre - radius + 1)..=(centre + radius) {
            if k < 0 {
                continue;
            }
            let idx = k as u64;
            let v = if idx >= self.base && idx < self.base + self.history.len() as u64 {
                self.history[(idx - self.base) as usize] as f64
            } else if idx >= total_in {
                // Zero padding past the end (only used by finish()).
                let tail_idx = (idx - total_in) as usize;
                if tail_idx < padded_tail.len() {
                    padded_tail[tail_idx] as f64
                } else {
                    0.0
                }
            } else {
                continue;
            };
            if v == 0.0 {
                continue;
            }
            let dist = (pos - k as f64).abs();
            acc += v * self.kernel.tap(dist) as f64;
        }
        acc as f32
    }

    /// Feeds more input samples and returns every output sample that is fully
    /// determined (kernel support inside the samples seen so far).
    pub fn push(&mut self, input: &[f32]) -> Result<Vec<f32>> {
        if self.finished {
            return err("streaming resampler used after finish()");
        }
        self.history.extend_from_slice(input);
        let total = self.base + self.history.len() as u64;
        // An output at input position p needs input up to p + ZEROS.
        let mut out = Vec::new();
        loop {
            let pos = self.next_out as f64 * self.src_rate as f64 / self.dst_rate as f64;
            if (pos + ZEROS as f64).ceil() as u64 > total {
                break;
            }
            // Same one-shot length rule: outputs are round(n * dst/src) in total,
            // so never emit beyond what the final length could be.
            out.push(self.eval(self.next_out, total, &[]));
            self.next_out += 1;
        }
        // Drop history the kernel can no longer reach. Keep ZEROS samples of
        // slack so finish() can still evaluate the tail exactly.
        let keep_from = (self.next_out as f64 * self.src_rate as f64 / self.dst_rate as f64) as u64;
        let keep_back = keep_from.saturating_sub(ZEROS as u64 + 2);
        let drop = keep_back.saturating_sub(self.base) as usize;
        let drop = drop.min(self.history.len());
        if drop > 0 {
            self.history.drain(..drop);
            self.base += drop as u64;
        }
        Ok(out)
    }

    /// Ends the stream: pads the tail with zeros (as the one-shot form does) and
    /// returns the remaining outputs. Total length is `round(n * dst / src)`.
    pub fn finish(&mut self) -> Result<Vec<f32>> {
        if self.finished {
            return err("streaming resampler finish() called twice");
        }
        self.finished = true;
        let total = self.base + self.history.len() as u64;
        let target = ((total as f64) * self.dst_rate as f64 / self.src_rate as f64).round() as u64;
        let mut out = Vec::new();
        while self.next_out < target {
            out.push(self.eval(self.next_out, total, &[]));
            self.next_out += 1;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, secs: f32, freq: f32) -> Vec<f32> {
        (0..(rate as f32 * secs) as usize)
            .map(|i| (i as f32 / rate as f32 * freq * 2.0 * std::f32::consts::PI).sin())
            .collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
    }

    #[test]
    fn sine_survives_every_rate_pair() {
        for &src in &RATES {
            for &dst in &RATES {
                let sig = sine(src, 0.5, 1000.0);
                let out = resample(&sig, src, dst).unwrap();
                let expect = ((sig.len() as f64) * dst as f64 / src as f64).round() as usize;
                assert_eq!(out.len(), expect, "{src}->{dst} length");
                // Compare in the middle (edges carry the zero padding transient).
                let a = src.min(dst) as usize / 10;
                let b = out.len().saturating_sub(dst as usize / 10);
                let expect_mid: Vec<f32> = (0..30_000usize)
                    .map(|k| {
                        let i = a + k * (b - a) / 30_000;
                        let t = i as f32 / dst as f32;
                        (t * 1000.0 * 2.0 * std::f32::consts::PI).sin()
                    })
                    .collect();
                let got: Vec<f32> = (0..30_000usize).map(|k| out[a + k * (b - a) / 30_000]).collect();
                let d = got.iter().zip(&expect_mid).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                assert!(d < 0.02, "{src}->{dst} 1 kHz sine max diff {d}");
            }
        }
    }

    #[test]
    fn high_frequency_is_cut_when_downsampling() {
        // A 6 kHz tone at 16 kHz must not alias into 8 kHz output; it is removed.
        let sig = sine(16_000, 1.0, 6000.0);
        let out = resample(&sig, 16_000, 8_000).unwrap();
        let mid = &out[out.len() / 4..3 * out.len() / 4];
        assert!(rms(mid) < 0.02, "6 kHz tone leaked into 8 kHz output rms {}", rms(mid));
        // A 3 kHz tone survives the same conversion.
        let sig3 = sine(16_000, 1.0, 3000.0);
        let out3 = resample(&sig3, 16_000, 8_000).unwrap();
        let mid3 = &out3[out3.len() / 4..3 * out3.len() / 4];
        assert!(rms(mid3) > 0.6, "3 kHz tone lost rms {}", rms(mid3));
    }

    #[test]
    fn streaming_joins_to_one_shot() {
        for (src, dst) in [(48_000u32, 16_000u32), (16_000, 24_000), (8_000, 48_000), (24_000, 24_000)] {
            let sig = sine(src, 0.37, 1234.0);
            let whole = resample(&sig, src, dst).unwrap();
            let mut r = StreamingResampler::new(src, dst).unwrap();
            let mut joined = Vec::new();
            let mut i = 0;
            let mut chunk = 1usize;
            while i < sig.len() {
                let end = (i + chunk).min(sig.len());
                joined.extend(r.push(&sig[i..end]).unwrap());
                i = end;
                chunk = chunk * 2 + 17; // irregular chunking on purpose
            }
            joined.extend(r.finish().unwrap());
            assert_eq!(joined.len(), whole.len(), "{src}->{dst} length");
            let d = joined.iter().zip(&whole).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(d < 1e-6, "{src}->{dst} streaming diff {d}");
        }
    }

    #[test]
    fn unsupported_rates_are_errors() {
        assert!(resample(&[0.0; 10], 44_100, 16_000).is_err());
        assert!(resample(&[0.0; 10], 16_000, 22_050).is_err());
    }

    #[test]
    fn constant_signal_passes_at_unity_gain() {
        let out = resample(&[0.3f32; 4800], 48_000, 16_000).unwrap();
        let mid = &out[100..out.len() - 100];
        let d = mid.iter().map(|v| (v - 0.3).abs()).fold(0.0f32, f32::max);
        assert!(d < 0.01, "DC diff {d}");
    }
}
