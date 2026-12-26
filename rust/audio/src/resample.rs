//! A band-limited streaming resampler for any rate from 8 to 192 kHz.
//!
//! The kernel is a Kaiser-windowed sinc (beta 8.6) cut off at 0.92 of the lower
//! Nyquist, with enough zero crossings (24 per side at the input rate) for
//! speech work. Upsampling, downsampling and rational rates all go through the
//! same polyphase-style evaluation over the input history, so a streaming
//! resampler fed in chunks produces exactly the one-shot result (with the usual
//! group delay: the first outputs need `lookahead` future samples, which
//! `finish` supplies as zeros at the end of a stream). Output positions are
//! computed from the exact integer ratio of the two rates, so a long stream
//! does not drift.

use crate::{err, Result};

/// Lowest and highest sample rates the resampler accepts.
pub const MIN_RATE: u32 = 8_000;
pub const MAX_RATE: u32 = 192_000;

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
struct Kernel {
    half: Vec<f32>, // distances 0..=ZEROS input samples, `phase_steps` per sample
    phase_steps: usize,
}

impl Kernel {
    fn new(src_rate: u32, dst_rate: u32) -> Kernel {
        let cutoff = 0.92 * (dst_rate.min(src_rate) as f64 / src_rate as f64);
        let phase_steps = 1024usize;
        let denom = bessel_i0(BETA);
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
        Kernel { half, phase_steps }
    }

    fn tap(&self, dist_in_input_samples: f64) -> f32 {
        if dist_in_input_samples < 0.0 {
            return 0.0;
        }
        let pos = dist_in_input_samples * self.phase_steps as f64;
        let idx = pos.floor() as usize;
        if idx >= self.half.len().saturating_sub(1) {
            return 0.0;
        }
        let frac = (pos - idx as f64) as f32;
        self.half[idx] * (1.0 - frac) + self.half[idx + 1] * frac
    }
}

fn check_rate(rate: u32, what: &str) -> Result<()> {
    if !(MIN_RATE..=MAX_RATE).contains(&rate) {
        return err(format!("unsupported {what} rate {rate} Hz (supported range: {MIN_RATE} to {MAX_RATE} Hz)"));
    }
    Ok(())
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
        check_rate(src_rate, "source")?;
        check_rate(dst_rate, "destination")?;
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

    /// Input position of output `out_index`, and the steps of one output, as
    /// exact integers: position = num / den input samples.
    fn position(&self, out_index: u64) -> (u64, u64) {
        let g = gcd(self.src_rate as u64, self.dst_rate as u64);
        let step_num = self.src_rate as u64 / g;
        let step_den = self.dst_rate as u64 / g;
        (out_index.saturating_mul(step_num), step_den)
    }

    fn eval(&self, out_index: u64, total_in: u64) -> f32 {
        // The position is exact in integers (num/den input samples); only the
        // fractional offset inside one input sample is a float, so the kernel
        // argument stays the same for every period of the ratio.
        let (num, den) = self.position(out_index);
        let centre = (num / den) as i64;
        let frac = (num % den) as f64 / den as f64;
        let radius = ZEROS as i64 + 1;
        let mut acc = 0.0f64;
        for k in (centre - radius + 1)..=(centre + radius) {
            if k < 0 {
                continue;
            }
            let idx = k as u64;
            if idx >= total_in {
                continue;
            }
            let v = if idx >= self.base && idx < self.base + self.history.len() as u64 {
                self.history[(idx - self.base) as usize] as f64
            } else {
                continue;
            };
            if v == 0.0 {
                continue;
            }
            let dist = ((k - centre) as f64 - frac).abs();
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
        let mut out = Vec::new();
        loop {
            let (num, den) = self.position(self.next_out);
            // The output needs input up to its position + ZEROS (ceil).
            let need = num.div_ceil(den) + ZEROS as u64;
            if need > total {
                break;
            }
            out.push(self.eval(self.next_out, total));
            self.next_out += 1;
        }
        // Drop history the kernel can no longer reach.
        let (num, den) = self.position(self.next_out);
        let keep_from = num / den;
        let keep_back = keep_from.saturating_sub(ZEROS as u64 + 2);
        let drop = (keep_back.saturating_sub(self.base) as usize).min(self.history.len());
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
        // round(total * dst / src) in integers.
        let target = (total.saturating_mul(self.dst_rate as u64) * 2 + self.src_rate as u64) / (2 * self.src_rate as u64);
        let mut out = Vec::new();
        while self.next_out < target {
            out.push(self.eval(self.next_out, total));
            self.next_out += 1;
        }
        Ok(out)
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, secs: f32, freq: f32) -> Vec<f32> {
        (0..(rate as f32 * secs) as usize).map(|i| (i as f32 / rate as f32 * freq * 2.0 * std::f32::consts::PI).sin()).collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
    }

    #[test]
    fn sine_survives_the_rate_pairs() {
        for (src, dst) in [(8_000u32, 16_000u32), (16_000, 8_000), (44_100, 16_000), (48_000, 16_000), (22_050, 16_000), (32_000, 16_000), (11_025, 16_000), (12_000, 16_000), (88_200, 16_000), (96_000, 16_000), (16_000, 44_100), (24_000, 24_000)] {
            let sig = sine(src, 0.5, 1000.0);
            let out = resample(&sig, src, dst).unwrap();
            let expect = ((sig.len() as u128 * dst as u128 * 2 + src as u128) / (2 * src as u128)) as usize;
            assert_eq!(out.len(), expect, "{src}->{dst} length");
            let a = src.min(dst) as usize / 10;
            let b = out.len().saturating_sub(dst as usize / 10);
            let d = (0..30_000usize)
                .map(|k| {
                    let i = a + k * (b - a) / 30_000;
                    let t = i as f32 / dst as f32;
                    (out[i] - (t * 1000.0 * 2.0 * std::f32::consts::PI).sin()).abs()
                })
                .fold(0.0f32, f32::max);
            assert!(d < 0.02, "{src}->{dst} 1 kHz sine max diff {d}");
        }
    }

    #[test]
    fn high_frequency_is_cut_when_downsampling() {
        let sig = sine(16_000, 1.0, 6000.0);
        let out = resample(&sig, 16_000, 8_000).unwrap();
        let mid = &out[out.len() / 4..3 * out.len() / 4];
        assert!(rms(mid) < 0.02, "6 kHz tone leaked into 8 kHz output rms {}", rms(mid));
        let sig3 = sine(16_000, 1.0, 3000.0);
        let out3 = resample(&sig3, 16_000, 8_000).unwrap();
        let mid3 = &out3[out3.len() / 4..3 * out3.len() / 4];
        assert!(rms(mid3) > 0.6, "3 kHz tone lost rms {}", rms(mid3));
    }

    #[test]
    fn streaming_joins_to_one_shot() {
        for (src, dst) in [(48_000u32, 16_000u32), (44_100, 16_000), (16_000, 24_000), (8_000, 48_000), (22_050, 16_000)] {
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
                chunk = chunk * 2 + 17;
            }
            joined.extend(r.finish().unwrap());
            assert_eq!(joined.len(), whole.len(), "{src}->{dst} length");
            let d = joined.iter().zip(&whole).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(d < 1e-6, "{src}->{dst} streaming diff {d}");
        }
    }

    #[test]
    fn rates_outside_the_range_are_errors() {
        assert!(resample(&[0.0; 10], 7_999, 16_000).is_err());
        assert!(resample(&[0.0; 10], 16_000, 192_001).is_err());
        assert!(resample(&[0.0; 10], 0, 16_000).is_err());
        assert!(resample(&[0.0; 10], 44_100, 16_000).is_ok());
        assert!(resample(&[0.0; 10], 192_000, 8_000).is_ok());
    }

    #[test]
    fn a_long_stream_holds_its_phase() {
        // A minute of a 1 kHz tone at 44.1 kHz in: the last second still lines
        // up with the tone at 16 kHz. Positions come from the exact integer
        // ratio, and the one-hour run in the report holds the same phase.
        let src = 44_100u32;
        let mut r = StreamingResampler::new(src, 16_000).unwrap();
        let total = (src as usize) * 60;
        let block = 44_100usize;
        let mut out_len = 0usize;
        let mut tail: Vec<f32> = Vec::new();
        let mut fed = 0usize;
        while fed < total {
            let end = (fed + block).min(total);
            let sig: Vec<f32> = (fed..end).map(|i| (i as f32 / src as f32 * 1000.0 * 2.0 * std::f32::consts::PI).sin()).collect();
            let out = r.push(&sig).unwrap();
            out_len += out.len();
            if end == total {
                tail = out;
            }
            fed = end;
        }
        let fin = r.finish().unwrap();
        out_len += fin.len();
        assert_eq!(out_len as u64, (total as u64 * 16_000 * 2 + src as u64) / (2 * src as u64), "hour length");
        let all: Vec<f32> = [tail, fin].concat();
        assert!(all.len() > 1000);
        let start_out = out_len - all.len();
        let d = all.iter().enumerate().map(|(j, &v)| {
            let i = start_out + j;
            let t = i as f32 / 16_000.0;
            (v - (t * 1000.0 * 2.0 * std::f32::consts::PI).sin()).abs()
        }).fold(0.0f32, f32::max);
        assert!(d < 0.05, "phase drift at the end of the stream: max diff {d}");
    }

    #[test]
    fn constant_signal_passes_at_unity_gain() {
        let out = resample(&[0.3f32; 4800], 48_000, 16_000).unwrap();
        let mid = &out[100..out.len() - 100];
        let d = mid.iter().map(|v| (v - 0.3).abs()).fold(0.0f32, f32::max);
        assert!(d < 0.01, "DC diff {d}");
    }
}
