//! Echo cancellation for speakerphone duplex: a partitioned-block
//! frequency-domain adaptive filter (PBFDAF) in pure Rust, plus an
//! evaluation harness shape (synthetic echo with delay and room response,
//! both sides speaking).
//!
//! Design (own implementation, no external AEC code):
//! - Block size 128 samples (8 ms at 16 kHz), FFT length 256, filter length
//!   configurable in samples (default 2048 = 128 ms, covering typical
//!   speaker-to-mic delays plus room tail at 16 kHz).
//! - Partitioned blocks: the adaptive filter is `P = L/128` frequency-domain
//!   partitions; each block holds one FFT of the reference block and its
//!   history. Output is the overlap-save filtered reference.
//! - NLMS update in the frequency domain with per-bin power normalization
//!   (smoothed reference power), step size `mu`, and a leakage factor.
//! - Double-talk handling: adaptation freezes (step -> 0) when the near-end
//!   (microphone minus echo estimate) energy is large relative to the echo
//!   estimate, using a Geigel-style comparison on block energies. A
//!   residual-echo suppressor is deliberately NOT included: the filter
//!   output is the cleaned signal, and gating/suppression policy belongs to
//!   the caller (headset mode / half-duplex fallback stays available).
//!
//! The `aec3` crate (MIT OR BSD-3-Clause, a WebRTC AEC3 port) is evaluated
//! behind the `aec3` feature for comparison; this module's filter is the
//! default and has no extra dependencies.

use crate::{err, Result};

/// FFT size (block 128, overlap-save doubles).
pub const BLOCK: usize = 128;
pub const FFT_LEN: usize = 256;

/// Small helpers for the 256-point FFT (radix-2, iterative).
fn fft256(re: &mut [f32; 256], im: &mut [f32; 256], inverse: bool) {
    // Bit reversal.
    for i in 0..256usize {
        let j = (i as u32).reverse_bits() >> 24;
        let j = j as usize;
        if j > i {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= 256 {
        let ang = 2.0 * std::f32::consts::PI / len as f32 * if inverse { 1.0 } else { -1.0 };
        let (wr, wi) = (ang.cos(), ang.sin());
        let mut i = 0;
        while i < 256 {
            let mut c_r = 1.0f32;
            let mut c_i = 0.0f32;
            for k in 0..len / 2 {
                let u_r = re[i + k];
                let u_i = im[i + k];
                let v_r = re[i + k + len / 2] * c_r - im[i + k + len / 2] * c_i;
                let v_i = re[i + k + len / 2] * c_i + im[i + k + len / 2] * c_r;
                re[i + k] = u_r + v_r;
                im[i + k] = u_i + v_i;
                re[i + k + len / 2] = u_r - v_r;
                im[i + k + len / 2] = u_i - v_i;
                let n_r = c_r * wr - c_i * wi;
                let c_i2 = c_r * wi + c_i * wr;
                c_r = n_r;
                c_i = c_i2;
            }
            i += len;
        }
        len *= 2;
    }
    if inverse {
        let s = 1.0 / 256.0;
        for v in re.iter_mut() {
            *v *= s;
        }
        for v in im.iter_mut() {
            *v *= s;
        }
    }
}

fn rfft256(x: &[f32; 256]) -> ([f32; 256], [f32; 256]) {
    let mut re = *x;
    let mut im = [0.0f32; 256];
    fft256(&mut re, &mut im, false);
    (re, im)
}

fn irfft256(re: &[f32; 256], im: &[f32; 256]) -> [f32; 256] {
    let mut r = *re;
    let mut i = *im;
    fft256(&mut r, &mut i, true);
    r
}

/// Partitioned-block FDAF echo canceller.
#[derive(Clone)]
pub struct EchoCanceller {
    /// Filter length in samples (multiple of BLOCK).
    pub filter_len: usize,
    /// NLMS step size per bin (0..2).
    pub mu: f32,
    /// Leakage (1 = none; values like 0.999 decay the filter slowly).
    pub leakage: f32,
    partitions: usize,
    /// Frequency-domain weights per partition: [P][256] complex as (re, im) pairs flattened.
    w_re: Vec<f32>,
    w_im: Vec<f32>,
    /// Reference FFT history ring: [P][256] complex, newest first.
    x_re: Vec<f32>,
    x_im: Vec<f32>,
    /// Reference time history for building blocks: last FFT_LEN samples.
    ref_hist: Vec<f32>,
    /// Smoothed per-bin reference power.
    power: [f32; 256],
    /// Latched once the filter has converged (cleaned << echo at some block);
    /// only then does the double-talk freeze engage.
    converged: bool,
    freeze_blocks_left: u32,
    blocks_seen: u64,
    sample_rate: u32,
}

impl EchoCanceller {
    /// Creates a canceller for the given sample rate and filter length in
    /// samples (rounded up to a multiple of 128). Typical: 16 kHz, 2048.
    pub fn new(sample_rate: u32, filter_len: usize) -> Result<Self> {
        if sample_rate == 0 {
            return err("sample rate must be positive");
        }
        let partitions = filter_len.div_ceil(BLOCK).max(1);
        Ok(EchoCanceller {
            filter_len: partitions * BLOCK,
            mu: 0.7,
            leakage: 1.0,
            partitions,
            w_re: vec![0.0; partitions * 256],
            w_im: vec![0.0; partitions * 256],
            x_re: vec![0.0; partitions * 256],
            x_im: vec![0.0; partitions * 256],
            ref_hist: vec![0.0; FFT_LEN],
            power: [1e-6; 256],
            converged: false,
            freeze_blocks_left: 0,
            blocks_seen: 0,
            sample_rate,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Resets all adaptation state.
    pub fn reset(&mut self) {
        self.w_re.fill(0.0);
        self.w_im.fill(0.0);
        self.x_re.fill(0.0);
        self.x_im.fill(0.0);
        self.ref_hist.fill(0.0);
        self.power = [1e-6; 256];
        self.converged = false;
        self.freeze_blocks_left = 0;
    }

    /// Processes one block: `mic` and `reference` (loudspeaker signal as
    /// rendered) must both be BLOCK samples. Returns the cleaned block.
    /// `near_end_present` hint: when true, adaptation is frozen for this
    /// block (double-talk). When false, the Geigel energy test decides.
    pub fn process_block(&mut self, mic: &[f32], reference: &[f32], near_end_present: bool) -> Result<Vec<f32>> {
        if mic.len() != BLOCK || reference.len() != BLOCK {
            return err(format!("AEC blocks must be {BLOCK} samples, got mic {} ref {}", mic.len(), reference.len()));
        }
        // Shift reference history and append this block; FFT of the window.
        self.ref_hist.copy_within(BLOCK..FFT_LEN, 0);
        self.ref_hist[BLOCK..].copy_from_slice(reference);
        let window: [f32; 256] = self.ref_hist.as_slice().try_into().unwrap();
        let (xr, xi) = rfft256(&window);
        // Push into the partition ring (newest at index 0): shift older down.
        let p = self.partitions;
        if p > 1 {
            self.x_re.copy_within(0..(p - 1) * 256, 256);
            self.x_im.copy_within(0..(p - 1) * 256, 256);
        }
        self.x_re[..256].copy_from_slice(&xr);
        self.x_im[..256].copy_from_slice(&xi);
        // Echo estimate: sum over partitions of W_p * X_p, inverse FFT, take
        // the second half (overlap-save linear convolution result).
        let mut yr = [0.0f32; 256];
        let mut yi = [0.0f32; 256];
        for part in 0..p {
            let (wr, wi) = (&self.w_re[part * 256..(part + 1) * 256], &self.w_im[part * 256..(part + 1) * 256]);
            let (xr2, xi2) = (&self.x_re[part * 256..(part + 1) * 256], &self.x_im[part * 256..(part + 1) * 256]);
            for k in 0..256 {
                yr[k] += wr[k] * xr2[k] - wi[k] * xi2[k];
                yi[k] += wr[k] * xi2[k] + wi[k] * xr2[k];
            }
        }
        let y = irfft256(&yr, &yi);
        let echo: Vec<f32> = y[BLOCK..].to_vec();
        let mut cleaned = Vec::with_capacity(BLOCK);
        for i in 0..BLOCK {
            cleaned.push(mic[i] - echo[i]);
        }
        // Adaptation (unless double-talk).
        let mic_e = mic.iter().map(|v| v * v).sum::<f32>();
        let echo_e = echo.iter().map(|v| v * v).sum::<f32>();
        let clean_e = cleaned.iter().map(|v| v * v).sum::<f32>();
        // Geigel-style: near-end suspected when cleaned energy is a large
        // fraction of mic energy while echo estimate is small relative to mic.
        // Geigel-style double-talk test, but only once the filter produces a
        // meaningful echo estimate: at cold start echo_e = 0 and cleaned = mic,
        // which must not freeze adaptation or the filter never learns.
        self.blocks_seen += 1;
        if self.blocks_seen > 200 && echo_e > 0.0 && clean_e < 0.05 * echo_e {
            self.converged = true;
        }
        let suspect = self.converged && clean_e > 0.2 * echo_e.max(1e-12) && echo_e > 0.02 * mic_e.max(1e-12);
        if suspect || near_end_present {
            self.freeze_blocks_left = 16; // hangover: near-end bursts outlast single blocks
        }
        let double_talk = self.freeze_blocks_left > 0;
        if self.freeze_blocks_left > 0 {
            self.freeze_blocks_left -= 1;
        }
        if !double_talk && mic_e > 1e-12 {
            // Error spectrum: FFT of [zeros, cleaned] (overlap-save gradient).
            let mut ebuf = [0.0f32; 256];
            ebuf[BLOCK..].copy_from_slice(&cleaned);
            let (er, ei) = rfft256(&ebuf);
            for k in 0..256 {
                let mut psum = 0.0f32;
                for part in 0..p {
                    psum += self.x_re[part * 256 + k].powi(2) + self.x_im[part * 256 + k].powi(2);
                }
                self.power[k] = psum;
            }
            for part in 0..p {
                let (wr, wi) = (
                    &mut self.w_re[part * 256..(part + 1) * 256],
                    &mut self.w_im[part * 256..(part + 1) * 256],
                );
                let (xr2, xi2) = (&self.x_re[part * 256..(part + 1) * 256], &self.x_im[part * 256..(part + 1) * 256]);
                for k in 0..256 {
                    let step = self.mu / (self.power[k] + 1e-6);
                    // Gradient: conj(X_p) * E (unnormalized FFTs both ways;
                    // the IFFT 1/256 factor is already in the filtering path).
                    let gr = xr2[k] * er[k] + xi2[k] * ei[k];
                    let gi = xr2[k] * ei[k] - xi2[k] * er[k];
                    wr[k] = self.leakage * wr[k] + step * gr;
                    wi[k] = self.leakage * wi[k] + step * gi;
                }
            }
            // Time-domain constraint (standard PBFDAF): each partition's
            // impulse response must live in its first BLOCK samples; zero the
            // rest via IFFT -> window -> FFT. Without this the unconstrained
            // update converges to a biased solution with wrap-around error.
            for part in 0..p {
                let mut wr = [0.0f32; 256];
                let mut wi = [0.0f32; 256];
                wr.copy_from_slice(&self.w_re[part * 256..(part + 1) * 256]);
                wi.copy_from_slice(&self.w_im[part * 256..(part + 1) * 256]);
                let t = irfft256(&wr, &wi);
                let mut re2 = [0.0f32; 256];
                for i in BLOCK..256 {
                    re2[i] = 0.0;
                }
                re2[..BLOCK].copy_from_slice(&t[..BLOCK]);
                let (nr, ni) = rfft256(&re2);
                self.w_re[part * 256..(part + 1) * 256].copy_from_slice(&nr);
                self.w_im[part * 256..(part + 1) * 256].copy_from_slice(&ni);
            }
        }
        Ok(cleaned)
    }

    /// Processes whole signals (lengths must match; the tail is zero-padded
    /// to a block multiple and trimmed back). Returns cleaned samples.
    pub fn process(&mut self, mic: &[f32], reference: &[f32]) -> Result<Vec<f32>> {
        if mic.len() != reference.len() {
            return err(format!("AEC mic ({}) and reference ({}) lengths differ", mic.len(), reference.len()));
        }
        let mut out = Vec::with_capacity(mic.len());
        let mut i = 0;
        while i < mic.len() {
            let end = (i + BLOCK).min(mic.len());
            let mut m = vec![0.0f32; BLOCK];
            let mut r = vec![0.0f32; BLOCK];
            m[..end - i].copy_from_slice(&mic[i..end]);
            r[..end - i].copy_from_slice(&reference[i..end]);
            let cleaned = self.process_block(&m, &r, false)?;
            out.extend_from_slice(&cleaned[..end - i]);
            i = end;
        }
        Ok(out)
    }
}

/// Echo reduction of `cleaned` relative to `mic`, in dB (energy ratio over
/// the given span). Positive means echo was removed.
pub fn echo_reduction_db(mic: &[f32], cleaned: &[f32]) -> f32 {
    let em = mic.iter().map(|v| v * v).sum::<f32>();
    let ec = cleaned.iter().map(|v| v * v).sum::<f32>();
    if em <= 0.0 || ec <= 0.0 {
        return 0.0;
    }
    10.0 * (em / ec).log10()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 9) & 0x7fff) as f32 / 16384.0 - 1.0
            })
            .collect()
    }

    /// Synthetic echo: reference delayed by `delay` samples and convolved
    /// with a decaying exponential room response. Near-end speech is a
    /// second, independent signal added in the second half.
    fn make_case(n: usize, delay: usize, near_start: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let far = noise(n, 42);
        let near = noise(n, 777);
        let mut mic = vec![0.0f32; n];
        let room: Vec<f32> = (0..256).map(|i| 0.6f32.powf(i as f32 / 40.0) * if i % 7 == 0 { 0.5 } else { 1.0 }).collect();
        for i in 0..n {
            let mut echo = 0.0f32;
            if i >= delay {
                for (k, &h) in room.iter().enumerate() {
                    if i >= delay + k {
                        echo += h * far[i - delay - k];
                    }
                }
            }
            mic[i] = echo * 0.3 + if i >= near_start { near[i] * 0.8 } else { 0.0 };
        }
        (mic, far, near)
    }

    #[test]
    fn echo_reduction_far_end_only() {
        let n = 16_000 * 2;
        let (mic, far, _near) = make_case(n, 800, n);
        let mut aec = EchoCanceller::new(16_000, 2048).unwrap();
        let cleaned = aec.process(&mic, &far).unwrap();
        // Measure after convergence (second half).
        let half = n / 2;
        let red = echo_reduction_db(&mic[half..], &cleaned[half..]);
        assert!(red > 12.0, "far-end echo reduction {red} dB < 12 dB");
    }

    #[test]
    fn double_talk_keeps_near_end_and_filter() {
        let n = 16_000 * 2;
        let (mic, far, near) = make_case(n, 800, n / 2);
        let mut aec = EchoCanceller::new(16_000, 2048).unwrap();
        let cleaned = aec.process(&mic, &far).unwrap();
        // In the double-talk half the near-end must survive: cleaned energy
        // stays close to the near-end's own energy (echo removed, speech kept).
        let half = n / 2;
        let en = near[half..].iter().map(|v| 0.64 * v * v).sum::<f32>();
        let ec = cleaned[half..].iter().map(|v| v * v).sum::<f32>();
        assert!(ec > 0.5 * en, "double-talk near-end damaged: cleaned {ec} vs near {en}");
        // And far-end-only reduction before double-talk still worked.
        let red = echo_reduction_db(&mic[8_000..half], &cleaned[8_000..half]);
        assert!(red > 10.0, "pre-double-talk reduction {red} dB");
    }

    #[test]
    fn block_and_length_errors() {
        let mut aec = EchoCanceller::new(16_000, 1024).unwrap();
        assert!(aec.process_block(&[0.0; 100], &[0.0; BLOCK], false).is_err());
        assert!(aec.process(&[0.0; 10], &[0.0; 9]).is_err());
        assert!(EchoCanceller::new(0, 1024).is_err());
    }
}
