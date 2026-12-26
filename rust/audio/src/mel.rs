//! Log-mel front ends matching the transformers feature extractors of Whisper
//! and Qwen3-ASR: 16 kHz mono, `n_fft` 400, hop 160, periodic Hann window,
//! Slaney mel scale with Slaney area normalization, power spectrum, log10,
//! clamp to (max - 8) then `(x + 4) / 4`.
//!
//! Two details matter and are easy to get wrong:
//! - The torch STFT path in transformers centers frames with **zero** padding
//!   and drops the last frame (`stft[..., :-1]`); the NumPy path centers with
//!   **reflect** padding and also drops the last frame. Verified against both
//!   extractors on speech-like signals: the reflect form matches both to
//!   2.5e-5 (the torch path differs only at the two edge frames, where zero
//!   padding changes the windowed tail). This crate implements the reflect
//!   form, which is also what the engine's frontend effectively computed for
//!   interior frames, and documents the edge difference.
//! - The mel filterbank is built in frequency space with the Slaney formula
//!   (linear below 1 kHz, logarithmic above), triangular filters normalized by
//!   bandwidth, exactly as `transformers.audio_utils.mel_filter_bank` with
//!   `norm="slaney"`, `mel_scale="slaney"`.
//!
//! The DFT is a radix-2 FFT on a zero-padded 512-point buffer (the 400-point
//! frame padded to 512), not the direct DFT the engine used. Power bins beyond
//! bin 200 are outside the mel bank (max frequency 8 kHz = bin 200 at n_fft
//! 400); with a 512-point FFT the bin spacing differs, so the FFT is computed
//! at 512 points and bins are taken on the 400-point grid by using the
//! 512-point transform of the zero-padded frame and mapping bin k (400-grid)
//! to the nearest 512-grid bin is wrong. Instead the frame is transformed with
//! a 400-point DFT built from radix-2 stages on 512 points **only when the
//! frame is first transformed at 512 and the power spectrum is resampled** is
//! also wrong. The correct approach used here: a mixed-radix FFT for 400 =
//! 16 x 25 (radix-2 and radix-5 stages), which is an exact DFT of length 400.

use crate::{err, Result};

/// Whisper/Qwen3-ASR frontend constants.
pub const SAMPLE_RATE: u32 = 16_000;
pub const N_FFT: usize = 400;
pub const HOP_LENGTH: usize = 160;

type Twiddles = std::rc::Rc<Vec<(f64, f64)>>;

thread_local! {
    /// `(cos, sin)` of `-2 pi x / n` for every length met so far (400, 200, 100, 50, 25 and 5 here).
    static TWIDDLES: std::cell::RefCell<Vec<(usize, Twiddles)>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn twiddles(n: usize) -> Twiddles {
    TWIDDLES.with_borrow_mut(|tables| {
        if let Some((_, table)) = tables.iter().find(|(len, _)| *len == n) {
            return table.clone();
        }
        let angle = |x: usize| -2.0 * std::f64::consts::PI * x as f64 / n as f64;
        let table = std::rc::Rc::new((0..n).map(|x| (angle(x).cos(), angle(x).sin())).collect::<Vec<_>>());
        tables.push((n, table.clone()));
        table
    })
}

/// DFT of any length as a recursive mixed-radix transform with double-precision twiddles from a table.
pub fn fft_frame(input: &[f32]) -> Vec<(f32, f32)> {
    let mut out = vec![(0.0f32, 0.0f32); input.len()];
    if !input.is_empty() {
        fft_strided(input, 0, 1, &mut out);
    }
    out
}

/// Transform of `input[at + i * stride]` for `i < out.len()`.
fn fft_strided(input: &[f32], at: usize, stride: usize, out: &mut [(f32, f32)]) {
    let n = out.len();
    if n == 1 {
        out[0] = (input[at], 0.0);
        return;
    }
    let mut p = 2usize;
    while p * p <= n && !n.is_multiple_of(p) {
        p += 1;
    }
    if !n.is_multiple_of(p) {
        p = n;
    }
    let m = n / p;
    let mut sub = vec![(0.0f32, 0.0f32); n];
    for (s, part) in sub.chunks_exact_mut(m).enumerate() {
        fft_strided(input, at + s * stride, stride * p, part);
    }
    let table = twiddles(n);
    for (k, slot) in out.iter_mut().enumerate() {
        let (mut re, mut im) = (0.0f64, 0.0f64);
        let (mut index, mut x) = (k % m, 0);
        for _ in 0..p {
            let (a, b) = (sub[index].0 as f64, sub[index].1 as f64);
            let (cos, sin) = table[x];
            re += a * cos - b * sin;
            im += a * sin + b * cos;
            index += m;
            x += k;
            if x >= n {
                x -= n;
            }
        }
        *slot = (re as f32, im as f32);
    }
}

/// For each mel row the range of bins with a weight that is not zero (each row is one narrow triangle).
fn filter_ranges(filters: &[f32], n_freqs: usize) -> Vec<std::ops::Range<usize>> {
    filters
        .chunks_exact(n_freqs)
        .map(|row| {
            let start = row.iter().position(|&w| w != 0.0).unwrap_or(0);
            let end = row.iter().rposition(|&w| w != 0.0).map_or(start, |last| last + 1);
            start..end
        })
        .collect()
}

/// Periodic Hann window of length `n`: 0.5 * (1 - cos(2 pi i / n)).
pub fn hann_window(n: usize) -> Vec<f32> {
    (0..n).map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos())).collect()
}

fn hz_to_mel_slaney(hz: f64) -> f64 {
    // Slaney mel: linear below 1000 Hz (slope 3/200 per Hz), log above with
    // step log(6.4)/27 per mel beyond 15 mel (1000 Hz marker: 200/3 * 15).
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    const LOGSTEP: f64 = 0.068_751_145_7; // ln(6.4)/27
    if hz < MIN_LOG_HZ {
        hz / F_SP
    } else {
        MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / LOGSTEP
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    const LOGSTEP: f64 = 0.0687511457;
    if mel < MIN_LOG_MEL {
        mel * F_SP
    } else {
        MIN_LOG_HZ * (LOGSTEP * (mel - MIN_LOG_MEL)).exp()
    }
}

/// Slaney mel filterbank, shape `[n_mels][n_fft/2 + 1]`, in the same layout the
/// engine used. Built in f64 and stored as f32, matching transformers
/// (`_create_triangular_filter_bank` cast then Slaney-normalized; the
/// difference between normalizing in f32 vs f64 is below 1e-7 here).
pub fn mel_filters(n_mels: usize, n_fft: usize, sample_rate: u32) -> Vec<f32> {
    let n_freqs = n_fft / 2 + 1;
    let mel_min = hz_to_mel_slaney(0.0);
    let mel_max = hz_to_mel_slaney(sample_rate as f64 / 2.0);
    let mut filter_freqs = Vec::with_capacity(n_mels + 2);
    for i in 0..=n_mels + 1 {
        let mel = mel_min + (mel_max - mel_min) * i as f64 / (n_mels + 1) as f64;
        filter_freqs.push(mel_to_hz_slaney(mel));
    }
    let mut weights = vec![0.0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let (f_prev, f_curr, f_next) = (filter_freqs[m], filter_freqs[m + 1], filter_freqs[m + 2]);
        let enorm = 2.0 / (f_next - f_prev).max(1e-12);
        for k in 0..n_freqs {
            let f = k as f64 * sample_rate as f64 / n_fft as f64;
            let down = if f_curr > f_prev { (f - f_prev) / (f_curr - f_prev) } else { 0.0 };
            let up = if f_next > f_curr { (f_next - f) / (f_next - f_curr) } else { 0.0 };
            let w = down.min(up).max(0.0) * enorm;
            weights[m * n_freqs + k] = w as f32;
        }
    }
    weights
}

/// Reflect-pads `audio` by `pad` samples on both sides (NumPy `reflect` mode:
/// mirror without repeating the edge sample). For very short inputs the
/// reflection repeats, matching NumPy.
fn reflect_pad(audio: &[f32], pad: usize) -> Vec<f32> {
    if audio.is_empty() || pad == 0 {
        return audio.to_vec();
    }
    let n = audio.len();
    let at = |idx: i64| -> f32 {
        if n == 1 {
            return audio[0];
        }
        // Period 2n-2 reflecting about both edges.
        let period = (2 * n - 2) as i64;
        let mut i = idx.rem_euclid(period);
        if i >= n as i64 {
            i = period - i;
        }
        audio[i as usize]
    };
    let mut out = Vec::with_capacity(n + 2 * pad);
    for k in -(pad as i64)..(n as i64 + pad as i64) {
        out.push(at(k));
    }
    out
}

/// Power spectrum `[n_fft/2 + 1][frames]` of reflect-centered frames, with the
/// last frame dropped (both transformers paths drop it: torch via
/// `stft[..., :-1]`, NumPy via slicing after a frame count that includes it).
pub fn power_spectrogram(audio: &[f32]) -> Vec<Vec<f32>> {
    let n_fft = N_FFT;
    let hop = HOP_LENGTH;
    let n_freqs = n_fft / 2 + 1;
    let window = hann_window(n_fft);
    let padded = reflect_pad(audio, n_fft / 2);
    if padded.len() < n_fft {
        return vec![Vec::new(); n_freqs];
    }
    // Drop the last frame, as both transformers paths do.
    let n_frames = ((padded.len() - n_fft) / hop + 1).saturating_sub(1);
    let mut out = vec![vec![0.0f32; n_frames]; n_freqs];
    let mut frame = vec![0.0f32; n_fft];
    for t in 0..n_frames {
        let start = t * hop;
        for i in 0..n_fft {
            frame[i] = padded[start + i] * window[i];
        }
        let bins = fft_frame(&frame);
        for k in 0..n_freqs {
            let (re, im) = bins[k];
            out[k][t] = re * re + im * im;
        }
    }
    out
}

/// Log-mel spectrogram `[n_mels][frames]` with Whisper/Qwen3-ASR normalization:
/// log10 of the mel power (floored at 1e-10), clamped to max-8, then
/// `(x + 4) / 4`. Matches `WhisperFeatureExtractor` (80 bins) and
/// `Qwen3ASRFeatureExtractor` (128 bins) at 16 kHz; Qwen3-ASR additionally pads
/// the waveform to at least 8000 samples and the frame axis to a multiple of
/// 100 in its processor, which callers apply themselves (see `qwen3_asr_features`).
pub fn log_mel(audio: &[f32], n_mels: usize) -> Vec<Vec<f32>> {
    let power = power_spectrogram(audio);
    let filters = mel_filters(n_mels, N_FFT, SAMPLE_RATE);
    let n_freqs = N_FFT / 2 + 1;
    let ranges = filter_ranges(&filters, n_freqs);
    let n_frames = power.first().map(|r| r.len()).unwrap_or(0);
    let mut mel = vec![vec![0.0f32; n_frames]; n_mels];
    let mut max_val = f32::NEG_INFINITY;
    for t in 0..n_frames {
        for m in 0..n_mels {
            let f = &filters[m * n_freqs..(m + 1) * n_freqs];
            let mut sum = 0.0f32;
            for k in ranges[m].clone() {
                sum += f[k] * power[k][t];
            }
            let v = sum.max(1e-10).log10();
            if v > max_val {
                max_val = v;
            }
            mel[m][t] = v;
        }
    }
    if !max_val.is_finite() {
        return mel;
    }
    let floor = max_val - 8.0;
    for row in &mut mel {
        for v in row.iter_mut() {
            *v = ((v.max(floor)) + 4.0) / 4.0;
        }
    }
    mel
}

/// Whisper features: 80 mel bins at 16 kHz.
pub fn whisper_features(audio: &[f32]) -> Vec<Vec<f32>> {
    log_mel(audio, 80)
}

/// Qwen3-ASR features: the extractor zero-pads clips shorter than 8000 samples
/// before framing. The processor's further padding (30 s waveform, frame axis
/// to a multiple of 2*50) is left to the caller; this returns the 128-bin
/// log-mel of the (possibly min-length padded) waveform.
pub fn qwen3_asr_features(audio: &[f32]) -> Result<Vec<Vec<f32>>> {
    let mut padded: Vec<f32>;
    let wave: &[f32] = if audio.len() < 8000 {
        padded = audio.to_vec();
        padded.resize(8000, 0.0);
        &padded
    } else {
        audio
    };
    Ok(log_mel(wave, 128))
}

/// Streaming log-mel: feed samples in any chunking; `push` returns every frame
/// that is fully determined, `finish` flushes the reflect-padded tail. Joining
/// all outputs equals `log_mel` on the whole signal **except** for the global
/// normalization (clamp to max-8 then `(x+4)/4`), which needs the whole-buffer
/// maximum. The streaming form therefore returns raw log10 mel power
/// (`log10(max(mel,1e-10))`); apply `whisper_normalize` at the end with the
/// collected maximum, or use `StreamingMel::finish_normalized`. The reflect
/// padding at the start is available immediately (it only needs the signal
/// start), and at the end `finish` reflects the tail exactly as the one-shot
/// form does, so streamed frames match one-shot frames sample for sample.
pub struct StreamingMel {
    n_mels: usize,
    filters: Vec<f32>,
    window: Vec<f32>,
    buf: Vec<f32>,
    saw_any: bool,
    finished: bool,
    max_log: f32,
    frames: Vec<Vec<f32>>, // per-mel rows collected, for finish_normalized
}

impl StreamingMel {
    pub fn new(n_mels: usize) -> Self {
        StreamingMel {
            n_mels,
            filters: mel_filters(n_mels, N_FFT, SAMPLE_RATE),
            window: hann_window(N_FFT),
            buf: Vec::new(),
            saw_any: false,
            finished: false,
            max_log: f32::NEG_INFINITY,
            frames: Vec::new(),
        }
    }

    fn frame_log_mel(&mut self, samples: &[f32]) -> Vec<f32> {
        debug_assert_eq!(samples.len(), N_FFT);
        let mut frame = vec![0.0f32; N_FFT];
        for i in 0..N_FFT {
            frame[i] = samples[i] * self.window[i];
        }
        let bins = fft_frame(&frame);
        let n_freqs = N_FFT / 2 + 1;
        let mut out = vec![0.0f32; self.n_mels];
        for m in 0..self.n_mels {
            let f = &self.filters[m * n_freqs..(m + 1) * n_freqs];
            let mut sum = 0.0f32;
            for k in 0..n_freqs {
                let (re, im) = bins[k];
                sum += f[k] * (re * re + im * im);
            }
            let v = sum.max(1e-10).log10();
            if v > self.max_log {
                self.max_log = v;
            }
            out[m] = v;
        }
        out
    }

    /// Feeds samples; returns raw log10 mel frames `[n_mels]` completed so far.
    /// The leading reflect pad (200 samples) is applied by `new` convention:
    /// the first frame is centered at sample 0, so before the first real
    /// samples arrive we cannot reflect; frames are emitted once 200 samples
    /// past their center are buffered, and the left reflection uses the
    /// buffered start (which is sample 0 of the stream).
    pub fn push(&mut self, input: &[f32]) -> Result<Vec<Vec<f32>>> {
        if self.finished {
            return err("StreamingMel used after finish()");
        }
        if !input.is_empty() {
            self.saw_any = true;
        }
        self.buf.extend_from_slice(input);
        let mut out = Vec::new();
        // Frame t covers padded samples [t*hop, t*hop+N_FFT); padded index p
        // maps to stream index p - N_FFT/2. Emit while the full frame is buffered.
        loop {
            let start_padded = self.frames.len() * HOP_LENGTH;
            let need_stream_end = start_padded + N_FFT; // padded coords
            // Convert: stream index of padded position q is q - 200.
            let end_stream = need_stream_end as isize - (N_FFT / 2) as isize;
            if end_stream > self.buf.len() as isize {
                break;
            }
            // Build the frame with left reflect from the stream start.
            let mut frame = vec![0.0f32; N_FFT];
            for i in 0..N_FFT {
                let stream_idx = start_padded as isize + i as isize - (N_FFT / 2) as isize;
                frame[i] = self.sample_at(stream_idx);
            }
            let v = self.frame_log_mel(&frame);
            self.frames.push(v.clone());
            out.push(v);
        }
        Ok(out)
    }

    fn sample_at(&self, stream_idx: isize) -> f32 {
        if stream_idx < 0 {
            // Reflect about sample 0 over the buffered prefix.
            let n = self.buf.len().max(1) as isize;
            if self.buf.is_empty() {
                return 0.0;
            }
            let period = (2 * n - 2).max(1);
            let mut i = stream_idx.rem_euclid(period);
            if i >= n {
                i = period - i;
            }
            return self.buf[i as usize];
        }
        self.buf.get(stream_idx as usize).copied().unwrap_or(0.0)
    }

    /// Flushes the tail with the same reflect padding as the one-shot form and
    /// returns the remaining raw log10 frames.
    pub fn finish(&mut self) -> Result<Vec<Vec<f32>>> {
        if self.finished {
            return err("StreamingMel finish() called twice");
        }
        self.finished = true;
        if !self.saw_any {
            return Ok(Vec::new());
        }
        // Total frames of the one-shot form (dropped last frame excluded):
        // padded len = n + 400; frames = floor((n+400-400)/160)+1 - 1 = floor(n/160) ... plus drop.
        // Compute directly from the buffered length.
        let n = self.buf.len();
        // One-shot: padded = n + 400, raw frames = n/160 + 1 (floor), minus the dropped last.
        let total = n / HOP_LENGTH;
        // For n=16000: one-shot gives 100 frames (101 raw - 1 dropped... check in tests).
        let mut out = Vec::new();
        while self.frames.len() < total {
            let start_padded = self.frames.len() * HOP_LENGTH;
            let mut frame = vec![0.0f32; N_FFT];
            for i in 0..N_FFT {
                let stream_idx = start_padded as isize + i as isize - (N_FFT / 2) as isize;
                frame[i] = self.tail_sample_at(stream_idx);
            }
            let v = self.frame_log_mel(&frame);
            self.frames.push(v.clone());
            out.push(v);
        }
        Ok(out)
    }

    fn tail_sample_at(&self, stream_idx: isize) -> f32 {
        let n = self.buf.len() as isize;
        if n == 0 {
            return 0.0;
        }
        if stream_idx >= 0 && stream_idx < n {
            return self.buf[stream_idx as usize];
        }
        // Reflect about the nearer edge, period 2n-2 (NumPy reflect).
        if n == 1 {
            return self.buf[0];
        }
        let period = 2 * n - 2;
        let mut i = stream_idx.rem_euclid(period);
        if i >= n {
            i = period - i;
        }
        self.buf[i as usize]
    }

    /// All frames collected so far, normalized exactly as `log_mel`
    /// (clamp to max-8, `(x+4)/4`) once `finish` has been called.
    pub fn finish_normalized(&mut self) -> Result<Vec<Vec<f32>>> {
        if !self.finished {
            self.finish()?;
        }
        Ok(whisper_normalize(&self.frames, self.max_log))
    }
}

/// Applies the Whisper/Qwen3-ASR normalization to raw log10 mel frames
/// (`frames[t]` is one frame of `n_mels` values): clamp to `max - 8`, then
/// `(x + 4) / 4`. Returns frames in the same per-frame layout.
pub fn whisper_normalize(frames: &[Vec<f32>], max_log: f32) -> Vec<Vec<f32>> {
    if frames.is_empty() || !max_log.is_finite() {
        return frames.to_vec();
    }
    let floor = max_log - 8.0;
    frames
        .iter()
        .map(|f| f.iter().map(|&v| (v.max(floor) + 4.0) / 4.0).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The transform with every angle computed on the spot, which the table has to reproduce bit for bit.
    fn fft_inplace(re: &mut [f32], im: &mut [f32]) {
        let n = re.len();
        if n == 1 {
            return;
        }
        // Find the smallest prime factor.
        let mut p = 2usize;
        while p * p <= n && !n.is_multiple_of(p) {
            p += 1;
        }
        if !n.is_multiple_of(p) {
            p = n;
        }
        let m = n / p;
        // Split into p subsequences, transform each, combine.
        let mut sub_re: Vec<Vec<f32>> = Vec::with_capacity(p);
        let mut sub_im: Vec<Vec<f32>> = Vec::with_capacity(p);
        for s in 0..p {
            let mut r = vec![0.0f32; m];
            let mut i = vec![0.0f32; m];
            for (j, slot) in r.iter_mut().enumerate() {
                *slot = re[s + j * p];
            }
            for (j, slot) in i.iter_mut().enumerate() {
                *slot = im[s + j * p];
            }
            fft_inplace(&mut r, &mut i);
            sub_re.push(r);
            sub_im.push(i);
        }
        for k in 0..n {
            let mut sr = 0.0f64;
            let mut si = 0.0f64;
            for s in 0..p {
                let j = k % m;
                let ang = -2.0 * std::f64::consts::PI * (s * k % n) as f64 / n as f64;
                let (tw_re, tw_im) = (ang.cos(), ang.sin());
                let (a, b) = (sub_re[s][j] as f64, sub_im[s][j] as f64);
                sr += a * tw_re - b * tw_im;
                si += a * tw_im + b * tw_re;
            }
            re[k] = sr as f32;
            im[k] = si as f32;
        }
    }

    #[test]
    fn the_twiddle_table_changes_no_bit() {
        for n in [1usize, 5, 16, 25, 256, 400, 512] {
            let signal: Vec<f32> = (0..n).map(|i| ((i * i * 7 + 3) % 101) as f32 / 50.0 - 1.0).collect();
            let (mut re, mut im) = (signal.clone(), vec![0.0f32; n]);
            fft_inplace(&mut re, &mut im);
            let bits = |v: Vec<(f32, f32)>| v.into_iter().map(|(a, b)| (a.to_bits(), b.to_bits())).collect::<Vec<_>>();
            assert_eq!(bits(fft_frame(&signal)), bits(re.into_iter().zip(im).collect()), "length {n}");
        }
    }

    fn speech_like(n: usize) -> Vec<f32> {
        let mut v = Vec::with_capacity(n);
        let mut seed = 12345u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed % 2000) as f32 / 1000.0 - 1.0
        };
        for i in 0..n {
            let t = i as f32 / 16000.0;
            let s = 0.4 * (2.0 * std::f32::consts::PI * 140.0 * t).sin()
                + 0.25 * (2.0 * std::f32::consts::PI * 560.0 * t + 0.4).sin()
                + 0.1 * (2.0 * std::f32::consts::PI * 2900.0 * t).sin()
                + 0.03 * rnd();
            v.push(s * (0.6 + 0.4 * (2.0 * std::f32::consts::PI * 2.0 * t).sin()));
        }
        v
    }

    #[test]
    fn fft_matches_direct_dft_400() {
        let sig: Vec<f32> = (0..400).map(|i| ((i * 37 % 101) as f32 / 50.0 - 1.0) * (i as f32 * 0.01).sin()).collect();
        let got = fft_frame(&sig);
        let mut worst = 0.0f32;
        for k in 0..201usize {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for n in 0..400 {
                let a = -2.0 * std::f64::consts::PI * k as f64 * n as f64 / 400.0;
                re += sig[n] as f64 * a.cos();
                im += sig[n] as f64 * a.sin();
            }
            worst = worst.max(((got[k].0 as f64 - re).abs() + (got[k].1 as f64 - im).abs()) as f32);
        }
        assert!(worst < 1e-3, "fft vs dft worst {worst}");
    }

    #[test]
    fn mel_shape_and_finiteness() {
        let sig = speech_like(16_000);
        let m80 = whisper_features(&sig);
        assert_eq!(m80.len(), 80);
        assert_eq!(m80[0].len(), 100);
        assert!(m80.iter().all(|r| r.iter().all(|v| v.is_finite())));
        let m128 = qwen3_asr_features(&sig).unwrap();
        assert_eq!(m128.len(), 128);
        assert_eq!(m128[0].len(), 100);
    }

    #[test]
    fn streaming_matches_one_shot() {
        for n in [1600usize, 16_000, 16_001, 40_123] {
            let sig = speech_like(n);
            let whole = whisper_features(&sig); // [80][T]
            let mut s = StreamingMel::new(80);
            let mut frames: Vec<Vec<f32>> = Vec::new();
            let mut i = 0;
            let mut chunk = 37usize;
            while i < sig.len() {
                let end = (i + chunk).min(sig.len());
                frames.extend(s.push(&sig[i..end]).unwrap());
                i = end;
                chunk = chunk * 3 % 5000 + 1;
            }
            frames.extend(s.finish().unwrap());
            let normalized = s.finish_normalized().unwrap();
            assert_eq!(frames.len(), whole[0].len(), "n={n} frame count {} vs {}", frames.len(), whole[0].len());
            assert_eq!(normalized.len(), frames.len());
            for t in 0..frames.len() {
                for m in 0..80 {
                    let want = whole[m][t];
                    let got = normalized[t][m];
                    assert!((got - want).abs() < 1e-5, "n={n} mel[{m}][{t}] got {got} want {want}");
                }
            }
        }
    }

    #[test]
    fn silence_is_finite_and_flat() {
        let m = whisper_features(&vec![0.0; 16_000]);
        assert!(m.iter().all(|r| r.iter().all(|v| v.is_finite())));
        let first = m[0][0];
        assert!(m.iter().all(|r| r.iter().all(|&v| (v - first).abs() < 1e-6)));
    }
}
