//! Native Silero VAD (16 kHz): the MIT upstream ONNX graph
//! (`silero_vad_16k_op15.onnx`, snakers4/silero-vad) reimplemented in pure
//! Rust FP32. No ONNX runtime is involved at run time; the weights are read
//! from the converted safetensors file (same tensors, same shapes).
//!
//! Frame by frame, exactly as the ONNX graph and the upstream
//! `OnnxWrapper.__call__`:
//! - input is 512 samples at 16 kHz with a 64-sample left context carried
//!   between frames (the context is prepended, then the last 64 samples of
//!   the concatenated frame become the next context);
//! - the 576-sample frame is reflect-padded on the left by 64 (the graph's
//!   pad amount for this input length), giving 640 samples;
//! - a 258-row STFT basis convolution (kernel 256, stride 128) gives
//!   [258][4]; rows 0..129 are the cosine part and 129..258 the sine part;
//!   magnitude = sqrt(re^2 + im^2) is [129][4] (frequency x time);
//! - four 1-D convs over time (129->128 K3 pad1, 128->64 K3 stride2 pad1,
//!   64->64 K3 stride2 pad1, 64->128 K3 pad1), each followed by ReLU, ending
//!   with a single time step of 128 features (the graph's Gather);
//! - one LSTM step (hidden 128, PyTorch gate order i,f,g,o) with state
//!   [h;c] carried between frames (the graph's `state` input/output);
//! - a 1x1 conv (128->1) + sigmoid gives the speech probability.
//!
//! `VadStream` is the streaming form: feed 512-sample frames (or use
//! `push_samples` to chunk arbitrary inputs), get one probability per frame.
//! Probabilities match the ONNX reference to float rounding (asserted in
//! tests against onnxruntime outputs).
//!
//! The turn controller (`TurnController`) is a pure state machine on top of
//! frame probabilities: speech start, short-pause tolerance, end of turn,
//! barge-in while the assistant speaks, and backchannels ("mm-hm") that do
//! not interrupt. Times are configurable.

use crate::codec::safetensors::Safetensors;
use crate::{err, Result};

/// Samples per VAD frame at 16 kHz (32 ms).
pub const FRAME_SAMPLES: usize = 512;
/// Left context samples carried between frames.
pub const CONTEXT_SAMPLES: usize = 64;

/// Silero VAD weights (converted from the upstream ONNX file).
#[derive(Clone)]
pub struct SileroVad {
    basis: Vec<f32>, // [258][256]
    enc_w: [Vec<f32>; 4],
    enc_b: [Vec<f32>; 4],
    enc_in: [usize; 4],
    enc_out: [usize; 4],
    lstm_wih: Vec<f32>, // [512][128]
    lstm_whh: Vec<f32>,
    lstm_bih: Vec<f32>,
    lstm_bhh: Vec<f32>,
    head_w: Vec<f32>, // [128]
    head_b: f32,
}

impl SileroVad {
    /// The bundled Silero 16 kHz weights (MIT, snakers4/silero-vad; see
    /// `licenses/Silero-MIT.txt` and THIRD_PARTY.md), embedded at compile
    /// time so the runtime needs no external file.
    pub fn bundled() -> Result<Self> {
        static BYTES: &[u8] = include_bytes!("../tests/fixtures/silero_vad_16k.safetensors");
        let st = Safetensors::from_bytes(BYTES.to_vec())?;
        Self::from_safetensors(&st)
    }

    /// Loads weights from a safetensors file converted from
    /// `silero_vad_16k_op15.onnx` (tensor names preserved).
    pub fn load(path: &str) -> Result<Self> {
        let st = Safetensors::from_file(path)?;
        Self::from_safetensors(&st)
    }

    pub fn from_safetensors(st: &Safetensors) -> Result<Self> {
        let g = |n: &str| st.get_f32(n);
        let basis = g("model.stft.forward_basis_buffer")?;
        let dims = [(129usize, 128usize), (128, 64), (64, 64), (64, 128)];
        let mut enc_w = Vec::new();
        let mut enc_b = Vec::new();
        for i in 0..4 {
            enc_w.push(g(&format!("model.encoder.{i}.reparam_conv.weight"))?);
            enc_b.push(g(&format!("model.encoder.{i}.reparam_conv.bias"))?);
        }
        Ok(SileroVad {
            basis,
            enc_w: [enc_w.remove(0), enc_w.remove(0), enc_w.remove(0), enc_w.remove(0)],
            enc_b: [enc_b.remove(0), enc_b.remove(0), enc_b.remove(0), enc_b.remove(0)],
            enc_in: [dims[0].0, dims[1].0, dims[2].0, dims[3].0],
            enc_out: [dims[0].1, dims[1].1, dims[2].1, dims[3].1],
            lstm_wih: g("model.decoder.rnn.weight_ih")?,
            lstm_whh: g("model.decoder.rnn.weight_hh")?,
            lstm_bih: g("model.decoder.rnn.bias_ih")?,
            lstm_bhh: g("model.decoder.rnn.bias_hh")?,
            head_w: g("model.decoder.decoder.2.weight")?,
            head_b: g("model.decoder.decoder.2.bias")?[0],
        })
    }

    /// Builds the streaming state.
    pub fn stream(&self) -> VadStream {
        VadStream {
            weights: self.clone(),
            context: vec![0.0; CONTEXT_SAMPLES],
            h: vec![0.0; 128],
            c: vec![0.0; 128],
            pending: Vec::new(),
        }
    }

    fn reflect_right(x: &[f32], pad: usize) -> Vec<f32> {
        // The ONNX graph pads 64 reflected samples on the RIGHT of the
        // 576-sample frame (verified against the graph Pad output), not left.
        if x.is_empty() || pad == 0 {
            return x.to_vec();
        }
        let n = x.len();
        let mut out = Vec::with_capacity(pad + n);
        out.extend_from_slice(x);
        if n == 1 {
            out.resize(pad + n, x[0]);
            return out;
        }
        let period = (2 * n - 2) as i64;
        for k in n as i64..n as i64 + pad as i64 {
            let mut i = k.rem_euclid(period);
            if i >= n as i64 {
                i = period - i;
            }
            out.push(x[i as usize]);
        }
        out
    }

    fn frame_probability(&self, frame576: &[f32], h: &mut [f32], c: &mut [f32]) -> f32 {
        debug_assert_eq!(frame576.len(), FRAME_SAMPLES + CONTEXT_SAMPLES);
        let padded = Self::reflect_right(frame576, 64);
        debug_assert_eq!(padded.len(), 640);
        // STFT basis conv: magnitude[b] over [129 freq][4 time].
        let mut mag = vec![0.0f32; 129 * 4];
        for row in 0..258 {
            let wrow = &self.basis[row * 256..(row + 1) * 256];
            let f = if row < 129 { row } else { row - 129 };
            for t in 0..4 {
                let base = t * 128;
                let mut acc = 0.0f32;
                for k in 0..256 {
                    acc += padded[base + k] * wrow[k];
                }
                if row < 129 {
                    mag[f * 4 + t] = acc * acc;
                } else {
                    mag[f * 4 + t] = (mag[f * 4 + t] + acc * acc).sqrt();
                }
            }
        }
        // Encoder convs over time: [129x4] -> [128x4] -> [64x2] -> [64x1] -> [128x1].
        let strides = [1usize, 2, 2, 1];
        let mut cur = mag;
        let mut cur_c = 129usize;
        let mut cur_t = 4usize;
        for li in 0..4 {
            let (cin, cout) = (self.enc_in[li], self.enc_out[li]);
            debug_assert_eq!(cin, cur_c);
            let stride = strides[li];
            let t_out = if stride == 1 { cur_t } else { cur_t.div_ceil(stride) };
            let mut nxt = vec![0.0f32; cout * t_out];
            for oc in 0..cout {
                let bias = self.enc_b[li][oc];
                for t in 0..t_out {
                    let mut acc = bias;
                    for ic in 0..cin {
                        let wbase = (oc * cin + ic) * 3;
                        for k in 0..3i64 {
                            let src = (t * stride) as i64 + k - 1;
                            if src >= 0 && (src as usize) < cur_t {
                                acc += cur[ic * cur_t + src as usize] * self.enc_w[li][wbase + k as usize];
                            }
                        }
                    }
                    nxt[oc * t_out + t] = acc.max(0.0);
                }
            }
            cur = nxt;
            cur_c = cout;
            cur_t = t_out;
        }
        debug_assert_eq!(cur_t, 1);
        let feat = &cur[..128];
        // LSTM step (gate order i, f, g, o).
        let mut gates = vec![0.0f32; 512];
        for g in 0..512 {
            let mut acc = self.lstm_bih[g] + self.lstm_bhh[g];
            for i in 0..128 {
                acc += feat[i] * self.lstm_wih[g * 128 + i] + h[i] * self.lstm_whh[g * 128 + i];
            }
            gates[g] = acc;
        }
        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
        for i in 0..128 {
            let gi = sigmoid(gates[i]);
            let gf = sigmoid(gates[128 + i]);
            let gg = gates[256 + i].tanh();
            let go = sigmoid(gates[384 + i]);
            c[i] = gf * c[i] + gi * gg;
            h[i] = go * c[i].tanh();
        }
        // Head (graph nodes 72-77): ReLU on h, 1x1 conv, sigmoid.
        let mut acc = self.head_b;
        for i in 0..128 {
            acc += h[i].max(0.0) * self.head_w[i];
        }
        sigmoid(acc)
    }
}

/// Streaming VAD state.
#[derive(Clone)]
pub struct VadStream {
    weights: SileroVad,
    context: Vec<f32>,
    h: Vec<f32>,
    c: Vec<f32>,
    pending: Vec<f32>,
}

impl VadStream {
    /// Resets state, context and any buffered samples.
    pub fn reset(&mut self) {
        self.context = vec![0.0; CONTEXT_SAMPLES];
        self.h = vec![0.0; 128];
        self.c = vec![0.0; 128];
        self.pending.clear();
    }

    /// Feeds one 512-sample frame; returns the speech probability.
    pub fn push_frame(&mut self, frame: &[f32]) -> Result<f32> {
        if frame.len() != FRAME_SAMPLES {
            return err(format!("VAD frame must be {FRAME_SAMPLES} samples at 16 kHz, got {}", frame.len()));
        }
        let mut joined = Vec::with_capacity(CONTEXT_SAMPLES + FRAME_SAMPLES);
        joined.extend_from_slice(&self.context);
        joined.extend_from_slice(frame);
        let p = self.weights.frame_probability(&joined, &mut self.h, &mut self.c);
        self.context = joined[joined.len() - CONTEXT_SAMPLES..].to_vec();
        Ok(p)
    }

    /// Feeds arbitrary-length audio; returns one probability per completed
    /// 512-sample frame (leftover samples stay buffered).
    pub fn push_samples(&mut self, samples: &[f32]) -> Vec<f32> {
        self.pending.extend_from_slice(samples);
        let mut out = Vec::new();
        while self.pending.len() >= FRAME_SAMPLES {
            let frame: Vec<f32> = self.pending.drain(..FRAME_SAMPLES).collect();
            out.push(self.push_frame(&frame).unwrap());
        }
        out
    }
}

/// Tunable turn-controller configuration (all times in milliseconds).
#[derive(Clone, Debug, PartialEq)]
pub struct TurnConfig {
    /// Probability at or above which a frame counts as speech.
    pub speech_threshold: f32,
    /// Probability at or below which a frame counts as non-speech while speaking (hysteresis).
    pub end_threshold: f32,
    /// Consecutive speech frames required to start a turn (32 ms each at 16 kHz/512).
    pub min_speech_frames: usize,
    /// Silence tolerated inside a turn before it ends (the end-of-turn wait).
    pub end_silence_ms: u32,
    /// A spoken burst at most this long while the assistant speaks counts as
    /// a backchannel ("mm-hm") and does not interrupt.
    pub backchannel_max_ms: u32,
    /// A spoken burst at least this long while the assistant speaks interrupts.
    pub interrupt_min_ms: u32,
    /// False disables interruption entirely (`interrupt_response: false`).
    pub interrupt_enabled: bool,
}

impl Default for TurnConfig {
    fn default() -> Self {
        TurnConfig {
            speech_threshold: 0.5,
            end_threshold: 0.35,
            min_speech_frames: 3,
            end_silence_ms: 500,
            backchannel_max_ms: 400,
            interrupt_min_ms: 300,
            interrupt_enabled: true,
        }
    }
}

/// Events emitted by [`TurnController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnEvent {
    /// User started speaking (first confirmed speech frame).
    SpeechStarted,
    /// A pause just started (first non-speech frame after speech). This is
    /// the point a guess may start; the turn itself continues.
    PauseStarted,
    /// User paused briefly and resumed; the turn continues.
    ShortPause,
    /// Turn ended: `end_silence_ms` of non-speech elapsed.
    SpeechEnded,
    /// User kept speaking long enough during assistant speech to interrupt.
    Interruption,
}

/// Pure turn-controller state machine over VAD frame probabilities.
/// Feed one probability per 32 ms frame with `push_frame` (or in bulk with
/// `push`); events come back in order.
#[derive(Clone, Debug)]
pub struct TurnController {
    cfg: TurnConfig,
    frame_ms: u32,
    state: TurnState,
    speech_run: usize,
    silence_run: usize,
    assistant_speaking: bool,
    burst_ms: u32,
    in_pause: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TurnState {
    Idle,
    Speaking,
}

impl TurnController {
    pub fn new(cfg: TurnConfig) -> Self {
        TurnController {
            cfg,
            frame_ms: 32,
            state: TurnState::Idle,
            speech_run: 0,
            silence_run: 0,
            assistant_speaking: false,
            burst_ms: 0,
            in_pause: false,
        }
    }

    /// Sets whether the assistant is currently speaking (for barge-in rules).
    pub fn set_assistant_speaking(&mut self, speaking: bool) {
        self.assistant_speaking = speaking;
        if !speaking {
            self.burst_ms = 0;
        }
    }

    /// Updates thresholds and timings in place, keeping the current state
    /// (a session.update mid-turn must not lose the turn).
    pub fn update_config(&mut self, cfg: TurnConfig) {
        self.cfg = cfg;
    }

    pub fn assistant_speaking(&self) -> bool {
        self.assistant_speaking
    }

    /// Feeds one frame probability; returns events for this frame.
    pub fn push_frame(&mut self, prob: f32) -> Vec<TurnEvent> {
        let mut events = Vec::new();
        let is_speech = prob >= self.cfg.speech_threshold;
        match self.state {
            TurnState::Idle => {
                if is_speech {
                    self.speech_run += 1;
                    self.burst_ms += self.frame_ms;
                    if self.assistant_speaking {
                        if self.cfg.interrupt_enabled && self.burst_ms >= self.cfg.interrupt_min_ms && self.burst_ms > self.cfg.backchannel_max_ms {
                            events.push(TurnEvent::Interruption);
                            self.state = TurnState::Speaking;
                            self.silence_run = 0;
                        }
                        // Backchannels (short bursts) produce no event here.
                    } else if self.speech_run >= self.cfg.min_speech_frames {
                        events.push(TurnEvent::SpeechStarted);
                        self.state = TurnState::Speaking;
                        self.silence_run = 0;
                        self.in_pause = false;
                    }
                } else {
                    self.speech_run = 0;
                    self.burst_ms = 0;
                }
            }
            TurnState::Speaking => {
                if prob <= self.cfg.end_threshold {
                    self.silence_run += 1;
                    if self.silence_run == 1 {
                        self.in_pause = true;
                        events.push(TurnEvent::PauseStarted);
                    }
                    if self.silence_run as u32 * self.frame_ms >= self.cfg.end_silence_ms {
                        events.push(TurnEvent::SpeechEnded);
                        self.state = TurnState::Idle;
                        self.speech_run = 0;
                        self.silence_run = 0;
                        self.in_pause = false;
                    }
                } else if is_speech {
                    if self.in_pause {
                        events.push(TurnEvent::ShortPause);
                        self.in_pause = false;
                    }
                    self.silence_run = 0;
                }
                // Hysteresis band (end < p < speech): hold state, no events.
            }
        }
        events
    }

    /// Feeds a batch of frame probabilities; returns all events in order.
    pub fn push(&mut self, probs: &[f32]) -> Vec<TurnEvent> {
        let mut out = Vec::new();
        for &p in probs {
            out.extend(self.push_frame(p));
        }
        out
    }

    /// Whether the controller currently believes the user is speaking.
    pub fn is_speaking(&self) -> bool {
        self.state == TurnState::Speaking
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn weights() -> SileroVad {
        SileroVad::bundled().unwrap()
    }

    #[test]
    fn matches_onnxruntime_frame_by_frame() {
        let fx = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let raw = std::fs::read(fx.join("silero_speech_in.bin")).unwrap();
        let audio: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let expect_raw = std::fs::read(fx.join("silero_speech.bin")).unwrap();
        let expect: Vec<f32> = expect_raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let w = weights();
        let mut s = w.stream();
        let probs = s.push_samples(&audio);
        assert_eq!(probs.len(), expect.len(), "frame count");
        let d = probs.iter().zip(&expect).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(d <= 1e-3, "silero vs onnxruntime max diff {d} > 1e-3");
    }

    #[test]
    fn silence_and_tone_are_not_speech() {
        let w = weights();
        let mut s = w.stream();
        let probs = s.push_samples(&vec![0.0; 16_000 * 2]);
        assert!(probs.iter().all(|&p| p < 0.5), "silence probs {:?}", &probs[..5]);
        let mut s2 = w.stream();
        let tone: Vec<f32> = (0..16_000).map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin()).collect();
        let tp = s2.push_samples(&tone);
        let mean = tp.iter().sum::<f32>() / tp.len() as f32;
        assert!(mean < 0.2, "tone mean too high: {mean}");
    }

    #[test]
    fn turn_controller_events() {
        let mut tc = TurnController::new(TurnConfig::default());
        let mut probs = vec![0.1f32; 5];
        probs.extend([0.9; 10]);
        probs.extend([0.1; 3]); // short pause (96 ms < 500)
        probs.extend([0.9; 5]);
        probs.extend([0.1; 20]); // 640 ms silence -> ended
        let ev = tc.push(&probs);
        assert_eq!(ev, vec![TurnEvent::SpeechStarted, TurnEvent::PauseStarted, TurnEvent::ShortPause, TurnEvent::PauseStarted, TurnEvent::SpeechEnded], "{ev:?}");
        // Backchannel during assistant speech: short burst, no interruption.
        let mut tc2 = TurnController::new(TurnConfig::default());
        tc2.set_assistant_speaking(true);
        let ev2 = tc2.push(&[0.9f32; 6]); // 192 ms < interrupt_min 300: nothing
        assert!(ev2.is_empty(), "backchannel must not interrupt: {ev2:?}");
        let ev3 = tc2.push(&[0.9f32; 6]); // cumulative burst 384 ms: >= interrupt_min but <= backchannel_max, held
        assert!(ev3.is_empty(), "still under backchannel bound: {ev3:?}");
        let ev4 = tc2.push(&[0.9f32; 4]); // 512 ms > 400 -> interrupt
        assert_eq!(ev4, vec![TurnEvent::Interruption], "{ev4:?}");
    }

    #[test]
    fn deterministic_fresh_streams() {
        let w = weights();
        let mut a = w.stream();
        let mut b = w.stream();
        let sig: Vec<f32> = (0..5120).map(|i| (i as f32 * 0.01).sin() * 0.3).collect();
        assert_eq!(a.push_samples(&sig), b.push_samples(&sig));
    }
}
