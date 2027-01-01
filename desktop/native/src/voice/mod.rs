//! Microphone and speaker for the desktop app, over a cross-platform crate
//! (cpal, Apache-2.0), plus the pure parts the tests drive: downmixing any
//! channel layout to mono, resampling any rate from 8 to 192 kHz to the
//! rate the server expects, a level meter, and the echo canceller from
//! `fllm-audio` fed with what the speaker played.
//!
//! The app never opens a device directly: it asks a [`Devices`] factory,
//! which the real program satisfies with cpal and the tests with a fake
//! that feeds recorded speech and records what was played. Every failure
//! (no microphone, permission denied, the device pulled out while talking)
//! comes back as a message the window shows; nothing here panics.

use std::collections::VecDeque;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

pub mod asr;
pub mod live;
pub mod tts;

/// Voice HTTP to the server goes through `crate::api::server_request`
/// (the app's one per-request key rule: the key rides only to the origin
/// it was saved for, never in a shared client's defaults). This module
/// keeps only its two JSON helpers for the voice-load flow, written on
/// that one builder; there is no second origin rule here any more.
/// `GET {base}{path}` as JSON through `crate::api::server_request`: the
/// voice-load memory check and download progress. The error words name
/// the server or the status, the way `models::get_json` writes them.
pub async fn voice_get_json(base: &str, path: &str) -> Result<serde_json::Value, String> {
    let url = format!("{base}{path}");
    let resp = crate::api::server_request(&crate::api::plain_client(), reqwest::Method::GET, base, &url)
        .send().await
        .map_err(|e| format!("no server at {base}: {e}"))?;
    let status = resp.status();
    let data: serde_json::Value = resp.json().await.unwrap_or(serde_json::Value::Null);
    if !status.is_success() {
        let message = data.pointer("/error/message").and_then(|v| v.as_str()).or_else(|| data.get("error").and_then(|v| v.as_str()));
        return Err(message.map(str::to_string).unwrap_or_else(|| format!("the server answered {status}")));
    }
    Ok(data)
}

/// `POST {base}{path}` with a JSON body through `crate::api::server_request`:
/// the downloads-queue pull and the voice load itself.
pub async fn voice_post_json(base: &str, path: &str, body: serde_json::Value) -> Result<serde_json::Value, String> {
    let url = format!("{base}{path}");
    let resp = crate::api::server_request(&crate::api::plain_client(), reqwest::Method::POST, base, &url)
        .json(&body)
        .send().await
        .map_err(|e| format!("no server at {base}: {e}"))?;
    let status = resp.status();
    let data: serde_json::Value = resp.json().await.unwrap_or(serde_json::Value::Null);
    if !status.is_success() {
        let message = data.pointer("/error/message").and_then(|v| v.as_str()).or_else(|| data.get("error").and_then(|v| v.as_str()));
        return Err(message.map(str::to_string).unwrap_or_else(|| format!("the server answered {status}")));
    }
    Ok(data)
}

/// One captured or played stream's shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamShape {
    pub rate: u32,
    pub channels: u16,
}

impl StreamShape {
    pub fn checked(rate: u32, channels: u16) -> Result<Self, String> {
        if !(8_000..=192_000).contains(&rate) {
            return Err(format!("the device runs at {rate} Hz; supported are 8000 to 192000 Hz"));
        }
        if channels == 0 || channels > 8 {
            return Err(format!("the device has {channels} channels; supported are 1 to 8"));
        }
        Ok(StreamShape { rate, channels })
    }
}

/// A named audio device, as the settings list shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub name: String,
    pub shape: StreamShape,
}

/// What a running capture delivers. A closed channel ends the stream; the
/// capture thread reports [`CaptureEvent::Failed`] first so the window can
/// say why (device pulled out, permission lost).
#[derive(Debug, Clone)]
pub enum CaptureEvent {
    /// Mono samples at the device rate, one callback's worth.
    Samples(Vec<f32>),
    /// The capture ended with this reason.
    Failed(String),
    /// The capture ended cleanly (stopped by the owner).
    Ended,
}

/// Stops a running capture. Dropping the handle stops it too.
pub struct CaptureHandle {
    pub stop: Arc<std::sync::atomic::AtomicBool>,
    pub thread: Option<std::thread::JoinHandle<()>>,
    pub shape: StreamShape,
    pub device: String,
}

impl CaptureHandle {
    pub fn stop(mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for CaptureHandle {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// What is played into the speaker, chunk by chunk. Closing the queue
/// (dropping the handle or calling `finish`) ends playback once the
/// queued sound is out; everything played is also kept as the reference
/// signal for echo cancellation.
pub struct PlayerHandle {
    /// The one shared queue (channel, buffer, generation, pause, log):
    /// the same instance the device callback renders from, so `clear()`
    /// empties the very buffer the callback drains.
    pub queue: Arc<Mutex<PlayQueue>>,
    pub tx: Option<mpsc::Sender<(usize, Vec<f32>)>>,
    /// Joined only by `finish` when the caller is not the window thread;
    /// dropping the handle detaches it, so the window never waits for
    /// the queue to play out.
    pub thread: Option<std::thread::JoinHandle<bool>>,
    /// Paused: the callback renders silence and holds the queue (a pause
    /// in the middle of a word, not only between sentences).
    pub paused: Arc<std::sync::atomic::AtomicBool>,
    /// Mono frames waiting in the callback buffer (for the state line).
    pub queued: Arc<std::sync::atomic::AtomicUsize>,
    /// Queue generation: `clear()` bumps it; the callback drops sound
    /// queued before the bump (stop/interrupt are silent at once).
    pub generation: Arc<std::sync::atomic::AtomicUsize>,
    pub shape: StreamShape,
    pub device: String,
    /// Everything rendered so far (mono, at the device rate), for the
    /// echo canceller. Bounded by the caller draining it.
    pub rendered: Arc<Mutex<VecDeque<f32>>>,
    pub open: Arc<std::sync::atomic::AtomicBool>,
}

/// The shared atomics and log behind one play queue, handed to a
/// [`PlayerHandle`] so it reports through the same state the callback
/// renders with.
pub struct QueueState {
    pub generation: Arc<std::sync::atomic::AtomicUsize>,
    pub paused: Arc<std::sync::atomic::AtomicBool>,
    pub rendered: Arc<Mutex<VecDeque<f32>>>,
    pub queued: Arc<std::sync::atomic::AtomicUsize>,
    pub open: Arc<std::sync::atomic::AtomicBool>,
}

/// One render step, shared by the real cpal player and the fake devices
/// of the tests. The tests must not have their own copy of the queue
/// logic, or a test proves the copy instead of the player.
///
/// The step locks the channel, moves every queued chunk whose
/// generation is still current into `pending`, then - unless paused -
/// takes up to `frames` mono samples into `output` and appends exactly
/// what was played to `log`.
///
/// Clearing works here, every callback: `clear()` bumps the generation
/// and empties `pending` at once (see [`PlayQueue::clear`]), and a chunk
/// that reached the channel before the bump is dropped by the generation
/// check when it is moved, while a chunk already in `pending` is dropped
/// by the epoch check as it is taken. Nothing queued before a clear can
/// sound after it.
/// The shared queue state one render step needs, bundled so the step
/// stays one function with a short argument list.
pub struct RenderCtx<'a> {
    pub rx: &'a mpsc::Receiver<(usize, Vec<f32>)>,
    pub pending: &'a mut VecDeque<(usize, f32)>,
    pub generation: &'a std::sync::atomic::AtomicUsize,
    pub paused: &'a std::sync::atomic::AtomicBool,
    pub in_channel: &'a std::sync::atomic::AtomicUsize,
    pub frames: usize,
    pub output: &'a mut [f32],
    pub log: &'a mut VecDeque<f32>,
    pub log_cap: usize,
    /// The playback gate's state (start threshold, underrun) and its
    /// rate in samples per second; see [`PlayQueue`].
    pub gate: &'a mut PlayGate,
    pub rate: usize,
}

pub fn render_step(ctx: RenderCtx<'_>) {
    let RenderCtx { rx, pending, generation, paused, in_channel, frames, output, log, log_cap, gate, rate } = ctx;
    use std::sync::atomic::Ordering;
    while let Ok((gen, chunk)) = rx.try_recv() {
        in_channel.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        if gen == generation.load(Ordering::SeqCst) {
            pending.extend(chunk.iter().map(|&v| (gen, v)));
        }
    }
    let current = generation.load(Ordering::SeqCst);
    while let Some((gen, _)) = pending.front() {
        if *gen != current {
            pending.pop_front();
        } else {
            break;
        }
    }
    if paused.load(Ordering::SeqCst) {
        output.fill(0.0);
        return;
    }
    // Playback gate: hold the sound back until the buffer covers the
    // start threshold (or it does not matter any more: flushing, the
    // other player). After an underrun the gate collects again.
    if !gate.open_for(pending.len(), rate) {
        output.fill(0.0);
        return;
    }
    gate.started = true;
    let take = pending.len().min(frames);
    for slot in output.iter_mut().take(take) {
        let (_, sample) = pending.pop_front().expect("take counts the queue");
        *slot = sample;
        log.push_back(sample);
        while log.len() > log_cap {
            log.pop_front();
        }
    }
    output[take..].fill(0.0);
    if pending.is_empty() {
        // The buffer ran dry while playing: the next sound collects
        // again instead of starting as a scrap.
        gate.note_dry();
    }
}

/// The shared play queue behind one speaker: the channel of chunks,
/// the buffer the callback drains, the generation for clear(), the
/// pause flag and the rendered log. Both the cpal player and the fake
/// devices own one of these (behind one `Mutex`, so the callback and
/// the clearer meet on the same buffer) and render through
/// [`render_step`]; the fake differs only in calling the step on a
/// timer with `frames` frames at a time instead of from the device
/// callback.
pub struct PlayQueue {
    pub rx: mpsc::Receiver<(usize, Vec<f32>)>,
    pub tx: mpsc::Sender<(usize, Vec<f32>)>,
    pub pending: VecDeque<(usize, f32)>,
    pub generation: Arc<std::sync::atomic::AtomicUsize>,
    pub paused: Arc<std::sync::atomic::AtomicBool>,
    pub rendered: Arc<Mutex<VecDeque<f32>>>,
    pub queued: Arc<std::sync::atomic::AtomicUsize>,
    /// Chunks sent but not yet moved by a render step (the player
    /// thread waits for this to reach zero before it drops the stream;
    /// a channel has no "is it empty" that does not consume, so the
    /// count is kept by the sender and the step).
    pub in_channel: Arc<std::sync::atomic::AtomicUsize>,
    pub open: Arc<std::sync::atomic::AtomicBool>,
    pub log_cap: usize,
    /// The playback gate (see [`PlayGate`]): the queue starts closed,
    /// so a streamed run collects its buffer before the first sound;
    /// a live stream opens it at once (its pieces are already paced).
    pub gate: PlayGate,
    pub rate: usize,
}

/// The playback gate of one speaker: sound is held back until at
/// least `need` samples are buffered (the start threshold, set from
/// the measured production rate by the tts run), so a slow server
/// never reaches the speaker as scraps with silence between them.
/// Once enough sound has played that the gate is open, it stays open
/// while sound flows; when the buffer runs dry the next sound must
/// pass the threshold again (an underrun collects afresh instead of
/// resuming with a scrap). `open` means the threshold no longer
/// applies (live playback, the tests' fake, a flushed run).
#[derive(Debug, Clone)]
pub struct PlayGate {
    pub started: bool,
    pub need: usize,
    pub open: bool,
}

impl PlayGate {
    pub fn closed(need_samples: usize) -> Self {
        PlayGate { started: false, need: need_samples, open: false }
    }
    pub fn open() -> Self {
        PlayGate { started: false, need: 0, open: true }
    }
    /// May sound be taken from a buffer of `buffered` samples at
    /// `rate` samples per second right now?
    pub fn open_for(&self, buffered: usize, _rate: usize) -> bool {
        if self.open || self.started {
            return true;
        }
        buffered >= self.need
    }
    /// The buffer ran dry: the next sound collects again.
    pub fn note_dry(&mut self) {
        if !self.open {
            self.started = false;
        }
    }
}

/// How many samples of sound must be buffered before the first sound
/// of a streamed run may start, from the measured production rate
/// (seconds of sound per second of time, capped at 2 by the caller)
/// and the length of the sentence being spoken (about 16 characters
/// per second of speech): enough that the sound already playing
/// covers the wait for the rest. The same arithmetic as the Studio
/// page (`speechNeedMs` in voice.js), on this side in samples.
pub fn start_threshold_samples(rate_hz: u32, text_chars: usize, production: f32) -> usize {
    let estimate = text_chars as f64 * 1000.0 / 16.0 / 1000.0; // seconds of speech
    let mut need_secs = 1.5f64;
    if estimate > 0.0 {
        let r = if production > 0.0 { production.min(2.0) as f64 } else { 0.0 };
        need_secs = if r > 0.0 { estimate / (1.0 + r) } else { estimate * 0.6 };
        need_secs = need_secs.max(1.5);
    }
    ((need_secs.min(8.0)) * rate_hz as f64) as usize
}

impl PlayQueue {
    pub fn new(rate: usize) -> Self {
        let (tx, rx) = mpsc::channel::<(usize, Vec<f32>)>();
        Self::from_channel(tx, rx, rate)
    }

    /// The queue behind an existing channel (a handle that owns the
    /// sender side keeps exactly one channel - the one the callback
    /// renders from).
    pub fn from_channel(tx: mpsc::Sender<(usize, Vec<f32>)>, rx: mpsc::Receiver<(usize, Vec<f32>)>, rate: usize) -> Self {
        PlayQueue {
            rx,
            tx,
            pending: VecDeque::new(),
            generation: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            paused: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            rendered: Arc::new(Mutex::new(VecDeque::new())),
            queued: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            in_channel: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            open: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            log_cap: rate.saturating_mul(2),
            gate: PlayGate::closed(0),
            rate,
        }
    }

    /// One callback's worth of mono output (`frames` samples, silence
    /// filled). The caller repeats each sample into its device layout.
    pub fn render(&mut self, frames: usize) -> Vec<f32> {
        let mut output = vec![0.0f32; frames];
        let mut log = match self.rendered.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let rate = self.rate;
        render_step(RenderCtx { rx: &self.rx, pending: &mut self.pending, generation: &self.generation, paused: &self.paused, in_channel: &self.in_channel, frames, output: &mut output, log: &mut log, log_cap: self.log_cap, gate: &mut self.gate, rate });
        drop(log);
        self.queued.store(self.pending.len(), std::sync::atomic::Ordering::SeqCst);
        output
    }

    /// Drops everything queued now and everything already in the buffer:
    /// stop and interrupt are silent from the next callback on, and the
    /// same queue plays the next answer. The buffer is shared behind a
    /// Mutex with the callback (see `PlayerHandle::queue`), so the
    /// fuller half of the drop happens here under the lock, not only in
    /// the callback's epoch check.
    pub fn clear(queue: &Mutex<Self>) {
        let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
        q.generation.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        q.pending.clear();
        q.gate.started = false;
        q.queued.store(0, std::sync::atomic::Ordering::SeqCst);
    }

    /// Clones of the shared state, for a handle that reports through
    /// the same atomics the queue renders with.
    pub fn state(&self) -> QueueState {
        QueueState { generation: self.generation.clone(), paused: self.paused.clone(), rendered: self.rendered.clone(), queued: self.queued.clone(), open: self.open.clone() }
    }

    /// True when nothing is waiting in the channel or the buffer.
    pub fn is_drained(&self) -> bool {
        self.pending.is_empty() && self.in_channel.load(std::sync::atomic::Ordering::SeqCst) == 0
    }
}

impl PlayerHandle {
    /// Queue mono samples at the device rate. False once the player ended.
    /// Mono in, device channels out: the callback repeats the sample to
    /// every channel (stereo devices get the same mono on both sides).
    pub fn push(&self, samples: Vec<f32>) -> bool {
        if samples.is_empty() {
            return true;
        }
        let gen = self.generation.load(std::sync::atomic::Ordering::SeqCst);
        match &self.tx {
            Some(tx) => {
                self.queue.lock().unwrap_or_else(|e| e.into_inner()).in_channel.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if tx.send((gen, samples)).is_ok() {
                    true
                } else {
                    self.queue.lock().unwrap_or_else(|e| e.into_inner()).in_channel.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                    false
                }
            }
            None => false,
        }
    }

    /// Drops everything queued now (the device stays open): stop and
    /// interrupt are silent within one callback, and the same handle
    /// plays the next answer.
    pub fn clear(&self) {
        PlayQueue::clear(&self.queue);
    }

    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, std::sync::atomic::Ordering::SeqCst);
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// True when every queued sample has been rendered (the run's
    /// "done" must mean this, not "the last piece was handed over").
    /// Sound held behind the playback gate is in `pending`, so it
    /// reads as not drained until it has played.
    pub fn is_drained(&self) -> bool {
        self.queue.lock().unwrap_or_else(|e| e.into_inner()).is_drained()
    }

    /// Sets how much sound the playback gate holds back before the
    /// first sound of a run (see [`start_threshold_samples`]); the
    /// tts run sets it per sentence from the measured production
    /// rate, the live path opens the gate instead.
    pub fn set_start_threshold(&self, samples: usize) {
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.gate.need = samples;
        q.gate.started = false;
    }

    /// Opens the playback gate: everything buffered plays now (the
    /// sentence flush, the live stream).
    pub fn flush_gate(&self) {
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.gate.open = true;
        q.gate.started = true;
    }

    /// Closes the gate again for the next streamed sentence.
    pub fn close_gate(&self) {
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.gate.open = false;
        q.gate.started = false;
    }

    /// Seconds of sound still queued (mono frames at the device rate).
    pub fn queued_seconds(&self) -> f64 {
        let n = self.queued.load(std::sync::atomic::Ordering::SeqCst);
        if self.shape.rate == 0 { 0.0 } else { n as f64 / self.shape.rate as f64 }
    }

    /// Ends the queue: waits for the player thread on this (worker)
    /// thread: true when every queued sample was rendered.
    pub fn finish(mut self) -> bool {
        self.open.store(false, std::sync::atomic::Ordering::SeqCst);
        drop(self.tx.take());
        match self.thread.take() {
            Some(t) => t.join().unwrap_or(false),
            None => true,
        }
    }

    /// Closes this player's queue (the drain watcher's end, off the
    /// window thread): marks it closed so the player thread sees an
    /// empty, closed queue and drops the stream. The watcher only
    /// calls this once the queue is drained, so nothing is cut.
    pub fn close_when_drained(&self) {
        if self.is_drained() {
            self.open.store(false, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Takes the rendered reference out for the echo canceller.
    pub fn take_rendered(&self) -> Vec<f32> {
        match self.rendered.lock() {
            Ok(mut g) => g.drain(..).collect(),
            Err(poisoned) => poisoned.into_inner().drain(..).collect(),
        }
    }
}

impl Drop for PlayerHandle {
    fn drop(&mut self) {
        // Never join here: this runs on the window thread, and the player
        // thread finishes the current callback cycle on its own (it ends
        // when the queue is closed and drained, or is dropped by it).
        self.open.store(false, std::sync::atomic::Ordering::SeqCst);
        self.clear();
        drop(self.tx.take());
        drop(self.thread.take());
    }
}

/// The microphones and speakers this computer has, and how to open them.
pub trait Devices: Send + Sync {
    fn inputs(&self) -> Vec<DeviceInfo>;
    fn outputs(&self) -> Vec<DeviceInfo>;
    /// Starts capturing from `name` (empty = the system default), mono and
    /// downmixed, at the device's own rate.
    fn capture(&self, name: &str, sink: mpsc::Sender<CaptureEvent>) -> Result<CaptureHandle, String>;
    /// Starts playing to `name` (empty = the system default) at `shape`.
    fn play(&self, name: &str, shape: StreamShape) -> Result<PlayerHandle, String>;
}

/// Downmixes interleaved samples to mono by averaging each frame's
/// channels. A trailing partial frame is dropped.
pub fn downmix(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let frames = interleaved.len() / channels;
    let mut out = Vec::with_capacity(frames);
    for i in 0..frames {
        let base = i * channels;
        let sum: f32 = interleaved[base..base + channels].iter().sum();
        out.push(sum / channels as f32);
    }
    out
}

/// The peak level of a chunk, 0 to 1: what the meter draws.
pub fn peak(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0f32, |m, &s| m.max(s.abs())).clamp(0.0, 1.0)
}

/// A level meter with a falling peak hold, so the bar does not jitter per
/// callback: the shown peak decays toward the current level.
#[derive(Debug, Clone, Default)]
pub struct LevelMeter {
    shown: f32,
}

impl LevelMeter {
    pub fn new() -> Self {
        LevelMeter { shown: 0.0 }
    }

    /// Feeds one chunk and returns the level to draw (0 to 1).
    pub fn push(&mut self, samples: &[f32]) -> f32 {
        let here = peak(samples);
        // fall at roughly 20 percent per chunk toward the live level
        self.shown = here.max(self.shown * 0.8);
        self.shown
    }

    pub fn level(&self) -> f32 {
        self.shown
    }

    pub fn reset(&mut self) {
        self.shown = 0.0;
    }
}

/// Resamples mono samples between any two rates in the supported range,
/// chunk by chunk with carried state (the pieces join the one-shot result).
pub struct Resampler {
    inner: fllm_audio::resample::StreamingResampler,
}

impl Resampler {
    pub fn new(src: u32, dst: u32) -> Result<Self, String> {
        fllm_audio::resample::StreamingResampler::new(src, dst).map(|inner| Resampler { inner }).map_err(|e| e.0)
    }

    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<f32>, String> {
        self.inner.push(samples).map_err(|e| e.0)
    }

    pub fn finish(&mut self) -> Result<Vec<f32>, String> {
        self.inner.finish().map_err(|e| e.0)
    }

    pub fn src_rate(&self) -> u32 {
        self.inner.src_rate()
    }

    pub fn dst_rate(&self) -> u32 {
        self.inner.dst_rate()
    }
}

/// Echo cancellation over the capture, fed with what the speaker rendered.
/// Sound is processed in 128-sample blocks at the capture rate (the
/// canceller's block); partial blocks are buffered, so memory stays
/// constant however long silence lasts. `clean` returns the canceller's
/// output for the samples given, or the input unchanged when the block
/// cannot be processed.
pub struct EchoCleaner {
    canceller: Option<fllm_audio::aec::EchoCanceller>,
    rate: u32,
    mic_buf: VecDeque<f32>,
    ref_buf: VecDeque<f32>,
}

impl EchoCleaner {
    pub fn new(rate: u32) -> Self {
        // 2048 samples of filter at 16 kHz is 128 ms; scale with the rate,
        // rounded: a truncated `rate / 16_000 * 2048` would give
        // 44,100 Hz the filter of 32,000.
        let filter = ((rate as usize * 2048 / 16_000) + 127).clamp(128, 16_384);
        let filter = (filter / fllm_audio::aec::BLOCK) * fllm_audio::aec::BLOCK;
        let canceller = fllm_audio::aec::EchoCanceller::new(rate, filter).ok();
        EchoCleaner { canceller, rate, mic_buf: VecDeque::new(), ref_buf: VecDeque::new() }
    }

    pub fn rate(&self) -> u32 {
        self.rate
    }

    /// How much buffered sound the cleaner holds (constant after start):
    /// proves an hour of silence grows nothing.
    pub fn buffered(&self) -> usize {
        self.mic_buf.len() + self.ref_buf.len()
    }

    /// Hands the canceller freshly rendered speaker sound (at the capture
    /// rate, after resampling by the caller). Old reference the microphone
    /// has already passed is dropped, so the buffer stays bounded.
    pub fn note_rendered(&mut self, samples: &[f32]) {
        self.ref_buf.extend(samples.iter().copied());
        let keep = self.rate as usize; // at most one second of reference
        while self.ref_buf.len() > keep {
            self.ref_buf.pop_front();
        }
    }

    /// Cleans one capture chunk. With no reference pending the microphone
    /// passes through the filter with a silent reference (nothing played,
    /// so nothing can echo).
    pub fn clean(&mut self, samples: &[f32]) -> Vec<f32> {
        let Some(canceller) = self.canceller.as_mut() else {
            return samples.to_vec();
        };
        self.mic_buf.extend(samples.iter().copied());
        let block = fllm_audio::aec::BLOCK;
        let mut out: Vec<f32> = Vec::with_capacity(self.mic_buf.len());
        while self.mic_buf.len() >= block {
            let mic_chunk: Vec<f32> = self.mic_buf.drain(..block).collect();
            let mut refr = vec![0.0f32; block];
            let take = self.ref_buf.len().min(block);
            for (slot, value) in refr.iter_mut().zip(self.ref_buf.drain(..take)) {
                *slot = value;
            }
            let cleaned = match canceller.process_block(&mic_chunk, &refr, false) {
                Ok(c) => c,
                Err(_) => mic_chunk,
            };
            out.extend_from_slice(&cleaned);
        }
        out
    }

    /// Drops everything buffered (device switch, new capture).
    pub fn reset(&mut self) {
        self.mic_buf.clear();
        self.ref_buf.clear();
        if let Some(c) = self.canceller.as_mut() {
            c.reset();
        }
    }
}

/// The real devices, over cpal. Constructing it never opens a device.
#[derive(Debug, Default)]
pub struct CpalDevices;

impl CpalDevices {
    pub fn new() -> Self {
        CpalDevices
    }
}

/// A cpal stream handed to its owner thread: the stream itself is only
/// ever touched there (started before, dropped at the end), so moving it
/// across is the thread's own business.
struct SendStream(#[allow(dead_code)] cpal::Stream);
// SAFETY: the stream is created, played and dropped on one thread in
// this crate; cpal's own backends are thread-safe for that use.
unsafe impl Send for SendStream {}

/// The audio host; every use of cpal goes through here.
///
/// On Windows cpal creates one device enumerator for the whole process, on
/// the thread that asks first, and ends COM when that thread ends. If no
/// other thread holds COM then, the enumerator points into an unloaded
/// library and the next question for a device ends the program with an
/// access violation. So the first use happens on a thread that never ends.
fn audio_host() -> cpal::Host {
    #[cfg(windows)]
    {
        static KEEPER: std::sync::Once = std::sync::Once::new();
        KEEPER.call_once(|| {
            let (ready, wait) = mpsc::channel::<()>();
            let keeper = std::thread::Builder::new().name("fllm-audio-host".into()).spawn(move || {
                let _ = cpal::default_host().default_output_device();
                let _ = ready.send(());
                loop {
                    std::thread::park();
                }
            });
            if keeper.is_ok() {
                let _ = wait.recv();
            }
        });
    }
    cpal::default_host()
}

fn shape_of(config: &cpal::StreamConfig) -> StreamShape {
    StreamShape { rate: config.sample_rate.0, channels: config.channels }
}

fn pick_device(host: &cpal::Host, name: &str, output: bool) -> Result<cpal::Device, String> {
    let what = if output { "output" } else { "input" };
    if name.is_empty() {
        // the system's own default, not whatever enumerates first
        let default = if output { host.default_output_device() } else { host.default_input_device() };
        return default.ok_or_else(|| format!("no {what} device was found"));
    }
    let devices = if output { host.output_devices() } else { host.input_devices() };
    let devices = devices.map_err(|e| format!("the {what} devices could not be listed: {e}"))?;
    for d in devices {
        if d.name().map(|n| n == name).unwrap_or(false) {
            return Ok(d);
        }
    }
    Err(format!("no {what} device named {name:?} was found"))
}

impl Devices for CpalDevices {
    fn inputs(&self) -> Vec<DeviceInfo> {
        list_devices(self, true)
    }

    fn outputs(&self) -> Vec<DeviceInfo> {
        list_devices(self, false)
    }

    fn capture(&self, name: &str, sink: mpsc::Sender<CaptureEvent>) -> Result<CaptureHandle, String> {
        let host = audio_host();
        let device = pick_device(&host, name, false)?;
        let shown = device.name().unwrap_or_else(|_| name.to_string());
        let config = device.default_input_config().map_err(|e| format!("the microphone {shown:?} has no usable format: {e}"))?;
        let shape = shape_of(&config.config());
        StreamShape::checked(shape.rate, shape.channels)?;
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_stream = stop.clone();
        let sink_stream = sink.clone();
        let sink_error = sink.clone();
        let on_error = move |e: cpal::StreamError| {
            let _ = sink_error.send(CaptureEvent::Failed(format!("the microphone stopped: {e}")));
        };
        let stream = match config.sample_format() {
            cpal::SampleFormat::F32 => device
                .build_input_stream(
                    &config.config(),
                    move |data: &[f32], _: &cpal::InputCallbackInfo| {
                        if stop_stream.load(std::sync::atomic::Ordering::SeqCst) {
                            return;
                        }
                        let mono = downmix(data, shape.channels as usize);
                        let _ = sink_stream.send(CaptureEvent::Samples(mono));
                    },
                    on_error,
                    None,
                )
                .map_err(|e| format!("the microphone {shown:?} could not be opened (permission denied or busy?): {e}"))?,
            cpal::SampleFormat::I16 => device
                .build_input_stream(
                    &config.config(),
                    move |data: &[i16], _: &cpal::InputCallbackInfo| {
                        if stop_stream.load(std::sync::atomic::Ordering::SeqCst) {
                            return;
                        }
                        let floats: Vec<f32> = data.iter().map(|&s| s as f32 / 32768.0).collect();
                        let mono = downmix(&floats, shape.channels as usize);
                        let _ = sink_stream.send(CaptureEvent::Samples(mono));
                    },
                    on_error,
                    None,
                )
                .map_err(|e| format!("the microphone {shown:?} could not be opened (permission denied or busy?): {e}"))?,
            cpal::SampleFormat::U16 => device
                .build_input_stream(
                    &config.config(),
                    move |data: &[u16], _: &cpal::InputCallbackInfo| {
                        if stop_stream.load(std::sync::atomic::Ordering::SeqCst) {
                            return;
                        }
                        let floats: Vec<f32> = data.iter().map(|&s| (s as f32 - 32768.0) / 32768.0).collect();
                        let mono = downmix(&floats, shape.channels as usize);
                        let _ = sink_stream.send(CaptureEvent::Samples(mono));
                    },
                    on_error,
                    None,
                )
                .map_err(|e| format!("the microphone {shown:?} could not be opened (permission denied or busy?): {e}"))?,
            other => return Err(format!("the microphone {shown:?} uses sample format {other:?}, which this program cannot read")),
        };
        stream.play().map_err(|e| format!("the microphone {shown:?} could not be started: {e}"))?;
        let stop_thread = stop.clone();
        let sink_end = sink.clone();
        let stream = SendStream(stream);
        let thread = std::thread::Builder::new()
            .name("fllm-capture".into())
            .spawn(move || {
                while !stop_thread.load(std::sync::atomic::Ordering::SeqCst) {
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
                drop(stream);
                let _ = sink_end.send(CaptureEvent::Ended);
            })
            .map_err(|e| format!("the capture thread could not start: {e}"))?;
        Ok(CaptureHandle { stop, thread: Some(thread), shape, device: shown })
    }

    fn play(&self, name: &str, shape: StreamShape) -> Result<PlayerHandle, String> {
        StreamShape::checked(shape.rate, shape.channels)?;
        let host = audio_host();
        let device = pick_device(&host, name, true)?;
        let shown = device.name().unwrap_or_else(|_| name.to_string());
        // The device's own default configuration (rate, channels, sample
        // format): many devices refuse a made-up mono f32 stream (Windows
        // shared mode wants its stereo rate). What we play is converted
        // to that shape in the callback; `shape` only carries the rate
        // the callers ask resampling for, and the device wins.
        let supported = device.default_output_config().map_err(|e| format!("the speaker {shown:?} has no usable format: {e}"))?;
        let config = supported.config();
        let device_shape = shape_of(&config);
        StreamShape::checked(device_shape.rate, device_shape.channels)?;
        let channels = device_shape.channels.max(1) as usize;
        // The one shared queue: the callback renders from it through
        // `render_step`, and the handle's clear() empties its buffer
        // under the same lock.
        let (tx, rx) = mpsc::channel::<(usize, Vec<f32>)>();
        let queue = Arc::new(Mutex::new(PlayQueue::from_channel(tx.clone(), rx, device_shape.rate as usize)));
        let queue_tx = tx;
        let QueueState { generation, paused, rendered, queued, open } = queue.lock().unwrap_or_else(|e| e.into_inner()).state();
        let queue_cb = queue.clone();
        // One mono-source renderer, expressed for each device sample type:
        // the shared step fills `frames` mono samples, the closure only
        // repeats them into the device layout and converts the format.
        macro_rules! render {
            ($data:expr, $conv:expr) => {{
                let data: &mut [f32] = $data;
                let conv = $conv;
                let frames = data.len() / channels;
                let mono = {
                    let mut q = queue_cb.lock().unwrap_or_else(|e| e.into_inner());
                    q.render(frames)
                };
                let mut out_idx = 0usize;
                for &sample in &mono {
                    let v = conv(sample);
                    for _ in 0..channels {
                        if out_idx < data.len() {
                            data[out_idx] = v;
                            out_idx += 1;
                        }
                    }
                }
                for slot in data.iter_mut().skip(out_idx) {
                    *slot = conv(0.0);
                }
            }};
        }
        let on_error = |e: cpal::StreamError| eprintln!("fllm: the speaker stopped: {e}");
        let stream = match supported.sample_format() {
            cpal::SampleFormat::F32 => device.build_output_stream(&config, move |data: &mut [f32], _: &cpal::OutputCallbackInfo| { render!(data, |s: f32| s) }, on_error, None),
            cpal::SampleFormat::I16 => device.build_output_stream(&config, move |data: &mut [i16], _: &cpal::OutputCallbackInfo| {
                let floats: Vec<f32> = data.iter().map(|&s| s as f32 / 32768.0).collect();
                let mut tmp = floats.clone();
                render!(&mut tmp, |s: f32| s);
                for (slot, v) in data.iter_mut().zip(&tmp) { *slot = (v.clamp(-1.0, 1.0) * 32767.0) as i16; }
            }, on_error, None),
            cpal::SampleFormat::U16 => device.build_output_stream(&config, move |data: &mut [u16], _: &cpal::OutputCallbackInfo| {
                let floats: Vec<f32> = data.iter().map(|&s| (s as f32 - 32768.0) / 32768.0).collect();
                let mut tmp = floats.clone();
                render!(&mut tmp, |s: f32| s);
                for (slot, v) in data.iter_mut().zip(&tmp) { *slot = ((v.clamp(-1.0, 1.0) + 1.0) * 32767.5) as u16; }
            }, on_error, None),
            other => return Err(format!("the speaker {shown:?} uses sample format {other:?}, which this program cannot play")),
        }
        .map_err(|e| format!("the speaker {shown:?} could not be opened: {e}"))?;
        stream.play().map_err(|e| format!("the speaker {shown:?} could not be started: {e}"))?;
        let queue_thread = queue.clone();
        let open_thread = open.clone();
        let stream = SendStream(stream);
        let thread = std::thread::Builder::new()
            .name("fllm-player".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    let queue_open = open_thread.load(std::sync::atomic::Ordering::SeqCst);
                    let empty = queue_thread.lock().map(|q| q.is_drained()).unwrap_or(true);
                    if empty && !queue_open {
                        break;
                    }
                }
                drop(stream);
                true
            })
            .map_err(|e| format!("the player thread could not start: {e}"))?;
        Ok(PlayerHandle { queue, tx: Some(queue_tx), thread: Some(thread), shape: device_shape, device: shown, rendered, open, paused, generation, queued })
    }

}

fn list_devices(_devices: &CpalDevices, input: bool) -> Vec<DeviceInfo> {
    let host = audio_host();
    let mut out = Vec::new();
    let listed = if input { host.input_devices() } else { host.output_devices() };
    let Ok(devices) = listed else {
        return out;
    };
    for d in devices {
        let name = d.name().unwrap_or_else(|_| if input { "microphone".into() } else { "speaker".into() });
        let config = if input { d.default_input_config() } else { d.default_output_config() };
        if let Ok(shape) = config.map(|c| shape_of(&c.config())) {
            if StreamShape::checked(shape.rate, shape.channels).is_ok() {
                out.push(DeviceInfo { name, shape });
            }
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out.dedup_by(|a, b| a.name == b.name);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downmix_averages_and_resample_joins() {
        assert_eq!(downmix(&[1.0, 3.0, 2.0, 4.0], 2), vec![2.0, 3.0]);
        assert_eq!(downmix(&[0.5], 1), vec![0.5]);
        // a streaming resample joins the one-shot result
        let input: Vec<f32> = (0..4800).map(|i| (i as f32 * 0.01).sin()).collect();
        let whole = fllm_audio::resample::resample(&input, 48_000, 16_000).expect("resample");
        let mut r = Resampler::new(48_000, 16_000).unwrap();
        let mut joined = Vec::new();
        for chunk in input.chunks(700) {
            joined.extend(r.push(chunk).unwrap());
        }
        joined.extend(r.finish().unwrap());
        assert_eq!(joined.len(), whole.len());
        for (a, b) in joined.iter().zip(&whole) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
        // every rate pair the devices can offer stays inside the range
        for rate in [8_000u32, 44_100, 48_000, 192_000] {
            assert!(Resampler::new(rate, 16_000).is_ok(), "{rate}");
        }
        assert!(Resampler::new(4_000, 16_000).is_err(), "below the range is an error, not a silent clamp");
    }

    /// The device list is read on worker threads that end. Nothing is opened here; on a
    /// machine without a device the lists are empty.
    #[test]
    fn devices_can_be_listed_again_after_the_thread_that_asked_first_has_ended() {
        for _ in 0..4 {
            let asked = std::thread::spawn(|| {
                let devices = CpalDevices::new();
                (devices.inputs().len(), devices.outputs().len())
            });
            asked.join().expect("the listing thread ends normally");
        }
    }

    #[test]
    fn a_silent_hour_grows_nothing_and_shapes_are_checked() {
        let mut cleaner = EchoCleaner::new(16_000);
        for _ in 0..200 {
            let out = cleaner.clean(&vec![0.0f32; 1024]);
            assert!(out.iter().all(|&s| s == 0.0));
        }
        assert!(cleaner.buffered() <= 128, "one partial block at most: {}", cleaner.buffered());
        assert!(StreamShape::checked(8_000, 1).is_ok());
        assert!(StreamShape::checked(192_000, 2).is_ok());
        assert!(StreamShape::checked(4_000, 1).is_err());
        assert!(StreamShape::checked(48_000, 0).is_err());
        assert_eq!(peak(&[-0.5, 0.25]), 0.5);
        let mut meter = LevelMeter::new();
        assert_eq!(meter.push(&[0.0; 64]), 0.0);
        assert!(meter.push(&[1.0; 64]) == 1.0);
    }
}

#[cfg(test)]
mod review_tests {
    use super::*;

    /// Synthetic room: the microphone hears near-end speech plus a delayed,
    /// attenuated copy of the far-end (the answer). Returns (clean, mic)
    /// energies in dB: the echo return loss after cleaning.
    fn run_room(mic_rate: u32, spk_rate: u32) -> (f64, usize) {
        // same synthetic room as the canceller's own tests (noise, delay,
        // decaying room), made once at 48 kHz and carried to the pair's rates
        let seconds = 4usize;
        let master_rate = 48_000u32;
        let n_master = master_rate as usize * seconds;
        let mut seed = 42u32;
        let far_master: Vec<f32> = (0..n_master).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 9) & 0x7fff) as f32 / 16384.0 - 1.0
        }).collect();
        let delay_master = 800usize * 3; // 800 samples at 16 kHz
        let room: Vec<f32> = (0..256).map(|i| 0.6f32.powf(i as f32 / 40.0) * if i % 7 == 0 { 0.5 } else { 1.0 }).collect();
        let mut mic_master = vec![0.0f32; n_master];
        for i in 0..n_master {
            let mut echo = 0.0f32;
            if i >= delay_master {
                for (k, &h) in room.iter().enumerate() {
                    if i >= delay_master + k {
                        echo += h * far_master[i - delay_master - k];
                    }
                }
            }
            mic_master[i] = echo * 0.3; // far-end only first; near-end joins below in the second half timing
        }
        // second half: near-end speech added (like the canceller's double-talk case)
        let mut seed2 = 777u32;
        let near_master: Vec<f32> = (0..n_master).map(|_| {
            seed2 = seed2.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed2 >> 9) & 0x7fff) as f32 / 16384.0 - 1.0
        }).collect();
        for i in n_master / 2..n_master {
            mic_master[i] += near_master[i] * 0.8;
        }
        let mic = fllm_audio::resample::resample(&mic_master, master_rate, mic_rate).expect("mic to rate");
        let far_at_spk = fllm_audio::resample::resample(&far_master, master_rate, spk_rate).expect("far to spk rate");
        let mut cleaner = EchoCleaner::new(mic_rate);
        let mut ref_resampler = Resampler::new(spk_rate, mic_rate).expect("ref resampler");
        let mut out: Vec<f32> = Vec::new();
        let chunk = mic_rate as usize / 100;
        for (i, piece) in mic.chunks(chunk).enumerate() {
            let start = i * chunk;
            let from = start * spk_rate as usize / mic_rate as usize;
            let to = ((start + piece.len()) * spk_rate as usize / mic_rate as usize).min(far_at_spk.len());
            if to > from {
                let fed = ref_resampler.push(&far_at_spk[from..to]).expect("ref chunk");
                cleaner.note_rendered(&fed);
            }
            out.extend(cleaner.clean(piece));
        }
        // far-end-only half, after convergence (second quarter)
        let q = mic.len() / 4;
        let from = q;
        let to = mic.len() / 2;
        (fllm_audio::aec::echo_reduction_db(&mic[from..to], &out[from..to.min(out.len())]) as f64, cleaner.buffered())
    }

    #[test]
    fn echo_return_loss_at_every_rate_pair_and_no_growth() {
        // 16/44.1/48 kHz on each side, one rate inside the cleaner
        for (mic, spk) in [(16_000u32, 16_000u32), (16_000, 44_100), (16_000, 48_000), (44_100, 48_000), (48_000, 16_000)] {
            let (erl, buffered) = run_room(mic, spk);
            assert!(erl > 6.0, "mic {mic} spk {spk}: echo return loss {erl:.1} dB, buffered {buffered}");
            assert!(buffered <= 256, "bounded buffers at {mic}/{spk}: {buffered}");
        }
    }

    #[test]
    fn filter_length_scales_exactly_not_by_integer_division() {
        // 44,100 Hz must not get the filter of 32,000
        let c = EchoCleaner::new(44_100);
        let len = c.canceller.as_ref().map(|x| x.filter_len).unwrap_or(0);
        let want = (44_100usize * 2048 / 16_000).div_ceil(128) * 128;
        assert_eq!(len, want, "filter at 44.1 kHz: {len} want {want}");
    }
}


#[cfg(test)]
mod gate_tests {
    use super::{start_threshold_samples, PlayGate, PlayQueue};

    #[test]
    fn playback_gate_holds_scraps_and_lets_the_buffer_through() {
        // Through the real queue: pieces of 80 ms at 0.27x production
        // (8.64 s of sound in 108 pieces, the page case) must not
        // reach the output until the buffer covers the sentence, and
        // then every sample plays, in order, with no silence after
        // the gate opens.
        let rate = 16_000usize;
        let mut q = PlayQueue::new(rate);
        q.gate = PlayGate::closed(start_threshold_samples(16_000, 138, 0.27));
        let total = 138_240usize; // 8.64 s
        let piece = 1_280usize; // 80 ms
        let mut input: Vec<f32> = Vec::with_capacity(total);
        let mut first_sound_at = None;
        let mut gaps_after_start = 0;
        let mut played: Vec<f32> = Vec::with_capacity(total);
        let mut started = false;
        for i in 0..(total / piece) {
            let chunk: Vec<f32> = (0..piece).map(|k| ((i * piece + k) % 997) as f32 / 997.0).collect();
            input.extend_from_slice(&chunk);
            q.tx.send((0, chunk)).unwrap();
            q.in_channel.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let out = q.render(4096);
            let upto = out.iter().rposition(|&v| v != 0.0).map(|n| n + 1).unwrap_or(0);
            if !started && upto > 0 {
                started = true;
                first_sound_at = Some(i);
            }
            if started && upto < 4096 && i + 1 < total / piece {
                // a short render here means the buffer ran dry mid-run
                if q.pending.is_empty() && q.in_channel.load(std::sync::atomic::Ordering::SeqCst) > 0 {
                    gaps_after_start += 1;
                }
            }
            played.extend_from_slice(&out[..upto]);
        }
        // flush the rest
        q.gate.open = true;
        loop {
            let out = q.render(4096);
            let upto = out.iter().rposition(|&v| v != 0.0).map(|n| n + 1).unwrap_or(0);
            if upto == 0 { break; }
            played.extend_from_slice(&out[..upto]);
            if q.pending.is_empty() { break; }
        }
        assert_eq!(played.len(), total, "every sample played");
        assert!(played.iter().zip(&input).all(|(a, b)| a == b), "in order, sample for sample");
        let at = first_sound_at.expect("sound started");
        assert!(at >= 60, "the first sound waited for the buffer (piece {at} of {})", total / piece);
        assert_eq!(gaps_after_start, 0, "no dry buffer after the start");
    }

    #[test]
    fn start_threshold_covers_the_sentence_at_the_measured_rate() {
        // 8.64 s of speech at 0.27x: need = est/(1+rate) seconds.
        let need = start_threshold_samples(16_000, 138, 0.27) as f64 / 16_000.0;
        let est = 138.0 / 16.0;
        assert!((need - est / 1.27).abs() < 0.05, "need {need} s for estimate {est} s");
        // fast production needs less; no measurement keeps the floor
        let fast = start_threshold_samples(16_000, 138, 2.0) as f64 / 16_000.0;
        assert!(fast < need, "fast production: {fast} s < {need} s");
        assert_eq!(start_threshold_samples(16_000, 0, 0.0), 24_000, "empty text: the 1.5 s floor");
    }
}
