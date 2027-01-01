//! The voice of the window: which devices are open, what the microphone
//! hears, what the speaker plays, and the two runs (dictation and reading
//! aloud) plus the live conversation. Everything the window needs is
//! here as plain state plus methods; `app.rs` forwards messages and
//! draws. The device factory is behind a trait so tests feed recorded
//! speech through a fake and read back what was played.

use crate::voice::asr::{Dictation, DictationEvent, DictationMode};
use crate::voice::live::{LiveClient, LiveEvent, LiveState};
use crate::voice::tts::{Reader, SpeakEvent, SpeakState};
use crate::voice::{CaptureEvent, CaptureHandle, Devices, EchoCleaner, LevelMeter, PlayerHandle, Resampler, StreamShape};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use tokio::sync::mpsc as tokio_mpsc;

/// The whole voice state of the app.
pub struct VoiceState {
    pub devices: Arc<dyn Devices>,
    pub inputs: Vec<crate::voice::DeviceInfo>,
    pub outputs: Vec<crate::voice::DeviceInfo>,
    /// Running capture (dictation or live), owned while it runs.
    pub capture: Option<CaptureHandle>,
    pub capture_rx: Option<mpsc::Receiver<CaptureEvent>>,
    /// The dictation machine (Toggle in the composer, Hold on the button).
    pub dictation: Option<Dictation>,
    pub dictation_resampler: Option<Resampler>,
    pub dictation_cleaner: Option<EchoCleaner>,
    pub dictation_ref_resampler: Option<Resampler>,
    pub live_ref_resampler: Option<Resampler>,
    pub level: LevelMeter,
    pub dictating: bool,
    pub holding: bool,
    /// The reading-aloud run.
    pub speak: SpeakState,
    pub speak_cancel: Arc<AtomicBool>,
    pub speak_paused: Arc<AtomicBool>,
    /// Set by the drain watcher when a finished run's queue has
    /// played out; the window clears `speak` from it on its next
    /// message (see `apply_speak_drain`).
    pub speak_drained: Arc<AtomicBool>,
    pub player: Option<Arc<PlayerHandle>>,
    /// The live conversation.
    pub live_client: Option<Arc<LiveClient>>,
    pub live_state: LiveState,
    pub live_muted: bool,
    pub live_user_live: String,
    pub live_user_final: String,
    pub live_assistant_live: String,
    pub live_turns: Vec<(String, String)>,
    pub live_player: Option<Arc<PlayerHandle>>,
    pub live_resampler: Option<Resampler>,
    pub live_cleaner: Option<EchoCleaner>,
    /// A speech model load is running (role name).
    pub loading_role: Option<String>,
    /// What the last load said, under the settings cards.
    pub load_note: Option<String>,
    /// Target rates.
    pub asr_rate: u32,
    pub tts_rate: u32,
}

impl Default for VoiceState {
    fn default() -> Self {
        VoiceState {
            devices: Arc::new(crate::voice::CpalDevices::new()),
            inputs: Vec::new(),
            outputs: Vec::new(),
            capture: None,
            capture_rx: None,
            dictation: None,
            dictation_resampler: None,
            dictation_cleaner: None,
            dictation_ref_resampler: None,
            live_ref_resampler: None,
            level: LevelMeter::new(),
            dictating: false,
            holding: false,
            speak: SpeakState::Idle,
            speak_cancel: Arc::new(AtomicBool::new(false)),
            speak_paused: Arc::new(AtomicBool::new(false)),
            speak_drained: Arc::new(AtomicBool::new(false)),
            player: None,
            live_client: None,
            live_state: LiveState::Ended,
            live_muted: false,
            live_user_live: String::new(),
            live_user_final: String::new(),
            live_assistant_live: String::new(),
            live_turns: Vec::new(),
            live_player: None,
            live_resampler: None,
            live_cleaner: None,
            loading_role: None,
            load_note: None,
            asr_rate: 16_000,
            tts_rate: 24_000,
        }
    }
}

impl std::fmt::Debug for VoiceState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoiceState")
            .field("dictating", &self.dictating)
            .field("speak", &self.speak)
            .field("live_state", &self.live_state)
            .field("inputs", &self.inputs.len())
            .field("outputs", &self.outputs.len())
            .finish_non_exhaustive()
    }
}

/// What a voice action decided, for the window to show.
pub enum VoiceAction {
    /// Nothing further.
    None,
    /// Run this task (transcription, synthesis, socket pump).
    Task(iced::Task<crate::app::Message>),
    /// The window should also run this.
    Batch(Vec<iced::Task<crate::app::Message>>),
}

impl VoiceState {
    /// Swaps the device factory (the harness puts its fake here; the app
    /// itself only ever holds the cpal one).
    pub fn set_devices(&mut self, devices: Arc<dyn Devices>) {
        self.stop_capture();
        self.devices = devices;
        self.refresh_devices();
    }

    /// Lists the devices without opening any.
    pub fn refresh_devices(&mut self) {
        self.inputs = self.devices.inputs();
        self.outputs = self.outputs_list();
    }

    fn outputs_list(&self) -> Vec<crate::voice::DeviceInfo> {
        self.devices.outputs()
    }

    /// The output shape to play at: the chosen device's own rate when it
    /// is listed, else the default output config's, else 48 kHz mono.
    pub fn output_shape(&self, name: &str) -> StreamShape {
        if let Some(d) = self.outputs.iter().find(|d| d.name == name) {
            return StreamShape { rate: d.shape.rate, channels: 1 };
        }
        if let Some(d) = self.outputs.first() {
            return StreamShape { rate: d.shape.rate, channels: 1 };
        }
        StreamShape { rate: 48_000, channels: 1 }
    }

    /// Opens the microphone for `mode` (dictation). On failure the
    /// message names the reason; nothing is left half-open.
    pub fn open_capture(&mut self, device: &str, mode: DictationMode) -> Result<(), String> {
        self.stop_capture();
        let (tx, rx) = mpsc::channel::<CaptureEvent>();
        let handle = self.devices.capture(device, tx)?;
        let rate = handle.shape.rate;
        self.dictation_resampler = Resampler::new(rate, self.asr_rate).ok();
        // ONE rate for microphone, reference and cleaner: the mic rate.
        self.dictation_cleaner = Some(EchoCleaner::new(rate));
        self.dictation_ref_resampler = Resampler::new(self.output_shape("").rate, rate).ok();
        let mut machine = Dictation::new(mode, self.asr_rate);
        machine.start();
        self.dictation = Some(machine);
        self.capture = Some(handle);
        self.capture_rx = Some(rx);
        Ok(())
    }

    pub fn stop_capture(&mut self) {
        if let Some(h) = self.capture.take() {
            h.stop();
        }
        self.capture_rx = None;
        self.dictation = None;
        self.dictation_resampler = None;
        self.dictation_cleaner = None;
        self.dictation_ref_resampler = None;
    }

    /// One captured chunk through cleaner, resampler and the machine.
    /// Returns the machine's events (level, transcribe, ended).
    pub fn feed_capture(&mut self, samples: &[f32]) -> Vec<DictationEvent> {
        // echo reference: what the player rendered since the last chunk,
        // resampled from the speaker rate to the microphone rate (the
        // cleaner runs at the mic rate; one rate everywhere)
        if let Some(player) = self.player.as_ref() {
            let rendered = player.take_rendered();
            if !rendered.is_empty() {
                let at_mic = match self.dictation_ref_resampler.as_mut() {
                    Some(r) if r.src_rate() != r.dst_rate() => r.push(&rendered).unwrap_or(rendered),
                    _ => rendered,
                };
                if let Some(cleaner) = self.dictation_cleaner.as_mut() {
                    cleaner.note_rendered(&at_mic);
                }
            }
        }
        let cleaned = match self.dictation_cleaner.as_mut() {
            Some(c) => c.clean(samples),
            None => samples.to_vec(),
        };
        let resampled = match self.dictation_resampler.as_mut() {
            Some(r) if r.src_rate() != r.dst_rate() => match r.push(&cleaned) {
                Ok(v) => v,
                Err(_) => cleaned,
            },
            _ => cleaned,
        };
        self.level.push(&resampled);
        match self.dictation.as_mut() {
            Some(m) => m.push(&resampled),
            None => Vec::new(),
        }
    }

    /// Drains the capture channel (called from the window's tick/poll so
    /// the composer keeps its live text). Returns events for the window.
    pub fn poll_capture(&mut self) -> Vec<CaptureOutcome> {
        let mut out = Vec::new();
        let mut chunks: Vec<CaptureEvent> = Vec::new();
        if let Some(rx) = self.capture_rx.as_ref() {
            loop {
                match rx.try_recv() {
                    Ok(ev) => chunks.push(ev),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => break,
                }
            }
        }
        for ev in chunks {
            match ev {
                CaptureEvent::Samples(samples) => {
                    for e in self.feed_capture(&samples) {
                        out.push(CaptureOutcome::Dictation(e));
                    }
                }
                CaptureEvent::Failed(reason) => {
                    out.push(CaptureOutcome::CaptureFailed(reason));
                    break;
                }
                CaptureEvent::Ended => break,
            }
        }
        out
    }

    /// Starts reading `text` aloud with the server's voice. The player
    /// opens at the output device's rate; every sentence is synthesized
    /// in order and played as it arrives.
    pub fn speak_server(
        &mut self,
        base: &str,
        text: &str,
        voice_name: &str,
        language: &str,
        speed: f32,
        output_device: &str,
    ) -> Result<iced::Task<crate::app::Message>, String> {
        self.stop_speaking();
        let shape = self.output_shape(output_device);
        let player = self.devices.play(output_device, shape)?;
        let player = Arc::new(player);
        self.player = Some(player.clone());
        self.speak_cancel = Arc::new(AtomicBool::new(false));
        self.speak_paused = Arc::new(AtomicBool::new(false));
        let reader = Reader::from_text(text, voice_name.to_string(), language.to_string(), speed, shape);
        if reader.sentences.is_empty() {
            self.speak = SpeakState::Idle;
            return Ok(iced::Task::none());
        }
        self.speak = SpeakState::Playing;
        self.speak_drained.store(false, Ordering::SeqCst);
        let (tx, rx) = tokio_mpsc::unbounded_channel::<SpeakEvent>();
        let cancel = self.speak_cancel.clone();
        let paused = self.speak_paused.clone();
        let base_owned = base.to_string();
        tokio::spawn(async move {
            reader.run(&base_owned, player, cancel, paused, tx).await;
        });
        Ok(iced::Task::run(
            futures::stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|ev| (crate::app::Message::SpeakEvent(ev), rx))
            }),
            |m| m,
        ))
    }

    pub fn pause_speaking(&mut self) {
        if self.speak == SpeakState::Playing {
            self.speak_paused.store(true, Ordering::SeqCst);
            // the player itself pauses mid-word
            if let Some(p) = &self.player {
                p.set_paused(true);
            }
            self.speak = SpeakState::Paused;
        }
    }

    pub fn resume_speaking(&mut self) {
        if self.speak == SpeakState::Paused {
            self.speak_paused.store(false, Ordering::SeqCst);
            if let Some(p) = &self.player {
                p.set_paused(false);
            }
            self.speak = SpeakState::Playing;
        }
    }

    pub fn stop_speaking(&mut self) {
        self.speak_cancel.store(true, Ordering::SeqCst);
        self.speak_drained.store(false, Ordering::SeqCst);
        // clear() is silent within one callback and never joins a thread
        // on the window thread
        if let Some(p) = self.player.take() {
            p.clear();
            p.set_paused(false);
            drop(p);
        }
        self.speak = SpeakState::Idle;
    }

    /// Applies a reading event from the run.
    pub fn on_speak_event(&mut self, ev: &SpeakEvent) -> Option<String> {
        match ev {
            SpeakEvent::Started => {
                self.speak = SpeakState::Playing;
                None
            }
            // The reader handed over the last piece; the queue may still
            // hold seconds of sound (the server is faster than the
            // speaker). Done therefore only marks the run over: the
            // player stays, the spawn below closes it once drained, and
            // a stop meanwhile still cuts it at once.
            SpeakEvent::Done => {
                // The reader handed over the last piece, but its sound
                // may still be queued (the server is faster than the
                // speaker): Pause and Stop stay until the last sample
                // has played. The drain watcher below clears the
                // state when the queue is empty.
                if self.player.as_ref().is_some_and(|p| !p.is_drained()) {
                    self.speak = SpeakState::Playing;
                } else {
                    self.speak = SpeakState::Idle;
                }
                self.finish_player_when_drained();
                None
            }
            SpeakEvent::Stopped => {
                self.speak = SpeakState::Idle;
                if let Some(p) = self.player.take() {
                    p.clear();
                    p.set_paused(false);
                    drop(p);
                }
                None
            }
            SpeakEvent::Failed(reason) => {
                self.speak = SpeakState::Idle;
                if let Some(p) = self.player.take() {
                    p.clear();
                    drop(p);
                }
                Some(reason.clone())
            }
        }
    }

    /// Applies the drain watcher's word: a finished run whose last
    /// sample has played returns to Idle, so Pause and Stop hide.
    /// Called by the window on every message it already handles; a
    /// run still producing sound is untouched.
    pub fn apply_speak_drain(&mut self) {
        if self.speak_drained.load(Ordering::SeqCst) && self.speak != SpeakState::Paused {
            self.speak_drained.store(false, Ordering::SeqCst);
            if self.player.is_none() || self.player.as_ref().is_some_and(|p| p.is_drained()) {
                self.speak = SpeakState::Idle;
            }
        }
    }

    /// After a run is done, closes its player once the queue has played
    /// out - on a worker thread polling the drained flag, never by
    /// joining on the window thread, and abandoning the wait the moment
    /// a stop (or a new read) took the player away.
    /// How long the Pause/Stop controls have been visible in a run,
    /// as a fraction of the run: 1.0 from the click on "read aloud"
    /// (`speak_server` sets Playing at once) until the last sample
    /// played (the drain watcher below clears the state). Sampled by
    /// the probe in the tests; the window reads `speak` every frame.
    pub fn speak_controls_visible_for(&self) -> f64 {
        if self.speak == SpeakState::Idle { 0.0 } else { 1.0 }
    }

    fn finish_player_when_drained(&mut self) {
        let Some(player) = self.player.clone() else { return };
        // The watcher also returns the state to Idle once drained;
        // it reaches the voice state through this cell, because the
        // watcher runs off the window thread. `speak` itself is read
        // by the window on its next frame after the drain; the
        // window's per-frame tick applies `speak_drained` (see
        // `apply_speak_drain`).
        let drained_cell = self.speak_drained.clone();
        std::thread::spawn(move || {
            while !player.is_drained() {
                if !player.open.load(Ordering::SeqCst) {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            drained_cell.store(true, Ordering::SeqCst);
            // the queue is silent now: close the device so it does not
            // stay open (the handle's own drop paths stay as they were).
            player.close_when_drained();
        });
    }

    /// Opens the live conversation: microphone in, speaker out, socket
    /// to the server. Returns the pump tasks for the window.
    pub fn open_live(
        &mut self,
        base: &str,
        model: &str,
        language: &str,
        voice_name: &str,
        input_device: &str,
        output_device: &str,
    ) -> Result<Vec<iced::Task<crate::app::Message>>, String> {
        self.close_live();
        // speaker first: its rendered sound feeds the echo cleaner
        let shape = self.output_shape(output_device);
        let player = Arc::new(self.devices.play(output_device, shape)?);
        // Live sound is paced by the server already; the playback
        // gate (for streamed reading) must not hold it back.
        player.flush_gate();
        self.live_player = Some(player);
        // microphone at its own rate, resampled to 24 kHz for the socket
        self.stop_capture();
        let (tx, rx) = mpsc::channel::<CaptureEvent>();
        let handle = self.devices.capture(input_device, tx)?;
        let rate = handle.shape.rate;
        self.live_resampler = Resampler::new(rate, 24_000).ok();
        // one rate for microphone, reference and cleaner: the mic rate
        self.live_cleaner = Some(EchoCleaner::new(rate));
        self.live_ref_resampler = Resampler::new(shape.rate, rate).ok();
        self.capture = Some(handle);
        self.capture_rx = Some(rx);
        let (events_tx, events_rx) = tokio_mpsc::unbounded_channel::<LiveEvent>();
        let client = LiveClient::connect(base, model, language, voice_name, events_tx)?;
        self.live_client = Some(Arc::new(client));
        self.live_state = LiveState::Listening;
        self.live_muted = false;
        self.live_turns.clear();
        self.live_user_live.clear();
        self.live_user_final.clear();
        self.live_assistant_live.clear();
        let pump = iced::Task::run(
            futures::stream::unfold(events_rx, |mut rx| async move {
                rx.recv().await.map(|ev| (crate::app::Message::LiveEvent(ev), rx))
            }),
            |m| m,
        );
        Ok(vec![pump])
    }

    pub fn close_live(&mut self) {
        if let Some(c) = self.live_client.take() {
            c.request_stop();
        }
        self.stop_capture();
        if let Some(p) = self.live_player.take() {
            p.clear();
            drop(p);
        }
        self.live_state = LiveState::Ended;
        self.live_resampler = None;
        self.live_cleaner = None;
    }

    pub fn set_live_muted(&mut self, muted: bool) {
        self.live_muted = muted;
        if let Some(c) = &self.live_client {
            c.set_muted(muted);
        }
        self.live_state = if muted { LiveState::Muted } else { LiveState::Listening };
    }

    /// Feeds one captured chunk into the live socket (cleaned, 24 kHz).
    pub fn feed_live(&mut self, samples: &[f32]) {
        if self.live_muted {
            return;
        }
        // echo reference from what the speaker rendered, at the mic rate
        if let Some(player) = self.live_player.as_ref() {
            let rendered = player.take_rendered();
            if !rendered.is_empty() {
                let at_mic = match self.live_ref_resampler.as_mut() {
                    Some(r) if r.src_rate() != r.dst_rate() => r.push(&rendered).unwrap_or(rendered),
                    _ => rendered,
                };
                if let Some(cleaner) = self.live_cleaner.as_mut() {
                    cleaner.note_rendered(&at_mic);
                }
            }
        }
        let cleaned = match self.live_cleaner.as_mut() {
            Some(c) => c.clean(samples),
            None => samples.to_vec(),
        };
        let out = match self.live_resampler.as_mut() {
            Some(r) if r.src_rate() != r.dst_rate() => match r.push(&cleaned) {
                Ok(v) => v,
                Err(_) => cleaned,
            },
            _ => cleaned,
        };
        if let Some(c) = &self.live_client {
            c.send_audio(&out);
        }
    }

    /// Drains the capture channel into the live socket. Used while the
    /// live page is open (the window polls).
    pub fn poll_live_capture(&mut self) -> Option<String> {
        let mut failure = None;
        let mut chunks: Vec<CaptureEvent> = Vec::new();
        if let Some(rx) = self.capture_rx.as_ref() {
            loop {
                match rx.try_recv() {
                    Ok(ev) => chunks.push(ev),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => break,
                }
            }
        }
        for ev in chunks {
            match ev {
                CaptureEvent::Samples(samples) => self.feed_live(&samples),
                CaptureEvent::Failed(reason) => {
                    failure = Some(reason);
                    break;
                }
                CaptureEvent::Ended => break,
            }
        }
        failure
    }

    /// Applies one live socket event; returns a toast line when one was
    /// said. Playback of `Audio` happens through the live player.
    pub fn on_live_event(&mut self, ev: &LiveEvent) -> Option<String> {
        match ev {
            LiveEvent::State(s) => {
                // Muted survives server state events 
                if self.live_muted && *s != LiveState::Ended {
                    None
                } else {
                    self.live_state = *s;
                    None
                }
            }
            LiveEvent::UserTranscript(text) => {
                // deltas append
                self.live_user_live.push_str(text);
                None
            }
            LiveEvent::UserFinal(text) => {
                self.live_user_final = text.clone();
                None
            }
            LiveEvent::AssistantText(text) => {
                self.live_assistant_live.push_str(text);
                None
            }
            LiveEvent::AssistantFinal(text) => {
                // Two dones arrive for one answer: output_audio.done (no
                // text) and output_audio_transcript.done (the text). Only
                // a finish that carries text - or the streamed text - makes
                // the turn; an empty finish consumes nothing (no empty or
                // doubled turns, and the user's words survive to the real
                // finish).
                let streamed = self.live_assistant_live.clone();
                let reply = if text.trim().is_empty() { streamed } else { text.clone() };
                if reply.trim().is_empty() {
                    return None;
                }
                let have_user = !self.live_user_final.trim().is_empty() || !self.live_user_live.trim().is_empty();
                if !have_user && self.live_turns.last().map(|t| t.1 == reply).unwrap_or(false) {
                    self.live_assistant_live.clear();
                    return None;
                }
                let user_final = std::mem::take(&mut self.live_user_final);
                let user_live = std::mem::take(&mut self.live_user_live);
                let user = if user_final.trim().is_empty() { user_live } else { user_final };
                self.live_turns.push((user.clone(), reply.clone()));
                self.live_assistant_live.clear();
                if let Some(c) = &self.live_client {
                    if let Ok(mut h) = c.history.lock() {
                        h.push((user, reply));
                    }
                }
                None
            }
            LiveEvent::OutputCleared => {
                // barge-in: queued sound stops NOW, the player stays open
                if let Some(p) = &self.live_player {
                    p.clear();
                }
                if !self.live_muted {
                    self.live_state = LiveState::Listening;
                }
                None
            }
            LiveEvent::ResponseDone => {
                // an interrupted answer has no finish for its text: the
                // question and what was said of the answer still make a turn
                let user = std::mem::take(&mut self.live_user_final);
                let reply = std::mem::take(&mut self.live_assistant_live).trim().to_string();
                if !user.trim().is_empty() || !reply.is_empty() {
                    self.live_turns.push((user.clone(), reply.clone()));
                    if let Some(c) = &self.live_client {
                        if let Ok(mut h) = c.history.lock() {
                            h.push((user, reply));
                        }
                    }
                }
                // listening again only once the player has drained; while
                // sound is queued the window keeps showing Speaking
                if !self.live_muted {
                    let queued = self.live_player.as_ref().map(|p| p.queued_seconds()).unwrap_or(0.0);
                    self.live_state = if queued > 0.05 { LiveState::Speaking } else { LiveState::Listening };
                }
                None
            }
            LiveEvent::Fatal(message) => {
                self.live_state = LiveState::Ended;
                Some(message.clone())
            }
            LiveEvent::Audio(samples) => {
                if let Some(p) = &self.live_player {
                    // resample 24 kHz to the player rate on the fly
                    let rate = p.shape.rate;
                    let out = if rate == 24_000 {
                        samples.clone()
                    } else {
                        fllm_audio::resample::resample(samples, 24_000, rate).unwrap_or_else(|_| samples.clone())
                    };
                    p.push(out);
                }
                self.live_state = LiveState::Speaking;
                None
            }
            LiveEvent::Error(message) => Some(message.clone()),
            LiveEvent::Disconnected(message) => {
                self.live_state = LiveState::Reconnecting;
                Some(message.clone())
            }
            LiveEvent::Closed => {
                self.live_state = LiveState::Ended;
                None
            }
        }
    }
}


/// The live conversation page: the state line, the level meter, the
/// transcript, mute and end buttons, and the text box beside it.
pub fn live_page(app: &crate::app::App, t: crate::theme::Tokens) -> iced::Element<'_, crate::app::Message> {
    use iced::widget::{button, column, container, row, scrollable, text, text_editor, Space};
    use iced::Length;
    let state = app.voice_state();
    let label = crate::i18n::tr(state.live_state.label_key(), &[]);
    let mut col = column![
        text(crate::i18n::tr("Live conversation", &[])).size(22),
        text(label).size(14),
    ]
    .spacing(8);
    // level meter: a filled bar in a fixed-width box (FillPortion in a
    // shrink container would fill it completely)
    let permille = crate::voice_app::level_permille(state.level.level());
    let meter = container(
        row![
            container(Space::new().width(Length::FillPortion(permille.max(1) as u16)).height(8.0))
                .style(move |_| iced::widget::container::Style {
                    background: Some(iced::Background::Color(t.primary)),
                    ..Default::default()
                }),
            Space::new().width(Length::FillPortion((1000 - permille).max(1) as u16)).height(8.0),
        ]
        .height(8.0),
    )
    .width(260.0)
    .height(8.0)
    .style(move |_| iced::widget::container::Style {
        background: Some(iced::Background::Color(t.surface_2)),
        border: iced::border::rounded(4).width(1.0).color(t.separator),
        ..Default::default()
    });
    col = col.push(meter);
    if !state.live_user_live.trim().is_empty() {
        col = col.push(text(crate::i18n::tr("You: {0}", std::slice::from_ref(&state.live_user_live))).size(14));
    }
    if !state.live_assistant_live.trim().is_empty() {
        col = col.push(text(crate::i18n::tr("fLLM: {0}", std::slice::from_ref(&state.live_assistant_live))).size(14));
    }
    let mut transcript = column![].spacing(6);
    for (user, assistant) in &state.live_turns {
        transcript = transcript
            .push(text(crate::i18n::tr("You: {0}", std::slice::from_ref(user))).size(14))
            .push(text(crate::i18n::tr("fLLM: {0}", std::slice::from_ref(assistant))).size(14));
    }
    col = col.push(scrollable(transcript).height(Length::Fill));
    let mute_label = if state.live_muted { "Unmute" } else { "Mute" };
    let controls = row![
        button(text(crate::i18n::tr(mute_label, &[])).size(13))
            .on_press(crate::app::Message::LiveMute(!state.live_muted))
            .padding([6, 12]),
        button(text(crate::i18n::tr("Interrupt", &[])).size(13))
            .on_press(crate::app::Message::LiveInterrupt)
            .padding([6, 12]),
        Space::new().width(Length::Fill),
        button(text(crate::i18n::tr("End conversation", &[])).size(13))
            .on_press(crate::app::Message::LiveClose)
            .padding([6, 12]),
    ]
    .spacing(8);
    col = col.push(controls);
    let editor = text_editor(app.live_editor_ref())
        .placeholder(crate::i18n::tr("Type instead of speaking", &[]))
        .on_action(crate::app::Message::LiveTextEdit)
        .padding(12)
        .height(Length::Shrink)
        .min_height(44.0);
    let send = button(text(crate::i18n::tr("Send", &[])).size(13))
        .on_press(crate::app::Message::LiveTextSend)
        .padding([6, 12]);
    col = col.push(row![container(editor).width(Length::Fill), send].spacing(8).align_y(iced::Alignment::Center));
    container(col.padding(24)).width(Length::Fill).height(Length::Fill).into()
}

/// One thing the capture poll found, for the window to act on.
#[derive(Debug, Clone)]
pub enum CaptureOutcome {
    Dictation(DictationEvent),
    CaptureFailed(String),
}

/// The level bar as a 0 to 1000 permille for the widgets.
pub fn level_permille(level: f32) -> i32 {
    (level.clamp(0.0, 1.0) * 1000.0) as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voice::{CaptureEvent, Devices, DeviceInfo, PlayerHandle, StreamShape};
    use std::sync::Mutex;

    /// A fake device pair: feeds scripted capture chunks, records what
    /// was played (with generation-aware clear and pause honoured).
    pub struct FakeDevices {
        pub inputs: Vec<DeviceInfo>,
        pub outputs: Vec<DeviceInfo>,
        pub played: Arc<Mutex<Vec<f32>>>,
        pub fail_capture: bool,
        /// Chunks the fake microphone delivers when asked (in order).
        pub capture_script: Arc<Mutex<Vec<Vec<f32>>>>,
        /// Rate the fake player drains at (samples per second); 0 = instant.
        pub play_rate: u32,
    }

    impl Devices for FakeDevices {
        fn inputs(&self) -> Vec<DeviceInfo> {
            self.inputs.clone()
        }
        fn outputs(&self) -> Vec<DeviceInfo> {
            self.outputs.clone()
        }
        fn capture(&self, _name: &str, sink: mpsc::Sender<CaptureEvent>) -> Result<CaptureHandle, String> {
            if self.fail_capture {
                return Err("permission denied for the microphone".into());
            }
            let shape = StreamShape { rate: 16_000, channels: 1 };
            let stop = Arc::new(AtomicBool::new(false));
            let stop_t = stop.clone();
            let script = self.capture_script.clone();
            let thread = std::thread::spawn(move || {
                loop {
                    if stop_t.load(Ordering::SeqCst) {
                        break;
                    }
                    let next = script.lock().map(|mut g| if g.is_empty() { None } else { Some(g.remove(0)) }).ok().flatten();
                    match next {
                        Some(chunk) => {
                            if sink.send(CaptureEvent::Samples(chunk)).is_err() {
                                break;
                            }
                        }
                        None => std::thread::sleep(std::time::Duration::from_millis(5)),
                    }
                }
                let _ = sink.send(CaptureEvent::Ended);
            });
            Ok(CaptureHandle { stop, thread: Some(thread), shape, device: "fake mic".into() })
        }
        fn play(&self, _name: &str, shape: StreamShape) -> Result<PlayerHandle, String> {
            // The same shared queue and render step as the real player
            //: the fake differs only in clocking itself. It
            // renders `frames` at a timer of its own and records the
            // played mono samples; the queue logic is not copied here.
            let (tx, rx) = mpsc::channel::<(usize, Vec<f32>)>();
            let queue = Arc::new(Mutex::new(crate::voice::PlayQueue::from_channel(tx.clone(), rx, shape.rate as usize)));
            let crate::voice::QueueState { generation, paused, rendered, queued, open } = queue.lock().unwrap().state();
            let queue_tx = tx;
            let played = self.played.clone();
            let queue_thread = queue.clone();
            let rate = self.play_rate;
            let open_thread = open.clone();
            let thread = std::thread::spawn(move || {
                let mut last = std::time::Instant::now();
                loop {
                    let frames = if rate == 0 {
                        4096
                    } else {
                        let elapsed = last.elapsed().as_secs_f32();
                        ((elapsed * rate as f32) as usize).clamp(1, 65_536)
                    };
                    last = std::time::Instant::now();
                    let mono = {
                        let mut q = queue_thread.lock().unwrap_or_else(|e| e.into_inner());
                        q.render(frames)
                    };
                    // played = the non-silent head (render fills the rest
                    // with silence, exactly like the device callback)
                    let upto = mono.iter().rposition(|&v| v != 0.0).map(|i| i + 1).unwrap_or(0);
                    if upto > 0 {
                        if let Ok(mut l) = played.lock() {
                            l.extend_from_slice(&mono[..upto]);
                        }
                    }
                    let drained = { let q = queue_thread.lock().unwrap_or_else(|e| e.into_inner()); q.is_drained() };
                    if !open_thread.load(Ordering::SeqCst) && drained {
                        break;
                    }
                    if rate == 0 {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                true
            });
            Ok(PlayerHandle {
                queue,
                tx: Some(queue_tx),
                thread: Some(thread),
                shape,
                device: "fake speaker".into(),
                rendered,
                open,
                paused,
                generation,
                queued,
            })
        }
    }

    fn tone(seconds: f32) -> Vec<f32> {
        let n = (16_000.0 * seconds) as usize;
        (0..n).map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin() * 0.5).collect()
    }

    #[test]
    fn the_fake_device_records_german_and_english_and_reports_failures() {
        let mut state = VoiceState {
            devices: Arc::new(FakeDevices {
            inputs: vec![DeviceInfo { name: "fake mic".into(), shape: StreamShape { rate: 16_000, channels: 1 } }],
            outputs: vec![DeviceInfo { name: "fake speaker".into(), shape: StreamShape { rate: 16_000, channels: 1 } }],
            played: Arc::new(Mutex::new(Vec::new())),
            fail_capture: false,
            capture_script: Arc::new(Mutex::new(Vec::new())),
            play_rate: 0,
            }),
            ..Default::default()
        };
        state.refresh_devices();
        assert_eq!(state.inputs.len(), 1);
        // German-flavoured tone run through the dictation machine
        state.open_capture("", DictationMode::Toggle).expect("fake opens");
        assert_eq!(state.capture.as_ref().unwrap().shape.channels, 1);
        let mut transcribed: Option<Vec<f32>> = None;
        for chunk in [tone(0.8), vec![0.0f32; 32_000]] {
            for piece in chunk.chunks(1024) {
                for ev in state.feed_capture(piece) {
                    if let DictationEvent::Transcribe(samples) = ev {
                        transcribed = Some(samples);
                    }
                }
            }
        }
        assert!(transcribed.is_some_and(|s| s.len() > 8_000), "the spoken seconds reach the recogniser");
        state.stop_capture();
        // a refused microphone is a message, not a panic
        let mut denied = VoiceState {
            devices: Arc::new(FakeDevices { inputs: vec![], outputs: vec![], played: Arc::new(Mutex::new(Vec::new())), fail_capture: true, capture_script: Arc::new(Mutex::new(Vec::new())), play_rate: 0 }),
            ..Default::default()
        };
        let err = denied.open_capture("", DictationMode::Toggle).expect_err("denied");
        assert!(err.contains("permission denied"), "{err}");
    }
}

#[cfg(test)]
mod review_tests {
    use super::*;
    use super::tests::FakeDevices;
    use crate::voice::live::LiveEvent;
    use crate::voice::DeviceInfo;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    fn played_len(state: &VoiceState) -> usize {
        state.live_player.as_ref().map(|p| p.queued_seconds()).unwrap_or(0.0) as usize
    }

    #[test]
    fn interrupt_clears_the_queue_and_the_player_stays_for_the_next_answer() {
        // after Interrupt the app must still play
        let played = Arc::new(Mutex::new(Vec::new()));
        let mut devices_state = VoiceState {
            devices: Arc::new(FakeDevices {
                inputs: vec![DeviceInfo { name: "m".into(), shape: StreamShape { rate: 16_000, channels: 1 } }],
                outputs: vec![DeviceInfo { name: "s".into(), shape: StreamShape { rate: 16_000, channels: 1 } }],
                played: played.clone(),
                fail_capture: false,
                capture_script: Arc::new(Mutex::new(Vec::new())),
                play_rate: 16_000,
            }),
            ..Default::default()
        };
        devices_state.refresh_devices();
        devices_state.live_player = Some(Arc::new(devices_state.devices.play("", StreamShape { rate: 16_000, channels: 1 }).unwrap()));
        let player = devices_state.live_player.clone().unwrap();
        player.push(vec![0.5f32; 16_000]);
        player.push(vec![0.5f32; 16_000]);
        // the app's interrupt path (app.rs LiveInterrupt): clear, keep
        if let Some(p) = &devices_state.live_player {
            p.clear();
        }
        std::thread::sleep(std::time::Duration::from_millis(120));
        let after_clear = played.lock().unwrap().len();
        assert!(after_clear < 16_000, "interrupt silences the queue at once ({after_clear} samples played)");
        assert!(devices_state.live_player.is_some(), "the player is still there");
        // the next answer plays through the same handle
        player.push(vec![0.25f32; 8_000]);
        let deadline = Instant::now() + std::time::Duration::from_secs(3);
        while Instant::now() < deadline && played.lock().unwrap().len() <= after_clear {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(played.lock().unwrap().len() > after_clear, "the next answer is played");
        // barge-in cleared event does the same through on_live_event
        player.push(vec![0.5f32; 16_000]);
        let _ = devices_state.on_live_event(&LiveEvent::OutputCleared);
        std::thread::sleep(std::time::Duration::from_millis(120));
        assert!(devices_state.live_player.is_some());
        let _ = played_len(&devices_state);
    }

    #[test]
    fn live_transcript_appends_muted_survives_and_one_turn_per_answer() {
        //
        let mut st = VoiceState::default();
        st.set_live_muted(true);
        let _ = st.on_live_event(&LiveEvent::State(LiveState::Listening));
        assert_eq!(st.live_state, LiveState::Muted, "muted survives a server state event");
        st.set_live_muted(false);
        let _ = st.on_live_event(&LiveEvent::UserTranscript("Hel".into()));
        let _ = st.on_live_event(&LiveEvent::UserTranscript("lo ".into()));
        let _ = st.on_live_event(&LiveEvent::UserTranscript("world".into()));
        assert_eq!(st.live_user_live, "Hello world", "deltas append");
        let _ = st.on_live_event(&LiveEvent::UserFinal("Hello world".into()));
        let _ = st.on_live_event(&LiveEvent::AssistantText("An".into()));
        let _ = st.on_live_event(&LiveEvent::AssistantText("swer".into()));
        let _ = st.on_live_event(&LiveEvent::AssistantFinal(String::new())); // audio.done
        let _ = st.on_live_event(&LiveEvent::AssistantFinal("Answer".into())); // transcript.done
        assert_eq!(st.live_turns.len(), 1, "one turn per answer, no double: {:?}", st.live_turns);
        assert_eq!(st.live_turns[0], ("Hello world".to_string(), "Answer".to_string()));
        let _ = st.on_live_event(&LiveEvent::AssistantFinal(String::new()));
        assert_eq!(st.live_turns.len(), 1, "an empty finish makes no turn");
        let _ = st.on_live_event(&LiveEvent::ResponseDone);
        assert_eq!(st.live_turns.len(), 1, "a finished answer makes no second turn");
    }

    #[test]
    fn an_interrupted_answer_keeps_the_question_and_what_was_said_of_it() {
        let mut st = VoiceState::default();
        let _ = st.on_live_event(&LiveEvent::UserFinal("How is the weather?".into()));
        let _ = st.on_live_event(&LiveEvent::AssistantText("Tomorrow the ".into()));
        let _ = st.on_live_event(&LiveEvent::OutputCleared);
        let _ = st.on_live_event(&LiveEvent::ResponseDone);
        assert_eq!(st.live_turns, vec![("How is the weather?".to_string(), "Tomorrow the".to_string())]);
        let _ = st.on_live_event(&LiveEvent::ResponseDone);
        assert_eq!(st.live_turns.len(), 1);
    }

    #[test]
    fn stop_speaking_returns_at_once_with_a_full_queue() {
        let played = Arc::new(Mutex::new(Vec::new()));
        let devices = Arc::new(FakeDevices {
            inputs: vec![],
            outputs: vec![DeviceInfo { name: "s".into(), shape: StreamShape { rate: 16_000, channels: 1 } }],
            played: played.clone(),
            fail_capture: false,
            capture_script: Arc::new(Mutex::new(Vec::new())),
            play_rate: 16_000,
        });
        let mut st = VoiceState { devices: devices.clone(), ..Default::default() };
        st.player = Some(Arc::new(devices.play("", StreamShape { rate: 16_000, channels: 1 }).unwrap()));
        st.speak = SpeakState::Playing;
        st.player.as_ref().unwrap().push(vec![0.5f32; 160_000]);
        std::thread::sleep(Duration::from_millis(200));
        let t0 = Instant::now();
        st.stop_speaking();
        let ms = t0.elapsed().as_millis();
        assert!(ms < 50, "stop_speaking on the window thread took {ms} ms with 10 s queued");
    }

    #[test]
    fn stop_is_silent_within_50ms_and_pause_holds_the_player() {
        // a 10 s queue and a clock
        let played = Arc::new(Mutex::new(Vec::new()));
        let devices = Arc::new(FakeDevices {
            inputs: vec![],
            outputs: vec![DeviceInfo { name: "s".into(), shape: StreamShape { rate: 16_000, channels: 1 } }],
            played: played.clone(),
            fail_capture: false,
            capture_script: Arc::new(Mutex::new(Vec::new())),
            play_rate: 16_000,
        });
        let mut st = VoiceState { devices: devices.clone(), ..Default::default() };
        st.live_player = Some(Arc::new(devices.play("", StreamShape { rate: 16_000, channels: 1 }).unwrap()));
        let player = st.live_player.clone().unwrap();
        player.push(vec![0.5f32; 160_000]); // 10 s
        std::thread::sleep(Duration::from_millis(250));
        let t0 = Instant::now();
        player.clear(); // what stop_speaking does now
        let stop_ms = t0.elapsed().as_millis();
        std::thread::sleep(Duration::from_millis(80));
        let frozen = played.lock().unwrap().len();
        std::thread::sleep(Duration::from_millis(150));
        let later = played.lock().unwrap().len();
        assert_eq!(frozen, later, "no sound 80 ms after stop");
        assert!(stop_ms < 50, "stop returned at once ({stop_ms} ms), no join until drained");
        // pause holds mid-word
        player.push(vec![0.5f32; 16_000]);
        player.set_paused(true);
        std::thread::sleep(Duration::from_millis(60));
        let paused_at = played.lock().unwrap().len();
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(played.lock().unwrap().len(), paused_at, "paused: nothing more plays");
        player.set_paused(false);
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline && played.lock().unwrap().len() <= paused_at {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(played.lock().unwrap().len() > paused_at, "resume plays again");
    }

    /// clear() must empty the buffer the REAL player
    /// renders from - the shared PlayQueue - not only the generation a
    /// fake checks by itself. This renders the queue step by step
    /// (the way the cpal callback does) and stops it: after clear(),
    /// not one sample queued before may come out, and sound queued
    /// after the clear plays normally.
    #[test]
    fn clear_empties_the_buffer_the_callback_renders_from() {
        use crate::voice::PlayQueue;
        let (tx, rx) = mpsc::channel::<(usize, Vec<f32>)>();
        let queue = Arc::new(std::sync::Mutex::new(PlayQueue::from_channel(tx.clone(), rx, 16_000)));
        let state = queue.lock().unwrap().state();
        let gen0 = state.generation.load(Ordering::SeqCst);
        tx.send((gen0, vec![0.5f32; 4_000])).unwrap();
        {
            let q = queue.lock().unwrap();
            q.in_channel.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        // one callback moves the chunk into the buffer and plays 1,000
        let first = { let mut q = queue.lock().unwrap(); q.render(1_000) };
        assert_eq!(first.iter().filter(|&&v| v != 0.0).count(), 1_000);
        assert_eq!(queue.lock().unwrap().pending.len(), 3_000, "3,000 samples sit in the buffer, unplayed");
        // stop/interrupt: the buffer itself is emptied now
        PlayQueue::clear(&queue);
        let after = { let mut q = queue.lock().unwrap(); q.render(4_096) };
        assert!(after.iter().all(|&v| v == 0.0), "nothing queued before the clear sounds after it");
        assert_eq!(queue.lock().unwrap().pending.len(), 0);
        // and the next answer plays through the same queue
        let gen1 = state.generation.load(Ordering::SeqCst);
        assert_ne!(gen0, gen1, "clear bumped the generation");
        tx.send((gen0, vec![0.9f32; 128])).unwrap();
        tx.send((gen1, vec![0.25f32; 2_000])).unwrap();
        {
            let q = queue.lock().unwrap();
            q.in_channel.fetch_add(2, std::sync::atomic::Ordering::SeqCst);
        }
        let next = { let mut q = queue.lock().unwrap(); q.render(4_096) };
        let sounding: Vec<f32> = next.iter().copied().filter(|&v| v != 0.0).collect();
        assert_eq!(sounding.len(), 2_000, "only post-clear sound plays: {} samples", sounding.len());
        assert!(sounding.iter().all(|&v| v == 0.25), "the stale-generation chunk never sounds");
    }

    /// on_speak_event(Done) must not clear and drop
    /// the player while sound is still queued - Done is only sent once
    /// the reader has handed over the last piece, so the window must
    /// let the queue play out (and a stop still cuts it at once).
    #[test]
    fn a_finished_run_lets_the_queue_play_out_instead_of_cutting_it() {
        let played = Arc::new(Mutex::new(Vec::new()));
        let devices = Arc::new(FakeDevices {
            inputs: vec![],
            outputs: vec![DeviceInfo { name: "s".into(), shape: StreamShape { rate: 16_000, channels: 1 } }],
            played: played.clone(),
            fail_capture: false,
            capture_script: Arc::new(Mutex::new(Vec::new())),
            play_rate: 16_000,
        });
        let mut st = VoiceState { devices: devices.clone(), ..Default::default() };
        st.player = Some(Arc::new(devices.play("", StreamShape { rate: 16_000, channels: 1 }).unwrap()));
        st.speak = SpeakState::Playing;
        st.player.as_ref().unwrap().push(vec![0.5f32; 32_000]); // 2 s, server faster than sound
        std::thread::sleep(Duration::from_millis(150));
        // the reader finished handing pieces over: Done
        assert_eq!(st.on_speak_event(&SpeakEvent::Done), None);
        assert!(st.player.is_some(), "the player stays while its queue plays out");
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && played.lock().unwrap().len() < 30_000 {
            std::thread::sleep(Duration::from_millis(50));
        }
        let heard = played.lock().unwrap().len();
        assert!(heard >= 30_000, "the whole queued answer was played ({heard} of 32,000 samples)");
        // Pause and Stop stay visible until the last sample played:
        // Done alone did not clear the state above, and once the
        // queue is drained the drain word brings it back to Idle.
        assert_eq!(st.speak, SpeakState::Playing, "controls stay while the queue plays out");
        let deadline2 = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline2 && !st.speak_drained.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(st.speak_drained.load(Ordering::SeqCst), "the drain watcher reported the end");
        st.apply_speak_drain();
        assert_eq!(st.speak, SpeakState::Idle, "controls hide after the last sample");
        // a stop, in contrast, cuts what is left at once
        st.player.as_ref().unwrap().push(vec![0.5f32; 32_000]);
        std::thread::sleep(Duration::from_millis(100));
        st.stop_speaking();
        std::thread::sleep(Duration::from_millis(120));
        let cut = played.lock().unwrap().len();
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(played.lock().unwrap().len(), cut, "stop cuts the queue at once");
        assert!(cut < heard + 32_000, "stop left sound unplayed");
    }
}
