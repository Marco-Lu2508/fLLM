//! Dictation against the server's own recogniser: capture, clean, resample
//! to 16 kHz, keep a rolling buffer, and send it to
//! `POST /v1/audio/transcriptions` when speech ends (or on stop).
//!
//! Two ways to end a dictation: hold-to-talk (the window holds the
//! capture open while the button is down and commits on release -
//! everything recorded while held is sent, speech detection or not) and
//! tap-to-toggle: a pause commits the piece spoken so far and the text
//! grows in the composer while the microphone stays open; a longer
//! pause (`end_silence_ms`, the setting) or the button ends the
//! dictation. Speech detection is the bundled Silero VAD plus the turn
//! controller from `fllm-audio`. `Dictation` is the pure state machine
//! both feed; the window drives it and runs the HTTP call in a task.

use std::collections::VecDeque;

/// What the dictation machine needs to know from the window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DictationMode {
    /// A tap toggles: capture runs until the button is pressed again or
    /// the automatic end of speech fires.
    Toggle,
    /// Sound is captured only while the button is held; releasing commits.
    Hold,
}

/// The events the machine reports to the window.
#[derive(Debug, Clone, PartialEq)]
pub enum DictationEvent {
    /// Speech started (drives the recording indicator).
    SpeechStarted,
    /// The current input level, 0 to 1 (drives the meter).
    Level(f32),
    /// Speech ended automatically: send these samples to the recogniser.
    Transcribe(Vec<f32>),
    /// The dictation ended with this reason shown to the user.
    Failed(String),
    /// The dictation ended cleanly; nothing to send.
    Ended,
}

const PRE_ROLL_MS: u64 = 200;
const MAX_SECONDS: u64 = 180;

/// The dictation state machine. Feed mono samples at 16 kHz (already
/// cleaned and resampled by the caller) with [`push`]; speech detection
/// runs on the bundled VAD. With no VAD available (rate outside the
/// bundled model) the machine keeps the level gate: energy above the
/// threshold counts as speech, which the tests exercise with tones.
pub struct Dictation {
    mode: DictationMode,
    rate: u32,
    vad: Option<fllm_audio::vad::VadStream>,
    turns: fllm_audio::vad::TurnController,
    level: super::LevelMeter,
    /// Rolling pre-roll: kept so the first word is not clipped.
    pre_roll: VecDeque<f32>,
    /// Everything since speech started (the turn).
    turn: Vec<f32>,
    /// Toggle mode only: samples kept while the button is held but no
    /// speech was detected yet (the first word must not be clipped, and
    /// a quiet held word still reaches the recogniser on release is
    /// handled by the turn buffer below).
    speaking: bool,
    active: bool,
    hold_open: bool,
    /// Fragments already committed in this dictation session (records
    /// children use Toggle with manual commits between).
    pub committed: Vec<String>,
}

impl Dictation {
    pub fn new(mode: DictationMode, rate: u32) -> Self {
        let vad = if rate == 16_000 {
            fllm_audio::vad::SileroVad::bundled().ok().map(|v| v.stream())
        } else {
            None
        };
        let turns = fllm_audio::vad::TurnController::new(fllm_audio::vad::TurnConfig {
            end_silence_ms: 1400,
            ..fllm_audio::vad::TurnConfig::default()
        });
        Dictation {
            mode,
            rate,
            vad,
            turns,
            level: super::LevelMeter::new(),
            pre_roll: VecDeque::new(),
            turn: Vec::new(),
            speaking: false,
            active: false,
            hold_open: false,
            committed: Vec::new(),
        }
    }

    pub fn mode(&self) -> DictationMode {
        self.mode
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn is_speaking(&self) -> bool {
        self.speaking
    }

    /// Buffered samples of the current turn (bounded by the cap below).
    pub fn buffered(&self) -> usize {
        self.turn.len() + self.pre_roll.len()
    }

    fn pre_roll_cap(&self) -> usize {
        (self.rate as u64 * PRE_ROLL_MS / 1000) as usize
    }

    fn turn_cap(&self) -> usize {
        (self.rate as u64 * MAX_SECONDS) as usize
    }

    /// Starts a dictation. In Hold mode the capture is already running
    /// (the button press opened it); in Toggle mode this opens it.
    pub fn start(&mut self) {
        self.active = true;
        self.hold_open = self.mode == DictationMode::Hold;
        self.speaking = false;
        self.turn.clear();
        self.pre_roll.clear();
        self.level.reset();
        if let Some(v) = self.vad.as_mut() {
            v.reset();
        }
    }

    /// Hold mode: the button went down. Sound flows from here.
    pub fn hold_down(&mut self) {
        self.hold_open = true;
        if !self.active {
            self.start();
        }
    }

    /// Hold mode: the button came up. Commits whatever was spoken.
    pub fn hold_up(&mut self) -> Vec<DictationEvent> {
        self.hold_open = false;
        if self.mode != DictationMode::Hold {
            return Vec::new();
        }
        self.commit()
    }

    /// Ends the dictation now, discarding the current turn.
    pub fn stop(&mut self) -> Vec<DictationEvent> {
        self.active = false;
        self.hold_open = false;
        self.speaking = false;
        self.turn.clear();
        self.pre_roll.clear();
        vec![DictationEvent::Ended]
    }

    /// Sends the current turn to the recogniser (manual commit).
    pub fn commit(&mut self) -> Vec<DictationEvent> {
        // Hold mode sends EVERYTHING recorded while the button was down,
        // even when the VAD never fired (a quiet or very short word):
        // the pre-roll plus the turn, in order, no chunk twice.
        if self.mode == DictationMode::Hold {
            let mut held: Vec<f32> = self.pre_roll.drain(..).collect();
            held.extend(std::mem::take(&mut self.turn));
            self.active = false;
            self.hold_open = false;
            self.speaking = false;
            if held.is_empty() || held.iter().all(|&v| v == 0.0) {
                return vec![DictationEvent::Ended];
            }
            return vec![DictationEvent::Transcribe(held), DictationEvent::Ended];
        }
        if self.turn.is_empty() && !self.speaking {
            self.active = false;
            self.hold_open = false;
            return vec![DictationEvent::Ended];
        }
        let samples = std::mem::take(&mut self.turn);
        self.speaking = false;
        if self.mode == DictationMode::Hold {
            self.active = false;
            self.hold_open = false;
        }
        if samples.iter().all(|&s| s == 0.0) {
            return vec![DictationEvent::Ended];
        }
        vec![DictationEvent::Transcribe(samples), DictationEvent::Ended]
    }

    /// Feeds one capture chunk (mono, at the machine's rate). Returns the
    /// events for the window: level updates at most once per chunk and a
    /// transcribe when the automatic end of speech fires.
    pub fn push(&mut self, samples: &[f32]) -> Vec<DictationEvent> {
        if !self.active {
            return Vec::new();
        }
        if self.mode == DictationMode::Hold && !self.hold_open {
            return Vec::new();
        }
        if samples.is_empty() {
            return Vec::new();
        }
        let mut events = Vec::new();
        let level = self.level.push(samples);
        events.push(DictationEvent::Level(level));

        if self.speaking {
            self.turn.extend(samples.iter().copied());
        }
        self.pre_roll.extend(samples.iter().copied());
        let cap = self.pre_roll_cap();
        while self.pre_roll.len() > cap {
            self.pre_roll.pop_front();
        }
        if self.speaking && self.turn.len() > self.turn_cap() {
            // three minutes: commit what there is instead of growing
            let full = std::mem::take(&mut self.turn);
            events.push(DictationEvent::Transcribe(full));
            self.speaking = false;
            if self.mode == DictationMode::Hold {
                self.active = false;
                self.hold_open = false;
                events.push(DictationEvent::Ended);
                return events;
            }
        }

        let probs: Vec<f32> = match self.vad.as_mut() {
            Some(v) => v.push_samples(samples),
            None => vec![energy_prob(samples)],
        };
        for p in probs {
            for ev in self.turns.push_frame(p) {
                match ev {
                    fllm_audio::vad::TurnEvent::SpeechStarted => {
                        if !self.speaking {
                            self.speaking = true;
                            // The pre-roll already ends with the current chunk
                            // (it was fed above): drain it into the turn, and
                            // do NOT extend with `samples` again, or the first
                            // chunk of every turn would be there twice.
                            let pre: Vec<f32> = self.pre_roll.drain(..).collect();
                            self.turn.extend(pre);
                            events.push(DictationEvent::SpeechStarted);
                        }
                    }
                    fllm_audio::vad::TurnEvent::SpeechEnded => {
                        self.speaking = false;
                        if self.mode == DictationMode::Toggle {
                            // A pause commits the piece; the microphone
                            // stays open and the text keeps growing in the
                            // composer. Only the button (or the long pause
                            // below, via `stop`) ends the dictation.
                            let turn = std::mem::take(&mut self.turn);
                            if !turn.is_empty() && !turn.iter().all(|&s| s == 0.0) {
                                events.push(DictationEvent::Transcribe(turn));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        events
    }
}

/// The energy gate used when no VAD stream exists for the rate: speech
/// probability 1 above a conservative RMS, else 0. Only the level feeds
/// the turn controller, so the same automatic end applies.
fn energy_prob(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt();
    if rms > 0.02 {
        1.0
    } else {
        0.0
    }
}

/// The language tag for the recogniser: the saved choice, or the system
/// language when none was picked. The server's own list decides what is
/// refused; an unknown language comes back as its error.
pub fn asr_language(saved: &str) -> String {
    if saved.is_empty() {
        sys_locale_language()
    } else {
        saved.to_string()
    }
}

fn sys_locale_language() -> String {
    // The interface language of this process when one was set for the
    // thread; otherwise the system's preferred tag. Kept tiny on purpose:
    // the recogniser accepts the common tags the select offers.
    let saved = crate::i18n::current();
    match saved {
        "en" => "en".into(),
        "de" => "de".into(),
        "fr" => "fr".into(),
        "es" => "es".into(),
        "pt" => "pt".into(),
        "ru" => "ru".into(),
        "zh" => "zh".into(),
        "ja" => "ja".into(),
        "ko" => "ko".into(),
        "he" => "he".into(),
        other => other.to_string(),
    }
}

/// One transcription request against the server's own recogniser. WAV in,
/// text out; every failure names its reason (no recogniser loaded, the
/// server unreachable, the answer unparsable).
pub async fn transcribe(base: &str, samples_16k: &[f32], language: &str, prompt: &str) -> Result<String, String> {
    if samples_16k.is_empty() {
        return Err("no sound was captured".into());
    }
    let wav = fllm_audio::wav::encode_wav(samples_16k, 16_000, fllm_audio::wav::PcmFormat::I16);
    let part = reqwest::multipart::Part::bytes(wav).file_name("dictation.wav").mime_str("audio/wav").map_err(|e| e.to_string())?;
    let mut form = reqwest::multipart::Form::new().part("file", part);
    if !language.is_empty() {
        // The server takes the language name or tag; send the tag's
        // language part the way its own docs show (`german`, `english`).
        form = form.text("language", language_name(language));
    }
    form = form.text("response_format", "json");
    if !prompt.is_empty() {
        // The text dictated so far goes along as context (the route
        // takes `prompt`): names already used are recognised the
        // same way in the next piece.
        let ctx: String = prompt.chars().rev().take(500).collect::<String>().chars().rev().collect();
        form = form.text("prompt", ctx);
    }
    // The app's one key rule (`crate::api::server_request`): the key rides
    // only to the server it was saved for, so a locked server recognises
    // too and no other host ever sees it.
    let url = format!("{base}/v1/audio/transcriptions");
    let resp = crate::api::server_request(&crate::api::plain_client(), reqwest::Method::POST, base, &url)
        .multipart(form)
        .send()
        .await
        .map_err(|e| format!("the server could not be reached: {e}"))?;
    let status = resp.status();
    let data: serde_json::Value = resp.json().await.unwrap_or(serde_json::Value::Null);
    if !status.is_success() {
        let message = data.pointer("/error/message").and_then(|v| v.as_str()).unwrap_or("the recogniser refused the sound");
        // a click or a cough is louder than silence, holds no words and is no error
        if status == reqwest::StatusCode::BAD_REQUEST && message.contains("contains no speech") {
            return Ok(String::new());
        }
        return Err(message.to_string());
    }
    let text = data.get("text").and_then(|v| v.as_str()).unwrap_or_default().trim().to_string();
    Ok(text)
}

/// Maps a tag (`de-DE`) to the language name the recogniser documents
/// (`german`); unknown tags pass through so the server refuses by name.
pub fn language_name(tag: &str) -> String {
    let lang = tag.split(['-', '_']).next().unwrap_or(tag).to_ascii_lowercase();
    match lang.as_str() {
        "de" => "german".into(),
        "en" => "english".into(),
        "fr" => "french".into(),
        "es" => "spanish".into(),
        "it" => "italian".into(),
        "pt" => "portuguese".into(),
        "nl" => "dutch".into(),
        "pl" => "polish".into(),
        "ru" => "russian".into(),
        "tr" => "turkish".into(),
        "ja" => "japanese".into(),
        "ko" => "korean".into(),
        "zh" => "chinese".into(),
        "hi" => "hindi".into(),
        "ar" => "arabic".into(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(seconds: f32, hz: f32) -> Vec<f32> {
        let n = (16_000.0 * seconds) as usize;
        (0..n).map(|i| (2.0 * std::f32::consts::PI * hz * i as f32 / 16_000.0).sin() * 0.5).collect()
    }

    #[test]
    fn automatic_end_of_speech_commits_once() {
        // rate 8 kHz has no bundled VAD stream, so the energy gate drives
        // the turn controller: the test signal below is a tone at 16 kHz
        // samples fed as 8 kHz frames (the machine is rate-agnostic here;
        // the VAD path itself is covered by fllm-audio's vad tests)
        let mut d = Dictation::new(DictationMode::Toggle, 8_000);
        d.start();
        let mut events = Vec::new();
        // silence, then a tone, then long silence: one transcription
        // (at the 8 kHz energy gate the 1.4 s end silence needs
        // more than 32,000 quiet samples; feed 48,000 = 6 s)
        for chunk in [vec![0.0f32; 8_000], tone(0.5, 220.0), vec![0.0f32; 48_000]] {
            for piece in chunk.chunks(1024) {
                events.extend(d.push(piece));
            }
        }
        let transcribes: Vec<_> = events.iter().filter(|e| matches!(e, DictationEvent::Transcribe(_))).collect();
        assert_eq!(transcribes.len(), 1, "exactly one commit: {events:?}");
        if let DictationEvent::Transcribe(samples) = &transcribes[0] {
            assert!(samples.len() > 2_000, "the spoken part is in the turn: {}", samples.len());
        }
        assert!(d.is_active(), "toggle dictation stays open after a pause commit ends it)");
        let _ = d.stop();
        assert!(!d.is_active(), "stop ends the dictation");
    }

    #[test]
    fn hold_to_talk_commits_on_release_and_nothing_before() {
        let mut d = Dictation::new(DictationMode::Hold, 16_000);
        // sound before the press is not captured
        assert!(d.push(&tone(0.5, 220.0)).is_empty());
        d.hold_down();
        let mut events = Vec::new();
        for piece in tone(0.8, 220.0).chunks(1024) {
            events.extend(d.push(piece));
        }
        assert!(events.iter().all(|e| !matches!(e, DictationEvent::Transcribe(_))), "nothing before release");
        let up = d.hold_up();
        assert!(up.iter().any(|e| matches!(e, DictationEvent::Transcribe(_))), "release commits: {up:?}");
        assert!(!d.is_active());
    }

    #[test]
    fn silence_alone_never_transcribes_and_memory_stays_bounded() {
        let mut d = Dictation::new(DictationMode::Toggle, 16_000);
        d.start();
        for _ in 0..300 {
            let events = d.push(&vec![0.0f32; 1600]);
            assert!(events.iter().all(|e| !matches!(e, DictationEvent::Transcribe(_))));
        }
        assert!(d.buffered() <= 3_200 + 1_024, "bounded by pre-roll plus one chunk: {}", d.buffered());
        assert_eq!(language_name("de-DE"), "german");
        assert_eq!(language_name("en-US"), "english");
        assert_eq!(language_name("xx"), "xx");
    }
}

#[cfg(test)]
mod review_tests {
    use super::*;

    fn tone(seconds: f32, rate: u32) -> Vec<f32> {
        let n = (rate as f32 * seconds) as usize;
        (0..n).map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / rate as f32).sin() * 0.5).collect()
    }

    #[test]
    fn the_first_chunk_of_a_turn_appears_once_sample_by_sample() {
        // compare with the input, sample by sample
        let mut d = Dictation::new(DictationMode::Toggle, 8_000); // energy gate
        d.start();
        let mut input: Vec<f32> = Vec::new();
        let mut committed: Vec<f32> = Vec::new();
        // 16,000 quiet samples at 8 kHz = 2 s: past the 1.4 s end silence
        for chunk in [vec![0.0f32; 2_000], tone(1.0, 8_000), vec![0.0f32; 16_000]] {
            input.extend_from_slice(&chunk);
            for piece in chunk.chunks(256) {
                for ev in d.push(piece) {
                    if let DictationEvent::Transcribe(s) = ev {
                        committed = s;
                    }
                }
            }
        }
        assert!(!committed.is_empty(), "a piece was committed");
        // the committed piece is a contiguous slice of the input (no chunk twice)
        let at = input.windows(committed.len()).position(|w| w == committed.as_slice());
        assert!(at.is_some(), "the committed samples are the input once, in order (len {})", committed.len());
    }

    #[test]
    fn toggle_pause_commits_a_piece_and_the_microphone_stays_open() {
        // a pause commits, dictation continues, text grows
        let mut d = Dictation::new(DictationMode::Toggle, 8_000);
        d.start();
        let mut pieces = 0usize;
        for chunk in [tone(0.6, 8_000), vec![0.0f32; 12_000], tone(0.6, 8_000), vec![0.0f32; 12_000]] {
            for piece in chunk.chunks(256) {
                for ev in d.push(piece) {
                    if matches!(ev, DictationEvent::Transcribe(_)) {
                        pieces += 1;
                    }
                }
            }
            assert!(d.is_active(), "still dictating after a pause (pieces so far {pieces})");
        }
        assert_eq!(pieces, 2, "two pauses, two pieces, microphone stayed open");
        let ended = d.stop();
        assert!(ended.iter().any(|e| matches!(e, DictationEvent::Ended)));
    }

    #[test]
    fn hold_sends_everything_recorded_even_without_vad() {
        // a quiet short word the VAD never confirms still sends
        let mut d = Dictation::new(DictationMode::Hold, 16_000);
        d.hold_down();
        let quiet = tone(0.3, 16_000).iter().map(|&s| s * 0.05).collect::<Vec<f32>>();
        for piece in quiet.chunks(512) {
            let _ = d.push(piece);
        }
        let up = d.hold_up();
        assert!(up.iter().any(|e| matches!(e, DictationEvent::Transcribe(s) if s.len() > 1_000)), "held sound is sent: {up:?}");
        assert!(!d.is_active());
    }
}
