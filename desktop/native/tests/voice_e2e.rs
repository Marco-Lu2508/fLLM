//! Point 15/16 harness: real speech through the window.
//!
//! The speech files are made by the server's own voice (`/v1/audio/speech`
//! with known German and English sentences) and recognised again through
//! the fake microphone: the window dictation leg feeds the recorded
//! samples through `Message::DictationChunk` and compares the recognised
//! text word by word (word error rate), first and last word included.
//! The live leg opens the real socket, sends the recorded speech as
//! microphone sound, and records what the player renders; that rendered
//! sound is recognised again and must read back as the answer.
//!
//! Gated on FLLM_E2E_VOICE_URL (a server with ASR + chat + TTS loaded):
//!   FLLM_E2E_VOICE_URL=http://127.0.0.1:PORT cargo test --test all voice_e2e -- --nocapture
//! Without it the test says so and passes (the unit legs run everywhere).

use fllm_app::api::ModelInfo;
use fllm_app::app::{App, Message, View};
use fllm_app::store::Store;
use fllm_app::voice::asr::transcribe;
use fllm_app::voice::{CaptureEvent, CaptureHandle, DeviceInfo, Devices, PlayerHandle, StreamShape};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

const EN_SENTENCE: &str = "The quick brown fox jumps over the lazy dog near the river bank.";
const DE_SENTENCE: &str = "Der schnelle braune Fuchs springt über den faulen Hund am Flussufer.";

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

/// Word error rate: Levenshtein over words, divided by the reference length.
fn wer(reference: &str, heard: &str) -> f64 {
    let r = words(reference);
    let h = words(heard);
    if r.is_empty() {
        return 0.0;
    }
    let mut prev: Vec<usize> = (0..=h.len()).collect();
    for (i, rw) in r.iter().enumerate() {
        let mut cur = vec![i + 1];
        for (j, hw) in h.iter().enumerate() {
            let cost = if rw == hw { 0 } else { 1 };
            cur.push((prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost));
        }
        prev = cur;
    }
    prev[h.len()] as f64 / r.len() as f64
}

/// The harness devices: scripted microphone (recorded speech in chunks,
/// with pauses), recording speaker.
struct HarnessDevices {
    played: Arc<Mutex<Vec<f32>>>,
    script: Arc<Mutex<Vec<Vec<f32>>>>,
}

impl Devices for HarnessDevices {
    fn inputs(&self) -> Vec<DeviceInfo> {
        vec![DeviceInfo { name: "harness mic".into(), shape: StreamShape { rate: 16_000, channels: 1 } }]
    }
    fn outputs(&self) -> Vec<DeviceInfo> {
        vec![DeviceInfo { name: "harness speaker".into(), shape: StreamShape { rate: 24_000, channels: 1 } }]
    }
    fn capture(&self, _name: &str, sink: mpsc::Sender<CaptureEvent>) -> Result<CaptureHandle, String> {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_t = stop.clone();
        let script = self.script.clone();
        let thread = std::thread::spawn(move || loop {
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
                None => std::thread::sleep(Duration::from_millis(5)),
            }
        });
        Ok(CaptureHandle { stop, thread: Some(thread), shape: StreamShape { rate: 16_000, channels: 1 }, device: "harness mic".into() })
    }
    fn play(&self, _name: &str, shape: StreamShape) -> Result<PlayerHandle, String> {
        // The same shared queue and render step as the real player
        // clocked here on a timer, exactly like the fake in
        // voice_app.rs. Queued sound is what this records as played.
        let (tx, rx) = mpsc::channel::<(usize, Vec<f32>)>();
        let queue = Arc::new(Mutex::new(fllm_app::voice::PlayQueue::from_channel(tx.clone(), rx, shape.rate as usize)));
        let fllm_app::voice::QueueState { generation, paused, rendered, queued, open } = queue.lock().unwrap().state();
        let queue_tx = tx;
        let played = self.played.clone();
        let queue_thread = queue.clone();
        let open_thread = open.clone();
        let thread = std::thread::spawn(move || {
            loop {
                let mono = {
                    let mut q = queue_thread.lock().unwrap_or_else(|e| e.into_inner());
                    q.render(4096)
                };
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
                std::thread::sleep(Duration::from_millis(2));
            }
            true
        });
        Ok(PlayerHandle { queue, tx: Some(queue_tx), thread: Some(thread), shape, device: "harness speaker".into(), rendered, open, paused, generation, queued })
    }
}

fn chunks_of(samples: &[f32], ms: usize) -> Vec<Vec<f32>> {
    let n = 16_000 * ms / 1000;
    samples.chunks(n.max(1)).map(|c| c.to_vec()).collect()
}

fn app_with_harness(base: &str, devices: Arc<HarnessDevices>) -> (App, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chats.json");
    Store::default().save(&path).unwrap();
    let (mut app, _t) = App::with(base.into(), path);
    let mut info = ModelInfo::new("m", 8192);
    info.speech.asr_loaded = true;
    info.speech.tts_loaded = true;
    info.speech.voices = vec!["serena".into()];
    let _ = app.update(Message::Connected(Ok(info)));
    app.set_voice_devices(devices);
    (app, dir)
}

/// Drives the window until `done` holds or the budget runs out. Tasks the
/// window returns (transcription, the live socket pump) run as real tokio
/// tasks whose messages are fed back through `update` - the same loop
/// iced runs, minus the drawing.
async fn drive_until<F: Fn(&App) -> bool>(app: &mut App, done: F, budget: Duration) -> bool {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Message>();
    let mut pumped: Vec<tokio::task::JoinHandle<()>> = Vec::new();
    let start = Instant::now();
    loop {
        if done(app) {
            return true;
        }
        if start.elapsed() > budget {
            return done(app);
        }
        // capture pump (the Tick of the window)
        let mut tasks: Vec<iced::Task<Message>> = Vec::new();
        if app.voice_state().capture.is_some() {
            if app.page() == View::Live {
                if let Some(reason) = app.voice_state_mut().poll_live_capture() {
                    eprintln!("capture failed: {reason}");
                }
            } else {
                for outcome in app.voice_state_mut().poll_capture() {
                    if let fllm_app::voice_app::CaptureOutcome::Dictation(ev) = outcome {
                        tasks.push(app.apply_dictation_events(vec![ev]));
                    }
                }
            }
        }
        for task in tasks {
            spawn_task(task, tx.clone(), &mut pumped);
        }
        for task in app.take_harness_tasks() {
            spawn_task(task, tx.clone(), &mut pumped);
        }
        // one message per poll round (the window does the same per event burst)
        if let Ok(Some(msg)) = tokio::time::timeout(Duration::from_millis(30), rx.recv()).await {
            let next = app.update(msg);
            spawn_task(next, tx.clone(), &mut pumped);
        }
    }
}

fn spawn_task(task: iced::Task<Message>, tx: tokio::sync::mpsc::UnboundedSender<Message>, pumped: &mut Vec<tokio::task::JoinHandle<()>>) {
    use futures::StreamExt as _;
    let Some(mut stream) = iced_runtime::task::into_stream(task) else { return };
    pumped.push(tokio::spawn(async move {
        while let Some(action) = stream.next().await {
            if let iced_runtime::Action::Output(msg) = action {
                if tx.send(msg).is_err() {
                    break;
                }
            }
        }
    }));
}


/// Makes the speech the harness speaks: the server's own voice says the
/// known sentences (English and German), recorded at 24 kHz and
/// resampled to the 16 kHz the microphone path uses.
async fn make_speech(base: &str, text: &str, language: &str) -> Vec<f32> {
    let cancel = Arc::new(AtomicBool::new(false));
    let pcm24 = fllm_app::voice::tts::synthesize_sentence(base, text, "serena", language, 1.0, &cancel)
        .await
        .unwrap_or_else(|e| panic!("the server voice must speak {language:?}: {e}"));
    assert!(!pcm24.is_empty(), "the voice sent sound for {language}");
    fllm_audio::resample::resample(&pcm24, 24_000, 16_000).expect("24k to 16k")
}

#[tokio::test]
async fn recorded_speech_through_the_window_dictation() {
    let Ok(base) = std::env::var("FLLM_E2E_VOICE_URL") else {
        eprintln!("voice_e2e: FLLM_E2E_VOICE_URL not set, skipping the live legs");
        return;
    };
    for (tag, sentence, lang) in [("en", EN_SENTENCE, "english"), ("de", DE_SENTENCE, "german")] {
        let speech = make_speech(&base, sentence, lang).await;
        eprintln!("{tag}: made {} samples of speech", speech.len());

        // word error rate of the recogniser itself on the raw recording
        let direct = transcribe(&base, &speech, lang, "").await.expect("direct transcription");
        let direct_wer = wer(sentence, &direct);
        eprintln!("{tag} direct: {direct:?} WER {direct_wer:.2}");
        assert!(direct_wer <= 0.35, "{tag} direct WER {direct_wer:.2} for {direct:?}");

        // through the window: fake microphone script with pauses, the
        // toggle dictation, text growing in the composer
        let played = Arc::new(Mutex::new(Vec::new()));
        let mut script = chunks_of(&speech, 64);
        // trailing silence ends the turn; the pause-commit behaviour
        // itself is pinned by the unit test in voice/asr.rs
        script.push(vec![0.0f32; 24_000]);
        let devices = Arc::new(HarnessDevices { played: played.clone(), script: Arc::new(Mutex::new(script)) });
        let (mut app, _dir) = app_with_harness(&base, devices);
        let _ = app.update(Message::DictateToggle);
        assert!(app.voice_state().dictating, "{tag}: dictation started");
        let base_owned = base.clone();
        let sentence_owned = sentence.to_string();
        let ok = drive_until(&mut app, |a| {
            let t = a.composer_text();
            !t.trim().is_empty() && words(&t).len() >= 4
        }, Duration::from_secs(120)).await;
        assert!(ok, "{tag}: text grew in the composer (toast: {:?})", app.toast());
        let heard = app.composer_text();
        let _ = base_owned;
        let w = wer(&sentence_owned, &heard);
        eprintln!("{tag} window: {heard:?} WER {w:.2}");
        assert!(w <= 0.30, "{tag} window WER {w:.2} for {heard:?} (want {sentence_owned:?})");
        let first = words(&sentence_owned).first().cloned();
        let last = words(&sentence_owned).last().cloned();
        let heard_words = words(&heard);
        assert_eq!(heard_words.first(), first.as_ref(), "{tag}: first word survives");
        assert_eq!(heard_words.last(), last.as_ref(), "{tag}: last word survives");
        let _ = app.update(Message::DictateToggle);
    }
}

#[tokio::test]
async fn recorded_speech_through_the_live_conversation() {
    let Ok(base) = std::env::var("FLLM_E2E_VOICE_URL") else {
        eprintln!("voice_e2e: FLLM_E2E_VOICE_URL not set, skipping the live legs");
        return;
    };
    let speech = make_speech(&base, EN_SENTENCE, "english").await;
    let played = Arc::new(Mutex::new(Vec::new()));
    let script = Arc::new(Mutex::new({
        let mut s = chunks_of(&speech, 64);
        s.push(vec![0.0f32; 32_000]);
        s
    }));
    let devices = Arc::new(HarnessDevices { played: played.clone(), script });
    let (mut app, _dir) = app_with_harness(&base, devices);
    let task = app.update(Message::LiveOpen);
    // spawn the pump for good: drive_until feeds its messages back
    app.seed_pump(task);
    assert_eq!(app.page(), View::Live);
    let ok = drive_until(&mut app, |a| {
        a.voice_state().live_turns.iter().any(|(_, reply)| !reply.trim().is_empty())
    }, Duration::from_secs(180)).await;
    assert!(ok, "live: an answer turn arrived (state {:?}, toast {:?})", app.voice_state().live_state, app.toast());
    let (user, reply) = app.voice_state().live_turns.last().cloned().unwrap();
    eprintln!("live user: {user:?}");
    eprintln!("live answer: {reply:?}");
    assert!(wer(EN_SENTENCE, &user) <= 0.5, "live user transcript WER for {user:?}");
    // the rendered sound is the answer: recognise it again
    tokio::time::sleep(Duration::from_secs(2)).await;
    let rendered = played.lock().map(|g| g.clone()).unwrap_or_default();
    eprintln!("live rendered: {} samples at the player rate", rendered.len());
    assert!(!rendered.is_empty(), "live: the player rendered sound (the delta field)");
    let rate = app.voice_state().live_player.as_ref().map(|p| p.shape.rate).unwrap_or(24_000);
    let at16 = if rate == 16_000 { rendered.clone() } else { fllm_audio::resample::resample(&rendered, rate, 16_000).expect("to 16k") };
    let heard = transcribe(&base, &at16, "english", "").await.unwrap_or_default();
    let w = wer(&reply, &heard);
    eprintln!("live answer recognised again: {heard:?} WER {w:.2}");
    assert!(w <= 0.6, "rendered answer recognisable (WER {w:.2})");
    // interrupt, speak again is a state question here: interrupt keeps the player
    let _ = app.update(Message::LiveInterrupt);
    assert!(app.voice_state().live_player.is_some(), "live: the player survives Interrupt");
    let _ = app.update(Message::LiveClose);
    assert_eq!(app.page(), View::Chat);
    let saved: Vec<String> = (0..app.message_count()).filter_map(|i| app.message_text(i).map(str::to_string)).collect();
    assert!(saved.iter().any(|t| t == &user), "live: the conversation is a saved chat: {saved:?}");
}
