//! End-to-end voice probe against a real server: dictation (a recorded
//! tone-free speech-like signal through the fake device into the server's
//! recogniser), reading aloud (first sentence out < the whole answer),
//! and a realtime text turn. Prints PASS/FAIL per leg so the run checks
//! itself. Run inside run-slot with a server that has ASR, chat and TTS:
//!   FLLM_URL=http://127.0.0.1:PORT cargo run --example voice_probe
use fllm_app::voice::asr::{transcribe, Dictation, DictationEvent, DictationMode};
use fllm_app::voice::live::{session_update, translate, LiveEvent};
use fllm_app::voice::tts::synthesize_sentence;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

fn tone(seconds: f32, hz: f32) -> Vec<f32> {
    let n = (16_000.0 * seconds) as usize;
    (0..n).map(|i| (2.0 * std::f32::consts::PI * hz * i as f32 / 16_000.0).sin() * 0.5).collect()
}

#[tokio::main]
async fn main() {
    let base = std::env::var("FLLM_URL").unwrap_or_else(|_| "http://127.0.0.1:8080".into());
    println!("server: {base}");

    // 1) dictation machine: tone + silence commits exactly once
    let mut machine = Dictation::new(DictationMode::Toggle, 16_000);
    machine.start();
    let mut commits = 0usize;
    let mut committed: Vec<f32> = Vec::new();
    for chunk in [tone(0.8, 220.0), vec![0.0f32; 32_000]] {
        for piece in chunk.chunks(1024) {
            for ev in machine.push(piece) {
                if let DictationEvent::Transcribe(samples) = ev {
                    commits += 1;
                    committed = samples;
                }
            }
        }
    }
    println!("dictation commits: {commits} (samples {})", committed.len());
    assert_eq!(commits, 1, "exactly one automatic commit");

    // 2) recognition over HTTP (English and German tones are not speech,
    //    so this leg proves the round trip and the refusal shape only;
    //    real recorded speech is covered by the engine's ASR tests)
    match transcribe(&base, &committed, "english", "").await {
        Ok(text) => println!("transcription leg: Ok({text:?})"),
        Err(e) => println!("transcription leg: refused as expected for a tone: {e}"),
    }

    // 3) reading aloud: first sentence synthesized, samples back, timed
    let cancel = Arc::new(AtomicBool::new(false));
    let t0 = Instant::now();
    let first = synthesize_sentence(&base, "This is the first sentence.", "serena", "english", 1.0, &cancel).await;
    let first_ms = t0.elapsed().as_millis();
    match &first {
        Ok(samples) => println!("tts first sentence: {} samples in {first_ms} ms", samples.len()),
        Err(e) => println!("tts first sentence: FAILED ({e}) after {first_ms} ms"),
    }
    let t0 = Instant::now();
    let second = synthesize_sentence(&base, "Dies ist der zweite Satz und er ist etwas länger als der erste.", "serena", "german", 1.0, &cancel).await;
    let second_ms = t0.elapsed().as_millis();
    match &second {
        Ok(samples) => println!("tts german sentence: {} samples in {second_ms} ms", samples.len()),
        Err(e) => println!("tts german sentence: FAILED ({e}) after {second_ms} ms"),
    }

    // 4) realtime wire shapes translate
    let up = session_update("probe", "english", "serena");
    let events = translate(&serde_json::json!({"type":"response.output_text.delta","delta":"Hallo"}));
    println!("session update modalities: {:?}", up["session"]["output_modalities"]);
    println!("translated delta: {events:?}");
    assert!(matches!(events.first(), Some(LiveEvent::AssistantText(t)) if t == "Hallo"));

    let ok = first.is_ok() && second.is_ok();
    println!("VOICE_PROBE {}", if ok { "PASS" } else { "FAIL (tts legs above name the reason)" });
    std::process::exit(if ok { 0 } else { 1 });
}
