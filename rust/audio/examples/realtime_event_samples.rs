//! Emits one sample of every server event kind this crate can produce, as
//! JSON lines, for validation against the official OpenAI client models
//! (`scripts/verify_realtime_events.py`).
//! Usage: cargo run -p fllm-audio --example realtime_event_samples > samples.jsonl

use fllm_audio::realtime::*;
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Rec {
    stt_jobs: Vec<JobId>,
    llm_jobs: Vec<JobId>,
    tts_jobs: Vec<JobId>,
}
struct Stt(Arc<Mutex<Rec>>);
impl SpeechToText for Stt {
    fn start(&mut self, job: JobId, _s: &[f32], _c: &CancelToken) -> fllm_audio::Result<()> {
        self.0.lock().unwrap().stt_jobs.push(job);
        Ok(())
    }
}
struct Llm(Arc<Mutex<Rec>>);
impl LanguageModel for Llm {
    fn start(&mut self, job: JobId, _h: &[ConversationItem], _o: Option<&ResponseOverrides>, _c: &CancelToken) -> fllm_audio::Result<()> {
        self.0.lock().unwrap().llm_jobs.push(job);
        Ok(())
    }
}
struct Tts(Arc<Mutex<Rec>>);
impl TextToSpeech for Tts {
    fn start(&mut self, job: JobId, _t: &str, _c: &CancelToken) -> fllm_audio::Result<()> {
        self.0.lock().unwrap().tts_jobs.push(job);
        Ok(())
    }
}

fn main() {
    let mut out: Vec<serde_json::Value> = Vec::new();
    let mut n = 0u64;
    macro_rules! emit {
        ($evs:expr) => {
            for e in $evs {
                n += 1;
                out.push(e.to_json(&format!("evt_sample_{n}")));
            }
        };
    }
    let rec = Arc::new(Mutex::new(Rec::default()));
    let mut s = RealtimeSession::new(Stt(rec.clone()), Llm(rec.clone()), Tts(rec.clone()), SessionConfig::default());
    emit!(s.session_created());
    emit!(s.handle_client_event(ClientEvent::SessionUpdate {
        session: serde_json::json!({"instructions": "be brief"})
    }));
    // Full turn with text + function call pieces.
    for _ in 0..5 {
        emit!(s.push_frame(0.9, &[0.0; 768]));
    }
    for _ in 0..20 {
        emit!(s.push_frame(0.1, &[0.0; 768]));
    }
    // Bounded drain: deliver snapshot jobs only (speculation may start new
    // jobs; those are drained in the next pass, at most 4 passes total).
    let mut delivered: Vec<JobId> = Vec::new();
    for _pass in 0..4 {
        let stt_jobs: Vec<JobId> = rec.lock().unwrap().stt_jobs.iter().cloned().filter(|j| !delivered.contains(j)).collect();
        let llm_jobs: Vec<JobId> = rec.lock().unwrap().llm_jobs.iter().cloned().filter(|j| !delivered.contains(j)).collect();
        let tts_jobs: Vec<JobId> = rec.lock().unwrap().tts_jobs.iter().cloned().filter(|j| !delivered.contains(j)).collect();
        if stt_jobs.is_empty() && llm_jobs.is_empty() && tts_jobs.is_empty() {
            break;
        }
        for j in &stt_jobs {
            delivered.push(*j);
            emit!(s.deliver_stt_delta(*j, "hello"));
            emit!(s.deliver_finished(*j));
        }
        for j in &llm_jobs {
            delivered.push(*j);
            emit!(s.deliver_llm_chunk(*j, LlmChunk::Text("hi there. ".into())));
            emit!(s.deliver_llm_chunk(
                *j,
                LlmChunk::FunctionCall { call_id: "call_1".into(), name: "book".into(), arguments: "{\"x\":1}".into() }
            ));
            emit!(s.deliver_finished(*j));
        }
        for j in &tts_jobs {
            delivered.push(*j);
            emit!(s.deliver_tts_audio(*j, &vec![0.1; 2400]));
            emit!(s.deliver_finished(*j));
        }
    }
    // Interruption path on a second session (output_audio_buffer.cleared while playing).
    emit!(s.handle_client_event(ClientEvent::OutputAudioClear));
    // input_audio_buffer.cleared, item added/deleted/truncated.
    emit!(s.handle_client_event(ClientEvent::InputAudioClear));
    let item = ConversationItem::message("msg_x", "user", vec![ItemContent::InputText { text: "hi".into() }]);
    emit!(s.handle_client_event(ClientEvent::ConversationItemCreate { item }));
    emit!(s.handle_client_event(ClientEvent::ConversationItemTruncate {
        item_id: "msg_x".into(),
        content_index: 0,
        audio_end_ms: 100
    }));
    emit!(s.handle_client_event(ClientEvent::ConversationItemDelete { item_id: "msg_x".into() }));
    // Text-only turn (output_text delta/done) on a text session.
    {
        let rec2 = Arc::new(Mutex::new(Rec::default()));
        let mut st = RealtimeSession::new(
            Stt(rec2.clone()),
            Llm(rec2.clone()),
            Tts(rec2.clone()),
            SessionConfig { output_modalities: vec!["text".into()], speculative_turns: false, ..Default::default() },
        );
        emit!(st.handle_client_event(ClientEvent::ConversationItemCreate {
            item: ConversationItem::message("u1", "user", vec![ItemContent::InputText { text: "hello".into() }])
        }));
        emit!(st.handle_client_event(ClientEvent::ResponseCreate { response: None }));
        let job = rec2.lock().unwrap().llm_jobs.last().copied().unwrap();
        emit!(st.deliver_llm_chunk(job, LlmChunk::Text("hi there".into())));
        emit!(st.deliver_finished(job));
        emit!(st.handle_client_event(ClientEvent::ConversationItemRetrieve { item_id: "u1".into() }));
    }
    // Error event via bad audio append.
    emit!(s.handle_client_event(ClientEvent::InputAudioAppend { audio: "!!!not-base64!!!".into() }));
    for line in out {
        println!("{line}");
    }
}
