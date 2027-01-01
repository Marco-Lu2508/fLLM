//! The live conversation view's engine side: a WebSocket client for the
//! server's `/v1/realtime` route. The server owns the turns (VAD,
//! recognition, the language model, the voice); this module owns the
//! socket, the microphone and speaker around it, and the state the
//! window draws (listening, thinking, speaking).
//!
//! Reconnect: when the socket ends (server restarted, network lost), the
//! client reconnects with backoff and replays the session update; the
//! conversation history the window keeps is saved as a normal chat, so a
//! lost connection loses at most the turn in flight.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// The conversation state the window shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveState {
    /// The microphone is open and the server is listening for speech.
    Listening,
    /// The user finished speaking; the answer is being thought.
    Thinking,
    /// The answer is being played.
    Speaking,
    /// Muted by the user: the microphone sends nothing.
    Muted,
    /// Reconnecting after a lost connection.
    Reconnecting,
    /// The conversation ended (window closed it or the server refused).
    Ended,
}

impl LiveState {
    pub fn label_key(&self) -> &'static str {
        match self {
            LiveState::Listening => "Listening…",
            LiveState::Thinking => "Thinking…",
            LiveState::Speaking => "Speaking…",
            LiveState::Muted => "Muted",
            LiveState::Reconnecting => "Reconnecting…",
            LiveState::Ended => "Conversation ended",
        }
    }
}

/// What the socket reports to the window.
#[derive(Debug, Clone, PartialEq)]
pub enum LiveEvent {
    State(LiveState),
    /// The user's words, while they are recognised.
    UserTranscript(String),
    /// The user's finished words for this turn.
    UserFinal(String),
    /// The answer's text, while it streams.
    AssistantText(String),
    /// The answer's finished text for this turn.
    AssistantFinal(String),
    /// Playable sound (24 kHz mono) for the speaker.
    Audio(Vec<f32>),
    /// The server sent an error event with this message.
    Error(String),
    /// A permanent refusal (bad key, no recogniser/voice): the client has
    /// stopped reconnecting; the message names the reason.
    Fatal(String),
    /// The server cleared the output buffer (barge-in): drop queued sound.
    OutputCleared,
    /// The response is done (text may still finish arriving as dones).
    ResponseDone,
    /// The connection is gone; reconnecting (message for the window).
    Disconnected(String),
    /// The conversation is over (clean close).
    Closed,
}

/// The session the client opens: audio in and out as PCM, server VAD on,
/// text and sound out. One `session.update` carries it all.
pub fn session_update(model: &str, language: &str, voice: &str) -> serde_json::Value {
    let mut session = serde_json::json!({
        "type": "realtime",
        "model": model,
        "output_modalities": ["audio", "text"],
        "audio": {
            "input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": {"model": "qwen3-asr", "language": language},
                "turn_detection": {"type": "server_vad", "threshold": 0.5, "prefix_padding_ms": 300, "silence_duration_ms": 500}
            },
            "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": voice}
        }
    });
    if language.is_empty() {
        session["audio"]["input"]["transcription"].as_object_mut().map(|o| o.remove("language"));
    }
    if voice.is_empty() {
        session["audio"]["output"].as_object_mut().map(|o| o.remove("voice"));
    }
    serde_json::json!({"type": "session.update", "session": session})
}

/// Converts a server event (wire JSON) into window events. Pure, so the
/// tests pin every shape the route emits.
pub fn translate(event: &serde_json::Value) -> Vec<LiveEvent> {
    let ty = event.get("type").and_then(|v| v.as_str()).unwrap_or_default();
    let field = |key: &str| event.get(key).and_then(|v| v.as_str()).unwrap_or_default().to_string();
    match ty {
        "input_audio_buffer.speech_started" | "input_audio_buffer.committed" => vec![LiveEvent::State(if ty.ends_with("started") { LiveState::Listening } else { LiveState::Thinking })],
        "input_audio_buffer.speech_stopped" => vec![LiveEvent::State(LiveState::Thinking)],
        "conversation.item.input_audio_transcription.delta" => vec![LiveEvent::UserTranscript(field("delta"))],
        "conversation.item.input_audio_transcription.completed" => vec![LiveEvent::UserFinal(field("transcript"))],
        "response.output_text.delta" | "response.output_audio_transcript.delta" => vec![LiveEvent::AssistantText(field("delta"))],
        // The server sends the sound in `delta` (rust/audio/src/realtime.rs, the
        // recorded events of rust/audio/tests/fixtures/realtime_event_samples.jsonl);
        // `audio` was this client's invention and played nothing.
        "response.output_audio.delta" => {
            use base64::Engine;
            let b64 = { let d = field("delta"); if d.is_empty() { field("audio") } else { d } };
            match base64::engine::general_purpose::STANDARD.decode(b64) {
                Ok(bytes) => match fllm_audio::wav::decode_pcm(&bytes, fllm_audio::wav::PcmFormat::I16, 1) {
                    Ok(buf) => vec![LiveEvent::State(LiveState::Speaking), LiveEvent::Audio(buf.samples)],
                    Err(e) => vec![LiveEvent::Error(e.0)],
                },
                Err(e) => vec![LiveEvent::Error(format!("the sound could not be read: {e}"))],
            }
        }
        // Both dones arrive for one answer (audio.done has no text, the
        // transcript.done carries it): the first finishes the turn here,
        // the second is empty then and the window drops empty finishes.
        "response.output_audio.done" => vec![LiveEvent::AssistantFinal(String::new())],
        "response.output_text.done" | "response.output_audio_transcript.done" => vec![LiveEvent::AssistantFinal({ let t = field("text"); if t.is_empty() { field("transcript") } else { t } })],
        "output_audio_buffer.cleared" => vec![LiveEvent::OutputCleared],
        "response.created" => vec![LiveEvent::State(LiveState::Thinking)],
        // Queued sound may still be playing: the window keeps Speaking
        // until the player drains (its own bookkeeping), this event only
        // ends the turn's text.
        "response.done" => vec![LiveEvent::ResponseDone],
        "error" | "audio.error" => {
            // `error` carries error.message; `audio.error` (the SSE speech
            // route's shape: {"type":"audio.error","message":…}) carries it
            // at the top. Both clients read only error.message before and
            // lost the reason; read the top first, then nested.
            let message = event.get("message").and_then(|v| v.as_str()).or_else(|| event.pointer("/error/message").and_then(|v| v.as_str())).unwrap_or("the conversation failed");
            vec![LiveEvent::Error(message.to_string())]
        }
        "session.created" | "session.updated" => vec![LiveEvent::State(LiveState::Listening)],
        _ => Vec::new(),
    }
}

/// The running client: a socket task and the microphone feed.
pub struct LiveClient {
    /// Finished turns, resent on a reconnect so the new server session
    /// remembers the conversation.
    pub history: Arc<Mutex<Vec<(String, String)>>>,
    events_tx: tokio::sync::mpsc::UnboundedSender<LiveEvent>,
    /// Outgoing queue: JSON events and base64 audio to the socket.
    out_tx: tokio::sync::mpsc::UnboundedSender<String>,
    stop: Arc<AtomicBool>,
    muted: Arc<AtomicBool>,
    task: Option<tokio::task::JoinHandle<()>>,
    pub state: Arc<Mutex<LiveState>>,
}

impl LiveClient {
    /// Connects (with reconnects) and opens the session. `base` is the
    /// server address (`http://host:port`); the socket is its `/v1/realtime`.
    pub fn connect(
        base: &str,
        model: &str,
        language: &str,
        voice: &str,
        events_tx: tokio::sync::mpsc::UnboundedSender<LiveEvent>,
    ) -> Result<Self, String> {
        let runtime = tokio::runtime::Handle::try_current().map_err(|e| e.to_string())?;
        let (out_tx, out_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let stop = Arc::new(AtomicBool::new(false));
        let muted = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(LiveState::Reconnecting));
        let url = realtime_url(base);
        let origin_base = base.to_owned();
        let update = session_update(model, language, voice);
        let stop_task = stop.clone();
        let state_task = state.clone();
        let events_task = events_tx.clone();
        let history = Arc::new(Mutex::new(Vec::new()));
        let history_task = history.clone();
        let task = runtime.spawn(async move {
            run_socket(SocketJob { url, origin_base, update, out_rx, events: events_task, stop: stop_task, state: state_task, history: history_task }).await;
        });
        Ok(LiveClient { events_tx, out_tx, stop, muted, task: Some(task), state, history })
    }

    /// The ws(s) URL for a server base address.
    pub fn url(&self) -> String {
        // kept for the window's status line; the socket holds the real one
        String::new()
    }

    pub fn is_muted(&self) -> bool {
        self.muted.load(Ordering::SeqCst)
    }

    pub fn set_muted(&self, muted: bool) {
        self.muted.store(muted, Ordering::SeqCst);
        let _ = self.events_tx.send(LiveEvent::State(if muted { LiveState::Muted } else { LiveState::Listening }));
    }

    /// Sends one microphone chunk (24 kHz mono) as base64 PCM. Muted
    /// chunks are dropped here, so the server hears silence-free nothing.
    pub fn send_audio(&self, samples_24k: &[f32]) {
        if self.muted.load(Ordering::SeqCst) || self.stop.load(Ordering::SeqCst) {
            return;
        }
        use base64::Engine;
        let bytes = fllm_audio::wav::encode_pcm(samples_24k, fllm_audio::wav::PcmFormat::I16);
        let audio = base64::engine::general_purpose::STANDARD.encode(bytes);
        let _ = self.out_tx.send(serde_json::json!({"type": "input_audio_buffer.append", "audio": audio}).to_string());
    }

    /// Types a text turn beside the voice one.
    pub fn send_text(&self, text: &str) {
        if text.trim().is_empty() {
            return;
        }
        let item = serde_json::json!({
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
        });
        let _ = self.out_tx.send(item.to_string());
        let _ = self.out_tx.send(serde_json::json!({"type": "response.create"}).to_string());
    }

    /// Interrupts the current answer (barge-in from the window).
    pub fn interrupt(&self) {
        let _ = self.out_tx.send(serde_json::json!({"type": "response.cancel"}).to_string());
        let _ = self.out_tx.send(serde_json::json!({"type": "output_audio_buffer.clear"}).to_string());
    }

    /// Asks the socket task to end (the owner keeps the handle).
    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = self.events_tx.send(LiveEvent::State(LiveState::Ended));
    }

    /// Ends the conversation.
    pub async fn close(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.task.take() {
            let _ = t.await;
        }
        let _ = self.events_tx.send(LiveEvent::State(LiveState::Ended));
    }
}

/// The handshake key for a socket URL: the one api rule (`key_for`)
/// over the ws/wss spelling of the base, so `http://host:port` and
/// `ws://host:port` are checked as the same server.
fn ws_key(base: &str, ws_url: &str) -> Option<String> {
    let ws_base = base.replacen("http://", "ws://", 1).replacen("https://", "wss://", 1);
    crate::api::key_for(ws_url, Some(&ws_base)).or_else(|| crate::api::key_for(ws_url, Some(base)))
}

fn realtime_url(base: &str) -> String {
    let ws = if let Some(rest) = base.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if let Some(rest) = base.strip_prefix("http://") {
        format!("ws://{rest}")
    } else {
        format!("ws://{base}")
    };
    format!("{ws}/v1/realtime")
}

/// Everything one socket run needs (bundled: clippy's argument count).
struct SocketJob {
    url: String,
    origin_base: String,
    update: serde_json::Value,
    out_rx: tokio::sync::mpsc::UnboundedReceiver<String>,
    events: tokio::sync::mpsc::UnboundedSender<LiveEvent>,
    stop: Arc<AtomicBool>,
    state: Arc<Mutex<LiveState>>,
    history: Arc<Mutex<Vec<(String, String)>>>,
}

async fn run_socket(job: SocketJob) {
    let SocketJob { url, origin_base, update, mut out_rx, events, stop, state, history } = job;
    use futures::{SinkExt, StreamExt};
    let mut backoff = std::time::Duration::from_millis(500);
    while !stop.load(Ordering::SeqCst) {
        let set_state = |s: LiveState| {
            if let Ok(mut g) = state.lock() {
                *g = s;
            }
            let _ = events.send(LiveEvent::State(s));
        };
        set_state(LiveState::Reconnecting);
        // The handshake carries the server key only to this server's own
        // origin, by the one api rule (`crate::api::key_for` over the
        // ws spelling of the base); a foreign host never sees it, and the
        // key is read fresh for every (re)connect so a changed key in the
        // settings takes effect at once.
        let handshake = {
            use tokio_tungstenite::tungstenite::client::IntoClientRequest;
            url.as_str().into_client_request().map(|mut req| {
                if let Some(key) = ws_key(&origin_base, &url) {
                    if let Ok(value) = format!("Bearer {key}").parse() {
                        req.headers_mut().insert("authorization", value);
                    }
                }
                req
            })
        };
        let connect_result = match handshake {
            Ok(req) => tokio_tungstenite::connect_async(req).await,
            Err(e) => Err(e),
        };
        let (mut ws, _) = match connect_result {
            Ok(pair) => pair,
            Err(e) => {
                // a refusal that retrying cannot fix (401/403 key, 404 route,
                // 426 upgrade) ends with its reason instead of looping
                let text = e.to_string();
                let permanent = text.contains("401") || text.contains("403") || text.contains("404") || text.contains("Http(StatusCode");
                if permanent && (text.contains("401") || text.contains("403") || text.contains("404")) {
                    let _ = events.send(LiveEvent::Fatal(format!("the server refused the conversation: {e}")));
                    return;
                }
                let _ = events.send(LiveEvent::Disconnected(format!("the conversation could not connect: {e}")));
                tokio::time::sleep(backoff).await;
                backoff = (backoff * 2).min(std::time::Duration::from_secs(10));
                continue;
            }
        };
        backoff = std::time::Duration::from_millis(500);
        if ws.send(tokio_tungstenite::tungstenite::Message::Text(update.to_string().into())).await.is_err() {
            continue;
        }
        // replay the finished turns: a new session has forgotten them
        let replay: Vec<String> = {
            let turns = history.lock().map(|g| g.clone()).unwrap_or_default();
            turns.iter().flat_map(|(u, a)| {
                let mut out = Vec::new();
                if !u.trim().is_empty() {
                    out.push(serde_json::json!({"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": u}]}}).to_string());
                }
                if !a.trim().is_empty() {
                    out.push(serde_json::json!({"type": "conversation.item.create", "item": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": a}]}}).to_string());
                }
                out
            }).collect()
        };
        let mut replay_failed = false;
        for text in replay {
            if ws.send(tokio_tungstenite::tungstenite::Message::Text(text.into())).await.is_err() {
                let _ = events.send(LiveEvent::Disconnected("the connection to the server was lost".into()));
                replay_failed = true;
                break;
            }
        }
        if replay_failed {
            tokio::time::sleep(backoff).await;
            backoff = (backoff * 2).min(std::time::Duration::from_secs(10));
            continue;
        }
        set_state(LiveState::Listening);
        loop {
            if stop.load(Ordering::SeqCst) {
                let _ = ws.send(tokio_tungstenite::tungstenite::Message::Close(None)).await;
                return;
            }
            tokio::select! {
                outgoing = out_rx.recv() => {
                    match outgoing {
                        Some(text) => {
                            if ws.send(tokio_tungstenite::tungstenite::Message::Text(text.into())).await.is_err() {
                                break;
                            }
                        }
                        None => return,
                    }
                }
                incoming = ws.next() => {
                    match incoming {
                        Some(Ok(tokio_tungstenite::tungstenite::Message::Text(text))) => {
                            if let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) {
                                let fatal = matches!(value.get("type").and_then(|t| t.as_str()), Some("error" | "audio.error")) && {
                                    // both shapes: top-level message first
                                    let m = value.get("message").and_then(|v| v.as_str()).or_else(|| value.pointer("/error/message").and_then(|v| v.as_str())).unwrap_or_default().to_ascii_lowercase();
                                    m.contains("no recogniser") || m.contains("recognizer") || m.contains("no voice") || m.contains("unauthorized") || m.contains("api key") || m.contains("invalid api") || m.contains("401") || m.contains("403") || m.contains("404")
                                };
                                if fatal {
                                    let m = value.get("message").and_then(|v| v.as_str()).or_else(|| value.pointer("/error/message").and_then(|v| v.as_str())).unwrap_or("the server refused the conversation").to_string();
                                    let _ = events.send(LiveEvent::Fatal(m));
                                    return;
                                }
                                for ev in translate(&value) {
                                    if let LiveEvent::State(s) = &ev {
                                        if let Ok(mut g) = state.lock() { *g = *s; }
                                    }
                                    let _ = events.send(ev);
                                }
                            }
                        }
                        Some(Ok(tokio_tungstenite::tungstenite::Message::Close(_))) | Some(Err(_)) | None => {
                            let _ = events.send(LiveEvent::Disconnected("the connection to the server was lost".into()));
                            break;
                        }
                        Some(Ok(_)) => {}
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_events_become_window_events() {
        // recorded from the real server (rust/audio/tests/fixtures/realtime_event_samples.jsonl):
        // the sound of response.output_audio.delta rides in `delta`, not `audio`
        let ev = translate(&serde_json::json!({"type": "response.output_audio.delta", "response_id": "r1", "item_id": "i1", "output_index": 0, "content_index": 0, "delta": "AAECAw=="}));
        assert!(ev.iter().any(|e| matches!(e, LiveEvent::Audio(v) if v.len() == 2 && (v[0] - 0.0078125).abs() < 1e-6 && v[1] > 0.0)), "recorded delta decodes to sound: {ev:?}");
        assert!(ev.iter().any(|e| matches!(e, LiveEvent::State(LiveState::Speaking))), "speaking state: {ev:?}");
        // the cleared event of a barge-in reaches the window (it drops the queue)
        let ev = translate(&serde_json::json!({"type": "output_audio_buffer.cleared", "response_id": "r1"}));
        assert_eq!(ev, vec![LiveEvent::OutputCleared]);
        let ev = translate(&serde_json::json!({"type": "response.output_text.delta", "delta": "Hallo"}));
        assert_eq!(ev, vec![LiveEvent::AssistantText("Hallo".into())]);
        let ev = translate(&serde_json::json!({"type": "error", "error": {"message": "no voice is configured on this server"}}));
        assert_eq!(ev, vec![LiveEvent::Error("no voice is configured on this server".into())]);
        let up = session_update("m", "german", "serena");
        assert_eq!(up["session"]["audio"]["output"]["voice"], "serena");
        assert_eq!(realtime_url("http://127.0.0.1:8000"), "ws://127.0.0.1:8000/v1/realtime");
        assert_eq!(realtime_url("https://example.com"), "wss://example.com/v1/realtime");
    }
}
