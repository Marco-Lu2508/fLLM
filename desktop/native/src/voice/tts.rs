//! Reading aloud with the server's voice: one sentence at a time over
//! `POST /v1/audio/speech`. The server streams the sentence as SSE
//! `audio.delta` events; each piece is decoded and played WHEN IT
//! ARRIVES. The first piece of a run is
//! cut short so sound starts early; pause gates the player in the
//! middle of a word, stop clears the queue at once. The computer's own
//! voice stays available only when chosen (the settings switch), never
//! as a silent fallback.

use super::{PlayerHandle, StreamShape};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// The state of a reading-aloud run, for the window's buttons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakState {
    Idle,
    Playing,
    Paused,
}

/// What a synthesis task reports back.
#[derive(Debug, Clone)]
pub enum SpeakEvent {
    /// First sound is rendered (the player took samples).
    Started,
    /// Finished normally.
    Done,
    /// Stopped by the user (pause and stop share the cancel path).
    Stopped,
    /// Synthesis or playback failed with this reason.
    Failed(String),
}

/// One reading run: the sentences, the voice, the speed, and where the
/// sound goes. `run` is async (the server streams); the window drives it
/// from a task and forwards [`SpeakEvent`]s as messages.
pub struct Reader {
    pub sentences: Vec<String>,
    pub voice: String,
    pub language: String,
    pub speed: f32,
    pub shape: StreamShape,
}

impl Reader {
    /// Cuts a text into the pieces that are spoken one after another:
    /// already stripped by the caller, cut at sentence ends here.
    pub fn from_text(text: &str, voice: String, language: String, speed: f32, shape: StreamShape) -> Self {
        // The first piece is short (one sentence, at most 80 characters):
        // its synthesis is the wait before the first sound.
        let mut sentences = crate::speech::chunk_for_speech(text, 220);
        if let Some(first) = sentences.first_mut() {
            if first.chars().count() > 80 {
                let cut: String = first.chars().take(80).collect();
                if let Some(sp) = cut.rfind(['.', '!', '?', ' ']) {
                    if sp > 20 {
                        let rest = first[sp + 1..].trim_start().to_string();
                        *first = first[..=sp].to_string();
                        sentences.insert(1, rest);
                    }
                }
            }
        }
        Reader {
            sentences,
            voice,
            language,
            speed: speed.clamp(0.25, 4.0),
            shape,
        }
    }

    /// Speaks every sentence in order. `player` receives resampled sound;
    /// `cancel` ends the run between sentences (the window sets it for
    /// pause and stop alike). `paused` is waited on between sentences:
    /// the run holds its place and resumes where it left off.
    pub async fn run(
        self,
        base: &str,
        player: Arc<PlayerHandle>,
        cancel: Arc<AtomicBool>,
        paused: Arc<AtomicBool>,
        events: tokio::sync::mpsc::UnboundedSender<SpeakEvent>,
    ) {
        if self.sentences.is_empty() {
            let _ = events.send(SpeakEvent::Done);
            return;
        }
        let mut started = false;
        for sentence in &self.sentences {
            // pause holds here, between sentences
            while paused.load(Ordering::SeqCst) && !cancel.load(Ordering::SeqCst) {
                tokio::time::sleep(std::time::Duration::from_millis(30)).await;
            }
            if cancel.load(Ordering::SeqCst) {
                let _ = events.send(SpeakEvent::Stopped);
                return;
            }
            // Streamed: every audio.delta piece is resampled and played
            // as it arrives; the first sound waits only for the first
            // piece of the (short) first sentence.
            let player_for_stream = player.clone();
            let mut resampler_for_stream = match super::Resampler::new(24_000, self.shape.rate) {
                Ok(r) => r,
                Err(e) => {
                    let _ = events.send(SpeakEvent::Failed(e));
                    return;
                }
            };
            let mut stream_started = started;
            // Playback pacing: pieces of this sentence are held back
            // in the player's gate until the buffer covers the rest
            // of the sentence at the measured production rate (the
            // same rule as the Studio page). The coalescer keeps the
            // pieces whole in the gate; at the sentence end the gate
            // is flushed so the remainder plays out. The production rate
            // is measured from the arrivals of this run.
            let mut paced: Vec<f32> = Vec::new();
            let device_rate = self.shape.rate.max(1);
            let mut heard_secs = 0.0f64;
            let mut first_at: Option<Instant> = None;
            let mut last_at = Instant::now();
            let stream_result = synthesize_streaming(base, sentence, &self.voice, &self.language, self.speed, &cancel, &mut |pcm24| {
                if cancel.load(Ordering::SeqCst) {
                    return Err("stopped".into());
                }
                let now = Instant::now();
                if first_at.is_none() {
                    first_at = Some(now);
                }
                last_at = now;
                let mono = resampler_for_stream.push(pcm24)?;
                heard_secs += mono.len() as f64 / device_rate as f64;
                let production = match first_at {
                    Some(t0) if now.duration_since(t0).as_secs_f64() > 0.25 => {
                        (heard_secs / now.duration_since(t0).as_secs_f64()).min(2.0) as f32
                    }
                    _ => 0.0,
                };
                player_for_stream.set_start_threshold(super::start_threshold_samples(device_rate, sentence.chars().count(), production));
                let ready = coalesce_push(&mut paced, &mono, device_rate, 0.25);
                if !ready.is_empty() && !player_for_stream.push(ready) {
                    return Err("the speaker stopped".into());
                }
                if !stream_started && !paced.is_empty() {
                    stream_started = true;
                }
                Ok(())
            })
            .await;
            let _ = last_at;
            // sentence end: hand the coalescer remainder to the player
            // and flush the gate, so nothing is held back any more
            if stream_result.is_ok() {
                if !paced.is_empty() {
                    let _ = player.push(std::mem::take(&mut paced));
                }
                player.flush_gate();
            }
            started = stream_started;
            match stream_result {
                Ok(()) => {
                    if cancel.load(Ordering::SeqCst) {
                        let _ = events.send(SpeakEvent::Stopped);
                        return;
                    }
                    if !started {
                        started = true;
                        let _ = events.send(SpeakEvent::Started);
                    }
                    // flush the resampler tail of this sentence
                    if let Ok(tail) = resampler_for_stream.finish() {
                        if !tail.is_empty() {
                            let _ = player.push(tail);
                        }
                    }
                }
                Err(e) => {
                    if cancel.load(Ordering::SeqCst) {
                        let _ = events.send(SpeakEvent::Stopped);
                    } else {
                        let _ = events.send(SpeakEvent::Failed(e));
                    }
                    return;
                }
            }
        }
        let _ = events.send(SpeakEvent::Done);
    }
}

/// The byte stream of one streamed sentence: the RIFF header arrives
/// with the first piece and only there (decoding each
/// piece alone read every piece after the first as raw 16 kHz PCM,
/// because `decode_wav` guesses 16 kHz for headerless bytes - the
/// 24 kHz sound then played 1.5 times too slow and too low, 5.04 s of
/// synthesis became 7.52 s). Read the header once, then PCM at that
/// rate; an odd byte at a piece end is carried to the next piece, and
/// the running length in the header is never trusted (a streaming
/// writer does not know it).
pub struct StreamDecoder {
    /// Bytes not yet a whole frame (the odd byte, or a header still arriving).
    pending: Vec<u8>,
    /// (sample rate, channels, bytes per sample) once the header is in.
    format: Option<(u32, usize, usize)>,
    /// PCM bytes held back because the data chunk's declared length is
    /// still short of what has arrived - none: the length is ignored.
    heard: usize,
}

impl StreamDecoder {
    pub fn new() -> Self {
        StreamDecoder { pending: Vec::new(), format: None, heard: 0 }
    }

    /// Feeds one piece; returns the samples that became whole.
    pub fn push(&mut self, bytes: &[u8]) -> Result<Vec<f32>, String> {
        self.pending.extend_from_slice(bytes);
        if self.format.is_none() {
            // Header still arriving (the first piece may be a single
            // byte): wait for more, decode nothing yet. Only once the
            // header is in do we know the format; a header that cannot
            // ever parse is caught at finish() below by its absence.
            let Some(header) = parse_wav_header(&self.pending) else {
                return Ok(Vec::new());
            };
            self.format = Some(header);
            let data_start = wav_data_start(&self.pending).expect("a parsed header has a data chunk");
            self.pending.drain(..data_start);
            // the PCM now in `pending` is the sound; decode whole frames
            let (rate, channels, bps) = self.format.unwrap();
            let _ = rate;
            let frame = channels * bps;
            let whole = self.pending.len() / frame * frame;
            let body: Vec<u8> = self.pending.drain(..whole).collect();
            self.heard += body.len();
            return decode_frames(&body, channels, bps);
        }
        let (rate, channels, bps) = self.format.unwrap();
        let _ = rate;
        let frame = channels * bps;
        let whole = self.pending.len() / frame * frame;
        let body: Vec<u8> = self.pending.drain(..whole).collect();
        self.heard += body.len();
        decode_frames(&body, channels, bps)
    }

    /// The samples still held (a trailing partial frame at the stream
    /// end is incomplete sound and is dropped, never padded).
    pub fn finish(&mut self) -> Vec<f32> {
        // A stream that never produced a header has produced no sound:
        // synthesize_streaming reports that as "the voice sent no
        // sound" (the header, not the samples, is what was missing).
        self.pending.clear();
        Vec::new()
    }

    /// PCM bytes decoded so far (the length check of the tests).
    pub fn bytes_heard(&self) -> usize {
        self.heard
    }
}

impl Default for StreamDecoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Pieces of a streamed sentence are joined until at least
/// `min_seconds` of sound at `rate` is buffered, so the speaker never
/// receives 0.08 s scraps while production lags playback. The
/// remainder is handed over at the sentence end by the caller. The
/// first-sound threshold is the player's playback gate
/// (`start_threshold_samples`), not this join length: the gate holds
/// the joined pieces back until the buffer covers the sentence at
/// the measured production rate.
pub fn coalesce_push(buf: &mut Vec<f32>, piece: &[f32], rate: u32, min_seconds: f32) -> Vec<f32> {
    buf.extend_from_slice(piece);
    let want = (rate as f32 * min_seconds) as usize;
    if buf.len() >= want {
        std::mem::take(buf)
    } else {
        Vec::new()
    }
}

fn decode_frames(body: &[u8], channels: usize, bps: usize) -> Result<Vec<f32>, String> {
    let frame = channels * bps;
    let n = body.len() / frame;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let base = i * frame;
        let mut sum = 0.0f32;
        for c in 0..channels {
            let p = base + c * bps;
            let v = match bps {
                1 => body[p] as f32 / 128.0 - 1.0,
                2 => i16::from_le_bytes([body[p], body[p + 1]]) as f32 / 32768.0,
                3 => {
                    let v = i32::from(body[p]) | (i32::from(body[p + 1]) << 8) | (i32::from(body[p + 2]) << 16);
                    let v = if v & 0x80_0000 != 0 { v - 0x1_000_000 } else { v };
                    v as f32 / 8_388_608.0
                }
                _ => f32::from_le_bytes([body[p], body[p + 1], body[p + 2], body[p + 3]]),
            };
            sum += v;
        }
        out.push(sum / channels as f32);
    }
    Ok(out)
}

/// (sample rate, channels, bytes per sample) of the WAV in `bytes`, or
/// None while the header has not fully arrived (or cannot be read).
fn parse_wav_header(bytes: &[u8]) -> Option<(u32, usize, usize)> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    let (mut channels, mut rate) = (0u16, 0u32);
    let (mut fmt_seen, mut fmt, mut bits) = (false, 0u16, 0u16);
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if id == b"fmt " && len >= 16 && pos + 16 <= bytes.len() {
            fmt = u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap());
            channels = u16::from_le_bytes(bytes[pos + 2..pos + 4].try_into().unwrap());
            rate = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
            bits = u16::from_le_bytes(bytes[pos + 14..pos + 16].try_into().unwrap());
            fmt_seen = true;
        }
        if id == b"data" {
            if channels == 0 || rate == 0 {
                return None;
            }
            let bps = match (fmt, bits) {
                (1, 8) => 1,
                (1, 16) => 2,
                (1, 24) => 3,
                (3, 32) => 4,
                _ => return None,
            };
            let _ = fmt_seen;
            return Some((rate, channels as usize, bps));
        }
        if pos + len > bytes.len() {
            return None; // chunk still arriving
        }
        pos += len + (len % 2);
    }
    None
}

/// Byte offset of the first PCM byte (just past the `data` chunk header).
fn wav_data_start(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" {
        return None;
    }
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if id == b"data" {
            return Some(pos);
        }
        if pos + len > bytes.len() {
            return None;
        }
        pos += len + (len % 2);
    }
    None
}

/// One sentence over `POST /v1/audio/speech` with `stream_format: "sse"`,
/// playing each `audio.delta` piece through `play` (at the header's
/// rate, 24 kHz for this server) as it arrives.
pub async fn synthesize_streaming(
    base: &str,
    text: &str,
    voice: &str,
    language: &str,
    speed: f32,
    cancel: &Arc<AtomicBool>,
    play: &mut (dyn FnMut(&[f32]) -> Result<(), String> + Send),
) -> Result<(), String> {
    let mut body = serde_json::json!({
        "input": text,
        "response_format": "wav",
        "stream_format": "sse",
        "speed": speed,
    });
    if !voice.is_empty() {
        body["voice"] = serde_json::json!(voice);
    }
    if !language.is_empty() {
        body["language"] = serde_json::json!(language);
    }
    // The app's one key rule (`crate::api::server_request`).
    let url = format!("{base}/v1/audio/speech");
    let request = crate::api::server_request(&crate::api::plain_client(), reqwest::Method::POST, base, &url)
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("the server could not be reached: {e}"))?;
    let status = request.status();
    if !status.is_success() {
        let data: serde_json::Value = request.json().await.unwrap_or(serde_json::Value::Null);
        let message = data.pointer("/error/message").and_then(|v| v.as_str()).unwrap_or("the voice refused the text");
        return Err(message.to_string());
    }
    use futures::StreamExt;
    let mut stream = request.bytes_stream();
    let mut buffer: Vec<u8> = Vec::new();
    // One decoder for the whole sentence: header once, then PCM at the
    // header's rate. `rate` is learned when the header lands;
    // until then nothing can be played.
    let mut decoder = StreamDecoder::new();
    let mut heard_rate: u32 = 0;
    let mut played_any = false;
    while let Some(piece) = stream.next().await {
        if cancel.load(Ordering::SeqCst) {
            return Err("stopped".into());
        }
        let piece = piece.map_err(|e| e.to_string())?;
        buffer.extend_from_slice(&piece);
        while let Some(end) = find_double_newline(&buffer) {
            let block: Vec<u8> = buffer.drain(..end + 2).collect();
            let line = String::from_utf8_lossy(&block);
            for l in line.lines() {
                let Some(data) = l.strip_prefix("data:") else { continue };
                let data = data.trim();
                if data == "[DONE]" {
                    continue;
                }
                let Ok(v) = serde_json::from_str::<serde_json::Value>(data) else { continue };
                match v.get("type").and_then(|t| t.as_str()) {
                    Some("audio.delta") => {
                        if let Some(b64) = v.get("audio").or_else(|| v.get("delta")).and_then(|a| a.as_str()) {
                            use base64::Engine;
                            if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(b64) {
                                let samples = decoder.push(&bytes)?;
                                if let Some((rate, _, _)) = decoder.format {
                                    heard_rate = rate;
                                }
                                if !samples.is_empty() {
                                    let at24 = if heard_rate != 24_000 && heard_rate != 0 {
                                        fllm_audio::resample::resample(&samples, heard_rate, 24_000).map_err(|e| e.0)?
                                    } else {
                                        samples
                                    };
                                    play(&at24)?;
                                    played_any = true;
                                }
                            }
                        }
                    }
                    Some("audio.error") => {
                        // the server's audio.error carries `message` at the
                        // top; fall back to error.message only
                        let message = v.get("message").and_then(|m| m.as_str()).or_else(|| v.pointer("/error/message").and_then(|m| m.as_str())).unwrap_or("the voice failed");
                        return Err(message.to_string());
                    }
                    _ => {}
                }
            }
        }
    }
    let _tail = decoder.finish();
    if !played_any {
        return Err("the voice sent no sound".into());
    }
    Ok(())
}

/// One sentence whole (the probe and the tests): the streaming path with
/// the pieces collected.
pub async fn synthesize_sentence(
    base: &str,
    text: &str,
    voice: &str,
    language: &str,
    speed: f32,
    cancel: &Arc<AtomicBool>,
) -> Result<Vec<f32>, String> {
    let mut all: Vec<f32> = Vec::new();
    synthesize_streaming(base, text, voice, language, speed, cancel, &mut |pcm| {
        all.extend_from_slice(pcm);
        Ok(())
    })
    .await?;
    Ok(all)
}

fn find_double_newline(buf: &[u8]) -> Option<usize> {
    buf.windows(2).position(|w| w == b"\n\n").or_else(|| {
        // CRLF line ends: \r\n\r\n
        buf.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 2)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamed_pieces_decode_to_the_one_shot_answer_at_the_headers_rate() {
        // the pieces after the first carry no header. Decoding
        // each piece alone (`decode_wav`) reads them as raw 16 kHz, so
        // 24 kHz sound played 1.5 times too slow. The decoder reads the
        // header once and then PCM at that rate, odd bytes carried over.
        // Compared with the non-streamed answer (`decode_wav` of the
        // whole file), sample for sample.
        let samples: Vec<f32> = (0..24_000).map(|i| ((i as f32 * 0.01).sin()) * 0.5).collect();
        let whole = fllm_audio::wav::encode_wav(&samples, 24_000, fllm_audio::wav::PcmFormat::I16);
        let want = fllm_audio::wav::decode_wav(&whole).unwrap();
        assert_eq!(want.sample_rate, 24_000);

        // the server's shape: pieces of 3,840 bytes (the server's capture), the header in the first
        let mut pieces: Vec<Vec<u8>> = whole.chunks(3_840).map(|c| c.to_vec()).collect();
        assert!(pieces.len() > 10, "many pieces: {}", pieces.len());
        let mut dec = StreamDecoder::new();
        let mut got: Vec<f32> = Vec::new();
        for piece in &pieces {
            got.extend(dec.push(piece).expect("piece decodes"));
        }
        got.extend(dec.finish());
        assert_eq!(got.len(), want.samples.len(), "streamed length at the header rate");
        for (a, b) in got.iter().zip(&want.samples) {
            assert_eq!(a.to_bits(), b.to_bits(), "sample for sample equal");
        }
        // odd piece sizes ( odd byte carried over) and one byte at a time
        pieces = whole.chunks(3_841).map(|c| c.to_vec()).collect();
        let mut dec = StreamDecoder::new();
        let mut got: Vec<f32> = Vec::new();
        for piece in &pieces {
            got.extend(dec.push(piece).expect("odd piece decodes"));
        }
        got.extend(dec.finish());
        assert_eq!(got.len(), want.samples.len(), "odd pieces: same length");
        let mut dec = StreamDecoder::new();
        let mut got: Vec<f32> = Vec::new();
        for byte in &whole {
            got.extend(dec.push(&[*byte]).expect("byte decodes"));
        }
        got.extend(dec.finish());
        assert_eq!(got.len(), want.samples.len(), "byte at a time: same length");
        assert!(got.iter().zip(&want.samples).all(|(a, b)| a.to_bits() == b.to_bits()), "byte at a time: same samples");
        // and the duration is the synthesis duration, not 1.5 times it
        assert!((got.len() as f64 / 24_000.0 - 1.0).abs() < 0.01, "1 s of sound stays 1 s");
    }

    #[test]
    fn sentences_start_at_once_and_speed_is_clamped() {
        let r = Reader::from_text(
            "First sentence. Second one! Third?",
            "serena".into(),
            "english".into(),
            9.0,
            StreamShape { rate: 48_000, channels: 1 },
        );
        assert_eq!(r.sentences.len(), 1, "220-char pieces hold short texts whole: {:?}", r.sentences);
        assert_eq!(r.speed, 4.0, "the server range is 0.25 to 4");
    }
}
