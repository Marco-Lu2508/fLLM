//! Token counting of a forwarded response for the usage records: the router reads the
//! `usage` object of a non-streaming answer, and the usage event of a stream as it
//! passes ([`SseTap`]: complete events up to the empty line, so a usage event split
//! over two network pieces still counts and is still stripped for a client that did
//! not ask). Counting is best-effort by design: a response without usage counts zero,
//! never a guessed number.
use serde_json::Value;

/// Token counts of one request.
#[derive(Clone, Copy, Debug, Default)]
pub struct TokenUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
}

impl TokenUsage {
    pub fn from_value(value: &Value) -> TokenUsage {
        let usage = &value["usage"];
        let prompt = usage["prompt_tokens"].as_u64().unwrap_or(0);
        let completion = usage["completion_tokens"].as_u64().unwrap_or(0);
        let cached = usage["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0).min(prompt);
        TokenUsage { prompt_tokens: prompt, completion_tokens: completion, cached_tokens: cached }
    }
}

/// Incremental SSE event reader for one streamed answer: bytes arrive in network
/// pieces; events complete at the empty line. The tap counts usage as events pass and
/// rebuilds the forwarded text without the usage-only event when the client did not
/// ask for it, so the whole answer is never collected in memory.
pub struct SseTap {
    pending: Vec<u8>,
    usage: TokenUsage,
    strip_usage: bool,
}

impl SseTap {
    pub fn new(strip_usage: bool) -> SseTap {
        SseTap { pending: Vec::new(), usage: TokenUsage::default(), strip_usage }
    }

    /// Feeds one network piece; returns the bytes to forward (complete events only,
    /// minus a stripped usage event). An incomplete tail stays buffered.
    pub fn feed(&mut self, bytes: &[u8]) -> Vec<u8> {
        self.pending.extend_from_slice(bytes);
        let mut out = Vec::new();
        let mut start = 0usize;
        let mut index = 0usize;
        while index + 1 < self.pending.len() {
            if self.pending[index] == b'\n' && self.pending[index + 1] == b'\n' {
                let event: Vec<u8> = self.pending[start..index + 2].to_vec();
                self.count_event(&event);
                if !(self.strip_usage && is_usage_only_event(&event)) {
                    out.extend_from_slice(&event);
                }
                start = index + 2;
                index = start;
            } else if self.pending[index] == b'\r' && self.pending[index..].starts_with(b"\r\n\r\n") {
                let end = index + 4;
                let event: Vec<u8> = self.pending[start..end].to_vec();
                self.count_event(&event);
                if !(self.strip_usage && is_usage_only_event(&event)) {
                    out.extend_from_slice(&event);
                }
                start = end;
                index = end;
            } else {
                index += 1;
            }
        }
        self.pending.drain(..start);
        out
    }

    /// The buffered tail at the end of the stream (forwarded as-is, counted too).
    pub fn finish(&mut self) -> Vec<u8> {
        let tail = std::mem::take(&mut self.pending);
        self.count_event(&tail);
        if self.strip_usage && is_usage_only_event(&tail) {
            Vec::new()
        } else {
            tail
        }
    }

    pub fn usage(&self) -> TokenUsage {
        self.usage
    }

    fn count_event(&mut self, event: &[u8]) {
        let text = String::from_utf8_lossy(event);
        for line in text.lines() {
            let Some(payload) = line.strip_prefix("data:") else { continue };
            let payload = payload.trim();
            if payload.is_empty() || payload == "[DONE]" {
                continue;
            }
            if let Ok(value) = serde_json::from_str::<Value>(payload) {
                let found = TokenUsage::from_value(&value);
                if found.prompt_tokens > 0 || found.completion_tokens > 0 {
                    self.usage = found;
                }
            }
        }
    }
}

/// Whether one complete SSE event is the usage-only event (`{"choices":[], "usage":…}`)
/// an engine appends for `stream_options.include_usage`.
pub fn is_usage_only_event(event: &[u8]) -> bool {
    let text = String::from_utf8_lossy(event);
    for line in text.lines() {
        let Some(payload) = line.strip_prefix("data:") else { continue };
        let payload = payload.trim();
        if payload.is_empty() || payload == "[DONE]" {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<Value>(payload) {
            let empty_choices = value.get("choices").and_then(Value::as_array).is_some_and(|c| c.is_empty());
            if empty_choices && value.get("usage").is_some() {
                return true;
            }
        }
    }
    false
}

/// The usage of a streamed answer: the last `data:` line that carries numbers wins.
pub fn from_sse_bytes(bytes: &[u8]) -> TokenUsage {
    let text = String::from_utf8_lossy(bytes);
    let mut usage = TokenUsage::default();
    for line in text.lines() {
        let Some(payload) = line.strip_prefix("data:") else { continue };
        let payload = payload.trim();
        if payload.is_empty() || payload == "[DONE]" {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<Value>(payload) {
            let found = TokenUsage::from_value(&value);
            if found.prompt_tokens > 0 || found.completion_tokens > 0 {
                usage = found;
            }
        }
    }
    usage
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_is_read_from_the_answer_and_the_stream_tail() {
        let answer = serde_json::json!({"usage": {"prompt_tokens": 120, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 200}}});
        let usage = TokenUsage::from_value(&answer);
        assert_eq!(usage.prompt_tokens, 120);
        assert_eq!(usage.completion_tokens, 30);
        assert_eq!(usage.cached_tokens, 120, "cached is bounded by the prompt");

        let stream = b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":5}}\n\ndata: [DONE]\n";
        let streamed = from_sse_bytes(stream);
        assert_eq!(streamed.prompt_tokens, 50);
        assert_eq!(streamed.completion_tokens, 5);
    }

    #[test]
    fn a_usage_event_split_over_two_pieces_still_counts_and_is_stripped() {
        // the review's F shape: the usage event arrives in two network pieces
        let mut tap = SseTap::new(true);
        let first = tap.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n");
        let second = tap.feed(b"data: {\"choices\":[],\"usage\":{\"prompt_");
        let third = tap.feed(b"tokens\":5,\"completion_tokens\":20}}\n\n");
        let done = tap.feed(b"data: [DONE]\n\n");
        assert!(String::from_utf8_lossy(&first).contains("\"x\""), "the content event passes");
        assert!(second.is_empty(), "an incomplete event is buffered, not forwarded: {second:?}");
        assert!(third.is_empty(), "the usage event is stripped whole: {third:?}");
        assert!(String::from_utf8_lossy(&done).contains("[DONE]"));
        assert_eq!(tap.usage().prompt_tokens, 5, "counted from the reassembled event");
        assert_eq!(tap.usage().completion_tokens, 20);
        // and a client that asked keeps the event
        let mut tap = SseTap::new(false);
        let _ = tap.feed(b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5}}\n\n");
        assert_eq!(tap.usage().prompt_tokens, 5);
    }
}
