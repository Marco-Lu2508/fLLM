//! Results of the text encoders for the prompts used last.
//!
//! The same prompt gives the same embeddings, so another seed, size or number of steps needs no second run of the text encoder. For a model whose
//! text encoder does not stay on the device this also saves its upload (T5-XXL in 16 bit: 9.5 GB per picture).
//!
//! `FLLM_IMAGE_PROMPT_CACHE_MB` sets the host memory for it per loaded model (64 by default, 0 turns it off).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};

const DEFAULT_MB: usize = 64;

struct Entry<T> {
    device: String,
    tokens: Vec<Vec<u32>>,
    value: Arc<T>,
    bytes: usize,
}

/// Least recently used first.
pub(crate) struct PromptCache<T> {
    entries: Mutex<VecDeque<Entry<T>>>,
    capacity: usize,
}

impl<T> PromptCache<T> {
    pub fn new() -> Self {
        let mb = std::env::var("FLLM_IMAGE_PROMPT_CACHE_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_MB);
        Self::with_capacity(mb.saturating_mul(1 << 20))
    }

    fn with_capacity(capacity: usize) -> Self {
        Self { entries: Mutex::new(VecDeque::new()), capacity }
    }

    /// The device is part of the key: a CPU and a GPU round differently.
    pub fn get(&self, device: &str, tokens: &[&[u32]]) -> Option<Arc<T>> {
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        let at = entries.iter().position(|e| e.device == device && e.tokens.iter().map(Vec::as_slice).eq(tokens.iter().copied()))?;
        let entry = entries.remove(at)?;
        let value = Arc::clone(&entry.value);
        entries.push_back(entry);
        Some(value)
    }

    pub fn put(&self, device: &str, tokens: &[&[u32]], value: Arc<T>, bytes: usize) {
        if bytes > self.capacity {
            return;
        }
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        entries.retain(|e| e.device != device || !e.tokens.iter().map(Vec::as_slice).eq(tokens.iter().copied()));
        while entries.iter().map(|e| e.bytes).sum::<usize>() + bytes > self.capacity {
            entries.pop_front();
        }
        entries.push_back(Entry { device: device.to_owned(), tokens: tokens.iter().map(|t| t.to_vec()).collect(), value, bytes });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prompt_is_found_by_all_of_its_tokens_on_its_device() {
        let cache = PromptCache::with_capacity(100);
        cache.put("cuda:0", &[&[1, 2], &[3]], Arc::new(7), 10);
        assert_eq!(cache.get("cuda:0", &[&[1, 2], &[3]]).as_deref(), Some(&7));
        for (device, tokens) in [("cpu", [&[1u32, 2][..], &[3]]), ("cuda:0", [&[1, 2], &[4]]), ("cuda:0", [&[1], &[2, 3]])] {
            assert!(cache.get(device, &tokens).is_none(), "{device} {tokens:?}");
        }
        assert!(cache.get("cuda:0", &[&[1, 2]]).is_none());
    }

    #[test]
    fn the_prompt_that_was_not_used_for_longest_makes_room() {
        let cache = PromptCache::with_capacity(100);
        for n in 0..3u32 {
            cache.put("cpu", &[&[n]], Arc::new(n), 33);
        }
        assert!(cache.get("cpu", &[&[0]]).is_some());
        cache.put("cpu", &[&[3]], Arc::new(3), 33);
        let held = |n: u32| cache.get("cpu", &[&[n]]).is_some();
        assert_eq!([held(0), held(1), held(2), held(3)], [true, false, true, true]);
        cache.put("cpu", &[&[4]], Arc::new(4), 101);
        assert!(cache.get("cpu", &[&[4]]).is_none(), "larger than the whole cache");
        assert!(cache.get("cpu", &[&[3]]).is_some(), "nothing else had to go for it");
        let off = PromptCache::with_capacity(0);
        off.put("cpu", &[&[1]], Arc::new(1), 4);
        assert!(off.get("cpu", &[&[1]]).is_none());
    }
}
