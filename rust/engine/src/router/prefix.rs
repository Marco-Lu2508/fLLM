//! Prefix-aware routing: which backend holds the blocks of a prompt.
//!
//! Two sources decide, in order:
//! 1. The backend advertises its cached prefix blocks (`GET /admin/prefix-blocks` of the
//!    engine: the chain hashes of the blocks it holds, newest first). The router asks every
//!    routable backend for the hashes of the prompt (it computes the chain itself from the
//!    token ids — see `block_hashes`) and picks the backend with the longest matching
//!    prefix. The answer list is cached for a few seconds, so the asking costs nothing per
//!    request when the fleet is idle.
//! 2. Without token ids (a chat request the router does not tokenize) the old text hash
//!    decides: the same prefix goes to the same backend, weighted.
//!
//! The chain hashing mirrors the engine exactly: `Scheduler::cached_prompt_chain` starts
//! at 0 and chains with `mem::prefix_cache::PrefixCache::hash_chain`, so a hash the router
//! computes names the block the engine holds. (The deployment seed `prefix_seed()` enters
//! only through the salted identity below.) Requests with a `cache_salt`, with media, or
//! against a salted engine never take the block path: their blocks live under another
//! identity, and the text hash keeps them together.
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::mem::prefix_cache::PrefixCache;

use super::backend::Backend;

/// How long an advertised block list stays fresh.
const ADVERTISE_TTL: Duration = Duration::from_secs(5);

/// The block hashes of the first `full_blocks` blocks of `tokens` (the engine's chain).
pub fn block_hashes(tokens: &[i64], block_size: usize) -> Vec<u64> {
    let size = block_size.max(1);
    let full = tokens.len() / size;
    let mut hashes = Vec::with_capacity(full);
    let mut prev = 0u64; // the engine's chain starts at 0 (Scheduler::cached_prompt_chain)
    for block in 0..full {
        prev = PrefixCache::hash_chain(prev, &tokens[block * size..(block + 1) * size]);
        hashes.push(prev);
    }
    hashes
}

/// The advertised blocks of one backend (hash -> position), with their fetch time.
pub struct Advertised {
    hashes: std::collections::HashSet<u64>,
    fetched: Instant,
}

pub struct BlockIndex {
    per_backend: Mutex<HashMap<String, Advertised>>,
}

impl Default for BlockIndex {
    fn default() -> Self {
        BlockIndex::new()
    }
}

impl BlockIndex {
    pub fn new() -> BlockIndex {
        BlockIndex { per_backend: Mutex::new(HashMap::new()) }
    }

    /// Stores the advertised hashes of one backend.
    pub fn store(&self, url: &str, hashes: &[u64]) {
        let mut guard = self.per_backend.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(url.to_owned(), Advertised { hashes: hashes.iter().copied().collect(), fetched: Instant::now() });
    }

    /// Whether the advertised list of a backend is still fresh.
    pub fn fresh(&self, url: &str) -> bool {
        let guard = self.per_backend.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(url).is_some_and(|adv| adv.fetched.elapsed() < ADVERTISE_TTL)
    }

    /// Whether a backend advertises any blocks at all (fresh or not): the gate for
    /// spending a render request on it (point 8: render only when more than one
    /// candidate advertises, where the answer can change the pick).
    pub fn has_entries(&self, url: &str) -> bool {
        let guard = self.per_backend.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(url).is_some_and(|adv| !adv.hashes.is_empty())
    }

    /// The longest prefix of `hashes` (in blocks) this backend advertises.
    pub fn match_len(&self, url: &str, hashes: &[u64]) -> usize {
        let guard = self.per_backend.lock().unwrap_or_else(|e| e.into_inner());
        let Some(adv) = guard.get(url) else { return 0 };
        let mut matched = 0;
        for hash in hashes {
            if adv.hashes.contains(hash) {
                matched += 1;
            } else {
                break;
            }
        }
        matched
    }
}

/// The backend with the longest advertised prefix of the prompt; `None` when no backend
/// advertises a shared block (the caller falls back to the hash pick). A tie at the best
/// length — the common case once every backend holds the shared first blocks — is broken
/// load-aware (the lightest tied backend, then the session hash): a plain first-wins tie
/// would pin every new session to the first backend in the list and freeze the others
/// (the rolling-update step-4 shape).
pub fn pick_by_blocks(index: &BlockIndex, backends: &[std::sync::Arc<Backend>], hashes: &[u64], session: u64) -> Option<std::sync::Arc<Backend>> {
    if hashes.is_empty() {
        return None;
    }
    let mut best_len = 0usize;
    let mut tied: Vec<std::sync::Arc<Backend>> = Vec::new();
    for backend in backends {
        if !backend.is_routable() {
            continue;
        }
        let matched = index.match_len(&backend.url(), hashes);
        if matched > best_len {
            best_len = matched;
            tied.clear();
            tied.push(backend.clone());
        } else if matched == best_len && matched > 0 {
            tied.push(backend.clone());
        }
    }
    if tied.is_empty() {
        return None;
    }
    if tied.len() == 1 {
        return tied.into_iter().next();
    }
    let loads: Vec<f64> = tied.iter().map(|backend| super::proxy::backend_load(backend)).collect();
    let lightest = loads.iter().copied().fold(f64::INFINITY, f64::min);
    let candidates: Vec<std::sync::Arc<Backend>> = tied
        .iter()
        .zip(&loads)
        .filter(|(_, load)| **load <= lightest + 1.0)
        .map(|(backend, _)| (*backend).clone())
        .collect();
    super::session::pick_for_new_session(session, &candidates).or_else(|| tied.into_iter().next())
}

#[cfg(test)]
mod tests {
    use super::super::config::BackendSpec;
    use super::*;

    fn backend(url: &str) -> std::sync::Arc<Backend> {
        std::sync::Arc::new(Backend::new(BackendSpec::plain(url)))
    }

    #[test]
    fn the_router_chain_equals_the_engine_chain_for_a_real_prompt() {
        // the engine's own chain (Scheduler::cached_prompt_chain) over a real token seq
        let tokens: Vec<i64> = (0..48).collect();
        let scheduler = crate::scheduler::Scheduler::new(
            crate::scheduler::SchedulerConfig { block_size: 16, ..Default::default() },
            crate::mem::block_allocator::BlockManager::new(64, 4).unwrap(),
            None,
            256,
        );
        let engine_hashes: Vec<u64> = scheduler.cached_prompt_chain(&tokens).iter().map(|(hash, _, _)| *hash).collect();
        assert_eq!(block_hashes(&tokens, 16), engine_hashes, "router hash must equal engine hash for a real prompt");
        let first = block_hashes(&tokens, 16);
        assert_eq!(first.len(), 3);
        // the same tokens give the same chain on every call (the engine contract)
        assert_eq!(first, block_hashes(&tokens, 16));
        // a different last block leaves the shared prefix intact
        let mut other = tokens.clone();
        other[47] = 999;
        let second = block_hashes(&other, 16);
        assert_eq!(first[..2], second[..2]);
        assert_ne!(first[2], second[2]);
    }

    #[test]
    fn the_longest_advertised_prefix_wins() {
        let index = BlockIndex::new();
        let a = backend("http://a");
        let b = backend("http://b");
        index.store("http://a", &[10, 20]);
        index.store("http://b", &[10, 20, 30, 40]);
        let picked = pick_by_blocks(&index, &[a, b], &[10, 20, 30], 7).unwrap();
        assert_eq!(picked.url(), "http://b");
        assert!(pick_by_blocks(&index, &[backend("http://a")], &[99], 7).is_none(), "no shared block: no pick");
    }
    #[test]
    fn a_tie_at_the_best_prefix_is_broken_by_load_not_by_list_order() {
        // both backends advertise the same blocks (the common case once the
        // fleet warmed up): the pick must spread by load, not pin to the first
        let index = BlockIndex::new();
        let a = backend("http://a");
        let b = backend("http://b");
        index.store("http://a", &[10, 20]);
        index.store("http://b", &[10, 20]);
        // b carries in-flight work: the tie goes to a
        let _held_b = b.begin_request();
        let picked = pick_by_blocks(&index, &[b.clone(), a.clone()], &[10, 20], 7).unwrap();
        assert_eq!(picked.url(), "http://a", "the loaded backend loses the tie even when listed first");
        drop(_held_b);
        // equal load: the session hash spreads (both backends are picked over many sessions)
        let mut seen = std::collections::HashSet::new();
        for session in 0..64u64 {
            seen.insert(pick_by_blocks(&index, &[a.clone(), b.clone()], &[10, 20], session).unwrap().url());
        }
        assert_eq!(seen.len(), 2, "equal ties spread over both backends: {seen:?}");
    }

}
