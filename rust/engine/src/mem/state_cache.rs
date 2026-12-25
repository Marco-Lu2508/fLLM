//! Checkpoints of the recurrent state, so that a model with recurrent layers (Gated DeltaNet in Qwen3.5 and Qwen3-Next, Mamba, RWKV, ...)
//! can skip the start of a prompt it has read before.
//!
//! A model with only attention layers reuses old KV blocks (`prefix_cache`). A recurrent layer folds the whole history into one small state
//! instead, so a block cannot be pointed at: the state *at the end of the shared start* has to be copied out when the prompt was read and put
//! back when a new prompt begins with the same tokens. That is the same idea as llama.cpp's context checkpoints. A checkpoint sits on a block
//! boundary (the KV blocks of the attention layers of a hybrid model come from the prefix cache up to the same point) and is keyed by the chain
//! hash of the tokens before it, which includes the deployment seed and the `cache_salt` of the request, so two tenants never share one.
//!
//! The checkpoints live in host memory under a byte budget. Eviction keeps a useful spread: a checkpoint that covers a long prefix of
//! its prompt is worth more (a successor prompt re-reads only what is after it), and among checkpoints of one prompt the ones of a
//! geometrically thinned ladder near the end are worth more than a dense cluster, so a branch anywhere still finds a nearby start. A
//! checkpoint of Qwen3.5-9B is about 100 MiB (the 16 sequence slots of the model take 1.6 GiB), so the default budget holds a handful: one per conversation that is still open.

use std::collections::HashMap;

/// What the user chose for `FLLM_STATE_CACHE` (and Settings > Engine): `auto` (the default), `off`, or a size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateCacheMode {
    /// On, with the default budget.
    Auto,
    Off,
    /// On, with this many bytes.
    Bytes(u64),
}

/// The default budget: room for about ten checkpoints of a 9B model.
pub const DEFAULT_BUDGET: u64 = 1 << 30;

impl StateCacheMode {
    /// `unset`, `auto`, `on`: automatic. `off`, `0`, `no`, `false`: off. A number with an optional `K`, `M`, `G` (powers of 1024): a budget.
    /// Anything else is automatic, so that a typo does not switch the feature off silently.
    pub fn parse(text: &str) -> StateCacheMode {
        let t = text.trim().to_ascii_lowercase();
        match t.as_str() {
            "" | "auto" | "on" | "yes" | "true" | "1" => StateCacheMode::Auto,
            "off" | "0" | "no" | "false" => StateCacheMode::Off,
            _ => {
                let (digits, unit) = t.split_at(t.find(|c: char| !c.is_ascii_digit()).unwrap_or(t.len()));
                let unit = unit.trim();
                let factor = match unit.strip_suffix("ib").or_else(|| unit.strip_suffix('b')).unwrap_or(unit) {
                    "" => 1,
                    "k" | "kib" => 1 << 10,
                    "m" | "mib" => 1 << 20,
                    "g" | "gib" => 1 << 30,
                    _ => return StateCacheMode::Auto,
                };
                match digits.parse::<u64>() {
                    Ok(n) if n > 0 => StateCacheMode::Bytes(n.saturating_mul(factor)),
                    _ => StateCacheMode::Auto,
                }
            }
        }
    }

    pub fn from_env() -> StateCacheMode {
        // FLLM_STATE_CACHE_BYTES (written by Settings > Engine) is a budget when the mode itself is not "off"
        let mode = StateCacheMode::parse(&std::env::var("FLLM_STATE_CACHE").unwrap_or_default());
        match (mode, std::env::var("FLLM_STATE_CACHE_BYTES").ok().map(|v| StateCacheMode::parse(&v))) {
            (StateCacheMode::Off, _) => StateCacheMode::Off,
            (StateCacheMode::Auto, Some(StateCacheMode::Bytes(n))) => StateCacheMode::Bytes(n),
            (m, _) => m,
        }
    }

    pub fn enabled(self) -> bool {
        self != StateCacheMode::Off
    }

    pub fn budget(self) -> u64 {
        match self {
            StateCacheMode::Bytes(n) => n,
            _ => DEFAULT_BUDGET,
        }
    }
}

struct Entry<S> {
    snapshot: S,
    tokens: usize,
    bytes: usize,
    used: u64,
    group: u64,
}

/// The checkpoints. `S` is the snapshot type (`SequenceSnapshot` in the runtime; a small stand-in in the tests).
pub struct StateCheckpoints<S> {
    map: HashMap<u64, Entry<S>>,
    bytes: usize,
    budget: u64,
    clock: u64,
    /// Bytes per conversation group, for the share bound.
    group_bytes: HashMap<u64, usize>,
    /// Group of the last ungrouped insert and its token count (a ladder of one prompt arrives with increasing tokens).
    last_group: u64,
    last_tokens: usize,
    pub hits: u64,
    pub stored: u64,
    pub evicted: u64,
}

impl<S: Clone> StateCheckpoints<S> {
    pub fn new(budget: u64) -> Self {
        StateCheckpoints { map: HashMap::new(), bytes: 0, budget, clock: 0, group_bytes: HashMap::new(), last_group: 0, last_tokens: 0, hits: 0, stored: 0, evicted: 0 }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn budget(&self) -> u64 {
        self.budget
    }

    pub fn contains(&self, hash: u64) -> bool {
        self.map.contains_key(&hash)
    }

    /// The share of the budget one conversation (one prompt chain) may hold at most: a quarter. A long prompt's spread goes
    /// first; the newest end/boundary checkpoint of every other chat goes last.
    const GROUP_SHARE: u64 = 4;

    /// Stores a checkpoint and returns the hashes that had to go. Eviction order: (1) checkpoints of a group over its share,
    /// shortest first; (2) the oldest group with more than one checkpoint, its shortest; (3) the globally oldest. The newest
    /// checkpoint always stays, even when it alone exceeds the budget.
    pub fn insert(&mut self, hash: u64, tokens: usize, bytes: usize, snapshot: S) -> Vec<u64> {
        self.clock += 1;
        // ungrouped callers: a checkpoint covering more than the previous one belongs to the same prompt's ladder,
        // anything else starts a new group (the runtime passes the real group through `insert_grouped`)
        let group = if tokens > self.last_tokens && self.map.contains_key(&self.last_group) || (tokens > self.last_tokens && self.last_tokens > 0) {
            self.last_group
        } else {
            hash
        };
        self.last_group = group;
        self.last_tokens = tokens;
        self.insert_inner(hash, group, tokens, bytes, snapshot)
    }

    /// Stores a checkpoint of conversation `group` (its chain identity): the per-prompt share bound applies to the group.
    pub fn insert_grouped(&mut self, hash: u64, group: u64, tokens: usize, bytes: usize, snapshot: S) -> Vec<u64> {
        self.clock += 1;
        self.last_group = group;
        self.last_tokens = tokens;
        self.insert_inner(hash, group, tokens, bytes, snapshot)
    }

    fn insert_inner(&mut self, hash: u64, group: u64, tokens: usize, bytes: usize, snapshot: S) -> Vec<u64> {
        if let Some(old) = self.map.remove(&hash) {
            self.bytes -= old.bytes;
            *self.group_bytes.entry(old.group).or_default() -= old.bytes;
        }
        self.map.insert(hash, Entry { snapshot, tokens, bytes, used: self.clock, group });
        self.bytes += bytes;
        *self.group_bytes.entry(group).or_default() += bytes;
        self.stored += 1;
        let mut dropped = Vec::new();
        let share = (self.budget / Self::GROUP_SHARE).max(1);
        while self.bytes as u64 > self.budget && self.map.len() > 1 {
            let Some(victim) = self.pick_victim(hash, share) else { break };
            if let Some(e) = self.map.remove(&victim) {
                self.bytes -= e.bytes;
                *self.group_bytes.entry(e.group).or_default() -= e.bytes;
                self.evicted += 1;
                dropped.push(victim);
            }
        }
        dropped
    }

    /// The next checkpoint to evict (never `except`): a group over its share loses its shortest first; then the oldest group
    /// still holding more than one checkpoint loses its shortest; then the globally oldest.
    fn pick_victim(&self, except: u64, share: u64) -> Option<u64> {
        // (1) a group over its share with more than one checkpoint (its spread): its shortest, newest excluded. A lone
        // checkpoint bigger than the share is a whole chat's state, not a spread, and is protected by rule (3) order.
        let mut counts_now: HashMap<u64, usize> = HashMap::new();
        for e in self.map.values() { *counts_now.entry(e.group).or_default() += 1; }
        let mut over: Vec<u64> = self.group_bytes.iter().filter(|(g, b)| **b as u64 > share && counts_now.get(*g).copied().unwrap_or(0) > 1).map(|(g, _)| *g).collect();
        over.sort_unstable();
        for g in over {
            if let Some(h) = self.shortest_in_group(g, except) {
                return Some(h);
            }
        }
        // (2) the oldest group with more than one checkpoint (by its newest entry's age ascending): its shortest
        let mut groups: Vec<(u64, u64)> = Vec::new(); // (oldest used in group, group)
        for (h, e) in &self.map {
            if *h == except { continue; }
            match groups.iter_mut().find(|(_, g)| *g == e.group) {
                Some(slot) => slot.0 = slot.0.min(e.used),
                None => groups.push((e.used, e.group)),
            }
        }
        groups.sort();
        // a group "with more than one checkpoint" - count first
        let mut counts: HashMap<u64, usize> = HashMap::new();
        for e in self.map.values() { *counts.entry(e.group).or_default() += 1; }
        for (_, g) in groups {
            if counts.get(&g).copied().unwrap_or(0) > 1 {
                if let Some(h) = self.shortest_in_group(g, except) {
                    return Some(h);
                }
            }
        }
        // (3) globally oldest, newest excluded
        self.map.iter().filter(|(h, _)| **h != except).min_by_key(|(_, e)| e.used).map(|(h, _)| *h)
    }

    fn shortest_in_group(&self, group: u64, except: u64) -> Option<u64> {
        self.map
            .iter()
            .filter(|(h, e)| e.group == group && **h != except)
            .min_by(|(_, a), (_, b)| a.tokens.cmp(&b.tokens).then_with(|| a.used.cmp(&b.used)))
            .map(|(h, _)| *h)
    }

    /// A copy of the checkpoint (the stored one stays for the next prompt) and the number of tokens it covers.
    pub fn take_copy(&mut self, hash: u64) -> Option<(S, usize)> {
        self.clock += 1;
        let clock = self.clock;
        let entry = self.map.get_mut(&hash)?;
        entry.used = clock;
        self.hits += 1;
        Some((entry.snapshot.clone(), entry.tokens))
    }

    pub fn values(&self) -> impl Iterator<Item = &S> {
        self.map.values().map(|e| &e.snapshot)
    }

    /// Drops one checkpoint (slot erase). Returns whether one was held.
    pub fn forget_one(&mut self, hash: u64) -> bool {
        if let Some(entry) = self.map.remove(&hash) {
            self.bytes -= entry.bytes;
            *self.group_bytes.entry(entry.group).or_default() -= entry.bytes;
            true
        } else {
            false
        }
    }

    pub fn tokens_of(&self, hash: u64) -> Option<usize> {
        self.map.get(&hash).map(|e| e.tokens)
    }

    pub fn clear(&mut self) -> usize {
        let n = self.map.len();
        self.map.clear();
        self.group_bytes.clear();
        self.bytes = 0;
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mode_reads_words_and_sizes_and_a_typo_stays_on() {
        use StateCacheMode::*;
        assert_eq!(StateCacheMode::parse(""), Auto);
        assert_eq!(StateCacheMode::parse(" Auto "), Auto);
        for off in ["off", "OFF", "0", "no", "false"] {
            assert_eq!(StateCacheMode::parse(off), Off, "{off}");
        }
        assert_eq!(StateCacheMode::parse("512M"), Bytes(512 << 20));
        assert_eq!(StateCacheMode::parse("2g"), Bytes(2 << 30));
        assert_eq!(StateCacheMode::parse("64KiB"), Bytes(64 << 10));
        assert_eq!(StateCacheMode::parse("1073741824"), Bytes(1 << 30));
        assert_eq!(StateCacheMode::parse("lots"), Auto, "a typo does not switch the feature off");
        assert_eq!(StateCacheMode::parse("12x"), Auto);
        assert!(Auto.enabled() && Bytes(1).enabled() && !Off.enabled());
        assert_eq!((Auto.budget(), Bytes(7).budget()), (DEFAULT_BUDGET, 7));
    }

    #[test]
    fn the_oldest_checkpoint_goes_first_and_a_hit_makes_one_young_again() {
        let mut c = StateCheckpoints::<Vec<u8>>::new(300);
        assert!(c.insert(1, 16, 100, vec![1]).is_empty());
        assert!(c.insert(2, 16, 100, vec![2]).is_empty());
        assert!(c.insert(3, 16, 100, vec![3]).is_empty());
        assert!(c.take_copy(1).is_some(), "1 is used, so 2 is now the oldest");
        assert_eq!(c.insert(4, 16, 100, vec![4]), vec![2]);
        assert!(c.contains(1) && !c.contains(2) && c.contains(3) && c.contains(4));
        assert_eq!((c.len(), c.bytes()), (3, 300));
        assert_eq!((c.stored, c.evicted, c.hits), (4, 1, 1));
    }

    #[test]
    fn the_newest_checkpoint_stays_even_when_it_alone_is_over_the_budget() {
        let mut c = StateCheckpoints::<u8>::new(50);
        assert!(c.insert(1, 16, 400, 1).is_empty());
        assert_eq!(c.insert(2, 32, 400, 2), vec![1]);
        assert!(c.contains(2) && !c.contains(1));
        assert_eq!(c.take_copy(2), Some((2, 32)));
    }

    #[test]
    fn storing_the_same_hash_again_replaces_it_without_double_counting() {
        let mut c = StateCheckpoints::<u8>::new(1000);
        c.insert(9, 16, 100, 1);
        c.insert(9, 32, 150, 2);
        assert_eq!((c.len(), c.bytes()), (1, 150));
        assert_eq!(c.take_copy(9), Some((2, 32)));
        assert_eq!(c.clear(), 1);
        assert_eq!((c.len(), c.bytes()), (0, 0));
        assert!(c.take_copy(9).is_none());
    }

    #[test]
    fn eviction_keeps_the_spread_of_one_long_prompt() {
        // one long prompt leaves a ladder (16, 128, 512, 2048, 8192 tokens); keeping only three must drop the short ones, not the
        // near-tail ones, so a branch anywhere still resumes close to where it diverges
        let mut c = StateCheckpoints::<u8>::new(300);
        for (hash, tokens) in [(1u64, 16usize), (2, 128), (3, 512), (4, 2048), (5, 8192)] {
            c.insert(hash, tokens, 100, hash as u8);
        }
        assert_eq!(c.len(), 3);
        assert!(c.contains(5) && c.contains(4) && c.contains(3), "the longest checkpoints stay");
        assert!(!c.contains(1) && !c.contains(2), "the short ones of the ladder go first");
        // among checkpoints that cover the same, a hit still makes one the youngest
        let mut c = StateCheckpoints::<u8>::new(200);
        c.insert(1, 16, 100, 1);
        c.insert(2, 16, 100, 2);
        assert!(c.take_copy(1).is_some());
        c.insert(3, 16, 100, 3);
        assert!(c.contains(1) && c.contains(3) && !c.contains(2), "the checkpoint just used stays, the idle equal one goes");
    }
}
#[cfg(test)]
mod review_probe {
    use super::*;
    /// 1 GiB budget, states of 100 MiB (Qwen3.5-9B): five open chats, then one long document is read.
    #[test]
    fn review_one_long_prompt_does_not_throw_out_all_other_chats() {
        let mut c = StateCheckpoints::<u8>::new(1 << 30);
        for h in 1..=5u64 { c.insert(h, 6000, 100 << 20, 0); }
        for (i, t) in [500usize, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 7500, 8000].into_iter().enumerate() { c.insert(100 + i as u64, t, 100 << 20, 0); }
        let left = (1..=5u64).filter(|h| c.contains(*h)).count();
        assert!(left >= 3, "{left} of 5 other chats still have their state");
    }
}
