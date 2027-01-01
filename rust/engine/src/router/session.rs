//! Session stickiness and canary weights.
//!
//! A session (one conversation: the same prefix hash over its turns) sticks to the backend
//! it started on, as long as that backend stays healthy and not draining. New sessions are
//! spread by backend weight; a backend with a `canary_weight` (0..=1) additionally takes
//! that share of *new* sessions until an operator drains it or sets the weight to 0.
//! Stickiness never overrides health: a dead backend loses its sessions to the next healthy
//! one (the prefix cache on the new backend is cold, but the answer is the same).
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::backend::Backend;

/// The session table: session hash -> backend. Bounded; the oldest entries fall out.
pub struct SessionTable {
    map: HashMap<u64, Arc<Backend>>,
    capacity: usize,
    order: std::collections::VecDeque<u64>,
}

impl SessionTable {
    pub fn new(capacity: usize) -> SessionTable {
        SessionTable { map: HashMap::new(), capacity: capacity.max(1), order: std::collections::VecDeque::new() }
    }

    /// The backend of a session when it is still usable, else `None`.
    pub fn get(&self, session: u64) -> Option<Arc<Backend>> {
        let backend = self.map.get(&session)?;
        backend.is_routable().then(|| backend.clone())
    }

    /// Binds a session to a backend (evicting the oldest entries over capacity).
    pub fn put(&mut self, session: u64, backend: Arc<Backend>) {
        if !self.map.contains_key(&session) {
            self.order.push_back(session);
            while self.map.len() >= self.capacity {
                match self.order.pop_front() {
                    Some(oldest) => {
                        self.map.remove(&oldest);
                    }
                    None => break,
                }
            }
        }
        self.map.insert(session, backend);
    }

    /// Number of bound sessions.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }
}

/// Shared session table of one router.
pub type SharedSessions = Arc<Mutex<SessionTable>>;

pub fn new_sessions(capacity: usize) -> SharedSessions {
    Arc::new(Mutex::new(SessionTable::new(capacity)))
}

/// The backend for a new session: a canary takes its share first (by hash of the session,
/// so the share is stable per session); everyone else — including the canary backend for
/// the sessions outside its share — goes through the weighted pick over the non-canary
/// backends, so the canary never also collects the weighted tail.
pub fn pick_for_new_session(session_hash: u64, backends: &[Arc<Backend>]) -> Option<Arc<Backend>> {
    let routable: Vec<&Arc<Backend>> = backends.iter().filter(|b| b.is_routable()).collect();
    if routable.is_empty() {
        return None;
    }
    // canary share: fraction of the hash space below canary_weight * 2^64
    let unit = u64::MAX as f64;
    for backend in &routable {
        let share = backend.spec().canary_weight;
        if share > 0.0 && (session_hash as f64) < share * unit {
            return Some((*backend).clone());
        }
    }
    // outside every canary share: the weighted pick over the non-canary backends only
    let stable: Vec<&Arc<Backend>> = routable.iter().copied().filter(|b| b.spec().canary_weight <= 0.0).collect();
    let pool: &[&Arc<Backend>] = if stable.is_empty() { routable.as_slice() } else { stable.as_slice() };
    let total: u32 = pool.iter().map(|b| b.spec().weight.max(1)).sum();
    let mut slot = session_hash % u64::from(total.max(1));
    for backend in pool {
        let weight = u64::from(backend.spec().weight.max(1));
        if slot < weight {
            return Some((*backend).clone());
        }
        slot -= weight;
    }
    pool.first().map(|b| (*b).clone())
}

#[cfg(test)]
mod tests {
    use super::super::config::BackendSpec;
    use super::*;

    fn backend(url: &str, weight: u32, canary: f64) -> Arc<Backend> {
        let mut spec = BackendSpec::plain(url);
        spec.weight = weight;
        spec.canary_weight = canary;
        Arc::new(Backend::new(spec))
    }

    #[test]
    fn a_session_sticks_until_its_backend_is_gone() {
        let a = backend("http://a", 1, 0.0);
        let b = backend("http://b", 1, 0.0);
        let table_m = Mutex::new(SessionTable::new(16));
        table_m.lock().unwrap().put(7, a.clone());
        assert_eq!(table_m.lock().unwrap().get(7).unwrap().url(), "http://a");
        a.set_draining(true);
        assert!(table_m.lock().unwrap().get(7).is_none(), "a draining backend loses its sessions");
        let _ = &b;
    }

    #[test]
    fn canary_takes_its_share_of_new_sessions() {
        let stable = backend("http://stable", 1, 0.0);
        let canary = backend("http://canary", 1, 0.2);
        let list = vec![stable, canary];
        let mut hits = 0;
        for i in 0..100u64 {
            let hash = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            if pick_for_new_session(hash, &list).unwrap().url() == "http://canary" {
                hits += 1;
            }
        }
        assert!((10..=35).contains(&hits), "about a fifth of the sessions: {hits}");
    }

    #[test]
    fn a_draining_canary_gets_no_new_sessions() {
        let stable = backend("http://stable", 1, 0.0);
        let canary = backend("http://canary", 1, 1.0);
        canary.set_draining(true);
        let list = vec![stable, canary];
        for i in 0..16u64 {
            let picked = pick_for_new_session(i.wrapping_mul(12345), &list).unwrap();
            assert_eq!(picked.url(), "http://stable", "a draining canary is skipped");
        }
    }
}
