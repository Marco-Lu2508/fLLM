//! The shared policy of the loaded model (metrics and Studio).

use super::*;

/// The shared policy of the loaded model, for the metrics and the Studio status. Set when the device
/// weights are built and cleared when the decoder is dropped (tests load several models in one process,
/// the most recently built one wins, like the metrics of the host cache).
pub struct Shared {
    pub policy: Mutex<Policy>,
    pub label: String,
    pub total_experts: usize,
    pub expert_bytes_total: u64,
    pub adapt: bool,
    pub deterministic: bool,
    /// Model file path, for the saved profile (empty: nothing is saved).
    pub model_path: String,
    /// Real layer number of every policy position (position -> layer), so the saved profile can store
    /// real layer numbers and a layer with leading dense layers round-trips unchanged.
    pub layer_of_pos: Vec<usize>,
}

static SHARED: Mutex<Option<std::sync::Arc<Shared>>> = Mutex::new(None);

/// Register the loaded model's policy.
pub fn register(shared: std::sync::Arc<Shared>) {
    *SHARED.lock().unwrap_or_else(|e| e.into_inner()) = Some(shared);
}

/// The most recently registered policy.
pub fn shared() -> Option<std::sync::Arc<Shared>> {
    SHARED.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Forget the shared policy (a decoder that is dropped; only when it is still the registered one).
pub fn unregister(shared: &std::sync::Arc<Shared>) {
    let mut slot = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    if slot.as_ref().is_some_and(|s| std::sync::Arc::ptr_eq(s, shared)) {
        *slot = None;
    }
}

