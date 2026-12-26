//! The hot-expert cache policy for mixture-of-experts models that do not fit in graphics memory
//! (see docs/moe-streaming.md, section 2 and 6 for the gap this fills).
//!
//! Placement: attention, norms, routers, shared experts, the output head and every layer's KV cache go to
//! the device first. The graphics memory that is left (respecting the utilization the caller computed and a
//! reserve) becomes a pool of expert slots spread over all routed layers. A slot holds one expert; the set
//! of resident experts adapts while the model runs: a hot missing expert replaces the coldest resident one.
//!
//! The policy is a pure module without device code. Its state is flat arrays sized by the number of experts
//! (counts, slot assignment, admission round, in-flight and staged flags) plus the slot table, so its memory
//! is bounded by the model from the start and never grows while tokens run. A routing event touches only the
//! chosen experts. One adaptation round per token decays every count and, in a single pass over the flat
//! arrays, collects the hottest missing experts, the coldest eligible residents and the empty slots; the
//! promotions it names are staged (the victim still counts as resident and the incoming one as missing)
//! until the caller applies them with [`Policy::apply`] after the staged bytes reached the device, or
//! cancels them with [`Policy::cancel_staged`] when staging failed. There are no heaps, so no count can go
//! stale: the victim is always the resident with the smallest present count.
//!
//! The idea (a pool of slots across all layers, decayed counts, promotion of a hot miss over the coldest
//! resident expert, a saved ranking per model) follows Strata's VRAM expert cache
//! (https://github.com/niko1221/strata, MIT licence; see THIRD_PARTY.md). Every line here is fLLM's own:
//! Strata slots hold packed blobs of one size and are filled from a RAM copy, fLLM slots hold three
//! projections of one expert of one layer and are filled from the memory-mapped file, and the promoted set
//! here is bounded in bytes per round and never replaces a slot that work in flight still reads.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

mod policy;
mod profile;
mod state;
mod metrics;
mod switch;

pub use metrics::{render_metrics, snapshot, status_json, Snapshot};
pub use policy::{ExpertKey, Policy, PolicyConfig, Promotion, SlotOf, Stats};
pub(crate) use policy::trace_routing_for_test;
pub use profile::{load_profile, profile_file_default, save_profile, PROFILE_VERSION};
pub use state::{register, shared, unregister, Shared};
pub use switch::{adapt_enabled, configure, parse_switch, set_adapt_for_test, switch, switch_slots, Switch};
pub(crate) use switch::decoder_policy_config;

#[cfg(test)]
pub(crate) fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests;
