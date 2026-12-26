//! `/metrics` lines and the Studio status for the hot-expert cache.

use super::*;

/// What the Studio and `/metrics` show (a snapshot, so the lock is held only to copy).
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub configured: bool,
    pub label: String,
    pub slots: usize,
    pub filled: usize,
    pub total_experts: usize,
    pub expert_bytes: u64,
    pub occupied_bytes: u64,
    pub share: f64,
    pub hits: u64,
    pub misses: u64,
    pub hit_ratio: f64,
    pub promotions: u64,
    pub fills: u64,
    pub bytes_uploaded: u64,
    pub adapt: bool,
    pub deterministic: bool,
    /// Adaptation rounds so far (one per token step).
    pub rounds: u64,
    pub failures: u64,
    pub emptied: u64,
    pub failures_by_reason: Vec<(String, u64)>,
    pub deferred: u64,
    pub promote_cost_per_byte_s: f64,
    pub miss_cost_per_byte_s: f64,
    pub promote_share: f64,
}

pub fn snapshot() -> Option<Snapshot> {
    let shared = shared()?;
    let p = shared.policy.lock().unwrap_or_else(|e| e.into_inner());
    let s = p.stats();
    Some(Snapshot {
        configured: true,
        label: shared.label.clone(),
        slots: s.slots_total,
        filled: s.slots_filled,
        total_experts: shared.total_experts,
        expert_bytes: shared.expert_bytes_total,
        occupied_bytes: p.occupied_bytes(),
        share: if shared.total_experts == 0 { 1.0 } else { s.slots_total as f64 / shared.total_experts as f64 },
        hits: s.hits,
        misses: s.misses,
        hit_ratio: s.hit_ratio(),
        promotions: s.promotions,
        fills: s.fills,
        bytes_uploaded: s.bytes_uploaded,
        adapt: shared.adapt,
        deterministic: shared.deterministic,
        rounds: s.rounds,
        failures: s.failures,
        emptied: s.emptied,
        failures_by_reason: s.failures_by_reason.clone(),
        deferred: s.deferred,
        promote_cost_per_byte_s: s.promote_cost_per_byte_s,
        miss_cost_per_byte_s: s.miss_cost_per_byte_s,
        promote_share: s.promote_share,
    })
}

/// The Prometheus lines of `/metrics` (nothing when no loaded model has the GPU expert cache).
pub fn render_metrics(out: &mut String) {
    use std::fmt::Write;
    let Some(s) = snapshot() else { return };
    let mut line = |name: &str, kind: &str, help: &str, value: String| {
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}");
    };
    line("fllm_gpu_expert_cache_slots", "gauge", "Expert slots in graphics memory across all routed layers", s.slots.to_string());
    line("fllm_gpu_expert_cache_filled", "gauge", "Slots holding a resident expert", s.filled.to_string());
    line("fllm_gpu_expert_cache_experts_total", "gauge", "Routed experts of the model", s.total_experts.to_string());
    line("fllm_gpu_expert_cache_expert_bytes", "gauge", "Bytes of all routed experts", s.expert_bytes.to_string());
    line("fllm_gpu_expert_cache_occupied_bytes", "gauge", "Bytes of the resident experts in graphics memory", s.occupied_bytes.to_string());
    line("fllm_gpu_expert_cache_share", "gauge", "Share of the routed experts that have a slot", format!("{:.6}", s.share));
    line("fllm_gpu_expert_cache_hits_total", "counter", "Routed experts that were resident on the device (union over the rows of a pass, per layer)", s.hits.to_string());
    line("fllm_gpu_expert_cache_misses_total", "counter", "Routed experts that were not resident on the device", s.misses.to_string());
    line("fllm_gpu_expert_cache_hit_ratio", "gauge", "Share of routed experts that were resident on the device", format!("{:.6}", s.hit_ratio));
    line("fllm_gpu_expert_cache_promotions_total", "counter", "Hot missing experts promoted into a slot", s.promotions.to_string());
    line("fllm_gpu_expert_cache_fills_total", "counter", "Empty slots filled at start or during adaptation", s.fills.to_string());
    line("fllm_gpu_expert_cache_bytes_uploaded_total", "counter", "Expert bytes uploaded to the device by promotions and fills", s.bytes_uploaded.to_string());
    line("fllm_gpu_expert_cache_rounds_total", "counter", "Adaptation rounds (one per token step)", s.rounds.to_string());
    line("fllm_gpu_expert_cache_failures_total", "counter", "Promotions cancelled after a failed staging or upload", s.failures.to_string());
    line("fllm_gpu_expert_cache_emptied_total", "counter", "Promotions emptied after a failed upload had already written bytes (slot free, victim missing)", s.emptied.to_string());
    line("fllm_gpu_expert_cache_deferred_total", "counter", "Promotions deferred by the price gate or the promotion-time share bound", s.deferred.to_string());
    line("fllm_gpu_expert_cache_promote_cost_seconds_per_byte", "gauge", "Measured staging price, seconds per uploaded byte", format!("{:.6e}", s.promote_cost_per_byte_s));
    line("fllm_gpu_expert_cache_miss_cost_seconds_per_byte", "gauge", "Measured host cost of a missing expert, seconds per byte", format!("{:.6e}", s.miss_cost_per_byte_s));
    line("fllm_gpu_expert_cache_promote_share", "gauge", "Share of the token time the named promotions took (windowed)", format!("{:.6}", s.promote_share));
    line("fllm_gpu_expert_cache_adapt", "gauge", "1 when the resident set adapts while the model runs", u8::from(s.adapt).to_string());
    line("fllm_gpu_expert_cache_deterministic", "gauge", "1 when the resident set is fixed (no adaptation)", u8::from(s.deterministic).to_string());
    drop(line);
    if !s.failures_by_reason.is_empty() {
        let _ = writeln!(out, "# HELP fllm_gpu_expert_cache_failures_by_reason_total Promotions cancelled or emptied, by normalized reason");
        let _ = writeln!(out, "# TYPE fllm_gpu_expert_cache_failures_by_reason_total counter");
        for (reason, count) in &s.failures_by_reason {
            let _ = writeln!(out, "fllm_gpu_expert_cache_failures_by_reason_total{{reason=\"{reason}\"}} {count}");
        }
    }
}

/// The Studio status field next to `expert_streaming`: `null` when no model has the cache.
pub fn status_json() -> serde_json::Value {
    let Some(s) = snapshot() else { return serde_json::Value::Null };
    serde_json::json!({
        "slots": s.slots,
        "filled": s.filled,
        "experts_total": s.total_experts,
        "expert_bytes": s.expert_bytes,
        "occupied_bytes": s.occupied_bytes,
        "share": s.share,
        "hit_ratio": s.hit_ratio,
        "hits": s.hits,
        "misses": s.misses,
        "promotions": s.promotions,
        "fills": s.fills,
        "bytes_uploaded": s.bytes_uploaded,
        "rounds": s.rounds,
        "failures": s.failures,
        "emptied": s.emptied,
        "failures_by_reason": s.failures_by_reason.iter().map(|(k, v)| serde_json::json!([k, v])).collect::<Vec<_>>(),
        "deferred": s.deferred,
        "promote_cost_per_byte_s": s.promote_cost_per_byte_s,
        "miss_cost_per_byte_s": s.miss_cost_per_byte_s,
        "promote_share": s.promote_share,
        "adapt": s.adapt,
        "deterministic": s.deterministic,
        "label": s.label,
    })
}

