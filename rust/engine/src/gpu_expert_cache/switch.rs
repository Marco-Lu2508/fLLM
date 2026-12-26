//! The `--gpu-expert-cache` switch and the process-wide slot plan.

use super::*;

/// Parse the switch value (`--gpu-expert-cache`, `FLLM_GPU_EXPERT_CACHE`): `auto`, `off`, or a size in
/// MiB (`4096`), with a suffix (`512M`, `8G`, `8GiB`, `1.5G`), like `--expert-cache-mb`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Switch {
    Auto,
    Bytes(u64),
    Off,
    /// That share (0 to 100) of the routed experts get a slot: an artificial budget for tests
    /// and for measuring the card with a smaller cache than it could hold.
    Percent(f64),
}

/// Parse `auto`, `off`, or a size. `Percent(p)` of the experts (0 to 100) is accepted for tests and
/// artificial budgets (`30%`): it is resolved against the total expert count by the caller.
pub fn parse_switch(text: &str) -> Result<Switch, String> {
    let t = text.trim().to_ascii_lowercase();
    match t.as_str() {
        "auto" | "" => return Ok(Switch::Auto),
        "off" | "none" | "disabled" => return Ok(Switch::Off),
        _ => {}
    }
    if let Some(p) = t.strip_suffix('%') {
        let v: f64 = p.trim().parse().map_err(|_| format!("invalid --gpu-expert-cache value '{text}' (use auto, off, a size such as 8G, or a percent such as 30%)"))?;
        if !v.is_finite() || v < 0.0 || v > 100.0 {
            return Err(format!("invalid --gpu-expert-cache percent '{text}' (0 to 100)"));
        }
        return Ok(Switch::Percent(v));
    }
    let split = t.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(t.len());
    let (number, unit) = t.split_at(split);
    let n: f64 = number.parse().map_err(|_| format!("invalid --gpu-expert-cache size '{text}' (use auto, off, or a size such as 4096, 512M, 8G)"))?;
    let mib = match unit.trim() {
        "" | "m" | "mb" | "mib" => 1.0,
        "g" | "gb" | "gib" => 1024.0,
        "k" | "kb" | "kib" => 1.0 / 1024.0,
        "t" | "tb" | "tib" => 1024.0 * 1024.0,
        _ => return Err(format!("invalid --gpu-expert-cache size '{text}' (use auto, off, or a size such as 4096, 512M, 8G))")),
    };
    if !n.is_finite() || n < 0.0 {
        return Err(format!("invalid --gpu-expert-cache size '{text}'"));
    }
    Ok(Switch::Bytes((n * mib * 1048576.0) as u64))
}

/// The switch in force: the environment (`FLLM_GPU_EXPERT_CACHE`) unless the command line set one.
pub fn switch() -> Switch {
    if let Some(s) = *VALUE.lock().unwrap_or_else(|e| e.into_inner()) {
        return s;
    }
    match std::env::var("FLLM_GPU_EXPERT_CACHE") {
        Ok(v) => parse_switch(&v).unwrap_or(Switch::Auto),
        Err(_) => Switch::Auto,
    }
}

/// Set the switch from the command line (`--gpu-expert-cache`); it wins over the environment.
pub fn configure(value: Switch) {
    *VALUE.lock().unwrap_or_else(|e| e.into_inner()) = Some(value);
}

/// Adaptation on or off: on unless `FLLM_GPU_EXPERT_CACHE_NO_ADAPT=1` (then the resident set is fixed
/// from the start or from the saved profile, never changed while running). A test may force the
/// choice with [`set_adapt_for_test`] without touching the environment.
pub fn adapt_enabled() -> bool {
    if let Ok(slot) = ADAPT_TEST_OVERRIDE.lock() {
        if let Some(v) = *slot {
            return v;
        }
    }
    !std::env::var("FLLM_GPU_EXPERT_CACHE_NO_ADAPT").is_ok_and(|v| matches!(v.trim(), "1" | "true" | "on"))
}

static ADAPT_TEST_OVERRIDE: Mutex<Option<bool>> = Mutex::new(None);

/// The policy settings of a decoder. In the unit tests the price gate is off: it reads the clock, and a test about what a promotion does would promote
/// something on one machine and nothing on another. The gate has its own tests with given prices.
pub(crate) fn decoder_policy_config() -> PolicyConfig {
    #[cfg(test)]
    return PolicyConfig { promote_cost_per_byte_s: 0.0, miss_cost_per_byte_s: 0.0, ..PolicyConfig::default() };
    #[cfg(not(test))]
    PolicyConfig::default()
}

/// The slot plan, the switch and the adaptation flag belong to the process. Every test that sets one of them holds this lock until its decoder is
/// Force the adaptation choice for the rest of the process (tests only: the CPU backend runs with an
/// artificial slot budget and must exercise both the adaptive and the fixed set).
pub fn set_adapt_for_test(v: bool) {
    if let Ok(mut slot) = ADAPT_TEST_OVERRIDE.lock() {
        *slot = Some(v);
    }
}

static VALUE: Mutex<Option<Switch>> = Mutex::new(None);

/// How many experts of `Switch` are worth: `Auto` takes `auto_slots` (the planner's number), `Bytes`
/// divides by the average expert size, `Percent` takes that share of all experts, `Off` none.
pub fn switch_slots(value: Switch, total_experts: usize, avg_expert_bytes: u64, auto_slots: usize) -> usize {
    match value {
        Switch::Auto => auto_slots.min(total_experts),
        Switch::Off => 0,
        Switch::Bytes(b) => b.checked_div(avg_expert_bytes).map_or(0, |n| (n as usize).min(total_experts)),
        Switch::Percent(p) => ((total_experts as f64 * p / 100.0) as usize).min(total_experts),
    }
}

