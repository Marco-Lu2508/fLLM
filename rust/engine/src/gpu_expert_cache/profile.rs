//! The saved per-model ranking profile file.

use super::*;

/// The profile file of a model identity: `FLLM_GPU_EXPERT_PROFILE=FILE` names it explicitly (tests,
/// one profile per kind of work); otherwise the cache directory of the autotune cache, named by the
/// identity (which carries no path, so the file follows the model, not the folder it sits in).
pub fn profile_file_default(model_id: &str) -> PathBuf {
    if let Some(p) = std::env::var_os("FLLM_GPU_EXPERT_PROFILE") {
        return PathBuf::from(p);
    }
    if cfg!(test) {
        // Tests never write into the user's cache folder: their own scratch folder instead.
        return std::env::temp_dir().join("fllm-gpu-expert-profile-tests").join(format!("fllm-gpu-expert-profile-{}.json", model_id.replace([':', '/'], "-")));
    }
    match crate::autotune::cache_dir_with(&|name| std::env::var_os(name), cfg!(windows)) {
        Some(dir) => dir.join(format!("fllm-gpu-expert-profile-{}.json", model_id.replace([':', '/'], "-"))),
        None => PathBuf::from(format!("fllm-gpu-expert-profile-{}.json", model_id.replace([':', '/'], "-"))),
    }
}

/// Read a saved profile (`{"version":2,"model":"...","slots":N,"ranking":[[layer,expert],...]}` with
/// real layer numbers, hottest first): the ranking. Files of another version (the first version stored
/// policy positions, which a model with leading dense layers reads shifted) or of another model are
/// ignored, like Strata's (a stale profile must never make a start wrong, only slower). `slots` is the
/// current slot count; the caller fills any slots the ranking leaves empty evenly.
pub fn load_profile(path: &Path, model_path: &str, slots: usize) -> Option<Vec<ExpertKey>> {
    let _ = slots;
    let text = std::fs::read_to_string(path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    if v.get("version")?.as_u64()? != PROFILE_VERSION {
        return None;
    }
    if v.get("model")?.as_str()? != model_path {
        return None;
    }
    let order: Vec<ExpertKey> = v
        .get("ranking")?
        .as_array()?
        .iter()
        .filter_map(|pair| {
            let a = pair.as_array()?;
            Some(ExpertKey { layer: a.first()?.as_u64()? as usize, expert: a.get(1)?.as_u64()? as usize })
        })
        .collect();
    Some(order)
}

/// Version of the profile file format: 2 stores real layer numbers (1 stored policy positions).
pub const PROFILE_VERSION: u64 = 2;

/// Write the ranking of `policy` (the resident set first, then by count) as the small JSON profile,
/// with real layer numbers (`layer_of_pos[pos]`). Written at the end of a run (the decoder's drop) and
/// at most once a minute while running, so a crash keeps the last minute and not the whole learning.
/// Returns whether the file was written.
pub fn save_profile(path: &Path, model_path: &str, policy: &Policy, layer_of_pos: &[usize]) -> bool {
    let ranking = policy.ranking();
    let v = serde_json::json!({
        "version": PROFILE_VERSION,
        "model": model_path,
        "slots": policy.slot_count(),
        "filled": policy.filled(),
        "ranking": ranking.iter().map(|k| [layer_of_pos.get(k.layer).copied().unwrap_or(k.layer), k.expert]).collect::<Vec<_>>(),
    });
    let text = v.to_string();
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, text).is_err() {
        return false;
    }
    std::fs::rename(&tmp, path).is_ok()
}

