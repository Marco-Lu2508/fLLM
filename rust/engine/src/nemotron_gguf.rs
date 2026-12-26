//! GGUF view of the Nemotron-Labs-Diffusion layout as written by llama.cpp converters (`dream`).
//!
//! The community GGUF (suzukimain/Nemotron-Labs-Diffusion-14B-GGUF, header read through a range request) is
//! a llama.cpp `dream` file: `general.architecture = dream`, `dream.*` metadata (32 heads, 8 KV heads, head dim
//! 128, rope theta 1e9 with YaRN factor 16 / original 16384, beta_fast 32 / beta_slow 1), tensors
//! `token_embd.weight`, `output.weight`, `output_norm.weight`, `blk.N.{attn_norm,attn_q,attn_k,attn_v,attn_output,
//! ffn_norm,ffn_gate,ffn_up,ffn_down}.weight` and `diffusion.shift_logits = false` (q/k/v norms are folded: no
//! per-head norm tensors). fLLM runs it as `ministral3` (the backbone the reference stacks) plus the diffusion
//! metadata the loop reads (`diffusion.block_size`, `diffusion.mask_token_id`).
use fllm_gguf_probe::MappedGguf;
use serde_json::Value;

fn uint(mapping: &MappedGguf, key: &str) -> Option<usize> {
    mapping.index().metadata.get(key).and_then(Value::as_u64).map(|v| v as usize)
}

/// Translate a `dream` Nemotron-Labs-Diffusion file into the `ministral3` + diffusion view. Other architectures
/// pass through. A `dream` file whose basename is not Nemotron is still viewed the same way (the backbone is the
/// same Llama-family stack); the diffusion block/mask defaults are the Nemotron ones.
pub(crate) fn view(mapping: MappedGguf) -> Result<MappedGguf, String> {
    let arch = mapping
        .index()
        .metadata
        .get("general.architecture")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if arch != "dream" {
        return Ok(mapping);
    }
    let meta = mapping.index().metadata.clone();
    let block_size = uint(&mapping, "diffusion.block_size").unwrap_or(32);
    let mask = uint(&mapping, "tokenizer.ggml.mask_token_id").unwrap_or(100);
    let mut view = mapping.with_architecture_alias("dream", "ministral3");
    for name in [
        "embedding_length",
        "block_count",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "attention.value_length",
        "attention.layer_norm_rms_epsilon",
        "feed_forward_length",
        "context_length",
        "rope.freq_base",
        "rope.scaling.type",
        "rope.scaling.factor",
        "rope.scaling.original_context_length",
        "rope.scaling.yarn_beta_fast",
        "rope.scaling.yarn_beta_slow",
    ] {
        if let Some(v) = meta.get(&format!("dream.{name}")) {
            view = view.with_metadata(&format!("ministral3.{name}"), v.clone());
        }
    }
    view = view.with_metadata("ministral3.diffusion.block_size", Value::from(block_size));
    view = view.with_metadata("ministral3.diffusion.mask_token_id", Value::from(mask));
    view = view.with_metadata("diffusion.block_size", Value::from(block_size));
    view = view.with_metadata("nemotron_labs_diffusion.diffusion.block_size", Value::from(block_size));
    view = view.with_metadata("nemotron_labs_diffusion.diffusion.mask_token_id", Value::from(mask));
    Ok(view)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fllm_checkpoint::gguf::{write_to, Meta, OutTensor};
    use fllm_checkpoint::safetensors::Payload;
    use std::sync::Arc;

    fn open(meta: serde_json::Map<String, Value>) -> MappedGguf {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "fllm-nem-view-{}-{}.gguf",
            std::process::id(),
            COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let meta: Vec<(String, Meta)> = meta
            .into_iter()
            .map(|(k, v)| {
                let m = match v {
                    Value::String(s) => Meta::Str(s),
                    Value::Bool(b) => Meta::Bool(b),
                    Value::Number(n) => {
                        if let Some(u) = n.as_u64() {
                            Meta::U32(u as u32)
                        } else {
                            Meta::F32(n.as_f64().unwrap_or(0.0) as f32)
                        }
                    }
                    _ => Meta::Str(String::new()),
                };
                (k, m)
            })
            .collect();
        let bytes: Vec<u8> = (0..32).flat_map(|_| 0.0f32.to_le_bytes()).collect();
        let tensor = OutTensor {
            name: "token_embd.weight".into(),
            dims: vec![8, 4],
            source_dtype: "F32".into(),
            dtype: "F32".into(),
            data: Payload::Owned(Arc::new(Vec::new()), 0..0),
            packed: None,
            data_len: bytes.len() as u64,
            source_for_output: None,
            add: 0.0,
            owned: Some(bytes),
            parts: Vec::new(),
        };
        write_to(&mut std::fs::File::create(&path).unwrap(), &meta, &[tensor]).unwrap();
        MappedGguf::open(&path).unwrap()
    }

    #[test]
    fn dream_nemotron_metadata_is_translated() {
        let Value::Object(meta) = serde_json::json!({
            "general.architecture": "dream",
            "general.basename": "nemotron",
            "dream.block_count": 40,
            "dream.embedding_length": 5120,
            "dream.attention.head_count": 32,
            "dream.rope.freq_base": 1000000000.0,
            "tokenizer.ggml.mask_token_id": 100,
        }) else {
            unreachable!()
        };
        let view = view(open(meta)).unwrap();
        let m = &view.index().metadata;
        assert_eq!(m.get("general.architecture").and_then(Value::as_str), Some("ministral3"));
        assert_eq!(m.get("ministral3.block_count").and_then(Value::as_u64), Some(40));
        assert_eq!(m.get("diffusion.block_size").and_then(Value::as_u64), Some(32));
        assert_eq!(m.get("nemotron_labs_diffusion.diffusion.mask_token_id").and_then(Value::as_u64), Some(100));
    }
}
