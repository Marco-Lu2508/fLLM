//! Block-diffusion checkpoints: Nemotron-Labs-Diffusion and DiffusionGemma to the fLLM GGUF layout.
//!
//! Nemotron-Labs-Diffusion (`nemotron_labs_diffusion`): the reference stacks one Ministral3 encoder under a
//! `diffusion_head` (the LM head). The plan delegates the metadata to the ordinary Llama-family plan for
//! `ministral3` and renames `arch` to `nemotron_labs_diffusion`, adding `diffusion.block_size` and
//! `diffusion.mask_token_id`. Tensor names: `encoder.embed_tokens.weight` -> `token_embd.weight`,
//! `encoder.layers.N...` -> `blk.N...`, `encoder.norm.weight` -> `output_norm.weight`,
//! `diffusion_head.weight` -> `output.weight` (no `lm_head.weight` in this checkpoint). The optional
//! `linear_spec_lora` adapter folder is not imported (it is a LoRA on the diffusion draft; base weights only).
//!
//! DiffusionGemma (`diffusion_gemma`): refused. The checkpoint carries separate encoder and decoder towers plus
//! self-conditioning weights (`model.decoder.self_conditioning.*`: pre-norm, gate, up, down) that feed the softmax
//! of the previous pass into the next one, and two per-layer output scales (`enc_layer_output_scale` for the
//! encoder tower, `layer_output_scale` for the decoder). The single-stack engine cannot express that; importing
//! with the self-conditioning weights skipped would run a model with part of its weights ignored, so conversion
//! refuses with that reason (see `docs/diffusion-language-models.md`).

use crate::{
    gguf::Meta,
    plan::{Mapped, Plan},
};
use serde_json::Value;

fn num(v: &Value, k: &str) -> Option<u64> {
    v.get(k).and_then(Value::as_u64)
}

fn plain(name: &str) -> Mapped {
    Mapped::Tensor { name: name.to_owned(), add: 0.0 }
}

pub(crate) fn plan_nemotron(cfg: &Value) -> Result<Plan, String> {
    // The backbone is Ministral3; reuse its plan wholesale, then rename the architecture.
    let mut normed = cfg.clone();
    normed["model_type"] = Value::String("ministral3".into());
    let mut plan = Plan::from_config(&normed)?;
    let block_size = num(cfg, "block_size").unwrap_or(32) as u32;
    let mask = num(cfg, "mask_token_id").unwrap_or(100) as u32;
    plan.arch = "nemotron_labs_diffusion".into();
    for (key, value) in &mut plan.meta {
        if key.starts_with("ministral3.") {
            *key = key.replacen("ministral3.", "nemotron_labs_diffusion.", 1);
        }
        if key == "general.architecture" {
            *value = Meta::Str("nemotron_labs_diffusion".into());
        }
    }
    plan.meta.push(("nemotron_labs_diffusion.diffusion.block_size".into(), Meta::U32(block_size)));
    plan.meta.push(("nemotron_labs_diffusion.diffusion.mask_token_id".into(), Meta::U32(mask)));
    plan.meta.push(("diffusion.block_size".into(), Meta::U32(block_size)));
    Ok(plan)
}

pub(crate) fn plan_diffusion_gemma(cfg: &Value) -> Result<Plan, String> {
    let text = cfg
        .get("text_config")
        .cloned()
        .ok_or("diffusion_gemma config requires text_config")?;
    let mut normed = text.clone();
    normed["model_type"] = Value::String("gemma4".into());
    // The reference text config reports bidirectional attention for vision; text-only import drops that flag.
    if let Some(obj) = normed.as_object_mut() {
        obj.remove("use_bidirectional_attention");
    }
    // DiffusionGemma does not use shared-KV layers (its encoder/decoder text towers differ); keep the count at 0.
    if let Some(obj) = normed.as_object_mut() {
        obj.insert("num_kv_shared_layers".into(), Value::from(0));
    }
    let mut plan = crate::gemma::plan(&normed)?;
    let canvas = num(cfg, "canvas_length").unwrap_or(256) as u32;
    plan.arch = "diffusion_gemma".into();
    for (key, value) in &mut plan.meta {
        if key == "general.architecture" {
            *value = Meta::Str("diffusion_gemma".into());
        }
        if key.starts_with("gemma4.") {
            *key = key.replacen("gemma4.", "diffusion_gemma.", 1);
        }
    }
    plan.meta.push(("gemma4.diffusion.canvas_length".into(), Meta::U32(canvas)));
    plan.meta.push(("diffusion.canvas_length".into(), Meta::U32(canvas)));
    Ok(plan)
}

/// Tensor-name mapping for the two shapes above. `plan` is the fLLM plan (arch already renamed).
pub(crate) fn map(plan: &Plan, n: &str) -> Result<Mapped, String> {
    match plan.arch.as_str() {
        "nemotron_labs_diffusion" => map_nemotron(plan, n),
        "diffusion_gemma" | "diffusion-gemma" => map_diffusion_gemma(plan, n),
        _ => Err(format!("diffusion_lm::map called for architecture {:?}", plan.arch)),
    }
}

fn map_nemotron(plan: &Plan, n: &str) -> Result<Mapped, String> {
    match n {
        "encoder.embed_tokens.weight" => return Ok(plain("token_embd.weight")),
        "encoder.norm.weight" => return Ok(plain("output_norm.weight")),
        "diffusion_head.weight" => return Ok(plain("output.weight")),
        "lm_head.weight" => return Ok(plain("output.weight")),
        _ => {}
    }
    if let Some(rest) = n.strip_prefix("encoder.layers.") {
        let (i, suf) = rest
            .split_once('.')
            .ok_or_else(|| format!("malformed Nemotron-Labs-Diffusion layer tensor {n:?}"))?;
        // delegate the layer suffix to the ordinary maps by renaming to the ministral3 shape
        let renamed = format!("model.layers.{i}.{suf}");
        let mut sub = plan.clone_shallow();
        sub.arch = "ministral3".into();
        return sub.map(&renamed);
    }
    Err(format!("unrecognized Nemotron-Labs-Diffusion tensor {n:?}"))
}

fn map_diffusion_gemma(plan: &Plan, n: &str) -> Result<Mapped, String> {
    // Vision tower and encoder-only buffers are not imported (text-only engine).
    if n.starts_with("model.encoder.vision_tower.")
        || n.starts_with("model.encoder.embed_vision.")
        || n.starts_with("model.encoder.multimodal_projector.")
    {
        return Ok(Mapped::Skip);
    }
    // Self-conditioning weights have no counterpart in the single-stack engine: refuse, never skip silently.
    if n.starts_with("model.decoder.self_conditioning.") {
        return Err(format!(
            "diffusion_gemma conversion refused: tensor {n:?} is a self-conditioning weight; the engine needs separate encoder/decoder towers with self-conditioning between passes and two layer-output scales, which the single causal graph cannot express"
        ));
    }
    match n {
        "model.decoder.embed_tokens.weight" | "model.embed_tokens.weight" => {
            return Ok(plain("token_embd.weight"));
        }
        "model.decoder.norm.weight" => return Ok(plain("output_norm.weight")),
        "lm_head.weight" => return Ok(plain("output.weight")),
        _ => {}
    }
    // The encoder text tower is tied to the decoder tower in the reference; import the decoder copy only.
    if n.starts_with("model.encoder.language_model.") {
        return Ok(Mapped::Skip);
    }
    if let Some(rest) = n.strip_prefix("model.decoder.layers.") {
        let (i, suf) = rest
            .split_once('.')
            .ok_or_else(|| format!("malformed DiffusionGemma decoder layer tensor {n:?}"))?;
        let renamed = format!("model.layers.{i}.{suf}");
        let mut sub = plan.clone_shallow();
        sub.arch = "gemma4".into();
        return sub.map(&renamed);
    }
    // Top-level norm/lm_head of some exports
    if n == "model.decoder.norm.weight" {
        return Ok(plain("output_norm.weight"));
    }
    Err(format!("unrecognized DiffusionGemma tensor {n:?}"))
}

impl Plan {
    /// A shallow copy with the same geometry but a different architecture name (for delegating tensor maps).
    fn clone_shallow(&self) -> Plan {
        Plan {
            arch: self.arch.clone(),
            family: self.family,
            meta: Vec::new(),
            norm_add: self.norm_add,
            layers: self.layers,
            moe: self.moe,
            gated: self.gated,
            moe_layers: self.moe_layers.clone(),
            q_lora: self.q_lora,
            mixtral_names: self.mixtral_names,
            synthesized: Vec::new(),
            linear: self.linear,
            kinds: self.kinds.clone(),
            classic: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn nemotron_plan_renames_and_adds_diffusion_keys() {
        let cfg = json!({
            "model_type": "nemotron_labs_diffusion", "hidden_size": 64, "num_attention_heads": 4,
            "num_hidden_layers": 2, "intermediate_size": 128, "num_key_value_heads": 2,
            "vocab_size": 512, "max_position_embeddings": 4096, "head_dim": 16,
            "block_size": 32, "mask_token_id": 100, "hidden_act": "silu", "rope_theta": 1000000.0,
            "rope_parameters": {"rope_type": "yarn", "factor": 16.0, "original_max_position_embeddings": 16384,
                                "llama_4_scaling_beta": 0.1, "beta_fast": 32.0, "beta_slow": 1.0}
        });
        let plan = plan_nemotron(&cfg).unwrap();
        assert_eq!(plan.arch, "nemotron_labs_diffusion");
        let u32_of = |k: &str| plan.meta.iter().find(|(n, _)| n == k).and_then(|(_, v)| if let Meta::U32(x) = v { Some(*x) } else { None });
        assert_eq!(u32_of("nemotron_labs_diffusion.diffusion.block_size"), Some(32));
        assert_eq!(u32_of("nemotron_labs_diffusion.diffusion.mask_token_id"), Some(100));
        assert!(plan.meta.iter().any(|(k, _)| k.starts_with("nemotron_labs_diffusion.")));
    }

    #[test]
    fn diffusion_gemma_plan_uses_text_config() {
        let cfg = json!({
            "model_type": "diffusion_gemma", "canvas_length": 256,
            "text_config": {
                "model_type": "diffusion_gemma_text", "hidden_size": 64, "num_attention_heads": 4,
                "num_hidden_layers": 2, "intermediate_size": 128, "num_key_value_heads": 2,
                "head_dim": 16, "global_head_dim": 32, "vocab_size": 512, "max_position_embeddings": 4096,
                "hidden_activation": "gelu_pytorch_tanh", "layer_types": ["sliding_attention", "full_attention"],
                "sliding_window": 1024, "moe_intermediate_size": 32, "num_experts": 4, "top_k_experts": 2,
                "rope_parameters": {"full_attention": {"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25},
                                    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}}
            }
        });
        let plan = plan_diffusion_gemma(&cfg).unwrap();
        assert_eq!(plan.arch, "diffusion_gemma");
        assert!(plan.meta.iter().any(|(k, v)| k == "gemma4.diffusion.canvas_length" && matches!(v, Meta::U32(256))));
    }
}
