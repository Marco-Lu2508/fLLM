//! Slot readback check for the hot-expert cache: load a model on a device with
//! fewer slots than experts, decode with the cache adapting, then read every occupied pool slot
//! back and compare its bytes (gate, up, down and each bias) with what a first upload of the same
//! expert (`Backend::upload_expert_projection`/per-expert upload) keeps. A promoted expert must carry the device layout
//! a first upload produces, never the file layout. Exit code 0 means every slot matched; the
//! summary line `slot-check-ok` is printed last. Used by the Colab card job on a T4.

use crate::rust_decoder::{Expert, Ffn, RustDecoder};
use crate::tokenizer::TokenizerBundle;
use crate::GgufModel;
use fllm_gguf_probe::MappedGguf;
use std::path::PathBuf;
use std::sync::Arc;

pub fn run(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("usage: fllm-rs slot-check --model M [--device cuda] [--slots N] [--steps N] [--prompt TEXT]");
        return Ok(());
    }
    let mut model_arg: Option<String> = None;
    let mut device = "cuda".to_owned();
    let mut slots: Option<usize> = None;
    let mut steps = 200usize;
    let mut prompt = "The capital of France is Paris. The capital of Germany is Berlin, and the capital of Italy is".to_owned();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_arg = Some(args.get(i).cloned().ok_or("missing --model value")?);
            }
            "--device" => {
                i += 1;
                device = args.get(i).cloned().ok_or("missing --device value")?;
            }
            "--slots" => {
                i += 1;
                slots = Some(args.get(i).cloned().ok_or("missing --slots value")?.parse().map_err(|_| "invalid --slots")?);
            }
            "--steps" => {
                i += 1;
                steps = args.get(i).cloned().ok_or("missing --steps value")?.parse().map_err(|_| "invalid --steps")?;
            }
            "--prompt" => {
                i += 1;
                prompt = args.get(i).cloned().ok_or("missing --prompt value")?;
            }
            other if other.starts_with('-') => return Err(format!("unknown option {other}")),
            other => {
                if model_arg.is_none() {
                    model_arg = Some(other.to_owned());
                } else {
                    return Err(format!("unexpected argument {other}"));
                }
            }
        }
        i += 1;
    }
    let model_arg = model_arg.ok_or("usage: fllm-rs slot-check --model M")?;
    let path = if model_arg.starts_with("hf://") {
        crate::hub::resolve(&model_arg, None, false)?
    } else {
        PathBuf::from(&model_arg)
    };
    let mapping = MappedGguf::open(&path).map_err(|e| format!("{e}"))?;
    let tokenizer = TokenizerBundle::from_gguf(&mapping)?;
    let model = GgufModel::load(path.to_str().ok_or("invalid path")?, 4096, 1, 4)?;
    let layers = model.config().layers;
    let prompt_ids: Vec<i64> = tokenizer.encode(&prompt)?.into_iter().map(i64::from).collect();
    if prompt_ids.is_empty() {
        return Err("empty prompt".into());
    }
    // One quarter of the experts as slots (at least 2), unless the caller names a count. Count the
    // up projections only: every expert has one, and gate/down would count it three times (a model
    // with 1024 experts then reads as 3072 and takes three quarters of the pool as a quarter).
    let total_experts: usize = model
        .mapping()
        .index()
        .tensors
        .iter()
        .filter(|t| t.name.contains("_exps.weight") && t.name.contains("_up_exps.weight"))
        .map(|t| t.dimensions.last().copied().unwrap_or(0) as usize)
        .sum();
    let slot_count = slots.unwrap_or_else(|| (total_experts / 4).max(2));
    crate::rust_decoder::set_gpu_expert_slots(layers, slot_count);
    let dec = RustDecoder::load(&model, "cpu")?;
    let (backend, _kind) = crate::rust_decoder::open_accelerator_backend(&device, 0)?;
    let mut dec = dec;
    dec.init_backend(Arc::clone(&backend))?;
    crate::rust_decoder::clear_gpu_expert_slots();
    let Some(shared) = dec.gpu_experts() else {
        return Err("the hot-expert cache did not activate (no slot plan for this model and device)".into());
    };
    eprintln!("slot-check: {slot_count} slots for {total_experts} experts on {device}");

    // Decode greedily for `steps` tokens (forced by the model's own argmax, like a server run).
    let mut key = vec![0u16; model.key_buffer_len()?];
    let mut value = vec![0u16; model.value_buffer_len()?];
    let stride = model.table_stride();
    let table: Vec<i64> = (0..stride as i64).collect();
    let rows = prompt_ids.len();
    let tables: Vec<i64> = (0..rows).flat_map(|_| table.iter().copied()).collect();
    let lengths: Vec<i64> = (1..=rows as i64).collect();
    let vocab = model.config().vocab;
    let mut logits = dec.forward(&prompt_ids, &lengths, &tables, &mut key, &mut value, &[rows - 1], false)?;
    for step in 0..steps {
        // Guard the argmax: NaN logits (a broken activation mix-up produced them on the T4)
        // make every comparison false, the fold keeps its sentinel, and feeding
        // `usize::MAX as i64` (-1) to the next forward died as the opaque
        // "invalid Rust decoder batch". Name the step and the logit state instead.
        if logits.iter().any(|v| !v.is_finite()) {
            let bad = logits.iter().position(|v| !v.is_finite()).unwrap_or(0);
            let finite = logits.iter().filter(|v| v.is_finite()).count();
            return Err(format!(
                "decode step {step}: logits are not finite ({finite} of {} finite, first bad at {bad} = {})",
                logits.len(),
                logits[bad]
            ));
        }
        let best = logits
            .iter()
            .enumerate()
            .fold((usize::MAX, f32::NEG_INFINITY), |(bi, bv), (bi2, &v)| if v > bv { (bi2, v) } else { (bi, bv) });
        if best.0 == usize::MAX || best.0 >= vocab {
            return Err(format!("decode step {step}: argmax out of range ({})", best.0));
        }
        let token = best.0 as i64;
        if step + 1 == steps {
            break;
        }
        let length = (rows + step + 1) as i64;
        logits = dec.forward(&[token], &[length], &table, &mut key, &mut value, &[0], false)?;
        if logits.len() != vocab {
            return Err(format!("decode step {step} returned {} logits, expected {vocab}", logits.len()));
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    // Let the staging thread finish and apply what it staged.
    std::thread::sleep(std::time::Duration::from_millis(200));
    {
        let mut stream = backend.create_stream().map_err(|e| e.to_string())?;
        let _ = dec.apply_staged_for_check(stream.as_mut());
    }
    std::thread::sleep(std::time::Duration::from_millis(50));
    {
        let mut stream = backend.create_stream().map_err(|e| e.to_string())?;
        let _ = dec.apply_staged_for_check(stream.as_mut());
    }

    let stats = shared.policy.lock().unwrap().stats();
    eprintln!(
        "slot-check: {} promotions, {} fills, {} failures over {steps} steps, {} slots planned",
        stats.promotions, stats.fills, stats.failures, stats.slots_total
    );
    if stats.promotions + stats.fills == 0 {
        return Err("no promotion happened; the check proves nothing".into());
    }

    // Compare every occupied slot with a first upload of the same expert.
    let policy = shared.policy.lock().unwrap();
    let pool_guard = dec.expert_pool_for_check();
    let Some(pool) = pool_guard.as_ref() else { return Err("no expert pool was built".into()) };
    let mut stream = backend.create_stream().map_err(|e| e.to_string())?;
    let mut checked = 0usize;
    let mut bad: Vec<String> = Vec::new();
    for slot in 0..policy.slot_count() {
        let Some(key) = policy.resident(slot) else { continue };
        let layer = shared.layer_of_pos[key.layer];
        let Ffn::Moe(moe) = &dec.layers_for_check()[layer].ffn else { continue };
        let expert: &Expert = &moe.experts[key.expert];
        let Some(cell) = pool.get(slot) else {
            bad.push(format!("slot {slot}: missing cell"));
            continue;
        };
        type Projection<'a> = (Option<&'a crate::compute::Linear>, &'a crate::backend::DeviceBuffer, Option<&'a crate::backend::DeviceBuffer>);
        let projections: [Projection; 3] = [
            (expert.gate.as_ref(), cell.gate.as_ref().unwrap_or(&cell.up), cell.gate_extra.as_ref()),
            (Some(&expert.up), &cell.up, cell.up_extra.as_ref()),
            (Some(&expert.down), &cell.down, cell.down_extra.as_ref()),
        ];
        for (linear, buf, extra) in projections {
            let Some(linear) = linear else { continue };
            let raw = linear
                .packed_weights()
                .map(|(_, b)| b.to_vec())
                .unwrap_or_else(|| linear.weight.data.iter().flat_map(|v| v.to_le_bytes()).collect());
            let file_kind = crate::backend::QuantType::from_gguf_type_id(linear.packed_weights().map_or(0, |(k, _)| k));
            let first = backend.upload_expert_weight("slot-check-first", &raw, file_kind, linear.rows, linear.cols, linear.bias.as_deref()).map_err(|e| e.to_string())?;
            let mut want = vec![0u8; first.buffer.size];
            stream.download(&mut want, &first.buffer).map_err(|e| e.to_string())?;
            let mut have = vec![0u8; buf.size];
            stream.download(&mut have, buf).map_err(|e| e.to_string())?;
            checked += 1;
            // Strict comparison: type, length and bytes must all match a first upload.
            // A slot holds the grouped layout a first upload stores, so equal layouts
            // have equal lengths; any difference is a real mismatch.
            if have.len() != want.len() {
                bad.push(format!(
                    "slot {slot} layer {layer} expert {} ({:?}): slot holds {} bytes, first upload {} bytes",
                    key.expert, first.quant_type, have.len(), want.len()
                ));
            } else {
                let differ = have.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
                if differ > 0 {
                    bad.push(format!(
                        "slot {slot} layer {layer} expert {} ({:?}): {differ} of {} bytes differ from a first upload",
                        key.expert, first.quant_type, have.len()
                    ));
                }
            }
            // a permutation or a scale table next to the weight
            if let Some(first_extra) = &first.perm {
                let mut want = vec![0u8; first_extra.size];
                stream.download(&mut want, first_extra).map_err(|e| e.to_string())?;
                let mut have = vec![0u8; extra.map_or(0, |b| b.size)];
                if let Some(b) = extra {
                    stream.download(&mut have, b).map_err(|e| e.to_string())?;
                }
                if have != want {
                    bad.push(format!("slot {slot} layer {layer} expert {}: the scale or permutation table differs from a first upload", key.expert));
                }
            }
        }
        // Biases: compare when the slot has a bias buffer for this projection.
        type BiasPair<'a> = (Option<&'a Vec<f32>>, &'a Option<crate::backend::DeviceBuffer>, &'a str);
        let bias_pairs: [BiasPair; 3] = [
            (expert.gate.as_ref().and_then(|g| g.bias.as_ref()), &cell.gate_bias, "gate"),
            (expert.up.bias.as_ref(), &cell.up_bias, "up"),
            (expert.down.bias.as_ref(), &cell.down_bias, "down"),
        ];
        for (bias, slot_bias, what) in bias_pairs {
            let (Some(bias), Some(dst)) = (bias, slot_bias) else { continue };
            let want: Vec<u8> = bias.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut have = vec![0u8; dst.size];
            stream.download(&mut have, dst).map_err(|e| e.to_string())?;
            if have != want {
                bad.push(format!("slot {slot} layer {layer} expert {} {what} bias: bytes differ from a first upload", key.expert));
            }
        }
    }
    drop(policy);
    drop(pool_guard);
    drop(dec);
    if !bad.is_empty() {
        for b in bad.iter().take(20) {
            eprintln!("slot-check: MISMATCH {b}");
        }
        return Err(format!("{} of {checked} slot projections differ from a first upload", bad.len()));
    }
    eprintln!("slot-check: {checked} projections in {} occupied slots match a first upload", policy_filled(&shared));
    println!("slot-check-ok promotions={} fills={} failures={} checked={checked}", stats.promotions, stats.fills, stats.failures);
    Ok(())
}

fn policy_filled(shared: &crate::gpu_expert_cache::Shared) -> usize {
    shared.policy.lock().unwrap().stats().slots_filled
}
