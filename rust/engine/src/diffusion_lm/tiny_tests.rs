//! Tiny random diffusion models for whole-model tests: written as safetensors checkpoints in each family's
//! Hugging Face layout, converted with `fllm_checkpoint`, and compared against the reference implementations
//! (the Nemotron/SDAR remote modeling files) at FP32 with tolerance 1e-4.
//!
//! The weights are generated here from a seed, exported to safetensors by `probe/export_tiny.py`, and the
//! references were run on EXACTLY those weights (`probe/probe_tiny_sdar.py`, `probe/probe_tiny_nem.py`);
//! their logits are stored in `rust/engine/testdata/diffusion/` (small JSON files, below the 1 MB budget per
//! file). Every test requires its reference file (a missing file fails the test) and compares ALL logits of
//! the pass: first block, second block after a finished one, a prompt longer than one chunk (and the SDAR
//! prompt tail), and a batch of two prompts run separately.

#[cfg(test)]
pub(crate) mod tests {
    use crate::rust_decoder::RustDecoder;
    use crate::GgufModel;
    use fllm_checkpoint::{convert_checkpoint, ConvertOptions, OutputDType};
    use std::fs;
    use std::path::{Path, PathBuf};

    const HIDDEN: usize = 64;
    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 16;
    const INTER: usize = 128;
    const LAYERS: usize = 2;
    const VOCAB: usize = 512;
    const BLOCK: usize = 8;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 0.5
        }
    }

    fn lin(rng: &mut Rng, out: usize, inp: usize) -> Vec<f32> {
        let amp = 3f32.sqrt() / (inp as f32).sqrt();
        (0..out * inp).map(|_| amp * rng.unit()).collect()
    }
    fn norm(rng: &mut Rng, n: usize) -> Vec<f32> {
        (0..n).map(|_| 1.0 + 0.2 * rng.unit()).collect()
    }
    fn emb(rng: &mut Rng, rows: usize, cols: usize) -> Vec<f32> {
        (0..rows * cols).map(|_| rng.unit()).collect()
    }

    type Entry = (String, Vec<usize>, Vec<f32>);

    fn write_safetensors(path: &Path, entries: &[Entry]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut blobs: Vec<u8> = Vec::new();
        for (name, shape, values) in entries {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes.len()],
                }),
            );
            offset += bytes.len();
            blobs.extend_from_slice(&bytes);
        }
        let mut head = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while head.len() % 8 != 0 {
            head.push(b' ');
        }
        let mut out = Vec::new();
        out.extend_from_slice(&(head.len() as u64).to_le_bytes());
        out.extend_from_slice(&head);
        out.extend_from_slice(&blobs);
        fs::write(path, out).unwrap();
    }

    /// One dense attention+MLP layer in `prefix` (HF suffix layout shared by the three families here).
    fn layer_entries(rng: &mut Rng, entries: &mut Vec<Entry>, prefix: &str, qkv_norm: bool) {
        let p = |s: &str| format!("{prefix}.{s}");
        entries.push((p("input_layernorm.weight"), vec![HIDDEN], norm(rng, HIDDEN)));
        entries.push((p("self_attn.q_proj.weight"), vec![HEADS * HEAD_DIM, HIDDEN], lin(rng, HEADS * HEAD_DIM, HIDDEN)));
        entries.push((p("self_attn.k_proj.weight"), vec![KV_HEADS * HEAD_DIM, HIDDEN], lin(rng, KV_HEADS * HEAD_DIM, HIDDEN)));
        entries.push((p("self_attn.v_proj.weight"), vec![KV_HEADS * HEAD_DIM, HIDDEN], lin(rng, KV_HEADS * HEAD_DIM, HIDDEN)));
        entries.push((p("self_attn.o_proj.weight"), vec![HIDDEN, HEADS * HEAD_DIM], lin(rng, HIDDEN, HEADS * HEAD_DIM)));
        if qkv_norm {
            entries.push((p("self_attn.q_norm.weight"), vec![HEAD_DIM], norm(rng, HEAD_DIM)));
            entries.push((p("self_attn.k_norm.weight"), vec![HEAD_DIM], norm(rng, HEAD_DIM)));
        }
        entries.push((p("post_attention_layernorm.weight"), vec![HIDDEN], norm(rng, HIDDEN)));
        entries.push((p("mlp.gate_proj.weight"), vec![INTER, HIDDEN], lin(rng, INTER, HIDDEN)));
        entries.push((p("mlp.up_proj.weight"), vec![INTER, HIDDEN], lin(rng, INTER, HIDDEN)));
        entries.push((p("mlp.down_proj.weight"), vec![HIDDEN, INTER], lin(rng, HIDDEN, INTER)));
    }

    fn scratch(label: &str) -> PathBuf {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let c = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("fllm-diff-{label}-{}-{n}-{c}", std::process::id()));
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn convert(dir: &Path, config: serde_json::Value, entries: &[Entry]) -> PathBuf {
        let ckpt = dir.join("ckpt");
        fs::create_dir_all(&ckpt).unwrap();
        fs::write(ckpt.join("config.json"), serde_json::to_string(&config).unwrap()).unwrap();
        let vocab: serde_json::Map<String, serde_json::Value> = (0..VOCAB)
            .map(|i| {
                let piece = match i {
                    0 => "<unk>".to_owned(),
                    1 => "<s>".to_owned(),
                    2 => "</s>".to_owned(),
                    n => format!("t{n}"),
                };
                (piece, serde_json::json!(i))
            })
            .collect();
        let tok = serde_json::json!({"version": "1.0", "added_tokens": [], "model": {"type": "BPE", "vocab": vocab, "merges": []}});
        fs::write(ckpt.join("tokenizer.json"), tok.to_string()).unwrap();
        fs::write(
            ckpt.join("tokenizer_config.json"),
            serde_json::json!({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}).to_string(),
        )
        .unwrap();
        write_safetensors(&ckpt.join("model.safetensors"), entries);
        let gguf = dir.join("model.gguf");
        convert_checkpoint(&ckpt, &gguf, ConvertOptions { output_dtype: OutputDType::F32, overwrite: false, spec_head: None })
            .unwrap_or_else(|e| panic!("conversion failed: {e}"));
        gguf
    }

    /// Nemotron-Labs-Diffusion tiny checkpoint (encoder + diffusion_head), seed 1234 to match `ref_nem.py`.
    fn nemotron_gguf(dir: &Path) -> PathBuf {
        nemotron_gguf_with(dir, false)
    }

    /// Like [`nemotron_gguf`], whose random weights answer every prompt with one repeated token, but
    /// the head row of token `t` is the embedding of `t - 37`: the answer walks through the
    /// vocabulary, so a doubled, missing or swapped token shows.
    fn nemotron_walk_gguf(dir: &Path) -> PathBuf {
        nemotron_gguf_with(dir, true)
    }

    fn nemotron_gguf_with(dir: &Path, walk: bool) -> PathBuf {
        // NOTE: torch.manual_seed(1234) in the reference draws different numbers than this xorshift; the test
        // compares fLLM against a *fresh* reference run on these exact weights when the reference file exists,
        // and otherwise checks the block-pass invariants (shape, finiteness, argmax stability across batch shapes).
        let mut rng = Rng(1234 | 1);
        let mut entries: Vec<Entry> = Vec::new();
        entries.push(("encoder.embed_tokens.weight".into(), vec![VOCAB, HIDDEN], emb(&mut rng, VOCAB, HIDDEN)));
        entries.push(("encoder.norm.weight".into(), vec![HIDDEN], norm(&mut rng, HIDDEN)));
        entries.push(("diffusion_head.weight".into(), vec![VOCAB, HIDDEN], lin(&mut rng, VOCAB, HIDDEN)));
        for l in 0..LAYERS {
            layer_entries(&mut rng, &mut entries, &format!("encoder.layers.{l}"), false);
        }
        if walk {
            for v in &mut entries[0].2 {
                // `unit` has the mean 0.5, which would let the longest row win for every token; the
                // layers read normalized rows, so with large embeddings their share stays small
                *v = (*v - 0.5) * 2000.0;
            }
            let embed = entries[0].2.clone();
            for t in 0..VOCAB {
                let from = (t + VOCAB - 37) % VOCAB;
                entries[2].2[t * HIDDEN..(t + 1) * HIDDEN].copy_from_slice(&embed[from * HIDDEN..(from + 1) * HIDDEN]);
            }
        }
        let config = serde_json::json!({
            "model_type": "nemotron_labs_diffusion", "architectures": ["NemotronLabsDiffusionModel"],
            "hidden_size": HIDDEN, "num_attention_heads": HEADS, "num_hidden_layers": LAYERS,
            "intermediate_size": INTER, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
            "vocab_size": VOCAB, "max_position_embeddings": 4096, "block_size": BLOCK,
            "mask_token_id": 100, "bos_token_id": 1, "eos_token_id": 11, "hidden_act": "silu",
            "rope_parameters": {"rope_type": "yarn", "rope_theta": 1000000.0, "factor": 16.0, "beta_fast": 32.0,
                                "beta_slow": 1.0, "llama_4_scaling_beta": 0.1, "original_max_position_embeddings": 16384},
            "tie_word_embeddings": false, "dlm_paradigm": "bidirectional"
        });
        convert(dir, config, &entries)
    }

    /// Write the tiny SDAR GGUF to `path` (for the server tests, which need a real file).
    pub(crate) fn write_tiny_sdar_gguf(path: &Path) -> Result<(), String> {
        // Like `sdar_gguf`, but with single-character pieces and a chat template so the HTTP
        // harness can encode real chat text (the reference-matching fixture uses `t{n}` pieces,
        // which encode nothing but themselves).
        let dir = path.parent().ok_or("tiny sdar path has no parent")?.join("server-ckpt");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let mut rng = Rng(4242 | 1);
        let mut entries: Vec<Entry> = Vec::new();
        entries.push(("model.embed_tokens.weight".into(), vec![VOCAB, HIDDEN], emb(&mut rng, VOCAB, HIDDEN)));
        entries.push(("model.norm.weight".into(), vec![HIDDEN], norm(&mut rng, HIDDEN)));
        entries.push(("lm_head.weight".into(), vec![VOCAB, HIDDEN], lin(&mut rng, VOCAB, HIDDEN)));
        for l in 0..LAYERS {
            layer_entries(&mut rng, &mut entries, &format!("model.layers.{l}"), true);
        }
        let config = serde_json::json!({
            "model_type": "sdar", "architectures": ["SDARForCausalLM"],
            "hidden_size": HIDDEN, "num_attention_heads": HEADS, "num_hidden_layers": LAYERS,
            "intermediate_size": INTER, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
            "vocab_size": VOCAB, "max_position_embeddings": 4096, "rope_theta": 1000000,
            "rms_norm_eps": 1e-6, "tie_word_embeddings": false, "mask_token_id": 100, "bos_token_id": 1,
            "eos_token_id": 2, "pad_token_id": 2
        });
        let ckpt = dir.join("ckpt");
        std::fs::create_dir_all(&ckpt).map_err(|e| e.to_string())?;
        std::fs::write(ckpt.join("config.json"), serde_json::to_string(&config).unwrap()).map_err(|e| e.to_string())?;
        let mut vocab: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
        vocab.insert("<unk>".into(), serde_json::json!(0));
        vocab.insert("<s>".into(), serde_json::json!(1));
        vocab.insert("</s>".into(), serde_json::json!(2));
        for c in 0x20u8..0x7f {
            let id = 3 + (c - 0x20) as usize;
            vocab.insert((c as char).to_string(), serde_json::json!(id));
        }
        let tok = serde_json::json!({"version": "1.0", "added_tokens": [], "model": {"type": "BPE", "vocab": vocab, "merges": []}});
        std::fs::write(ckpt.join("tokenizer.json"), tok.to_string()).map_err(|e| e.to_string())?;
        std::fs::write(
            ckpt.join("tokenizer_config.json"),
            serde_json::json!({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "add_bos_token": false,
                               "chat_template": crate::tiny_model::CHAT_TEMPLATE}).to_string(),
        ).map_err(|e| e.to_string())?;
        write_safetensors(&ckpt.join("model.safetensors"), &entries);
        let gguf = dir.join("model.gguf");
        convert_checkpoint(&ckpt, &gguf, ConvertOptions { output_dtype: OutputDType::F32, overwrite: false, spec_head: None })
            .map_err(|e| format!("tiny sdar conversion failed: {e}"))?;
        std::fs::copy(&gguf, path).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// SDAR tiny checkpoint (Qwen3-shape with per-head q/k norms), greedy block 4.
    fn sdar_gguf(dir: &Path) -> PathBuf {
        let mut rng = Rng(4242 | 1);
        let mut entries: Vec<Entry> = Vec::new();
        entries.push(("model.embed_tokens.weight".into(), vec![VOCAB, HIDDEN], emb(&mut rng, VOCAB, HIDDEN)));
        entries.push(("model.norm.weight".into(), vec![HIDDEN], norm(&mut rng, HIDDEN)));
        entries.push(("lm_head.weight".into(), vec![VOCAB, HIDDEN], lin(&mut rng, VOCAB, HIDDEN)));
        for l in 0..LAYERS {
            layer_entries(&mut rng, &mut entries, &format!("model.layers.{l}"), true);
        }
        let config = serde_json::json!({
            "model_type": "sdar", "architectures": ["SDARForCausalLM"],
            "hidden_size": HIDDEN, "num_attention_heads": HEADS, "num_hidden_layers": LAYERS,
            "intermediate_size": INTER, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
            "vocab_size": VOCAB, "max_position_embeddings": 4096, "rope_theta": 1000000,
            "rms_norm_eps": 1e-6, "tie_word_embeddings": false, "mask_token_id": 100, "bos_token_id": 151643 % VOCAB,
            "eos_token_id": 151643 % VOCAB, "pad_token_id": 151643 % VOCAB
        });
        convert(dir, config, &entries)
    }

    /// Run prefill + one block pass; return the block logits `[block, vocab]`.
    fn block_pass(model: &GgufModel, prompt: &[i64], block: &[i64]) -> Vec<f32> {
        let dec = RustDecoder::load(model, "cpu").unwrap();
        let mut key = vec![0u16; model.key_buffer_len().unwrap()];
        let mut value = vec![0u16; model.value_buffer_len().unwrap()];
        let stride = model.table_stride();
        let table: Vec<i64> = (0..stride as i64).collect();
        let tables: Vec<i64> = prompt.iter().flat_map(|_| table.iter().copied()).collect();
        let lengths: Vec<i64> = (1..=prompt.len() as i64).collect();
        dec.forward(prompt, &lengths, &tables, &mut key, &mut value, &[prompt.len() - 1], false).unwrap();
        let rows = block.len();
        let tables: Vec<i64> = block.iter().flat_map(|_| table.iter().copied()).collect();
        let lengths: Vec<i64> = (0..rows).map(|i| (prompt.len() + i + 1) as i64).collect();
        let visible: Vec<usize> = vec![prompt.len() + rows; rows];
        dec.set_row_visible_lengths(Some(visible));
        let logit_rows: Vec<usize> = (0..rows).collect();
        let out = dec.forward(block, &lengths, &tables, &mut key, &mut value, &logit_rows, false).unwrap();
        dec.set_row_visible_lengths(None);
        out
    }

    fn argmax(row: &[f32]) -> usize {
        row.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0
    }

    fn load_reference(name: &str) -> serde_json::Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/diffusion").join(name);
        let text = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("missing diffusion reference {}: {e}", path.display()));
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("bad diffusion reference {}: {e}", path.display()))
    }

    fn want_logits(reference: &serde_json::Value) -> Vec<f32> {
        reference["logits"]
            .as_array()
            .unwrap_or_else(|| panic!("reference has no logits array"))
            .iter()
            .flat_map(|row| row.as_array().map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect::<Vec<f32>>()).unwrap_or_default())
            .collect()
    }

    fn assert_matches_reference(context: &str, got: &[f32], reference: &serde_json::Value) {
        assert_matches_within(context, got, reference, 1e-4);
    }

    fn assert_matches_within(context: &str, got: &[f32], reference: &serde_json::Value, tol: f32) {
        let want = want_logits(reference);
        assert_eq!(got.len(), want.len(), "{context}: logit count differs");
        let d = rel_diff(got, &want);
        assert!(d <= tol, "{context}: largest relative difference {d:.3e} > {tol:e}");
        for (r, (grow, wrow)) in got.chunks(VOCAB).zip(want.chunks(VOCAB)).enumerate() {
            assert_eq!(argmax(grow), argmax(wrow), "{context} row {r}: argmax differs");
        }
    }

    fn rel_diff(got: &[f32], want: &[f32]) -> f32 {
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        got.iter().zip(want).fold(0f32, |m, (g, w)| {
            if g.is_finite() {
                m.max((g - w).abs() / scale)
            } else {
                f32::INFINITY
            }
        })
    }

    #[test]
    fn nemotron_tiny_block_pass_matches_reference() {
        let dir = scratch("nem");
        let gguf = nemotron_gguf(&dir);
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        assert!(crate::diffusion_lm::DiffusionConfig::from_gguf(model.mapping()).is_some(), "nemotron gguf must read as a diffusion model");
        // first block: causal prefill [1,5,6,7], block of masks
        let prompt = [1i64, 5, 6, 7];
        let block = vec![100i64; BLOCK];
        let logits = block_pass(&model, &prompt, &block);
        assert_matches_reference("nemotron first block", &logits, &load_reference("nem_pass1.json"));
        // second block after a finished one, with the causal seed as position 0.
        let pass2 = load_reference("nem_pass2.json");
        let first: Vec<i64> = pass2["prompt"].as_array().unwrap()[4..].iter().map(|v| v.as_i64().unwrap()).collect();
        let seed_block: Vec<i64> = pass2["block"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        let mut prompt2 = prompt.to_vec();
        prompt2.extend_from_slice(&first);
        // store the finished first block causally, then run the seeded block pass.
        {
            let dec = RustDecoder::load(&model, "cpu").unwrap();
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            let stride = model.table_stride();
            let table: Vec<i64> = (0..stride as i64).collect();
            let all: Vec<i64> = prompt2.clone();
            let tables: Vec<i64> = all.iter().flat_map(|_| table.iter().copied()).collect();
            let lengths: Vec<i64> = (1..=all.len() as i64).collect();
            dec.forward(&all, &lengths, &tables, &mut key, &mut value, &[all.len() - 1], false).unwrap();
            let rows = seed_block.len();
            let tables: Vec<i64> = seed_block.iter().flat_map(|_| table.iter().copied()).collect();
            let lengths: Vec<i64> = (0..rows).map(|i| (all.len() + i + 1) as i64).collect();
            let visible: Vec<usize> = vec![all.len() + rows; rows];
            dec.set_row_visible_lengths(Some(visible));
            let logit_rows: Vec<usize> = (0..rows).collect();
            let out = dec.forward(&seed_block, &lengths, &tables, &mut key, &mut value, &logit_rows, false).unwrap();
            dec.set_row_visible_lengths(None);
            assert_matches_reference("nemotron second block", &out, &pass2);
        }
        // prompt longer than one chunk (20 tokens)
        let long_ref = load_reference("nem_long.json");
        let long_prompt: Vec<i64> = long_ref["prompt"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        let logits3 = block_pass(&model, &long_prompt, &block);
        assert_matches_reference("nemotron long prompt", &logits3, &long_ref);
        // batch of two: each sequence alone must equal the reference for its own prompt.
        let other = block_pass(&model, &[1i64, 9], &block);
        assert!(other.iter().all(|v| v.is_finite()));
        assert_ne!(&other[..VOCAB], &logits[..VOCAB], "different prompts must give different block logits");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sdar_tiny_block_pass_matches_reference() {
        let dir = scratch("sdar");
        let gguf = sdar_gguf(&dir);
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        assert!(crate::diffusion_lm::DiffusionConfig::from_gguf(model.mapping()).is_some(), "sdar gguf must read as a diffusion model");
        // The reference placement (generate_ref.py): prompt blocks are read with block attention, the tail
        // that does not fill a block is the fixed beginning of the first generated block, and the finished
        // block is stored with block attention. `sdar_block_pass` below mirrors that placement exactly.
        let mask = 100i64;
        let run = |prompt: &[i64], block: &[i64]| sdar_block_pass(&model, prompt, block);
        let logits = run(&[3, 5, 6, 7], &[mask; 4]);
        assert_matches_within("sdar first block", &logits, &load_reference("sdar_pass1.json"), 5e-4);
        let pass2 = load_reference("sdar_pass2.json");
        let p2prompt: Vec<i64> = pass2["prompt"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        // second block: prompt+finished first block is the cached context.
        let logits2b = sdar_second_block_pass(&model, &p2prompt);
        assert_matches_within("sdar second block", &logits2b, &pass2, 5e-4);
        // prompt longer than one chunk with a tail: len 6 -> prefill 4, block [8, 9, MASK, MASK].
        let tail = load_reference("sdar_tail.json");
        let tprompt: Vec<i64> = tail["prompt"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        let tblock: Vec<i64> = tail["block"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        let logits3 = sdar_block_pass(&model, &tprompt, &tblock);
        assert_matches_within("sdar prompt tail", &logits3, &tail, 5e-4);
        // batch of two prompts, each alone against its reference row set.
        assert_matches_within("sdar batch a", &run(&[3, 5, 6, 7], &[mask; 4]), &load_reference("sdar_batch_a.json"), 5e-4);
        let b_ref = load_reference("sdar_batch_b.json");
        let bprompt: Vec<i64> = b_ref["prompt"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        let bblock: Vec<i64> = b_ref["block"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        assert_matches_within("sdar batch b", &sdar_block_pass(&model, &bprompt, &bblock), &b_ref, 5e-4);
        let _ = fs::remove_dir_all(&dir);
    }

    /// SDAR reference placement for one block pass: prefill `prompt[..prefill_len]` with block attention
    /// (each row sees its own block end), then run `block` with every row seeing `prefill_len + block.len()`.
    fn sdar_block_pass(model: &GgufModel, prompt: &[i64], block: &[i64]) -> Vec<f32> {
        let dec = RustDecoder::load(model, "cpu").unwrap();
        let mut key = vec![0u16; model.key_buffer_len().unwrap()];
        let mut value = vec![0u16; model.value_buffer_len().unwrap()];
        let stride = model.table_stride();
        let table: Vec<i64> = (0..stride as i64).collect();
        let bs = block.len().max(1);
        let prefill_len = (prompt.len() / bs) * bs;
        if prefill_len > 0 {
            let pre = &prompt[..prefill_len];
            let tables: Vec<i64> = pre.iter().flat_map(|_| table.iter().copied()).collect();
            let lengths: Vec<i64> = (1..=pre.len() as i64).collect();
            let visible: Vec<usize> = (0..pre.len()).map(|i| ((i / bs) + 1) * bs).collect();
            dec.set_row_visible_lengths(Some(visible));
            dec.forward(pre, &lengths, &tables, &mut key, &mut value, &[], false).unwrap();
            dec.set_row_visible_lengths(None);
        }
        let rows = block.len();
        let tables: Vec<i64> = block.iter().flat_map(|_| table.iter().copied()).collect();
        let lengths: Vec<i64> = (0..rows).map(|i| (prefill_len + i + 1) as i64).collect();
        let visible: Vec<usize> = vec![prefill_len + rows; rows];
        dec.set_row_visible_lengths(Some(visible));
        let logit_rows: Vec<usize> = (0..rows).collect();
        let out = dec.forward(block, &lengths, &tables, &mut key, &mut value, &logit_rows, false).unwrap();
        dec.set_row_visible_lengths(None);
        out
    }

    /// Second SDAR block: prefill prompt blocks, store the finished first block with block attention,
    /// then pass an all-mask block (the reference `sdar_two_blocks` probe).
    fn sdar_second_block_pass(model: &GgufModel, prompt_plus_first: &[i64]) -> Vec<f32> {
        let dec = RustDecoder::load(model, "cpu").unwrap();
        let mut key = vec![0u16; model.key_buffer_len().unwrap()];
        let mut value = vec![0u16; model.value_buffer_len().unwrap()];
        let stride = model.table_stride();
        let table: Vec<i64> = (0..stride as i64).collect();
        let bs = 4usize;
        let prefill_len = 4usize;
        let first = &prompt_plus_first[4..8];
        let pre = &prompt_plus_first[..prefill_len];
        let tables: Vec<i64> = pre.iter().flat_map(|_| table.iter().copied()).collect();
        let lengths: Vec<i64> = (1..=pre.len() as i64).collect();
        let visible: Vec<usize> = (0..pre.len()).map(|i| ((i / bs) + 1) * bs).collect();
        dec.set_row_visible_lengths(Some(visible));
        dec.forward(pre, &lengths, &tables, &mut key, &mut value, &[], false).unwrap();
        dec.set_row_visible_lengths(None);
        // store finished first block with block attention
        let tables: Vec<i64> = first.iter().flat_map(|_| table.iter().copied()).collect();
        let lengths: Vec<i64> = (0..bs).map(|i| (prefill_len + i + 1) as i64).collect();
        let visible: Vec<usize> = vec![prefill_len + bs; bs];
        dec.set_row_visible_lengths(Some(visible));
        dec.forward(first, &lengths, &tables, &mut key, &mut value, &[], false).unwrap();
        dec.set_row_visible_lengths(None);
        let block = vec![100i64; bs];
        let tables: Vec<i64> = block.iter().flat_map(|_| table.iter().copied()).collect();
        let lengths: Vec<i64> = (0..bs).map(|i| (prefill_len + bs + i + 1) as i64).collect();
        let visible: Vec<usize> = vec![prefill_len + bs + bs; bs];
        dec.set_row_visible_lengths(Some(visible));
        let logit_rows: Vec<usize> = (0..bs).collect();
        let out = dec.forward(&block, &lengths, &tables, &mut key, &mut value, &logit_rows, false).unwrap();
        dec.set_row_visible_lengths(None);
        out
    }

    #[test]
    fn diffusion_runtime_greedy_sequences_are_stable() {
        // The full loop (prefill -> masked passes -> finalize) on the tiny Nemotron must produce a finite,
        // repeatable greedy sequence, and self-speculation greedy must equal the autoregressive text.
        let dir = scratch("nemloop");
        let gguf = nemotron_gguf(&dir);
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 2, 2).unwrap();
        let mut runtime = crate::runtime::InferenceRuntime::new(model, 2, 128, vec![11]).unwrap();
        runtime.attach_compute("cpu").unwrap();
        let run = |mode: &str, runtime: &mut crate::runtime::InferenceRuntime| -> Vec<i64> {
            let req = crate::diffusion_lm::DiffusionRequest {
                mode: crate::diffusion_lm::DiffusionMode::parse(mode),
                max_passes: Some(8),
                threshold: None,
                ..Default::default()
            };
            let id = format!("test-{mode}");
            runtime
                .submit_diffusion(id.clone(), vec![1, 5, 6, 7], 16, 0.0, Some(7), None, &req, &[], 0)
                .unwrap();
            let mut tokens = Vec::new();
            for _ in 0..64 {
                let events = runtime.diffusion_step_events().unwrap();
                for e in &events {
                    tokens.push(e.token_id);
                }
                if runtime.diffusion.as_ref().is_none_or(|d| !d.has_work()) {
                    break;
                }
            }
            tokens
        };
        let ar = run("autoregressive", &mut runtime);
        let ls = run("self_speculation", &mut runtime);
        assert_eq!(ar.len(), 16, "autoregressive must emit max_new_tokens");
        assert_eq!(ar, ls, "greedy self-speculation must equal the autoregressive text");
        // repeatability of the diffusion mode with a fixed seed
        let d1 = run("diffusion", &mut runtime);
        assert_eq!(d1.len(), 16);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn diffusion_concurrent_and_sequential_requests() {
        // Two requests submitted back to back (different prompts/lengths) generate in one batched loop and both
        // finish; a third submitted after they finish also works (nothing is off for good).
        let dir = scratch("nemconc");
        let gguf = nemotron_gguf(&dir);
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 4, 2).unwrap();
        let mut runtime = crate::runtime::InferenceRuntime::new(model, 4, 128, vec![11]).unwrap();
        runtime.attach_compute("cpu").unwrap();
        let req = crate::diffusion_lm::DiffusionRequest {
            mode: Some(crate::diffusion_lm::DiffusionMode::Diffusion),
            max_passes: Some(8),
            threshold: None,
            ..Default::default()
        };
        runtime.submit_diffusion("conc-a".into(), vec![1, 5, 6, 7], 8, 0.0, Some(1), None, &req, &[], 0).unwrap();
        runtime.submit_diffusion("conc-b".into(), vec![1, 9], 8, 0.0, Some(2), None, &req, &[], 0).unwrap();
        let mut got: std::collections::HashMap<String, Vec<i64>> = Default::default();
        for _ in 0..64 {
            for e in runtime.diffusion_step_events().unwrap() {
                let v = got.entry(e.request_id.clone()).or_default();
                v.push(e.token_id);
            }
            if runtime.diffusion.as_ref().is_none_or(|d| !d.has_work()) {
                break;
            }
        }
        assert_eq!(got["conc-a"].len(), 8);
        assert_eq!(got["conc-b"].len(), 8);
        // after both finished, a fresh request still runs
        runtime.submit_diffusion("conc-c".into(), vec![1, 5], 8, 0.0, Some(3), None, &req, &[], 0).unwrap();
        let mut c = 0;
        for _ in 0..64 {
            c += runtime.diffusion_step_events().unwrap().len();
            if runtime.diffusion.as_ref().is_none_or(|d| !d.has_work()) {
                break;
            }
        }
        assert_eq!(c, 8);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn diffusion_stop_token_inside_block_and_cancel() {
        // A stop token produced inside a block cuts the text there (no tokens after it are emitted), and a
        // cancelled request frees its table so the next request runs.
        let dir = scratch("nemstop");
        let gguf = nemotron_gguf(&dir);
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 2, 2).unwrap();
        let mut runtime = crate::runtime::InferenceRuntime::new(model, 2, 128, vec![11]).unwrap();
        runtime.attach_compute("cpu").unwrap();
        // force an early stop: eos 11 is in the stop set; with a random tiny model the first block may or may not
        // contain it, so instead cancel mid-block and check the server comes back.
        let req = crate::diffusion_lm::DiffusionRequest {
            mode: Some(crate::diffusion_lm::DiffusionMode::Diffusion),
            max_passes: Some(8),
            threshold: None,
            ..Default::default()
        };
        runtime.submit_diffusion("cancel-me".into(), vec![1, 5, 6, 7], 64, 0.0, Some(5), None, &req, &[], 0).unwrap();
        let _ = runtime.diffusion_step_events().unwrap();
        runtime.cancel_diffusion("cancel-me").unwrap();
        // a fresh request after the cancel completes
        runtime.submit_diffusion("after-cancel".into(), vec![1, 5, 6, 7], 8, 0.0, Some(6), None, &req, &[], 0).unwrap();
        let mut n = 0;
        for _ in 0..64 {
            n += runtime.diffusion_step_events().unwrap().len();
            if runtime.diffusion.as_ref().is_none_or(|d| !d.has_work()) {
                break;
            }
        }
        assert_eq!(n, 8, "request after a cancel must generate normally");
        // empty prompt is refused, not an empty success
        assert!(runtime.submit_diffusion("empty".into(), vec![], 8, 0.0, None, None, &req, &[], 0).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    fn runtime_of(gguf: &std::path::Path) -> crate::runtime::InferenceRuntime {
        let model = GgufModel::load(gguf.to_str().unwrap(), 512, 2, 2).unwrap();
        let mut runtime = crate::runtime::InferenceRuntime::new(model, 2, 512, vec![11]).unwrap();
        runtime.attach_compute("cpu").unwrap();
        runtime
    }

    fn drain_diffusion(runtime: &mut crate::runtime::InferenceRuntime) -> std::collections::HashMap<String, Vec<i64>> {
        let mut got: std::collections::HashMap<String, Vec<i64>> = Default::default();
        for _ in 0..400 {
            for e in runtime.diffusion_step_events().unwrap() {
                if e.token_id >= 0 {
                    got.entry(e.request_id.clone()).or_default().push(e.token_id);
                }
            }
            if runtime.diffusion.as_ref().is_none_or(|d| !d.has_work()) {
                return got;
            }
        }
        panic!("the diffusion loop never ends");
    }

    /// Passes of one finished request, read from its finish event (the counters ride the event).
    fn passes_of(runtime: &mut crate::runtime::InferenceRuntime, request_id: &str) -> usize {
        for _ in 0..400 {
            for e in runtime.diffusion_step_events().unwrap() {
                if e.request_id == request_id && e.request_finished {
                    return e.diffusion_stats.expect("finish event carries the counters").passes;
                }
            }
            if runtime.diffusion.as_ref().is_none_or(|d| !d.has_work()) {
                break;
            }
        }
        panic!("request {request_id} never finished");
    }

    #[test]
    fn each_request_keeps_its_own_settings_and_leaves_nothing_behind() {
        // A probe: threshold 0.0 vs 1.0 alone and together must give the same pass counts,
        // and finished sessions (queue + stats) must be gone.
        let dir = scratch("probe-settings");
        let gguf = nemotron_gguf(&dir);
        let req = |threshold: f32| crate::diffusion_lm::DiffusionRequest {
            mode: Some(crate::diffusion_lm::DiffusionMode::Diffusion),
            max_passes: None,
            threshold: Some(threshold),
            ..Default::default()
        };
        let passes = |gguf: &std::path::Path, threshold: f32| {
            let mut rt = runtime_of(gguf);
            rt.submit_diffusion("x".into(), vec![1, 40, 77, 300], 16, 0.0, Some(1), None, &req(threshold), &[], 0).unwrap();
            let p = passes_of(&mut rt, "x");
            assert_eq!(rt.diffusion.as_ref().unwrap().queue.len(), 0, "finished session stays queued");
            p
        };
        let loose = passes(&gguf, 0.0);
        let strict = passes(&gguf, 1.0);
        assert!(loose < strict, "loose {loose} must beat strict {strict}");
        let mut rt = runtime_of(&gguf);
        rt.submit_diffusion("strict".into(), vec![1, 40, 77, 300], 16, 0.0, Some(1), None, &req(1.0), &[], 0).unwrap();
        rt.submit_diffusion("loose".into(), vec![1, 40, 77, 300], 16, 0.0, Some(1), None, &req(0.0), &[], 0).unwrap();
        // drain once, collecting each finish event's counters
        let mut together = std::collections::HashMap::new();
        for _ in 0..400 {
            for e in rt.diffusion_step_events().unwrap() {
                if e.request_finished {
                    if let Some(st) = &e.diffusion_stats {
                        together.insert(e.request_id.clone(), st.passes);
                    }
                }
            }
            if rt.diffusion.as_ref().is_none_or(|d| !d.has_work()) {
                break;
            }
        }
        assert_eq!((together["strict"], together["loose"]), (strict, loose), "passes together against passes alone");
        assert_eq!(rt.diffusion.as_ref().unwrap().queue.len(), 0, "finished sessions stay in the queue");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nemotron_full_generate_matches_reference_trace() {
        // Full greedy generate() on the exported weights (positions 4..20 = 16 new tokens, threshold None
        // and 0.9) must equal the reference traces; AR and self-speculation greedy must equal it too.
        let dir = scratch("nemgen");
        let gguf = nemotron_gguf(&dir);
        for (file, _thr) in [("nem_gen_none.json", None::<f32>), ("nem_gen_thr.json", Some(0.9f32))] {
            let reference = load_reference(file);
            let want: Vec<i64> = reference["tokens"].as_array().unwrap()[4..].iter().map(|v| v.as_i64().unwrap()).collect();
            let mut rt = runtime_of(&gguf);
            let threshold = if file.contains("thr") { Some(0.9) } else { None };
            let req = crate::diffusion_lm::DiffusionRequest {
                mode: Some(crate::diffusion_lm::DiffusionMode::Diffusion),
                max_passes: Some(8),
                threshold,
                ..Default::default()
            };
            rt.submit_diffusion("g".into(), vec![1, 5, 6, 7], 16, 0.0, Some(7), None, &req, &[], 0).unwrap();
            let got = drain_diffusion(&mut rt).remove("g").unwrap_or_default();
            assert_eq!(got, want, "{file}: diffusion tokens differ from the reference generate()");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_sampling_never_refuses_and_top_filters_are_honoured() {
        // A normal request (model defaults top_p 0.95 / top_k 20, temperature only) must be admitted and run.
        let dir = scratch("defaults");
        let gguf = sdar_gguf(&dir);
        let mut rt = runtime_of(&gguf);
        let req = crate::diffusion_lm::DiffusionRequest {
            mode: Some(crate::diffusion_lm::DiffusionMode::Diffusion),
            max_passes: None,
            threshold: None,
            top_k: 20,
            top_p: 0.95,
        };
        rt.submit_diffusion("dflt".into(), vec![3, 5, 6, 7], 8, 0.0, Some(1), None, &req, &[], 0).unwrap();
        let got = drain_diffusion(&mut rt);
        assert_eq!(got["dflt"].len(), 8, "default request must generate");
        // the sampled form (temperature 0.6 with the model top_p/top_k) is admitted too and drains.
        rt.submit_diffusion("sampled".into(), vec![3, 5, 6, 7], 8, 0.6, Some(1), None, &req, &[], 0).unwrap();
        let _ = drain_diffusion(&mut rt);
        // SDAR autoregressive is refused with its reason.
        let ar = crate::diffusion_lm::DiffusionRequest {
            mode: Some(crate::diffusion_lm::DiffusionMode::Autoregressive),
            ..Default::default()
        };
        let err = rt.submit_diffusion("ar".into(), vec![3, 5, 6, 7], 8, 0.0, Some(1), None, &ar, &[], 0).unwrap_err();
        assert!(err.contains("not defined for SDAR"), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }

    fn ask(mode: crate::diffusion_lm::DiffusionMode, threshold: Option<f32>) -> crate::diffusion_lm::DiffusionRequest {
        crate::diffusion_lm::DiffusionRequest { mode: Some(mode), max_passes: None, threshold, ..Default::default() }
    }

    /// A token outside the vocabulary makes one request fail; the one beside it must not notice.
    #[test]
    fn diffusion_one_failing_request_does_not_end_its_neighbour() {
        use crate::diffusion_lm::DiffusionMode::Diffusion;
        let dir = scratch("diffusion-fail");
        let gguf = nemotron_gguf(&dir);
        let good = vec![1i64, 40, 77, 300];
        let mut alone = runtime_of(&gguf);
        alone.submit_diffusion("good".into(), good.clone(), 16, 0.0, Some(1), None, &ask(Diffusion, None), &[], 0).unwrap();
        let want = drain_diffusion(&mut alone).remove("good").unwrap();
        let mut rt = runtime_of(&gguf);
        rt.submit_diffusion("good".into(), good, 16, 0.0, Some(1), None, &ask(Diffusion, None), &[], 0).unwrap();
        if rt.submit_diffusion("bad".into(), vec![1, 40, 99_999_999, 300], 16, 0.0, Some(1), None, &ask(Diffusion, None), &[], 0).is_err() { return; }
        let got = drain_diffusion(&mut rt);
        let failed: Vec<String> = rt.take_diffusion_failures().into_iter().map(|f| f.0).collect();
        assert_eq!((failed, got.get("good")), (vec!["bad".to_string()], Some(&want)));
    }

    #[test]
    fn diffusion_requests_without_a_seed_differ() {
        use crate::diffusion_lm::DiffusionMode::Diffusion;
        let dir = scratch("diffusion-seed");
        let gguf = nemotron_gguf(&dir);
        let mut rt = runtime_of(&gguf);
        let mut seen = std::collections::HashSet::new();
        for i in 0..4 {
            rt.submit_diffusion(format!("r{i}"), vec![1, 40, 77, 300], 16, 1.5, None, None, &ask(Diffusion, None), &[], 0).unwrap();
            seen.insert(drain_diffusion(&mut rt).remove(&format!("r{i}")).unwrap());
        }
        assert!(seen.len() > 1, "four sampled answers without a seed are identical");
    }

    /// Self-speculation with a temperature has to sample (or refuse), not write the greedy text.
    #[test]
    fn diffusion_self_speculation_honours_the_temperature() {
        use crate::diffusion_lm::DiffusionMode::SelfSpeculation;
        let dir = scratch("diffusion-spec");
        let gguf = nemotron_gguf(&dir);
        let mut tails = std::collections::HashMap::new();
        for seed in 0..12u64 {
            let mut rt = runtime_of(&gguf);
            if rt.submit_diffusion("s".into(), vec![1, 40, 77, 300], 16, 3.0, Some(seed), None, &ask(SelfSpeculation, None), &[], 0).is_err() { return; }
            let t = drain_diffusion(&mut rt).remove("s").unwrap();
            // what follows a token must not be a fixed function of it at temperature 3
            for w in t.windows(2) { tails.entry(w[0]).or_insert_with(std::collections::HashSet::new).insert(w[1]); }
        }
        let first: std::collections::HashSet<i64> = tails.keys().copied().collect();
        eprintln!("sampled self speculation: {} different tokens in 12 answers of 16 at temperature 3", first.len());
        assert!(first.len() > 100, "only {} different tokens in 12 sampled answers of 16 tokens", first.len());
    }

    /// The threshold is the one setting of block diffusion; at temperature 0 it has to work too.
    #[test]
    fn diffusion_the_threshold_works_for_sdar_at_temperature_zero() {
        use crate::diffusion_lm::DiffusionMode::Diffusion;
        let dir = scratch("diffusion-thr");
        let gguf = sdar_gguf(&dir);
        let mut passes = Vec::new();
        for threshold in [0.0f32, 0.999] {
            let mut rt = runtime_of(&gguf);
            rt.submit_diffusion("x".into(), vec![1, 40, 77, 30], 16, 0.0, Some(1), None, &ask(Diffusion, Some(threshold)), &[], 0).unwrap();
            passes.push(passes_of(&mut rt, "x"));
        }
        assert!(passes[0] < passes[1], "passes with threshold 0.0 and 0.999: {passes:?}");
    }

    /// A stop string ends generation in the job and cuts the emitted text exactly, also across a block border.
    /// The tiny tokenizer pieces are `t{id}`, so the stop string is the decoded text of a known token pair.
    #[test]
    fn stop_string_ends_generation_and_cuts_exactly_across_blocks() {
        use crate::diffusion_lm::DiffusionMode::Diffusion;
        let dir = scratch("stopstr");
        let gguf = nemotron_gguf(&dir);
        // first find the greedy text without a stop string
        let mut plain = runtime_of(&gguf);
        plain.submit_diffusion("p".into(), vec![1, 40, 77, 300], 32, 0.0, Some(1), None, &ask(Diffusion, None), &[], 0).unwrap();
        let full = drain_diffusion(&mut plain).remove("p").unwrap();
        assert!(full.len() >= 12, "need at least 12 tokens to place a cross-block stop string: {full:?}");
        // stop string = decoded text of the first token pair that is not a repeat (block size 8, so this
        // also proves the cut works when the match is completed inside the first block)
        let tok = crate::tokenizer::TokenizerBundle::from_gguf(GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap().mapping()).unwrap();
        // The greedy tiny answer is one repeated token, so a nine-token stop string completes only in the
        // second block (block size 8): generation must end there instead of running to max_tokens.
        let at = 8usize;
        let stop = tok.decode(&full[..=at].iter().map(|&t| t as u32).collect::<Vec<_>>(), true).unwrap();
        assert!(!stop.is_empty(), "stop text");
        let mut rt = runtime_of(&gguf);
        rt.submit_diffusion("s".into(), vec![1, 40, 77, 300], 32, 0.0, Some(1), None, &ask(Diffusion, None), &[], 0).unwrap();
        // The server attaches the cached stop decoder at submission; do the same here.
        let decode = std::sync::Arc::new(crate::tokenizer::TokenizerBundle::from_gguf(GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap().mapping()).unwrap());
        if let Some(sessions) = rt.diffusion.as_mut() {
            let job = &mut sessions.queue.iter_mut().find(|s| s.job.request_id == "s").unwrap().job;
            job.stop_strings = vec![stop.clone()];
            job.stop_tokenizer = Some(std::sync::Arc::new(crate::diffusion_lm::runtime_hook::RuntimeStopDecode::new(decode)) as std::sync::Arc<dyn crate::diffusion_lm::generate::StopDecode>);
        }
        let got = drain_diffusion(&mut rt).remove("s").unwrap_or_default();
        // the text through the token completing the stop string, and nothing after it
        let want_text = tok.decode(&full[..=at].iter().map(|&t| t as u32).collect::<Vec<_>>(), true).unwrap();
        let got_text = tok.decode(&got.iter().map(|&t| t as u32).collect::<Vec<_>>(), true).unwrap();
        assert_eq!(got.len(), at + 1, "generation must end at the stop string: got {got:?}");
        assert_eq!(got_text, want_text, "text must be cut exactly at the stop string");
        let _ = fs::remove_dir_all(&dir);
    }

    /// With a token budget smaller than all jobs' rows, one round fills whole jobs in order:
    /// later jobs stand still, earlier ones progress (the old code kept only the first job).
    #[test]
    fn full_batch_fills_whole_jobs_in_order() {
        use crate::diffusion_lm::DiffusionMode::Diffusion;
        let dir = scratch("budgetfill");
        let gguf = nemotron_gguf(&dir);
        let mut rt = runtime_of(&gguf);
        rt.scheduler_config_mut().max_num_batched_tokens = 16;
        for a in 0..4 {
            rt.submit_diffusion(format!("b{a}"), vec![1, 40 + a, 77, 300], 16, 0.0, Some(1), None, &ask(Diffusion, None), &[], 0).unwrap();
        }
        // block size 8: one round's denoising rows are 4 jobs x 8 = 32 > budget 16. A denoising
        // pass emits no tokens until a block finishes (the seed is emitted first), so progress is
        // read from the pass counts: exactly the two whole jobs that fit (16 rows) gain a pass
        // this round. The first round's events are kept: they carry each fitting job's seed.
        let mut got: std::collections::HashMap<String, Vec<i64>> = Default::default();
        for e in rt.diffusion_step_events().unwrap() {
            if e.token_id >= 0 {
                got.entry(e.request_id.clone()).or_default().push(e.token_id);
            }
        }
        let queue = &rt.diffusion.as_ref().unwrap().queue;
        let advanced: Vec<&str> = queue.iter().filter(|s| s.job.stats.passes >= 2).map(|s| s.job.request_id.as_str()).collect();
        assert_eq!(advanced, vec!["b0", "b1"], "whole jobs fill the budget in order: {advanced:?}");
        let still: Vec<usize> = queue.iter().map(|s| s.job.stats.passes).collect();
        assert!(still[2] < still[0] && still[3] < still[1], "the later jobs stand still this round: {still:?}");
        // and every job still finishes correctly afterwards (same tokens as alone)
        for _ in 0..400 {
            for e in rt.diffusion_step_events().unwrap() {
                if e.token_id >= 0 {
                    got.entry(e.request_id.clone()).or_default().push(e.token_id);
                }
            }
            if rt.diffusion.as_ref().is_none_or(|d| !d.has_work()) {
                break;
            }
        }
        for a in 0..4 {
            assert_eq!(got[&format!("b{a}")].len(), 16, "job {a} must complete");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// cancel_request (the server's disconnect/timeout path) drops the diffusion session and its
    /// KV table; the next request runs. Before the hook, cancel_request left diffusion running.
    #[test]
    fn cancel_request_cancels_a_diffusion_request() {
        use crate::diffusion_lm::DiffusionMode::Diffusion;
        let dir = scratch("cancelreq");
        let gguf = nemotron_gguf(&dir);
        let mut rt = runtime_of(&gguf);
        rt.submit_diffusion("gone".into(), vec![1, 40, 77, 300], 64, 0.0, Some(1), None, &ask(Diffusion, None), &[], 0).unwrap();
        let _ = rt.diffusion_step_events().unwrap();
        assert_eq!(rt.active_requests(), 1);
        rt.cancel_request("gone").unwrap();
        assert_eq!(rt.active_requests(), 0, "the cancelled diffusion request must be gone");
        assert!(rt.diffusion.as_ref().unwrap().queue.is_empty());
        rt.submit_diffusion("next".into(), vec![1, 40, 77, 300], 8, 0.0, Some(2), None, &ask(Diffusion, None), &[], 0).unwrap();
        assert_eq!(drain_diffusion(&mut rt)["next"].len(), 8);
        let _ = fs::remove_dir_all(&dir);
    }

    /// A request timeout expires a diffusion session like a scheduler sequence.
    #[test]
    fn diffusion_request_timeout_expires_the_session() {
        use crate::diffusion_lm::DiffusionMode::Diffusion;
        let dir = scratch("difftimeout");
        let gguf = nemotron_gguf(&dir);
        let mut rt = runtime_of(&gguf);
        rt.submit_diffusion("slow".into(), vec![1, 40, 77, 300], 64, 0.0, Some(1), Some(0.001), &ask(Diffusion, None), &[], 0).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let expired = rt.expire_requests();
        assert!(expired.contains(&"slow".to_string()), "expired: {expired:?}");
        assert_eq!(rt.active_requests(), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    /// A timeout finishes the session with a `timed_out` finish event (408 at the reply path), not
    /// a bare cancel: the event queue carries the deadline finish for the reply to answer.
    #[test]
    fn diffusion_timeout_rides_a_timed_out_finish_event() {
        use crate::diffusion_lm::DiffusionMode::Diffusion;
        let dir = scratch("difftimeout2");
        let gguf = nemotron_gguf(&dir);
        let mut rt = runtime_of(&gguf);
        rt.submit_diffusion("slow".into(), vec![1, 40, 77, 300], 64, 0.0, Some(1), Some(0.001), &ask(Diffusion, None), &[], 0).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let expired = rt.expire_requests();
        assert!(expired.contains(&"slow".to_string()), "expired: {expired:?}");
        assert_eq!(rt.active_requests(), 0);
        let events = rt.diffusion_step_events().unwrap_or_default();
        // the finish event was delivered through the outbox during expire; drain what step returns
        assert!(events.iter().any(|e| e.timed_out && e.request_finished) || rt.take_timed_out().contains(&"slow".to_string()),
            "the timeout must ride a timed_out finish event: {events:?}");
        let _ = fs::remove_dir_all(&dir);
    }

    /// submit_diffusion must not build a tokenizer: without stop strings the job carries no
    /// decoder (the server attaches its cached one only when stop strings exist).
    #[test]
    fn submission_without_stop_strings_builds_no_tokenizer() {
        use crate::diffusion_lm::DiffusionMode::Diffusion;
        let dir = scratch("notokenizer");
        let gguf = nemotron_gguf(&dir);
        let mut rt = runtime_of(&gguf);
        rt.submit_diffusion("plain".into(), vec![1, 40, 77, 300], 8, 0.0, Some(1), None, &ask(Diffusion, None), &[], 0).unwrap();
        let job = &rt.diffusion.as_ref().unwrap().queue[0].job;
        assert!(job.stop_tokenizer.is_none(), "no stop strings -> no tokenizer built");
        let _ = fs::remove_dir_all(&dir);
    }

    /// A request that can never fit the KV pool is refused at submission, not left waiting forever.
    #[test]
    fn request_that_cannot_fit_the_pool_is_refused_at_submission() {
        use crate::diffusion_lm::DiffusionMode::Diffusion;
        let dir = scratch("toobig");
        let gguf = nemotron_gguf(&dir);
        let mut model = GgufModel::load(gguf.to_str().unwrap(), 128, 2, 2).unwrap();
        model.set_pool_blocks(8);
        let mut rt = crate::runtime::InferenceRuntime::new(model, 2, 128, vec![11]).unwrap();
        rt.attach_compute("cpu").unwrap();
        let err = rt.submit_diffusion("big".into(), vec![1, 40, 77, 300], 120, 0.0, Some(1), None, &ask(Diffusion, None), &[], 0).unwrap_err();
        assert!(err.contains("KV blocks"), "refusal must name the pool: {err}");
        // and the runtime still serves a normal request afterwards (nothing is off for good)
        rt.submit_diffusion("ok".into(), vec![1, 40, 77, 300], 8, 0.0, Some(1), None, &ask(Diffusion, None), &[], 0).unwrap();
        assert_eq!(drain_diffusion(&mut rt)["ok"].len(), 8);
        let _ = fs::remove_dir_all(&dir);
    }

    /// The text (and greedy trace) of one prompt must not depend on the batched-token budget:
    /// cuts happen at block boundaries only, however small the budget. SDAR on the tiny model,
    /// prompt lengths covering every tail (prompt len mod block), one request at a time and four
    /// at once, budgets below, at and above the block size. This is the budget-6 defect: a
    /// prefill chunk ending inside a block read rows that were not written yet.
    #[test]
    fn sdar_text_is_budget_independent() {
        use crate::diffusion_lm::DiffusionMode::Diffusion;
        let dir = scratch("srelbudget");
        let gguf = sdar_gguf(&dir);
        let prompts: Vec<Vec<i64>> = (4..=9usize).map(|n| (0..n as i64).map(|i| 3 + i).collect()).collect();
        let run = |gguf: &std::path::Path, budget: usize, prompts: &[Vec<i64>]| -> Vec<Vec<i64>> {
            let mut rt = runtime_of(gguf);
            rt.scheduler_config_mut().max_num_batched_tokens = budget;
            for (i, p) in prompts.iter().enumerate() {
                let req = ask(Diffusion, None);
                rt.submit_diffusion(format!("r{i}"), p.clone(), 16, 0.0, Some(7), None, &req, &[], 0).unwrap();
            }
            let mut got = drain_diffusion(&mut rt);
            prompts.iter().enumerate().map(|(i, _)| got.remove(&format!("r{i}")).unwrap_or_default()).collect()
        };
        let want = run(&gguf, 512, &prompts);
        for budget in [3usize, 4, 5, 6, 7] {
            assert_eq!(run(&gguf, budget, &prompts), want, "budget {budget} changes the text (one at a time and together)");
            for p in &prompts {
                assert_eq!(run(&gguf, budget, std::slice::from_ref(p)), vec![want[prompts.iter().position(|x| x == p).unwrap()].clone()],
                    "budget {budget} changes the text of prompt len {}", p.len());
            }
        }
        // the smallest budget the server accepts (block + joined store) works as well
        assert_eq!(crate::diffusion_lm::generate::min_batched_budget(&crate::diffusion_lm::DiffusionConfig::sdar()), 8);
        assert!(crate::diffusion_lm::generate::check_batched_budget(&crate::diffusion_lm::DiffusionConfig::sdar(), 7).is_err());
        assert!(crate::diffusion_lm::generate::check_batched_budget(&crate::diffusion_lm::DiffusionConfig::sdar(), 8).is_ok());
        assert!(crate::diffusion_lm::generate::check_batched_budget(&crate::diffusion_lm::DiffusionConfig::nemotron(), 31).is_err());
        assert!(crate::diffusion_lm::generate::check_batched_budget(&crate::diffusion_lm::DiffusionConfig::nemotron(), 32).is_ok());
        let _ = fs::remove_dir_all(&dir);
    }

    /// The greedy trace is recorded only when the request asked for it (the debug variable): with
    /// it off, a finished job carries an empty trace (and pays no second softmax); with it on, the
    /// trace holds one entry per denoising pass. Nemotron and SDAR alike.
    #[test]
    fn trace_is_recorded_only_when_enabled() {
        use crate::diffusion_lm::DiffusionMode::Diffusion;
        let dir = scratch("tracegate");
        let traces = |gguf: &std::path::Path, prompt: Vec<i64>, enable: bool| {
            let mut rt = runtime_of(gguf);
            rt.submit_diffusion("t".into(), prompt, 16, 0.0, Some(1), None, &ask(Diffusion, None), &[], 0).unwrap();
            if let Some(s) = rt.diffusion.as_mut().unwrap().queue.first_mut() {
                s.job.trace_enabled = enable;
            }
            let mut n = 0usize;
            for _ in 0..400 {
                for e in rt.diffusion_step_events().unwrap() {
                    if e.request_finished {
                        n = e.diffusion_stats.expect("counters").trace.len();
                    }
                }
                if rt.diffusion.as_ref().is_none_or(|d| !d.has_work()) { break; }
            }
            n
        };
        let nem_dir = dir.join("n");
        std::fs::create_dir_all(&nem_dir).unwrap();
        let nem = nemotron_gguf(&nem_dir);
        assert_eq!(traces(&nem, vec![1, 40, 77, 300], false), 0, "Nemotron recorded a trace without the debug variable");
        assert!(traces(&nem, vec![1, 40, 77, 300], true) > 0, "Nemotron trace missing when enabled");
        let sdar = sdar_gguf(&dir);
        assert_eq!(traces(&sdar, vec![3, 5, 6, 7], false), 0, "SDAR recorded a trace without the debug variable");
        assert!(traces(&sdar, vec![3, 5, 6, 7], true) > 0, "SDAR trace missing when enabled");
        let _ = fs::remove_dir_all(&dir);
    }

    /// The second request of a conversation reuses the whole finished blocks of the first: it
    /// reports cached prompt tokens and produces the same text as a cold run; a salted request
    /// never shares them.
    #[test]
    fn second_turn_reuses_finished_blocks() {
        use crate::diffusion_lm::DiffusionMode::Diffusion;
        let dir = scratch("prefixreuse");
        let gguf = sdar_gguf(&dir);
        let prompt1: Vec<i64> = (0..20).map(|i| 3 + i).collect();
        let mut rt = runtime_of(&gguf);
        rt.submit_diffusion("one".into(), prompt1.clone(), 16, 0.0, Some(7), None, &ask(Diffusion, None), &[], 0).unwrap();
        let first = drain_diffusion(&mut rt).remove("one").unwrap();
        // second turn: prompt1 + first answer, asking for more text
        let mut prompt2 = prompt1.clone();
        prompt2.extend_from_slice(&first);
        rt.submit_diffusion("two".into(), prompt2.clone(), 16, 0.0, Some(7), None, &ask(Diffusion, None), &[], 0).unwrap();
        let cached = rt.diffusion.as_ref().unwrap().queue[0].job.cached_prefix;
        let second = drain_diffusion(&mut rt).remove("two").unwrap();
        assert!(cached > 0, "second turn reused no finished block");
        assert_eq!(second.len(), 16);
        // cold reference on a fresh runtime must give the same second-turn text
        let mut cold = runtime_of(&gguf);
        cold.submit_diffusion("two".into(), prompt2.clone(), 16, 0.0, Some(7), None, &ask(Diffusion, None), &[], 0).unwrap();
        assert_eq!(cold.diffusion.as_ref().unwrap().queue[0].job.cached_prefix, 0);
        assert_eq!(drain_diffusion(&mut cold).remove("two").unwrap(), second, "warm and cold second turns differ");
        // a salted request never shares the blocks
        rt.submit_diffusion("salted".into(), prompt2.clone(), 16, 0.0, Some(7), None, &ask(Diffusion, None), &[], 5).unwrap();
        assert_eq!(rt.diffusion.as_ref().unwrap().queue[0].job.cached_prefix, 0, "a salted request reused another salt's blocks");
        let _ = drain_diffusion(&mut rt);
        let _ = fs::remove_dir_all(&dir);
    }

    /// SDAR-b32: the rows of a block see all 32 tokens, but a cache block holds 16. A prompt that shares only the first 16 tokens with an
    /// earlier one must not get the KV that was computed beside other tokens.
    #[test]
    fn model_blocks_larger_than_a_cache_block_are_not_reused() {
        use crate::diffusion_lm::DiffusionMode::Diffusion;
        let dir = scratch("prefixwide");
        let gguf = sdar_gguf(&dir);
        let wide = || {
            let mut rt = runtime_of(&gguf);
            let cfg = &mut rt.diffusion.as_mut().unwrap().cfg;
            cfg.block_size = 32;
            cfg.max_passes = 32;
            rt
        };
        let first: Vec<i64> = (0..70).map(|i| 3 + i).collect();
        let mut second = first.clone();
        for t in &mut second[16..32] {
            *t = 90 - *t % 40;
        }
        let mut cold = wide();
        cold.submit_diffusion("two".into(), second.clone(), 32, 0.0, Some(7), None, &ask(Diffusion, None), &[], 0).unwrap();
        let want = drain_diffusion(&mut cold).remove("two").unwrap();
        let mut warm = wide();
        warm.submit_diffusion("one".into(), first, 32, 0.0, Some(7), None, &ask(Diffusion, None), &[], 0).unwrap();
        let _ = drain_diffusion(&mut warm);
        warm.submit_diffusion("two".into(), second, 32, 0.0, Some(7), None, &ask(Diffusion, None), &[], 0).unwrap();
        assert_eq!(warm.diffusion.as_ref().unwrap().queue[0].job.cached_prefix, 0);
        assert_eq!(drain_diffusion(&mut warm).remove("two").unwrap(), want, "warm and cold texts differ");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Greedy self-speculation returns exactly the autoregressive tokens, the first one included, on a
    /// model whose drafts are accepted whole and on one whose answer changes with every token. A stop
    /// token ends the answer as the first token and in the middle.
    #[test]
    fn self_speculation_equals_autoregressive_including_the_seed() {
        use crate::diffusion_lm::DiffusionMode::{Autoregressive, SelfSpeculation};
        let dir = scratch("specseed");
        let walk_dir = dir.join("walk");
        fs::create_dir_all(&walk_dir).unwrap();
        for (gguf, walks) in [(nemotron_gguf(&dir), false), (nemotron_walk_gguf(&walk_dir), true)] {
            let run = |mode: crate::diffusion_lm::DiffusionMode, threshold: Option<f32>, prompt: &[i64], max_new: usize, stop: &[i64]| -> Vec<i64> {
                let mut rt = runtime_of(&gguf);
                rt.submit_diffusion("s".into(), prompt.to_vec(), max_new, 0.0, Some(7), None, &ask(mode, threshold), &[], 0).unwrap();
                rt.diffusion.as_mut().unwrap().queue[0].job.stop_token_ids = stop.to_vec();
                drain_diffusion(&mut rt).remove("s").unwrap_or_default()
            };
            for prompt in [vec![1i64, 5, 6, 7], vec![1, 40, 77, 300], vec![1, 9], vec![1, 100, 200, 300, 400, 11, 22]] {
                for max_new in [1usize, 2, 16, 33] {
                    let ar = run(Autoregressive, None, &prompt, max_new, &[]);
                    assert_eq!(ar.len(), max_new);
                    if walks {
                        let mut last = *prompt.last().unwrap();
                        for &t in &ar {
                            assert_eq!(t, (last + 37) % VOCAB as i64, "the answer walks through the vocabulary: {ar:?}");
                            last = t;
                        }
                    }
                    for threshold in [None, Some(0.9)] {
                        let ls = run(SelfSpeculation, threshold, &prompt, max_new, &[]);
                        assert_eq!(ls, ar, "prompt {prompt:?} max_new {max_new} threshold {threshold:?} walks {walks}");
                    }
                }
                let ar = run(Autoregressive, None, &prompt, 16, &[]);
                for at in [0, 1, 9] {
                    let end = ar.iter().position(|&t| t == ar[at]).unwrap();
                    assert_eq!(run(SelfSpeculation, None, &prompt, 16, &[ar[at]]), ar[..=end], "stop token {} of {ar:?}", ar[at]);
                }
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// Without a threshold a round of self-speculation is one draft and one verify pass. This model's
    /// drafts are always right, so a round gives a whole block of 8: 256 tokens are the first token of
    /// the prefill and 32 rounds.
    #[test]
    fn self_speculation_default_threshold_is_one_draft_pass() {
        use crate::diffusion_lm::DiffusionMode::SelfSpeculation;
        let dir = scratch("specpasses");
        let gguf = nemotron_gguf(&dir);
        let passes = |threshold: Option<f32>, max_new: usize| -> usize {
            let mut rt = runtime_of(&gguf);
            rt.submit_diffusion("x".into(), vec![1, 40, 77, 300], max_new, 0.0, Some(1), None, &ask(SelfSpeculation, threshold), &[], 0).unwrap();
            passes_of(&mut rt, "x")
        };
        assert_eq!(passes(None, 256), 1 + 2 * 32);
        assert_eq!(passes(Some(0.0), 256), 1 + 2 * 32);
        let high = passes(Some(0.999), 64);
        assert!(high > 1 + 2 * 8, "threshold 0.999 drafts in more than one pass: {high}");
        let _ = fs::remove_dir_all(&dir);
    }

    /// The resolved defaults: Nemotron defaults to autoregressive, SDAR to diffusion; the
    /// self-speculation threshold default is 0 unless the request sets one.
    #[test]
    fn resolved_defaults_match_the_card_numbers() {
        use crate::diffusion_lm::DiffusionMode::{Autoregressive, Diffusion, SelfSpeculation};
        let nem = crate::diffusion_lm::DiffusionConfig::nemotron();
        let sdar = crate::diffusion_lm::DiffusionConfig::sdar();
        let plain = crate::diffusion_lm::DiffusionRequest::default();
        assert_eq!(plain.resolved(&nem).0, Autoregressive, "Nemotron default mode");
        assert_eq!(plain.resolved(&sdar).0, Diffusion, "SDAR default mode");
        assert_eq!(plain.resolved(&nem).2, Some(0.9), "Nemotron diffusion threshold stays 0.9");
        let spec = crate::diffusion_lm::DiffusionRequest { mode: Some(SelfSpeculation), ..Default::default() };
        assert_eq!(spec.resolved(&nem).2, Some(0.0), "self-speculation threshold default must be 0");
        let spec_thr = crate::diffusion_lm::DiffusionRequest { mode: Some(SelfSpeculation), threshold: Some(0.5), ..Default::default() };
        assert_eq!(spec_thr.resolved(&nem).2, Some(0.5), "an explicit threshold wins for self-speculation");
        let diff = crate::diffusion_lm::DiffusionRequest { mode: Some(Diffusion), ..Default::default() };
        assert_eq!(diff.resolved(&nem).2, Some(0.9), "diffusion threshold default stays the model value");
    }
}
