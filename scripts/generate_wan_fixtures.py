#!/usr/bin/env python3
"""Generate tiny random Wan2.1 reference fixtures using real diffusers & transformers classes.

Outputs:
  rust/engine/testdata/wan21_tiny/
    model_index.json
    scheduler/scheduler_config.json
    text_encoder/{config.json, model.safetensors}
    tokenizer/{tokenizer.json, tokenizer_config.json}
    transformer/{config.json, diffusion_pytorch_model.safetensors}
    vae/{config.json, diffusion_pytorch_model.safetensors}
    reference/{reference.safetensors, meta.json}

Usage:
  /tmp/wan_py/bin/python scripts/generate_wan_fixtures.py
"""
import json
from pathlib import Path

import numpy as np
import torch
from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from safetensors.torch import save_file
from transformers import UMT5Config, UMT5EncoderModel

OUT = Path(__file__).resolve().parent.parent / "rust" / "engine" / "testdata" / "wan21_tiny"


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def make_tiny_unigram_tokenizer(tok_dir: Path):
    tok_dir.mkdir(parents=True, exist_ok=True)
    # Matches Wan-AI/Wan2.1-T2V-1.3B-Diffusers tokenizer.json pipeline:
    # Replace(" {2,}" -> " ") + Metaspace("▁", prepend_scheme="always") + Unigram + TemplateProcessing(append </s>).
    vocab = [
        ["<pad>", 0.0],
        ["</s>", 0.0],
        ["<s>", 0.0],
        ["<unk>", 0.0],
        ["▁a", -1.0],
        ["▁red", -1.2],
        ["▁cat", -1.2],
        ["▁blue", -1.3],
        ["▁dog", -1.3],
        ["▁runs", -1.4],
        ["▁fast", -1.4],
        ["▁slow", -1.4],
        ["▁video", -1.1],
        ["▁sky", -1.3],
        ["▁bad", -1.3],
        ["▁blur", -1.4],
        ["▁", -3.0],
    ]
    for ch in "abcdefghijklmnopqrstuvwxyz0123456789.,!?":
        vocab.append([ch, -4.0])
    while len(vocab) < 64:
        vocab.append([f"<sp{len(vocab)}>", -10.0])

    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 0, "content": "<pad>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "</s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 2, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 3, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}
            ],
        },
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": "\u2581",
            "prepend_scheme": "always",
            "split": True,
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "pair": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "special_tokens": {
                "</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}
            },
        },
        "decoder": {
            "type": "Metaspace",
            "replacement": "\u2581",
            "prepend_scheme": "always",
            "split": True,
        },
        "model": {
            "type": "Unigram",
            "unk_id": 3,
            "vocab": vocab,
        },
    }
    write_json(tok_dir / "tokenizer.json", tok_json)
    write_json(tok_dir / "tokenizer_config.json", {
        "tokenizer_class": "T5Tokenizer",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "model_max_length": 64,
        "extra_ids": 0,
    })
    return vocab


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    if OUT.exists():
        import shutil
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    # 1. model_index.json
    write_json(OUT / "model_index.json", {
        "_class_name": "WanPipeline",
        "_diffusers_version": "0.33.0.dev0",
        "scheduler": ["diffusers", "UniPCMultistepScheduler"],
        "text_encoder": ["transformers", "UMT5EncoderModel"],
        "tokenizer": ["transformers", "T5TokenizerFast"],
        "transformer": ["diffusers", "WanTransformer3DModel"],
        "vae": ["diffusers", "AutoencoderKLWan"],
    })

    # 2. Tokenizer
    make_tiny_unigram_tokenizer(OUT / "tokenizer")

    # 3. UMT5-XXL tiny encoder (per-layer relative_attention_bias!)
    te_cfg = UMT5Config(
        vocab_size=64,
        d_model=32,
        d_ff=64,
        d_kv=16,
        num_heads=2,
        num_layers=2,
        num_decoder_layers=2,
        relative_attention_num_buckets=32,
        relative_attention_max_distance=128,
        layer_norm_epsilon=1e-6,
        dense_act_fn="gelu_new",
        is_gated_act=True,
        feed_forward_proj="gated-gelu",
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
        tie_word_embeddings=False,
    )
    te = UMT5EncoderModel(te_cfg).eval().float()
    with torch.no_grad():
        for name, p in te.named_parameters():
            if "weight" in name or "bias" in name:
                p.copy_(torch.randn_like(p) * 0.25)
    te_dir = OUT / "text_encoder"
    te_dir.mkdir(parents=True)
    te_cfg_dict = te_cfg.to_dict()
    te_cfg_dict["architectures"] = ["UMT5EncoderModel"]
    write_json(te_dir / "config.json", te_cfg_dict)
    te_sd = {k: v.contiguous().float() for k, v in te.state_dict().items() if k != "encoder.embed_tokens.weight"}
    save_file(te_sd, str(te_dir / "model.safetensors"))

    # 4. WanTransformer3DModel tiny
    tr_cfg = {
        "_class_name": "WanTransformer3DModel",
        "added_kv_proj_dim": None,
        "attention_head_dim": 24,
        "cross_attn_norm": True,
        "eps": 1e-6,
        "ffn_dim": 96,
        "freq_dim": 16,
        "image_dim": None,
        "in_channels": 4,
        "num_attention_heads": 2,
        "num_layers": 2,
        "out_channels": 4,
        "patch_size": [1, 2, 2],
        "qk_norm": "rms_norm_across_heads",
        "rope_max_seq_len": 64,
        "text_dim": 32,
    }
    tr = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=24,
        in_channels=4,
        out_channels=4,
        text_dim=32,
        freq_dim=16,
        ffn_dim=96,
        num_layers=2,
        cross_attn_norm=True,
        qk_norm="rms_norm_across_heads",
        eps=1e-6,
        rope_max_seq_len=64,
    ).eval().float()
    with torch.no_grad():
        for name, p in tr.named_parameters():
            p.copy_(torch.randn_like(p) * 0.15)
    tr_dir = OUT / "transformer"
    tr_dir.mkdir(parents=True)
    write_json(tr_dir / "config.json", tr_cfg)
    save_file({k: v.contiguous().float() for k, v in tr.state_dict().items()}, str(tr_dir / "diffusion_pytorch_model.safetensors"))

    # 5. AutoencoderKLWan tiny (multiple temporal chunks: T_lat=3 -> T_vid=5)
    latents_mean = [-0.2, 0.1, -0.05, 0.3]
    latents_std = [1.5, 0.9, 1.2, 0.8]
    vae_cfg = {
        "_class_name": "AutoencoderKLWan",
        "attn_scales": [],
        "base_dim": 8,
        "dim_mult": [1, 2],
        "dropout": 0.0,
        "latents_mean": latents_mean,
        "latents_std": latents_std,
        "num_res_blocks": 1,
        "temperal_downsample": [True],
        "z_dim": 4,
    }
    vae = AutoencoderKLWan(
        base_dim=8,
        z_dim=4,
        dim_mult=[1, 2],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[True],
        dropout=0.0,
    ).eval().float()
    with torch.no_grad():
        for name, p in vae.named_parameters():
            p.copy_(torch.randn_like(p) * 0.2)
    vae_dir = OUT / "vae"
    vae_dir.mkdir(parents=True)
    write_json(vae_dir / "config.json", vae_cfg)
    # Save ONLY keys that exist in vae.state_dict()
    save_file({k: v.contiguous().float() for k, v in vae.state_dict().items()}, str(vae_dir / "diffusion_pytorch_model.safetensors"))

    # 6. UniPCMultistepScheduler
    sched_cfg = {
        "_class_name": "UniPCMultistepScheduler",
        "beta_end": 0.02,
        "beta_schedule": "linear",
        "beta_start": 0.0001,
        "disable_corrector": [],
        "dynamic_thresholding_ratio": 0.995,
        "final_sigmas_type": "zero",
        "flow_shift": 3.0,
        "lower_order_final": True,
        "num_train_timesteps": 1000,
        "predict_x0": True,
        "prediction_type": "flow_prediction",
        "rescale_betas_zero_snr": False,
        "sample_max_value": 1.0,
        "solver_order": 2,
        "solver_p": None,
        "solver_type": "bh2",
        "steps_offset": 0,
        "thresholding": False,
        "timestep_spacing": "linspace",
        "trained_betas": None,
        "use_beta_sigmas": False,
        "use_exponential_sigmas": False,
        "use_flow_sigmas": True,
        "use_karras_sigmas": False,
    }
    sched_dir = OUT / "scheduler"
    sched_dir.mkdir(parents=True)
    write_json(sched_dir / "scheduler_config.json", sched_cfg)

    refs = {}
    with torch.no_grad():
        # Stage A: UMT5 encoder (with trailing padding masked out, matching WanPipeline)
        umt5_ids = torch.tensor([[4, 5, 6, 1, 0, 0]], dtype=torch.long)
        umt5_mask = torch.tensor([[1, 1, 1, 1, 0, 0]], dtype=torch.long)
        umt5_out = te(input_ids=umt5_ids, attention_mask=umt5_mask).last_hidden_state
        # Also compute WanPipeline masked/trimmed behavior (valid_len=4, padded with 0)
        umt5_trim = te(input_ids=umt5_ids[:, :4]).last_hidden_state
        umt5_wan = torch.zeros_like(umt5_out)
        umt5_wan[:, :4] = umt5_trim
        refs["umt5_input_ids"] = umt5_ids.to(torch.int32)
        refs["umt5_attention_mask"] = umt5_mask.to(torch.int32)
        refs["umt5_hidden_wan"] = umt5_wan.contiguous()

        # Stage B: UniPC scheduler over 4 steps
        sched = UniPCMultistepScheduler.from_config(sched_cfg)
        sched.set_timesteps(4)
        refs["sched_sigmas"] = sched.sigmas.contiguous().float()
        refs["sched_timesteps"] = sched.timesteps.contiguous().to(torch.int64)
        s_lat = torch.randn(1, 4, 3, 4, 4, dtype=torch.float32)
        refs["sched_latents_init"] = s_lat.contiguous()
        model_outs = [torch.randn_like(s_lat) * 0.5 for _ in range(4)]
        step_outs = []
        cur = s_lat.clone()
        for i, t in enumerate(sched.timesteps):
            cur = sched.step(model_outs[i], t, cur, return_dict=False)[0]
            step_outs.append(cur.clone())
        refs["sched_model_outs"] = torch.stack(model_outs, dim=0).contiguous()
        refs["sched_step_outs"] = torch.stack(step_outs, dim=0).contiguous()

        # Stage C: WanTransformer3DModel single step
        tr_lat = torch.randn(1, 4, 3, 4, 4, dtype=torch.float32)
        tr_ts = torch.tensor([750], dtype=torch.long)
        tr_enc = umt5_wan.clone()
        rot_cos, rot_sin = tr.rope(tr_lat)
        tr_out = tr(hidden_states=tr_lat, timestep=tr_ts, encoder_hidden_states=tr_enc, return_dict=False)[0]
        refs["tr_latents"] = tr_lat.contiguous()
        refs["tr_timestep"] = tr_ts.to(torch.int64)
        refs["tr_enc_hidden"] = tr_enc.contiguous()
        refs["tr_rot_cos"] = rot_cos.contiguous().float()
        refs["tr_rot_sin"] = rot_sin.contiguous().float()
        refs["tr_out"] = tr_out.contiguous().float()

        # Stage D: AutoencoderKLWan decode with 3 temporal chunks (T_lat=3 -> T_vid=5 frames)
        vae_lat = torch.randn(1, 4, 3, 4, 4, dtype=torch.float32) * 0.3
        # Apply WanPipeline denormalization: z * std + mean
        mean_t = torch.tensor(latents_mean, dtype=torch.float32).view(1, 4, 1, 1, 1)
        std_t = torch.tensor(latents_std, dtype=torch.float32).view(1, 4, 1, 1, 1)
        vae_lat_denorm = vae_lat * std_t + mean_t
        vae_dec = vae.decode(vae_lat_denorm, return_dict=False)[0]
        refs["vae_latents_norm"] = vae_lat.contiguous()
        refs["vae_latents_denorm"] = vae_lat_denorm.contiguous()
        refs["vae_decoded"] = vae_dec.contiguous().float()

        # Stage E: Full pipeline (2 steps, CFG=3.5, pos vs neg prompt)
        pos_ids = torch.tensor([[4, 5, 6, 1, 0, 0]], dtype=torch.long)
        neg_ids = torch.tensor([[4, 14, 15, 1, 0, 0]], dtype=torch.long)
        pos_emb = torch.zeros(1, 6, 32, dtype=torch.float32)
        pos_emb[:, :4] = te(input_ids=pos_ids[:, :4]).last_hidden_state
        neg_emb = torch.zeros(1, 6, 32, dtype=torch.float32)
        neg_emb[:, :4] = te(input_ids=neg_ids[:, :4]).last_hidden_state
        full_lat_init = torch.randn(1, 4, 3, 4, 4, dtype=torch.float32)
        full_sched = UniPCMultistepScheduler.from_config(sched_cfg)
        full_sched.set_timesteps(2)
        guidance_scale = 3.5
        lat = full_lat_init.clone()
        for t in full_sched.timesteps:
            t_in = t.unsqueeze(0)
            noise_cond = tr(lat, t_in, pos_emb, return_dict=False)[0]
            noise_uncond = tr(lat, t_in, neg_emb, return_dict=False)[0]
            noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
            lat = full_sched.step(noise_pred, t, lat, return_dict=False)[0]
        full_video = vae.decode(lat * std_t + mean_t, return_dict=False)[0]
        refs["full_pos_ids"] = pos_ids.to(torch.int32)
        refs["full_neg_ids"] = neg_ids.to(torch.int32)
        refs["full_latents_init"] = full_lat_init.contiguous()
        refs["full_latents_final"] = lat.contiguous()
        refs["full_video"] = full_video.contiguous().float()

    ref_dir = OUT / "reference"
    ref_dir.mkdir(parents=True)
    save_file(refs, str(ref_dir / "reference.safetensors"))
    write_json(ref_dir / "meta.json", {
        "steps": 2,
        "guidance_scale": 3.5,
        "t_lat": 3,
        "h_lat": 4,
        "w_lat": 4,
        "vae_tensors": len(vae.state_dict()),
        "transformer_tensors": len(tr.state_dict()),
        "text_encoder_tensors": len(te.state_dict()),
        "diffusers_version": __import__("diffusers").__version__,
        "transformers_version": __import__("transformers").__version__,
    })
    print(f"Generated Wan2.1 tiny fixture at {OUT}")
    print(f"  TE tensors:  {len(te.state_dict())}")
    print(f"  TR tensors:  {len(tr.state_dict())}")
    print(f"  VAE tensors: {len(vae.state_dict())}")
    print(f"  umt5_wan:    {tuple(refs['umt5_hidden_wan'].shape)}")
    print(f"  tr_out:      {tuple(refs['tr_out'].shape)}")
    print(f"  vae_decoded: {tuple(refs['vae_decoded'].shape)}")
    print(f"  full_video:  {tuple(refs['full_video'].shape)}")


if __name__ == "__main__":
    main()
