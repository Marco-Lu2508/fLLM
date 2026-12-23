#!/usr/bin/env python3
"""Generate tiny random FLUX.1 (dev and schnell) diffusers fixtures and per-stage reference tensors.

Uses the real `diffusers` and `transformers` implementations so Rust tests in
`rust/engine/src/image_gen/flux_tests.rs` can verify every stage numerically:
  1. FlowMatchEulerDiscreteScheduler sigmas & timesteps (dynamic shift for dev, static for schnell)
  2. CLIPTextModel pooled EOS output (`text_encoder/`)
  3. T5EncoderModel sequence output (`text_encoder_2/`)
  4. One FluxTransformer2DModel forward step (double + single blocks, with/without guidance_embeds)
  5. AutoencoderKL VAE decode (with inverse scaling_factor / shift_factor)
  6. Full FluxPipeline run from a fixed initial latent (for two different prompts)

Usage:
    /tmp/diffusers_venv/bin/python scripts/generate_flux_fixtures.py
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxPipeline, FluxTransformer2DModel
from diffusers.pipelines.flux.pipeline_flux import calculate_shift
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import CLIPTextConfig, CLIPTextModel, PreTrainedTokenizerFast, T5Config, T5EncoderModel


def build_tiny_wordlevel_tokenizer(out_dir: pathlib.Path, pad_tok: str, eos_tok: str, bos_tok: str | None, max_len: int) -> PreTrainedTokenizerFast:
    vocab = {pad_tok: 0, eos_tok: 1}
    if bos_tok and bos_tok not in vocab:
        vocab[bos_tok] = len(vocab)
    vocab[" "] = len(vocab)
    chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?:;-_/"
    for ch in chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)

    tok_backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token=pad_tok))
    tok_backend.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"
    tok_backend.save(str(tok_path))

    kwargs = {
        "tokenizer_file": str(tok_path),
        "pad_token": pad_tok,
        "eos_token": eos_tok,
        "unk_token": pad_tok,
        "model_max_length": max_len,
    }
    if bos_tok:
        kwargs["bos_token"] = bos_tok
    tok = PreTrainedTokenizerFast(**kwargs)
    tok.save_pretrained(str(out_dir))
    return tok


def randomize_small_weights(module: torch.nn.Module, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if not p.is_floating_point():
                continue
            if "norm" in name and p.ndim == 1 and "bias" not in name:
                p.copy_(1.0 + 0.05 * torch.randn(p.shape, generator=g, dtype=p.dtype))
            elif "bias" in name and p.ndim == 1:
                p.copy_(0.05 * torch.randn(p.shape, generator=g, dtype=p.dtype))
            else:
                p.copy_(0.1 * torch.randn(p.shape, generator=g, dtype=p.dtype))


def generate_variant(out: pathlib.Path, guidance_embeds: bool, use_dynamic_shifting: bool, shift: float, seed: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    refs_dir = out / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float32)

    clip_max_len = 16
    t5_max_len = 16
    prompt = "red cat"
    prompt2 = "blue dog"
    steps = 3
    height = 16
    width = 16
    vae_scale = 2  # 2 blocks -> 2x downsample
    h_lat = height // vae_scale
    w_lat = width // vae_scale
    h_p = h_lat // 2
    w_p = w_lat // 2
    c_lat = 4
    in_channels = c_lat * 4  # packed channels = 16
    guidance_scale = 3.5 if guidance_embeds else 0.0

    # 1. Tokenizers
    tok_clip = build_tiny_wordlevel_tokenizer(out / "tokenizer", "<|pad|>", "<|endoftext|>", "<|startoftext|>", clip_max_len)
    tok_t5 = build_tiny_wordlevel_tokenizer(out / "tokenizer_2", "<pad>", "</s>", None, t5_max_len)
    clip_vocab = max(tok_clip.get_vocab().values()) + 1
    t5_vocab = max(tok_t5.get_vocab().values()) + 1

    # 2. Tiny CLIPTextModel (eos_token_id=1 so transformers picks first eos position cleanly)
    clip_cfg = CLIPTextConfig(
        vocab_size=clip_vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=clip_max_len,
        layer_norm_eps=1e-5,
        hidden_act="quick_gelu",
        bos_token_id=tok_clip.bos_token_id,
        eos_token_id=tok_clip.eos_token_id,
        pad_token_id=tok_clip.pad_token_id,
    )
    clip_model = CLIPTextModel(clip_cfg).eval()
    randomize_small_weights(clip_model, seed + 1)
    clip_model.save_pretrained(str(out / "text_encoder"), safe_serialization=True)

    # 3. Tiny T5EncoderModel
    t5_cfg = T5Config(
        vocab_size=t5_vocab,
        d_model=32,
        d_ff=64,
        d_kv=8,
        num_heads=4,
        num_layers=2,
        num_decoder_layers=2,
        relative_attention_num_buckets=8,
        relative_attention_max_distance=16,
        layer_norm_epsilon=1e-6,
        feed_forward_proj="gated-gelu",
        is_gated_act=True,
        tie_word_embeddings=False,
        pad_token_id=tok_t5.pad_token_id,
        eos_token_id=tok_t5.eos_token_id,
    )
    t5_model = T5EncoderModel(t5_cfg).eval()
    randomize_small_weights(t5_model, seed + 2)
    t5_model.save_pretrained(str(out / "text_encoder_2"), safe_serialization=True)

    # 4. Tiny FluxTransformer2DModel
    # head_dim=16, axes_dims_rope=[4, 6, 6] (sum=16)
    tr_cfg = {
        "patch_size": 1,
        "in_channels": in_channels,
        "out_channels": in_channels,
        "num_layers": 2,
        "num_single_layers": 2,
        "attention_head_dim": 16,
        "num_attention_heads": 2,
        "joint_attention_dim": 32,
        "pooled_projection_dim": 32,
        "guidance_embeds": guidance_embeds,
        "axes_dims_rope": [4, 6, 6],
    }
    transformer = FluxTransformer2DModel(**tr_cfg).eval()
    randomize_small_weights(transformer, seed + 3)
    transformer.save_pretrained(str(out / "transformer"), safe_serialization=True)

    # 5. Tiny AutoencoderKL (matches FLUX: use_quant_conv=False, use_post_quant_conv=False, scaling/shift set)
    vae = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=["DownEncoderBlock2D", "DownEncoderBlock2D"],
        up_block_types=["UpDecoderBlock2D", "UpDecoderBlock2D"],
        block_out_channels=[8, 16],
        layers_per_block=1,
        act_fn="silu",
        latent_channels=c_lat,
        norm_num_groups=4,
        sample_size=32,
        scaling_factor=0.3611,
        shift_factor=0.1159,
        use_quant_conv=False,
        use_post_quant_conv=False,
    ).eval()
    randomize_small_weights(vae, seed + 4)
    vae.save_pretrained(str(out / "vae"), safe_serialization=True)

    # 6. FlowMatchEulerDiscreteScheduler
    sched_cfg = {
        "num_train_timesteps": 1000,
        "shift": shift,
        "use_dynamic_shifting": use_dynamic_shifting,
        "base_shift": 0.5,
        "max_shift": 1.15,
        "base_image_seq_len": 256,
        "max_image_seq_len": 4096,
    }
    scheduler = FlowMatchEulerDiscreteScheduler(**sched_cfg)
    scheduler.save_pretrained(str(out / "scheduler"))

    # 7. Save model_index.json
    model_index = {
        "_class_name": "FluxPipeline",
        "_diffusers_version": "0.30.0",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "CLIPTextModel"],
        "text_encoder_2": ["transformers", "T5EncoderModel"],
        "tokenizer": ["transformers", "CLIPTokenizer"],
        "tokenizer_2": ["transformers", "T5TokenizerFast"],
        "transformer": ["diffusers", "FluxTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
    }
    (out / "model_index.json").write_text(json.dumps(model_index, indent=2) + "\n")

    # 8. Build reference tensors
    pipe = FluxPipeline(
        scheduler=scheduler,
        vae=vae,
        text_encoder=clip_model,
        tokenizer=tok_clip,
        text_encoder_2=t5_model,
        tokenizer_2=tok_t5,
        transformer=transformer,
    )

    with torch.no_grad():
        # Stage A: scheduler
        raw_sigmas = np.linspace(1.0, 1.0 / steps, steps)
        image_seq_len = h_p * w_p
        mu = calculate_shift(
            image_seq_len,
            sched_cfg["base_image_seq_len"],
            sched_cfg["max_image_seq_len"],
            sched_cfg["base_shift"],
            sched_cfg["max_shift"],
        ) if use_dynamic_shifting else None
        scheduler.set_timesteps(sigmas=raw_sigmas, mu=mu)
        (refs_dir / "scheduler.json").write_text(json.dumps({
            "steps": steps,
            "use_dynamic_shifting": use_dynamic_shifting,
            "shift": shift,
            "mu": float(mu) if mu is not None else None,
            "sigmas": [float(x) for x in scheduler.sigmas.tolist()],
            "timesteps": [float(x) for x in scheduler.timesteps.tolist()],
        }, indent=2) + "\n")

        # Stage B1: CLIP-L
        clip_inputs = tok_clip(prompt, padding="max_length", max_length=clip_max_len, truncation=True, return_tensors="pt")
        clip_out = clip_model(clip_inputs.input_ids, output_hidden_states=False).pooler_output
        save_file({
            "input_ids": clip_inputs.input_ids.squeeze(0).to(torch.int64).contiguous(),
            "pooled_prompt_embeds": clip_out.squeeze(0).to(torch.float32).contiguous(),
        }, str(refs_dir / "clip_encoder.safetensors"))

        # Stage B2: T5-XXL
        t5_inputs = tok_t5(prompt, padding="max_length", max_length=t5_max_len, truncation=True, return_tensors="pt")
        t5_out = t5_model(t5_inputs.input_ids, output_hidden_states=False)[0]
        save_file({
            "input_ids": t5_inputs.input_ids.squeeze(0).to(torch.int64).contiguous(),
            "prompt_embeds": t5_out.squeeze(0).to(torch.float32).contiguous(),
        }, str(refs_dir / "t5_encoder.safetensors"))

        # Stage C: One FluxTransformer2DModel step
        g = torch.Generator().manual_seed(seed + 100)
        lat_in = torch.randn((1, c_lat, h_lat, w_lat), generator=g, dtype=torch.float32)
        packed_in = FluxPipeline._pack_latents(lat_in, 1, c_lat, h_lat, w_lat)
        img_ids = FluxPipeline._prepare_latent_image_ids(1, h_p, w_p, device="cpu", dtype=torch.float32)
        txt_ids = torch.zeros((t5_max_len, 3), dtype=torch.float32)
        t_norm = float(scheduler.timesteps[0].item()) / 1000.0
        g_tensor = torch.tensor([guidance_scale], dtype=torch.float32) if guidance_embeds else None
        model_out = transformer(
            hidden_states=packed_in,
            encoder_hidden_states=t5_out,
            pooled_projections=clip_out,
            timestep=torch.tensor([t_norm], dtype=torch.float32),
            img_ids=img_ids,
            txt_ids=txt_ids,
            guidance=g_tensor,
            return_dict=False,
        )[0]
        save_file({
            "latent_in": lat_in.squeeze(0).contiguous(),
            "packed_in": packed_in.squeeze(0).contiguous(),
            "timestep_norm": torch.tensor([t_norm], dtype=torch.float32),
            "guidance": torch.tensor([guidance_scale], dtype=torch.float32),
            "prompt_embeds": t5_out.squeeze(0).contiguous(),
            "pooled_prompt_embeds": clip_out.squeeze(0).contiguous(),
            "model_out": model_out.squeeze(0).contiguous(),
        }, str(refs_dir / "transformer_step.safetensors"))

        # Stage D: VAE decode
        vae_lat = torch.randn((1, c_lat, h_lat, w_lat), generator=g, dtype=torch.float32)
        decoded = vae.decode((vae_lat / vae.config.scaling_factor) + vae.config.shift_factor, return_dict=False)[0]
        save_file({
            "latent_in": vae_lat.squeeze(0).contiguous(),
            "decoded_pixels": decoded.squeeze(0).contiguous(),
        }, str(refs_dir / "vae_decode.safetensors"))

        # Stage E: Full pipeline for two prompts from the same fixed initial latent
        init_lat = torch.randn((1, c_lat, h_lat, w_lat), generator=g, dtype=torch.float32)
        init_packed = FluxPipeline._pack_latents(init_lat, 1, c_lat, h_lat, w_lat)
        px1 = pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            max_sequence_length=t5_max_len,
            latents=init_packed.clone(),
            output_type="np",
        ).images[0]  # (H, W, 3) in [0, 1]
        px2 = pipe(
            prompt=prompt2,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            max_sequence_length=t5_max_len,
            latents=init_packed.clone(),
            output_type="np",
        ).images[0]
        # Store as NCHW in [-1, 1] (matching Rust clamped decoder output).
        px1_t = torch.from_numpy(px1).permute(2, 0, 1).contiguous() * 2.0 - 1.0
        px2_t = torch.from_numpy(px2).permute(2, 0, 1).contiguous() * 2.0 - 1.0
        save_file({
            "initial_latents": init_lat.squeeze(0).contiguous(),
            "pixels_prompt1": px1_t,
            "pixels_prompt2": px2_t,
        }, str(refs_dir / "pipeline.safetensors"))

        (refs_dir / "meta.json").write_text(json.dumps({
            "prompt": prompt,
            "prompt2": prompt2,
            "width": width,
            "height": height,
            "h_lat": h_lat,
            "w_lat": w_lat,
            "steps": steps,
            "guidance_embeds": guidance_embeds,
            "guidance_scale": guidance_scale,
            "max_sequence_length": t5_max_len,
            "clip_max_length": clip_max_len,
        }, indent=2) + "\n")

    print(f"Generated FLUX fixture at {out} (guidance_embeds={guidance_embeds})")


def main() -> None:
    root = pathlib.Path("rust/engine/testdata")
    generate_variant(root / "flux_tiny_dev", guidance_embeds=True, use_dynamic_shifting=True, shift=3.0, seed=20261)
    generate_variant(root / "flux_tiny_schnell", guidance_embeds=False, use_dynamic_shifting=False, shift=1.0, seed=20262)


if __name__ == "__main__":
    main()
