#!/usr/bin/env python3
"""Generate tiny random Tongyi-MAI/Z-Image-Turbo diffusers fixtures and per-stage reference tensors.

Uses the real `diffusers` and `transformers` implementations so Rust tests in
`rust/engine/src/image_gen/` can verify every stage numerically:
  1. FlowMatchEulerDiscreteScheduler sigmas & timesteps
  2. Qwen3 text encoder output (`hidden_states[-2]`, masked to valid tokens)
  3. One ZImageTransformer2DModel forward step
  4. AutoencoderKL VAE decode (with inverse scaling_factor / shift_factor)
  5. Full ZImagePipeline run from a fixed initial latent (for two different prompts)

Usage:
    python3 scripts/generate_zimage_fixtures.py [--out rust/engine/testdata/z_image_tiny]
"""

from __future__ import annotations

import argparse
import json
import pathlib

import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, ZImagePipeline, ZImageTransformer2DModel
from diffusers.pipelines.z_image.pipeline_z_image import calculate_shift, get_default_z_image_sigmas
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model


TINY_CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking %}"
    "{{- '<think>\\n' }}"
    "{%- endif %}"
    "{%- endif %}"
)


def build_tiny_tokenizer(out_dir: pathlib.Path) -> PreTrainedTokenizerFast:
    vocab = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<think>": 3,
        "</think>": 4,
        "\n": 5,
        " ": 6,
    }
    chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?:;-_/"
    for ch in chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)

    tok_backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    tok_backend.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    tok_path = out_dir / "tokenizer.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_backend.save(str(tok_path))

    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path),
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        unk_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
        chat_template=TINY_CHAT_TEMPLATE,
    )
    tok.save_pretrained(str(out_dir))
    return tok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("rust/engine/testdata/z_image_tiny"),
    )
    args = parser.parse_args()
    out: pathlib.Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(12345)
    torch.set_default_dtype(torch.float32)

    # 1. Tiny tokenizer
    tokenizer = build_tiny_tokenizer(out / "tokenizer")
    vocab_size = max(tokenizer.get_vocab().values()) + 1

    # 2. Tiny Qwen3 text encoder (3 layers so hidden_states[-2] is layer 1, != input and != final layer)
    te_cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_word_embeddings=False,
    )
    text_encoder = Qwen3Model(te_cfg).eval()
    text_encoder.save_pretrained(str(out / "text_encoder"), safe_serialization=True)

    # 3. Tiny ZImageTransformer2DModel (same class & hardcoded t_embedder/adaLN rules as Z-Image-Turbo)
    tr_cfg = {
        "all_patch_size": [2],
        "all_f_patch_size": [1],
        "in_channels": 4,
        "dim": 32,
        "n_layers": 2,
        "n_refiner_layers": 1,
        "n_heads": 4,
        "n_kv_heads": 4,
        "norm_eps": 1e-5,
        "qk_norm": True,
        "cap_feat_dim": 32,
        "rope_theta": 256.0,
        "t_scale": 1000.0,
        "axes_dims": [2, 2, 4],
        "axes_lens": [128, 32, 32],
    }
    transformer = ZImageTransformer2DModel(**tr_cfg).eval()
    # Initialize adaLN / pad tokens to non-zero values so weight perturbations & modulation are exercised
    with torch.no_grad():
        for name, param in transformer.named_parameters():
            if "pad_token" in name or "adaLN" in name:
                param.copy_(torch.randn_like(param) * 0.05)
    transformer.save_pretrained(str(out / "transformer"), safe_serialization=True)

    # 4. Tiny AutoencoderKL (same flags as Z-Image-Turbo: no quant_conv / post_quant_conv, flux shift/scale)
    vae = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        block_out_channels=(8, 16),
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        layers_per_block=1,
        norm_num_groups=4,
        mid_block_add_attention=True,
        use_quant_conv=False,
        use_post_quant_conv=False,
        scaling_factor=0.3611,
        shift_factor=0.1159,
    ).eval()
    vae.save_pretrained(str(out / "vae"), safe_serialization=True)

    # 5. Scheduler matching Tongyi-MAI/Z-Image-Turbo
    scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        use_dynamic_shifting=False,
        shift=3.0,
    )
    scheduler.save_pretrained(str(out / "scheduler"))

    # 6. model_index.json matching Tongyi-MAI/Z-Image-Turbo
    (out / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "ZImagePipeline",
                "_diffusers_version": "fixture",
                "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
                "text_encoder": ["transformers", "Qwen3Model"],
                "tokenizer": ["transformers", "Qwen2Tokenizer"],
                "transformer": ["diffusers", "ZImageTransformer2DModel"],
                "vae": ["diffusers", "AutoencoderKL"],
            },
            indent=2,
        )
        + "\n"
    )

    # 7. Per-stage reference outputs
    refs_dir = out / "refs"
    refs_dir.mkdir(exist_ok=True)
    pipe = ZImagePipeline(
        scheduler=scheduler,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        transformer=transformer,
    )

    prompt = "red cat"
    prompt2 = "blue dog"
    max_seq = 32
    steps = 3
    height = 16
    width = 16
    h_lat = height // 2  # scale_factor = 2^(2-1) = 2
    w_lat = width // 2

    # Stage A: scheduler sigmas & timesteps
    raw_sigmas = get_default_z_image_sigmas(steps)
    image_seq_len = (h_lat // 2) * (w_lat // 2)
    mu = calculate_shift(image_seq_len, 256, 4096, 0.5, 1.15)
    scheduler.set_timesteps(sigmas=raw_sigmas, device="cpu", mu=mu)
    (refs_dir / "scheduler.json").write_text(
        json.dumps(
            {
                "steps": steps,
                "mu": float(mu),
                "raw_sigmas": [float(x) for x in raw_sigmas],
                "sigmas": [float(x) for x in scheduler.sigmas.tolist()],
                "timesteps": [float(x) for x in scheduler.timesteps.tolist()],
            },
            indent=2,
        )
        + "\n"
    )

    # Stage B: text encoder output (hidden_states[-2] filtered by attention_mask)
    with torch.no_grad():
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        enc = tokenizer(
            [rendered],
            padding="max_length",
            max_length=max_seq,
            truncation=True,
            return_tensors="pt",
        )
        te_out = text_encoder(
            input_ids=enc.input_ids,
            attention_mask=enc.attention_mask.bool(),
            output_hidden_states=True,
        )
        hs_m2 = te_out.hidden_states[-2][0]
        mask = enc.attention_mask[0].bool()
        cap_emb = hs_m2[mask].contiguous()
        save_file(
            {
                "input_ids": enc.input_ids[0].to(torch.int64).contiguous(),
                "attention_mask": mask.to(torch.uint8).contiguous(),
                "prompt_embeds": cap_emb.to(torch.float32).contiguous(),
            },
            str(refs_dir / "text_encoder.safetensors"),
        )

    # Stage C: one transformer forward step
    torch.manual_seed(999)
    fixed_latent = torch.randn(1, 4, h_lat, w_lat, dtype=torch.float32)
    t_norm = torch.tensor([0.25], dtype=torch.float32)
    with torch.no_grad():
        tr_out = transformer(
            [fixed_latent[0].unsqueeze(1)],  # (C, 1, H_lat, W_lat)
            t_norm,
            [cap_emb],
            return_dict=False,
        )[0][0].squeeze(1).contiguous()
        save_file(
            {
                "latent_in": fixed_latent[0].contiguous(),
                "t_norm": t_norm.contiguous(),
                "cap_feats": cap_emb.contiguous(),
                "model_out": tr_out.to(torch.float32).contiguous(),
            },
            str(refs_dir / "transformer_step.safetensors"),
        )

    # Stage D: VAE decode (using pipeline inverse scaling)
    with torch.no_grad():
        scaled_lat = (fixed_latent / vae.config.scaling_factor) + vae.config.shift_factor
        decoded = vae.decode(scaled_lat, return_dict=False)[0][0].contiguous()
        save_file(
            {
                "latent_in": fixed_latent[0].contiguous(),
                "decoded_pixels": decoded.to(torch.float32).contiguous(),
            },
            str(refs_dir / "vae_decode.safetensors"),
        )

    # Stage E: full pipeline from fixed latent (prompt 1 & prompt 2, raw float pixels)
    with torch.no_grad():
        out1 = pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=0.0,
            latents=fixed_latent.clone(),
            max_sequence_length=max_seq,
            output_type="np",
        ).images[0]  # HWC in [0, 1]
        out2 = pipe(
            prompt=prompt2,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=0.0,
            latents=fixed_latent.clone(),
            max_sequence_length=max_seq,
            output_type="np",
        ).images[0]
        # Convert HWC [0, 1] -> NCHW [-1, 1] to match unclipped/clipped comparisons
        px1 = torch.from_numpy(out1).permute(2, 0, 1).contiguous() * 2.0 - 1.0
        px2 = torch.from_numpy(out2).permute(2, 0, 1).contiguous() * 2.0 - 1.0
        save_file(
            {
                "initial_latents": fixed_latent[0].contiguous(),
                "pixels_prompt1": px1.to(torch.float32).contiguous(),
                "pixels_prompt2": px2.to(torch.float32).contiguous(),
            },
            str(refs_dir / "pipeline.safetensors"),
        )

    (refs_dir / "meta.json").write_text(
        json.dumps(
            {
                "prompt": prompt,
                "prompt2": prompt2,
                "rendered_prompt": rendered,
                "height": height,
                "width": width,
                "h_lat": h_lat,
                "w_lat": w_lat,
                "steps": steps,
                "max_sequence_length": max_seq,
                "cfg_scale": 0.0,
            },
            indent=2,
        )
        + "\n"
    )
    print("Generated fixture at", out)


if __name__ == "__main__":
    main()
