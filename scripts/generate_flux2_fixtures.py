#!/usr/bin/env python3
"""Generate tiny random FLUX.2 Klein diffusers fixtures and per-stage reference tensors.

Uses the real `diffusers` (`Flux2KleinPipeline`, `Flux2Transformer2DModel`, `AutoencoderKLFlux2`,
`FlowMatchEulerDiscreteScheduler`) and `transformers` (`Qwen3ForCausalLM`) implementations so
Rust tests in `rust/engine/src/image_gen/flux2_tests.rs` can verify every stage numerically:
  1. Chat template tokenization (matches `tokenizer.apply_chat_template`)
  2. Multi-layer Qwen3 text encoder hidden states (`[1, 2, 3]` concatenated -> `3 * hidden_size`)
  3. FlowMatchEulerDiscreteScheduler sigmas & timesteps (`compute_empirical_mu`)
  4. One Flux2Transformer2DModel forward step (double + single blocks, 4D RoPE, SwiGLU)
  5. AutoencoderKLFlux2 decode with non-trivial `bn.running_mean` / `bn.running_var`
  6. Full Flux2KleinPipeline run from a fixed initial latent for two prompts
  7. Single-file BFL layout (`bfl_transformer.safetensors`) converted from the same weights

Usage:
    /tmp/wan_py/bin/python scripts/generate_flux2_fixtures.py
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import torch
from diffusers import (
    AutoencoderKLFlux2,
    FlowMatchEulerDiscreteScheduler,
    Flux2KleinPipeline,
    Flux2Transformer2DModel,
)
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM


CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n<think>\n\n</think>\n\n{%- endif %}"
)


def build_tiny_tokenizer(out_dir: pathlib.Path, max_len: int) -> PreTrainedTokenizerFast:
    vocab = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<think>": 3,
        "</think>": 4,
        " ": 5,
        "\n": 6,
    }
    chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?:;-_/<>"
    for ch in chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)

    tok_backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    tok_backend.pre_tokenizer = pre_tokenizers.Split(pattern="", behavior="isolated")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"
    tok_backend.save(str(tok_path))

    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path),
        pad_token="<|endoftext|>",
        eos_token="<|im_end|>",
        unk_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
        model_max_length=max_len,
    )
    tok.chat_template = CHAT_TEMPLATE
    tok.save_pretrained(str(out_dir))
    (out_dir / "chat_template.jinja").write_text(CHAT_TEMPLATE)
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


def diffusers_to_bfl_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    simple = {
        "x_embedder.weight": "img_in.weight",
        "context_embedder.weight": "txt_in.weight",
        "time_guidance_embed.timestep_embedder.linear_1.weight": "time_in.in_layer.weight",
        "time_guidance_embed.timestep_embedder.linear_2.weight": "time_in.out_layer.weight",
        "time_guidance_embed.guidance_embedder.linear_1.weight": "guidance_in.in_layer.weight",
        "time_guidance_embed.guidance_embedder.linear_2.weight": "guidance_in.out_layer.weight",
        "double_stream_modulation_img.linear.weight": "double_stream_modulation_img.lin.weight",
        "double_stream_modulation_txt.linear.weight": "double_stream_modulation_txt.lin.weight",
        "single_stream_modulation.linear.weight": "single_stream_modulation.lin.weight",
        "proj_out.weight": "final_layer.linear.weight",
    }
    for k, v in simple.items():
        if k in sd:
            out[v] = sd[k].contiguous()
    # norm_out.linear is [scale, shift] in diffusers; BFL final_layer.adaLN_modulation.1 is [shift, scale].
    scale, shift = sd["norm_out.linear.weight"].chunk(2, dim=0)
    out["final_layer.adaLN_modulation.1.weight"] = torch.cat([shift, scale], dim=0).contiguous()

    n_double = sum(1 for k in sd if k.startswith("transformer_blocks.") and k.endswith(".attn.to_q.weight"))
    for i in range(n_double):
        dp = f"transformer_blocks.{i}"
        bp = f"double_blocks.{i}"
        out[f"{bp}.img_attn.qkv.weight"] = torch.cat(
            [sd[f"{dp}.attn.to_q.weight"], sd[f"{dp}.attn.to_k.weight"], sd[f"{dp}.attn.to_v.weight"]], dim=0
        ).contiguous()
        out[f"{bp}.txt_attn.qkv.weight"] = torch.cat(
            [sd[f"{dp}.attn.add_q_proj.weight"], sd[f"{dp}.attn.add_k_proj.weight"], sd[f"{dp}.attn.add_v_proj.weight"]],
            dim=0,
        ).contiguous()
        out[f"{bp}.img_attn.proj.weight"] = sd[f"{dp}.attn.to_out.0.weight"].contiguous()
        out[f"{bp}.txt_attn.proj.weight"] = sd[f"{dp}.attn.to_add_out.weight"].contiguous()
        out[f"{bp}.img_attn.norm.query_norm.scale"] = sd[f"{dp}.attn.norm_q.weight"].contiguous()
        out[f"{bp}.img_attn.norm.key_norm.scale"] = sd[f"{dp}.attn.norm_k.weight"].contiguous()
        out[f"{bp}.txt_attn.norm.query_norm.scale"] = sd[f"{dp}.attn.norm_added_q.weight"].contiguous()
        out[f"{bp}.txt_attn.norm.key_norm.scale"] = sd[f"{dp}.attn.norm_added_k.weight"].contiguous()
        out[f"{bp}.img_mlp.0.weight"] = sd[f"{dp}.ff.linear_in.weight"].contiguous()
        out[f"{bp}.img_mlp.2.weight"] = sd[f"{dp}.ff.linear_out.weight"].contiguous()
        out[f"{bp}.txt_mlp.0.weight"] = sd[f"{dp}.ff_context.linear_in.weight"].contiguous()
        out[f"{bp}.txt_mlp.2.weight"] = sd[f"{dp}.ff_context.linear_out.weight"].contiguous()

    n_single = sum(
        1 for k in sd if k.startswith("single_transformer_blocks.") and k.endswith(".attn.to_qkv_mlp_proj.weight")
    )
    for i in range(n_single):
        dp = f"single_transformer_blocks.{i}"
        bp = f"single_blocks.{i}"
        out[f"{bp}.linear1.weight"] = sd[f"{dp}.attn.to_qkv_mlp_proj.weight"].contiguous()
        out[f"{bp}.linear2.weight"] = sd[f"{dp}.attn.to_out.weight"].contiguous()
        out[f"{bp}.norm.query_norm.scale"] = sd[f"{dp}.attn.norm_q.weight"].contiguous()
        out[f"{bp}.norm.key_norm.scale"] = sd[f"{dp}.attn.norm_k.weight"].contiguous()
    return out


def save_safetensors_dir(module: torch.nn.Module, out_dir: pathlib.Path, filename: str, cfg: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    sd = {k: v.detach().cpu().contiguous() for k, v in module.state_dict().items()}
    save_file(sd, str(out_dir / filename))


@torch.no_grad()
def main() -> None:
    out = pathlib.Path("rust/engine/testdata/flux2_tiny")
    refs = out / "refs"
    refs.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(17)
    torch.set_default_dtype(torch.float32)

    max_len = 64
    prompt1 = "red cat"
    prompt2 = "blue dog"
    steps = 3
    height = 16
    width = 16
    vae_scale = 2  # 2 blocks -> 2x
    h_lat = height // vae_scale  # 8
    w_lat = width // vae_scale   # 8
    hp = h_lat // 2              # 4
    wp = w_lat // 2              # 4
    c_lat = 4
    in_channels = c_lat * 4      # 16
    out_layers = (1, 2, 3)

    # 1. Tokenizer
    tok = build_tiny_tokenizer(out / "tokenizer", max_len)
    vocab_size = max(tok.get_vocab().values()) + 1

    # 2. Qwen3 text encoder
    te_cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        tie_word_embeddings=True,
    )
    te = Qwen3ForCausalLM(te_cfg).eval()
    randomize_small_weights(te, 101)
    # Use a distinct non-tied save dict matching transformers Qwen3ForCausalLM safetensors layout (no lm_head duplicate).
    te_sd = {k: v.detach().cpu().contiguous() for k, v in te.state_dict().items() if k != "lm_head.weight"}
    (out / "text_encoder").mkdir(parents=True, exist_ok=True)
    te_json = te_cfg.to_dict()
    te_json["architectures"] = ["Qwen3ForCausalLM"]
    (out / "text_encoder" / "config.json").write_text(json.dumps(te_json, indent=2) + "\n")
    save_file(te_sd, str(out / "text_encoder" / "model.safetensors"))

    # 3. Flux2Transformer2DModel
    tr_cfg = {
        "_class_name": "Flux2Transformer2DModel",
        "patch_size": 1,
        "in_channels": in_channels,
        "out_channels": in_channels,
        "num_layers": 2,
        "num_single_layers": 2,
        "attention_head_dim": 16,
        "num_attention_heads": 2,
        "joint_attention_dim": 96,  # 3 * 32
        "timestep_guidance_channels": 16,
        "mlp_ratio": 3.0,
        "axes_dims_rope": [4, 4, 4, 4],
        "rope_theta": 2000,
        "eps": 1e-6,
        "guidance_embeds": False,
    }
    tr = Flux2Transformer2DModel(**{k: v for k, v in tr_cfg.items() if not k.startswith("_")}).eval()
    randomize_small_weights(tr, 202)
    save_safetensors_dir(tr, out / "transformer", "diffusion_pytorch_model.safetensors", tr_cfg)
    save_file(diffusers_to_bfl_state_dict(tr.state_dict()), str(out / "bfl_transformer.safetensors"))

    # 4. AutoencoderKLFlux2 with non-trivial running BN stats
    vae_cfg = {
        "_class_name": "AutoencoderKLFlux2",
        "in_channels": 3,
        "out_channels": 3,
        "down_block_types": ["DownEncoderBlock2D", "DownEncoderBlock2D"],
        "up_block_types": ["UpDecoderBlock2D", "UpDecoderBlock2D"],
        "block_out_channels": [8, 16],
        "layers_per_block": 1,
        "act_fn": "silu",
        "latent_channels": c_lat,
        "norm_num_groups": 4,
        "sample_size": 16,
        "use_quant_conv": True,
        "use_post_quant_conv": True,
        "mid_block_add_attention": True,
        "batch_norm_eps": 1e-4,
        "batch_norm_momentum": 0.1,
        "patch_size": [2, 2],
    }
    vae = AutoencoderKLFlux2(**{k: v for k, v in vae_cfg.items() if not k.startswith("_")}).eval()
    randomize_small_weights(vae, 303)
    g_bn = torch.Generator().manual_seed(404)
    vae.bn.running_mean.copy_(0.3 * torch.randn(in_channels, generator=g_bn))
    vae.bn.running_var.copy_(0.5 + torch.rand(in_channels, generator=g_bn))
    vae.bn.num_batches_tracked.fill_(7)
    save_safetensors_dir(vae, out / "vae", "diffusion_pytorch_model.safetensors", vae_cfg)

    # 5. Scheduler
    sched_cfg = {
        "_class_name": "FlowMatchEulerDiscreteScheduler",
        "base_image_seq_len": 256,
        "base_shift": 0.5,
        "invert_sigmas": False,
        "max_image_seq_len": 4096,
        "max_shift": 1.15,
        "num_train_timesteps": 1000,
        "shift": 3.0,
        "shift_terminal": None,
        "stochastic_sampling": False,
        "time_shift_type": "exponential",
        "use_beta_sigmas": False,
        "use_dynamic_shifting": True,
        "use_exponential_sigmas": False,
        "use_karras_sigmas": False,
    }
    sched = FlowMatchEulerDiscreteScheduler.from_config(sched_cfg)
    (out / "scheduler").mkdir(parents=True, exist_ok=True)
    (out / "scheduler" / "scheduler_config.json").write_text(json.dumps(sched_cfg, indent=2) + "\n")

    model_index = {
        "_class_name": "Flux2KleinPipeline",
        "_diffusers_version": "0.43.0",
        "is_distilled": True,
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "Qwen3ForCausalLM"],
        "tokenizer": ["transformers", "Qwen2TokenizerFast"],
        "transformer": ["diffusers", "Flux2Transformer2DModel"],
        "vae": ["diffusers", "AutoencoderKLFlux2"],
    }
    (out / "model_index.json").write_text(json.dumps(model_index, indent=2) + "\n")

    # 6. Run real Flux2KleinPipeline for stage references & two full runs
    pipe = Flux2KleinPipeline(
        scheduler=sched,
        vae=vae,
        text_encoder=te,
        tokenizer=tok,
        transformer=tr,
        is_distilled=True,
    )

    chat_text = tok.apply_chat_template(
        [{"role": "user", "content": prompt1}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    tok_out = tok(chat_text, return_tensors="pt", padding="max_length", truncation=True, max_length=max_len)
    prompt_embeds, text_ids = pipe.encode_prompt(
        prompt=prompt1,
        device=torch.device("cpu"),
        max_sequence_length=max_len,
        text_encoder_out_layers=out_layers,
    )

    g_lat = torch.Generator().manual_seed(999)
    init_latents_nchw = torch.randn((1, c_lat, h_lat, w_lat), generator=g_lat, dtype=torch.float32)
    init_patchified = pipe._patchify_latents(init_latents_nchw)
    packed_latents, latent_ids = pipe.prepare_latents(
        batch_size=1,
        num_latents_channels=c_lat,
        height=height,
        width=width,
        dtype=torch.float32,
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(0),
        latents=init_patchified.clone(),
    )

    raw_sigmas = np.linspace(1.0, 1.0 / steps, steps).tolist()
    mu = compute_empirical_mu(image_seq_len=packed_latents.shape[1], num_steps=steps)
    sched.set_timesteps(num_inference_steps=steps, device="cpu", sigmas=raw_sigmas, mu=mu)
    t0 = sched.timesteps[0]
    step_out = tr(
        hidden_states=packed_latents,
        timestep=t0.expand(1) / 1000.0,
        guidance=None,
        encoder_hidden_states=prompt_embeds,
        txt_ids=text_ids,
        img_ids=latent_ids,
        return_dict=False,
    )[0]

    # VAE decode reference from a deterministic unpatchified latent
    vae_in = torch.randn((1, c_lat, h_lat, w_lat), generator=torch.Generator().manual_seed(505))
    vae_out = vae.decode(vae_in, return_dict=False)[0]

    # Full pipeline runs for two prompts from the same fixed initial latent
    lat_1 = pipe(
        prompt=prompt1,
        height=height,
        width=width,
        num_inference_steps=steps,
        guidance_scale=1.0,
        latents=init_patchified.clone(),
        output_type="latent",
        max_sequence_length=max_len,
        text_encoder_out_layers=out_layers,
        return_dict=False,
    )[0]
    pix_1 = vae.decode(lat_1, return_dict=False)[0]

    lat_2 = pipe(
        prompt=prompt2,
        height=height,
        width=width,
        num_inference_steps=steps,
        guidance_scale=1.0,
        latents=init_patchified.clone(),
        output_type="latent",
        max_sequence_length=max_len,
        text_encoder_out_layers=out_layers,
        return_dict=False,
    )[0]
    pix_2 = vae.decode(lat_2, return_dict=False)[0]

    save_file(
        {
            "prompt_embeds": prompt_embeds[0].contiguous(),
            "init_latents_nchw": init_latents_nchw[0].contiguous(),
            "packed_latents": packed_latents[0].contiguous(),
            "sigmas": sched.sigmas.float().contiguous(),
            "timesteps": sched.timesteps.float().contiguous(),
            "transformer_step": step_out[0].contiguous(),
            "vae_in": vae_in[0].contiguous(),
            "vae_out": vae_out[0].contiguous(),
            "full_latents_p1": lat_1[0].contiguous(),
            "full_pixels_p1": pix_1[0].contiguous(),
            "full_latents_p2": lat_2[0].contiguous(),
            "full_pixels_p2": pix_2[0].contiguous(),
        },
        str(refs / "stages.safetensors"),
    )

    meta = {
        "prompt1": prompt1,
        "prompt2": prompt2,
        "max_sequence_length": max_len,
        "steps": steps,
        "height": height,
        "width": width,
        "h_lat": h_lat,
        "w_lat": w_lat,
        "hp": hp,
        "wp": wp,
        "c_lat": c_lat,
        "mu": float(mu),
        "out_layers": list(out_layers),
        "input_ids": tok_out["input_ids"][0].tolist(),
        "attention_mask": tok_out["attention_mask"][0].tolist(),
    }
    (refs / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    diff_p = (pix_1 - pix_2).abs().max().item()
    print(f"Generated flux2_tiny fixture: mu={mu:.6f}, prompt diff max={diff_p:.6f}")
    print(f"  input_ids prefix ({sum(meta['attention_mask'])} valid): {meta['input_ids'][:12]}")


if __name__ == "__main__":
    main()
