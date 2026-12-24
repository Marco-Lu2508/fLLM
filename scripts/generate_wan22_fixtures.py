#!/usr/bin/env python3
"""Generate tiny Wan2.2-TI2V-5B fixtures with real diffusers for stage-by-stage Rust parity tests."""
import json
import os
import torch
from safetensors.torch import save_file
from diffusers import AutoencoderKLWan, WanTransformer3DModel, UniPCMultistepScheduler

OUT = os.path.join(os.path.dirname(__file__), "..", "rust", "engine", "testdata", "wan22_tiny")
for sub in ["transformer", "vae", "scheduler", "reference"]:
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)

torch.manual_seed(42)

# Tiny Wan2.2-TI2V-5B-shaped VAE (is_residual=True, patch_size=2, in/out=12, z_dim=4, 1 temporal downsample)
vae = AutoencoderKLWan(
    base_dim=8,
    decoder_base_dim=8,
    z_dim=4,
    dim_mult=[1, 2, 2],
    num_res_blocks=1,
    attn_scales=[],
    temperal_downsample=[False, True],
    dropout=0.0,
    is_residual=True,
    in_channels=12,
    out_channels=12,
    patch_size=2,
    scale_factor_spatial=8,
    scale_factor_temporal=2,
    latents_mean=[0.1, -0.2, 0.05, 0.15],
    latents_std=[0.5, 0.8, 0.6, 0.7],
).float().eval()

# Tiny Wan2.2-TI2V-5B-shaped transformer (in/out=4, patch=[1,2,2], expand_timesteps=True)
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
).float().eval()

with torch.no_grad():
    # 1. VAE encode (I2V input image [1, 3, 1, 16, 16] -> patchify [1, 12, 1, 8, 8] -> latent [1, 4, 1, 2, 2])
    img = torch.randn(1, 3, 1, 16, 16) * 0.5
    enc_dist = vae.encode(img).latent_dist
    enc_mean = enc_dist.mean
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    enc_norm = (enc_mean - mean) / std

    # 2. VAE decode (multi-chunk: t_lat=3 -> 5 frames, [1, 3, 5, 16, 16])
    z_norm = torch.randn(1, 4, 3, 2, 2) * 0.5
    dec = vae.decode(z_norm * std + mean).sample

    # 3. Transformer with expand_timesteps (per-token timestep [1, seq] -> temb [1, seq, dim])
    lat = torch.randn(1, 4, 3, 4, 4) * 0.5  # seq = 3 * 2 * 2 = 12
    enc_h = torch.randn(1, 6, 32) * 0.5
    # First frame (4 tokens) has timestep 0 (clean I2V conditioning), remaining 8 tokens have t=500.
    ts_tok = torch.tensor([[0.0] * 4 + [500.0] * 8], dtype=torch.float32)
    tr_out = tr(hidden_states=lat, timestep=ts_tok, encoder_hidden_states=enc_h).sample

# Save weights
save_file({k: v.contiguous() for k, v in vae.state_dict().items()}, os.path.join(OUT, "vae", "diffusion_pytorch_model.safetensors"))
save_file({k: v.contiguous() for k, v in tr.state_dict().items()}, os.path.join(OUT, "transformer", "diffusion_pytorch_model.safetensors"))

with open(os.path.join(OUT, "vae", "config.json"), "w") as f:
    json.dump(dict(vae.config), f, indent=2)
with open(os.path.join(OUT, "transformer", "config.json"), "w") as f:
    json.dump(dict(tr.config), f, indent=2)

sch = UniPCMultistepScheduler(
    num_train_timesteps=1000,
    flow_shift=5.0,
    use_flow_sigmas=True,
    prediction_type="flow_prediction",
    predict_x0=True,
    solver_order=2,
    solver_type="bh2",
    lower_order_final=True,
    final_sigmas_type="zero",
)
sch.save_config(os.path.join(OUT, "scheduler"))

with open(os.path.join(OUT, "model_index.json"), "w") as f:
    json.dump({
        "_class_name": "WanPipeline",
        "boundary_ratio": None,
        "expand_timesteps": True,
        "scheduler": ["diffusers", "UniPCMultistepScheduler"],
        "text_encoder": ["transformers", "UMT5EncoderModel"],
        "tokenizer": ["transformers", "T5TokenizerFast"],
        "transformer": ["diffusers", "WanTransformer3DModel"],
        "transformer_2": [None, None],
        "vae": ["diffusers", "AutoencoderKLWan"],
    }, f, indent=2)

save_file({
    "img_in": img.contiguous(),
    "enc_mean": enc_mean.contiguous(),
    "enc_norm": enc_norm.contiguous(),
    "z_norm": z_norm.contiguous(),
    "vae_decoded": dec.contiguous(),
    "tr_latents": lat.contiguous(),
    "tr_enc_hidden": enc_h.contiguous(),
    "tr_timestep_tok": ts_tok.contiguous(),
    "tr_out": tr_out.contiguous(),
}, os.path.join(OUT, "reference", "reference.safetensors"))

print("Generated wan22_tiny fixtures:")
print("  vae tensors:", len(vae.state_dict()))
print("  tr tensors:", len(tr.state_dict()))
print("  enc_mean:", tuple(enc_mean.shape), "dec:", tuple(dec.shape), "tr_out:", tuple(tr_out.shape))
