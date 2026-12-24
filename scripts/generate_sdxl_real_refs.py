#!/usr/bin/env python3
"""Reference values of the published SDXL base model, for the ignored test `sdxl_real_model_stages`.

    python3 scripts/generate_sdxl_real_refs.py <model folder> <out.safetensors> <picture.png> [fp16|fp32]

1024x1024, 20 Euler steps, guidance 5, negative prompt "blurry, low quality", start noise of the engine for seed 7. UNet and text encoders run in the
named format, the VAE in FP32 (it leaves the range of FP16).
"""
import gc
import sys

import numpy as np
import torch
from diffusers import AutoencoderKL, StableDiffusionXLPipeline
from safetensors.torch import save_file

PROMPT, NEGATIVE = "A red fox in a snowy forest, golden hour", "blurry, low quality"


def engine_noise(seed, n):
    """`gaussian_latents` of the engine: SplitMix64 and Box-Muller."""
    step = np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + step + np.arange(1, n + n % 2 + 1, dtype=np.uint64) * step
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        bits = ((z ^ (z >> np.uint64(31))) >> np.uint64(11)).astype(np.float64)
    r, angle = np.sqrt(-2 * np.log((bits[0::2] + 1) / (2.0**53 + 1))), 2 * np.pi * bits[1::2] / 2.0**53
    return torch.tensor(np.stack([r * np.cos(angle), r * np.sin(angle)], 1).reshape(-1)[:n], dtype=torch.float32)


@torch.no_grad()
def main():
    model, out, picture = sys.argv[1:4]
    dtype = torch.float32 if sys.argv[4:] == ["fp32"] else torch.float16
    pipe = StableDiffusionXLPipeline.from_pretrained(model, variant="fp16", torch_dtype=dtype)
    pipe.enable_model_cpu_offload()
    refs, forward = {}, pipe.unet.forward

    def first_pass(x, t, **k):
        y = forward(x, t, **k)
        if not refs:
            added = k["added_cond_kwargs"]
            refs.update(unet_in=x, t=t.reshape(1), ctx=k["encoder_hidden_states"], pooled=added["text_embeds"], time_ids=added["time_ids"], unet_out=y[0])
        return y

    pipe.unet.forward = first_pass
    start = engine_noise(7, 4 * 128 * 128).reshape(1, 4, 128, 128)
    z = pipe(prompt=PROMPT, negative_prompt=NEGATIVE, height=1024, width=1024, num_inference_steps=20, guidance_scale=5.0, latents=start.to("cuda", dtype), output_type="latent").images.float()
    processor = pipe.image_processor
    del pipe, forward, first_pass
    gc.collect()
    torch.cuda.empty_cache()
    vae = AutoencoderKL.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32).to("cuda")
    refs.update(final=z, pixels=vae.decode(z / vae.config.scaling_factor).sample)
    processor.postprocess(refs["pixels"], output_type="pil")[0].save(picture)
    save_file({k: v.float().cpu().contiguous() for k, v in refs.items()}, out)


main()
