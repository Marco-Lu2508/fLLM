#!/usr/bin/env python3
"""Reference values of a published FLUX.2-klein-4B model, stage by stage, for `flux2_real_model_stages`.

    python3 scripts/generate_flux2_real_refs.py <model folder> <out.safetensors> [width height steps]
"""
import sys

import numpy as np
import torch
from diffusers import Flux2KleinPipeline
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
from safetensors.torch import save_file

PROMPT = "A red fox in a snowy forest, golden hour"


@torch.no_grad()
def main():
    model, out = sys.argv[1:3]
    width, height, steps = (int(v) for v in sys.argv[3:6]) if len(sys.argv) > 5 else (512, 512, 4)
    pipe = Flux2KleinPipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
    # (text encoder and transformer together do not fit on a card of 16 GB)
    pipe.enable_model_cpu_offload()

    prompt_embeds, text_ids = pipe.encode_prompt(
        prompt=PROMPT,
        device="cuda",
        max_sequence_length=512,
        text_encoder_out_layers=(9, 18, 27),
    )
    packed_latents, latent_ids = pipe.prepare_latents(
        batch_size=1,
        num_latents_channels=pipe.transformer.config.in_channels // 4,
        height=height,
        width=width,
        dtype=torch.bfloat16,
        device="cuda",
        generator=torch.Generator("cuda").manual_seed(7),
    )
    sigmas = np.linspace(1.0, 1.0 / steps, steps).tolist()
    mu = compute_empirical_mu(image_seq_len=packed_latents.shape[1], num_steps=steps)
    pipe.scheduler.set_timesteps(num_inference_steps=steps, device="cuda", sigmas=sigmas, mu=mu)
    t0 = pipe.scheduler.timesteps[0]
    step_out = pipe.transformer(
        hidden_states=packed_latents,
        timestep=t0.expand(1) / 1000.0,
        guidance=None,
        encoder_hidden_states=prompt_embeds,
        txt_ids=text_ids,
        img_ids=latent_ids,
        return_dict=False,
    )[0]

    vae_in = torch.randn((1, 32, height // 8, width // 8), generator=torch.Generator().manual_seed(11)).to("cuda", torch.bfloat16)
    vae_out = pipe.vae.decode(vae_in, return_dict=False)[0]

    save_file(
        {
            "prompt_embeds": prompt_embeds[0].float().cpu().contiguous(),
            "packed_latents": packed_latents[0].float().cpu().contiguous(),
            "t0": t0.float().cpu().reshape(1).contiguous(),
            "transformer_step": step_out[0].float().cpu().contiguous(),
            "vae_in": vae_in[0].float().cpu().contiguous(),
            "vae_out": vae_out[0].float().cpu().contiguous(),
        },
        out,
    )
    print(f"Saved FLUX.2 real references to {out} (mu={mu:.6f})")


if __name__ == "__main__":
    main()
