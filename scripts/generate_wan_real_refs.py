#!/usr/bin/env python3
"""Reference values of a published Wan 2.1 model, stage by stage, for the ignored test `wan_real_model_stages`.

    python3 scripts/generate_wan_real_refs.py <model folder> <out.safetensors> [width height frames steps]

Text encoder and VAE run in FP32 on the CPU, the transformer in FP32 on the GPU (FP16 as well, to show how far rounding alone moves the result).
"""
import sys

import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel
from safetensors.torch import save_file
from transformers import AutoTokenizer, UMT5EncoderModel

PROMPT = "A red fox runs through a snowy forest, golden hour, cinematic"
NEGATIVE = "Bright tones, overexposed, static, blurred details, subtitles, worst quality, low quality"
GUIDANCE = 5.0


def rel(a, b):
    a, b = a.float().cpu(), b.float().cpu()
    return ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item()


@torch.no_grad()
def main():
    model, out = sys.argv[1:3]
    width, height, frames, steps = (int(v) for v in sys.argv[3:7]) if len(sys.argv) > 6 else (480, 272, 17, 10)
    tok = AutoTokenizer.from_pretrained(model, subfolder="tokenizer")
    te = UMT5EncoderModel.from_pretrained(model, subfolder="text_encoder", torch_dtype=torch.float32)
    ref = {}

    def encode(text):
        t = tok(text, padding="max_length", max_length=512, truncation=True, return_attention_mask=True, return_tensors="pt")
        n = int(t.attention_mask.sum())
        e = te(t.input_ids, t.attention_mask).last_hidden_state[0]
        e[n:] = 0
        return e.contiguous()

    ref["pos_emb"], ref["neg_emb"] = encode(PROMPT), encode(NEGATIVE)
    del te
    shape = (1, 16, (frames - 1) // 4 + 1, height // 8, width // 8)
    start = torch.randn(shape, generator=torch.Generator().manual_seed(7), dtype=torch.float32)
    ref["start"] = start[0]

    def run(dtype):
        tr = WanTransformer3DModel.from_pretrained(model, subfolder="transformer", torch_dtype=dtype).to("cuda")
        sched = UniPCMultistepScheduler.from_pretrained(model, subfolder="scheduler")
        sched.set_timesteps(steps, device="cuda")
        x, first = start.to("cuda"), None
        for t in sched.timesteps:
            args = dict(hidden_states=x.to(dtype), timestep=t.expand(1), return_dict=False)
            pos = tr(encoder_hidden_states=ref["pos_emb"][None].to("cuda", dtype), **args)[0].float()
            neg = tr(encoder_hidden_states=ref["neg_emb"][None].to("cuda", dtype), **args)[0].float()
            first = first or (pos, neg, t)
            x = sched.step(neg + GUIDANCE * (pos - neg), t, x, return_dict=False)[0]
        del tr
        torch.cuda.empty_cache()
        return first, x

    (pos, neg, t), final = run(torch.float32)
    (pos16, neg16, _), final16 = run(torch.float16)
    print(f"FP16 against FP32: first step {rel(pos16, pos):.2e} / {rel(neg16, neg):.2e}, latents after {steps} steps {rel(final16, final):.2e}")
    ref |= {"eps_pos": pos[0], "eps_neg": neg[0], "t": t.float().reshape(1), "final": final[0]}

    vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32)
    mean, std = (torch.tensor(v).view(1, -1, 1, 1, 1) for v in (vae.config.latents_mean, vae.config.latents_std))
    videos = [vae.decode(z.cpu() * std + mean, return_dict=False)[0].clamp(-1, 1) for z in (final, final16)]
    mse = (videos[0] - videos[1]).pow(2).mean().item() / 4
    print(f"PSNR of the FP16 video against the FP32 one: {-10 * torch.tensor(mse).log10().item():.2f} dB")
    ref["video"] = videos[0][0]
    save_file({k: v.cpu().contiguous().float() for k, v in ref.items()}, out)


main()
