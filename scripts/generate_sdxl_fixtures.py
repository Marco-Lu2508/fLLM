#!/usr/bin/env python3
"""A tiny random Stable Diffusion XL with reference values of `diffusers` for `rust/engine/src/image_gen/sdxl_tests.rs`.

    python3 scripts/generate_sdxl_fixtures.py

Writes `rust/engine/testdata/sdxl_tiny`: the diffusers folder, the same weights as one checkpoint in the original layout (`checkpoint.safetensors`),
a LoRA in the naming of kohya, and `refs.safetensors`.
"""
import json
import pathlib
import shutil

import torch
from diffusers import AutoencoderKL, DDIMScheduler, EulerDiscreteScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from safetensors.torch import save_file
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

OUT = pathlib.Path(__file__).resolve().parents[1] / "rust/engine/testdata/sdxl_tiny"
PROMPT, NEGATIVE = "red cat", "dog"
LEN = 16


def randomize(module, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            r = torch.randn(p.shape, generator=g)
            fan = p[0].numel() if p.ndim > 1 else 1
            p.copy_((1 + 0.05 * r if "norm" in name and name.endswith("weight") else 0.05 * r) if p.ndim == 1 else r / fan**0.5)
            p.copy_(p.half().float())
    return module.eval()


def tokenizer(name, pad):
    folder = OUT / name
    folder.mkdir(parents=True)
    # (the byte alphabet of CLIP, only the letters of the prompts are used)
    letters = [chr(c) for c in range(33, 127)]
    vocab = {"!": 0} | {c: i for i, c in enumerate(letters) if c != "!"}
    for c in letters:
        vocab[c + "</w>"] = len(vocab)
    merges = ["r e", "c a", "re d</w>", "ca t</w>"]
    for m in merges:
        vocab[m.replace(" ", "")] = len(vocab)
    vocab["<|startoftext|>"] = len(vocab)
    vocab["<|endoftext|>"] = len(vocab)
    (folder / "vocab.json").write_text(json.dumps(vocab))
    (folder / "merges.txt").write_text("#version: 0.2\n" + "\n".join(merges) + "\n")
    (folder / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "CLIPTokenizer", "model_max_length": LEN, "pad_token": pad, "bos_token": "<|startoftext|>", "eos_token": "<|endoftext|>", "unk_token": "<|endoftext|>"}))
    return CLIPTokenizer.from_pretrained(folder), len(vocab)


def resnet(name):
    for a, b in (("norm1", "in_layers.0"), ("conv1", "in_layers.2"), ("time_emb_proj", "emb_layers.1"), ("norm2", "out_layers.0"), ("conv2", "out_layers.3"), ("conv_shortcut", "skip_connection")):
        name = name.replace(a, b)
    return name


def original_unet(state, levels, layers, attention):
    """Names of the original layout, written down from the block list of `openaimodel.py`, independently of the Rust side."""
    table = {"conv_in": "input_blocks.0.0", "time_embedding.linear_1": "time_embed.0", "time_embedding.linear_2": "time_embed.2",
             "add_embedding.linear_1": "label_emb.0.0", "add_embedding.linear_2": "label_emb.0.2", "conv_norm_out": "out.0", "conv_out": "out.2",
             "mid_block.resnets.0": "middle_block.0", "mid_block.attentions.0": "middle_block.1", "mid_block.resnets.1": "middle_block.2"}
    at = 1
    for i in range(levels):
        for j in range(layers):
            table[f"down_blocks.{i}.resnets.{j}"], table[f"down_blocks.{i}.attentions.{j}"] = f"input_blocks.{at}.0", f"input_blocks.{at}.1"
            at += 1
        if i + 1 < levels:
            table[f"down_blocks.{i}.downsamplers.0.conv"] = f"input_blocks.{at}.0.op"
            at += 1
    at = 0
    for i in range(levels):
        for j in range(layers + 1):
            table[f"up_blocks.{i}.resnets.{j}"], table[f"up_blocks.{i}.attentions.{j}"] = f"output_blocks.{at}.0", f"output_blocks.{at}.1"
            if j == layers and i + 1 < levels:
                table[f"up_blocks.{i}.upsamplers.0.conv"] = f"output_blocks.{at}.{2 if attention[levels - 1 - i] else 1}.conv"
            at += 1
    out = {}
    for name, value in state.items():
        key = max((k for k in table if name.startswith(k + ".")), key=len)
        rest = name[len(key):]
        out["model.diffusion_model." + table[key] + (resnet(rest) if "resnets" in key else rest)] = value
    return out


def original_vae(state, levels):
    out = {}
    for name, v in state.items():
        n = name.replace("mid_block.attentions.0.", "mid.attn_1.").replace("mid_block.resnets.0", "mid.block_1").replace("mid_block.resnets.1", "mid.block_2")
        for i in range(levels):
            n = n.replace(f"encoder.down_blocks.{i}.", f"encoder.down.{i}.").replace(f"decoder.up_blocks.{i}.", f"decoder.up.{levels - 1 - i}.")
        n = n.replace(".resnets.", ".block.").replace("conv_shortcut", "nin_shortcut").replace("downsamplers.0", "downsample").replace("upsamplers.0", "upsample").replace("conv_norm_out", "norm_out")
        if "attn_1" in n:
            for a, b in (("group_norm", "norm"), ("to_q", "q"), ("to_k", "k"), ("to_v", "v"), ("to_out.0", "proj_out")):
                n = n.replace(a, b)
            v = v[:, :, None, None] if v.ndim == 2 else v
        out["first_stage_model." + n] = v
    return out


def original_openclip(state):
    p, out = "conditioner.embedders.1.model.", {"conditioner.embedders.1.model.logit_scale": torch.tensor(1.0)}
    table = {"text_model.embeddings.token_embedding.weight": "token_embedding.weight", "text_model.embeddings.position_embedding.weight": "positional_embedding",
             "text_model.final_layer_norm.weight": "ln_final.weight", "text_model.final_layer_norm.bias": "ln_final.bias"}
    for name, v in state.items():
        if name in table:
            out[p + table[name]] = v
        elif name == "text_projection.weight":
            out[p + "text_projection"] = v.T
        elif ".self_attn." not in name:
            n = name.replace("text_model.encoder.layers", "transformer.resblocks").replace("layer_norm1", "ln_1").replace("layer_norm2", "ln_2").replace("fc1", "c_fc").replace("fc2", "c_proj")
            out[p + n] = v
    layers = {n.split(".")[3] for n in state if ".self_attn." in n}
    for i in layers:
        a, b = f"text_model.encoder.layers.{i}.self_attn.", f"{p}transformer.resblocks.{i}.attn."
        for kind in ("weight", "bias"):
            out[f"{b}in_proj_{kind}"] = torch.cat([state[f"{a}{x}_proj.{kind}"] for x in "qkv"])
            out[f"{b}out_proj.{kind}"] = state[f"{a}out_proj.{kind}"]
    return out


def with_prefix(state):
    """`transformers` 5 keeps CLIPTextModel without `text_model.`; files have it."""
    return {n if n.startswith(("text_model.", "text_projection")) else "text_model." + n: v for n, v in state.items()}


def lora(state, seed):
    """Every kind of target of a kohya file: original and diffusers names, the split feed-forward, a time projection."""
    g = torch.Generator().manual_seed(seed)
    names = {
        "lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q": "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q",
        "lora_unet_output_blocks_0_1_transformer_blocks_1_ff_net_0_proj": "up_blocks.0.attentions.0.transformer_blocks.1.ff.net.0.proj",
        "lora_unet_mid_block_attentions_0_proj_in": "mid_block.attentions.0.proj_in",
        "lora_unet_down_blocks_1_attentions_1_transformer_blocks_1_attn2_to_k": "down_blocks.1.attentions.1.transformer_blocks.1.attn2.to_k",
        "unet.up_blocks.0.attentions.1.transformer_blocks.0.attn2.to_out.0": "up_blocks.0.attentions.1.transformer_blocks.0.attn2.to_out.0",
        "lora_unet_input_blocks_1_0_in_layers_2": "down_blocks.0.resnets.0.conv1",
        "lora_unet_down_blocks_1_resnets_0_conv_shortcut": "down_blocks.1.resnets.0.conv_shortcut",
        "lora_unet_input_blocks_3_0_op": "down_blocks.0.downsamplers.0.conv",
        "lora_unet_output_blocks_2_2_conv": "up_blocks.0.upsamplers.0.conv",
        "lora_unet_mid_block_resnets_1_conv2": "mid_block.resnets.1.conv2",
        "lora_unet_out_2": "conv_out",
    }
    out, merged = {}, dict(state)
    for stem, target in names.items():
        w = state[target + ".weight"]
        a, b = torch.randn(4, *w.shape[1:], generator=g) * 0.3, torch.randn(w.shape[0], 4, *[1] * (w.ndim - 2), generator=g) * 0.3
        if w.ndim == 4:
            a, b = a * 0.5, b * 0.5
        kohya = stem.startswith("lora_unet_")
        out[stem + (".lora_down.weight" if kohya else ".lora_A.weight")], out[stem + (".lora_up.weight" if kohya else ".lora_B.weight")] = a, b
        if kohya:
            out[stem + ".alpha"] = torch.tensor(2.0)
        merged[target + ".weight"] = w + 0.7 * (0.5 if kohya else 1.0) * (b.flatten(1) @ a.flatten(1)).reshape(w.shape)
    return {k: v.contiguous() for k, v in out.items()}, merged


@torch.no_grad()
def main():
    shutil.rmtree(OUT, ignore_errors=True)
    tok1, vocab = tokenizer("tokenizer", "<|endoftext|>")
    tok2, _ = tokenizer("tokenizer_2", "!")
    clip = dict(vocab_size=vocab, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=2, max_position_embeddings=LEN, eos_token_id=2, bos_token_id=0)
    te1 = randomize(CLIPTextModel(CLIPTextConfig(**clip, hidden_act="quick_gelu")), 1)
    te2 = randomize(CLIPTextModelWithProjection(CLIPTextConfig(**clip, hidden_act="gelu", projection_dim=32)), 2)
    channels, layers, depth = (8, 16), 2, (1, 2)
    unet = randomize(UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, block_out_channels=channels, layers_per_block=layers,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        transformer_layers_per_block=depth, attention_head_dim=(1, 1), cross_attention_dim=64, use_linear_projection=True,
        addition_embed_type="text_time", addition_time_embed_dim=256, projection_class_embeddings_input_dim=32 + 6 * 256, norm_num_groups=4), 3)
    vae = randomize(AutoencoderKL(
        in_channels=3, out_channels=3, latent_channels=4, block_out_channels=channels, layers_per_block=1, norm_num_groups=4,
        down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2, scaling_factor=0.13025), 4)
    base = dict(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", steps_offset=1)
    pipe = StableDiffusionXLPipeline(vae, te1, te2, tok1, tok2, unet, EulerDiscreteScheduler(**base, timestep_spacing="leading"))
    pipe.set_progress_bar_config(disable=True)
    pipe.save_pretrained(OUT, variant=None)
    for name in ("tokenizer", "tokenizer_2"):  # as the published models: without the fast tokenizer
        tokenizer_dir = OUT / name
        shutil.rmtree(tokenizer_dir)
        tokenizer(name, "!" if name.endswith("2") else "<|endoftext|>")
    half = lambda d: {k: v.half().contiguous() if v.is_floating_point() else v for k, v in d.items()}
    for part, module in (("unet", unet), ("vae", vae), ("text_encoder", te1), ("text_encoder_2", te2)):
        for f in (OUT / part).glob("*.safetensors"):
            f.unlink()
        state = module.state_dict()
        state = with_prefix(state) if part.startswith("text") else state
        save_file(half(state), OUT / part / ("model.fp16.safetensors" if part.startswith("text") else "diffusion_pytorch_model.fp16.safetensors"))

    checkpoint = original_unet(unet.state_dict(), 2, layers, [d and t for d, t in zip(depth, (0, 1))]) | original_vae(vae.state_dict(), 2) | original_openclip(with_prefix(te2.state_dict()))
    checkpoint |= {"conditioner.embedders.0.transformer." + k: v for k, v in with_prefix(te1.state_dict()).items()}
    save_file(half(checkpoint), OUT / "checkpoint.safetensors")

    size = 16
    start = torch.randn(1, 4, size // 2, size // 2, generator=torch.Generator().manual_seed(5))
    refs = {"start": start}
    embeds, _, pooled, _ = pipe.encode_prompt(PROMPT, do_classifier_free_guidance=False)
    refs |= {"embeds": embeds, "pooled": pooled}
    ids = torch.tensor([[size, size, 0, 0, size, size]], dtype=torch.float32)
    refs["unet_out"] = unet(start, 501.0, encoder_hidden_states=embeds, added_cond_kwargs={"text_embeds": pooled, "time_ids": ids}).sample

    # (`output_type="pt"` clamps, the engine compares before that: decode by hand)
    def run(steps=4, prompt=PROMPT, **k):
        z = pipe(prompt=prompt, height=size, width=size, num_inference_steps=steps, latents=start.clone(), output_type="latent", **k).images
        return vae.decode(z / vae.config.scaling_factor).sample
    refs["empty_negative"] = run(guidance_scale=5.0)
    refs["negative"] = run(guidance_scale=5.0, negative_prompt=NEGATIVE)
    refs["no_guidance"] = run(guidance_scale=1.0)
    refs["long_prompt"] = run(guidance_scale=1.0, prompt="red cat " * 20)

    schedules = {}
    for name, cls, extra in (
        ("euler", EulerDiscreteScheduler, dict(timestep_spacing="leading")),
        ("euler_linspace", EulerDiscreteScheduler, dict(timestep_spacing="linspace")),
        ("euler_karras", EulerDiscreteScheduler, dict(timestep_spacing="leading", use_karras_sigmas=True)),
        ("euler_trailing", EulerDiscreteScheduler, dict(timestep_spacing="trailing")),
        ("euler_v_zsnr", EulerDiscreteScheduler, dict(timestep_spacing="trailing", prediction_type="v_prediction", rescale_betas_zero_snr=True)),
        ("ddim", DDIMScheduler, dict(clip_sample=False, set_alpha_to_one=False)),
        ("ddim_v_zsnr", DDIMScheduler, dict(clip_sample=False, set_alpha_to_one=False, timestep_spacing="trailing", prediction_type="v_prediction", rescale_betas_zero_snr=True)),
    ):
        s = cls(**base, **extra)
        schedules[name] = {"config": dict(s.config) | {"_class_name": cls.__name__}, "steps": 7}
        s.set_timesteps(7)
        x = start * s.init_noise_sigma
        for t in s.timesteps:
            x = s.step(torch.sin(s.scale_model_input(x, t) + t / 1000), t, x).prev_sample
        refs["schedule." + name] = x

    adapter, merged = lora(unet.state_dict(), 9)
    save_file(adapter, OUT / "lora_kohya.safetensors")
    unet.load_state_dict(merged)
    refs["lora"] = run(guidance_scale=1.0)
    long = tok1("red cat " * 20, padding="max_length", max_length=LEN, truncation=True).input_ids
    (OUT / "meta.json").write_text(json.dumps({"prompt": PROMPT, "negative": NEGATIVE, "size": size, "steps": 4, "lora_strength": 0.7, "long_ids": long,
        "ids": [t(PROMPT, padding="max_length", max_length=LEN, truncation=True).input_ids for t in (tok1, tok2)], "schedules": schedules}, default=str))
    save_file({k: v.contiguous().float() for k, v in refs.items()}, OUT / "refs.safetensors")
    print({k: tuple(v.shape) for k, v in refs.items()})


main()
