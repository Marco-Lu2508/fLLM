#!/usr/bin/env python3
"""Generate tiny Wan2.1 LoRA fixtures (diffusers & ComfyUI layouts) and exact merged-FP32 reference."""
import json
import pathlib
import torch
from diffusers import WanTransformer3DModel
from safetensors.torch import load_file, save_file

ROOT = pathlib.Path(__file__).resolve().parent.parent / "rust" / "engine" / "testdata" / "wan21_tiny"
OUT = ROOT / "reference"
torch.manual_seed(2026)

tr_cfg = json.loads((ROOT / "transformer" / "config.json").read_text())
tr_cfg.pop("_class_name", None)
tr_cfg.pop("_diffusers_version", None)
tr_sd = load_file(str(ROOT / "transformer" / "diffusion_pytorch_model.safetensors"))
refs = load_file(str(ROOT / "reference" / "reference.safetensors"))

lat = refs["tr_latents"].clone()
enc = refs["tr_enc_hidden"].clone()
ts = refs["tr_timestep"].to(torch.long)

RANK = 4
ALPHA = 8.0
STRENGTH = 0.75
SCALE = STRENGTH * (ALPHA / RANK)

# Map diffusers linear weight key -> ComfyUI LoRA stem.
TARGETS = [
    ("blocks.0.attn1.to_q", "blocks.0.self_attn.q"),
    ("blocks.0.attn1.to_k", "blocks.0.self_attn.k"),
    ("blocks.0.attn1.to_v", "blocks.0.self_attn.v"),
    ("blocks.0.attn1.to_out.0", "blocks.0.self_attn.o"),
    ("blocks.0.attn2.to_q", "blocks.0.cross_attn.q"),
    ("blocks.0.attn2.to_k", "blocks.0.cross_attn.k"),
    ("blocks.0.attn2.to_v", "blocks.0.cross_attn.v"),
    ("blocks.0.attn2.to_out.0", "blocks.0.cross_attn.o"),
    ("blocks.0.ffn.net.0.proj", "blocks.0.ffn.0"),
    ("blocks.0.ffn.net.2", "blocks.0.ffn.2"),
    ("blocks.1.attn1.to_q", "blocks.1.self_attn.q"),
    ("blocks.1.ffn.net.2", "blocks.1.ffn.2"),
    ("proj_out", "head.head"),
]

diffusers_sd = {}
comfy_sd = {}
merged_sd = {k: v.clone() for k, v in tr_sd.items()}

for diff_stem, comfy_stem in TARGETS:
    w_key = f"{diff_stem}.weight"
    w = tr_sd[w_key]
    out_f, in_f = w.shape
    lora_a = torch.randn(RANK, in_f, dtype=torch.float32) * 0.1
    lora_b = torch.randn(out_f, RANK, dtype=torch.float32) * 0.1
    alpha_t = torch.tensor(ALPHA, dtype=torch.float32)

    diffusers_sd[f"transformer.{diff_stem}.lora_A.weight"] = lora_a
    diffusers_sd[f"transformer.{diff_stem}.lora_B.weight"] = lora_b
    diffusers_sd[f"transformer.{diff_stem}.alpha"] = alpha_t

    comfy_sd[f"diffusion_model.{comfy_stem}.lora_down.weight"] = lora_a
    comfy_sd[f"diffusion_model.{comfy_stem}.lora_up.weight"] = lora_b
    comfy_sd[f"diffusion_model.{comfy_stem}.alpha"] = alpha_t

    merged_sd[w_key] = w + SCALE * (lora_b @ lora_a)

# Add a text-encoder LoRA entry in the ComfyUI file to verify skipped reporting.
comfy_sd["lora_te1_dummy.lora_down.weight"] = torch.zeros(RANK, 8, dtype=torch.float32)
comfy_sd["lora_te1_dummy.lora_up.weight"] = torch.zeros(8, RANK, dtype=torch.float32)

with torch.no_grad():
    m_base = WanTransformer3DModel(**tr_cfg).to(torch.float32).eval()
    m_base.load_state_dict(tr_sd, strict=True)
    out_base = m_base(hidden_states=lat, timestep=ts, encoder_hidden_states=enc, return_dict=False)[0]

    m_merged = WanTransformer3DModel(**tr_cfg).to(torch.float32).eval()
    m_merged.load_state_dict(merged_sd, strict=True)
    out_merged = m_merged(hidden_states=lat, timestep=ts, encoder_hidden_states=enc, return_dict=False)[0]

save_file(diffusers_sd, str(OUT / "lora_diffusers.safetensors"))
save_file(comfy_sd, str(OUT / "lora_comfy.safetensors"))
save_file({"out_base": out_base.contiguous(), "out_merged": out_merged.contiguous()}, str(OUT / "lora_ref.safetensors"))
(OUT / "lora_meta.json").write_text(
    json.dumps({"rank": RANK, "alpha": ALPHA, "strength": STRENGTH, "targets": len(TARGETS)}, indent=2) + "\n"
)
print(
    f"wan21_tiny lora: targets={len(TARGETS)}, rank={RANK}, alpha={ALPHA}, strength={STRENGTH}, "
    f"delta_max={(out_merged - out_base).abs().max().item():.4e}"
)
