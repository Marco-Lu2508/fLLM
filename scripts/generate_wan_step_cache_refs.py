#!/usr/bin/env python3
"""Generate First Block Cache reference outputs for the tiny Wan2.1 fixture using real diffusers."""
import json
import pathlib
import torch
from diffusers import UniPCMultistepScheduler, WanTransformer3DModel
from diffusers.hooks import FirstBlockCacheConfig, apply_first_block_cache
from diffusers.hooks.first_block_cache import FBCHeadBlockHook
from diffusers.hooks.hooks import CacheContext, _set_cache_context
from safetensors.torch import load_file, save_file
from transformers import UMT5Config, UMT5EncoderModel

ROOT = pathlib.Path(__file__).resolve().parent.parent / "rust" / "engine" / "testdata" / "wan21_tiny"
STEPS = 8
GUIDANCE = 3.5

# Load UMT5EncoderModel from config + safetensors without requiring accelerate.
te_cfg = UMT5Config.from_json_file(ROOT / "text_encoder" / "config.json")
te = UMT5EncoderModel(te_cfg).to(torch.float32).eval()
te_sd = load_file(str(ROOT / "text_encoder" / "model.safetensors"))
if "shared.weight" in te_sd and "encoder.embed_tokens.weight" not in te_sd:
    te_sd["encoder.embed_tokens.weight"] = te_sd["shared.weight"]
te.load_state_dict(te_sd, strict=True)

tr_cfg = json.loads((ROOT / "transformer" / "config.json").read_text())
tr_cfg.pop("_class_name", None)
tr_cfg.pop("_diffusers_version", None)
tr_sd = load_file(str(ROOT / "transformer" / "diffusion_pytorch_model.safetensors"))
sch_cfg = json.loads((ROOT / "scheduler" / "scheduler_config.json").read_text())
sch_cfg.pop("_class_name", None)
sch_cfg.pop("_diffusers_version", None)
refs = load_file(str(ROOT / "reference" / "reference.safetensors"))
meta = json.loads((ROOT / "reference" / "meta.json").read_text())

init_lat = refs["full_latents_init"].clone()
pos_ids = refs["full_pos_ids"].to(torch.long)
neg_ids = refs["full_neg_ids"].to(torch.long)
pad_id = te_cfg.pad_token_id

with torch.no_grad():
    pos_len = int((pos_ids[0] != pad_id).sum().item())
    neg_len = int((neg_ids[0] != pad_id).sum().item())
    pos_emb = torch.zeros(1, pos_ids.shape[1], te_cfg.d_model, dtype=torch.float32)
    pos_emb[:, :pos_len] = te(input_ids=pos_ids[:, :pos_len]).last_hidden_state
    neg_emb = torch.zeros(1, neg_ids.shape[1], te_cfg.d_model, dtype=torch.float32)
    neg_emb[:, :neg_len] = te(input_ids=neg_ids[:, :neg_len]).last_hidden_state


def run_once(threshold: float, steps: int = STEPS):
    # Instantiate fresh transformer weights/hooks so each run starts with clean cache state.
    t = WanTransformer3DModel(**tr_cfg).to(torch.float32).eval()
    t.load_state_dict(tr_sd, strict=True)
    sch = UniPCMultistepScheduler(**sch_cfg)
    sch.set_timesteps(steps)
    distances = []
    reused = 0

    def decide(self, residual):
        nonlocal reused
        state = self.state_manager.get_state()
        if state.head_block_residual is None:
            return True
        prev = state.head_block_residual
        dist = ((residual - prev).abs().mean() / prev.abs().mean()).item()
        distances.append(dist)
        compute = dist > self.threshold
        reused += int(not compute)
        return compute

    orig = FBCHeadBlockHook._should_compute_remaining_blocks
    FBCHeadBlockHook._should_compute_remaining_blocks = decide
    apply_first_block_cache(t, FirstBlockCacheConfig(threshold=threshold))
    lat = init_lat.clone()
    try:
        with torch.no_grad():
            for ts in sch.timesteps:
                t_tensor = ts.expand(1)
                _set_cache_context(t, CacheContext("cond"))
                noise_pos = t(hidden_states=lat, timestep=t_tensor, encoder_hidden_states=pos_emb).sample
                _set_cache_context(t, CacheContext("uncond"))
                noise_neg = t(hidden_states=lat, timestep=t_tensor, encoder_hidden_states=neg_emb).sample
                noise_pred = noise_neg + GUIDANCE * (noise_pos - noise_neg)
                lat = sch.step(noise_pred, ts, lat, return_dict=False)[0]
    finally:
        FBCHeadBlockHook._should_compute_remaining_blocks = orig
    return lat.contiguous(), distances, reused


# Verify environment reproduces the committed full_latents_final fixture first.
check_lat, _, _ = run_once(1e-9, steps=meta["steps"])
assert (check_lat - refs["full_latents_final"]).abs().max().item() < 1e-4, "does not reproduce wan21_tiny fixture"

full_lat, distances, _ = run_once(1e-9)
ordered = sorted(distances)
low, high = max(zip(ordered, ordered[1:]), key=lambda p: p[1] / p[0])
threshold = round((low * high) ** 0.5, 6)
cached_lat, seen, reused = run_once(threshold)
margin = min(abs(d - threshold) / threshold for d in seen)
assert 0 < reused < len(seen), (reused, len(seen), distances)
assert margin > 0.01, margin

save_file(
    {"latents_full": full_lat, "latents_cached": cached_lat},
    str(ROOT / "reference" / "step_cache.safetensors"),
)
(ROOT / "reference" / "step_cache.json").write_text(
    json.dumps({"steps": STEPS, "guidance": GUIDANCE, "threshold": threshold, "reused": reused}, indent=2) + "\n"
)
print(
    f"wan21_tiny step_cache: threshold={threshold}, reused={reused} of {len(seen)} passes, "
    f"margin={margin:.3f}, max_diff={(cached_lat - full_lat).abs().max().item():.4e}"
)
