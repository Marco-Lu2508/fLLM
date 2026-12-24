#!/usr/bin/env python3
"""Reference pictures of the First Block Cache of diffusers for the tiny image fixtures.

Runs the committed fixtures (they are not changed) through the diffusers pipelines with `FirstBlockCacheConfig` and writes
`refs/step_cache.safetensors` and `refs/step_cache.json` (threshold, steps, passes answered from the cache). The threshold lies in the
middle of the widest gap between the distances of a run, so that some steps are computed, some are reused and rounding decides none.

Usage:
    python3 scripts/generate_step_cache_refs.py [--testdata rust/engine/testdata]
"""

from __future__ import annotations

import argparse
import json
import pathlib

import torch
from diffusers import FluxPipeline, ZImagePipeline
from diffusers.hooks import FirstBlockCacheConfig, apply_first_block_cache
from diffusers.hooks._helpers import TransformerBlockMetadata, TransformerBlockRegistry
from diffusers.hooks.first_block_cache import FBCHeadBlockHook
from diffusers.hooks.hooks import CacheContext, _set_cache_context
from safetensors.torch import load_file, save_file
from transformers import PreTrainedTokenizerFast

STEPS = 12


class NamedInput(torch.nn.Module):
    """Z-Image calls the input of a block `x`; the cache hooks of diffusers look for `hidden_states`."""

    def __init__(self, block: torch.nn.Module) -> None:
        super().__init__()
        self.block = block

    def forward(self, hidden_states, *args, **kwargs):
        return self.block(hidden_states, *args, **kwargs)


TransformerBlockRegistry.register(
    model_class=NamedInput,
    metadata=TransformerBlockMetadata(return_hidden_states_index=0, return_encoder_hidden_states_index=None),
)


def tokenizer_options(path: pathlib.Path) -> dict:
    config = json.loads((path / "tokenizer_config.json").read_text())
    template = path / "chat_template.jinja"
    if template.exists():
        config["chat_template"] = template.read_text()
    names = ("bos_token", "eos_token", "pad_token", "unk_token", "model_max_length", "chat_template", "padding_side")
    return {k: v for k, v in config.items() if k in names}


def run(cls, path: pathlib.Path, meta: dict, latents: torch.Tensor, threshold: float, steps: int = STEPS) -> tuple[torch.Tensor, list[float], int]:
    """One picture of a freshly loaded pipeline, its hooks keep a state. Returns the pixels in [-1, 1], the distances the cache saw and the number of reused passes."""
    # the generic class: the ones of the models replace the pre-tokenizer of the fixture and lose its blanks
    names = ("tokenizer", "tokenizer_2") if cls is FluxPipeline else ("tokenizer",)
    tokenizers = {n: PreTrainedTokenizerFast(tokenizer_file=str(path / n / "tokenizer.json"), **tokenizer_options(path / n)) for n in names}
    pipe = cls.from_pretrained(path, torch_dtype=torch.float32, **tokenizers)
    pipe.set_progress_bar_config(disable=True)
    if cls is ZImagePipeline:
        pipe.transformer.layers = torch.nn.ModuleList(NamedInput(b) for b in pipe.transformer.layers)
    distances: list[float] = []
    reused = 0

    def decide(self, residual):
        nonlocal reused
        state = self.state_manager.get_state()
        if state.head_block_residual is None:
            return True
        previous = state.head_block_residual
        distance = ((residual - previous).abs().mean() / previous.abs().mean()).item()
        distances.append(distance)
        compute = distance > self.threshold
        reused += not compute
        return compute

    original = FBCHeadBlockHook._should_compute_remaining_blocks
    FBCHeadBlockHook._should_compute_remaining_blocks = decide
    apply_first_block_cache(pipe.transformer, FirstBlockCacheConfig(threshold=threshold))
    if cls is ZImagePipeline:  # (has no cache context of its own, unlike FLUX)
        _set_cache_context(pipe.transformer, CacheContext("cond"))
    try:
        image = pipe(
            prompt=meta["prompt"],
            height=meta["height"],
            width=meta["width"],
            num_inference_steps=steps,
            guidance_scale=meta.get("guidance_scale", 0.0),
            latents=latents.clone(),
            max_sequence_length=meta["max_sequence_length"],
            output_type="np",
        ).images[0]
    finally:
        FBCHeadBlockHook._should_compute_remaining_blocks = original
    return torch.from_numpy(image).permute(2, 0, 1).contiguous() * 2.0 - 1.0, distances, reused


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--testdata", type=pathlib.Path, default=pathlib.Path("rust/engine/testdata"))
    root = parser.parse_args().testdata
    for name, cls in (("z_image_tiny", ZImagePipeline), ("flux_tiny_dev", FluxPipeline), ("flux_tiny_schnell", FluxPipeline)):
        refs = root / name / "refs"
        meta = json.loads((refs / "meta.json").read_text())
        known = load_file(refs / "pipeline.safetensors")
        latents = known["initial_latents"].unsqueeze(0)
        if cls is FluxPipeline:
            _, c, h, w = latents.shape
            latents = FluxPipeline._pack_latents(latents, 1, c, h, w)
        with torch.no_grad():
            same, _, _ = run(cls, root / name, meta, latents, 1e-9, meta["steps"])
            assert (same - known["pixels_prompt1"]).abs().max() < 1e-4, f"{name}: this environment does not reproduce the fixture"
            full, distances, _ = run(cls, root / name, meta, latents, 1e-9)
            ordered = sorted(distances)
            low, high = max(zip(ordered, ordered[1:]), key=lambda p: p[1] / p[0])
            threshold = round((low * high) ** 0.5, 6)
            pixels, seen, reused = run(cls, root / name, meta, latents, threshold)
        margin = min(abs(d - threshold) / threshold for d in seen)
        assert 0 < reused < STEPS - 1, (name, reused, distances)
        assert margin > 0.01, (name, margin)
        save_file({"pixels": pixels.to(torch.float32), "pixels_full": full.to(torch.float32)}, str(refs / "step_cache.safetensors"))
        (refs / "step_cache.json").write_text(json.dumps({"steps": STEPS, "threshold": threshold, "reused": reused}, indent=2) + "\n")
        print(f"{name}: threshold {threshold}, reused {reused} of {STEPS}, margin {margin:.3f}, change {(pixels - full).abs().max():.4f}")


if __name__ == "__main__":
    main()
