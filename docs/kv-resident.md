# KV cache in host RAM with a VRAM window (`--kv-resident`, default off)

The complete KV copy lives in host RAM; the card holds only a window of
blocks (`--kv-resident N` resident tokens per KV layer). The freed device
memory goes to weights. Writes always reach the host copy (encoded once on
the device, collected with one download per step) and reach the card only
when the block is resident, so draft rollback, prefix-cache hits and
cancelled requests need no invalidation.

```
fllm-rs serve --model M.gguf --device cuda --kv-resident 32768
fllm-rs serve --model M.gguf --device cuda --kv-resident off     # whole KV in VRAM (default)
fllm-rs serve --model M.gguf --device cuda --kv-resident auto    # stays off today (see below)
```

Resident mode disables CUDA graphs and the fused QKV, fused QK-norm+rope
and fused rope+cache-write kernels (the write must go through the host
copy). Explicit requests below the provable per-call minimum, requests the
host RAM cannot hold, and non-qualifying models are errors naming the
reason. `auto` stays off for now: one family on one card is measured, and
there the window pays only when the weights do not fit beside the KV cache.

## Measured

Mistral-7B-Instruct-v0.1 in Q8_0 (7.7 GB), KV cache in FP16, context 32768,
Tesla T4, 4 threads, medians of two runs (`scripts/colab/kv_resident_job.py`).
The small budget is `--gpu-memory-utilization 0.621`, 10 GB.

| Memory | KV cache | tok/s after 325 / 10,334 / 29,404 prompt tokens | First token after 10,334 / 29,404 | Graphics memory |
|---|---|---|---|---|
| whole card | complete | 32.2 / 29.2 / 29.3 | 25.6 s / 55.2 s | 12,749 MiB |
| whole card | window 4160 | 31.1 / 28.8 / 28.9 | 29.0 s / 57.7 s | 10,851 MiB |
| 10 GB | complete, feed-forward of 32 layers on the CPU | 5.5 / 5.6 / 5.5 | 31.2 s / 64.0 s | 7,717 MiB |
| 10 GB | window 4160, feed-forward of 13 layers on the CPU | 10.7 / 10.3 / 10.4 | 29.4 s / 60.2 s | 8,837 MiB |
| 10 GB | window 8192 | 9.5 / 9.0 / 9.0 | 36.8 s / 77.8 s | 8,803 MiB |

A window larger than the sliding window of the model does not help: it takes
memory from the weights.

Backends: CUDA. The others refuse the option, because no run with a window has
checked their attention kernels.

## Which models qualify

Every KV layer must be sliding-window or chunked (only the last
window/chunk is read per row). Refused with the reason: dense layers,
mixed sliding+dense models (the dense layers would keep the full pool on
the device; the backends address KV regions with one slot count per pool,
so a per-layer pool cannot run yet), shared-KV layers, MLA-latent mode,
per-sequence-state models (MiniMax-M3, DeepSeek-V4, Inkling),
`FLLM_DSA=dense`, parallel placements, and KV formats whose blocks are
not whole words.

The sparse-indexer families (Qwen3.8-Flash-Next token indexer,
DeepSeek/GLM lightning indexer) are also refused: their resident paths
exist but no decoder run has exercised them (the CPU stand-in has no
Qwen4 stream kernels, and there is no MLA-sparse tiny fixture). They
rejoin when the card job runs them.

Published all-sliding models are rare: checking the `config.json` of the
common sliding-window families (Gemma-3 1B/4B/12B/27B, Gemma-2, Mistral
v0.3, OLMo-2, Phi-3/4, Qwen2.5, Llama-3.x), nearly all are mixed
(Gemma-3: `sliding_window_pattern=6`, five sliding layers per full layer)
or not sliding at all. All-sliding examples that qualify today:
Mistral-7B-Instruct-v0.1 (window 4096, all 32 layers) and Exaone models
with a global sliding window. For the mixed case the arithmetic is
favourable but unbuilt: Gemma-3-27B at 32K tokens with q8_0 KV would free
about 6.8 GB by windowing its 52 sliding layers (10 full layers keep
11.8 GB); Llama-4-Scout-shaped (36 chunked layers of 48) frees about
1.8 GB at 32K. Calculated, not measured.

## Transfers and synchronisations

Per forward call: one download of the whole call's encoded writes
(asynchronous on CUDA where the backend supports it, one synchronising
transfer otherwise), plus at most one extra synchronising collect per
claim that evicts a block written in the same call. Per row group with
misses: one host-to-device upload of all miss pieces. Rows whose union
does not fit the window run as groups one after another, so the minimum
window is one row's read set plus its written blocks, independent of the
batch size. Staging, remap, stamp and write-back buffers are sized at
setup and reused; steady-state decode allocates no resident scratch
(proved by test). The device pool holds the window plus one scratch
block per layer for the write-back encoder.

Counters (`/metrics` and the decoder stats): hits, misses, bytes copied,
evictions, downloads, uploads, resolve calls, row-group splits.

## Correctness

Results are bit-identical to the complete-KV device run at every window
size on the CPU stand-in (same kernels, same encoded bytes: the host copy
receives the device-encoded bytes, never a second encoding). The `kvenc`
selftest group checks device-versus-CPU encoder bytes exactly, per KV
format, on random and extreme values (`fllm-rs selftest-gpu --device cuda
--only kvenc`); it passes on a T4. On the card a greedy answer can still
change at a near tie, as it does when layers move to the CPU: with a Q5_0
cache five of six answers of the T4 run were equal to those of the complete
cache, and the sixth left at two words whose log probabilities differed by
0.06.
Prefix cache and the KV disk tier import/export through the host copy.
