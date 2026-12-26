# Server configuration

All `fllm-rs serve` options with their exact flag names and defaults, taken from
`rust/engine/src/bin/serve.rs`. The `serve` keyword itself is optional — `fllm-rs serve
--model x.gguf` and `fllm-rs --model x.gguf` are the same command — and `fllm-rs` with no
arguments prints the usage summary.

```sh
fllm-rs serve --model MODEL.gguf [--device auto|cpu|cuda|hip|metal|vulkan|dx12|sycl|npu|tpu|BACKEND:N] ...
fllm-rs devices            # compiled backends, detected devices, CPU ISA
fllm-rs selftest-cpu       # check every CPU kernel tier against scalar references (docs/cpu-kernels.md)
fllm-rs --help             # usage summary
```

## Core options

| Flag | Value | Default | Meaning |
| --- | --- | --- | --- |
| `--model` | path or `hf://owner/repo[/file.gguf]` | required | Model to load. A directory is scanned for `*.gguf` (a name containing `q4_k_m` wins, otherwise the first file); a directory without GGUF files is an error that points at `convert` |
| `--host` | string | `127.0.0.1` | Listen address |
| `--port` | integer | `8000` | Listen port |
| `--model-name`, `--served-name` | string | model file stem | Model id reported by `/v1/models`, `/api/tags` and responses |
| `--api-key` | string | value of `FLLM_API_KEY`, if set | Requires `Authorization: Bearer <key>` on all routes except `/health`, `/metrics`, `/api/tags`, `/api/version`, `/get_model_info`, `/get_server_info` |
| `--tool-parser` | `auto` or a parser id | `auto` | How tool calls are read from the reply: `hermes`, `qwen3_coder`, `glm`, `minicpm`, `llama3`, `mistral`, `deepseek`, `deepseek_v32`, `deepseek_v4`, `kimi`, `gpt_oss`, `gemma4`, `functiongemma`, `minimax`, `minimax_m1`, `granite3`, `phi4`, `lfm2`, `k2horizon`, `none`. `auto` picks from the chat template and architecture; see [Tools and reasoning](server-api.md#tools-and-reasoning) |
| `--reasoning-parser` | `auto` or a format id | `auto` | How reasoning is split from the answer: `think`, `ifm`, `mistral`, `seed`, `minimax_m3`, `gemma4`, `gpt_oss`, `none`. `auto` picks from the chat template, default `think` |
| `--no-jump-forward` | flag | off | Decode grammar-constrained requests token by token. By default the tokens a grammar forces (fixed JSON keys, literals) are appended in one forward pass, see [Jump-forward decoding](server-api.md#jump-forward-decoding). `FLLM_JUMP_FORWARD=off` does the same |
| `--no-repack` | flag | off | CPU only: prompts use the streaming kernels instead of the prompt-time repacking (Q4_0/Q5_0 into Q8_0 tiles, K formats on decoded panels). Nothing is stored either way; the switch exists for A/B measurements. `FLLM_NO_REPACK=1` does the same |
| `--ctx`, `--ctx-size`, `--max-model-len` | integer | `4096` | Context window; `prompt + max_tokens` must fit into it |
| `--max-seqs` | integer | `16` | Sequences scheduled concurrently |
| `--max-batched-tokens` | integer | `512` | Token budget per model call (also the prefill chunk size) |
| `--threads` | `auto` or integer | `auto` | CPU worker threads. `auto` starts from the processor's own default (one thread per physical core; on a hybrid processor all fast cores plus three quarters of the efficiency cores, never the low-power ones) and, when the model runs on the CPU, measures thread counts from half of it to a quarter above it on the real weights in under two seconds; the answer is cached per CPU, allowed processors, quota, weight type and matrix shape (`FLLM_NO_AUTOTUNE=1` skips it; `FLLM_NO_PIN=1` turns pinning off). The automatic choice never pins workers; only `--pool-cores` pins. A number is used as given. Details in [cpu-placement.md](cpu-placement.md) and [cpu-kernels.md](cpu-kernels.md#thread-count) |
| `--device` | string (lowercased) | `auto` | `auto` takes the best GPU of the build in the order CUDA > ROCm > Metal > Vulkan > DX12 > SYCL (`FLLM_AUTO_ORDER` changes the order) and falls back to the CPU when there is none; `cpu` forces the CPU. `cuda`, `hip` (ROCm), `metal`, `vulkan`, `dx12`, `sycl`, `npu`, `tpu` select that backend when it was compiled in; `BACKEND:N` picks device N of a backend (`vulkan:1` is the second Vulkan device; `fllm-rs devices` prints the value to use); `gpu`/`wgpu` mean any wgpu adapter and need the `rust-gpu` feature. An explicit GPU request fails if the backend is unavailable or only a software adapter exists. See [device-selection.md](device-selection.md) |
| `-C`, `--pin-cores`, `--p-cores`, `--pin-mask` | string | none | pin the process to some CPUs. Linux: `8` (first 8 cores), `0,2,3` (core list) or `0xFF5` (hex mask). Windows: a number of logical processors, taken fast cores first. Switches `--threads auto` off its measurement |
| `--pool-cores` | core list (`0-7,16-23`, also `2-14:2`) | none | Fix one CPU worker per listed core, in order. A core that does not exist or that this process may not run on is an error. Wins over `--threads auto` and its measurement. See [cpu-placement.md](cpu-placement.md) |
| `--aux-cpus` | core list | none | Keep every thread that is not a CPU worker (HTTP, sampler, file reading) on these processors. A core also in `--pool-cores` is an error. See [cpu-placement.md](cpu-placement.md) |

`--revision REV`, `--local-files-only` and `--offline` apply to `hf://` model references:
`REV` selects a Hub revision (default `main`), the boolean flags restrict resolution to the
local Hub cache.

## Cache and speculation

| Flag | Value | Default | Meaning |
| --- | --- | --- | --- |
| `--kv-resident` | `off`, `auto`, tokens | `off` | keep the complete KV cache in host memory and only this many tokens per layer on the card; for models whose layers all use a sliding window or chunks, see [kv-resident.md](kv-resident.md). `auto` stays off for now |
| `--kv-cache-type`, `--kv-cache-dtype` | string (lowercased) | `f16` | KV cache format of keys and values: `f16` (`auto`), `bf16`, `fp8_e4m3` (`fp8`), `fp8_e5m2`, `int8`, `q8_0`, `q5_0`, `q5_1`, `q4_0`, `q4_1`, `iq4_nl`, `nvfp4` (experimental), `f32`; see [KV cache formats](gpu-backends.md#kv-cache-formats) |
| `--cache-type-k`, `--cache-type-v` | string (lowercased) | the common type | Format of the keys / of the values alone, like llama.cpp (`-ctk`, `-ctv`); overrides `--kv-cache-type` for that half |
| `--speculative-lookup`, `--speculative`, `-sp` | integer | `0` | Prompt-lookup speculative decoding; `0` disables it |
| `--speculative-window`, `-sw` | integer | `32` | Lookahead window used with `--speculative-lookup` |
| `--draft-model`, `--model-draft` | path | none | Second GGUF used as draft model; token ids and BOS/EOS metadata must match the target |
| `--draft-tokens` | integer | `5` | Candidate tokens verified per step against the draft model |

Speculative decoding and LoRA apply to decoder models only; passing them with a BERT encoder
is rejected.

## Adapters and encoder/vision modes

| Flag | Value | Default | Meaning |
| --- | --- | --- | --- |
| `--lora` | path | none (repeatable) | Merge a PEFT directory or `.safetensors` adapter at load time with scale `1.0` |
| `--lora-scaled` | path + scale | none (repeatable) | Same, with an explicit scale: `--lora-scaled adapter.safetensors 0.5` |
| `--embeddings` | flag | off | Accepted for BERT models (the encoder server is selected by `general.architecture == bert`); rejected for decoder models |
| `--pooling` | `cls` \| `mean` \| `last` | GGUF `bert.pooling_type` | Pooling for the BERT encoder; rejected for decoder models |
| `--mmproj` | path | none | Vision projector for image chat; hidden size and `<image>` template markers must match the decoder |

## Default sampling values

These flags set server-wide defaults used when a request omits the corresponding field; a
request value always wins. `--min-p` and friends are stored as the sampling defaults for all
requests (see [server-api.md](server-api.md) for the accepted ranges).

| Flag | Value | Default |
| --- | --- | --- |
| `--temp`, `--temperature` | number | unset → `0.0` when a request does not send `temperature` |
| `--top-p` | number | unset → `1.0` |
| `--top-k` | integer | unset → `0` (disabled) |
| `--min-p` | number | `0.0` |
| `--typical-p` | number | `1.0` |
| `--presence-penalty` | number | `0.0` |
| `--frequency-penalty` | number | `0.0` |
| `--repeat-penalty` | number | `1.0` |
| `--repeat-last-n` | integer | `-1` |
| `--dry-multiplier` | number | `0.0` |
| `--dry-base` | number | `1.75` |
| `--dry-allowed-length` | integer | `2` |
| `--dry-penalty-last-n` | integer | `-1` |
| `--mirostat` | `0` \| `1` \| `2` | `0` |
| `--mirostat-tau` | number | `5.0` |
| `--mirostat-eta` | number | `0.1` |
| `--seed` | integer | unset (no fixed seed) |

Values are parsed as JSON numbers, so `--seed 42`, `--mirostat 2` and `--dry-multiplier 0.5`
are valid; anything else exits with `invalid number for <flag>`.

## Compatibility flags (accepted, no effect)

| Flag | Behaviour |
| --- | --- |
| `--engine auto\|rust` | Only `auto` and `rust` are accepted; the Rust engine is the only one |
| `--compute rust\|auto` | Accepted and ignored. `--compute native` was removed and exits with an error |

## Environment variables

| Variable | Read by | Effect |
| --- | --- | --- |
| `FLLM_EXPERT_CACHE_MB` | model load | Host memory for the expert weights of MoE models: `auto` (default), a size in MiB or with `M`/`G`, or `off`; the flag `--expert-cache-mb` overrides it ([moe-streaming.md](moe-streaming.md)) |
| `FLLM_EXPERT_EVICT` | model load | `0` stops the cache from dropping experts to stay within an explicit budget |
| `FLLM_EXPERT_DEMAND`, `FLLM_EXPERT_PREFETCH`, `FLLM_EXPERT_RANDOM_ACCESS` | model load | `1` switches on, each: read-ahead of the chosen experts of a layer; a background thread reading the predicted experts of the next layer; `MADV_RANDOM` on expert ranges (all off by default; the last one halves the speed on NVMe) |
| `FLLM_CPU_OPS` | forward pass on the host | `1` prints one JSON line per pass on stderr with the milliseconds spent in each kind of work (embedding, n-gram layer, hyper-connection mixes, delta layers, attention, router, routed and shared experts, output head); `scripts/bench_cpu_moe.py` reads it |
| `FLLM_MOE_BATCH_MIN` | MoE layers on the host | Smallest number of rows of a pass for which the experts run as one batch over all experts the rows chose (default 2; 16 is the earlier behaviour; a single row always takes the fused decode pass) |
| `FLLM_TABLE_READAHEAD` | model load | `1` keeps the default read-ahead on large memory-mapped lookup tables (token and n-gram embeddings); by default tables of 64 MiB and more get `MADV_RANDOM` |
| `FLLM_TABLE_IO` | model load | `auto` (default), `cached`, `direct`, or `ram`: how lookup-table rows (n-gram table, token embedding with its own head) are read from the SSD; auto chooses by free RAM and a measured probe and logs the reason ([direct-reads.md](direct-reads.md)) |
| `FLLM_EXPERT_IO` | model load | `auto` (default, faults), `faults`, `direct` (cold experts of a layer read together with a deep queue), or `sequential` (`MADV_SEQUENTIAL`); `--expert-io` overrides ([direct-reads.md](direct-reads.md)) |
| `FLLM_EXPERT_WARM_START` | model load | `1` fills the page cache at start in the background, in large sequential pieces, up to the expert budget; `--warm-start` / `--no-warm-start` override ([direct-reads.md](direct-reads.md)) |
| `FLLM_EXPERT_TRACE` | model load | File that receives `tick layer rows experts` for every routing call, to replay cache policies offline |
| `FLLM_API_KEY` | `serve` (and the `chat`/`bench` clients as their default `--api-key`) | Initial value of `--api-key`; the flag overrides it |
| `FLLM_OUTPUT_CACHE` | Server | `exact` keeps answers to deterministic requests; `off`, `0`, `no`, `false` or `none` switch the cache off |
| `FLLM_OUTPUT_CACHE_BYTES` | Server | Byte budget of the output cache, default `268435456` (256 MiB); the least recently used answer goes first |
| `FLLM_OUTPUT_CACHE_TTL` | Server | Lifetime of a cached answer in seconds, default `3600` |
| `FLLM_CACHE_SCOPE` | Server | `global` (default) shares answers between users, `tenant` scopes them per `user` field, `off` disables the cache; `tenant` next to a running prefix cache logs a warning |
| `FLLM_PREFIX_CACHE` | Scheduler | Prefix (KV block) sharing between requests, on by default; `off`, `0`, `no` or `false` switch it off (also the state checkpoints below) |
| `FLLM_STATE_CACHE` | Scheduler | Models with recurrent layers (Qwen3.5 / Qwen3-Next DeltaNet, Mamba, RWKV, the hybrids) keep a copy of their state at the last full block of every prompt and continue from it when a later prompt starts the same way. `auto` (default) or a size (`512M`, `2G`) is on, `off`, `0`, `no`, `false` is off. Settings > Engine writes it |
| `FLLM_STATE_CACHE_BYTES` | Scheduler | The memory for those copies in bytes (default 1 GiB; at least one copy is always kept) |
| `FLLM_STATE_TIER` | Scheduler | Compresses resting recurrent state checkpoints in host RAM via per-channel symmetric INT8 (`128`-channel blocks + `f32` scales, ~3.8x memory savings) while keeping active running sequence states in exact `f32` (StateTier, arXiv:2612.07603). On by default when `FLLM_STATE_CACHE` is active; `0`, `off`, `no` or `false` disable compression |
| `FLLM_SUFFIX_DIR` | Server | Directory that keeps the finished generations of the suffix cache (`--speculative suffix`) across restarts, one file per model named after the model's digest; empty means off. Read at start, written when the worker is idle (at most every five minutes) and when it ends. A file of another model, a truncated or a damaged file is ignored and removed |
| `FLLM_KV_DISK_DIR` | Scheduler | Directory for the KV disk tier; empty means off. Cached preface blocks are written there and read back at the first step, so a restart keeps the prefix cache; while the server runs, a waiting request whose prompt starts with blocks that the prefix cache dropped under memory pressure gets them back from the disk before it is admitted (`reloaded_blocks` in the tier statistics). Blocks of requests with a `cache_salt` are not written |
| `FLLM_KV_RAM_BYTES` | Scheduler | Byte budget of a host-memory tier for KV blocks, default `0` (off). Every block the prefix cache registers is also kept here (the least recently used one goes when the budget is full), and it is read before the disk; a block that had to come from the disk is put back. It works without `FLLM_KV_DISK_DIR`, and a restart empties it. Settings > Engine has it as *Keep the most recent ones in memory* |
| `FLLM_KV_DISK_BYTES` | Scheduler | Byte budget of the disk tier, default `8589934592` (8 GiB); the least recently used block goes first |
| `FLLM_STATE_DISK_BYTES` | Scheduler | Byte budget of the recurrent-state checkpoint files on the KV disk tier, default 2 GiB; the least recently used state file goes first. Only unsalted checkpoints are written |
| `FLLM_PREFIX_SALT` | Scheduler | Seeds every prefix chain, so two deployments can never reuse each other's KV blocks for the same prompt; empty keeps the historical seed `0` |
| `FLLM_PREEMPTION` | Scheduler | `recompute` (default) drops a sequence's KV and rebuilds it later, `swap` keeps it in host memory; `swap` needs a backend that can copy KV |
| `FLLM_OTEL_ENDPOINT` | Server | OTLP/HTTP collector base URL; without it no spans leave the process |
| `FLLM_OTEL_SERVICE` | Server | `service.name` of the exported resource, default `fllm` |
| `FLLM_RUST_PROFILE` | Rust decoder | When set (any value), a traced forward call prints one `{"rust_cpu_profile":{"rows":…,"phases_ms":{…}}}` line (total rows plus per-phase milliseconds) to stderr |
| `FLLM_CUDA_GRAPH` | CUDA decoder | CUDA graphs of decode steps: on by default for eligible models; `0`, `off`, `false` or `no` switch them off, `1`, `on` or `true` ask for them explicitly (an ineligible model still decodes without graphs); any other value is the default. See docs/gpu-backends.md |
| `FLLM_ASYNC_SCHEDULING` | CUDA decoder | Launch the next decode step of a plain decode batch before the host has the previous one (the sampled ids feed it on the device): on by default on CUDA; `0`, `off` or `false` run every step after the host has the one before. See docs/gpu-backends.md |
| `FLLM_FUSE`, `FLLM_FUSE_ADD_NORM`, `FLLM_FUSE_NORM_QUANT`, `FLLM_FUSE_ROPE_KV`, `FLLM_FUSE_GLU_Q8`, `FLLM_FUSE_HEAD_COPY` | CUDA decoder | Fused decode kernels (residual add + norm + activation quantization, rotary + cache write, gated activation + int8 quantization, final-norm copy); all on by default, `0`, `off`, `false` or `no` switch one off; a switch that is not set follows `FLLM_FUSE` (`FLLM_FUSE=0` turns all of them off, and `FLLM_FUSE=0 FLLM_FUSE_ROPE_KV=1` runs one alone). See docs/gpu-backends.md |
| `FLLM_MARLIN_CFG` | CUDA Marlin | `K,N,T` (thread_k, thread_n, threads, e.g. `128,64,128`): every Marlin call tries that thread-block configuration first and uses it where it is valid for the shape; unset, `vllm`, `fllm` or `auto` keep vLLM's choice. A tuning aid for decode (docs/awq-gptq-marlin.md) |
| `FLLM_PREFILL_STEP_CACHE` | CUDA prompt pass | Host work once per forward pass instead of once per layer (block tables, row layout, Marlin launch attributes). Default on; `0`, `off` or `false` switch it off. See docs/performance-notes.md |
| `FLLM_CHUNKED_SCAN` | CUDA, HIP, Vulkan prompt pass | Chunk-parallel scan of long runs of the recurrent layers (RWKV-7/6, Gated DeltaNet, KDA, Mamba-2). Unset or `auto`: per layer shape the first prompt calls time the serial kernels and the scan and the faster one is kept; `1` / `always`: the scan for every run of `FLLM_CHUNKED_SCAN_MIN` rows and more; `0`: the serial kernels. See [gpu-backends.md](gpu-backends.md) section 3a |
| `FLLM_CHUNKED_SCAN_MIN` | CUDA, HIP, Vulkan prompt pass | Rows of a run from which the scan is considered (default 64) |
| `FLLM_CHUNKED_SCAN_LOG` | CUDA, HIP, Vulkan | `1` prints the timings and the decision of `FLLM_CHUNKED_SCAN=auto` for every layer shape |
| `FLLM_CUDA_NO_SKINNY_SPLIT` | CUDA decode projections | Dense 16-bit projections of up to 16 tokens with fewer than 512 row tiles (q, o, k, v of a 7B model) are split along the columns into up to 8 parts of equal size and the parts added by a second kernel in a fixed order; this switches the split off. `FLLM_CUDA_NO_X16_REUSE=1` also stops the conversion of the activations to 16 bits from being shared by the projections of one input (q, k, v; gate, up) |
| `FLLM_ACT_DTYPE` | CUDA activations | `f32`, `f16`, `bf16` or `auto`. Unset: 4-bit Marlin (AWQ / GPTQ) models run FP16 (BF16 for BF16 checkpoints and Gemma) activations with merged q/k/v and gate/up projections, dense BF16 / FP16 checkpoints of Qwen2, Qwen3 and Llama run activations of their weights' type, all other models stay FP32; `f32` keeps the FP32 pipeline everywhere (docs/activation-dtype.md) |
| `FLLM_MERGE_PROJ` | CUDA Marlin projections | `0` keeps q/k/v and gate/up of a narrow-activation model as separate matrices (the default merges them: four Marlin launches a layer instead of seven; the merged GEMM sums in another order, so the last bits can differ) |
| `FLLM_WARMUP` | `fllm-rs serve` on an accelerator | `0` skips the start-up warm-up: synthetic requests that build, before the server answers, the CUDA graph of every decode batch size up to `--max-seqs` (the buckets 1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, ...), the plans and kernels of prompt chunks of 128 to 2048 tokens and of many prompts at once, and the sampler. The prefix cache is cleared and the counters are put back afterwards |
| `FLLM_CUBLASLT_NO_BIAS_EPILOGUE` | CUDA dense projections | The bias of a projection of 9 tokens and more that cuBLASLt computes is added by the epilogue of the product (a 16-byte aligned bias); this switches it off and keeps the separate `add_bias_kernel` launch after it |
| `FLLM_CUDA_NO_ATTN_TC` | CUDA image and encoder attention | Set: the bidirectional attention uses the FP32 kernels instead of the tensor cores (heads of at most 128 values, sm_75 and newer) |
| `FLLM_CUDA_NO_ATTN_PACK` | CUDA image and encoder attention | Set: the tensor-core attention converts keys and values to FP16 for every block of 64 queries instead of once per call. It needs no scratch memory then and is slower for long sequences |
| `FLLM_CUDA_NO_QDEQUANT_LT` | CUDA quantized products | Set: products of 96 rows and more with GGUF weights do not unpack the matrix to FP16 for cuBLASLt; the Q8_0 and Q4_K matrices of image models are then stored for the Marlin kernels |
| `FLLM_CUDA_STAGED_UPLOAD` | CUDA weight uploads | `0`: weights of 4 MB and more are copied from pageable memory instead of through two pinned buffers of 16 MB that all cores fill |
| `FLLM_IMAGE_PROMPT_CACHE_MB` | Image models | Host memory for the text embeddings of the last prompts, per loaded model (default 64, `0`: off). A known prompt skips the text encoder, the picture is the same |
| `FLLM_NO_LINEAR_GROUP` | CUDA decode projections | q, k and v of up to 16 tokens (dense 16-bit weights, no output gate, no shared KV) are one launch of the tensor-core GEMV instead of three; this switches it off. The three use one tile size (the smaller one any of them asks for), so the sums over the columns of k and v run in another order than in separate launches and a greedy text can differ in a token |
| `FLLM_CUDA_NO_SKINNY_WIDE` | CUDA decode projections | The tall projections of up to 16 tokens (gate and up of a 7B model, 8192 rows and more) run four 16-row tiles per warp with 128 threads per block, so each slice of the activations is read once for 64 rows instead of 32; this switches that off and keeps two tiles per warp |
| `FLLM_CUDA_NO_ATTN4TC` | CUDA decode attention | The decode attention of grouped-query models (key width 128, FP16 cache, up to 8 query heads per KV head) runs on the tensor cores (`mma.m16n8k16`, queries and probabilities split in a high and a low FP16 part so that the result is the FP32 one up to rounding); this switches it off and keeps the FP32 kernel. Not used with `FLLM_CUDA_EXACT` or below compute capability 8.0 |
| `FLLM_PREFILL_DEVICE_EMBED` | CUDA prompt pass | A prompt chunk of 32 rows or more takes its embedding rows from the copy of the token embedding on the device (the same copy the asynchronous decode scheduling uses, allocated at the first use) and uploads only the token ids; models whose embedding is quantized, scaled by position tables or normalized, and chunks with image rows or hyper-connection layers keep the host path. Default on; `0` switches it off |
| `FLLM_PREFILL_PAR_EMBED` | CUDA prompt pass | Embedding rows of a prompt are looked up on several threads. Default on; `0` switches it off |
| `FLLM_FUSE_PREFILL_ADD_NORM` | CUDA prompt pass (Marlin 4-bit, 16 rows or more) | Residual add of the output projection done inside the next RMS norm. Default on; `0`, `off` or `false` switch it off |
| `FLLM_FUSE_PREFILL_NORM_F16` | CUDA prompt pass (Marlin 4-bit, 16 rows or more) | RMS norm also writes the FP16 copy the next Marlin GEMM reads. Default on; `0`, `off` or `false` switch it off |
| `FLLM_FUSE_PREFILL_ATTN_F16` | CUDA prompt pass (Marlin 4-bit, FlashInfer attention) | Attention output also written as FP16 for the output projection. Default on; `0`, `off` or `false` switch it off |
| `FLLM_MARLIN_PREFILL_CFG` | CUDA Marlin, prompt batches | `fllm` runs more than 64 rows as whole 64-row tiles in one launch; anything else (default, `vllm`) keeps vLLM's split into launches. Independent of `FLLM_MARLIN_CFG` |
| `FLLM_NVFP4_ACT_SCALE` | NVFP4 GEMMs (sm_120) | Per-tensor activation factor of the checkpoint: `static` (default, also `auto`) uses `input_scale` stored with the weight, `dynamic` uses amax of each activation tensor, `off` (or any other value) uses 1 as before the switch existed. Also read by the fused decode norm (`dynamic` makes it decline the quantization). See docs/gpu-backends.md |
| `FLLM_NVFP4_TILE` | NVFP4 prompt GEMMs (sm_120, CUTLASS) | `legacy` (default; 128x128x128 up to 256 tokens, 128x128x256 above), `auto` (cost model) or a tile: `256x128x128`, `128x256x128`, `128x128x128`, `128x128x256`, `128x128x128-sk`, `128x128x256-sk`, `128x128x128-pp`, `128x64x256` |
| `FLLM_NVFP4_TUNE` | NVFP4 prompt GEMMs (sm_120, CUTLASS) | `1` times every tile once per shape at first use and keeps the fastest; default off |
| `FLLM_FUSE_NVFP4_NORM` | NVFP4 prompt GEMMs (sm_120, CUTLASS, more than 64 rows) | RMS norm and the activation quantization of the next CUTLASS GEMM in one kernel. Default off; any value but `0` switches it on |
| `FLLM_FUSE_NVFP4_ATTN_OUT` | NVFP4 prompt GEMMs (sm_120, FlashInfer) | FP16 attention output quantized directly by the output projection. Default off; any value but `0` switches it on |
| `FLLM_CPU_ISA` | CPU kernels | Cap kernel dispatch at a tier: `scalar`, `avx2`, `avx-vnni`, `avx512bw`, `avx512-vnni`, `avx512-bf16`, `amx` (x86-64; the last two only in builds with the `avx512` feature) or `neon`, `neon-dotprod`, `neon-i8mm` (AArch64); see docs/cpu-kernels.md |
| `FLLM_CACHE` | `hub` resolver | Hub cache root; takes precedence over `HF_HUB_CACHE` |
| `FLLM_STUDIO_DEV` | Studio page | Serve the browser app from this folder on every request instead of the copy embedded at build time (development: a CSS or JS change shows on reload without a rebuild) |
| `FLLM_SANDBOX` | agent commands | `off`, `workspace` (default on Linux; `off` on Windows and macOS, where the sandbox is implemented but unverified, see the Studio guide) or `strict` (not available on Windows): run the commands of the coding agent under bubblewrap with the root filesystem read-only and the workspace writable (`strict` also removes the network). Without `bwrap`, or when the kernel forbids user namespaces, commands run unsandboxed and `GET /api/studio/agent/sandbox` says why |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | `hub` resolver | Bearer token for `hf://` downloads (first match wins) |
| `HF_HUB_CACHE` | `hub` resolver | Hub cache root when `FLLM_CACHE` is unset; default `$HF_HOME/hub` |
| `HF_ENDPOINT` | `hub` resolver | Base URL of the Hub (a mirror); default `https://huggingface.co` |
| `HF_HOME` | `hub` resolver | Default `$XDG_CACHE_HOME`/`$HOME/.cache`, then `huggingface` |
| `XDG_CACHE_HOME`, `HOME`, `USERPROFILE` | `hub` resolver | Fallbacks for the cache location when `HF_HOME` is unset |
| `FLLM_FILES_DIR` | batch store | Directory for uploaded batch files, results and `store.json`; default `<cache>/fllm-files` (cache root as resolved above) |
| `FLLM_MAX_FILE_SIZE` | batch store | Maximum upload size in bytes (default `536870912`, 512 MB); larger uploads are rejected with `413` |
| `FLLM_BATCH_CONCURRENCY` | batch store | How many JSONL lines of a batch run at once (default `2`); keep it low so interactive traffic is not crowded out |

The batch variables are read once, on the first upload or batch request. CLI-Flags folgen, sobald
`serve.rs` frei ist — `--files-dir`, `--max-file-size` and `--batch-concurrency` will replace them.

### Switching the new defaults back

Several CUDA and CPU behaviours are on by default. None of them is proven on every GPU yet, and each one has a one-line switch
back to the previous behaviour (set it in the environment of `serve`, `chat`, `bench` or `ppl`):

| To turn off | Set |
| --- | --- |
| CUDA graphs of decode steps | `FLLM_CUDA_GRAPH=0` |
| All fused decode kernels (or a single one: `FLLM_FUSE_ADD_NORM`, `FLLM_FUSE_NORM_QUANT`, `FLLM_FUSE_ROPE_KV`, `FLLM_FUSE_GLU_Q8`, `FLLM_FUSE_HEAD_COPY`) | `FLLM_FUSE=0` |
| Prompt-pass host work (step cache, parallel embeddings) | `FLLM_PREFILL_STEP_CACHE=0 FLLM_PREFILL_PAR_EMBED=0` |
| Prompt-pass fusions | `FLLM_FUSE_PREFILL_ADD_NORM=0 FLLM_FUSE_PREFILL_NORM_F16=0 FLLM_FUSE_PREFILL_ATTN_F16=0` |
| Marlin prompt launch layout (`fllm` is opt-in; the default is vLLM's split) | `FLLM_MARLIN_PREFILL_CFG=vllm` |
| Marlin decode thread configuration (a tuning aid, unset keeps vLLM's choice) | leave `FLLM_MARLIN_CFG` unset |
| NVFP4 per-tensor activation scale (default `static`: the checkpoint's `input_scale`; whether it stays the default depends on the Colab A/B run) | `FLLM_NVFP4_ACT_SCALE=off` |
| NVFP4 tile table (`auto` and the tuner are opt-in) | `FLLM_NVFP4_TILE=legacy` (and `FLLM_NVFP4_TUNE=0`) |
| The `avx512` CPU kernels (a build-time choice, default feature of `fllm-engine`) | build with `--no-default-features`; at run time `FLLM_CPU_ISA=avx512bw` (or lower) caps the tier |

To get exactly the behaviour from before these changes in one go:

```sh
FLLM_CUDA_GRAPH=0 FLLM_FUSE=0 FLLM_PREFILL_STEP_CACHE=0 FLLM_PREFILL_PAR_EMBED=0 \
FLLM_FUSE_PREFILL_ADD_NORM=0 FLLM_FUSE_PREFILL_NORM_F16=0 FLLM_FUSE_PREFILL_ATTN_F16=0 \
FLLM_NVFP4_ACT_SCALE=off FLLM_NVFP4_TILE=legacy fllm-rs serve ...
```

`scripts/colab/ab_matrix.py` runs these combinations against each other on one GPU (variant V0 is the line above, V8 the defaults).

Interaction rules:

- `--api-key` beats `FLLM_API_KEY`; if neither is set, all routes are open.
- Request fields beat `--temp`/`--top-p`/`--top-k`; those beat the built-in defaults
  (`temperature 0.0`, `top_p 1.0`, `top_k 0`).
- `--local-files-only`/`--offline` makes `hf://` resolution fail unless the revision is
  already in the local cache, regardless of the token variables.
- The Docker image passes `FLLM_API_KEY` through and adds `FLLM_*` compose variables on top
  of the command line — see [docker.md](docker.md).

## Examples

```sh
# small local server, fixed sampling defaults
fllm-rs serve --model /models/model.gguf --ctx 8192 --max-seqs 8 --threads 6 \
    --temp 0.7 --top-p 0.95 --pin-cores 0,1,2,3,4,5

# quantized KV cache + prompt-lookup speculation
fllm-rs serve --model /models/model.gguf --kv-cache-type q8_0 --speculative-lookup 4

# draft model + LoRA adapter + API key
fllm-rs serve --model /models/model.gguf --draft-model /models/draft.gguf \
    --draft-tokens 5 --lora /models/adapter.safetensors --api-key secret

# BERT embedding server
fllm-rs serve --model /models/bge-small.gguf --pooling cls --port 8001
```
