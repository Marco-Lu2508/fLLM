# Mixture-of-experts models larger than memory

A mixture-of-experts (MoE) model reads only a few of its experts per token (OLMoE: 8 of 64 per layer, DeepSeek-V3: 8 of 256), so a model
much larger than the free memory can still run if the experts are read from the model file when a token needs them and the ones used
most stay in memory. This page says what fLLM did before, what was added, and what was measured. Every number is from the machines named
next to it; what was not run is marked.

## 1. Audit: what fLLM did before

| Question | Answer (code that decides it) |
|---|---|
| Is a GGUF file read at load time? | No. `MappedGguf::open_single` (`rust/gguf-probe/src/lib.rs`) memory-maps the file read-only; `TensorBytes` are views into the map (`owned_tensor_bytes`, `Linear::load_rows` slices a stacked expert tensor without a copy). Measured: OLMoE-1B-7B Q4_K_M (4.2 GB) is ready in 2 s with 108 MB resident. |
| Are expert weights copied or repacked? | Not for GGUF, on the CPU. The CPU kernels read the mapped bytes in place; the prompt panels (`cpu_quantized.rs`) are built per call and not kept. K-quant and Q4_0 experts stay file data. |
| Safetensors / PyTorch checkpoints | `materialize_mapped_gguf` (`rust/checkpoint/src/convert.rs`) keeps tensors the converter copies unchanged as slices of the checkpoint, but **builds every tensor it has to change into one anonymous (heap) map**. The experts of a Hugging Face checkpoint are separate tensors that get stacked, so they are built in memory (and `--quant` re-encodes into the same map). A direct load of a huge MoE checkpoint therefore needs the whole expert set in RAM (`max_built_bytes` turns that into an error before anything is built). Convert once (`fllm-rs convert`, `--no-direct-load`) and run the GGUF to stream. |
| CPU MoE path | `RustDecoder::moe_route` (router, top-k, group limits) then `moe_forward`: one token = the fused queue of `Linear::forward_experts` over the chosen experts; a batch of 16 or more rows = `forward_experts_prompt`, all experts that received rows. A batch always computes the **union** of its rows' experts. |
| Memory planner | `backend/memory.rs::plan_for_backend` is a layer split: leading layers (attention + all experts) on the device, `FFN_HOST_FROM` layers keep only attention there. It counts the experts of a layer as one block; there is no per-expert placement. A CPU run has no planner and no check against free RAM at all (that is why a model larger than RAM did start, and then relied on the kernel). |
| GPU MoE | `DeviceMoe { experts: Vec<Option<DeviceExpert>>, fast }` is uploaded for whole layers: CUDA pointer tables, Vulkan arenas (`vulkan/backend/experts.rs`), Metal buffers; the grouped kernels index a table of **all** experts of the layer. Layers beyond `offload_layers` run on the CPU from the mapping (decode) or stream expert by expert over PCIe in batches of 32 rows or more (`moe_on_device`, `host_linear`, `FLLM_HOST_STREAM_MIN`). |
| CUDA host streaming and pinned memory | `CudaStream::pin` (`backend/cuda.rs`) page-locks each streamed tensor of the mapping the first time it is used and never unlocks it. Locked pages cannot be dropped, so on a model larger than RAM this grows until the registration fails (then it falls back to pageable copies, `pin_failed`). Not changed here (see section 6). |
| Switches | `FLLM_CUDA_MOE`, `FLLM_MOE_CHUNK_MB`, `FLLM_HOST_STREAM_MIN`, `FLLM_NO_HOST_STREAM`, `FLLM_NO_HOST_PIN`, `--gpu-layers`. Nothing governed host memory for experts. |
| Page-cache behaviour | Lazy. Measured with `fincore` and `/proc/self/io` (RTX 2000 Ada laptop, 28 threads, KIOXIA NVMe): after load 33 MiB of the file is cached; after the first prompt (47 tokens) the whole 3.9 GiB, because a prompt of 8 or more tokens routes to almost every expert of every layer. RSS is mostly file pages (`RssFile` 4.0 GiB, `RssAnon` 0.12 GiB); under a cgroup memory limit those pages are reclaimed by the kernel like any page cache. |

The result of the audit: fLLM already streamed experts lazily on the CPU (the kernel's page cache was the expert cache). What was missing
were the budget, the statistics, a way to see what it costs, a start-up report, and tests that the output does not depend on any of it.

## 2. What was added

`rust/engine/src/expert_cache.rs` (+ `expert_cache/os.rs`), used by `RustDecoder` for every MoE layer whose experts are file data:

* **Registration.** For each routed layer the cache records the address ranges of every expert (gate, up, down) in the mapping and keeps the
  mapping alive. Nothing is copied. Heap-backed tensors (direct-loaded safetensors) are not registered.
* **Plan and budget (`--expert-cache-mb auto|SIZE|off`, `FLLM_EXPERT_CACHE_MB`).** After the layers are placed, the cache adds up the expert
  bytes that stay on the host, compares them with the budget and logs the *speed class*:
  `in-memory` (everything fits), `mostly cached` (>= 75 % of the experts fit), `streaming` (30 % to 75 %), `disk-bound` (< 30 %), with
  the bytes a token needs and the most it reads from storage when the cache is cold. `auto` is 95 % of the available memory (Linux:
  `MemAvailable`, further limited by the cgroup `memory.max` minus anonymous memory and kernel memory; other systems: the free physical
  memory) minus the dense weights (all non-expert tensors) minus a reserve. A number is MiB (`4096`), or `512M`, `8G`. `off` removes the layer.
  Dense means the tensors every token reads. Tensors that are views of other tensors (name aliases, row slices of a fused tensor) are counted once, and the lookup tables
  (token embedding with its own output head, `per_layer_token_embd` / n-gram tables) are left out: a token reads a few rows of them, and they get
  `MADV_RANDOM` from 64 MiB on so that a row fault does not pull the 128 KiB around it into the page cache (`FLLM_TABLE_READAHEAD=1`: default read-ahead).
  Before this, the 26.8 GiB n-gram table of Qwen3.8-Flash-Next was counted twice and the plan called the 75.8 GB file `disk-bound` and warned about 57.5 GiB of dense weights
  (about 3.8 GiB is). The residency sampling of the statistics runs every fourth pass when streaming.
  The dense part is not checked against the budget: a model starts whenever the file can be mapped; if the dense weights are large for
  the machine a warning says every token pages them too.
* **Explicit budgets are enforced, automatic ones are not.** With an explicit size smaller than the experts, the cache drops experts from
  memory (Linux `MADV_PAGEOUT`, Windows `VirtualUnlock` working-set trim; macOS and BSD: nothing) once the believed-resident bytes pass the
  budget: least recently used first, never the pinned set, never the experts of the pass in progress. The **pinned set** is the hottest
  experts by a decayed per-layer activation count (recomputed every 32 passes), up to 80 % of the budget. An automatic budget is only
  planning and reporting: the kernel already drops the least recently used pages when memory runs short, and dropping earlier measured
  slower (section 4).
* **Read-ahead (all off by default, measured no gain, section 4).** `FLLM_EXPERT_DEMAND=1` asks the system to read all pages of an expert
  as soon as the router has chosen it (`madvise(MADV_WILLNEED)`, Windows `PrefetchVirtualMemory`). `FLLM_EXPERT_PREFETCH=1` adds a thread
  (`fllm-expert-io`) that, once layer L has routed, requests the experts layer L+1 used for the previous pass (the last layer predicts the
  first layer of the next pass); stale requests are dropped. `FLLM_EXPERT_RANDOM_ACCESS=1` sets `MADV_RANDOM` on expert ranges (halves the
  speed, see below). `FLLM_EXPERT_EVICT=0` turns the enforcement off.
* **Many conversations.** A routing call receives the union of the experts of all rows of the batch, which is also what is counted,
  predicted and pinned. 16 simultaneous conversations were run (section 4).
* **Metrics** (`/metrics`, fLLM style; `--metrics-style fllm|both`): `fllm_expert_cache_budget_bytes`, `_expert_bytes`, `_resident_bytes`,
  `_pinned_bytes`, `_streaming`, `_activations_total`, `_probed_total`, `_hits_total`, `_hit_ratio`, `_missing_bytes_total`,
  `_read_bytes_per_token`, `_prefetch_bytes_total`, `_prefetch_useful_total`, `_prefetch_wasted_total`, `_evicted_bytes_total` and, on Linux,
  `_process_read_bytes_total` (the process's `read_bytes` since the model was loaded). A "hit" is a routed expert whose sampled pages (4
  per tensor, `mincore` / `QueryWorkingSetEx`) were in memory when the router chose it; the bytes read are estimated from the share of
  sampled pages that were missing. In a model that fits, only the first 32 passes and every 8th pass are sampled. The Studio footer shows
  `experts: <class>, N% cached, M MB read/token` (from `expert_streaming` in `/api/studio/status`).
* `FLLM_EXPERT_TRACE=FILE` writes `tick layer rows experts` per routing call, to replay cache policies offline.

Not done (the host part above): the **pinned hot set on the GPU**. That is section 7, added later: a
layer beyond the device budget keeps a budgeted subset of its experts in device slots over all routed
layers, and runs the missing ones on the processor beside the device work. Everything above (budget,
speed class, statistics) still applies to the experts that stay on the host.

## 3. Platforms

| | read ahead | drop | residency | run here |
|---|---|---|---|---|
| Linux | `madvise(WILLNEED)` | `MADV_PAGEOUT` | `mincore`, `/proc/self/io` | yes (Ubuntu 26.04, x86-64) |
| Windows | `PrefetchVirtualMemory` | `VirtualUnlock` | `QueryWorkingSetEx` (working set, not file cache) | yes (Windows 11, section 4) |
| macOS / BSD | `madvise(WILLNEED)` | none | `mincore` | compiled only through the shared Unix code, not run |

The Windows I/O path is the memory manager's own prefetch (`PrefetchVirtualMemory`) on the mapped view, not `ReadFile` with overlapped I/O:
the weights are mapped, so reading them through a second path would copy them.

## 4. Measurements

Machine A: laptop with an RTX 2000 Ada (not used; CPU only), 28 threads (12 used), 31 GB RAM, KIOXIA 1 TB NVMe. Model: OLMoE-1B-7B-0125-Instruct
Q4_K_M (4.2 GB file, 3.6 GiB of experts in 16 layers, 64 experts, top 8), `--device cpu --threads 12`, one request = 47 to 50 prompt
tokens, then 48 or 64 greedy tokens (measured after the prompt, prefix-cached); each cell 3 to 4 repetitions; the file was dropped from the
page cache before each run (`posix_fadvise DONTNEED`). "Model larger than memory" is emulated with a cgroup limit
(`systemd-run --user -p MemoryMax=N -p MemorySwapMax=0 --scope`, which works on this machine; the page cache counts against it). A second
agent used the machine for GPU benchmarks during part of this, so the spread within one cell (up to 2x) is real noise.

**Disk** (O_DIRECT reads of the model file, MB/s; `bigmoe` python, no fio on the machine):

| | 4 KiB QD1 | 4 KiB QD32 | 128 KiB QD1 | 1 MiB QD1 | 1 MiB QD16 | 4 MiB QD4 |
|---|---|---|---|---|---|---|
| A: KIOXIA NVMe | 45 | 884 | 634 | 2619 | 5270 | 6284 |
| B: SK hynix PVC10 NVMe (Radeon 840M laptop) | 70 | 1107 | 812 | 2613 | 5234 | 5376 |

A token that reads 100 MB of experts therefore costs 20 ms at best on these drives (5 GB/s), but 100 to 200 ms through page faults, which
is what the numbers below show: decoding is limited by how the faults are issued, not by the drive's peak.

**Decode speed against the memory the process may use** (mean of 3, `--expert-cache-mb off` is the earlier behaviour):

| cgroup limit | experts fit | off: tok/s | auto: tok/s | auto: hit ratio | auto: est. MB read / token |
|---|---|---|---|---|---|
| 1 GiB | 13 % | 3.2 | 3.8 | 0.20 | 188 |
| 1.5 GiB | 26 % | 4.0 | 4.5 | 0.36 | 150 |
| 2 GiB | 40 % | 6.9 | 6.0 | 0.51 | 105 |
| 3 GiB | 66 % | 16.5 | 14.9 | 0.79 | 44 |
| 4 GiB | 92 % | 57 | 44 | 0.94 | 15 |
| 6 GiB (fits) | 100 % | 61 | 58 | 0.87 (sampled) | n/a |
| no limit, warm | 100 % | 58 to 66 (12 threads) | | | |

(The "auto" column of this table was run with an earlier build that also dropped experts for an automatic budget; that is why the 4 GiB
case lost a quarter of the speed. The final build does not drop for an automatic budget, section 2. Its 2 GiB run: off 6.2 / auto 5.8
tok/s, 4 repetitions each, inside the noise.) The hit ratio follows the share of experts that fit, as expected, and is better than a
uniform random router would give (at 40 % cached: 0.51 against 0.40), so OLMoE's routing has some locality. The estimated bytes read
agree with `/proc/self/io` to within 10 %: estimated 52.9 GB against 58.1 GB read by the kernel in one 2 GiB run, 3.66 GB against 3.87 GB for the first cold start of a model that fits.

**Ablation at the 2 GiB limit** (decode tok/s, mean of 4): off 6.2 and 6.9 (two runs), all hints on and `MADV_RANDOM` 3.3, prefetch thread only 5.8,
read-ahead of the chosen experts only 5.3, enforced eviction only 7.9, auto (final) 5.8, auto with `FLLM_EXPERT_DEMAND=1` 5.5,
explicit 1 GiB enforced 6.2, explicit 1.5 GiB enforced 6.8. Only `MADV_RANDOM` is clearly worse (it turns the compute threads' faults into
4 KiB reads: 2.7 to 3.3 tok/s against 6 to 9). Everything else is within the noise, so **none of the read-ahead or eviction parts speeds this
model up on this drive**, and they stay off. The prefetch thread's prediction ("same experts as the previous token") was right for 30 % of
the experts it requested (400 of 1312); a replay of the routing of 160 tokens (994 distinct experts) shows what is possible: at 40 % cache
LRU 0.65, frequency-based 0.69, best fixed set 0.72, the offline optimum 0.84 - the policies differ by a few points, the optimum is not
reachable online.

**Same text.** Greedy output of one fixed prompt (64 tokens) has the same hash with `off`, `auto`, an enforced 512 MiB, an enforced 1 GiB and
with all read-ahead switched on (`md5 65b4c237a6db`). The unit tests `*_logits_do_not_depend_on_the_expert_budget` (tiny random Qwen3-MoE
Q4_K_M, DeepSeek Q8_0 and Mixtral Q4_0 checkpoints; 6-token and 40-token prompts, bit-exact logits for budgets of 1 byte, unlimited, off and
with the background thread) pass.

**16 conversations.** Without a limit and warm: 16 conversations x 96 tokens decode at 141 tok/s together (8.8 each; 12 threads); the 16-row
union of a decode step holds about 37 of the 64 experts of a layer (58 %, from the routing trace). At the 2 GiB limit 16 conversations decode at 6.4 to 6.6 tok/s together (about 70 to 85 GB were read from the drive for the 16 prompts and 512 tokens), 4 conversations at 5.7 to 5.8.

**Windows 11** (14 logical processors, 31 GB with 5 GB free): the cross-built `fllm-rs.exe` ran OLMoE Q4_K_M with `--expert-cache-mb 1024`
(28 % of the experts): 1.5 to 1.7 tok/s, hit ratio 0.55 by `QueryWorkingSetEx`, 16.7 GB evicted through `VirtualUnlock`, the same greedy
text as with the cache off (3.1 to 4.4 tok/s) and with `auto` (3.5 to 6.6 tok/s, "fit in memory"). The residency numbers on Windows are
working-set residency: pages in the file cache but not in the working set count as missing, so hit ratios are low-biased there.
`--max-seqs 16` (the default) failed to start on this machine with a 4 GiB allocation error before the model was used (KV pool; not caused
by this change, `--max-seqs 4 --ctx 2048` was used).

## 5. How to use it

```
fllm-rs serve --model big-moe.gguf                       # auto budget, speed class in the log, metrics on
fllm-rs serve --model big-moe.gguf --expert-cache-mb 24G # keep at most 24 GiB of experts in memory
systemd-run --user -p MemoryMax=8G -p MemorySwapMax=0 --scope fllm-rs serve ...   # emulate a smaller machine
```

* Keep the model as a GGUF file on an SSD; a checkpoint is converted first (section 1). Use `--device cpu` or a GPU whose layers do not hold
  the experts; experts uploaded to a device are not host memory and are not counted.
* A prompt processes almost every expert, so the first request of a cold model reads the whole file once (OLMoE: 3.9 GB in 2.4 to 4 s
  here). Long prompts are cheap per token, short answers to short prompts are not.
* Several conversations in one batch read the union of their experts: with a cache smaller than the model, 16 conversations do not
  read 16 times as much as one, but more than half the model per step.

## 6. Open

* A GPU-side cache of streamed experts (the experts a page-out evicted from host memory would be
  re-read from the SSD; the slot pool of section 7 uploads a missing expert once and keeps it).
* Prediction of the next layer from the hidden state (a small learned or cached router approximation)
  instead of the last token's set.
* Tests on a slow drive (SATA, network storage): on NVMe nothing beat the kernel's own LRU; read-ahead may help where latency is high.
* No model larger than the machine's memory was run; the largest real test is OLMoE (4.2 GB) under a 1 GiB limit.

## 7. Hot experts on the GPU (the slot pool)

When a model does not fit into graphics memory as whole layers, the planner can spend the VRAM that
is left on a pool of expert slots across **all** routed layers instead of on the leading layers'
experts: attention, norms, routers, shared experts, the head and the KV of every layer go to the
device first, and the remaining budget (respecting `--gpu-memory-utilization`) becomes slots. The
planner (`backend/memory.rs::plan_for_device`) is the one place that decides the slot count; the
decoder uses its number unchanged, so plan and pool agree by construction. There is no reserve
subtracted from explicit requests: the pool buffers are preallocated once at load and a promotion
copies into them, so there is no promotion slack to reserve. An explicit size or percent that does
not fit the free device memory is an error at the start naming the largest possible value, never
an out-of-memory later. A model that fits completely keeps the old plan byte for byte (`auto`
changes nothing for it; an explicit size or percent does take effect there too), and
`--gpu-expert-cache off` keeps the whole-layer split. `--strict-device` refuses a slot plan that
would run experts on the CPU. A backend without the slot operations (today Vulkan and Metal, and
HIP whose grouped kernels are stubbed) keeps the whole-layer split with a log line at the start;
`Backend::moe_slot_ops_supported` is the gate, and a source-scan test
(`every_slot_path_operation_is_implemented_or_the_plan_is_off`) checks every method and extern
kernel argument count the slot path needs against the CUDA, HIP, Vulkan and Metal sources.

* **Switches.** `--gpu-expert-cache auto|SIZE|off` (environment `FLLM_GPU_EXPERT_CACHE`): `auto`
  takes the planner's leftover, `off` disables the pool, a size is a byte size (`4G`) or a percent
  (`30%`) of the routed experts. `FLLM_GPU_EXPERT_CACHE_NO_ADAPT=1` fixes the resident set (see
  exactness below). `FLLM_PIN_BUDGET_MB` bounds the page-locked host memory of the CUDA stream
  (`0` disables pinning): the default follows the model, everything when the model and a reserve
  fit into the free RAM (so a model that fits keeps the previous, fully-pinned speed), otherwise a
  bounded part (a quarter of the free RAM, at least 2 GiB). `backend/memory.rs::pin_budget_for`
  computes it and is tested for 16/64/128 GiB machines with 4/40/100 GiB models.
* **Tables and pool.** Each slotted layer keeps pointer tables with **one entry per expert**,
  indexed by the expert number, null where the expert is not resident (no remap, no slot numbers
  in kernels), for every layer of the plan (also one that starts with no resident expert). The
  grouped and decode kernels skip a null entry and write a zero row; the sort drops those pairs.
  A complete layer keeps its present path and speed. The weights live in a pool of equal slots per
  size class, allocated once at load with the packed bytes of each projection (including the
  Marlin layout `upload_expert_weight` produces: the slot has the size of the packed form). A
  promotion uploads the staged packed bytes into the victim slot's existing buffers and rewrites
  the pointer, bias and scale entries of the two layers. Nothing is allocated or freed while
  tokens are generated, and the bytes on the card never exceed the plan. The scale entries are
  filled at load from the host weights and rewritten with the pointer entries after every
  promotion.
* **Decode (the split).** The layer routes on the device and fetches ids and weights in **one**
  download (one buffer, one synchronising copy). When nothing is missing, nothing else is
  transferred and the whole layer runs grouped on the device. Otherwise the hidden states are
  fetched (only then), the grouped kernels run for the resident experts from the ids/weights
  already on the card (no re-upload), the missing ones run on the processor at the same time, one
  sum is uploaded and added. The shared expert is added in exactly one place in every branch (the
  device combination when the resident part ran there, the host sum otherwise), with its gate
  `sigmoid(g . x)` where it has one. Several sequences in one batch work: the routing is the union
  over the rows, every expert keeps the rows that chose it. Measured with a counting stream on the
  tiny two-layer model (per decode token, grouped path): everything resident 3 downloads
  (544 B: one combined ids+weights download per layer plus the step's logits) and 1 upload
  (1024 B, the step's input staging); half resident with missing experts 4 downloads (1568 B:
  the hidden states of the missing layer fetched additionally) and 2 uploads (2048 B). No
  `device_sync` per layer: promotions copy in stream order.
* **Prompts.** Only the missing experts are streamed over PCIe (`FLLM_HOST_STREAM_MIN` decides
  processor against streaming, as before); the resident ones are never uploaded again. Where the
  backend cannot stream a layer's formats, the missing part runs on the processor instead (the
  same sum, only the placement differs).
* **The missing experts on the processor** run in the fused form of the whole-layer host path
  (`moe_forward`): for one token all chosen missing experts go through one joined
  `Linear::forward_experts` pass over the thread pool instead of one expert at a time with all
  threads on a single row.
* **Adaptation and staging.** The policy (`rust/engine/src/gpu_expert_cache.rs`) is a pure module
  with flat arrays sized by the number of experts (counts, slots, admission round, in-flight and
  staged flags): its memory is bounded by the model (16 thousand f32 counts for 61 x 256 experts)
  and never grows with the number of tokens, tested after 20000 tokens. There are no heaps. A
  routing event touches only the chosen experts. Once per token step (never per layer) one round
  decays every count and scans the flat arrays once for the hottest missing experts, the coldest
  eligible residents and the empty slots; the victim is the resident with the smallest present
  count, so an expert that was hot long ago loses its slot as soon as its count fades. The round
  costs (standalone probe with the engine's call pattern, release, this machine) 0.063 ms per
  token for 48 x 128 experts and 0.152 ms for 61 x 256: one scan of 6144 resp. 15616 counts plus
  the chosen experts. A randomised test compares the scan, token by token, with a naive reference
  implementation of the same rules. The named promotions are **staged**: the victim still counts
  as resident and the incoming one as missing. A helper thread (`fllm-expert-stage`) reads the
  incoming experts' file bytes from the mapping and runs the backend's host conversion over them
  (`Backend::expert_device_part`: the same conversion a first upload runs, so a promoted expert
  carries the device layout and type, never the file layout; the page faults happen there, bounded
  by the round's byte budget, and each staging is timed in the server log). The converted bytes are
  fresh `Vec`s owned by the helper thread (there is no pinned staging buffer; the copy into the
  slot is the only transfer), and the step thread applies
  a staged promotion before the first MoE layer of a later token, only when its bytes are
  complete, by uploading into the victim slot's existing buffers in stream order and rewriting
  the two table entries; a promotion whose staging failed (or whose device type does not match
  the layer's kinds) is cancelled in the policy (the victim keeps its slot) and counted in
  `fllm_gpu_expert_cache_failures_total`. Slot sizes come from `max(device_weight_bytes, file
  bytes)` per projection plus an extra buffer for a permutation or scale table, and size classes
  are keyed by device kinds as well as bytes, so a promotion never overwrites a slot of a
  different format. A format whose first upload needs a repack kernel on the device (a Marlin
  shadow) is refused for the cache at load and the whole-layer path serves it. The start set is a saved profile per model file (version 2, real layer numbers,
  small JSON in the autotune cache directory, written at most once a minute while running and on
  drop; old-version and other-model files are ignored, and any slots a profile leaves empty are
  filled evenly at load), otherwise an even fill that then learns. Promotion counts and bytes are
  bounded per round (margin 1.2x plus a floor, at most 8 promotions and 256 MiB per token), and
  the policy also prices a promotion: the staging thread and the host miss pass report their
  measured seconds per byte to the policy, and a promotion is only named when the saving it is
  expected to buy over its stay (decayed counts from a slow evidence count, shrunk by their own
  evidence, times a horizon of 64 tokens) beats the promotion price
  by a safety factor of 2, with at most a quarter of the windowed token time spent on
  promotions. The horizon comes from a replay of a recorded OLMoE routing (4 prompts, 524 tokens,
  256 of 1024 experts resident). Host time plus staging time relative to the fixed set, by the
  price of a promotion in uses of the expert on the host (57 was measured on a T4 host):

  | Price | Horizon 64 | 128 | 256 | 512 |
  |---|---|---|---|---|
  | 57 | 1.00 | 1.00 | 1.01 | 1.15 |
  | 20 | 0.99 | 0.95 | 0.93 | 1.02 |
  | 8 | 0.87 | 0.81 | 0.82 | 0.88 |

  The default is 64: longer horizons save more on this trace, but from 80 on the policy follows
  noise when all experts are equally likely. At a price of 57 the set does not adapt, and it
  should not. On synthetic traces adaptation
  stays within 2 % of the fixed set, beats it
  where favourites change, and stops promoting under uniform routing. The BF16 to FP16
  conversion the staging thread runs for cards below sm_80 is vectorized (AVX2/F16C where the
  host has it, the table elsewhere, identical bytes); staging converts the three
  projections in parallel and reads ahead the three tensors.
  A promotion whose upload fails after its first bytes landed empties its slot (both table
  entries nulled, the victim missing, the slot free) instead of leaving the victim resident
  over a mixed expert, and every promotion is revalidated against the policy before its
  first byte, so a slot reused since planning is never overwritten blindly. Failures are
  logged once per reason and counted per normalized reason in `/metrics`
  (`fllm_gpu_expert_cache_failures_by_reason_total`). Promotions only ever evict a victim of
  the incoming expert's kind profile (gate/up/down device types) and only fill a same-profile
  free slot: a Q4_K_M preset mixes Q4_K and Q6_K projections, so a promotion must never
  overwrite a slot of a different kind (verified by a mixed-kind policy test). A promotion
  that fails for a permanent reason (kind, size, refused conversion) blocks its expert for
  good; a transient failure pauses it for rounds.
* **Speed.** Measured on a Tesla T4 with 8 host threads, tokens per second including the prompt.
  A model that does not fit, Qwen3-30B-A3B in Q8_0 (32.5 GB, 1656 slots, two prompts): 14.0 with
  `auto`, 9.0 with `off`. OLMoE-1B-7B with 256 of its 1024 experts in slots:

  | Format | Whole model on the card | Slots | Fixed set | CPU |
  |---|---|---|---|---|
  | BF16 | 39.5 | 20.9 | 20.0 | 13.1 |
  | Q8_0 | 134.3 | 24.0 | 21.5 | 15.2 |
  | Q4_K_M | 200.9 | 34.9 | 31.5 | 19.8 |

  Slots and fixed set are medians of three alternating runs that spread by up to 3 tok/s, the
  other columns are one run. At PCIe 3
  throughput (about 6 GB/s effective host to device on the T4's x16 link), promotion traffic
  alone floors the token before any conversion. The cache is for models that do not fit into
  graphics memory; OLMoE fits and runs 2 to 6 times faster whole on the card.
  A token's time is bounded below by
  `max(resident expert bytes / VRAM bandwidth, missing expert bytes / RAM bandwidth) + transfers`:
  the resident part reads its weights from graphics memory, the missing part from host memory, and
  the two run at the same time, so the token waits for the slower of the two, plus one small
  download (ids and weights) and, when something is missing, the download of the hidden states and
  the upload of the host sum.
* **Exactness.** Device and processor kernels round differently, so the text may depend on where an
  expert sits. What is guaranteed: the split computes the same sum the whole-layer path computes
  (resident experts on the device, missing ones on the processor, router weights applied either
  way, the shared expert once). On the CPU backend the difference against the run without the cache
  is the CPU device kernels' own rounding (largest relative difference about 3e-5 over 16 steps at
  every budget from 0 to 100 percent, the same at 100 percent where nothing is missing, so it comes
  from the kernels, not from the split), and the forced tokens are identical. What is **not**
  guaranteed is that a GPU run with adaptation writes the same tokens as a run without it: an
  adaptation round changes which experts run where, and the rounding follows the placement. The
  deterministic choice is a fixed set without adaptation (`FLLM_GPU_EXPERT_CACHE_NO_ADAPT=1`): the
  set is then the start set (saved profile or even fill) for the whole run, and the output no longer
  depends on when a round happened to move a slot. A run that fits completely is untouched by all
  of this (`auto`).
* **Metrics.** `fllm_gpu_expert_cache_slots`, `_filled`, `_experts_total`, `_expert_bytes`,
  `_occupied_bytes`, `_share`, `_hits_total`, `_misses_total`, `_hit_ratio`, `_promotions_total`,
  `_fills_total`, `_bytes_uploaded_total`, `_rounds_total`, `_failures_total`, `_adapt`,
  `_deterministic` on
  `/metrics`, and `gpu_expert_cache` next to `expert_streaming` in `/api/studio/status` (slots,
  filled, experts total, bytes, occupied bytes, share, hit ratio, hits, misses, promotions, fills,
  bytes uploaded, rounds, failures, adapt, deterministic, label).
* **Tests.** `moe_slots_logits_do_not_depend_on_the_expert_budget`
  (`rust/engine/src/tiny_models.rs`): tiny random Qwen3-MoE on the CPU backend with an artificial
  slot budget at 0, 1 expert, 25, 50 and 100 percent resident, adaptation on and off, prompt and
  decode, two sequences in one batch, against the run without the cache. Further tests cover the
  edge cases (long prompt, shared expert, table/policy agreement, planner expert size, saved
  profile with leading dense layers, filling empty slots, plan/pool agreement), prompt lengths
  1, 6, 31, 32, 48 and a two-chunk prompt, a tiny Qwen2-MoE with a shared gate and a selection
  bias, adaptation over 120 decode tokens with a changing topic, a randomised 60-token decode
  that checks policy, table entries (read back themselves) and pool after every token, and the
  transfer counts above. With
  `FLLM_CPU_MOE_GROUPED=1` (only `1`; `0` counts as off) the CPU backend takes exactly the card's
  grouped path (device routing, grouped kernels, per-expert tables), and the same tests run
  through it, so the split is exercised against the host reference there too. The selftest `moe`
  group gained the hole-table checks
  (`moe align (masked)`, `moe grouped (holes)`): the masked sort must drop exactly the missing
  pairs, and a grouped product through tables with holes must match the f64 layer with zero rows for
  the missing experts. `fllm-rs selftest-gpu --only moe` runs them on a card.
