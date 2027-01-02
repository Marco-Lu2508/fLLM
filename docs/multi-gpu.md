# Splitting one model over several devices (tensor, pipeline and expert parallelism)

Nodes of 8 large GPUs (MI355X, B200, H200, H100): the comparison with TensorRT-LLM and vLLM / SGLang, the layouts the planner chooses
(`fllm-rs plan-cluster`), RCCL, the one-shot all-reduce, disaggregated prefill / decode and the checklist for a person with such a node are in
[datacenter-gap.md](datacenter-gap.md). This page describes the parts shared by every node size.

## Several devices in one run: what works (2026-10-30)

```
fllm-rs serve --model M.gguf --device cuda:0,cuda:1            # two cards of one backend
fllm-rs serve --model M.gguf --device cuda:0,vulkan:1,cpu      # any mix of backends, the CPU as the last stage
fllm-rs serve --model M.gguf --device vulkan:1,vulkan:0 --tensor-parallel 2   # one tensor-parallel group over two Vulkan devices
fllm-rs devices --split M.gguf --device cuda:0,vulkan:1,cpu    # dry run: which layers would each device get
```

| Layout | Devices | How it runs | State |
| --- | --- | --- | --- |
| **Layer split** (pipeline stages), `--device a,b,c` | any mix of CUDA, HIP, Vulkan, Metal, wgpu, SYCL and the CPU; every device once | each stage holds a contiguous range of layers and the KV cache of exactly those layers; the residual stream goes down to host memory at the end of a stage and up to the next device (no peer path needed); one decode step flows through the stages | **runs on real hardware** (below); equal to the single-device result on CPU stages (tests) |
| **Tensor parallelism**, `--tensor-parallel N` (or `auto`) | N devices of the **same backend** per group | every layer is cut into N shards; the row-parallel projections give partial sums that are added with the group's all-reduce: for CUDA and HIP a device-pointer collective on the compute stream (NCCL / RCCL, or the one-shot kernel with `FLLM_CUSTOM_ALLREDUCE=1`), else host memory; the output head is cut by vocabulary rows. `auto` asks the planner (`parallel/cluster_plan.rs`) when the model and identical GPUs are known | **runs on real hardware** with two Vulkan devices (host all-reduce). On CUDA: NCCL 2.30.7 ran with **one** rank; a real model through the device path ran once with two ranks sharing one RTX 2000 Ada (`FLLM_ALLOW_SHARED_DEVICE=1`) and then deadlocked in repeated runs of that arrangement (see [datacenter-gap.md](datacenter-gap.md)); NCCL / peer-to-peer between several cards and RCCL **never run** |
| **Expert helper**, `--moe-expert-helper` | any two devices (mixed backends allowed) | the primary device keeps attention, router, norms, KV cache and the hottest experts; a second, disjoint expert cache on the helper computes its experts at the same time as the processor computes the rest; rows go over, reduced partial sums come back, added in the fixed order primary, helper, processor | measured on one card with two pools (below); two real cards are not measured yet - `auto` stays off until that run shows a gain |
| **Expert parallelism**, `--expert-parallel` with tensor parallelism | N same-backend devices | experts are distributed over the group (or every expert is cut), routing is replicated on every rank, the partial results are added with the all-reduce; the all-to-all dispatch runs its experts through the host path | the device path of the experts is **unverified** (the CPU backend that stands in for a device in the tests has no expert kernels); only the host-computed experts are proven |

## A second card as expert helper (`--moe-expert-helper`)

`fllm-rs serve --model M.gguf --device cuda:0 --moe-expert-helper cuda:1` (or
`FLLM_MOE_EXPERT_HELPER`): the primary device keeps everything except the routed
experts - attention, router, norms, KV cache, the output head - and a hot-expert
cache of its own. The helper holds a **second, disjoint** expert cache: an expert
lives on exactly one device (primary, helper, or the host pool). Admission,
promotion and eviction know both caches (`gpu_expert_cache::Policy` with the two
slot tables), and which experts fill the helper first follows the saved
ranking (hottest first), minus what the primary already holds - so the two pools
are disjoint from the first token. A hot expert that routing later brings to the
helper side of the heat order moves to the primary (see Admission below).

```
[serve] GPU expert cache: 216 of 512 experts resident (streamed parts 90.4 MiB, slots 0.7 MiB each, pin 154.6 MiB), adaptation on
[serve] expert helper cuda:1: 216 helper slots, disjoint from the primary cache
```

The split is **primary-first**: an expert on the primary costs no transfer, one
on the helper costs a round trip, so the primary is always filled to its own cap
and the helper gets only what is left of the expert total (up to its own budget,
its free memory less a reserve for its workspace, and `--gpu-memory-utilization`).
Speed decides only whether the helper is used at all: a helper whose known speed
sits at or below the processor's expert-read rate gets no slots and the primary
runs alone; when everything fits on the primary the helper is not created (the
start log says so). On the primary's own device (`--device cuda:0
--moe-expert-helper cuda:0`) only explicit slot counts size the pools - name
them (`--gpu-expert-cache` percent for the primary, `--moe-expert-helper
cuda:0:256` for the helper) - and a combined figure that does not fit the one
card's budget is refused at start. `auto` as the switch value stays
**off** until a card run has shown a gain (the measured gate below is the judge
the card run will use). A numeric value sizes the helper in slots directly
(`--moe-expert-helper 128`); `on` picks the next free device of the primary's
backend. The helper cannot be combined with a `--device a,b` layer split: the
mode keeps every layer on the primary and splits only the experts.

**Execution.** In a slotted layer the primary part, the helper part and the
processor part of one token step run at the same time: the helper thread uploads
the routed rows for its experts to the helper device, computes them on its own
stream, reduces each expert's rows there and downloads one partial sum per
token. The three sums are added in the **fixed order primary, helper,
processor** - the result never depends on which side finished first - and the
shared expert is added exactly once, by the processor part. This holds in both
slot branches (decode and prompt pieces), for several requests in one batch
(the routed rows of the whole piece travel), and therefore in speculation and
verification passes, which are ordinary forwards. Graphs stay off while a
helper pool exists (the transfers happen mid-step).

**Different devices convert for themselves.** A helper card may lack a kernel
the primary has (a T4 has no BF16 path) or store a different activation or
weight type. Each pool is uploaded through its own device's host conversion
(placements and promotions alike: a helper promotion is staged through the
helper backend and checked against the helper pool's kinds before its first
byte), and a layer whose formats the helper cannot take is refused the helper
at load (logged once) and runs primary-plus-processor. After every promotion the
bytes in a slot are its own device's conversion of the file weights; copies are
compared by content, never by assuming one layout fits the other.

**The measured gate.** While the helper runs, the engine asks the step
question - is a step faster with the helper than without? For every layer it
times both finish clocks (the helper thread and the processor part, from the
same layer start) and prices the helper's rows at what the processor part of
this run really took for its own rows (in layers where it had none, at its
earlier average for the same kind of step). What counts is the excess: the part of
the helper batch that ends after the processor part, which is exactly the
time it adds to the step. The first 8 batches are discarded as warm-up. If the
helper added more than 1.25 times the processor time it saved, summed over about
the last 500 batches (at least 64), the policy switches the helper off; a single
batch that hangs cannot do that. Steps of one token and prompt pieces are summed
apart, and the single tokens decide. `/metrics` has both sums over the run
(`fllm_moe_expert_helper_added_seconds`, `fllm_moe_expert_helper_saved_seconds`). One log line says so (with the ratio, both times, the
batch count and the rows), and the experts continue on the processor. Nothing
about the answers changes: the fixed-order sum is the same with the helper
on, off, or gated off.
`FLLM_MOE_EXPERT_HELPER_GATE=off` disables the switch-off (batches are still
measured and counted; the dead-helper switch-off after consecutive failures
stays active) - for measurements that must run the helper to the end.

**Failure.** If a helper batch fails (out of memory, device gone, a staged
conversion that does not fit its slot), the batch falls back to the processor
for exactly its experts from the same hidden states, the failure and fallback
are counted (`fllm_expert_helper_*` metrics, the Studio's `expert_helper`
status) and the request continues - never wrong text. A promotion that fails
mid-upload empties its slot (the policy cancels it, both experts miss on that
device, a later round may fill it again); slots and staged marks never leak.

**Telemetry.** `/metrics` carries `fllm_expert_helper_enabled`, `_rows`,
`_bytes_in`, `_bytes_out`, `_batches`, `_failures`, `_fallbacks`,
`_switched_off`, `_slots_primary`, `_slots_helper` and `_device`; the Studio
status (`expert_helper`) shows the same with the hit rates per device. `fllm-rs
plan MODEL --moe-expert-helper DEVICE` prints the planned split; `fllm-rs launch
--moe-expert-helper VALUE` forwards it to `serve`.

**Proven on CPU stand-ins.** Two CPU backends with separate budgets stand in for
the two cards in the tests (`expert_helper_logits_match_the_host_run`: splits
25/25 fixed and adapting, 50/0, 0/50, all-helper - worst relative difference
3e-5; `expert_helper_two_conversations_and_disjoint_ownership`: two sequences in
one batch, no expert on both devices, helper counters move;
`expert_helper_promotion_uses_the_helper_layout`: an F16 expert promoted to a
BF16-storing helper matches a first helper upload byte for byte;
`expert_helper_failure_falls_back_without_wrong_text`: a helper whose uploads
start failing mid-run leaves the logits exact and counts fallbacks, with no
leaked slots). What only two real cards can show - the rows transfer over the
bus, the helper's own kernel speed, and whether the gate keeps it on - is the
card plan in `docs/helper-card-plan.md`.

**Measured on a card (one card, two pools).** Tesla T4, OLMoE-1B-7B Q4_K_M,
build of 2026-12-28, 128 generated tokens per prompt, medians of alternating
rounds (five for the helper and the primary alone, three for the others); a
quarter of the 1024 routed experts on the primary pool and a quarter in the
helper pool, both on the same card (`cuda:0` + `cuda:0:256`), the rest on the
processor.

| prompt | primary quarter alone | with helper (default gate) | with helper (gate off) | everything on the card |
|---|---|---|---|---|
| code | 35.8 | 44.2 | 45.7 | 197.9 |
| prose | 22.2 | 35.8 | 31.7 | 212.3 |
| german | 48.4 | 54.3 | 56.9 | 304.6 |

(tokens/s. Single rounds vary by up to a third, the helper's gain by prompt was
1.04x to 1.75x over three such runs.)

The code and the German text were the same in every arm. The prose text parts at
near-ties (two words within 0.1 nats of each other), also without a helper,
because experts move between the devices while it is written.

This is one card with two pools. It shows that the CUDA path is right and that
the helper beats the processor there. Two real cards with their own PCIe links
are not measured yet. Everything on one card is 4 to 7 times faster than the
helper split, so the helper is only for models that do not fit.

What the layers get is decided by the memory planner (`backend/memory.rs::plan_pipeline`, `parallel/split.rs`): the weights are shared out
in proportion to each device's **speed** (reported or measured memory bandwidth, else a rough figure for the class of device: 300 GB/s for a
discrete GPU, 80 for an integrated one, 100 for other accelerators, the measured bandwidth for the CPU; `--tensor-split 3,1` replaces the
estimates by your ratio), capped by what the device can hold next to the KV cache of one full-context sequence (free memory times
`--gpu-memory-utilization`; an integrated GPU can use no more than the host has free). Devices of equal speed therefore receive layers in
proportion to their memory. A local search then moves layer boundaries so that every stage fits, the shared KV pool reaches a useful size
(4096 tokens, or one full context), and the slowest stage (weights over speed) is as fast as possible; whatever memory is left goes into
the KV pool up to the size the server asked for. The pool is **one block table for all stages**, so its size is what the smallest stage can
hold. When even one full-context sequence does not fit, the context is lowered (as on a single device) down to 64 blocks, and only then does
the start fail with the numbers per device. The output head belongs to the last stage and counts there.

Logged at start (and printed by `fllm-rs devices --split MODEL --device a,b,c` without loading anything onto a device):

```
Layer split over 2 stage(s): shared KV pool of 4096 blocks (65536 tokens); each stage holds the cache of its own layers
  device vulkan:1 (NVIDIA RTX 2000 Ada Generation Laptop GPU): 7.25 GB of 8.59 GB usable | read speed 300 GB/s (estimate for this kind of device)
  device vulkan:0 (Intel(R) Graphics (RPL-S)): 19.75 GB of 24.38 GB usable | read speed 80 GB/s (estimate for this kind of device)
  stage 0: vulkan:1 (...) layers 0..18 of 28 | weights 1.14 GB | KV cache 4.83 GB | scratch 184 MB | budget 7.25 GB
  stage 1: vulkan:0 (...) layers 18..28 of 28 | weights 1.00 GB (output head 0.34 GB) | KV cache 2.68 GB | ...
```

The Studio's hardware card (`GET /api/studio/hardware`, field `split` and `devices[].split`) shows every device with its stage, its layers
and its share of the model.

### Measured on real hardware (one laptop: RTX 2000 Ada 8 GB + Intel RPL-S iGPU + 28-thread CPU)

Llama-3.2-3B-Instruct Q4_K_M, greedy, 64 new tokens, prompt of 87 tokens, short runs (the laptop was shared with other jobs, so treat the
numbers as rough; the first table uses the Vulkan backend for both GPUs, the second a CUDA build for the NVIDIA GPU):

| `--device` | decode tok/s | prompt tok/s | text |
| --- | --- | --- | --- |
| `vulkan:1` (NVIDIA alone) | 98 to 140 | 2100 to 2500 | reference |
| `vulkan:1,cpu` (NVIDIA, last stage on the CPU) | 47 | 1600 to 1900 | coherent |
| `cpu,vulkan:1` (CPU first) | 54 | 1600 to 2000 | coherent, equals the iGPU's text |
| `vulkan:1,vulkan:0` (NVIDIA 18 layers, iGPU 10) | 27 | 360 to 700 | coherent |
| `vulkan:0,vulkan:1` | 35 | 720 to 780 | coherent |
| `vulkan:0` (iGPU alone) | 19 | 330 | coherent |
| `vulkan:1,vulkan:0 --tensor-parallel 2` | 20 to 23 | 525 to 540 | coherent |

With CUDA for the NVIDIA GPU (build with `--features rust-gpu,cuda`; the iGPU through wgpu-Vulkan, `wgpu-vulkan:0`):

| `--device` | decode tok/s | prompt tok/s | text |
| --- | --- | --- | --- |
| `cuda:0` (alone) | 98 | 6000 | reference |
| `cuda:0,cpu` | 69 | 4000 to 4400 | coherent |
| `cpu,cuda:0` | 66 | 3300 | coherent |
| `cuda:0,wgpu-vulkan:0` (CUDA first, iGPU through wgpu last) | 67.5 to 67.8 | 3700 to 3900 | **identical** to `cuda:0` alone (same hash over 64 tokens) |
| `wgpu-vulkan:0,cuda:0` | failed to start | | `cannot create CUDA stream: out of memory`: another job on the shared laptop took the GPU memory between the planner's reading and the allocation (the planner had 7.2 GB free); not retried |

This is the heterogeneous `cuda:0` + integrated-GPU run: a CUDA stage and a wgpu stage in one decode step, activations through host memory.

What this shows: the split **runs and writes sensible text over three different kinds of device**, and a layer split is exactly as fast as
its slowest stage plus the host hand-over (two stages of a pipeline take turns for a single sequence). It is **not faster than the NVIDIA GPU
alone** here, because the second device is a slower one and the model fits the first. Real N-GPU speed-ups (the reason to split: a model that
does not fit one card, or concurrent requests that keep all stages busy) are **unmeasured**: no machine with two equal GPUs was available. The
texts of different device mixes differ after a few tokens because the kernels of different GPUs round differently (the same holds for the
single NVIDIA GPU between two runs); the proof of equivalence is the CPU-stage tests below.

### Equivalence tests (no GPU needed)

`parallel::selftest` runs the staged **device** forward pass with the CPU backend standing in for a GPU (`RustDecoder::init_backend`), one
thread per rank, and compares logits and greedy tokens of 16 steps with the single-device host run: layer splits in 2/3/4 stages with
even and uneven ranges, device stages next to host stages (`DHD`), tensor parallelism 2/4 and 2x2 through device ranks, with Q4_K, Q8_0,
F16, F32, Q4Z, NVFP4 weights, QK-norm, biases, Gemma-2 window/soft-capping/tied head, and sharded mixture-of-experts layers. Largest
relative error 5e-2 (quantized activation rounding of the stand-in backend), tokens identical in every case; the tolerance rules are in
`parallel/selftest.rs`. The planner has unit tests over many device counts and size combinations (`parallel/split.rs`, `backend/memory.rs`).

### Limits of the device layouts

* Gemma 3n / 4 style per-layer inputs (they depend on the first stage's embeddings), MTP and latent MLA cannot be a pipeline stage on a
  device (error); a layer that reads the KV cache of an earlier layer must be on the same stage as that layer.
* Draft-model speculation and MTP are refused with a device list; lookup speculation is not switched on by default.
* CUDA graphs, device-side sampling and the fused residual-add kernels are off for the stages of a group (a stage hands over FP32
  activations; the fused kernels cannot take partial sums). Block copies of the KV cache (parallel sampling `n > 1`, preemption by swap)
  are off in a group: they would act on rank 0 only.
* The Marlin dual weight copy of Q4_K on CUDA is off in a split (the planner does not budget it).
* A tensor-parallel group needs devices of one backend and sizes that divide the heads and the block sizes of the weight format
  (the start fails with the tensor name and the sizes that work); the memory of a group is planned as `N` times its smallest member.
* `--enable-attention-dp N` partitions the attention work (on the CPU backend and on the device path): the
  scheduler places every request on one replica for its whole life (by cached prefix, free blocks and load), the
  KV pool is split into per-replica segments, and attention/KV run only for the replica's rows — on the device
  the normed input is gathered on the card, the attention output scattered back, and the branch rows joined with
  a device all-gather. Layer kinds the device partition cannot row-partition yet (mixture-of-heads, value
  experts, sparse indexer and similar) and recurrent mixers are refused by name. `--hybrid-ep N` (experts cut
  inside their expert-parallel group) does run and is proven on CPU ranks. `--ep-dispatch alltoall` runs on the
  device too (route, pack, exchange, grouped compute, combine; proven on the CPU stand-in, compiled for CUDA and
  HIP, not yet run on several cards): shapes it cannot run (latent experts, hot-expert slots, zero experts, a
  sigmoid router, hybrid cuts) are refused at start by name.
* Two devices that share memory (an integrated GPU and the CPU) are budgeted separately; do not list both with a big model.
* One backend that drives one GPU twice (HIP and Vulkan on the same Radeon) is **not** two devices: `--device hip:0,vulkan:0` would put
  two stages on one card. Only list a physical GPU once.

## Process model

One process, one worker thread per rank. Rank 0 is the thread that owns the scheduler, the block manager and sampling; ranks
1..n-1 run `parallel::group::worker_loop`. Every step rank 0 broadcasts a compact descriptor (`parallel::ctx::StepDesc`: token ids,
lengths, block tables, logit rows, image-embedding overrides) over the control group; all ranks then run the same
`RustDecoder::forward_with_hidden` on their share of the model (SPMD) and meet in the collectives. The logits end up on rank 0.
Nothing above the step interface changes: the scheduler, prefix cache, speculative lookup, chunked prefill and the logical KV block
manager do not know about ranks. Physical KV pools are per rank (each rank stores only its KV heads and, with pipeline parallelism, only
its layers).

Rank numbering is stage-major: `rank = stage * tp + tp_rank`, so a tensor-parallel group sits on neighbouring devices. A world is
`tp * pp` ranks. Several nodes: one process per node, `--nnodes/--node-rank/--master-addr/--master-port`; node 0 runs a small TCP store
(`comm::tcp::TcpStore`) where ranks publish their addresses and the NCCL unique id, and the control group runs over a TCP mesh
(`SocketFabric`).

The audit that preceded the device work (2026-10-30): the shard slicing, the communicators, the step descriptor, the CPU decoder with
tensor / pipeline / expert parallelism and the self test existed; `RustDecoder::load` did not call `parallel::load_main` (the flags
were parsed and ignored), the layer ranges were an even split, every stage allocated the KV cache of all layers, the memory planner knew
one device, and the GPU forward pass knew neither stages nor collectives. All of that is now done as described in the first section; the
text below is the design of the underlying parts.

## Flags

| Flag | Meaning |
| --- | --- |
| `--device A,B,C` | Two or more devices (`cuda:0`, `vulkan:1`, `hip:0`, `cpu`, ...; each once, no `auto`, no NPU/TPU): the model is split over them. One pipeline stage per device unless `--tensor-parallel` groups them. |
| `--tensor-parallel N`, `--tensor-parallel-size N`, `-tp N` | Tensor-parallel group size (default 1). With `--device A,B,..`, N devices of one backend form a group. `auto`: for identical CUDA or HIP cards with NCCL / RCCL installed, the planner picks tensor-parallel size, pipeline stages and expert parallelism from the model's shape and the cards' memory (the choice is logged; `fllm-rs plan-cluster` shows the reasoning); otherwise 1 = layer split. |
| `--tensor-split 3,1` | Relative share of the weights per listed device; replaces the speed estimates of the planner. |
| `--pipeline-parallel-size M`, `-pp M` | Pipeline stages (default 1). World size = N x M. |
| `--expert-parallel` (`--enable-expert-parallel`) | Distribute the experts of MoE layers over the tensor-parallel group instead of splitting every expert. |
| `--ep-dispatch allreduce\|alltoall` | Expert-parallel combine: sum partial outputs (default) or dispatch tokens to expert owners with an all-to-all. The choice is printed at group start from the traffic model (`2·(n−1)/n·T·H·4` bytes all-reduce vs `2·(n−1)/n·T·used·H·4` all-to-all); `--ep-dispatch` still selects the implemented path. |
| `--expert-rebalance` | EPLB: count router decisions between steps and, from a window of at least 1024 routed tokens, plan a fresh expert placement (with replicas of hot experts in spare slots) and move whole experts to it between steps. Needs `--expert-parallel --ep-dispatch alltoall` (whole experts); hybrid cuts, latent experts and uploaded device expert pools are refused by name. Tokens are unchanged. |
| `--devices 0,1,2,3` | Device ordinals of this node's ranks of the one backend `--device` names (default: the first N visible). `--device A,B,C` is the general form. |
| `--distributed-backend nccl\|p2p\|local` | Traffic between devices (default: NCCL when libnccl is found, else p2p; `local` on the CPU). |
| `--nnodes N --node-rank R --master-addr HOST --master-port P` | Multi-node rendezvous. Node 0 serves HTTP; every other node loads its ranks, prints that it waits for the first node, has no HTTP server and exits when node 0 ends the run. Start the same command on every node, changing `--node-rank` (and `--devices` if the GPUs differ). |
| `--pipeline-microbatches K` | Micro-batches per pipeline step (default: one per stage, split by sequence). |
| `FLLM_VOCAB_PARALLEL_EMBED=1` | Split the embedding table by vocabulary rows (off: the table is memory-mapped and shared by all ranks anyway). |
| `FLLM_COMM_TIMEOUT_SECS` | How long a rank waits for a message before it reports a dead peer (default 600). |
| `FLLM_NCCL_PATH`, `FLLM_RCCL_PATH` | Path of `libnccl.so.2` (CUDA builds) or `librccl.so.1` (HIP builds) when it is not in the loader path. |
| `FLLM_HOST_ALLREDUCE=1` | Reduce through host memory as before (two device-to-host-to-device copies per layer) instead of the device-pointer collective. For comparisons and as an escape hatch. |
| `FLLM_CUSTOM_ALLREDUCE=1`, `FLLM_CUSTOM_ALLREDUCE_MAX_BYTES` | Use the one-shot all-reduce kernel for messages up to this size (default 1 MiB) when every rank can reach every other by peer access; larger messages go to NCCL / RCCL. Off by default until it has been measured on a multi-GPU machine. |
| `FLLM_ALLOW_SHARED_DEVICE=1` | Allow `--devices 0,0`: several ranks on one GPU. A test setup for the sharded forward pass on a machine with one GPU, never faster. Works with the host reduction; with a device reduction that waits for the other rank (the one-shot kernel) it can deadlock (not diagnosed; most likely allocations of one rank synchronize the whole device). |

## Per-pass choices and recurrent state on a group (audit)

The leader sets several choices per call or per thread; every rank must run the same pass, so the descriptor carries them
(`parallel::ctx::StepDesc`, applied in `worker_loop`):

* **Batch-invariant kernels** (`BatchInvariant` guard, entered by the runtime for draft verification and accepted-prefix
  replays): carried as `batch_invariant`; every rank enters the guard for that pass. Without it the later stages verified with
  the prompt kernels and a layer split with speculation wrote other text than without (measured on Qwen2.5-0.5B: 2 of 4 texts differed with suffix speculation on two stages, 4 of 4 equal with the guard forced everywhere).
* **Row positions3, DeepStack features, visible lengths, layer tap**: carried in the descriptor and applied on each rank's
  decoder before its pass.
* **Greedy ids, device sampling, ahead-of-time launch** (`request_greedy_ids`, `request_device_sample`, `request_ahead`):
  not carried. They steer single-device device steps, which are refused with parallelism (errors in `par_forward` /
  `ahead_kind` require a plain decode on one decoder); the leader's request is dropped by `clear_ahead_request` after every
  pass, so no worker state depends on it. Harmless by refusal.

The descriptor fields are mandatory on the wire (protocol 2): a descriptor that ends after the overrides is an older build's
and is refused in decode — plain kernels on one stage are exactly the fault above, so there is no safe fallback for a mixed
group. Ranks therefore exchange a protocol number and their stage capabilities once at start-up (`ParCtx::exchange_start`);
different builds refuse each other there with one sentence instead of desynchronising mid-run.

Recurrent state is group business, decided from the exchanged capabilities, never from the leader's own layers: `any_recurrent`
(some stage holds recurrent layers) decides whether a verify pass snapshots at all, `all_checkpoints` (every stage can leave
per-token step checkpoints at once) decides whether the pass copies at the accepted lengths instead. Snapshot, restore,
checkpoint and release ride the control channel (`StateOp`) and each rank keeps its own snapshot locally; the state bytes never
travel. A rank without the checkpoint copy at the accepted length answers `false` to the leader, which aborts the group with an
error — a partial rollback would be a wrong state. `Restore` with a held `None` snapshot is right only on a rank without recurrent
layers; a recurrent rank whose state is missing at that point errors (leader) or
aborts the group (worker) — after the verify pass, putting back nothing would
silently keep a wrong state. Held snapshots are released on finish, cancel and preemption cleanup on every rank.

Every place that saves, restores or copies a sequence's KV or recurrent state, audited for a split model (the leader's
decoder methods alone would see the first stage only, so each row is either group-wide or refused):

| Caller | On a split model | How |
|---|---|---|
| Verify snapshot / restore / step checkpoints / release | yes | `StateOp` on every rank (above) |
| Shared-prefix snapshot + restore (several prompts with one start) | yes | `SnapshotState`/`RestoreState` group ops; each rank keeps its copy |
| State checkpoints to the disk tier (take + restore) | refused | the checkpoint bytes live on one stage; sequences read their prompt in full instead |
| Prefix cache hits (block numbers only) | yes | a hit claims block numbers; every rank computed its own KV under the same numbers and keeps it. Recurrent models read in full (no state checkpoints on a group, so no reuse) |
| Disk/memory tier: spill, reload, prefetch, warm-up, pin restore | refused | these move block *bytes* through the leader's buffers only; gated off on a split model (the tier stays configured but idle) |
| Fork / `n > 1` copies (incl. beams, which fork) | refused | the copied tail block would come from the first stage only |
| Swap preemption (export/import blocks) | refused | same reason; preempted sequences are recomputed |
| Disaggregated KV export/import (`kv_export_prompt`, `kv_import_chain`) | refused | same reason, with a clear error |
| Slots save/restore | yes | records the prompt text; the restore recomputes by ordinary passes, which every stage runs together |
| Draft model snapshot/restore | yes | the draft decoder is a separate single decoder, never sharded |
| Context shift | n/a | there is no context-shift feature |

Features beside the step interface, audited for a parallel group (each row is what the group does today; a feature that
cannot run is refused by name at enable time or stays off with a printed reason, never answered from one stage):

| Feature | In a group | Why |
|---|---|---|
| Lookup (n-gram) speculation | runs | it proposes tokens from the leader's sequence history; verification is an ordinary parallel step |
| Draft model / MTP / suffix / speculative head / DSpine | refused at enable | their per-token state lives on the leader's decoder only; the workers would verify a different stream |
| CUDA graphs, device sampling, ahead launch | off | a stage hands FP32 activations over; the graph/sampler steers single-device steps (`par_forward` refuses them) |
| LoRA adapters (slot-LoRA) | refused as unsupported | the slot projections are cut per rank; no adapter is applied in a group today (merging an adapter into the base model works: `fllm-rs merge-lora`) |
| KV swap preemption, disk/memory tier | off (printed) | block bytes live per stage; preempted sequences recompute, the in-memory prefix cache still applies |
| Vision towers / image embeddings | runs (leader-side) | the tower encodes on the leader; embeddings ride the step descriptor (`overrides`) to every rank. Media row settings (`positions3`/DeepStack) are refused under attention DP |
| Elastic VRAM resize | refused | each rank owns its slot pool and free figure; a leader-only resize would desynchronise the pools |
| Structured output (grammar, `response_format`, tool grammars) | runs (leader-side) | the grammar masks logits on the leader after the group step; nothing about it is sharded |

The values of layer 0 of an RWKV-7 pass feed the value residual of every later layer, so in a split they travel with the
hand-off (`any_rwkv7` from the same exchange): the first stage sends them after the activations, later stages seed their
buffer from the wire. Every other model sends no extra message — the hand-off is exactly the activations, as before.

A failed step on any rank aborts the group: the leader's step fails with a comm error (it never hangs waiting for a rank that
looped on), the requests in flight fail with that error, `/health` and `/ready` turn red at once with `Retry-After`, new
requests are refused at once with 503 (the same cause named), and the leader relaunches the group in-process under a fresh
attempt identity: the follower is started again (by hand or by an outer supervisor) and rejoins the attempt the leader
publishes in its rendezvous store, in any start order, and the same server answers again with the same text (the prefix
cache is cleared at the relaunch, because the relaunched ranks' KV memory is empty). Every start mints a new attempt
identity from a counter that lives for the life of the leader process (recorded in the store, so a restarted leader
continues it instead of repeating numbers), and the previous attempt is closed and its published addresses deleted
before the new one is visible, so no rank can ever read the address of a dead listener. Every rendezvous wait
(address wait, connect retry, accept poll) re-reads the published attempt at least once a second and ends when the
attempt moves on or is closed, so a start never outlives the attempt it joined for. A shutdown (Ctrl-C / SIGTERM) during
the restart ends the server within seconds instead of waiting for a missing node. Only when the restart budget
(`FLLM_PAR_RESTARTS`) for this node's own ranks is spent does the process end, so an outer supervisor can take over. Between steps there is no deadline at all: a worker waits for its next step or state operation however
long that takes (idle server, paused stream, unload), ended only by the stop message at shutdown, an abort, or a disconnect.
The receive deadline (`FLLM_COMM_TIMEOUT_SECS`, 600 s by default) applies inside a step, where a message is owed at once.
Socket connections carry TCP keepalive (30 s idle, three probes) so a peer machine that dies without closing is noticed and
ends the wait instead of hanging it forever; measured with a 5 s deadline and 9 s idle, the fixed server answers normally
afterwards and still ends at once on SIGTERM, while the build before answered HTTP 500 with `/health` still "ok". Before this, a recurrent model on two stages with suffix speculation hung forever (LFM2-350M measured:
no answer, SIGTERM did not end the server) and the server could answer "ok" with a dead group.

What the clients see after such a failure (measured with a hook that fails one worker step on a running two-stage server):
the request in flight fails (HTTP 500 with the comm error as the message; a request sent after the failure is refused with
503 before it starts), `/health` and `/ready` answer 503 from that moment, and — with the follower started again — the
process exits by itself only when the supervised restart budget is spent; while the group is relaunched the same server
keeps answering 503 and then serves again on its own (measured with the two-node probe: kill node 1 under load, start it
again, the old server answers 200 with the same text). The desktop app does not restart a dead sidecar
by itself: it polls the sidecar (`try_wait`) and its probes see the port go quiet, so the user gets the "no server" screen and
starts it again from there (the Windows build starts the sidecar the same way, without a console window). A plain
`fllm-rs serve` under a supervisor (systemd, a shell script) is restarted by that supervisor as usual.

The group launcher itself restarts the group in-process (`parallel::group::run_supervised`, backoff
`FLLM_PAR_RESTART_BACKOFF_MS`, at most `FLLM_PAR_RESTARTS` restarts of complete groups that then died, under a fresh
attempt identity each time; the leader publishes each attempt in its rendezvous store, so a follower that is started again joins exactly
the attempt the leader waits in). A rendezvous that times out because a node is missing does not count against the limit:
the leader waits in state 503 for the node (without a limit unless `FLLM_PAR_RENDEZVOUS_SECS` is set), and a permanent
refusal (a different model file, another layout or build) ends the follower at once with the named cause instead of
scanning on. The restart budget counts consecutive failures of this node's own ranks (their step failed, their
device was lost, their load failed): a loss because a named other rank is unreachable or aborted counts nothing
and waits nothing, however often the other rank is lost again (a node in a crash loop is named in the leader's
log and in `/health`, with how often it was lost, and the survivors follow the leader at once). The counter
resets only after a complete group stayed healthy for ten minutes (`FLLM_PAR_HEALTHY_RESET_SECS`), measured
from the moment the group completed; waiting for a missing node is not health. A requested shutdown while the group is away (Ctrl-C / SIGTERM) ends the leader at once with exit
code 0 and one plain line; the followers, whose leader process is gone, lose their group, fail to reach its store
and follow it again as never-joined rounds (which cost no restart budget) until an outer supervisor stops them or
a new leader answers on the same store port. A follower that is told cleanly that the leader ended the run exits
with code 0; one that gives up (a permanent refusal, or the joined-failure budget spent) exits with code 1.

### Ports and the network between the nodes

A multi-node run opens these TCP ports, and only while it runs:

| Port | Who listens | On which address | For how long |
|---|---|---|---|
| `--master-port` (the rendezvous store) | node 0 only | all local addresses (`0.0.0.0`); only `--master-addr` when `FLLM_NODE_ADDR` on node 0 names the same address | the life of the leader process; the store is kept across relaunches so a follower started again finds the published attempt under one fixed name |
| the mesh listeners (one per local rank, ephemeral ports) | every node | the address the node publishes for itself: `FLLM_NODE_ADDR` when set, else the address of its connection to the store | only while that attempt's mesh is forming; the listened port is published in the store so the other ranks can dial it |
| the HTTP port (`--port`, node 0 only) | node 0 | `--host` (default `0.0.0.0`) | the life of the process |

The traffic between the nodes is plain TCP: **no encryption and no key**.
Anyone who can reach the mesh or store ports can read the activations and
the step descriptors, and can write to the store. Run a cluster only on a
network you trust (a private LAN, a VPN, a WireGuard tunnel), and never
expose these ports to the internet. A stranger that merely connects (a
port scan, a monitoring check, a load balancer probe) ends only its own
connection: the hello carries a magic word, the attempt identity and the
protocol, a wrong hello is closed, and the rendezvous goes on; at most
one log line a second names the refused connections.

To keep the cluster traffic on one interface, set `FLLM_NODE_ADDR` to that
interface's address on every node: the mesh listeners then bind there
instead of all addresses, and the node publishes that address for the
others to dial. On node 0 give the same address as `--master-addr` too (the
same spelling): the store then listens on that address only. When the two
differ, the store answers on all interfaces of node 0, because followers may
dial another of its addresses; restrict the port with a firewall then.

## Tensor parallelism

* **Attention**: heads are split; with fewer KV heads than ranks (GQA/MQA) each KV head is replicated on `tp / kv_heads` ranks and every
  rank caches one head (`parallel::plan::attention_split`). Q/K/V are column-parallel (rows split), the output projection is row-parallel
  (columns split) and followed by an all-reduce. The query/key norms (per head), RoPE and the attention sinks are per rank.
* **Feed-forward**: gate and up are column-parallel, down is row-parallel, one all-reduce per layer. The bias of a row-parallel
  projection is added by rank 0 only.
* **Vocabulary**: the output head is split by vocabulary rows (padded to equal chunks); the logits are all-gathered
  (`par_head_gather`). `par_argmax` finds the greedy token from the slices without moving the logits.
* **Norms** are replicated. Each rank loads **only its shard**: row cuts of block formats are zero-copy views of the memory-mapped file,
  column cuts gather one byte range per row (only the bytes the rank keeps are copied). Layers are cut right after they are loaded, so
  only one layer's unsplit data is alive at a time.
* **Not split** (error with the advice to use `--pipeline-parallel-size`): multi-head latent attention, DeltaNet, Mamba, short
  convolution, value experts, latent MoE, a query/key norm over all heads.

### Quantized layouts (`parallel::shard`)

`ShardSpec { dim, start, len }` cuts a tensor along `Rows` (output features) or `Cols` (input features). A column cut has to start and
end on a quantization block: QK_K = 256 for the K-quants and IQ formats, 32 for Q4_0..Q8_0/IQ4_NL/MXFP4, 64 for NVFP4, the group size
(32/64/128) for Q4Z/Q4ZP. On GPUs the Marlin formats (Q4_K, Q4Z) additionally need tiles of 16 x 64 (K multiple of 16, N multiple of 64).
FP8M keeps its per-row scales with the rows; block-wise FP8 (`FP8B`) cannot be cut (the tile scales follow the codes of the whole matrix; pipeline and expert parallelism work); NVFP4 keeps its per-tensor scale (a per-expert scale vector is cut with
`shard_expert_scales`); a GPTQ tensor with activation order (Q4ZP) can be cut by columns only when its permutation stays inside the cut,
otherwise the error says so and suggests `desc_act=false` or pipeline parallelism. When the sizes do not work the server stops before
loading with a message such as

```
this model cannot run with tensor-parallel 8 x pipeline-parallel 1 = 8 ranks:
  - blk.0.ffn_down_exps.weight: input width 1024 split 8 ways is 128 values per rank, which is not a multiple of the 256-value
    block/tile of this format; sizes that work for this tensor: 1, 2, 4
```

Unit tests reassemble the shards of 31 formats and compare them value for value (bit for bit) with the unsharded tensor.

### Which tensor-parallel sizes fit common models

The head counts allow every divisor of the query heads that divides the KV heads or is a multiple of them. The block size of the
weight format then removes sizes (Q4_K: the input width of every row-parallel tensor divided by N must be a multiple of 256).

| Model | heads / KV heads | N that divide the heads | Q4_K row-parallel widths | Q4_K sizes |
| --- | --- | --- | --- | --- |
| Llama-3.x 8B | 32 / 8 | 1 2 4 8 16 32 | 4096, 14336 | 1 2 4 8 |
| Llama-3.x 70B | 64 / 8 | 1 2 4 8 16 32 64 | 8192, 28672 | 1 2 4 8 16 |
| Mistral 7B | 32 / 8 | 1 2 4 8 16 32 | 4096, 14336 | 1 2 4 8 |
| Qwen2.5 7B | 28 / 4 | 1 2 4 | 3584, 18944 | 1 2 |
| Qwen3 32B | 64 / 8 | 1 2 4 8 16 32 64 | 8192, 25600 | 1 2 4 8 (25600 = 100 x 256) |
| Qwen3-30B-A3B (MoE) | 32 / 4 | 1 2 4 8 16 32 | experts 768 wide | 1 (use `--expert-parallel` for the experts) |

Q8_0 and the float formats only need multiples of 32 and divide almost everywhere. The server prints the exact list for the tensor
that fails.

### Memory per device

Per rank: weights of its layers / `tp` (the K and V projections are replicated when `tp > kv_heads`), KV cache
`layers_in_stage x kv_heads_local x (dk + dv) x bytes per token`, activations of the batch. `--gpu-memory-utilization` applies per
device. `plan::rank_memory` computes the figures from the GGUF index without loading it. The tensor shards of one group are equal, so a
group is limited by its smallest member; put devices of different size into different stages, where the layer split gives the small one
fewer layers (see the first section). The stages of a split run different backends and architectures side by side (tested: Vulkan on
an NVIDIA GPU, Vulkan on an Intel iGPU, the CPU).

## Expert parallelism

With `--expert-parallel` rank `r` of the tensor group loads only experts `ParCtx::expert_range(experts, tp, r)` (contiguous, the first
ranks take the remainder); the others are placeholders that are never executed. The router runs on every rank (same input, same
result). Two combines:

* `allreduce` (default): every rank computes its experts for all tokens, the weighted partial sums are added with the layer's
  all-reduce; the shared expert is split like a dense FFN.
* `alltoall`: every rank owns a block of the tokens, sends `[token, expert, weight, activation]` entries to the ranks that own the chosen
  experts (variable counts: `exchange_counts` then `all_to_all`), receives the results the same way, accumulates per token in ascending
  expert order (bit-compatible with the single-device sum order) and the blocks are all-gathered. The shared expert is replicated.

Without `--expert-parallel` every expert is cut like a dense FFN (gate/up by rows, down by columns) and one all-reduce closes the layer.
Padding to fixed capacities for CUDA-graph capture is not done (the counts are exchanged every step).

## Pipeline parallelism

Contiguous layer ranges per stage (`ParallelConfig::stage_layers`; the first stages take the remainder because the last stage also
computes the logits). Stage 0 owns the embedding, the last stage the output head. Activations go stage to stage with `send`/`recv` of
the pipeline group (ranks with the same tensor index). A step is cut into micro-batches by sequence (rows with the same block table stay
together); stage 0 runs all micro-batches back to back and sends each result on, so the stages overlap. No 1F1B schedule: with `K`
micro-batches and `P` stages the idle fraction per stage is about `(P-1)/(K+P-1)`; a single sequence (decode of one request) has no
overlap at all, the stages simply take turns. Pipeline parallelism pays when the model does not fit one device, tensor parallelism
when it does and latency matters. A stage holds KV only for its own layers (on the host path the buffers are still allocated for all
layers; that waste does not exist on the GPU, where pools are sized per stage). TP x PP works (`world = tp * pp`).

## Communication layer (`comm`)

`Communicator` (host slices of `f32` and control bytes): `all_reduce` (sum), `all_gather`, `reduce_scatter`, `broadcast`,
`all_to_all` with variable splits and `exchange_counts`, `send`/`recv`, `barrier`, `broadcast_bytes`/`send_bytes`/`recv_bytes`,
`split(color, key)`. `DeviceCollectives` (device pointers + stream) carries the same operations on device buffers.

* `LocalComm` / `MeshComm`: threads and queues in host memory. Reductions add in rank order, so every rank gets the same bits. The same
  collectives run over TCP sockets (`SocketFabric`) between nodes.
* `NcclComm` (feature `cuda`): libnccl through `dlopen` (`libnccl.so.2`, `FLLM_NCCL_PATH`); no link-time dependency; when the library is
  missing the error says to install `libnccl2`. Symbols: ncclGetVersion, ncclGetUniqueId, ncclCommInitRank, ncclCommDestroy,
  ncclAllReduce, ncclAllGather, ncclReduceScatter, ncclBroadcast, ncclSend, ncclRecv, ncclGroupStart/End, ncclGetErrorString.
  NCCL calls are stream-ordered and can be captured in CUDA graphs. Host-slice operations stage through a device buffer.
* `P2pComm` (`--distributed-backend p2p`, no NCCL needed): host-memory collectives plus a device-pointer all-reduce built on the one-shot
  kernel below. Its earlier version (cudaMemcpyPeerAsync copies; it sent device addresses as `f32` and let ranks read buffers that others
  were still writing) was replaced; the other device collectives (all-gather, reduce-scatter, all-to-all, send/recv) exist only in
  `NcclComm` and report so here.
* **One-shot custom all-reduce** (`comm/oneshot.rs`, `fllm_comm_ar_oneshot`): every rank stages its input in a buffer all peers can read,
  signals them with 64-bit epoch flags, waits for their flags and sums all staged inputs itself in rank order (bit-identical on every rank), in
  one kernel launch of up to 8 blocks; two alternating staging halves make a closing barrier unnecessary. f32, f16, bf16. For decode-sized
  messages it avoids the latency of a ring; larger ones use NCCL / RCCL. Verified: `selftest-comm` runs 55 exact checks per rank with 1, 2, 4
  and 8 ranks that share GPU 0 of an RTX 2000 Ada (the protocol and the kernel run for real; peer access between different GPUs and the speed are
  not covered), and the kernel compiles for gfx942, gfx950, gfx1100. The two-shot variant and the fusion with the residual add and RMSNorm
  are not built.
* **Device-pointer reductions.** The row-parallel projections of the device forward pass call `Stream::device_all_reduce`: the collective is
  enqueued on the compute stream behind the deferred work of that stream (fused adds, norms, GLU), with the activation type of the stream
  (f32, f16, bf16); no copy through host memory. A backend or communicator without device collectives keeps the host path, and
  `FLLM_HOST_ALLREDUCE=1` forces it. The older host path made a tensor-parallel group over PCIe slower than a layer split for a single
  sequence (measured: 20 to 23 tok/s tensor-parallel against 27 to 35 layer-split on the NVIDIA + Intel pair, Vulkan devices, host path);
  the device path has not been measured against it on several GPUs.
* **RCCL.** In a HIP build `NcclLib` opens `librccl.so.1` (or `rccl.dll`, or `FLLM_RCCL_PATH`) instead of `libnccl.so.2`; RCCL has the same
  API, so the communicator is the same code. `comm_kernels.cu` is built by `hipcc` (peer access, topology queries, the one-shot kernel; the
  flag memory comes from `hipExtMallocWithFlags(hipDeviceMallocUncached)` as in the vLLM ROCm all-reduce). Compiled for gfx942 / gfx950 /
  gfx1100 and linked into the engine in the ROCm 7 image; **never run on an AMD GPU**.

## Status

| Part | State |
| --- | --- |
| Shard slicing for 31 weight layouts, split-size errors | implemented, unit-tested on the host |
| `LocalComm`, TCP store + socket mesh, step descriptor | implemented, unit-tested on the host (loopback sockets, 4 ranks) |
| Tensor parallelism on the CPU decoder (dense, GQA/MQA, Qwen QK-norm and bias, Gemma-2 window/soft-cap/tied head, Q4_K, Q8_0, NVFP4, Q4Z, Q4ZP, F16, F32) | implemented, `cargo test` + `selftest-parallel` |
| Pipeline parallelism with micro-batches, TP x PP | implemented, bit-identical to the single-device run |
| Expert parallelism (allreduce and alltoall), TP-split experts, shared expert | implemented, tested |
| `NcclComm`, `comm_kernels.cu`, peer matrix | compiles (feature `cuda`, nvcc sm_75..120); never run on a GPU (L0) |
| `selftest-comm` GPU part | compiles; to be run by hand on a multi-GPU box |
| Device forward pass (any backend) with pipeline stages and tensor shards, host-staged hand-over and all-reduce | implemented; tested with the CPU backend as the device and run on Vulkan (NVIDIA + Intel iGPU) and the CPU |
| CUDA in a split | the same code path; run on one RTX 2000 Ada as a stage next to the CPU and next to a wgpu stage (measured tables above); not on several CUDA cards |
| HIP / Metal / SYCL in a split | the same code path; **not run** |
| NCCL / peer-to-peer all-reduce between several CUDA cards from the device forward pass | wired (device-pointer collective on the compute stream); NCCL ran with one rank, the one-shot reducer ran in `selftest-comm` with ranks sharing one GPU; a real model hung in repeated runs of that shared-GPU arrangement; **between several cards never run** |
| RCCL on AMD GPUs | same code as NCCL, `dlopen` of `librccl.so.1`; compiled for gfx942 / gfx950 / gfx1100, **never run** |
| Custom all-reduce | one-shot kernel (L1 on one GPU, off by default); the two-shot form (reduce-scatter + all-gather) runs in the group sums when the buffer divides by the group size; fused add + RMSNorm **not done** |
| CUDA graphs with collectives | **not done** (graphs stay off in a group) |
| Device all-to-all for the expert dispatch | **runs** (`--ep-dispatch alltoall`): route, pack, exchange, grouped compute and combine as device all-to-alls, proven on the CPU stand-in with recorded calls (zero activation host copies asserted), compiled for CUDA sm_75_80_90_120 and HIP gfx942/gfx950/gfx1100, not yet run on several cards; unfit shapes (latent, slots, zero experts, sigmoid router, hybrid) refused at start by name; a layer whose grouped kernels are not available on the device runs the dispatch on the host instead |
| Expert load balancing | runtime built (`--expert-rebalance`, `parallel/eplb.rs` planner + counted window): whole experts move between steps with replicas for hot experts, tokens unchanged, proven on CPU ranks; hybrid/latent/device-pool shapes refused by name |
| Planner for a node of identical GPUs | `fllm-rs plan-cluster`, `--tensor-parallel auto` (`parallel/cluster_plan.rs`), unit-tested; estimates are a roofline, not measurements |
| Disaggregated prefill / decode | prefix-chain transfer, `fllm-router --prefill ... --decode ...`; tested with the CPU runtime, see [datacenter-gap.md](datacenter-gap.md) |
| Multi-node data plane | rendezvous, control mesh and headless follower nodes implemented and tested with local processes on the CPU stand-in; no NCCL multi-node run |
| Memory planner per device | `backend::memory::plan_pipeline` / `parallel::split` (layers in proportion to memory and speed, shared KV pool), used by the server, `fllm-rs devices --split` and the log |
| Distributed greedy sampling on the GPU | `par_argmax` implemented for host logits; not connected to `argmax_rows`; the logits of a split come to the host |

Honest note on the numbers: pipeline-parallel runs reproduce the single-device logits **bit for bit**; tensor-parallel runs differ by
the order in which partial sums are added. At the level of one projection the difference is 1e-7 (relative L2, all 31 formats, row
shards exactly 0). Through a whole network the float recipes show 1.5e-4 (Gemma-2 F32) and 5e-4 (F16 weights), the quantized recipes
2e-3 .. 2e-2: a tiny difference in a sum can flip the rounding of the next layer's 8-bit activation quantization. The tests therefore
allow 1e-3 for float and 2e-2 for quantized recipes (not the 1e-4 asked for). Greedy generations of 16 tokens are identical in every
layout of the matrix.

**Known open defect**: the `qwen2-q4z` recipe (Q4Z group 128 with attention biases) gives wrong results at tensor-parallel sizes 4 and 8
(TP 2 and pipeline layouts are exact). The same recipe without biases, or with group size 32, passes (see the diagnostic test
`qwen2_q4z_variants_localise_the_tp4_failure`); the slicing itself is verified for all formats with a bias. The matrix keeps this recipe
at TP <= 2 until the cause is found.

### MTP in a group: what is missing, and what DeepSeek loses without it

MTP (multi-token prediction: the NextN block drafts the next tokens and the trunk verifies them in one wide step) is refused
in a parallel group today (`--speculative mtp` with `--tensor-parallel` / `--pipeline-parallel-size` fails at enable with the
reason; the table above says the same). The refusal is honest, but it is a real loss for DeepSeek V3 (`fllm-rs plan-cluster
--model deepseek-v3 --gpu mi355x --gpus 8`): the planner's best layout for 8x MI355X (attention data parallelism x8 with expert
parallelism, FP8) estimates a decode step of about 25 ms at batch 1 (about 40 tok/s) and about 2.2 ms of step time per token at
batch 64 (about 29,000 tok/s node-wide). MTP with a measured acceptance of about 2.5 tokens per verification would cut the
batch-1 step to roughly one verification for those same tokens: about 100 tok/s instead of 40, a factor of about 2.5 at low
batch (where the step is weight-bandwidth bound and one wide verification reads the weights once for several tokens). At batch
64 the gain is smaller, because the step is already wide; the planner does not model speculation, so these are roofline
arithmetic from its step estimate, not measurements.

What is missing to run it, in order:

1. The NextN block's weights are not sharded: the block is one full layer on the leader's decoder only
   (`RustDecoder::load_layers_ex_req` refuses `par` with an MTP prefix). It must load sharded like every other layer
   (tensor-parallel cuts of its attention and FFN, or a pipeline stage slot), and its KV and recurrent state must live on
   the ranks that hold its layers, with the same block numbers as the trunk they verify.
2. The draft step itself: the leader proposes draft tokens by running the NextN block on the hidden states of the last
   trunk step. The capture of those hidden rows already rides the step descriptor (`decoder_shard.rs`, "the last stage
   fills it"), so a group can serve an MTP draft step; what is missing is the chained draft loop (draft token k feeds
   draft step k+1 on every rank) and the verification step that takes depth+1 rows through the trunk in one pass.
3. Rollback of the rejected draft tokens' KV on every rank (the trunk blocks they wrote must be freed or overwritten on
   all ranks together), and the prefix-cache accounting for blocks a rejected draft filled.
4. The planner's step estimate needs a speculation term (accepted tokens per verification) so `plan-cluster` can rank an
   MTP layout against a plain one instead of quoting the plain step time.

Until then a group runs without MTP and says so at enable; lookup (n-gram) speculation, which proposes from the leader's
own token history and verifies with an ordinary parallel step, is the only speculation a group accepts.

## Verification

```
cargo test --release -p fllm-engine --lib parallel:: comm::      # the matrix below, on any machine
fllm-rs selftest-parallel --all                                   # same matrix, prints one line per layout
fllm-rs selftest-parallel --tp 2 --pp 1 --case llama-q4k          # one layout
fllm-rs selftest-parallel --tp 4 --model some.gguf                # a real model (CPU, needs RAM for one copy of the mapped file)
fllm-rs selftest-comm                                             # collectives, exact results; NCCL / RCCL part on a GPU build, one-shot kernel, >= 2 GPUs for the multi-rank part
fllm-rs plan-cluster --model deepseek-v3 --gpu mi355x --gpus 8   # what the planner would choose for a node
```

Matrix: Llama-style Q4_K (TP 2/4/8, PP 2/4, TP2xPP2, vocab-parallel embedding), Qwen3 Q8_0, Qwen2 Q4Z with bias, Gemma-2 F32
(sliding window, soft-capping, tied head), NVFP4, GPTQ with activation order (Q4ZP), F16, and two MoE models (Q4_K experts, F32 experts
with a shared expert) with TP-split experts and expert parallelism in both combine modes. Each run feeds two sequences (one prefilled in
two chunks), then 16 greedy decode steps, and compares the logits of every step and the generated tokens with the single-device decoder.

## Running the GPU checks on a rented box

Google Colab has no multi-GPU runtime. Rent any machine with two or more NVIDIA GPUs (for example 2 x A100 or 2 x H100 on a GPU cloud
that gives you a shell), then:

```
nvidia-smi topo -m                                   # NVLink (NV#) or PCIe (PIX/PHB/SYS)
sudo apt-get update && sudo apt-get install -y libnccl2   # needs NVIDIA's CUDA apt repository (preinstalled on most GPU images)
git clone https://github.com/Marco-Lu2508/fLLM && cd fLLM
FLLM_CUDA_ARCHS=80 cargo build --release --features cuda        # 90 for H100, 89 for L40S/RTX 4090, 120 for Blackwell
./target/release/fllm-rs selftest-comm
```

Expected output (2 GPUs):

```
PASS  local (2 ranks): 6 collective checks per rank, exact
PASS  local (4 ranks): 6 collective checks per rank, exact
PASS  local (8 ranks): 6 collective checks per rank, exact
nccl 2.x.y on 2 GPUs
PASS  nccl host slices (6 checks per rank) and device buffers (3 checks per rank) on 2 GPUs
```

With one GPU or without libnccl the NCCL line reads `SKIP  nccl: ...` with the reason. A failure prints the collective, the element and
the expected value. Please send the output of `nvidia-smi topo -m` together with it.
