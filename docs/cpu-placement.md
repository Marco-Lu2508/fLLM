# CPU placement: which cores the workers run on

A CPU decode step is a series of short parallel projections. Every step waits for its slowest thread, and the
step is limited by memory bandwidth, so how many workers run matters as much as where: a worker on a slow
efficiency core holds up the fast ones, and two workers on one physical core share its load ports.

`fllm-rs devices` prints the topology, the candidate layouts and the planned worker count. The start report and
`/metrics` name the layout that was chosen (`policy` for the automatic choice, `threads N` for `--threads N`,
`pool-cores ...` for `--pool-cores`, `none` before any choice).

## The layouts

`fllm-rs devices` lists the layouts the topology offers (physical cores, performance classes, NUMA nodes, and
the processors this process may use):

| Layout | Workers |
| --- | --- |
| `policy` | the starting count of `--threads auto` (see [configuration.md](configuration.md)): every fast core, plus three quarters of the efficiency cores, never the low-power ones |
| `all-physical` | one per physical core of the usable classes, spread over the NUMA nodes |
| `fast-only` | only the fastest class (hybrid processors only) |
| `fast-minus-one` | the fastest class minus one core, leaving a fast core to the rest of the system (hybrid only) |

These layouts are **not pinned by default**. The start-up measurement chooses the thread *count* and the workers
float; pinning happens only when the user names cores with `--pool-cores` (or restricts the whole process with
`--pin-cores`). Identical layouts are dropped, so a single-class machine without SMT has one candidate.
Hardware threads that share a core are not an automatic layout: two pinned workers that spin on one core slow each other
down as soon as something else runs. They are used only when the user names the cores (`--pool-cores`) or a count (`--threads`).

## Measurement at start

`--threads auto` (the default) times thread counts from half of the policy value to a quarter above it on the real weights: the
projections of one layer (attention, gate, up, down and the output projection, as the model has them), repeated over the layers
until a pass has read about 96 MB. Only the products are timed, not the short gaps between them. Each count is timed three times in
alternating order and the median decides. The smallest count within 3 % of the fastest wins; a count above the policy value has to be
8 % faster than the best one below it. The measurement takes about 1.7 seconds. When its time runs out it decides from the rounds
that finished, or keeps the policy value when fewer than two did; only a finished measurement is cached.

The workers are not pinned while they are measured, because they are not pinned afterwards either. On Windows with a hybrid processor
the process is restricted to the preferred processors of each count while that count is timed, as it is afterwards.

The answer is cached per CPU model, allowed processors, core counts, container quota, NUMA nodes, weight type
and matrix shape, so a choice measured under one container limit is never reused under another. A cached count
is used only when it still fits the rows and the automatic cap of this start.

## Pinning

With `--pool-cores`, each worker thread is fixed to one of its cores (Linux `sched_setaffinity` for the thread;
Windows `SetThreadSelectedCpuSets` with the CPU set id, which also works past 64 processors in several processor
groups). The spin pool workers are pinned the same way. A failed pin only costs locality; the previous affinity
is kept and a note is printed. `FLLM_NO_PIN=1` always turns pinning off.

Measured on a Core Ultra 5 235U (12 of its 14 logical processors usable, policy 12; Qwen2.5-0.5B, 128 tokens, median of 15 requests
over 5 starts per count), decoding in tokens per second:

| `--threads` | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | 60.8 | 62.1 | 62.5 | 63.1 | 63.6 | 57.9 | 57.1 |
| BF16 | 38.9 | 39.4 | 39.6 | 37.0 | 32.4 | 31.5 | 31.2 |

In 20 starts without a cached answer, `--threads auto` chose 8 (16 times), 9 (3) and 10 (1) for Q4_K_M, all within 2 % of the best
count, and 6 (10 times), 8 (9) and 9 (1) for BF16, of which 19 are within 2 % and one is 7 % below. More than 32 cores, two sockets
and ARM were not measured.

On macOS there is no thread affinity. The workers ask for user-initiated quality of service instead, which keeps
them off the efficiency cores while a step runs; that is a hint, not placement, and the layout then only sets the
thread count.

`--pin-cores` keeps working: it restricts the whole process (Linux: a count, a list or a hex mask; Windows: a
number of logical processors, fast cores first). `--pool-cores` fixes each worker to one core and wins over the
measurement.

## `--pool-cores LIST` and `--aux-cpus LIST`

`--pool-cores 0-7,16-23` fixes one worker per listed core, in order. `--aux-cpus 24,26` keeps every thread that
is not a CPU worker on those processors. A core in both lists is an error. A core that does not exist, or that
this process may not run on (container limits, `taskset`), is an error that names the core and the allowed set.
The lists accept ranges, single cores and steps (`2-14:2`).

When no `--aux-cpus` is given and the workers are pinned, the automatic aux set is the whole cores no worker
uses first, then (only when there is none) the SMT siblings of the worker cores: a sibling shares the core with
a worker and competes for its load ports, while a spare core costs nothing. The HTTP runtime thread takes the
aux set when it starts and its tokio workers inherit that affinity at spawn; the step thread that drives the
pools never takes it, because it computes the step's own share on the pool. The idle-unload thread takes the aux
set the same way. With an aux set the HTTP runtime runs at most as many workers as the set has processors;
without one it keeps the tokio default (one worker per processor), because tokenising runs on those threads.

Thread list of a running server (`--pool-cores 0,2,4 --aux-cpus 1,3`, read from
`/proc/<pid>/task/*/status` after one request; tid, name, `Cpus_allowed_list`):

* the main thread (the step thread) on the full affinity: it drives the step work loop and never takes the aux
  set, because its share of a step would compute on an aux core;
* three rayon workers pinned `0`, `2`, `4` (the decode pool);
* the prefill pool and the spin pools of other sizes float on the full affinity: they are created unpinned and
  only pin when a layout of at least their size was recorded, so with a 3-core `--pool-cores` list they keep the
  full affinity. They are workers, not aux threads, and they do not sit on the aux cores by design, only by the
  scheduler's choice;
* `fllm-http-runtime`, its tokio workers, `fllm-schedule` and `fllm-idle-unload` on `1,3`.

So the aux set holds exactly the non-worker threads the engine creates itself; threads a library creates
without an engine spawn point keep the affinity they inherit (the HTTP runtime thread is the spawn point of its
tokio workers, which is why they inherit the aux set).

## Containers and quotas

The topology is restricted in one place (`detect()` in `cpu_topology.rs`): the processors of the affinity set,
folded with `available_parallelism` (which already contains the cgroup quota and the affinity) and with the quota
itself (`cpu.max` on v2, `cpu.cfs_quota_us` on v1, walking from the process's group to the mount's root). Every
automatic count (the policy, the measured count, the prefill pool, the layouts, the cache key) derives from that
one restricted topology, so a quota of 4 CPUs on a 32-core machine (docker `--cpus 4`, affinity still 32) starts
at most 4 workers, a quota of 12 on this 14-processor host at most 12, and a quota of 0.5 CPUs one. Explicit
`--pool-cores` are not capped by the quota, only validated against the allowed set. Without a quota no automatic
count is lower than the policy or the prefill rule names: the prefill pool uses every logical processor the
limit allows. The planned worker count (`fllm-rs devices`) is the physical cores, minus one for the feeding
thread at 17 or more, with no fixed cap; the automatic choice measures up to the effective limit.

## NUMA

Weights are file mappings. A page sits on the node of the thread that faulted it in. The loader reads the file
from one thread that is not pinned to any node, so every page lands on that thread's node. The worker order
spreads a prefix over the nodes (`interleaved_primary_order`: round robin over the nodes, fastest class first).
The row dispatch is dynamic: `cpu_schedule` claims panels from a shared counter, so any worker may take any row
range of a projection, and no row range is bound to the workers of one node. Interleaving the mapping (`MPOL_INTERLEAVE`) or
copying the hot ranges per node is not built.

## Not measured here, and how to measure it

This build machine is a single-socket container on a Core Ultra 5 235U (10 processors of the fast classes and 2
slower ones under the quota of 12). The following were **not measured** on it, and need the named hardware:

* A two-socket machine (the NUMA split gain): run on a dual-socket box

  ```sh
  # idle, then again with the load program below; compare the two pinned layouts and the policy
  for i in 1 2 3 4 5 6; do
    ./fllm-rs serve --model MODEL.gguf --device cpu --pool-cores 0-15 --port 9001 &
    sleep 2; curl -s localhost:9001/v1/chat/completions -d '{"model":"m","messages":[{"role":"user","content":"Write a long story."}],"max_tokens":256,"temperature":0}' >/dev/null
    kill %1
    ./fllm-rs serve --model MODEL.gguf --device cpu --port 9002 &
    sleep 2; curl -s localhost:9002/v1/chat/completions -d '{"model":"m","messages":[{"role":"user","content":"Write a long story."}],"max_tokens":256,"temperature":0}' >/dev/null
    kill %1
  done
  ```

  Alternating the order (as above) cancels drift; report the median of each arm and the load average beside it.
* Windows (per-thread CPU sets beyond 64 processors): on a machine with more than 64 logical processors, run
  `fllm-rs serve --model MODEL.gguf --device cpu --pool-cores 0-15` and check with Task Manager that the workers
  stay on the named processors; `fllm-rs devices --json` prints the topology and the layouts. `--pool-cores` and
  the parsed topology use the same numbers there (CPU set ids, which usually start at 256, not processor
  numbers).
* macOS (the QoS hint): on Apple silicon, `fllm-rs devices` shows the layouts; the pinning calls are no-ops there
  by design, and only the thread count of the winning layout is used.

A load program that occupies some cores (for the shared-machine check) can be built from any busy loop pinned to a
subset of cores, for example `taskset -c 0-3 stress-ng --cpu 4 --timeout 60s` beside the server runs.
