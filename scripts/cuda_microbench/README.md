# CUDA micro-benchmarks

Standalone benchmarks that include one kernel file of `rust/engine/cuda` directly and stub the few symbols it needs, so a tile or stage configuration can be
compared on a real GPU in minutes instead of through a full engine build (a Colab T4 has `nvcc` and `ncu`).

```bash
cd rust/engine/cuda
nvcc -arch=sm_75 -O3 -std=c++17 -I. -w ../../../scripts/cuda_microbench/bench_q4k.cu -o /tmp/bench_q4k
/tmp/bench_q4k                       # time per call and GB/s of weights, per shape and batch size
ncu --kernel-name regex:qgemm4k_sb_kernel --launch-skip 4 --launch-count 1 \
    --section SpeedOfLight --section WarpStateStats --section SchedulerStats --section Occupancy /tmp/bench_q4k
```

`bench_q4k.cu` times the Q4_K tensor-core GEMM for 5 to 32 tokens (`qgemm4k.cu`, several tile / stage configurations), the dp4a kernel for 1 to 4 tokens
(`mmvq.cu`) and a pure streaming read of the same weights as the bandwidth ceiling.
