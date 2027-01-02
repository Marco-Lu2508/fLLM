#!/usr/bin/env bash
# Job script for a single-card machine (a T4): everything about device attention data parallelism that ONE
# card can prove, plus the planner numbers for the 8-card case. Run it on the card machine after a build
# with the cuda feature:
#
#   FLLM_CUDA_ARCHS=75 cargo build --release --locked --features cuda
#   scripts/cluster-dp-t4.sh [path-to-fllm-rs] [path-to-tiny-model.gguf]
#
# What it runs:
#   1. `selftest-comm --ranks 2 --require-device 1 --cards 1`: two in-process ranks on the one card through
#      the one-shot peer path; refuses unless the card took part (exit code is the verdict).
#   2. The device-DP proof test (`device_attention_dp_partitions_forty_random_requests`: 40 requests over
#      tp4/dp2 and tp8/dp8 on the recording stand-in; tokens equal to the single-rank run, replica rows and
#      KV blocks partition exactly, branch gather arrives as recorded device all-gathers). This is the same
#      test CI runs; on the T4 it runs against the cuda-feature build (CPU stand-in backend, CUDA code
#      compiled in).
#   3. `plan-cluster` for deepseek-v3 on 8x mi355x, with and without --enable-attention-dp 8: the estimate
#      side by side (weights per rank, KV bytes, bottleneck), so the DP win (latent KV once per replica
#      segment instead of eight times) is a printed number, not a claim.
#
# What it does NOT prove, stated plainly: two CUDA ranks sharing one ordinal through NcclComm/one-shot.
# The serve path refuses a duplicated device (`--device` lists a device twice, devices.rs) and the
# in-process test drives the recording stand-in, so the on-card DP run over several cards still needs the
# 8-card node (scripts/cluster-check.sh step 4). This script never reports more than it ran.
set -u
BIN="${1:-fllm-rs}"
export FLLM_CUDA_ARCHS="${FLLM_CUDA_ARCHS:-75}"
fail=0
step() { echo "== $* =="; }

step "1. one-shot collectives on the one card (2 ranks, card demanded)"
if "$BIN" selftest-comm --ranks 2 --cards 1 --require-device 1; then
  echo "PASS: the card took part in the two-rank one-shot checks"
else
  echo "FAIL: the card did not take part (see above)"; fail=1
fi

step "2. device attention DP partition proof (40 requests, tp4/dp2 and tp8/dp8)"
# The test binary is the lib test harness of this build; when only the fllm-rs binary is at hand, this step
# is reported as not run instead of being faked.
if cargo test --locked -p fllm-engine --lib --features cuda -- parallel::selftest::tests::device_attention_dp_partitions_forty_random_requests --exact --nocapture 2>&1 | tail -5 | grep -q "1 passed"; then
  echo "PASS: tokens equal, rows/KV partition exactly, device all-gathers recorded"
else
  echo "FAIL (or no test harness in this build): see cargo output above"; fail=1
fi

step "3. plan-cluster: deepseek-v3 on 8x mi355x, tensor-parallel vs attention-DP layout"
"$BIN" plan-cluster --model deepseek-v3 --gpu mi355x --gpus 8 --tensor-parallel 8 || true
"$BIN" plan-cluster --model deepseek-v3 --gpu mi355x --gpus 8 --enable-attention-dp 8 --expert-parallel || true

if [ "$fail" = 1 ]; then echo "cluster-dp-t4: FAIL"; exit 1; fi
echo "cluster-dp-t4: PASS (steps 1-2 ran; step 3 is the printed estimate)"
