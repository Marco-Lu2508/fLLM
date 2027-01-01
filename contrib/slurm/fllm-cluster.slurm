#!/bin/bash
# One fLLM cluster job on Slurm: a leader plus workers, one engine per node, the router
# on the leader node (or a login node that can reach the allocations).
#
#   sbatch --nodes=4 --gpus-per-node=8 contrib/slurm/fllm-cluster.slurm
#   squeue; curl http://$(hostname):8080/router/stats
#
#SBATCH --job-name=fllm-cluster
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --output=fllm-%j.out

set -euo pipefail

MODEL=${FLLM_MODEL:?set FLLM_MODEL to the model file or Hub link}
PORT=${FLLM_PORT:-8000}
ROUTER_PORT=${FLLM_ROUTER_PORT:-8080}
EXTRA=${FLLM_EXTRA_ARGS:-}

echo "nodes: $SLURM_JOB_NODELIST"
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
LEADER=${NODES[0]}

# one engine per node (rank = task id)
srun --ntasks=$SLURM_JOB_NUM_NODES --ntasks-per-node=1 \
  bash -c 'fllm-rs serve --model "$1" --device auto --host 0.0.0.0 --port "$2"            --nnodes "$3" --node-rank "$SLURM_PROCID" $4' _ \
  "$MODEL" "$PORT" "${#NODES[@]}" "$EXTRA" &

sleep 5
for node in "${NODES[@]}"; do echo "  http://$node:$PORT"; done

# the router on the leader node
fllm-router --listen "0.0.0.0:$ROUTER_PORT" \
  $(for node in "${NODES[@]}"; do printf -- "--backend http://%s:%s " "$node" "$PORT"; done) &
ROUTER_PID=$!
trap "kill $ROUTER_PID 2>/dev/null || true" EXIT

wait
