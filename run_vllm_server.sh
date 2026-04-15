#!/usr/bin/env bash
set -euo pipefail

vllm serve /root/autodl-tmp/ckpts/grpo-qwen2.5-1.5b-independent-random-global_step_14 \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 8192 \
  --seed 1234 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 2048 \
  --served-model-name ucb-math \
  --generation-config vllm
