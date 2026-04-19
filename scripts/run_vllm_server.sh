#!/usr/bin/env bash
set -euo pipefail

vllm serve /root/autodl-tmp/ckpts/Qwen2.5-1.5B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 8192 \
  --max-num-seqs 128 \
  --enable-chunked-prefill \
  --seed 1234 \
  --served-model-name ucb-math \
  --generation-config vllm
