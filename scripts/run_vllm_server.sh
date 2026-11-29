#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to the local model checkpoint directory}"
vllm serve "$MODEL_PATH" \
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
