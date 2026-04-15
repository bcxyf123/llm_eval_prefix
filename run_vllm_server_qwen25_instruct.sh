#!/usr/bin/env bash
set -euo pipefail

vllm serve /root/autodl-tmp/ckpts/Qwen2.5-1.5B-Instruct \
  --host 0.0.0.0 \
  --port 8001 \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --gpu-memory-utilization 0.8 \
  --max-model-len 8192 \
  --seed 1234 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 2048 \
  --served-model-name qwen2.5-1.5b-instruct \
  --generation-config vllm
