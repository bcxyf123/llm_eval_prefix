#!/usr/bin/env bash
set -euo pipefail

vllm serve /root/autodl-tmp/ckpts/qwen2_5_1p5b_math_grpo_full_lr5e-6_20/huggingface_merged \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 8192 \
  --max-num-seqs 256 \
  --max-num-batched-tokens 8192 \
  --enable-chunked-prefill \
  --seed 1234 \
  --served-model-name ucb-math \
  --generation-config vllm
