#!/usr/bin/env bash
set -euo pipefail

lighteval endpoint litellm ./lighteval_vllm.yaml "gsm8k|0,math_500|0" --output-dir ./eval_avg4
lighteval endpoint litellm ./lighteval_vllm.yaml "amc23|0" --output-dir ./eval_avg16
lighteval endpoint litellm ./lighteval_vllm.yaml "aime24|0,aime25|0" --output-dir ./eval_avg32
