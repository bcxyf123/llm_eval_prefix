#!/usr/bin/env bash
set -euo pipefail

LIGHTEVAL_BIN="${LIGHTEVAL_BIN:-/root/miniconda3/envs/lighteval/bin/lighteval}"
UCB_PREFIX_STATE_PATH="${UCB_PREFIX_STATE_PATH:-/root/autodl-tmp/llm_eval/tmp/ucb_prefix_state.pt}"
UCB_FEATURE_MODEL_PATH="${UCB_FEATURE_MODEL_PATH:-/root/autodl-tmp/models/grpo-qwen2.5-1.5b-contextual-ucb_v1_step_42}"
UCB_FEATURE_DEVICE="${UCB_FEATURE_DEVICE:-cuda}"
OUTPUT_DIR="${OUTPUT_DIR:-./eval_outputs/qwen2.5_1.5b_contextual_ucb_v1_step_42_ucb_prefix_selector}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
MAX_SAMPLES_ARGS=()
if [[ -n "$MAX_SAMPLES" ]]; then
  MAX_SAMPLES_ARGS=(--max-samples "$MAX_SAMPLES")
fi

export UCB_PREFIX_STATE_PATH
export UCB_FEATURE_MODEL_PATH
export UCB_FEATURE_DEVICE

"$LIGHTEVAL_BIN" endpoint litellm \
  scripts/configs/lighteval_vllm_math500.yaml \
  "math_500_ucb_prefix_selector|0,gsm8k_ucb_prefix_selector|0" \
  --custom-tasks tasks/ucb_prefix_selector_lighteval_tasks.py \
  --save-details \
  --output-dir "$OUTPUT_DIR" \
  "${MAX_SAMPLES_ARGS[@]}"

"$LIGHTEVAL_BIN" endpoint litellm \
  scripts/configs/lighteval_vllm_aime.yaml \
  "amc23_ucb_prefix_selector|0,aime24_ucb_prefix_selector|0,aime25_ucb_prefix_selector|0" \
  --custom-tasks tasks/ucb_prefix_selector_lighteval_tasks.py \
  --save-details \
  --output-dir "$OUTPUT_DIR" \
  "${MAX_SAMPLES_ARGS[@]}"
