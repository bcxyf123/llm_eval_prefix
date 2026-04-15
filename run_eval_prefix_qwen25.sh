#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/lighteval/bin/python}"
TASK="${TASK:-gsm8k}"
MODE="${MODE:-no_prefix}"
MODEL_NAME="${MODEL_NAME:-qwen2.5-1.5b-instruct}"
API_BASE="${API_BASE:-http://127.0.0.1:8001/v1}"
API_KEY="${API_KEY:-EMPTY}"
PREFIX_FILE="${PREFIX_FILE:-prefixes/prefixes.yaml}"
PREFIX_ID="${PREFIX_ID:-0}"
NUM_SAMPLES="${NUM_SAMPLES:-8}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.8}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
MAX_EXAMPLES="${MAX_EXAMPLES:-5}"
SEED="${SEED:-1234}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs_smoke/qwen25}"
OUTPUT_DIR="${OUTPUT_ROOT}/${TASK}/${MODE}"

ARGS=(
  -m eval_prefix.run_eval
  --task "${TASK}"
  --mode "${MODE}"
  --model-name "${MODEL_NAME}"
  --api-base "${API_BASE}"
  --api-key "${API_KEY}"
  --num-samples "${NUM_SAMPLES}"
  --temperature "${TEMPERATURE}"
  --top-p "${TOP_P}"
  --max-tokens "${MAX_TOKENS}"
  --max-examples "${MAX_EXAMPLES}"
  --seed "${SEED}"
  --output-dir "${OUTPUT_DIR}"
)

if [[ "${MODE}" != "no_prefix" ]]; then
  ARGS+=(--prefix-file "${PREFIX_FILE}")
fi

if [[ "${MODE}" == "fixed_prefix" ]]; then
  ARGS+=(--prefix-id "${PREFIX_ID}")
fi

"${PYTHON_BIN}" "${ARGS[@]}"
