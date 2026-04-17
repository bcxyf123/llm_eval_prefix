#!/usr/bin/env bash
set -euo pipefail

LIGHTEVAL_BIN="${LIGHTEVAL_BIN:-/root/miniconda3/envs/lighteval/bin/lighteval}"
LIGHTEVAL_PYTHON="${LIGHTEVAL_PYTHON:-/root/miniconda3/envs/lighteval/bin/python}"
MAX_SAMPLES="${MAX_SAMPLES:-}"

COMMON_ARGS=()
if [[ -n "$MAX_SAMPLES" ]]; then
  COMMON_ARGS+=(--max-samples "$MAX_SAMPLES")
fi

has_task() {
  "$LIGHTEVAL_PYTHON" - "$1" <<'PY'
import sys
from lighteval.tasks.registry import Registry

task_name = sys.argv[1]
registry = Registry.load_all_task_configs(load_multilingual=False)
raise SystemExit(0 if task_name in registry else 1)
PY
}

"$LIGHTEVAL_BIN" endpoint litellm ./lighteval_vllm_math500.yaml "math500|0,gsm8k|0" "${COMMON_ARGS[@]}" --output-dir ./eval_outputs/base_qwen2.5_1.5b_inst_math500_gsm8k
