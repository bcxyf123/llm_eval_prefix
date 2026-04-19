#!/usr/bin/env bash
set -euo pipefail

LIGHTEVAL_BIN="${LIGHTEVAL_BIN:-/root/miniconda3/envs/lighteval/bin/lighteval}"
LIGHTEVAL_PYTHON="${LIGHTEVAL_PYTHON:-/root/miniconda3/envs/lighteval/bin/python}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
OUTPUT_DIR="${OUTPUT_DIR:-./eval_outputs/base_qwen2.5_1.5b_inst_math_random_prefix}"


has_task() {
  "$LIGHTEVAL_PYTHON" - "$1" <<'PY'
import sys
from lighteval.tasks.registry import Registry

task_name = sys.argv[1]
registry = Registry.load_all_task_configs(load_multilingual=False)
raise SystemExit(0 if task_name in registry else 1)
PY
}

rm -rf "$OUTPUT_DIR"

"$LIGHTEVAL_BIN" endpoint litellm scripts/configs/lighteval_vllm_math500.yaml "math_500_random_prefix|0,gsm8k_random_prefix|0" --custom-tasks tasks/random_prefix_lighteval_tasks.py --save-details --output-dir "$OUTPUT_DIR"
# "$LIGHTEVAL_BIN" endpoint litellm scripts/configs/lighteval_vllm_aime.yaml "amc23_random_prefix|0,aime24_random_prefix|0,aime25_random_prefix|0" --custom-tasks tasks/random_prefix_lighteval_tasks.py --save-details --output-dir ./eval_outputs/base_qwen2.5_1.5b_inst_aime_random_prefix

"$LIGHTEVAL_PYTHON" scripts/score_prefix_results.py \
  --details-dir "$OUTPUT_DIR/details" \
  --out "$OUTPUT_DIR/grouped_metrics.json"
