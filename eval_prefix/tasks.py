from __future__ import annotations

from eval_prefix.constants import CUSTOM_GSM8K_NAME, CUSTOM_MATH500_NAME

TASK_NAME_MAP = {
    "gsm8k": f"{CUSTOM_GSM8K_NAME}|0",
    "math500": f"{CUSTOM_MATH500_NAME}|0",
}


def get_task_spec(task: str) -> str:
    try:
        return TASK_NAME_MAP[task]
    except KeyError as exc:
        raise ValueError(f"unsupported task: {task}") from exc
