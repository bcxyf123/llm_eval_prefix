from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def pick_primary_metric(metrics: dict[str, Any]) -> tuple[str, float]:
    for key, value in metrics.items():
        if key.endswith("_stderr"):
            continue
        if isinstance(value, (int, float)):
            return key, float(value)
    raise ValueError(f"could not find a scalar metric in {metrics!r}")


def extract_reward_from_detail_metric(metric: Any) -> float:
    if isinstance(metric, dict):
        _, value = pick_primary_metric(metric)
        return value
    if isinstance(metric, (int, float)):
        return float(metric)
    raise ValueError(f"unsupported detail metric payload: {metric!r}")


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize_lighteval_results(result_json: dict[str, Any], task_spec: str) -> dict[str, Any]:
    metrics = result_json["results"][task_spec]
    metric_name, metric_value = pick_primary_metric(metrics)
    return {
        "task_spec": task_spec,
        "metric_name": metric_name,
        "metric_value": metric_value,
    }


def mode_uses_arm_details(mode: str) -> bool:
    return mode in {"random_prefix", "oracle_best_of_8_prefixes"}


def _get_doc(row: dict[str, Any]) -> dict[str, Any]:
    doc = row.get("doc", {}) or {}
    return doc if isinstance(doc, dict) else {}


def _get_doc_specific(doc: dict[str, Any]) -> dict[str, Any]:
    specific = doc.get("specific", {}) or {}
    return specific if isinstance(specific, dict) else {}


def _get_response_texts(row: dict[str, Any]) -> list[str | None]:
    model_response = row.get("model_response", {}) or {}
    response_texts = model_response.get("text", [])
    if not isinstance(response_texts, list):
        return [None]
    return response_texts or [None]


def _get_gold_answer(row: dict[str, Any]) -> str | None:
    doc = _get_doc(row)
    choices = doc.get("choices", [])
    if not isinstance(choices, list) or not choices:
        return None

    gold_index = doc.get("gold_index", 0)
    if isinstance(gold_index, list):
        gold_index = gold_index[0] if gold_index else 0

    if isinstance(gold_index, int) and 0 <= gold_index < len(choices):
        return choices[gold_index]
    return None


def _get_example_id(row: dict[str, Any], *, fallback_index: int) -> str | int:
    doc = _get_doc(row)
    specific = _get_doc_specific(doc)
    for candidate in (
        row.get("example_id"),
        row.get("doc_id"),
        doc.get("id"),
        specific.get("example_id"),
        specific.get("index"),
    ):
        if candidate is not None and candidate != "":
            return candidate
    return fallback_index


BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
ANSWER_RE = re.compile(r"ANSWER:\s*(.+)", re.IGNORECASE)
NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _normalize_answer(text: str | None) -> str | None:
    if text is None:
        return None
    normalized = text.strip()
    if not normalized:
        return None
    normalized = normalized.replace("$", "").replace(",", "")
    normalized = re.sub(r"\s+", "", normalized)
    return normalized.rstrip(".")


def _extract_answer(text: str | None) -> str | None:
    if text is None:
        return None

    boxed_matches = BOXED_RE.findall(text)
    if boxed_matches:
        return _normalize_answer(boxed_matches[-1])

    answer_matches = ANSWER_RE.findall(text)
    if answer_matches:
        return _normalize_answer(answer_matches[-1])

    number_matches = NUMBER_RE.findall(text)
    if number_matches:
        return _normalize_answer(number_matches[-1])

    return _normalize_answer(text)


def _saved_extractions(detail_row: dict[str, Any]) -> tuple[list[str], list[str]] | None:
    specific = _get_doc_specific(_get_doc(detail_row))
    predictions = specific.get("extracted_predictions")
    golds = specific.get("extracted_golds")
    if not isinstance(predictions, list) or not isinstance(golds, list) or not golds:
        return None
    normalized_predictions = [_normalize_answer(prediction) or "" for prediction in predictions]
    normalized_golds = [_normalize_answer(gold) or "" for gold in golds]
    return normalized_predictions, normalized_golds


def _fallback_rewards(response_texts: list[str | None], gold_answer: str | None) -> list[float]:
    normalized_gold = _extract_answer(gold_answer)
    if normalized_gold is None:
        return [0.0 for _ in response_texts]
    return [float(_extract_answer(response_text) == normalized_gold) for response_text in response_texts]


def compute_sample_rewards(
    *,
    task: str,
    detail_row: dict[str, Any],
    response_texts: list[str | None],
    gold_answer: str | None,
    detail_metric: Any,
) -> list[float]:
    if len(response_texts) == 1:
        return [extract_reward_from_detail_metric(detail_metric)]

    saved_extractions = _saved_extractions(detail_row)
    if saved_extractions is not None:
        extracted_predictions, extracted_golds = saved_extractions
        return [float(prediction in extracted_golds) for prediction in extracted_predictions[: len(response_texts)]]

    if task not in {"gsm8k", "math500"}:
        raise ValueError(f"unsupported task for sample reward extraction: {task}")
    return _fallback_rewards(response_texts, gold_answer)


def sample_rows_from_details(
    rows: list[dict[str, Any]],
    *,
    task: str,
    mode: str,
    run_name: str,
    prefix_id: int | None,
) -> list[dict[str, Any]]:
    sample_rows: list[dict[str, Any]] = []
    for fallback_index, row in enumerate(rows):
        doc = _get_doc(row)
        response_texts = _get_response_texts(row)
        gold_answer = _get_gold_answer(row)
        rewards = compute_sample_rewards(
            task=task,
            detail_row=row,
            response_texts=response_texts,
            gold_answer=gold_answer,
            detail_metric=row["metric"],
        )
        example_id = _get_example_id(row, fallback_index=fallback_index)
        for sample_id, (response_text, reward) in enumerate(zip(response_texts, rewards)):
            sample_rows.append(
                {
                    "task": task,
                    "mode": mode,
                    "example_id": example_id,
                    "sample_id": sample_id,
                    "prefix_id": prefix_id,
                    "prompt_text": doc.get("query"),
                    "response_text": response_text,
                    "gold_answer": gold_answer,
                    "reward": reward,
                    "source_run": run_name,
                }
            )
    return sample_rows


def summarize_grouped_rewards(rewards: list[float], mode: str) -> dict[str, Any]:
    if not rewards:
        return {"num_rewards": 0}
    if mode == "oracle_best_of_8_prefixes":
        best_reward = max(rewards)
        best_prefix_id = rewards.index(best_reward)
        return {
            "num_rewards": len(rewards),
            "oracle_reward": best_reward,
            "best_prefix_id": best_prefix_id,
            "avg8": sum(rewards) / len(rewards),
            "pass8": int(best_reward > 0),
        }
    return {
        "num_rewards": len(rewards),
        "avg8": sum(rewards) / len(rewards),
        "pass8": int(max(rewards) > 0),
    }


def build_prompt_rows(sample_rows: list[dict[str, Any]], *, mode: str) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str | int], list[dict[str, Any]]] = defaultdict(list)
    for row in sample_rows:
        grouped[(row["task"], row["example_id"])].append(row)

    prompt_rows: list[dict[str, Any]] = []
    for (task, example_id), rows in grouped.items():
        ordered_rows = sorted(rows, key=lambda row: (row["source_run"], row["sample_id"]))
        rewards = [float(row["reward"]) for row in ordered_rows]
        prompt_row = {
            "task": task,
            "mode": mode,
            "example_id": example_id,
            "rewards": rewards,
        }
        prompt_row.update(summarize_grouped_rewards(rewards, mode))
        prompt_rows.append(prompt_row)

    return sorted(prompt_rows, key=lambda row: str(row["example_id"]))


def build_experiment_summary(
    *,
    prompt_rows: list[dict[str, Any]],
    lighteval_runs: list[dict[str, Any]],
    task: str,
    mode: str,
    model_name: str,
    api_base: str,
    seed: int,
) -> dict[str, Any]:
    if not mode_uses_arm_details(mode):
        return {
            "task": task,
            "mode": mode,
            "num_runs": len(lighteval_runs),
            "model_name": model_name,
            "api_base": api_base,
            "seed": seed,
            "lighteval_runs": lighteval_runs,
        }

    summary = {
        "task": task,
        "mode": mode,
        "num_prompts": len(prompt_rows),
        "num_samples": sum(len(row["rewards"]) for row in prompt_rows),
        "model_name": model_name,
        "api_base": api_base,
        "seed": seed,
    }
    if not prompt_rows:
        return summary

    if mode == "oracle_best_of_8_prefixes":
        oracle_rewards = [float(row["oracle_reward"]) for row in prompt_rows]
        summary["oracle_mean"] = sum(oracle_rewards) / len(oracle_rewards)
        return summary

    avg8_values = [float(row["avg8"]) for row in prompt_rows]
    pass8_values = [float(row["pass8"]) for row in prompt_rows]
    summary["avg8_mean"] = sum(avg8_values) / len(avg8_values)
    summary["pass8_mean"] = sum(pass8_values) / len(pass8_values)
    return summary
