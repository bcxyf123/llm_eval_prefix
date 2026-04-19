import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset


EXPECTED_ATTEMPTS = 8


def sample_stderr(values: list[float]) -> float | None:
    if len(values) <= 1:
        return None

    mean_value = sum(values) / len(values)
    variance = sum((value - mean_value) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance) / math.sqrt(len(values))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--details-dir", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def metric_value(metric: dict) -> float:
    for key, value in metric.items():
        if key.startswith("pass@k:") or key == "pass@k":
            return float(value)
    raise ValueError(f"Could not find pass@k metric in row: {metric}")


def collect_detail_rows(details_dir: Path) -> list[dict]:
    parquet_paths = sorted(details_dir.rglob("*.parquet"))
    if not parquet_paths:
        raise ValueError(f"No parquet detail files found under {details_dir}.")

    run_dirs = sorted({path.parent for path in parquet_paths})
    if len(run_dirs) > 1:
        latest_run_dir = max(run_dirs, key=lambda path: path.name)
        parquet_paths = [path for path in parquet_paths if path.parent == latest_run_dir]

    rows = []
    for path in parquet_paths:
        dataset = load_dataset("parquet", data_files=str(path), split="train")
        rows.extend(dataset)
    return rows


def group_rows(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    grouped = defaultdict(list)
    for row in rows:
        doc = row["doc"]
        specific = doc.get("specific") or {}
        if "problem_id" not in specific or "attempt_id" not in specific:
            continue
        grouped[(doc["task_name"], specific["problem_id"])].append(row)
    if not grouped:
        raise ValueError("No prefix-eval rows with problem metadata were found in the details files.")
    return grouped


def summarize_groups(grouped: dict[tuple[str, str], list[dict]]) -> dict:
    task_groups = defaultdict(list)

    for (task_name, problem_id), rows in grouped.items():
        if len(rows) != EXPECTED_ATTEMPTS:
            raise ValueError(f"{task_name} {problem_id} has {len(rows)} rows, expected {EXPECTED_ATTEMPTS}.")

        attempt_ids = sorted(int(row["doc"]["specific"]["attempt_id"]) for row in rows)
        expected_attempt_ids = list(range(EXPECTED_ATTEMPTS))
        if attempt_ids != expected_attempt_ids:
            raise ValueError(f"{task_name} {problem_id} has attempt ids {attempt_ids}, expected {expected_attempt_ids}.")

        scores = [metric_value(row["metric"]) for row in sorted(rows, key=lambda row: row["doc"]["specific"]["attempt_id"])]
        pass8 = int(any(scores))
        avg8 = sum(scores) / EXPECTED_ATTEMPTS
        task_groups[task_name].append(
            {
                "problem_id": problem_id,
                "scores": scores,
                "pass8": pass8,
                "avg8": avg8,
            }
        )

    task_summaries = {}
    for task_name, groups in sorted(task_groups.items()):
        first_specific = grouped[(task_name, groups[0]["problem_id"])][0]["doc"]["specific"]
        pass8_values = [group["pass8"] for group in groups]
        avg8_values = [group["avg8"] for group in groups]
        task_summaries[task_name] = {
            "condition": first_specific.get("condition"),
            "seed": first_specific.get("seed"),
            "num_groups": len(groups),
            "pass8": sum(pass8_values) / len(groups),
            "pass8_stderr": sample_stderr(pass8_values),
            "avg8": sum(avg8_values) / len(groups),
            "avg8_stderr": sample_stderr(avg8_values),
            "groups": groups,
        }

    return {
        "tasks": task_summaries,
    }


def main() -> None:
    args = parse_args()
    details_dir = Path(args.details_dir)
    out_path = Path(args.out)

    rows = collect_detail_rows(details_dir)
    grouped = group_rows(rows)
    summary = summarize_groups(grouped)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("task\tpass@8\tpass@8_stderr\tavg@8\tavg@8_stderr\tgroups")
    for task_name, task_summary in summary["tasks"].items():
        pass8_stderr = task_summary["pass8_stderr"]
        avg8_stderr = task_summary["avg8_stderr"]
        print(
            f"{task_name}\t{task_summary['pass8']:.6f}\t"
            f"{pass8_stderr:.6f}\t{task_summary['avg8']:.6f}\t{avg8_stderr:.6f}\t"
            f"{task_summary['num_groups']}"
        )


if __name__ == "__main__":
    main()
