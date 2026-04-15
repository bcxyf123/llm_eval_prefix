from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from eval_prefix.client import (
    build_lighteval_command,
    find_latest_details_dir,
    find_latest_result_json,
    load_result_json,
    run_lighteval_command,
    write_model_config,
)
from eval_prefix.config import DecodeConfig, build_config
from eval_prefix.constants import EXPERIMENT_PREFIX_ENV
from eval_prefix.modes import PlannedRun, build_mode_runs
from eval_prefix.prefixes import load_prefixes
from eval_prefix.report import (
    build_experiment_summary,
    build_prompt_rows,
    mode_uses_arm_details,
    sample_rows_from_details,
    summarize_lighteval_results,
    write_json,
    write_jsonl,
)
from eval_prefix.tasks import get_task_spec


@dataclass(frozen=True)
class CompletedRun:
    run_name: str
    mode: str
    prefix_id: int | None
    rollout_n: int
    output_dir: str
    model_config_path: str
    result_json_path: str
    details_dir: str | None
    result_summary: dict[str, Any]
    detail_rows: list[dict[str, Any]]


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["gsm8k", "math500"])
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "no_prefix",
            "fixed_prefix",
            "random_prefix",
            "oracle_best_of_8_prefixes",
        ],
    )
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prefix-file")
    parser.add_argument("--prefix-id", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--lighteval-bin",
        default="/root/miniconda3/envs/lighteval/bin/lighteval",
    )
    parser.add_argument("--timeout-seconds", type=float, default=None)
    args = parser.parse_args(argv)
    if args.mode == "fixed_prefix" and args.prefix_id is None:
        parser.error("--prefix-id is required for fixed_prefix")
    return args


def load_detail_rows(details_dir: Path | None) -> list[dict[str, Any]]:
    if details_dir is None:
        return []
    parquet_files = sorted(details_dir.glob("details_*.parquet"))
    if not parquet_files:
        return []
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("datasets is required to read lighteval detail parquet files") from exc

    rows: list[dict[str, Any]] = []
    for parquet_file in parquet_files:
        dataset = load_dataset("parquet", data_files=str(parquet_file), split="train")
        rows.extend(list(dataset))
    return rows


def _create_temp_model_config(
    *,
    config,
    run_output_dir: Path,
    run_name: str,
    rollout_n: int,
) -> Path:
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".yaml",
        prefix=f"{run_name}_",
        dir=run_output_dir,
        delete=False,
        encoding="utf-8",
    ) as temp_config:
        return write_model_config(
            temp_config.name,
            model_name=config.model_name,
            api_base=config.api_base,
            api_key=config.api_key,
            temperature=config.decode.temperature,
            top_p=config.decode.top_p,
            max_tokens=config.decode.max_tokens,
            num_samples=rollout_n,
            timeout_seconds=config.timeout_seconds,
        )


def run_one_lighteval_pass(
    *,
    config,
    task_spec: str,
    planned_run: PlannedRun,
) -> CompletedRun:
    run_output_dir = Path(config.output_dir) / planned_run.run_name
    run_output_dir.mkdir(parents=True, exist_ok=True)
    model_config_path = _create_temp_model_config(
        config=config,
        run_output_dir=run_output_dir,
        run_name=planned_run.run_name,
        rollout_n=planned_run.rollout_n,
    )

    command = build_lighteval_command(
        lighteval_bin=config.lighteval_bin,
        model_config_path=model_config_path,
        task_spec=task_spec,
        output_dir=run_output_dir,
        custom_tasks=str(Path(__file__).with_name("custom_tasks.py")),
        max_samples=config.max_examples,
    )
    env = {EXPERIMENT_PREFIX_ENV: planned_run.prefix_text or ""}
    run_lighteval_command(command, env=env)

    result_json_path = find_latest_result_json(run_output_dir, config.model_name)
    details_dir = find_latest_details_dir(run_output_dir, config.model_name)
    result_json = load_result_json(result_json_path)
    return CompletedRun(
        run_name=planned_run.run_name,
        mode=planned_run.mode,
        prefix_id=planned_run.prefix_id,
        rollout_n=planned_run.rollout_n,
        output_dir=str(run_output_dir),
        model_config_path=str(model_config_path),
        result_json_path=str(result_json_path),
        details_dir=str(details_dir) if details_dir is not None else None,
        result_summary=summarize_lighteval_results(result_json, task_spec),
        detail_rows=load_detail_rows(details_dir),
    )


def _build_sample_rows(task: str, mode: str, completed_runs: list[CompletedRun]) -> list[dict[str, Any]]:
    if not mode_uses_arm_details(mode):
        return []

    sample_rows: list[dict[str, Any]] = []
    for run in completed_runs:
        if not run.detail_rows:
            continue
        sample_rows.extend(
            sample_rows_from_details(
                run.detail_rows,
                task=task,
                mode=mode,
                run_name=run.run_name,
                prefix_id=run.prefix_id,
            )
        )
    return sample_rows


def run_experiment(config) -> dict[str, Any]:
    task_spec = get_task_spec(config.task)
    prefixes = load_prefixes(config.prefix_file) if config.prefix_file else []
    planned_runs = build_mode_runs(
        mode=config.mode,
        prefixes=prefixes,
        fixed_prefix_id=config.fixed_prefix_id,
        num_samples=config.num_samples,
        seed=config.seed,
    )

    completed_runs: list[CompletedRun] = []
    for planned_run in planned_runs:
        completed_run = run_one_lighteval_pass(
            config=config,
            task_spec=task_spec,
            planned_run=planned_run,
        )
        completed_runs.append(completed_run)

    sample_rows = _build_sample_rows(config.task, config.mode, completed_runs)
    prompt_rows = build_prompt_rows(sample_rows, mode=config.mode) if sample_rows else []
    experiment_summary = build_experiment_summary(
        prompt_rows=prompt_rows,
        lighteval_runs=[run.result_summary for run in completed_runs],
        task=config.task,
        mode=config.mode,
        model_name=config.model_name,
        api_base=config.api_base,
        seed=config.seed,
    )
    config_dict = asdict(config)
    payload = {
        "config": config_dict,
        "task_spec": task_spec,
        "runs": [asdict(run) for run in completed_runs],
        "prompts": prompt_rows,
        "summary": experiment_summary,
    }
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "config.json", config_dict)
    write_json(output_dir / "summary.json", payload)
    if sample_rows:
        write_jsonl(output_dir / "samples.jsonl", sample_rows)
    if prompt_rows:
        write_jsonl(output_dir / "prompts.jsonl", prompt_rows)
    return payload


def main(argv=None):
    args = parse_args(argv)
    config = build_config(
        task=args.task,
        mode=args.mode,
        model_name=args.model_name,
        api_base=args.api_base,
        api_key=args.api_key,
        output_dir=args.output_dir,
        prefix_file=args.prefix_file,
        fixed_prefix_id=args.prefix_id,
        num_samples=args.num_samples,
        max_examples=args.max_examples,
        seed=args.seed,
        lighteval_bin=args.lighteval_bin,
        timeout_seconds=args.timeout_seconds,
        decode=DecodeConfig(
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
        ),
    )
    payload = run_experiment(config)
    summary = payload["summary"]
    print(json.dumps(summary, indent=2))
    return payload


if __name__ == "__main__":
    main()
