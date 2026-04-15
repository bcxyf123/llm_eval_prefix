from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class LightevalPaths:
    output_dir: Path
    result_dir: Path
    details_root: Path


@dataclass(frozen=True)
class LightevalInvocationError(RuntimeError):
    command: list[str]
    returncode: int
    stderr: str
    stdout: str

    def __str__(self) -> str:
        command_text = " ".join(self.command)
        stderr_text = self.stderr.strip() or "<empty stderr>"
        stdout_text = self.stdout.strip() or "<empty stdout>"
        return (
            f"lighteval command failed with exit code {self.returncode}: {command_text}\n"
            f"stdout:\n{stdout_text}\n"
            f"stderr:\n{stderr_text}"
        )


def get_lighteval_paths(output_dir: str | Path, model_name: str) -> LightevalPaths:
    base_dir = Path(output_dir)
    model_subdir = model_name.strip("/")
    return LightevalPaths(
        output_dir=base_dir,
        result_dir=base_dir / "results" / model_subdir,
        details_root=base_dir / "details" / model_subdir,
    )


def write_model_config(
    path: str | Path,
    *,
    model_name: str,
    api_base: str,
    api_key: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    num_samples: int,
    timeout_seconds: float | None,
) -> Path:
    payload: dict[str, Any] = {
        "model_parameters": {
            "model_name": model_name,
            "provider": "openai",
            "base_url": api_base,
            "api_key": api_key,
            "timeout": timeout_seconds,
            "generation_parameters": {
                "temperature": temperature,
                "top_p": top_p,
                "max_new_tokens": max_tokens,
            },
        },
        "metric_options": {
            "extractive_match": {"num_samples": num_samples},
            "pass@k": {"num_samples": num_samples},
        },
    }
    config_path = Path(path)
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return config_path


def build_lighteval_command(
    *,
    lighteval_bin: str,
    model_config_path: str | Path,
    task_spec: str,
    output_dir: str | Path,
    custom_tasks: str | None,
    max_samples: int | None,
) -> list[str]:
    command = [
        lighteval_bin,
        "endpoint",
        "litellm",
        str(model_config_path),
        task_spec,
        "--output-dir",
        str(output_dir),
        "--save-details",
        "--job-id",
        "0",
    ]
    if custom_tasks:
        command.extend(["--custom-tasks", custom_tasks])
    if max_samples is not None:
        command.extend(["--max-samples", str(max_samples)])
    return command


def run_lighteval_command(command: list[str], *, env: dict[str, str] | None = None) -> None:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    result = subprocess.run(
        command,
        check=False,
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise LightevalInvocationError(
            command=command,
            returncode=result.returncode,
            stderr=result.stderr,
            stdout=result.stdout,
        )


def find_latest_result_json(output_dir: str | Path, model_name: str) -> Path:
    paths = get_lighteval_paths(output_dir, model_name)
    candidates = sorted(paths.result_dir.glob("results_*.json"))
    if not candidates:
        raise FileNotFoundError(f"no lighteval results found under {paths.result_dir}")
    return candidates[-1]


def find_latest_details_dir(output_dir: str | Path, model_name: str) -> Path | None:
    paths = get_lighteval_paths(output_dir, model_name)
    if not paths.details_root.exists():
        return None
    candidates = sorted(path for path in paths.details_root.iterdir() if path.is_dir())
    if not candidates:
        return None
    return candidates[-1]


def load_result_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
