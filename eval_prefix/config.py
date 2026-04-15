from __future__ import annotations

from dataclasses import dataclass, field

VALID_TASKS = {"gsm8k", "math500"}
VALID_MODES = {
    "no_prefix",
    "fixed_prefix",
    "random_prefix",
    "oracle_best_of_8_prefixes",
}


@dataclass(frozen=True)
class DecodeConfig:
    temperature: float = 0.7
    top_p: float = 0.8
    max_tokens: int = 4096


@dataclass(frozen=True)
class EvalConfig:
    task: str
    mode: str
    model_name: str
    api_base: str
    api_key: str
    output_dir: str
    prefix_file: str | None = None
    fixed_prefix_id: int | None = None
    num_samples: int = 8
    max_examples: int | None = None
    seed: int = 1234
    lighteval_bin: str = "/root/miniconda3/envs/lighteval/bin/lighteval"
    timeout_seconds: float | None = None
    prefix_count: int = 8
    decode: DecodeConfig = field(default_factory=DecodeConfig)


def build_config(**kwargs) -> EvalConfig:
    config = EvalConfig(**kwargs)
    if config.task not in VALID_TASKS:
        raise ValueError(f"unsupported task: {config.task}")
    if config.mode not in VALID_MODES:
        raise ValueError(f"unsupported mode: {config.mode}")
    if config.num_samples != config.prefix_count:
        raise ValueError("this experiment requires num_samples == prefix_count == 8")
    if config.mode == "fixed_prefix":
        if config.prefix_file is None:
            raise ValueError("fixed_prefix requires prefix_file")
        if config.fixed_prefix_id is None:
            raise ValueError("fixed_prefix requires fixed_prefix_id")
        if not 0 <= config.fixed_prefix_id < config.prefix_count:
            raise ValueError("fixed_prefix_id must be in [0, 7]")
    if config.mode in {"random_prefix", "oracle_best_of_8_prefixes"} and config.prefix_file is None:
        raise ValueError(f"{config.mode} requires prefix_file")
    return config
