from __future__ import annotations

import random
from dataclasses import dataclass

SINGLE_ROLLOUT = 1


@dataclass(frozen=True)
class PlannedRun:
    run_name: str
    mode: str
    prefix_id: int | None
    prefix_text: str | None
    rollout_n: int


def build_mode_runs(
    *,
    mode: str,
    prefixes: list[str],
    fixed_prefix_id: int | None,
    num_samples: int,
    seed: int,
) -> list[PlannedRun]:
    if mode == "no_prefix":
        return [
            PlannedRun(
                run_name="no_prefix",
                mode=mode,
                prefix_id=None,
                prefix_text=None,
                rollout_n=num_samples,
            )
        ]

    if mode == "fixed_prefix":
        if fixed_prefix_id is None:
            raise ValueError("fixed_prefix requires fixed_prefix_id")
        return [
            PlannedRun(
                run_name=f"fixed_prefix_{fixed_prefix_id}",
                mode=mode,
                prefix_id=fixed_prefix_id,
                prefix_text=prefixes[fixed_prefix_id],
                rollout_n=num_samples,
            )
        ]

    if mode == "random_prefix":
        rng = random.Random(seed)
        planned_runs: list[PlannedRun] = []
        for sample_idx in range(num_samples):
            prefix_id = rng.randrange(len(prefixes))
            planned_runs.append(
                PlannedRun(
                    run_name=f"random_prefix_sample_{sample_idx}",
                    mode=mode,
                    prefix_id=prefix_id,
                    prefix_text=prefixes[prefix_id],
                    rollout_n=SINGLE_ROLLOUT,
                )
            )
        return planned_runs

    if mode == "oracle_best_of_8_prefixes":
        return [
            PlannedRun(
                run_name=f"oracle_prefix_{prefix_id}",
                mode=mode,
                prefix_id=prefix_id,
                prefix_text=prefix_text,
                rollout_n=SINGLE_ROLLOUT,
            )
            for prefix_id, prefix_text in enumerate(prefixes)
        ]

    raise ValueError(f"unsupported mode: {mode}")
