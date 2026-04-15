from eval_prefix.modes import build_mode_runs


def test_random_prefix_mode_builds_eight_single_rollout_runs():
    prefixes = [f"prefix-{i}" for i in range(8)]
    runs = build_mode_runs(
        mode="random_prefix",
        prefixes=prefixes,
        fixed_prefix_id=None,
        num_samples=8,
        seed=1234,
    )
    assert len(runs) == 8
    assert all(run.rollout_n == 1 for run in runs)


def test_fixed_prefix_mode_uses_requested_prefix_id():
    prefixes = [f"prefix-{i}" for i in range(8)]
    runs = build_mode_runs(
        mode="fixed_prefix",
        prefixes=prefixes,
        fixed_prefix_id=3,
        num_samples=8,
        seed=1234,
    )
    assert runs[0].prefix_id == 3
    assert runs[0].rollout_n == 8
