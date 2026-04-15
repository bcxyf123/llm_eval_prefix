from eval_prefix.config import build_config


def test_experiment_requires_num_samples_to_match_prefix_count():
    try:
        build_config(
            task="gsm8k",
            mode="oracle_best_of_8_prefixes",
            model_name="openai/test-model",
            api_base="http://localhost:8000/v1",
            api_key="EMPTY",
            output_dir="outputs/test",
            prefix_file="prefixes/prefixes.yaml",
            num_samples=4,
        )
    except ValueError as exc:
        assert "num_samples == prefix_count == 8" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_fixed_prefix_requires_prefix_id():
    try:
        build_config(
            task="gsm8k",
            mode="fixed_prefix",
            model_name="openai/test-model",
            api_base="http://localhost:8000/v1",
            api_key="EMPTY",
            output_dir="outputs/test",
            prefix_file="prefixes/prefixes.yaml",
        )
    except ValueError as exc:
        assert "fixed_prefix requires fixed_prefix_id" in str(exc)
    else:
        raise AssertionError("expected ValueError")
