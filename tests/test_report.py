from eval_prefix.report import (
    build_experiment_summary,
    build_prompt_rows,
    compute_sample_rewards,
    mode_uses_arm_details,
    scalar_metrics,
    sample_rows_from_details,
    summarize_lighteval_results,
    summarize_grouped_rewards,
)


def test_summarize_grouped_rewards_computes_avg8_and_pass8():
    summary = summarize_grouped_rewards([0, 1, 0, 0, 1, 0, 0, 0], "random_prefix")
    assert summary["avg8"] == 0.25
    assert summary["pass8"] == 1


def test_summarize_grouped_rewards_computes_oracle_fields():
    summary = summarize_grouped_rewards([0, 0, 1, 0], "oracle_best_of_8_prefixes")
    assert summary["oracle_reward"] == 1
    assert summary["best_prefix_id"] == 2


def test_scalar_metrics_skips_stderr():
    metrics = scalar_metrics({"avg@n:n=8": 0.5, "avg@n:n=8_stderr": 0.1, "pass@k:k=1&n=8": 0.75})
    assert metrics == {"avg@n:n=8": 0.5, "pass@k:k=1&n=8": 0.75}


def test_mode_uses_arm_details_is_false_for_fixed_prefix():
    assert mode_uses_arm_details("fixed_prefix") is False


def test_compute_sample_rewards_uses_lighteval_metric_for_single_completion():
    rewards = compute_sample_rewards(
        task="gsm8k",
        detail_row={},
        response_texts=["Model answer"],
        gold_answer="4",
        detail_metric={"extractive_match": 1.0, "extractive_match_stderr": 0.0},
    )
    assert rewards == [1.0]


def test_sample_rows_from_details_expands_multi_completion_rows():
    rows = sample_rows_from_details(
        [
            {
                "doc": {
                    "id": "ex-1",
                    "query": "Question text",
                    "choices": ["4"],
                    "gold_index": 0,
                },
                "model_response": {"text": ["ANSWER: 4", "ANSWER: 5"]},
                "metric": {"pass@k:k=1&n=2": 1.0},
            }
        ],
        task="gsm8k",
        mode="fixed_prefix",
        run_name="run-1",
        prefix_id=3,
    )
    assert [row["sample_id"] for row in rows] == [0, 1]
    assert [row["reward"] for row in rows] == [1.0, 0.0]
    assert rows[0]["example_id"] == "ex-1"
    assert rows[0]["prompt_text"] == "Question text"
    assert rows[0]["gold_answer"] == "4"


def test_build_prompt_rows_and_summary_for_random_prefix():
    prompt_rows = build_prompt_rows(
        [
            {"task": "gsm8k", "mode": "random_prefix", "example_id": 0, "sample_id": 0, "prefix_id": 1, "prompt_text": "q", "response_text": "a", "gold_answer": "4", "reward": 1.0, "source_run": "run-0"},
            {"task": "gsm8k", "mode": "random_prefix", "example_id": 0, "sample_id": 0, "prefix_id": 2, "prompt_text": "q", "response_text": "b", "gold_answer": "4", "reward": 0.0, "source_run": "run-1"},
            {"task": "gsm8k", "mode": "random_prefix", "example_id": 1, "sample_id": 0, "prefix_id": 1, "prompt_text": "q2", "response_text": "c", "gold_answer": "7", "reward": 0.0, "source_run": "run-0"},
            {"task": "gsm8k", "mode": "random_prefix", "example_id": 1, "sample_id": 0, "prefix_id": 2, "prompt_text": "q2", "response_text": "d", "gold_answer": "7", "reward": 0.0, "source_run": "run-1"},
        ],
        mode="random_prefix",
    )
    assert prompt_rows[0]["rewards"] == [1.0, 0.0]
    assert prompt_rows[0]["avg8"] == 0.5
    assert prompt_rows[0]["pass8"] == 1

    summary = build_experiment_summary(
        prompt_rows=prompt_rows,
        lighteval_runs=[],
        task="gsm8k",
        mode="random_prefix",
        model_name="openai/test-model",
        api_base="http://localhost:8000/v1",
        seed=1234,
    )
    assert summary["num_prompts"] == 2
    assert summary["num_samples"] == 4
    assert summary["avg8_mean"] == 0.25
    assert summary["pass8_mean"] == 0.5


def test_build_experiment_summary_for_fixed_prefix_uses_lighteval_runs():
    summary = build_experiment_summary(
        prompt_rows=[],
        lighteval_runs=[{"task_spec": "eval_prefix_gsm8k|0", "metrics": {"avg@n:n=8": 0.4, "pass@k:k=1&n=8": 0.6}, "avg8": 0.4, "pass8": 0.6}],
        task="gsm8k",
        mode="fixed_prefix",
        model_name="openai/test-model",
        api_base="http://localhost:8000/v1",
        seed=1234,
    )
    assert summary["num_runs"] == 1
    assert summary["lighteval_runs"][0]["avg8"] == 0.4
    assert summary["avg8_mean"] == 0.4
    assert summary["pass8_mean"] == 0.6
    assert "num_prompts" not in summary


def test_summarize_lighteval_results_keeps_avg8_and_pass8():
    summary = summarize_lighteval_results(
        {
            "results": {
                "eval_prefix_gsm8k|0": {
                    "avg@n:n=8": 0.4,
                    "pass@k:k=8&n=8": 0.6,
                    "pass@k:k=8&n=8_stderr": 0.01,
                }
            }
        },
        "eval_prefix_gsm8k|0",
    )
    assert summary["avg8"] == 0.4
    assert summary["pass8"] == 0.6
