from eval_prefix.run_eval import CompletedRun, _build_sample_rows, parse_args


def test_parse_args_requires_prefix_id_for_fixed_prefix():
    try:
        parse_args(
            [
                "--task",
                "gsm8k",
                "--mode",
                "fixed_prefix",
                "--model-name",
                "openai/test-model",
                "--api-base",
                "http://localhost:8000/v1",
                "--output-dir",
                "outputs/test",
            ]
        )
    except SystemExit:
        assert True
    else:
        raise AssertionError("expected argparse to exit")


def test_build_sample_rows_skips_detail_parsing_for_fixed_prefix():
    rows = _build_sample_rows(
        "gsm8k",
        "fixed_prefix",
        [
            CompletedRun(
                run_name="fixed_prefix_0",
                mode="fixed_prefix",
                prefix_id=0,
                rollout_n=8,
                output_dir="outputs/test/fixed_prefix_0",
                model_config_path="outputs/test/fixed_prefix_0/model.yaml",
                result_json_path="outputs/test/fixed_prefix_0/results.json",
                details_dir="outputs/test/fixed_prefix_0/details",
                result_summary={"task_spec": "eval_prefix_gsm8k|0", "metric_name": "extractive_match", "metric_value": 0.5},
                detail_rows=[
                    {
                        "doc": {"id": "ex-1", "query": "Question text", "choices": ["4"], "gold_index": 0},
                        "model_response": {"text": ["ANSWER: 4", "ANSWER: 5"]},
                        "metric": {"pass@k:k=1&n=2": 1.0},
                    }
                ],
            )
        ],
    )
    assert rows == []
