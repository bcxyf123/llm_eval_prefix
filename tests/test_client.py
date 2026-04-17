from eval_prefix.client import (
    LightevalInvocationError,
    build_lighteval_command,
    normalize_litellm_model_name,
    run_lighteval_command,
    write_model_config,
)


def test_build_lighteval_command_includes_save_details():
    command = build_lighteval_command(
        lighteval_bin="/tmp/lighteval",
        model_config_path="/tmp/model.yaml",
        task_spec="gsm8k|0",
        output_dir="/tmp/out",
        custom_tasks=None,
        max_samples=5,
    )
    assert "--save-details" in command
    assert command[-2:] == ["--max-samples", "5"]


def test_write_model_config_writes_endpoint_settings(tmp_path):
    path = write_model_config(
        tmp_path / "model.yaml",
        model_name="openai/test-model",
        api_base="http://127.0.0.1:8000/v1",
        api_key="EMPTY",
        temperature=0.7,
        top_p=0.8,
        max_tokens=256,
        num_samples=8,
        timeout_seconds=None,
    )
    text = path.read_text(encoding="utf-8")
    assert "model_name: openai/test-model" in text
    assert "base_url: http://127.0.0.1:8000/v1" in text
    assert "extractive_match:" in text
    assert "avg@n:" in text
    assert "num_samples: 8" in text


def test_normalize_litellm_model_name_adds_openai_prefix():
    assert normalize_litellm_model_name("qwen2.5-1.5b-instruct") == "openai/qwen2.5-1.5b-instruct"
    assert normalize_litellm_model_name("openai/qwen2.5-1.5b-instruct") == "openai/qwen2.5-1.5b-instruct"


def test_run_lighteval_command_raises_structured_error():
    try:
        run_lighteval_command(["/bin/sh", "-c", "echo boom >&2; exit 7"])
    except LightevalInvocationError as exc:
        assert exc.returncode == 7
        assert "boom" in exc.stderr
        assert exc.stdout == ""
    else:
        raise AssertionError("expected LightevalInvocationError")
