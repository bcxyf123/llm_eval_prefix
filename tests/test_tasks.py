from eval_prefix.custom_tasks import (
    EXPERIMENT_PREFIX_ENV,
    INSTRUCTION_FOLLOWING,
    append_instruction,
    build_question,
)
from eval_prefix.tasks import get_task_spec


def test_get_task_spec_maps_math500_to_lighteval_name():
    assert get_task_spec("math500") == "eval_prefix_math_500|0"


def test_append_instruction_adds_training_suffix():
    prompt = append_instruction("Solve x+1=2.")
    assert prompt.endswith(INSTRUCTION_FOLLOWING)


def test_build_question_prepends_experiment_prefix(monkeypatch):
    monkeypatch.setenv(EXPERIMENT_PREFIX_ENV, "Prefix text")
    question = build_question("What is 2+2?")
    assert question.startswith("Prefix text\n\n")
    assert question.endswith(INSTRUCTION_FOLLOWING)
