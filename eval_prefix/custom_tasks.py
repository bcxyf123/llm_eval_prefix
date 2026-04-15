from __future__ import annotations

import os

from inspect_ai.dataset import Sample
from inspect_ai.scorer import model_graded_fact
from inspect_ai.solver import generate, prompt_template

from eval_prefix.constants import (
    CUSTOM_GSM8K_NAME,
    CUSTOM_MATH500_NAME,
    EXPERIMENT_PREFIX_ENV,
)
from lighteval.metrics.metrics import Metrics, math_scorer
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc


INSTRUCTION_FOLLOWING = (
    "Take a deep breath and work on this problem step-by-step and output the final "
    "answer within \\boxed{}."
)

GSM8K_PROMPT_TEMPLATE = """
Solve the following math problem step by step. The last line of your
response should be of the form "ANSWER: $ANSWER" (without quotes)
where $ANSWER is the answer to the problem.

{prompt}

Remember to put your answer on its own line at the end in the form
"ANSWER: $ANSWER" (without quotes) where $ANSWER is the answer to
the problem, and you do not need to use a \\boxed command.

Reasoning:
""".strip()

MATH500_PROMPT_TEMPLATE = """
Solve the following problem. The final line of your response MUST be of the following format:
"ANSWER: $ANSWER" (without quotes) where $ANSWER is the final answer. Think step by step before answering.

{prompt}
""".strip()


def append_instruction(question: str) -> str:
    return f"{question} {INSTRUCTION_FOLLOWING}"


def prepend_experiment_prefix(question: str) -> str:
    prefix = os.environ.get(EXPERIMENT_PREFIX_ENV, "").strip()
    if not prefix:
        return question
    return f"{prefix}\n\n{question}"


def build_question(question: str) -> str:
    return prepend_experiment_prefix(append_instruction(question))


def gsm8k_record_to_sample(record):
    delimiter = "####"
    input_text = build_question(record["question"])
    answer_parts = record["answer"].split(delimiter)
    target = answer_parts.pop().strip()
    reasoning = delimiter.join(answer_parts)
    return Sample(input=input_text, target=target, metadata={"reasoning": reasoning.strip()})


def gsm8k_sample_to_fewshot(sample):
    return f"{sample.input}\n\nReasoning:\n{sample.metadata['reasoning']}\n\nANSWER: {sample.target}"


def gsm8k_prompt(line, task_name: str | None = None):
    question = build_question(line["question"])
    return Doc(
        task_name=task_name,
        query=f"Question: {question}\nAnswer:",
        choices=[f" {line['answer']}"],
        gold_index=0,
    )


def math500_record_to_sample(record):
    query = build_question(record["problem"])
    target = record["answer"]
    return Sample(input=query, target=target)


def math500_prompt(line, task_name: str | None = None):
    problem = build_question(line["problem"])
    query = MATH500_PROMPT_TEMPLATE.format(prompt=problem)
    return Doc(
        task_name=task_name,
        query=query,
        choices=[f"ANSWER: {line['solution']}"],
        gold_index=0,
    )


gsm8k = LightevalTaskConfig(
    name=CUSTOM_GSM8K_NAME,
    prompt_function=gsm8k_prompt,
    sample_fields=gsm8k_record_to_sample,
    sample_to_fewshot=gsm8k_sample_to_fewshot,
    solver=[prompt_template(GSM8K_PROMPT_TEMPLATE), generate(cache=True)],
    scorer=math_scorer(),
    hf_repo="openai/gsm8k",
    hf_subset="main",
    hf_avail_splits=["train", "test"],
    evaluation_splits=["test"],
    few_shots_split=None,
    few_shots_select="random_sampling_from_train",
    generation_size=256,
    metrics=[Metrics.expr_gold_metric],
    stop_sequence=["Question:"],
    version=1,
)


math_500 = LightevalTaskConfig(
    name=CUSTOM_MATH500_NAME,
    prompt_function=math500_prompt,
    hf_repo="HuggingFaceH4/MATH-500",
    hf_subset="default",
    hf_avail_splits=["test"],
    evaluation_splits=["test"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=32768,
    metrics=[Metrics.pass_at_k_math(sample_params={"k": 1})],
    version=3,
    sample_fields=math500_record_to_sample,
    solver=[prompt_template(MATH500_PROMPT_TEMPLATE), generate(cache=True)],
    scorer=model_graded_fact(),
)


TASKS_TABLE = [gsm8k, math_500]
