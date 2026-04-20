import os

from inspect_ai.dataset import Sample
from inspect_ai.scorer import model_graded_fact
from inspect_ai.solver import generate, prompt_template

from lighteval.metrics.metrics import Metrics
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc

try:
    import litellm

    litellm.suppress_debug_info = True
except Exception:
    pass


instruction_following = "Let's think step by step and output the final answer within \\boxed{}."
GENERATE_CACHE = os.environ.get("INSPECT_GENERATE_CACHE", "").lower() in {"1", "true", "yes"}

num_samples_math500 = 8
pass_k_math500 = 8

num_samples_amc = 16
pass_k_amc = 16

num_samples_aime = 16
pass_k_aime = 16


def make_verl_query(question):
    return question + " " + instruction_following


def metrics_math500():
    return [
        Metrics.pass_at_k_math(sample_params={"k": pass_k_math500, "n": num_samples_math500}),
        Metrics.avg_at_n_math(sample_params={"n": num_samples_math500}),
    ]


def metrics_amc():
    return [
        Metrics.pass_at_k_math(sample_params={"k": pass_k_amc, "n": num_samples_amc}),
        Metrics.avg_at_n_math(sample_params={"n": num_samples_amc}),
    ]


def metrics_aime():
    return [
        Metrics.pass_at_k_math(sample_params={"k": pass_k_aime, "n": num_samples_aime}),
        Metrics.avg_at_n_math(sample_params={"n": num_samples_aime}),
    ]


def gsm8k_final_answer(answer):
    return answer.split("####")[-1].strip()


def math_500_verl_prompt(line, task_name: str = None):
    return Doc(
        task_name=task_name,
        query=make_verl_query(line["problem"]),
        choices=[line["answer"]],
        gold_index=0,
    )


def math_record_to_sample(record):
    query = record["problem"] + " " + instruction_following
    target = record["answer"]
    return Sample(input=query, target=target)


def gsm8k_verl_prompt(line, task_name: str = None):
    return Doc(
        task_name=task_name,
        query=make_verl_query(line["question"]),
        choices=[gsm8k_final_answer(line["answer"])],
        gold_index=0,
    )


def gsm8k_record_to_sample(record):
    return Sample(input=record["question"] + " " + instruction_following, target=gsm8k_final_answer(record["answer"]))


def aime_verl_prompt(line, task_name: str = None):
    return Doc(
        task_name=task_name,
        query=make_verl_query(line["problem"]),
        choices=[line["answer"]],
        gold_index=0,
    )


def aime_record_to_sample(record):
    return Sample(input=record["problem"] + " " + instruction_following, target=record["answer"])


def numina_verl_prompt(line, task_name: str = None):
    return Doc(
        task_name=task_name,
        query=make_verl_query(line["question"]),
        choices=[line["answer"]],
        gold_index=0,
    )


def numina_record_to_sample(record):
    return Sample(input=record["question"] + " " + instruction_following, target=record["answer"])


math_500_verl = LightevalTaskConfig(
    name="math_500_verl",
    prompt_function=math_500_verl_prompt,
    hf_repo="HuggingFaceH4/MATH-500",
    hf_subset="default",
    hf_avail_splits=["test"],
    evaluation_splits=["test"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=32768,
    metrics=metrics_math500(),
    version=0,
    sample_fields=math_record_to_sample,
    solver=[prompt_template("{prompt}"), generate(cache=GENERATE_CACHE)],
    scorer=model_graded_fact(),
)


gsm8k_verl = LightevalTaskConfig(
    name="gsm8k_verl",
    prompt_function=gsm8k_verl_prompt,
    sample_fields=gsm8k_record_to_sample,
    hf_repo="openai/gsm8k",
    hf_subset="main",
    hf_avail_splits=["train", "test"],
    evaluation_splits=["test"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=32768,
    metrics=metrics_math500(),
    stop_sequence=["Question:"],
    version=0,
    solver=[prompt_template("{prompt}"), generate(cache=GENERATE_CACHE)],
)


aime24_verl = LightevalTaskConfig(
    name="aime24_verl",
    prompt_function=aime_verl_prompt,
    sample_fields=aime_record_to_sample,
    hf_repo="HuggingFaceH4/aime_2024",
    hf_subset="default",
    hf_avail_splits=["train"],
    evaluation_splits=["train"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=32768,
    metrics=metrics_aime(),
    version=0,
    solver=[prompt_template("{prompt}"), generate(cache=GENERATE_CACHE)],
)


aime25_verl = LightevalTaskConfig(
    name="aime25_verl",
    prompt_function=aime_verl_prompt,
    sample_fields=aime_record_to_sample,
    hf_repo="yentinglin/aime_2025",
    hf_subset="default",
    hf_avail_splits=["train"],
    evaluation_splits=["train"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=32768,
    metrics=metrics_aime(),
    version=0,
    solver=[prompt_template("{prompt}"), generate(cache=GENERATE_CACHE)],
)


amc23_verl = LightevalTaskConfig(
    name="amc23_verl",
    prompt_function=numina_verl_prompt,
    sample_fields=numina_record_to_sample,
    hf_repo="weijiezz/NuminaMath-full",
    hf_subset="default",
    hf_avail_splits=["test_amc23"],
    evaluation_splits=["test_amc23"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=32768,
    metrics=metrics_amc(),
    version=0,
    solver=[prompt_template("{prompt}"), generate(cache=GENERATE_CACHE)],
)


TASKS_TABLE = [
    math_500_verl,
    gsm8k_verl,
    aime24_verl,
    aime25_verl,
    amc23_verl,
]
