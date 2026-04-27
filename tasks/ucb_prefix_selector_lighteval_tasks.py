import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from lighteval.metrics.metrics import Metrics
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parent
DEFAULT_STATE_PATH = ROOT.parent / "tmp" / "ucb_prefix_state.pt"
PREFIX_POOL_PATH = ROOT / "fixed_prefix_pool.txt"
DEFAULT_FEATURE_MODEL_PATH = "/root/autodl-tmp/models/grpo-qwen2.5-1.5b-contextual-ucb_v1_step_42"
DEFAULT_FEATURE_DEVICE = "cuda"

INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."
GENERATION_SIZE = 32768
CONDITION = "ucb_selector_no_prefix_prefix0_prefix1"


def make_prompt(question: str, prefix: str | None) -> str:
    if prefix:
        return f"{prefix}\n\n{question} {INSTRUCTION}"
    return f"{question} {INSTRUCTION}"


def gsm8k_final_answer(answer: str) -> str:
    return answer.split("####")[-1].strip()


def load_first_prefixes(path: Path = PREFIX_POOL_PATH, n: int = 2) -> list[str]:
    prefixes = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            text = raw_line.strip()
            if not text or text.startswith("#"):
                continue
            prefixes.append(text)
            if len(prefixes) == n:
                break

    if len(prefixes) != n:
        raise ValueError(f"Expected at least {n} prefixes in {path}, found {len(prefixes)}.")
    return prefixes


def selector_options(state: dict) -> list[dict]:
    pool_prefixes = load_first_prefixes()
    checkpoint_prefixes = state.get("prefix_list")
    expected_checkpoint_prefixes = ["__NO_PREFIX__", *pool_prefixes]
    if checkpoint_prefixes != expected_checkpoint_prefixes:
        raise ValueError(
            "UCB checkpoint prefix_list does not match current default prefix pool arms "
            "['no_prefix', 'prefix_0', 'prefix_1']."
        )

    return [
        {"arm_index": 0, "prefix_id": "no_prefix", "prefix": None},
        {"arm_index": 1, "prefix_id": "prefix_0", "prefix": pool_prefixes[0]},
        {"arm_index": 2, "prefix_id": "prefix_1", "prefix": pool_prefixes[1]},
    ]


class UCBPrefixSelector:
    def __init__(self, state_path: Path, feature_model_path: str, feature_device: str):
        self.state_path = state_path
        self.feature_model_path = feature_model_path
        self.device = torch.device(feature_device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("UCB_FEATURE_DEVICE=cuda was requested, but CUDA is not available.")

        self.state = torch.load(state_path, map_location="cpu", weights_only=False)
        if self.state.get("mode") != "contextual":
            raise ValueError(f"Expected contextual UCB state, got mode={self.state.get('mode')!r}.")

        contextual = self.state["contextual"]
        bandit = contextual["bandit"]
        self.options = selector_options(self.state)
        self.projector_matrix = np.asarray(contextual["projector_matrix"], dtype=np.float32)
        self.a_inv = np.asarray(bandit["A_inv"], dtype=np.float32)
        self.b = np.asarray(bandit["b"], dtype=np.float32)
        self.arm_alphas = np.asarray(bandit["arm_alphas"], dtype=np.float32)
        self.theta = np.einsum("aij,aj->ai", self.a_inv, self.b)
        self.tokenizer = AutoTokenizer.from_pretrained(feature_model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            feature_model_path,
            torch_dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            trust_remote_code=True,
        ).to(self.device)
        self.model.eval()
        self.num_selected = 0

    @torch.inference_mode()
    def prompt_feature(self, question: str) -> np.ndarray:
        prompt = make_prompt(question, prefix=None)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=8192)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        outputs = self.model(**inputs, output_hidden_states=True, use_cache=False)
        last_hidden = outputs.hidden_states[-1][0, -1].detach().float().cpu().numpy()
        if last_hidden.shape[0] != self.projector_matrix.shape[0]:
            raise ValueError(
                f"Feature dimension {last_hidden.shape[0]} does not match projector "
                f"input dimension {self.projector_matrix.shape[0]}."
            )
        return last_hidden @ self.projector_matrix

    def score_arms(self, feature: np.ndarray) -> np.ndarray:
        exploitation = self.theta @ feature
        uncertainty = np.sqrt(np.einsum("i,aij,j->a", feature, self.a_inv, feature).clip(min=0.0))
        return exploitation + self.arm_alphas * uncertainty

    def select(self, question: str) -> dict:
        self.num_selected += 1
        if self.num_selected == 1 or self.num_selected % 50 == 0:
            print(f"[ucb-prefix-selector] selecting prompt {self.num_selected}", file=sys.stderr, flush=True)

        feature = self.prompt_feature(question)
        scores = self.score_arms(feature)
        selected_idx = int(np.argmax(scores))
        option = dict(self.options[selected_idx])
        option["ucb_scores"] = [float(score) for score in scores]
        return option


@lru_cache(maxsize=1)
def get_selector() -> UCBPrefixSelector:
    state_path = Path(os.environ.get("UCB_PREFIX_STATE_PATH", DEFAULT_STATE_PATH))
    feature_model_path = os.environ.get("UCB_FEATURE_MODEL_PATH", DEFAULT_FEATURE_MODEL_PATH)
    feature_device = os.environ.get("UCB_FEATURE_DEVICE", DEFAULT_FEATURE_DEVICE)
    return UCBPrefixSelector(
        state_path=state_path,
        feature_model_path=feature_model_path,
        feature_device=feature_device,
    )


def selected_doc(question: str, answer: str, task_name: str | None = None) -> Doc:
    selection = get_selector().select(question)
    return Doc(
        task_name=task_name,
        query=make_prompt(question, selection["prefix"]),
        choices=[answer],
        gold_index=0,
        specific={
            "condition": CONDITION,
            "selector_state_path": str(Path(os.environ.get("UCB_PREFIX_STATE_PATH", DEFAULT_STATE_PATH))),
            "feature_model_path": os.environ.get("UCB_FEATURE_MODEL_PATH", DEFAULT_FEATURE_MODEL_PATH),
            "feature_device": os.environ.get("UCB_FEATURE_DEVICE", DEFAULT_FEATURE_DEVICE),
            "selected_arm_index": selection["arm_index"],
            "selected_prefix_id": selection["prefix_id"],
            "selected_prefix": selection["prefix"],
            "ucb_scores": selection["ucb_scores"],
            "question": question,
        },
    )


def math_500_ucb_prefix_selector_prompt(line: dict, task_name: str = None) -> Doc:
    return selected_doc(line["problem"], str(line["answer"]).strip(), task_name=task_name)


def gsm8k_ucb_prefix_selector_prompt(line: dict, task_name: str = None) -> Doc:
    return selected_doc(line["question"], gsm8k_final_answer(line["answer"]), task_name=task_name)


def aime_ucb_prefix_selector_prompt(line: dict, task_name: str = None) -> Doc:
    return selected_doc(line["problem"], str(line["answer"]).strip(), task_name=task_name)


def amc_ucb_prefix_selector_prompt(line: dict, task_name: str = None) -> Doc:
    return selected_doc(line["question"], str(line["answer"]).strip(), task_name=task_name)


def metrics_math8():
    return [
        Metrics.pass_at_k_math(sample_params={"k": 8, "n": 8}),
        Metrics.avg_at_n_math(sample_params={"n": 8}),
    ]


def metrics_math16():
    return [
        Metrics.pass_at_k_math(sample_params={"k": 16, "n": 16}),
        Metrics.avg_at_n_math(sample_params={"n": 16}),
    ]


math_500_ucb_prefix_selector = LightevalTaskConfig(
    name="math_500_ucb_prefix_selector",
    prompt_function=math_500_ucb_prefix_selector_prompt,
    hf_repo="HuggingFaceH4/MATH-500",
    hf_subset="default",
    hf_avail_splits=["test"],
    evaluation_splits=["test"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=GENERATION_SIZE,
    metrics=metrics_math8(),
    version=0,
)


gsm8k_ucb_prefix_selector = LightevalTaskConfig(
    name="gsm8k_ucb_prefix_selector",
    prompt_function=gsm8k_ucb_prefix_selector_prompt,
    hf_repo="openai/gsm8k",
    hf_subset="main",
    hf_avail_splits=["train", "test"],
    evaluation_splits=["test"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=GENERATION_SIZE,
    metrics=metrics_math8(),
    stop_sequence=["Question:"],
    version=0,
)


aime24_ucb_prefix_selector = LightevalTaskConfig(
    name="aime24_ucb_prefix_selector",
    prompt_function=aime_ucb_prefix_selector_prompt,
    hf_repo="HuggingFaceH4/aime_2024",
    hf_subset="default",
    hf_avail_splits=["train"],
    evaluation_splits=["train"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=GENERATION_SIZE,
    metrics=metrics_math16(),
    version=0,
)


aime25_ucb_prefix_selector = LightevalTaskConfig(
    name="aime25_ucb_prefix_selector",
    prompt_function=aime_ucb_prefix_selector_prompt,
    hf_repo="yentinglin/aime_2025",
    hf_subset="default",
    hf_avail_splits=["train"],
    evaluation_splits=["train"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=GENERATION_SIZE,
    metrics=metrics_math16(),
    version=0,
)


amc23_ucb_prefix_selector = LightevalTaskConfig(
    name="amc23_ucb_prefix_selector",
    prompt_function=amc_ucb_prefix_selector_prompt,
    hf_repo="weijiezz/NuminaMath-full",
    hf_subset="default",
    hf_avail_splits=["test_amc23"],
    evaluation_splits=["test_amc23"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=GENERATION_SIZE,
    metrics=metrics_math16(),
    version=0,
)


TASKS_TABLE = [
    math_500_ucb_prefix_selector,
    gsm8k_ucb_prefix_selector,
    aime24_ucb_prefix_selector,
    aime25_ucb_prefix_selector,
    amc23_ucb_prefix_selector,
]
