import json
import os
from pathlib import Path

from datasets import load_dataset
from lighteval.metrics.metrics import Metrics
from lighteval.tasks.lighteval_task import LightevalTask, LightevalTaskConfig
from lighteval.tasks.requests import Doc

try:
    import litellm

    litellm.suppress_debug_info = True
except Exception:
    pass


ROOT = Path(__file__).resolve().parent
PREFIX_POOL_PATH = ROOT / "fixed_prefix_pool.txt"
MANIFEST_DIR = ROOT / "parameterized_fixed_prefix_manifests"

INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."
NUM_PREFIXES = 8
NUM_SAMPLES = 8
PASS_K = 8
FIXED_PREFIX_ID_ENV = "FIXED_PREFIX_ID"
GENERATION_SIZE = 32768
MANIFEST_VERSION = "single_prompt_v1"


def load_fixed_prefixes(path: Path = PREFIX_POOL_PATH, n: int = NUM_PREFIXES) -> list[dict]:
    prefixes = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            text = raw_line.strip()
            if not text or text.startswith("#"):
                continue
            prefixes.append({"prefix_id": f"fixed_{len(prefixes):02d}", "text": text})
            if len(prefixes) == n:
                break

    if len(prefixes) != n:
        raise ValueError(f"Expected {n} prefixes in {path}, found {len(prefixes)}.")
    return prefixes


def selected_prefix_index() -> int:
    raw_value = os.environ.get(FIXED_PREFIX_ID_ENV)
    if raw_value is None:
        raise ValueError(f"{FIXED_PREFIX_ID_ENV} must be set to an integer in [0, {NUM_PREFIXES - 1}].")

    try:
        prefix_index = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{FIXED_PREFIX_ID_ENV} must be an integer, got {raw_value!r}.") from exc

    if prefix_index < 0 or prefix_index >= NUM_PREFIXES:
        raise ValueError(f"{FIXED_PREFIX_ID_ENV} must be in [0, {NUM_PREFIXES - 1}], got {prefix_index}.")
    return prefix_index


def selected_prefix(prefixes: list[dict], prefix_index: int | None = None) -> dict:
    chosen_index = selected_prefix_index() if prefix_index is None else prefix_index
    return prefixes[chosen_index]


def condition_name(prefix: dict) -> str:
    return f"{prefix['prefix_id']}_fixed_prefix"


def make_prompt(question: str, prefix: str) -> str:
    return f"{prefix}\n\n{question} {INSTRUCTION}"


def gsm8k_answer(row: dict) -> str:
    return row["answer"].split("####")[-1].strip()


def direct_answer(row: dict) -> str:
    return str(row["answer"]).strip()


def metrics_math() -> list:
    return [
        Metrics.pass_at_k_math(sample_params={"k": PASS_K, "n": NUM_SAMPLES}),
        Metrics.avg_at_n_math(sample_params={"n": NUM_SAMPLES}),
    ]


DATASET_SPECS = {
    "math_500_parameterized_fixed_prefix": {
        "repo": "HuggingFaceH4/MATH-500",
        "subset": "default",
        "split": "test",
        "question_key": "problem",
        "answer_fn": direct_answer,
    },
    "gsm8k_parameterized_fixed_prefix": {
        "repo": "openai/gsm8k",
        "subset": "main",
        "split": "test",
        "question_key": "question",
        "answer_fn": gsm8k_answer,
        "stop_sequence": ["Question:"],
    },
    "aime24_parameterized_fixed_prefix": {
        "repo": "HuggingFaceH4/aime_2024",
        "subset": "default",
        "split": "train",
        "question_key": "problem",
        "answer_fn": direct_answer,
    },
    "aime25_parameterized_fixed_prefix": {
        "repo": "yentinglin/aime_2025",
        "subset": "default",
        "split": "train",
        "question_key": "problem",
        "answer_fn": direct_answer,
    },
    "amc23_parameterized_fixed_prefix": {
        "repo": "weijiezz/NuminaMath-full",
        "subset": "default",
        "split": "test_amc23",
        "question_key": "question",
        "answer_fn": direct_answer,
    },
}


def manifest_path(task_name: str, prefix_index: int) -> Path:
    return MANIFEST_DIR / f"{task_name}__prefix_{prefix_index:02d}__{MANIFEST_VERSION}.jsonl"


def iter_rows(task_name: str, cfg: dict, prefix: dict, prefix_index: int):
    dataset = load_dataset(cfg["repo"], cfg["subset"], split=cfg["split"])
    question_key = cfg["question_key"]
    answer_fn = cfg["answer_fn"]
    condition = condition_name(prefix)

    for problem_idx, row in enumerate(dataset):
        question = row[question_key]
        answer = answer_fn(row)
        problem_id = f"{task_name}:{problem_idx}"
        prompt_text = make_prompt(question, prefix["text"])

        yield {
            "task_name": task_name,
            "condition": condition,
            "problem_id": problem_id,
            "problem_index": problem_idx,
            "prefix_index": prefix_index,
            "prefix_id": prefix["prefix_id"],
            "prefix": prefix["text"],
            "question": question,
            "answer": answer,
            "prompt_text": prompt_text,
        }


def ensure_manifest(task_name: str, cfg: dict) -> Path:
    prefixes = load_fixed_prefixes()
    prefix_index = selected_prefix_index()
    path = manifest_path(task_name, prefix_index)
    if path.exists():
        return path

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    prefix = selected_prefix(prefixes, prefix_index)
    with path.open("w", encoding="utf-8") as handle:
        for row in iter_rows(task_name, cfg, prefix, prefix_index):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def parameterized_fixed_prefix_prompt(row: dict, task_name: str = None) -> Doc:
    return Doc(
        task_name=task_name,
        query=row["prompt_text"],
        choices=[row["answer"]],
        gold_index=0,
        specific={
            "condition": row["condition"],
            "problem_id": row["problem_id"],
            "problem_index": row["problem_index"],
            "prefix_index": row["prefix_index"],
            "prefix_id": row["prefix_id"],
            "prefix": row["prefix"],
            "question": row["question"],
        },
    )


def _parameterized_fixed_prefix_download_dataset_worker(task: LightevalTask):
    if task.name in DATASET_SPECS and task.dataset_path == "json":
        dataset = load_dataset("json", data_files={"train": task.dataset_config_name})
        if task.dataset_filter is not None:
            dataset = dataset.filter(task.dataset_filter)
        return dataset
    return _ORIGINAL_DOWNLOAD_DATASET_WORKER(task)


def _parameterized_fixed_prefix_get_docs(task: LightevalTask, max_samples: int | None = None) -> list[Doc]:
    if task.name not in DATASET_SPECS:
        return _ORIGINAL_GET_DOCS(task, max_samples=max_samples)

    eval_docs = task.eval_docs()
    if len(eval_docs) == 0:
        raise ValueError(f"Task {task.name} has no documents to evaluate skipping.")

    n_samples = min(max_samples, len(eval_docs)) if max_samples else len(eval_docs)
    docs = []

    for doc in eval_docs[:n_samples]:
        num_fewshots = task.dataset_config.num_fewshots
        doc.task_name = task.full_name
        doc.fewshot_samples = task.fewshot_sampler.sample_fewshot_examples(
            num_fewshots, 0, formatted_doc=doc, sampler=None
        )
        doc.sampling_methods.extend(task.sampling_methods)
        doc.generation_size = task.generation_size
        doc.use_logits = doc.use_logits if doc.use_logits is not None else True
        doc.stop_sequences = task.stop_sequence
        doc.num_samples = max(task.num_samples)
        docs.append(doc)

    return docs


_ORIGINAL_DOWNLOAD_DATASET_WORKER = LightevalTask.download_dataset_worker
_ORIGINAL_GET_DOCS = LightevalTask.get_docs
LightevalTask.download_dataset_worker = staticmethod(_parameterized_fixed_prefix_download_dataset_worker)
LightevalTask.get_docs = _parameterized_fixed_prefix_get_docs


def make_task_config(task_name: str, cfg: dict) -> LightevalTaskConfig:
    path = ensure_manifest(task_name, cfg)
    return LightevalTaskConfig(
        name=task_name,
        prompt_function=parameterized_fixed_prefix_prompt,
        hf_repo="json",
        hf_subset=str(path),
        hf_avail_splits=["train"],
        evaluation_splits=["train"],
        few_shots_split=None,
        few_shots_select=None,
        generation_size=GENERATION_SIZE,
        metrics=metrics_math(),
        stop_sequence=cfg.get("stop_sequence"),
        version=0,
    )


TASKS_TABLE = [make_task_config(task_name, cfg) for task_name, cfg in DATASET_SPECS.items()]
