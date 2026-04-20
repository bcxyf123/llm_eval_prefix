import hashlib
import json
import random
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
MANIFEST_DIR = ROOT / "random_prefix_manifests"

INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."
NUM_PREFIXES_PER_PROBLEM = 8
RANDOM_SEED = 0
CONDITION = f"random_8prefix_seed{RANDOM_SEED}_1rollout"
GENERATION_SIZE = 32768


def load_prefix_pool(path: Path = PREFIX_POOL_PATH) -> list[dict]:
    prefixes = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            text = raw_line.strip()
            if not text or text.startswith("#"):
                continue
            prefixes.append({"prefix_id": f"pool_{len(prefixes):04d}", "text": text})

    if len(prefixes) < NUM_PREFIXES_PER_PROBLEM:
        raise ValueError(
            f"Expected at least {NUM_PREFIXES_PER_PROBLEM} prefixes in {path}, found {len(prefixes)}."
        )
    return prefixes


def make_prompt(question: str, prefix: str) -> str:
    return f"{prefix}\n\n{question} {INSTRUCTION}"


def stable_seed(*parts: object) -> int:
    text = "::".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def sample_prefixes_for_problem(prefix_pool: list[dict], task_name: str, problem_idx: int) -> list[dict]:
    rng = random.Random(stable_seed(RANDOM_SEED, task_name, problem_idx))
    return rng.sample(prefix_pool, NUM_PREFIXES_PER_PROBLEM)


def gsm8k_answer(row: dict) -> str:
    return row["answer"].split("####")[-1].strip()


def direct_answer(row: dict) -> str:
    return str(row["answer"]).strip()


DATASET_SPECS = {
    "math_500_random_prefix": {
        "repo": "HuggingFaceH4/MATH-500",
        "subset": "default",
        "split": "test",
        "question_key": "problem",
        "answer_fn": direct_answer,
    },
    "gsm8k_random_prefix": {
        "repo": "openai/gsm8k",
        "subset": "main",
        "split": "test",
        "question_key": "question",
        "answer_fn": gsm8k_answer,
    },
    "aime24_random_prefix": {
        "repo": "HuggingFaceH4/aime_2024",
        "subset": "default",
        "split": "train",
        "question_key": "problem",
        "answer_fn": direct_answer,
    },
    "aime25_random_prefix": {
        "repo": "yentinglin/aime_2025",
        "subset": "default",
        "split": "train",
        "question_key": "problem",
        "answer_fn": direct_answer,
    },
    "amc23_random_prefix": {
        "repo": "weijiezz/NuminaMath-full",
        "subset": "default",
        "split": "test_amc23",
        "question_key": "question",
        "answer_fn": direct_answer,
    },
}


def manifest_path(task_name: str) -> Path:
    return MANIFEST_DIR / f"{task_name}_seed{RANDOM_SEED}.jsonl"


def iter_expanded_rows(task_name: str, cfg: dict, prefix_pool: list[dict]):
    dataset = load_dataset(cfg["repo"], cfg["subset"], split=cfg["split"])
    question_key = cfg["question_key"]
    answer_fn = cfg["answer_fn"]

    for problem_idx, row in enumerate(dataset):
        question = row[question_key]
        answer = answer_fn(row)
        problem_id = f"{task_name}:{problem_idx}"
        prefixes = sample_prefixes_for_problem(prefix_pool, task_name, problem_idx)

        for attempt_id, prefix in enumerate(prefixes):
            yield {
                "task_name": task_name,
                "condition": CONDITION,
                "seed": RANDOM_SEED,
                "problem_id": problem_id,
                "problem_index": problem_idx,
                "attempt_id": attempt_id,
                "prefix_id": prefix["prefix_id"],
                "prefix": prefix["text"],
                "question": question,
                "answer": answer,
                "prompt_text": make_prompt(question, prefix["text"]),
            }


def ensure_manifest(task_name: str, cfg: dict) -> Path:
    path = manifest_path(task_name)
    if path.exists():
        return path

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    prefix_pool = load_prefix_pool()
    with path.open("w", encoding="utf-8") as handle:
        for row in iter_expanded_rows(task_name, cfg, prefix_pool):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def random_prefix_prompt(row: dict, task_name: str = None) -> Doc:
    return Doc(
        task_name=task_name,
        query=row["prompt_text"],
        choices=[row["answer"]],
        gold_index=0,
        specific={
            "condition": row["condition"],
            "seed": row["seed"],
            "problem_id": row["problem_id"],
            "problem_index": row["problem_index"],
            "attempt_id": row["attempt_id"],
            "prefix_id": row["prefix_id"],
            "prefix": row["prefix"],
            "question": row["question"],
        },
    )


def _random_prefix_download_dataset_worker(task: LightevalTask):
    if task.name in DATASET_SPECS and task.dataset_path == "json":
        dataset = load_dataset("json", data_files={"train": task.dataset_config_name})
        if task.dataset_filter is not None:
            dataset = dataset.filter(task.dataset_filter)
        return dataset
    return _ORIGINAL_DOWNLOAD_DATASET_WORKER(task)


def _random_prefix_get_docs(task: LightevalTask, max_samples: int | None = None) -> list[Doc]:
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
LightevalTask.download_dataset_worker = staticmethod(_random_prefix_download_dataset_worker)
LightevalTask.get_docs = _random_prefix_get_docs


def make_task_config(task_name: str, cfg: dict) -> LightevalTaskConfig:
    path = ensure_manifest(task_name, cfg)
    return LightevalTaskConfig(
        name=task_name,
        prompt_function=random_prefix_prompt,
        hf_repo="json",
        hf_subset=str(path),
        hf_avail_splits=["train"],
        evaluation_splits=["train"],
        few_shots_split=None,
        few_shots_select=None,
        generation_size=GENERATION_SIZE,
        metrics=[Metrics.pass_at_k_math(sample_params={"k": 1, "n": 1})],
        version=0,
    )


TASKS_TABLE = [make_task_config(task_name, cfg) for task_name, cfg in DATASET_SPECS.items()]
