# Random Prefix LightEval Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the random-prefix evaluation file for the paradigm `1 prompt -> 8 random prefixes from the pool -> 1 rollout each`, using vLLM + LightEval while preserving the verl chat-message prompt format.

**Architecture:** Use one standalone custom LightEval task file that materializes seeded expanded JSONL manifests, one row per `(problem, sampled prefix)` attempt. LightEval performs generation and saves details; grouped post-processing computes `pass@8` and `avg@8` per original problem.

**Tech Stack:** Python, LightEval custom tasks, Hugging Face `datasets`, vLLM OpenAI-compatible endpoint via LiteLLM, JSONL manifests, deterministic Python `random.Random`.

---

## Scope And Assumptions

- This plan only covers the random-prefix condition.
- The base and fixed-prefix evaluation files should not be modified.
- New files must be created under `C:\Users\csyfxu\codex_generations`.
- The prefix pool is a text file with one prefix per line.
- For each problem, sample exactly 8 prefixes from the pool.
- Sampling is deterministic given a seed.
- Sampling should be without replacement when the prefix pool has at least 8 entries.
- Sampling should fail clearly when the prefix pool has fewer than 8 entries. Do not silently sample with replacement.
- The LightEval prompt must preserve the verl chat-message shape:

```python
[
    {
        "role": "user",
        "content": f"{prefix}\n\n{question} Let's think step by step and output the final answer within \\boxed{{}}."
    }
]
```

- Run LightEval with `--use-chat-template`.
- Do not use a system prompt unless the training parquet also used a system message.
- Do not use LightEval built-in `pass_at_k_math(k=8, n=8)` as the final random-prefix metric, because each of the 8 attempts has a different query. Compute grouped `pass@8` and `avg@8` after generation.

---

## File Structure

Create:

- `C:\Users\csyfxu\codex_generations\random_prefix_lighteval_tasks.py`

Responsibility:

- Load the full prefix pool.
- Deterministically sample 8 random prefixes per problem using a global seed and the problem id.
- Build expanded JSONL manifests for target datasets.
- Register LightEval custom tasks backed by those manifests.
- Store metadata needed for grouped scoring.

Reuse:

- `C:\Users\csyfxu\codex_generations\fixed_prefix_pool.txt` if the same prompt pool should be used.

Or create:

- `C:\Users\csyfxu\codex_generations\random_prefix_pool.txt`

Responsibility:

- One prefix per line.
- Empty lines and lines starting with `#` are ignored.

Create later if not already shared:

- `C:\Users\csyfxu\codex_generations\score_prefix_results.py`

Responsibility:

- Group LightEval output by `(task_name, problem_id)`.
- Compute `pass@8` and `avg@8`.

Do not modify:

- Existing base evaluation file.
- Existing fixed-prefix task file.
- Existing LightEval source files.

---

## Chunk 1: Create Random-Prefix Task File Skeleton

### Task 1: Add Imports, Constants, And Prefix Loading

**Files:**
- Create: `C:\Users\csyfxu\codex_generations\random_prefix_lighteval_tasks.py`

- [ ] **Step 1: Create the file with imports**

Use only the imports needed:

```python
import hashlib
import json
import random
from pathlib import Path

from datasets import load_dataset
from lighteval.metrics.metrics import Metrics
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc
```

- [ ] **Step 2: Add constants**

Implementation:

```python
ROOT = Path(__file__).resolve().parent
PREFIX_POOL_PATH = ROOT / "random_prefix_pool.txt"
MANIFEST_DIR = ROOT / "random_prefix_manifests"

INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."
NUM_PREFIXES_PER_PROBLEM = 8
RANDOM_SEED = 0
CONDITION = f"random_8prefix_seed{RANDOM_SEED}_1rollout"
GENERATION_SIZE = 32768
```

If you want to share the fixed-prefix pool file, use this instead:

```python
PREFIX_POOL_PATH = ROOT / "fixed_prefix_pool.txt"
```

- [ ] **Step 3: Add `load_prefix_pool`**

Implementation:

```python
def load_prefix_pool(path: Path = PREFIX_POOL_PATH) -> list[dict]:
    prefixes = []
    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            text = raw_line.strip()
            if not text or text.startswith("#"):
                continue
            prefixes.append({"prefix_id": f"pool_{len(prefixes):04d}", "text": text})

    if len(prefixes) < NUM_PREFIXES_PER_PROBLEM:
        raise ValueError(
            f"Expected at least {NUM_PREFIXES_PER_PROBLEM} prefixes in {path}, found {len(prefixes)}."
        )
    return prefixes
```

- [ ] **Step 4: Add `make_prompt`**

Implementation:

```python
def make_prompt(question: str, prefix: str) -> list[dict]:
    content = f"{prefix}\n\n{question} {INSTRUCTION}"
    return [{"role": "user", "content": content}]
```

- [ ] **Step 5: Validate syntax**

Run:

```bash
python -m py_compile C:/Users/csyfxu/codex_generations/random_prefix_lighteval_tasks.py
```

Expected:

```text
exit code 0
```

---

## Chunk 2: Add Deterministic Random Sampling

### Task 2: Sample 8 Prefixes Per Problem Reproducibly

**Files:**
- Modify: `C:\Users\csyfxu\codex_generations\random_prefix_lighteval_tasks.py`

- [ ] **Step 1: Add a stable per-problem seed helper**

Do not use Python's built-in `hash()`, because it is randomized across processes.

Implementation:

```python
def stable_seed(*parts: object) -> int:
    text = "::".join(str(part) for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)
```

- [ ] **Step 2: Add `sample_prefixes_for_problem`**

Implementation:

```python
def sample_prefixes_for_problem(prefix_pool: list[dict], task_name: str, problem_idx: int) -> list[dict]:
    rng = random.Random(stable_seed(RANDOM_SEED, task_name, problem_idx))
    return rng.sample(prefix_pool, NUM_PREFIXES_PER_PROBLEM)
```

Rationale:

- The same problem always gets the same 8 prefixes for the same seed.
- Different problems get different prefix samples.
- Different task names do not accidentally share identical prefix assignments for the same index.

- [ ] **Step 3: Validate determinism**

Run:

```bash
python - <<'PY'
import importlib.util
from pathlib import Path

path = Path("C:/Users/csyfxu/codex_generations/random_prefix_lighteval_tasks.py")
spec = importlib.util.spec_from_file_location("random_prefix_tasks", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

pool = [{"prefix_id": f"p{i}", "text": str(i)} for i in range(20)]
a = mod.sample_prefixes_for_problem(pool, "math_500_random_prefix", 0)
b = mod.sample_prefixes_for_problem(pool, "math_500_random_prefix", 0)
c = mod.sample_prefixes_for_problem(pool, "math_500_random_prefix", 1)

assert a == b
assert a != c
assert len(a) == 8
assert len({x["prefix_id"] for x in a}) == 8
print([x["prefix_id"] for x in a])
print([x["prefix_id"] for x in c])
PY
```

Expected:

```text
Two different deterministic prefix-id lists are printed
```

PowerShell equivalent:

```powershell
@'
import importlib.util
from pathlib import Path

path = Path("C:/Users/csyfxu/codex_generations/random_prefix_lighteval_tasks.py")
spec = importlib.util.spec_from_file_location("random_prefix_tasks", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

pool = [{"prefix_id": f"p{i}", "text": str(i)} for i in range(20)]
a = mod.sample_prefixes_for_problem(pool, "math_500_random_prefix", 0)
b = mod.sample_prefixes_for_problem(pool, "math_500_random_prefix", 0)
c = mod.sample_prefixes_for_problem(pool, "math_500_random_prefix", 1)

assert a == b
assert a != c
assert len(a) == 8
assert len({x["prefix_id"] for x in a}) == 8
print([x["prefix_id"] for x in a])
print([x["prefix_id"] for x in c])
'@ | python -
```

---

## Chunk 3: Add Dataset Specs

### Task 3: Mirror The Fixed-Prefix Dataset Coverage

**Files:**
- Modify: `C:\Users\csyfxu\codex_generations\random_prefix_lighteval_tasks.py`

- [ ] **Step 1: Add answer helpers**

Implementation:

```python
def gsm8k_answer(row: dict) -> str:
    return row["answer"].split("####")[-1].strip()


def direct_answer(row: dict) -> str:
    return str(row["answer"]).strip()
```

- [ ] **Step 2: Add dataset specs**

Implementation:

```python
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
```

- [ ] **Step 3: Validate schema for one sample per dataset**

Run:

```bash
python - <<'PY'
from datasets import load_dataset
import importlib.util
from pathlib import Path

path = Path("C:/Users/csyfxu/codex_generations/random_prefix_lighteval_tasks.py")
spec = importlib.util.spec_from_file_location("random_prefix_tasks", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

for name, cfg in mod.DATASET_SPECS.items():
    ds = load_dataset(cfg["repo"], cfg["subset"], split=cfg["split"])
    row = ds[0]
    assert cfg["question_key"] in row, (name, row.keys())
    answer = cfg["answer_fn"](row)
    assert isinstance(answer, str) and answer, name
    print(name, "ok", row[cfg["question_key"]][:80], "=>", answer)
PY
```

Expected:

```text
Each dataset prints "ok" with a non-empty question and answer
```

---

## Chunk 4: Materialize Random-Prefix Manifests

### Task 4: Build Expanded JSONL Rows

**Files:**
- Modify: `C:\Users\csyfxu\codex_generations\random_prefix_lighteval_tasks.py`
- Creates at runtime: `C:\Users\csyfxu\codex_generations\random_prefix_manifests\*.jsonl`

- [ ] **Step 1: Add `manifest_path`**

Implementation:

```python
def manifest_path(task_name: str) -> Path:
    return MANIFEST_DIR / f"{task_name}_seed{RANDOM_SEED}.jsonl"
```

- [ ] **Step 2: Add `iter_expanded_rows`**

Implementation:

```python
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
                "prompt": make_prompt(question, prefix["text"]),
            }
```

- [ ] **Step 3: Add `ensure_manifest`**

Implementation:

```python
def ensure_manifest(task_name: str, cfg: dict) -> Path:
    path = manifest_path(task_name)
    if path.exists():
        return path

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    prefix_pool = load_prefix_pool()
    with path.open("w", encoding="utf-8") as f:
        for row in iter_expanded_rows(task_name, cfg, prefix_pool):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path
```

- [ ] **Step 4: Validate one manifest**

Run:

```bash
python - <<'PY'
import json
import importlib.util
from pathlib import Path

path = Path("C:/Users/csyfxu/codex_generations/random_prefix_lighteval_tasks.py")
spec = importlib.util.spec_from_file_location("random_prefix_tasks", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

manifest = mod.ensure_manifest("math_500_random_prefix", mod.DATASET_SPECS["math_500_random_prefix"])
rows = [json.loads(line) for _, line in zip(range(8), manifest.open(encoding="utf-8"))]

assert len(rows) == 8
assert len({r["problem_id"] for r in rows}) == 1
assert len({r["prefix_id"] for r in rows}) == 8
assert all(r["seed"] == mod.RANDOM_SEED for r in rows)
assert rows[0]["prompt"][0]["role"] == "user"
assert "boxed" in rows[0]["prompt"][0]["content"]
print(manifest)
print([r["prefix_id"] for r in rows])
print(rows[0])
PY
```

Expected:

```text
The manifest path, eight sampled prefix ids, and the first row are printed
```

- [ ] **Step 5: Validate manifest reproducibility**

Delete the manifest file, regenerate it, and confirm the first 8 prefix ids are identical.

Run:

```bash
python - <<'PY'
import json
import importlib.util
from pathlib import Path

path = Path("C:/Users/csyfxu/codex_generations/random_prefix_lighteval_tasks.py")
spec = importlib.util.spec_from_file_location("random_prefix_tasks", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

manifest = mod.ensure_manifest("math_500_random_prefix", mod.DATASET_SPECS["math_500_random_prefix"])
first_ids = [json.loads(line)["prefix_id"] for _, line in zip(range(8), manifest.open(encoding="utf-8"))]
manifest.unlink()
manifest = mod.ensure_manifest("math_500_random_prefix", mod.DATASET_SPECS["math_500_random_prefix"])
second_ids = [json.loads(line)["prefix_id"] for _, line in zip(range(8), manifest.open(encoding="utf-8"))]

assert first_ids == second_ids
print(first_ids)
PY
```

Expected:

```text
The same eight prefix ids are printed
```

---

## Chunk 5: Register LightEval Custom Tasks

### Task 5: Add Prompt Function And Task Config Factory

**Files:**
- Modify: `C:\Users\csyfxu\codex_generations\random_prefix_lighteval_tasks.py`

- [ ] **Step 1: Add `random_prefix_prompt`**

Implementation:

```python
def random_prefix_prompt(row: dict, task_name: str = None) -> Doc:
    return Doc(
        task_name=task_name,
        query=row["prompt"],
        choices=[row["answer"]],
        gold_index=0,
        specific={
            "condition": row["condition"],
            "seed": row["seed"],
            "problem_id": row["problem_id"],
            "problem_index": row["problem_index"],
            "attempt_id": row["attempt_id"],
            "prefix_id": row["prefix_id"],
        },
    )
```

- [ ] **Step 2: Add `make_task_config`**

Implementation:

```python
def make_task_config(task_name: str, cfg: dict) -> LightevalTaskConfig:
    path = ensure_manifest(task_name, cfg)
    return LightevalTaskConfig(
        name=task_name,
        prompt_function=random_prefix_prompt,
        hf_repo="json",
        hf_subset="default",
        hf_data_files=str(path),
        hf_avail_splits=["train"],
        evaluation_splits=["train"],
        few_shots_split=None,
        few_shots_select=None,
        generation_size=GENERATION_SIZE,
        metrics=[
            Metrics.pass_at_k_math(sample_params={"k": 1, "n": 1}),
        ],
        version=0,
    )
```

Rationale:

- Each row is one attempt, so per-row metric is only a sanity check.
- Final `pass@8` and `avg@8` are grouped by `problem_id` in post-processing.

- [ ] **Step 3: Add `TASKS_TABLE`**

Implementation:

```python
TASKS_TABLE = [
    make_task_config(task_name, cfg)
    for task_name, cfg in DATASET_SPECS.items()
]
```

- [ ] **Step 4: Validate Python syntax**

Run:

```bash
python -m py_compile C:/Users/csyfxu/codex_generations/random_prefix_lighteval_tasks.py
```

Expected:

```text
exit code 0
```

- [ ] **Step 5: Inspect one task**

Run:

```bash
lighteval tasks inspect math_500_random_prefix \
  --custom-tasks C:/Users/csyfxu/codex_generations/random_prefix_lighteval_tasks.py \
  --num-samples 8 \
  --show-config
```

Expected:

- Eight displayed samples correspond to the same first problem with eight randomly sampled prefixes.
- Each sample has `query` as:

```python
[{"role": "user", "content": "..."}]
```

- Each sample includes metadata for `problem_id`, `attempt_id`, `prefix_id`, and `seed`.

---

## Chunk 6: Run A Tiny vLLM + LightEval Smoke Test

### Task 6: Validate End-To-End Generation

**Files:**
- Uses: `C:\Users\csyfxu\codex_generations\random_prefix_lighteval_tasks.py`
- Uses: existing `litellm_vllm.yaml`

- [ ] **Step 1: Confirm vLLM server is reachable**

Run:

```bash
curl http://localhost:8000/v1/models
```

Expected:

```text
The served model name appears in the response
```

- [ ] **Step 2: Run one-problem smoke evaluation**

Run:

```bash
lighteval endpoint litellm \
  litellm_vllm.yaml \
  "math_500_random_prefix|0" \
  --custom-tasks C:/Users/csyfxu/codex_generations/random_prefix_lighteval_tasks.py \
  --use-chat-template \
  --max-samples 8 \
  --save-details \
  --output-dir ./le_random_prefix_smoke
```

Expected:

- The run completes without request-format errors.
- Eight generations are saved.
- Prompt content includes sampled prefixes.
- No system prompt is injected unless configured elsewhere.

- [ ] **Step 3: Inspect saved details**

Run:

```bash
python - <<'PY'
import glob
from datasets import load_dataset

paths = glob.glob("./le_random_prefix_smoke/details/**/*.parquet", recursive=True)
assert paths, "No details parquet found"

for path in paths:
    ds = load_dataset("parquet", data_files=path, split="train")
    print(path, len(ds))
    row = ds[0]
    for key in row:
        if "prompt" in key.lower() or "query" in key.lower() or "specific" in key.lower():
            print(key, row[key])
PY
```

Expected:

- Saved details include the prompt/query.
- The prompt includes one sampled prefix and the original math question.
- The prompt content ends with the verl instruction.

---

## Chunk 7: Compare Against Fixed And Base Conditions

### Task 7: Keep Grouped Metrics Consistent

**Files:**
- Reuse: `C:\Users\csyfxu\codex_generations\score_prefix_results.py`

- [ ] **Step 1: Use the same scorer as fixed-prefix**

Do not implement a second scorer for random prefix if one already exists.

Required grouping:

```python
(task_name, problem_id)
```

Required per-group validation:

```python
len(group) == 8
sorted(attempt_id) == list(range(8))
```

- [ ] **Step 2: Report random-prefix seed**

The output JSON should include:

```json
{
  "condition": "random_8prefix_seed0_1rollout",
  "seed": 0,
  "pass@8": 0.0,
  "avg@8": 0.0
}
```

- [ ] **Step 3: Compare table**

Final comparison table should have:

```text
condition                     pass@8    avg@8
base_8rollouts                ...
fixed_8prefix_1rollout        ...
random_8prefix_seed0_1rollout ...
```

If running multiple seeds later:

```text
random_8prefix mean ± std
```

Do not add multi-seed support in the first implementation unless specifically requested.

---

## Full Random-Prefix Evaluation Command

Run after smoke tests pass:

```bash
lighteval endpoint litellm \
  litellm_vllm.yaml \
  "math_500_random_prefix|0,gsm8k_random_prefix|0,aime24_random_prefix|0,aime25_random_prefix|0,amc23_random_prefix|0" \
  --custom-tasks C:/Users/csyfxu/codex_generations/random_prefix_lighteval_tasks.py \
  --use-chat-template \
  --save-details \
  --output-dir ./le_random_prefix_eval
```

Then compute grouped metrics:

```bash
python C:/Users/csyfxu/codex_generations/score_prefix_results.py \
  --details-dir ./le_random_prefix_eval/details \
  --out ./le_random_prefix_eval/grouped_metrics.json
```

Expected final report:

```text
task                    pass@8    avg@8
math_500_random_prefix  ...
gsm8k_random_prefix     ...
aime24_random_prefix    ...
aime25_random_prefix    ...
amc23_random_prefix     ...
```

---

## Cleanliness Rules

- Keep the random-prefix file standalone.
- Do not import the fixed-prefix file.
- Do not modify the base evaluation file.
- Do not add multi-seed orchestration yet.
- Do not add replacement sampling unless explicitly needed.
- Do not add fallback dataset schemas.
- Do not write manifests outside `C:\Users\csyfxu\codex_generations`.
- Every helper should have one reason to exist:
  - prefix loading
  - deterministic sampling
  - prompt construction
  - dataset expansion
  - LightEval registration

---

## Completion Criteria

- `python -m py_compile C:/Users/csyfxu/codex_generations/random_prefix_lighteval_tasks.py` passes.
- Determinism check confirms same seed and same problem produce identical prefix ids across runs.
- `lighteval tasks inspect math_500_random_prefix --custom-tasks ... --num-samples 8` shows eight sampled prefixes for the first problem.
- A smoke run with `--max-samples 8` completes against the vLLM server.
- Saved details preserve `problem_id`, `attempt_id`, `prefix_id`, and `seed` or equivalent metadata.
- Grouped post-processing can compute `pass@8` and `avg@8` from exactly eight attempts per problem.
- Existing base and fixed-prefix files remain untouched.
