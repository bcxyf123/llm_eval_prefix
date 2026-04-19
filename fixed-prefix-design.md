# Fixed Prefix LightEval Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the fixed-prefix evaluation file for the paradigm `1 prompt -> 8 fixed prefixes -> 1 rollout each`, using vLLM + LightEval while preserving the verl chat-message prompt format.

**Architecture:** Use one standalone custom LightEval task file that materializes expanded JSONL manifests, one row per `(problem, prefix)` attempt. LightEval performs generation and saves per-attempt details; a separate grouped metric step computes `pass@8` and `avg@8` by grouping the eight attempts back to the original problem id.

**Tech Stack:** Python, LightEval custom tasks, Hugging Face `datasets`, vLLM OpenAI-compatible endpoint via LiteLLM, JSONL manifests.

---

## Scope And Assumptions

- The base evaluation file already exists and should not be modified.
- This plan only covers the fixed-prefix test, not the random-prefix test.
- New files must be created under `C:\Users\csyfxu\codex_generations`.
- The fixed-prefix condition uses exactly 8 prefixes selected deterministically from a text prompt pool.
- The model was trained with verl-style chat prompts:

```python
[{"role": "user", "content": question}]
```

- The fixed-prefix evaluation should preserve that shape:

```python
[
    {
        "role": "user",
        "content": f"{prefix}\n\n{question} Let's think step by step and output the final answer within \\boxed{{}}."
    }
]
```

- Use `--use-chat-template` in LightEval so the tokenizer applies the same chat-template transformation verl used.
- Do not use a system prompt unless training data also used a system message.
- Do not use LightEval built-in `pass_at_k_math(k=8, n=8)` directly for fixed-prefix metrics, because the eight attempts are eight different queries. Compute grouped `pass@8` and `avg@8` after generation.

---

## File Structure

Create:

- `C:\Users\csyfxu\codex_generations\fixed_prefix_lighteval_tasks.py`

Responsibility:

- Load exactly 8 fixed prefixes from a prompt pool file.
- Build expanded JSONL manifests for target datasets.
- Register LightEval custom tasks backed by the expanded JSONL files.
- Return `Doc` objects with `query` already in verl chat-message format.
- Store per-attempt metadata in `Doc.specific` so post-processing can group by original problem.

Create later or reuse existing:

- `C:\Users\csyfxu\codex_generations\fixed_prefix_pool.txt`

Responsibility:

- One prefix per line.
- The first 8 non-empty, non-comment lines become the fixed prefix set.

Create later if not already present:

- `C:\Users\csyfxu\codex_generations\score_prefix_results.py`

Responsibility:

- Load LightEval saved details.
- Score each generated answer as correct/incorrect.
- Group by `(task_name, problem_id)`.
- Compute `pass@8 = any(correct)` and `avg@8 = mean(correct)`.

Do not modify:

- Existing base-evaluation Python file.
- Existing random-prefix Python file if it exists.
- Existing LightEval source files.

---

## Chunk 1: Create The Fixed-Prefix Task File Skeleton

### Task 1: Add Constants And Minimal Helpers

**Files:**
- Create: `C:\Users\csyfxu\codex_generations\fixed_prefix_lighteval_tasks.py`

- [ ] **Step 1: Create the file with imports and constants**

Use only the imports needed for this file:

```python
import json
from pathlib import Path

from datasets import load_dataset
from lighteval.metrics.metrics import Metrics
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc
```

Add constants:

```python
ROOT = Path(__file__).resolve().parent
PREFIX_POOL_PATH = ROOT / "fixed_prefix_pool.txt"
MANIFEST_DIR = ROOT / "fixed_prefix_manifests"

INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."
NUM_PREFIXES = 8
CONDITION = "fixed_8prefix_1rollout"
GENERATION_SIZE = 32768
```

- [ ] **Step 2: Add `load_fixed_prefixes`**

Implementation:

```python
def load_fixed_prefixes(path: Path = PREFIX_POOL_PATH, n: int = NUM_PREFIXES) -> list[dict]:
    prefixes = []
    with path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            text = raw_line.strip()
            if not text or text.startswith("#"):
                continue
            prefixes.append({"prefix_id": f"fixed_{len(prefixes):02d}", "text": text})
            if len(prefixes) == n:
                break

    if len(prefixes) != n:
        raise ValueError(f"Expected {n} prefixes in {path}, found {len(prefixes)}.")
    return prefixes
```

- [ ] **Step 3: Add `make_prompt`**

Implementation:

```python
def make_prompt(question: str, prefix: str) -> list[dict]:
    content = f"{prefix}\n\n{question} {INSTRUCTION}"
    return [{"role": "user", "content": content}]
```

- [ ] **Step 4: Validate syntax**

Run:

```bash
python -m py_compile C:/Users/csyfxu/codex_generations/fixed_prefix_lighteval_tasks.py
```

Expected:

```text
exit code 0
```

- [ ] **Step 5: Validate prefix pool behavior**

Create a temporary 8-line prefix pool manually or reuse the real one, then run:

```bash
python - <<'PY'
from pathlib import Path
import importlib.util

path = Path("C:/Users/csyfxu/codex_generations/fixed_prefix_lighteval_tasks.py")
spec = importlib.util.spec_from_file_location("fixed_prefix_tasks", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

prefixes = mod.load_fixed_prefixes()
assert len(prefixes) == 8
assert prefixes[0]["prefix_id"] == "fixed_00"
assert prefixes[-1]["prefix_id"] == "fixed_07"
print(prefixes)
PY
```

Expected:

```text
8 prefixes are printed with ids fixed_00 through fixed_07
```

PowerShell equivalent:

```powershell
@'
from pathlib import Path
import importlib.util

path = Path("C:/Users/csyfxu/codex_generations/fixed_prefix_lighteval_tasks.py")
spec = importlib.util.spec_from_file_location("fixed_prefix_tasks", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

prefixes = mod.load_fixed_prefixes()
assert len(prefixes) == 8
assert prefixes[0]["prefix_id"] == "fixed_00"
assert prefixes[-1]["prefix_id"] == "fixed_07"
print(prefixes)
'@ | python -
```

---

## Chunk 2: Add Dataset Adapters

### Task 2: Add Minimal Dataset-Specific Accessors

**Files:**
- Modify: `C:\Users\csyfxu\codex_generations\fixed_prefix_lighteval_tasks.py`

- [ ] **Step 1: Add answer extraction helpers**

Implementation:

```python
def gsm8k_answer(row: dict) -> str:
    return row["answer"].split("####")[-1].strip()


def direct_answer(row: dict) -> str:
    return str(row["answer"]).strip()
```

- [ ] **Step 2: Add dataset specs**

Keep this as plain data, not classes.

```python
DATASET_SPECS = {
    "math_500_fixed_prefix": {
        "repo": "HuggingFaceH4/MATH-500",
        "subset": "default",
        "split": "test",
        "question_key": "problem",
        "answer_fn": direct_answer,
    },
    "gsm8k_fixed_prefix": {
        "repo": "openai/gsm8k",
        "subset": "main",
        "split": "test",
        "question_key": "question",
        "answer_fn": gsm8k_answer,
    },
    "aime24_fixed_prefix": {
        "repo": "HuggingFaceH4/aime_2024",
        "subset": "default",
        "split": "train",
        "question_key": "problem",
        "answer_fn": direct_answer,
    },
    "aime25_fixed_prefix": {
        "repo": "yentinglin/aime_2025",
        "subset": "default",
        "split": "train",
        "question_key": "problem",
        "answer_fn": direct_answer,
    },
    "amc23_fixed_prefix": {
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

path = Path("C:/Users/csyfxu/codex_generations/fixed_prefix_lighteval_tasks.py")
spec = importlib.util.spec_from_file_location("fixed_prefix_tasks", path)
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

If a dataset schema differs, fix only that dataset spec. Do not add fallback logic for unknown schemas.

---

## Chunk 3: Materialize Expanded Fixed-Prefix Manifests

### Task 3: Add A Manifest Builder

**Files:**
- Modify: `C:\Users\csyfxu\codex_generations\fixed_prefix_lighteval_tasks.py`
- Creates at runtime: `C:\Users\csyfxu\codex_generations\fixed_prefix_manifests\*.jsonl`

- [ ] **Step 1: Add `manifest_path`**

Implementation:

```python
def manifest_path(task_name: str) -> Path:
    return MANIFEST_DIR / f"{task_name}.jsonl"
```

- [ ] **Step 2: Add `iter_expanded_rows`**

Implementation:

```python
def iter_expanded_rows(task_name: str, cfg: dict, prefixes: list[dict]):
    dataset = load_dataset(cfg["repo"], cfg["subset"], split=cfg["split"])
    question_key = cfg["question_key"]
    answer_fn = cfg["answer_fn"]

    for problem_idx, row in enumerate(dataset):
        question = row[question_key]
        answer = answer_fn(row)
        problem_id = f"{task_name}:{problem_idx}"

        for attempt_id, prefix in enumerate(prefixes):
            yield {
                "task_name": task_name,
                "condition": CONDITION,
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
    prefixes = load_fixed_prefixes()
    with path.open("w", encoding="utf-8") as f:
        for row in iter_expanded_rows(task_name, cfg, prefixes):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path
```

Rationale:

- A manifest file is created once and reused.
- This avoids downloading/re-expanding datasets every time LightEval imports the custom task file.
- If prefixes change, delete the manifest directory before rerunning.

- [ ] **Step 4: Validate one manifest**

Run:

```bash
python - <<'PY'
import json
import importlib.util
from pathlib import Path

path = Path("C:/Users/csyfxu/codex_generations/fixed_prefix_lighteval_tasks.py")
spec = importlib.util.spec_from_file_location("fixed_prefix_tasks", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

manifest = mod.ensure_manifest("math_500_fixed_prefix", mod.DATASET_SPECS["math_500_fixed_prefix"])
rows = [json.loads(line) for _, line in zip(range(8), manifest.open(encoding="utf-8"))]

assert len(rows) == 8
assert len({r["problem_id"] for r in rows}) == 1
assert len({r["prefix_id"] for r in rows}) == 8
assert rows[0]["prompt"][0]["role"] == "user"
assert "boxed" in rows[0]["prompt"][0]["content"]
print(manifest)
print(rows[0])
PY
```

Expected:

```text
The manifest path is printed and the first row contains prompt, answer, problem_id, attempt_id, prefix_id
```

---

## Chunk 4: Register LightEval Custom Tasks

### Task 4: Add Prompt Function And Task Factory

**Files:**
- Modify: `C:\Users\csyfxu\codex_generations\fixed_prefix_lighteval_tasks.py`

- [ ] **Step 1: Add `fixed_prefix_prompt`**

Implementation:

```python
def fixed_prefix_prompt(row: dict, task_name: str = None) -> Doc:
    return Doc(
        task_name=task_name,
        query=row["prompt"],
        choices=[row["answer"]],
        gold_index=0,
        specific={
            "condition": row["condition"],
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
        prompt_function=fixed_prefix_prompt,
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

- Per expanded row, LightEval runs one generation.
- The built-in per-row metric is only a sanity check.
- Final `pass@8` and `avg@8` are computed in grouped post-processing.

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
python -m py_compile C:/Users/csyfxu/codex_generations/fixed_prefix_lighteval_tasks.py
```

Expected:

```text
exit code 0
```

- [ ] **Step 5: Inspect one task**

Run:

```bash
lighteval tasks inspect math_500_fixed_prefix \
  --custom-tasks C:/Users/csyfxu/codex_generations/fixed_prefix_lighteval_tasks.py \
  --num-samples 8 \
  --show-config
```

Expected:

- Eight displayed samples should correspond to the same first problem with eight different prefixes.
- Each sample should have `query` as:

```python
[{"role": "user", "content": "..."}]
```

- Each sample should include `specific.problem_id`, `specific.attempt_id`, and `specific.prefix_id`.

If `specific` does not appear in inspect output, continue but verify it appears in saved details after a tiny evaluation.

---

## Chunk 5: Run A Tiny vLLM + LightEval Smoke Test

### Task 5: Validate End-To-End Generation On A Small Sample

**Files:**
- Uses: `C:\Users\csyfxu\codex_generations\fixed_prefix_lighteval_tasks.py`
- Uses: existing `litellm_vllm.yaml`

- [ ] **Step 1: Confirm vLLM server is running**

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
  "math_500_fixed_prefix|0" \
  --custom-tasks C:/Users/csyfxu/codex_generations/fixed_prefix_lighteval_tasks.py \
  --use-chat-template \
  --max-samples 8 \
  --save-details \
  --output-dir ./le_fixed_prefix_smoke
```

Expected:

- The run completes without request-format errors.
- Eight generations are saved.
- No system prompt is injected unless present in `litellm_vllm.yaml`.

- [ ] **Step 3: Inspect saved details manually**

Run:

```bash
python - <<'PY'
import glob
from datasets import load_dataset

paths = glob.glob("./le_fixed_prefix_smoke/details/**/*.parquet", recursive=True)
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
- The prompt includes one fixed prefix and the original math question.
- The prompt content ends with the verl instruction.

---

## Chunk 6: Add Grouped pass@8 / avg@8 Post-Processing

### Task 6: Plan The Scoring Script Interface

**Files:**
- Create later: `C:\Users\csyfxu\codex_generations\score_prefix_results.py`

This script is needed because LightEval's built-in `pass@k` is not the correct grouping for fixed-prefix attempts.

- [ ] **Step 1: Define expected input**

The script should accept:

```bash
python C:/Users/csyfxu/codex_generations/score_prefix_results.py \
  --details-dir ./le_fixed_prefix_eval/details \
  --out ./le_fixed_prefix_eval/grouped_metrics.json
```

- [ ] **Step 2: Define grouping rule**

Group by:

```python
(task_name, problem_id)
```

Each group must contain exactly 8 rows:

```python
assert len(group) == 8
assert sorted(row["attempt_id"] for row in group) == list(range(8))
```

- [ ] **Step 3: Define metrics**

For each group:

```python
scores = [0, 1, 0, 0, 1, 0, 0, 0]
pass8 = int(any(scores))
avg8 = sum(scores) / 8
```

For each task:

```python
task_pass8 = mean(group_pass8)
task_avg8 = mean(group_avg8)
```

- [ ] **Step 4: Validation**

Use a synthetic in-memory table before parsing real details:

```python
def test_group_metrics():
    groups = {
        "p0": [0, 0, 0, 0, 0, 0, 0, 0],
        "p1": [0, 1, 0, 0, 0, 0, 0, 0],
    }
    assert pass8("p0") == 0
    assert pass8("p1") == 1
    assert avg8("p0") == 0.0
    assert avg8("p1") == 0.125
```

Expected:

```text
The scorer proves grouping math independent of LightEval output format
```

---

## Full Fixed-Prefix Evaluation Command

Run after all smoke tests pass:

```bash
lighteval endpoint litellm \
  litellm_vllm.yaml \
  "math_500_fixed_prefix|0,gsm8k_fixed_prefix|0,aime24_fixed_prefix|0,aime25_fixed_prefix|0,amc23_fixed_prefix|0" \
  --custom-tasks C:/Users/csyfxu/codex_generations/fixed_prefix_lighteval_tasks.py \
  --use-chat-template \
  --save-details \
  --output-dir ./le_fixed_prefix_eval
```

Then compute grouped metrics:

```bash
python C:/Users/csyfxu/codex_generations/score_prefix_results.py \
  --details-dir ./le_fixed_prefix_eval/details \
  --out ./le_fixed_prefix_eval/grouped_metrics.json
```

Expected final report:

```text
task                    pass@8    avg@8
math_500_fixed_prefix   ...
gsm8k_fixed_prefix      ...
aime24_fixed_prefix     ...
aime25_fixed_prefix     ...
amc23_fixed_prefix      ...
```

---

## Cleanliness Rules

- Keep the fixed-prefix file standalone.
- Do not import the base-evaluation file.
- Do not create abstractions for the future random-prefix file.
- Do not add fallback schemas beyond the five datasets listed in `DATASET_SPECS`.
- Do not add CLI argument parsing unless needed later.
- Do not write manifests outside `C:\Users\csyfxu\codex_generations`.
- Every helper should have one reason to exist:
  - prefix loading
  - prompt construction
  - dataset expansion
  - LightEval task registration

---

## Completion Criteria

- `python -m py_compile C:/Users/csyfxu/codex_generations/fixed_prefix_lighteval_tasks.py` passes.
- `lighteval tasks inspect math_500_fixed_prefix --custom-tasks ... --num-samples 8` shows eight fixed-prefix variants for the first problem.
- A smoke run with `--max-samples 8` completes against the vLLM server.
- Saved details preserve `problem_id`, `attempt_id`, and `prefix_id` or equivalent metadata for grouping.
- Grouped post-processing can compute `pass@8` and `avg@8` from exactly eight attempts per problem.
- No existing base or random evaluation files are modified.
