# Lighteval VLLM Prefix Evaluation Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a separate evaluation project that uses `lighteval` plus an already-running OpenAI-compatible `vLLM` server to evaluate a frozen `Qwen2.5-1.5B-Instruct` checkpoint on `gsm8k` and `math500` under four cost-matched paradigms: `no_prefix`, `fixed_prefix`, `random_prefix`, and `oracle_best_of_8_prefixes`.

**Architecture:** The project is a thin evaluation wrapper around `lighteval`. `lighteval` provides benchmark loading and grading-compatible task logic; a local OpenAI-compatible client talks to the `vLLM` server for stochastic decoding; mode-specific orchestration code constructs prefixed prompts, enforces the fixed budget of 8 generations per prompt, and aggregates `avg8`, `pass@8`, and oracle metrics into JSON/JSONL reports.

**Tech Stack:** Python 3.11+, `pytest`, `lighteval`, `openai`, `httpx`, `pydantic` or `dataclasses`, JSONL, OpenAI-compatible `vLLM` server.

---

## File Structure

- Create: `eval_prefix/__init__.py`
  Responsibility: package marker.
- Create: `eval_prefix/config.py`
  Responsibility: runtime config dataclasses, CLI-to-config normalization, decode defaults, mode validation.
- Create: `eval_prefix/prefixes.py`
  Responsibility: load, validate, and expose the 8 prefixes from YAML/JSON.
- Create: `eval_prefix/tasks.py`
  Responsibility: load `gsm8k` and `math500` examples through `lighteval`-compatible helpers and normalize them into a common `EvalExample` shape.
- Create: `eval_prefix/client.py`
  Responsibility: OpenAI-compatible generation client for the existing `vLLM` endpoint.
- Create: `eval_prefix/grading.py`
  Responsibility: extract final answers and compute binary `0/1` correctness for GSM8K and MATH500.
- Create: `eval_prefix/modes.py`
  Responsibility: implement `no_prefix`, `fixed_prefix`, `random_prefix`, and `oracle_best_of_8_prefixes` with budget accounting.
- Create: `eval_prefix/report.py`
  Responsibility: write sample-level JSONL, prompt-level JSONL, and aggregated summary JSON.
- Create: `eval_prefix/run_eval.py`
  Responsibility: CLI entrypoint that wires config, loading, generation, grading, and reporting.
- Create: `tests/test_config.py`
  Responsibility: validate config invariants and mode-specific argument checks.
- Create: `tests/test_prefixes.py`
  Responsibility: verify prefix loading, count validation, and deterministic ordering.
- Create: `tests/test_tasks.py`
  Responsibility: verify task normalization for GSM8K and MATH500.
- Create: `tests/test_client.py`
  Responsibility: verify the client sends correct request payloads and parses `vLLM` responses.
- Create: `tests/test_grading.py`
  Responsibility: verify answer extraction and correctness checks.
- Create: `tests/test_modes.py`
  Responsibility: verify per-mode generation budgeting and prefix assignment behavior.
- Create: `tests/test_report.py`
  Responsibility: verify `avg8`, `pass@8`, oracle aggregation, and output file structure.
- Create: `tests/test_run_eval.py`
  Responsibility: smoke test the full runner with fake task/client/grader objects.
- Create: `prefixes/prefixes.yaml`
  Responsibility: store the 8 reasoning prefixes in fixed order.
- Create: `README.md`
  Responsibility: environment setup, CLI examples, run matrix, and interpretation notes.

## Task 1: Create the Config Layer

**Files:**
- Create: `eval_prefix/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

```python
from eval_prefix.config import EvalConfig, DecodeConfig, build_config


def test_oracle_mode_requires_num_samples_to_match_prefix_count():
    try:
        build_config(
            task="gsm8k",
            mode="oracle_best_of_8_prefixes",
            model_name="Qwen/Qwen2.5-1.5B-Instruct",
            api_base="http://localhost:8000/v1",
            num_samples=4,
            prefix_file="prefixes/prefixes.yaml",
        )
    except ValueError as exc:
        assert "oracle_best_of_8_prefixes requires num_samples == prefix_count" in str(exc)
    else:
        raise AssertionError("expected ValueError")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py::test_oracle_mode_requires_num_samples_to_match_prefix_count -v`
Expected: FAIL with `ModuleNotFoundError` or `ImportError` because `eval_prefix.config` does not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class DecodeConfig:
    temperature: float = 0.7
    top_p: float = 1.0
    max_tokens: int = 1024


@dataclass(frozen=True)
class EvalConfig:
    task: str
    mode: str
    model_name: str
    api_base: str
    num_samples: int
    prefix_file: str | None
    prefix_count: int = 8
    decode: DecodeConfig = DecodeConfig()


def build_config(**kwargs) -> EvalConfig:
    config = EvalConfig(**kwargs)
    if config.mode == "oracle_best_of_8_prefixes" and config.num_samples != config.prefix_count:
        raise ValueError("oracle_best_of_8_prefixes requires num_samples == prefix_count")
    if config.mode == "fixed_prefix" and config.prefix_file is None:
        raise ValueError("fixed_prefix requires prefix_file")
    return config
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_config.py::test_oracle_mode_requires_num_samples_to_match_prefix_count -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval_prefix/config.py tests/test_config.py
git commit -m "feat: add evaluation config validation"
```

## Task 2: Add Prefix Loading and Validation

**Files:**
- Create: `eval_prefix/prefixes.py`
- Create: `prefixes/prefixes.yaml`
- Test: `tests/test_prefixes.py`

- [ ] **Step 1: Write the failing test**

```python
from eval_prefix.prefixes import load_prefixes


def test_load_prefixes_requires_exactly_eight_entries(tmp_path):
    prefix_file = tmp_path / "prefixes.yaml"
    prefix_file.write_text("- p0\n- p1\n", encoding="utf-8")

    try:
        load_prefixes(prefix_file)
    except ValueError as exc:
        assert "expected exactly 8 prefixes" in str(exc)
    else:
        raise AssertionError("expected ValueError")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_prefixes.py::test_load_prefixes_requires_exactly_eight_entries -v`
Expected: FAIL because `load_prefixes` does not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
import json
from pathlib import Path

import yaml


def load_prefixes(path: str | Path) -> list[str]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix in {".yaml", ".yml"}:
        prefixes = yaml.safe_load(text)
    else:
        prefixes = json.loads(text)
    if not isinstance(prefixes, list) or len(prefixes) != 8:
        raise ValueError("expected exactly 8 prefixes")
    if any(not isinstance(prefix, str) or not prefix.strip() for prefix in prefixes):
        raise ValueError("all prefixes must be non-empty strings")
    return prefixes
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_prefixes.py::test_load_prefixes_requires_exactly_eight_entries -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval_prefix/prefixes.py prefixes/prefixes.yaml tests/test_prefixes.py
git commit -m "feat: add prefix file loading"
```

## Task 3: Normalize GSM8K and MATH500 Examples

**Files:**
- Create: `eval_prefix/tasks.py`
- Test: `tests/test_tasks.py`

- [ ] **Step 1: Write the failing test**

```python
from eval_prefix.tasks import EvalExample, normalize_example


def test_normalize_example_preserves_question_and_answer():
    raw = {"id": "ex-1", "question": "2+2?", "answer": "4"}
    example = normalize_example(task="gsm8k", raw_example=raw)
    assert example == EvalExample(
        example_id="ex-1",
        task="gsm8k",
        prompt="2+2?",
        gold_answer="4",
    )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tasks.py::test_normalize_example_preserves_question_and_answer -v`
Expected: FAIL because `EvalExample` and `normalize_example` do not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class EvalExample:
    example_id: str
    task: str
    prompt: str
    gold_answer: str


def normalize_example(task: str, raw_example: dict) -> EvalExample:
    return EvalExample(
        example_id=str(raw_example["id"]),
        task=task,
        prompt=raw_example["question"],
        gold_answer=str(raw_example["answer"]),
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_tasks.py::test_normalize_example_preserves_question_and_answer -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval_prefix/tasks.py tests/test_tasks.py
git commit -m "feat: add benchmark example normalization"
```

## Task 4: Build the OpenAI-Compatible vLLM Client

**Files:**
- Create: `eval_prefix/client.py`
- Test: `tests/test_client.py`

- [ ] **Step 1: Write the failing test**

```python
from eval_prefix.client import VLLMClient


class DummyOpenAI:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "choices": [
                {"message": {"content": "answer one"}},
                {"message": {"content": "answer two"}},
            ]
        }


def test_generate_n_passes_sampling_parameters():
    dummy = DummyOpenAI()
    client = VLLMClient(model_name="Qwen/Qwen2.5-1.5B-Instruct", chat_completions=dummy)
    outputs = client.generate_n(
        prompt="solve this",
        n=2,
        temperature=0.7,
        top_p=0.9,
        max_tokens=256,
    )
    assert outputs == ["answer one", "answer two"]
    assert dummy.calls[0]["n"] == 2
    assert dummy.calls[0]["temperature"] == 0.7
    assert dummy.calls[0]["top_p"] == 0.9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_client.py::test_generate_n_passes_sampling_parameters -v`
Expected: FAIL because `VLLMClient` does not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
class VLLMClient:
    def __init__(self, model_name: str, chat_completions):
        self.model_name = model_name
        self.chat_completions = chat_completions

    def generate_n(self, prompt: str, n: int, temperature: float, top_p: float, max_tokens: int) -> list[str]:
        response = self.chat_completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            n=n,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        return [choice["message"]["content"] for choice in response["choices"]]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_client.py::test_generate_n_passes_sampling_parameters -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval_prefix/client.py tests/test_client.py
git commit -m "feat: add vllm evaluation client"
```

## Task 5: Implement Answer Extraction and Binary Grading

**Files:**
- Create: `eval_prefix/grading.py`
- Test: `tests/test_grading.py`

- [ ] **Step 1: Write the failing test**

```python
from eval_prefix.grading import grade_prediction


def test_grade_prediction_accepts_matching_boxed_answer():
    reward = grade_prediction(
        task="math500",
        prediction="The answer is \\boxed{42}.",
        gold_answer="42",
    )
    assert reward == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_grading.py::test_grade_prediction_accepts_matching_boxed_answer -v`
Expected: FAIL because `grade_prediction` does not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
import re


def extract_final_answer(text: str) -> str:
    boxed = re.findall(r"\\\\boxed\\{([^}]*)\\}", text)
    if boxed:
        return boxed[-1].strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def grade_prediction(task: str, prediction: str, gold_answer: str) -> int:
    pred = extract_final_answer(prediction)
    gold = gold_answer.strip()
    return int(pred == gold)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_grading.py::test_grade_prediction_accepts_matching_boxed_answer -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval_prefix/grading.py tests/test_grading.py
git commit -m "feat: add benchmark grading helpers"
```

## Task 6: Implement `no_prefix` and `fixed_prefix` Modes

**Files:**
- Create: `eval_prefix/modes.py`
- Test: `tests/test_modes.py`

- [ ] **Step 1: Write the failing test**

```python
from eval_prefix.modes import run_fixed_prefix_mode
from eval_prefix.tasks import EvalExample


class FakeClient:
    def __init__(self):
        self.prompts = []

    def generate_n(self, prompt, n, temperature, top_p, max_tokens):
        self.prompts.append((prompt, n))
        return [f"sample-{i}" for i in range(n)]


def test_fixed_prefix_mode_uses_one_prefix_for_all_eight_samples():
    example = EvalExample(example_id="1", task="gsm8k", prompt="2+2?", gold_answer="4")
    client = FakeClient()
    result = run_fixed_prefix_mode(
        example=example,
        prefix_text="Think step by step.",
        client=client,
        num_samples=8,
        temperature=0.7,
        top_p=1.0,
        max_tokens=256,
    )
    assert client.prompts == [("Think step by step.\n\n2+2?", 8)]
    assert len(result.responses) == 8
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_modes.py::test_fixed_prefix_mode_uses_one_prefix_for_all_eight_samples -v`
Expected: FAIL because `run_fixed_prefix_mode` does not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
from dataclasses import dataclass


@dataclass
class ModeResult:
    responses: list[str]
    prefix_ids: list[int | None]


def compose_prompt(prefix_text: str | None, prompt: str) -> str:
    if not prefix_text:
        return prompt
    return f"{prefix_text}\n\n{prompt}"


def run_no_prefix_mode(example, client, num_samples, temperature, top_p, max_tokens):
    prompt = compose_prompt(None, example.prompt)
    responses = client.generate_n(prompt, num_samples, temperature, top_p, max_tokens)
    return ModeResult(responses=responses, prefix_ids=[None] * num_samples)


def run_fixed_prefix_mode(example, prefix_text, client, num_samples, temperature, top_p, max_tokens):
    prompt = compose_prompt(prefix_text, example.prompt)
    responses = client.generate_n(prompt, num_samples, temperature, top_p, max_tokens)
    return ModeResult(responses=responses, prefix_ids=[0] * num_samples)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_modes.py::test_fixed_prefix_mode_uses_one_prefix_for_all_eight_samples -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval_prefix/modes.py tests/test_modes.py
git commit -m "feat: add no-prefix and fixed-prefix evaluation modes"
```

## Task 7: Implement `random_prefix` and `oracle_best_of_8_prefixes`

**Files:**
- Modify: `eval_prefix/modes.py`
- Modify: `tests/test_modes.py`

- [ ] **Step 1: Write the failing test**

```python
from eval_prefix.modes import run_oracle_best_of_8_prefixes_mode
from eval_prefix.tasks import EvalExample


class FakeClient:
    def __init__(self):
        self.prompts = []

    def generate_n(self, prompt, n, temperature, top_p, max_tokens):
        self.prompts.append((prompt, n))
        return [prompt]


def test_oracle_mode_uses_exactly_one_sample_per_prefix():
    example = EvalExample(example_id="1", task="gsm8k", prompt="2+2?", gold_answer="4")
    client = FakeClient()
    prefixes = [f"prefix-{i}" for i in range(8)]
    result = run_oracle_best_of_8_prefixes_mode(
        example=example,
        prefixes=prefixes,
        client=client,
        temperature=0.7,
        top_p=1.0,
        max_tokens=256,
    )
    assert len(client.prompts) == 8
    assert all(n == 1 for _, n in client.prompts)
    assert result.prefix_ids == list(range(8))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_modes.py::test_oracle_mode_uses_exactly_one_sample_per_prefix -v`
Expected: FAIL because `run_oracle_best_of_8_prefixes_mode` does not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
import random


def run_random_prefix_mode(example, prefixes, client, num_samples, temperature, top_p, max_tokens, rng):
    responses = []
    prefix_ids = []
    for _ in range(num_samples):
        prefix_id = rng.randrange(len(prefixes))
        prompt = compose_prompt(prefixes[prefix_id], example.prompt)
        response = client.generate_n(prompt, 1, temperature, top_p, max_tokens)[0]
        responses.append(response)
        prefix_ids.append(prefix_id)
    return ModeResult(responses=responses, prefix_ids=prefix_ids)


def run_oracle_best_of_8_prefixes_mode(example, prefixes, client, temperature, top_p, max_tokens):
    responses = []
    prefix_ids = []
    for prefix_id, prefix_text in enumerate(prefixes):
        prompt = compose_prompt(prefix_text, example.prompt)
        response = client.generate_n(prompt, 1, temperature, top_p, max_tokens)[0]
        responses.append(response)
        prefix_ids.append(prefix_id)
    return ModeResult(responses=responses, prefix_ids=prefix_ids)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_modes.py::test_oracle_mode_uses_exactly_one_sample_per_prefix -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval_prefix/modes.py tests/test_modes.py
git commit -m "feat: add random and oracle prefix evaluation modes"
```

## Task 8: Add Metric Aggregation and Report Writing

**Files:**
- Create: `eval_prefix/report.py`
- Test: `tests/test_report.py`

- [ ] **Step 1: Write the failing test**

```python
from eval_prefix.report import summarize_prompt_rewards


def test_summarize_prompt_rewards_computes_avg8_and_pass8():
    summary = summarize_prompt_rewards([0, 1, 0, 0, 1, 0, 0, 0])
    assert summary["avg8"] == 0.25
    assert summary["pass8"] == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_report.py::test_summarize_prompt_rewards_computes_avg8_and_pass8 -v`
Expected: FAIL because `summarize_prompt_rewards` does not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
import json
from pathlib import Path


def summarize_prompt_rewards(rewards: list[int]) -> dict:
    return {
        "avg8": sum(rewards) / len(rewards),
        "pass8": int(max(rewards) > 0),
    }


def summarize_oracle_rewards(rewards: list[int]) -> dict:
    best_reward = max(rewards)
    best_prefix_id = rewards.index(best_reward)
    return {"oracle_reward": best_reward, "best_prefix_id": best_prefix_id}


def write_json(path: str | Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_report.py::test_summarize_prompt_rewards_computes_avg8_and_pass8 -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval_prefix/report.py tests/test_report.py
git commit -m "feat: add evaluation reporting helpers"
```

## Task 9: Wire the End-to-End CLI Runner

**Files:**
- Create: `eval_prefix/run_eval.py`
- Test: `tests/test_run_eval.py`

- [ ] **Step 1: Write the failing test**

```python
from eval_prefix.run_eval import run_one_example
from eval_prefix.tasks import EvalExample


class FakeClient:
    def generate_n(self, prompt, n, temperature, top_p, max_tokens):
        return ["4"] * n


def test_run_one_example_returns_binary_rewards_for_fixed_prefix():
    example = EvalExample(example_id="1", task="gsm8k", prompt="2+2?", gold_answer="4")
    result = run_one_example(
        example=example,
        mode="fixed_prefix",
        client=FakeClient(),
        prefixes=["Think carefully."] * 8,
        fixed_prefix_id=0,
        num_samples=8,
        temperature=0.7,
        top_p=1.0,
        max_tokens=256,
    )
    assert result["rewards"] == [1] * 8
    assert result["summary"]["pass8"] == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_run_eval.py::test_run_one_example_returns_binary_rewards_for_fixed_prefix -v`
Expected: FAIL because `run_one_example` does not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
from eval_prefix.grading import grade_prediction
from eval_prefix.modes import (
    run_fixed_prefix_mode,
    run_no_prefix_mode,
    run_oracle_best_of_8_prefixes_mode,
    run_random_prefix_mode,
)
from eval_prefix.report import summarize_oracle_rewards, summarize_prompt_rewards


def run_one_example(example, mode, client, prefixes, fixed_prefix_id, num_samples, temperature, top_p, max_tokens, rng=None):
    if mode == "no_prefix":
        mode_result = run_no_prefix_mode(example, client, num_samples, temperature, top_p, max_tokens)
    elif mode == "fixed_prefix":
        mode_result = run_fixed_prefix_mode(example, prefixes[fixed_prefix_id], client, num_samples, temperature, top_p, max_tokens)
    elif mode == "random_prefix":
        mode_result = run_random_prefix_mode(example, prefixes, client, num_samples, temperature, top_p, max_tokens, rng)
    elif mode == "oracle_best_of_8_prefixes":
        mode_result = run_oracle_best_of_8_prefixes_mode(example, prefixes, client, temperature, top_p, max_tokens)
    else:
        raise ValueError(f"unsupported mode: {mode}")

    rewards = [grade_prediction(example.task, response, example.gold_answer) for response in mode_result.responses]
    summary = summarize_oracle_rewards(rewards) if mode == "oracle_best_of_8_prefixes" else summarize_prompt_rewards(rewards)
    return {
        "responses": mode_result.responses,
        "prefix_ids": mode_result.prefix_ids,
        "rewards": rewards,
        "summary": summary,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_run_eval.py::test_run_one_example_returns_binary_rewards_for_fixed_prefix -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval_prefix/run_eval.py tests/test_run_eval.py
git commit -m "feat: add evaluation runner"
```

## Task 10: Add README and Run Matrix

**Files:**
- Create: `README.md`
- Modify: `eval_prefix/run_eval.py`
- Test: `tests/test_run_eval.py`

- [ ] **Step 1: Write the failing test**

```python
from eval_prefix.run_eval import parse_args


def test_parse_args_requires_prefix_id_for_fixed_prefix():
    try:
        parse_args(["--task", "gsm8k", "--mode", "fixed_prefix"])
    except SystemExit:
        assert True
    else:
        raise AssertionError("expected argparse to exit")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_run_eval.py::test_parse_args_requires_prefix_id_for_fixed_prefix -v`
Expected: FAIL because `parse_args` does not exist yet or does not enforce the required CLI invariant.

- [ ] **Step 3: Write minimal implementation**

```python
import argparse


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["gsm8k", "math500"])
    parser.add_argument("--mode", required=True, choices=["no_prefix", "fixed_prefix", "random_prefix", "oracle_best_of_8_prefixes"])
    parser.add_argument("--prefix-id", type=int, default=None)
    args = parser.parse_args(argv)
    if args.mode == "fixed_prefix" and args.prefix_id is None:
        parser.error("--prefix-id is required for fixed_prefix")
    return args
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_run_eval.py::test_parse_args_requires_prefix_id_for_fixed_prefix -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add README.md eval_prefix/run_eval.py tests/test_run_eval.py
git commit -m "docs: add evaluation usage and run matrix"
```

## Verification Checklist

- [ ] Run the focused unit tests while building:
  - `pytest tests/test_config.py -v`
  - `pytest tests/test_prefixes.py -v`
  - `pytest tests/test_tasks.py -v`
  - `pytest tests/test_client.py -v`
  - `pytest tests/test_grading.py -v`
  - `pytest tests/test_modes.py -v`
  - `pytest tests/test_report.py -v`
  - `pytest tests/test_run_eval.py -v`
- [ ] Run the full test suite:
  - `pytest tests -v`
- [ ] Run one end-to-end dry run against a test endpoint or mocked server:

```bash
python -m eval_prefix.run_eval \
  --task gsm8k \
  --mode no_prefix \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --api-base http://localhost:8000/v1 \
  --api-key EMPTY \
  --num-samples 8 \
  --prefix-file prefixes/prefixes.yaml \
  --output-dir outputs/gsm8k/no_prefix
```

- [ ] Run the full experiment matrix for one frozen checkpoint:
  - `gsm8k x no_prefix`
  - `gsm8k x random_prefix`
  - `gsm8k x fixed_prefix x 8`
  - `gsm8k x oracle_best_of_8_prefixes`
  - `math500 x no_prefix`
  - `math500 x random_prefix`
  - `math500 x fixed_prefix x 8`
  - `math500 x oracle_best_of_8_prefixes`

## Output Requirements

- Sample-level JSONL must contain:
  - `task`
  - `mode`
  - `example_id`
  - `sample_id`
  - `prefix_id`
  - `prompt_text`
  - `response_text`
  - `gold_answer`
  - `reward`
- Prompt-level JSONL must contain:
  - `task`
  - `mode`
  - `example_id`
  - `rewards`
  - `avg8` and `pass8` for non-oracle modes
  - `oracle_reward` and `best_prefix_id` for oracle mode
- Run-level summary JSON must contain:
  - `task`
  - `mode`
  - `num_prompts`
  - `num_samples`
  - `avg8_mean` and `pass8_mean` for non-oracle modes
  - `oracle_mean` for oracle mode

Plan complete and saved to `docs/superpowers/plans/2026-04-15-lighteval-vllm-prefix-eval-plan.md`. Ready to execute?

---

## Continuation: Detailed Experimental Plan For A Real Runnable Experiment

The first 10 tasks above produced a minimal scaffold. That scaffold is **not yet a correct experiment implementation**. Before any experiment is run, the project must be tightened so it matches the actual benchmark interfaces, the live `vLLM` endpoint shape already used in this workspace, and the reporting requirements for comparing prefix paradigms fairly.

The key correction is this:

- `lighteval` should be reused for **benchmark execution and evaluation**, not reimplemented in our wrapper.
- `vLLM` should continue to handle rollout generation through the OpenAI-compatible endpoint.
- The wrapper should own only:
  - prompt/prefix injection
  - mode-specific request shaping
  - choosing the correct `rollout_n` / `passk`
  - collecting run artifacts
  - computing cross-run aggregate metrics such as true random-prefix `pass@8` and oracle best-of-8
- The existing workspace scripts show two important concrete facts:
  - the `lighteval` environment lives at `/root/miniconda3/envs/lighteval`
  - local OpenAI-compatible `vLLM` endpoints are already used through `base_url=http://127.0.0.1:<port>/v1` and `api_key=EMPTY`

### Experimental Contract

For each benchmark example:

- `no_prefix`: run through `lighteval` with the unmodified prompt and `rollout_n=8`
- `fixed_prefix`: run through `lighteval` with one fixed prefix injected and `rollout_n=8`
- `random_prefix`: run 8 separate `lighteval` passes, each with one sampled prefix injected and `rollout_n=1`, `passk=1`
- `oracle_best_of_8_prefixes`: run 8 separate `lighteval` passes, one per prefix, each with `rollout_n=1`, `passk=1`

The comparison is still cost-matched at 8 completions per example, but the control surface is:

- base and single-prefix modes: let `lighteval`/`vLLM` produce the 8 rollouts directly
- random and oracle modes: force one rollout per prefixed request, then reconstruct best-of-8 style metrics later in our framework from the evaluated sample records

The reporting contract is:

- non-oracle modes report `avg8` and `pass8`
- oracle mode reports `oracle_reward` and `best_prefix_id`
- all modes preserve sample-level records so per-prefix and per-example auditing remains possible

### Non-Negotiable Logic Corrections

- [ ] The current `tasks.py` is only a toy normalizer. It does not yet map our wrapper onto real `lighteval` task execution.
- [ ] The current `grading.py` should not remain a standalone grading implementation. Evaluation must be delegated back to `lighteval`.
- [ ] The current `client.py` accepts an injected `.create()` object but does not yet match the real endpoint workflow we need around `lighteval`.
- [ ] The current `run_eval.py` exposes only a toy `parse_args()` surface and does not execute a real `lighteval`-driven run.
- [ ] The current `report.py` only writes one JSON file and does not yet merge per-run evaluated outputs into the final experiment summaries.

These must be fixed before trusting any reported metric.

## Task 11: Replace Toy Dataset Handling With Real `lighteval` Run Orchestration

**Files:**
- Modify: `eval_prefix/tasks.py`
- Add tests in: `tests/test_tasks.py`

**Objective:** drive benchmark execution through the installed `lighteval` package inside the `lighteval` conda environment instead of reloading datasets and regrading locally.

- [ ] Confirm the exact `lighteval` task names available in the environment:
  - expected benchmark names: `gsm8k` and `math_500`
  - the CLI should expose user-facing `math500` but internally map it to `math_500`
- [ ] Determine the smallest reliable integration point:
  - preferred: invoke `lighteval` in-process or via subprocess with a generated config
  - acceptable: wrap the existing `lighteval endpoint litellm ...` command pattern already used in this workspace
- [ ] Ensure the wrapper can control prompt text before inference
- [ ] Ensure the wrapper can recover sample-level evaluated outputs from `lighteval` artifacts after each run
- [ ] Do not duplicate benchmark loading logic if `lighteval` already handles it internally

**Implementation notes:**

- The first step should be an environment inspection pass inside `/root/miniconda3/envs/lighteval/bin/python` to determine whether prompt injection is easier through Python hooks or through generated YAML/config plus CLI execution.
- Prefer reusing the existing `lighteval endpoint litellm` execution path already proven by `run_lighteval_qwen25_instruct.sh` and `run_lighteval_vllm.sh`.
- The integration must remain deterministic for a fixed split, seed, and `max_examples`.

**Correctness criteria:**

- `lighteval` remains the source of truth for benchmark task definition and evaluation
- `gsm8k` and `math500` runs are launched through the same task identities used by ordinary `lighteval`
- `max_examples=N` remains deterministic

## Task 12: Add A Real `lighteval`/`vLLM` Invocation Layer

**Files:**
- Modify: `eval_prefix/client.py`
- Add tests in: `tests/test_client.py`

**Objective:** build the layer that launches `lighteval` against the live `vLLM` endpoint with the right generation parameters for each experiment mode.

- [ ] Generate a temporary `lighteval` model config or equivalent runtime config per run
- [ ] Control:
  - `base_url`
  - `api_key`
  - `model_name`
  - temperature/top-p/max token settings
  - `rollout_n`
  - `passk`
- [ ] Preserve support for dependency injection or fake subprocess execution in tests
- [ ] Add timeout/error handling around the launched `lighteval` process

**Important compatibility note:**

- Existing workspace YAML files use `base_url=http://127.0.0.1:<port>/v1` and `api_key=EMPTY`
- Existing scripts also set `served-model-name`, so the wrapper should accept `--model-name` explicitly rather than inferring from checkpoint paths
- For `no_prefix` and `fixed_prefix`, set `rollout_n=8`
- For `random_prefix` and `oracle_best_of_8_prefixes`, set `rollout_n=1` and `passk=1`

## Task 13: Replace Standalone Local Grading With `lighteval` Result Reuse

**Files:**
- Modify: `eval_prefix/grading.py`
- Add tests in: `tests/test_grading.py`

**Objective:** stop treating `grading.py` as an independent evaluator and instead consume the sample-level correctness that `lighteval` already computes.

- [ ] Inspect the output files emitted by `lighteval` for endpoint runs
- [ ] Identify where per-sample correctness / per-prompt metric information is stored
- [ ] Add parsing helpers that read those artifacts into our wrapper’s aggregation structures
- [ ] Remove any dependency on naive exact-match grading for real runs
- [ ] Keep local grading code only if needed for toy unit tests, and mark it explicitly as non-authoritative

**Correctness rule:**

- benchmark correctness must come from `lighteval`
- our wrapper may aggregate or regroup scored samples, but it must not silently replace the benchmark grader

## Task 14: Expand Mode Output To Preserve Prompt Text And Per-Sample Metadata

**Files:**
- Modify: `eval_prefix/modes.py`
- Modify: `eval_prefix/run_eval.py`
- Modify: `eval_prefix/report.py`

**Objective:** every generated sample must be traceable back to the exact injected prefix, launched run, and `lighteval`-evaluated result.

- [ ] Extend run metadata so each sample carries:
  - `sample_id`
  - `prefix_id`
  - `mode`
  - run identifier / shard identifier
  - evaluated reward from `lighteval`
- [ ] For `fixed_prefix`, preserve the user-selected prefix id instead of hardcoding `0`
- [ ] For `random_prefix`, preserve the sampled prefix ids in generated order across the 8 single-rollout runs
- [ ] For `oracle_best_of_8_prefixes`, preserve the one-to-one prefix-to-sample mapping across the 8 single-rollout runs
- [ ] Ensure `no_prefix` writes `prefix_id = null`

**Logic requirement:**

- reporting must not need to recompute benchmark evaluation
- aggregation must be reconstructible from persisted per-run/per-sample metadata

## Task 15: Implement Real CLI Config And End-To-End Runner

**Files:**
- Modify: `eval_prefix/config.py`
- Modify: `eval_prefix/run_eval.py`
- Modify: `README.md`
- Add tests in: `tests/test_config.py`
- Add tests in: `tests/test_run_eval.py`

**Objective:** turn the current toy runner into a real experiment entrypoint.

### Required CLI Surface

- [ ] `--task {gsm8k,math500}`
- [ ] `--mode {no_prefix,fixed_prefix,random_prefix,oracle_best_of_8_prefixes}`
- [ ] `--model-name`
- [ ] `--api-base`
- [ ] `--api-key`
- [ ] `--prefix-file`
- [ ] `--prefix-id`
- [ ] `--num-samples`
- [ ] `--temperature`
- [ ] `--top-p`
- [ ] `--max-tokens`
- [ ] `--split`
- [ ] `--max-examples`
- [ ] `--seed`
- [ ] `--output-dir`
- [ ] `--timeout-seconds`

### CLI Invariants

- [ ] `fixed_prefix` requires `--prefix-id`
- [ ] `oracle_best_of_8_prefixes` requires `--num-samples == 8`
- [ ] `no_prefix` should allow `--prefix-file` to be optional
- [ ] any prefix-using mode requires a readable prefix file with exactly 8 entries
- [ ] `prefix-id` must be in `[0, 7]`

### Runner Flow

- [ ] Parse args into `EvalConfig`
- [ ] Load prefixes if the mode needs them
- [ ] Build the `lighteval` invocation config
- [ ] For base/fixed modes, launch one `lighteval` run with `rollout_n=8`
- [ ] For random/oracle modes, launch 8 `lighteval` runs with `rollout_n=1`, `passk=1`
- [ ] Parse evaluated outputs from each run
- [ ] Aggregate them into the experiment-level schema
- [ ] Emit sample-level JSONL
- [ ] Emit prompt-level JSONL
- [ ] Emit run-level summary JSON
- [ ] Print a concise terminal summary at the end

## Task 16: Implement Full Reporting Artifacts

**Files:**
- Modify: `eval_prefix/report.py`
- Add tests in: `tests/test_report.py`

**Objective:** produce outputs that are easy to audit and aggregate later.

### Required Files Per Run

- [ ] `${output_dir}/samples.jsonl`
- [ ] `${output_dir}/prompts.jsonl`
- [ ] `${output_dir}/summary.json`
- [ ] `${output_dir}/config.json`

### `samples.jsonl` schema

- [ ] `task`
- [ ] `mode`
- [ ] `example_id`
- [ ] `sample_id`
- [ ] `prefix_id`
- [ ] `prompt_text`
- [ ] `response_text`
- [ ] `gold_answer`
- [ ] `reward`
- [ ] `source_run`

### `prompts.jsonl` schema

- [ ] `task`
- [ ] `mode`
- [ ] `example_id`
- [ ] `rewards`
- [ ] `avg8` and `pass8` for non-oracle modes
- [ ] `oracle_reward` and `best_prefix_id` for oracle mode

### `summary.json` schema

- [ ] `task`
- [ ] `mode`
- [ ] `num_prompts`
- [ ] `num_samples`
- [ ] `avg8_mean` and `pass8_mean` for non-oracle modes
- [ ] `oracle_mean` for oracle mode
- [ ] `model_name`
- [ ] `api_base`
- [ ] `seed`

**Aggregation rule:**

- run-level means are means over prompt-level metrics, not over raw samples

## Task 17: Add Environment-Aware Smoke Scripts

**Files:**
- Add: `run_eval_prefix_qwen25.sh`
- Add: `run_eval_prefix_ucb.sh`
- Modify: `README.md`

**Objective:** make the experiment runnable in this workspace without manual shell reconstruction.

- [ ] Reuse the same endpoint assumptions already present in:
  - `run_vllm_server_qwen25_instruct.sh`
  - `run_vllm_server.sh`
  - `run_lighteval_qwen25_instruct.sh`
  - `run_lighteval_vllm.sh`
- [ ] Use `/root/miniconda3/envs/lighteval/bin/python` explicitly for the runner scripts
- [ ] Add one script per known endpoint profile:
  - Qwen2.5-1.5B-Instruct on port `8001`
  - patched UCB-style checkpoint on port `8000`
- [ ] Support `MAX_EXAMPLES` env override for smoke runs
- [ ] Support `OUTPUT_ROOT` env override

### Example smoke command shape

```bash
MAX_EXAMPLES=20 OUTPUT_ROOT=./outputs_smoke \
/root/miniconda3/envs/lighteval/bin/python -m eval_prefix.run_eval \
  --task gsm8k \
  --mode random_prefix \
  --model-name qwen2.5-1.5b-instruct \
  --api-base http://127.0.0.1:8001/v1 \
  --api-key EMPTY \
  --prefix-file prefixes/prefixes.yaml \
  --num-samples 8 \
  --temperature 0.7 \
  --top-p 0.8 \
  --max-tokens 4096 \
  --max-examples "${MAX_EXAMPLES}"
```

### Mode execution rule

- [ ] `no_prefix`: one `lighteval` run, `rollout_n=8`
- [ ] `fixed_prefix`: one `lighteval` run, `rollout_n=8`
- [ ] `random_prefix`: eight `lighteval` runs, each `rollout_n=1`, `passk=1`
- [ ] `oracle_best_of_8_prefixes`: eight `lighteval` runs, each `rollout_n=1`, `passk=1`

## Task 18: Verification Sequence Before Any Full Experiment

- [ ] Run focused unit tests in the `lighteval` conda env
- [ ] Run `pytest tests -v`
- [ ] Run one `gsm8k` smoke test with `max_examples=5` for `no_prefix`
- [ ] Run one `gsm8k` smoke test with `max_examples=5` for `fixed_prefix`
- [ ] Run one `gsm8k` smoke test with `max_examples=5` for `random_prefix`
- [ ] Run one `gsm8k` smoke test with `max_examples=5` for `oracle_best_of_8_prefixes`
- [ ] Inspect generated `samples.jsonl`, `prompts.jsonl`, and `summary.json`
- [ ] Confirm per-example completion counts are always exactly 8 after aggregation
- [ ] Confirm prefix assignment logic matches the selected mode
- [ ] Confirm aggregated `pass@8` / oracle metrics are derived from `lighteval`-scored samples rather than local regrading
- [ ] Only then scale from smoke runs to full benchmark runs

## Task 19: Full Experiment Matrix

After the smoke tests pass, run:

- [ ] `gsm8k x no_prefix`
- [ ] `gsm8k x random_prefix`
- [ ] `gsm8k x fixed_prefix x 8`
- [ ] `gsm8k x oracle_best_of_8_prefixes`
- [ ] `math500 x no_prefix`
- [ ] `math500 x random_prefix`
- [ ] `math500 x fixed_prefix x 8`
- [ ] `math500 x oracle_best_of_8_prefixes`

### Output layout recommendation

- [ ] `outputs/<model_alias>/gsm8k/no_prefix/`
- [ ] `outputs/<model_alias>/gsm8k/random_prefix/`
- [ ] `outputs/<model_alias>/gsm8k/fixed_prefix_0/` through `fixed_prefix_7/`
- [ ] `outputs/<model_alias>/gsm8k/oracle_best_of_8_prefixes/`
- [ ] `outputs/<model_alias>/math500/...`

## Decision Rule Before Execution

Do not run the full experiment until all of the following are true:

- [ ] real `lighteval` task loading is implemented
- [ ] benchmark correctness is sourced from `lighteval` outputs
- [ ] JSONL reporting is complete
- [ ] the CLI runner works in the `lighteval` environment
- [ ] smoke tests succeed against a live `vLLM` endpoint

This continuation supersedes the assumption that the earlier minimal scaffold is experiment-ready. It is only the starting point.
