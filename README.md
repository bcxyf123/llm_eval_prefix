# Prefix Evaluation

This project evaluates a frozen checkpoint through an OpenAI-compatible `vLLM`
server under four paradigms:

- `no_prefix`
- `fixed_prefix`
- `random_prefix`
- `oracle_best_of_8_prefixes`

The implementation is organized under [`eval_prefix`](/root/autodl-tmp/test/eval_prefix)
and follows the plan in [`tmp.md`](/root/autodl-tmp/test/tmp.md).

Key behavior:

- `no_prefix` and `fixed_prefix` use `lighteval` aggregate benchmark outputs directly.
- `random_prefix` and `oracle_best_of_8_prefixes` keep prompt-level arm metadata for post-hoc analysis.
- Prefixes are prepended to each question.
- The instruction suffix `Take a deep breath and work on this problem step-by-step and output the final answer within \boxed{}.` is appended to every question.

Direct runner shape:

```bash
/root/miniconda3/envs/lighteval/bin/python -m eval_prefix.run_eval \
  --task gsm8k \
  --mode no_prefix \
  --model-name qwen2.5-1.5b-instruct \
  --api-base http://127.0.0.1:8001/v1 \
  --api-key EMPTY \
  --num-samples 8 \
  --output-dir outputs/gsm8k/no_prefix
```

Smoke scripts:

- [`run_eval_prefix_qwen25.sh`](/root/autodl-tmp/test/run_eval_prefix_qwen25.sh)
- [`run_eval_prefix_ucb.sh`](/root/autodl-tmp/test/run_eval_prefix_ucb.sh)

Examples:

```bash
MAX_EXAMPLES=5 MODE=no_prefix ./run_eval_prefix_qwen25.sh
MAX_EXAMPLES=5 MODE=fixed_prefix PREFIX_ID=0 ./run_eval_prefix_qwen25.sh
MAX_EXAMPLES=5 MODE=random_prefix ./run_eval_prefix_qwen25.sh
MAX_EXAMPLES=5 MODE=oracle_best_of_8_prefixes ./run_eval_prefix_ucb.sh
```

Outputs:

- `config.json`
- `summary.json`
- `samples.jsonl` for `random_prefix` and `oracle_best_of_8_prefixes`
- `prompts.jsonl` for `random_prefix` and `oracle_best_of_8_prefixes`
