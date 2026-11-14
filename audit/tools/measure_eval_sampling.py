#!/usr/bin/env python
"""Score one shard of one benchmark under a sampling setting other than the evaluation's.

The evaluation samples at temperature 1.0 with no top_p (evaluate/benchmarks.py), and under
it the base model scores about half of what it scored decoded greedily (REPORT_FINAL.md,
10.8). This tool generates the same prompts with the engine of gen_eval_responses.py and
the temperature and top_p given here, and grades the last box by math_verify alone, without
CoSineVerifier, so that settings can be compared on one GPU each. It changes nothing in the
evaluation. Temperature 0 generates one response per question, any other the benchmark's k.

Run through run_eval_sampling.sh, or in the training venv with R-Zero/env_prelude.sh sourced:
    CUDA_VISIBLE_DEVICES=0 python audit/tools/measure_eval_sampling.py --dataset gsm8k \
        --dp_total 25 --temperature 1.0 --top_p 0.99 --json result.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "R-Zero", "evaluate"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    p.add_argument("--dataset", default="gsm8k")
    p.add_argument("--dp_shard", type=int, default=0)
    p.add_argument("--dp_total", type=int, default=25)
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--top_p", type=float, help="vLLM's default (1.0) when omitted, as in the evaluation")
    p.add_argument("--json", required=True)
    args = p.parse_args()

    import pandas as pd
    import vllm
    from transformers import AutoTokenizer

    import gen_eval_responses as gen
    import grade_responses as grade
    from benchmarks import MAX_TOKENS, SAMPLES
    from reward.prompts import render, solver_chat

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = vllm.LLM(
        model=args.model, tokenizer=args.model, dtype="bfloat16", max_model_len=gen.MAX_PROMPT_TOKENS + MAX_TOKENS, gpu_memory_utilization=0.9
    )
    df = pd.read_parquet(os.path.join(REPO, "R-Zero", "benchmarks", "data", f"{args.dataset}.parquet"))
    rows = [row for i, (_, row) in enumerate(df.iterrows()) if i % args.dp_total == args.dp_shard]
    questions = [next(m["content"] for m in row["prompt"] if m["role"] == "user") for row in rows]
    golds = [str(row["reward_model"]["ground_truth"]) for row in rows]

    n = 1 if args.temperature == 0 else SAMPLES[args.dataset]
    sampling = {"n": n, "temperature": args.temperature, "max_tokens": MAX_TOKENS, "stop_token_ids": [tokenizer.eos_token_id]}
    if args.top_p is not None:
        sampling["top_p"] = args.top_p
    responses = model.generate(render(tokenizer, [solver_chat(q) for q in questions]), sampling_params=vllm.SamplingParams(**sampling), use_tqdm=False)

    outputs = [(q, o) for q, r in enumerate(responses) for o in r.outputs]
    preds = [grade.boxed_answer(o.text) for _, o in outputs]
    boxed = [i for i, pred in enumerate(preds) if pred]
    correct = dict(zip(boxed, grade.rule_grades([(preds[i], golds[outputs[i][0]]) for i in boxed])))
    per_question = collections.Counter(outputs[i][0] for i in boxed if correct[i])
    total = len(outputs)
    result = {
        "model": args.model,
        "dataset": args.dataset,
        "shard": f"{args.dp_shard}/{args.dp_total}",
        "temperature": args.temperature,
        "top_p": args.top_p,
        "n": n,
        "questions": len(questions),
        "responses": total,
        "rule_correct_pct": round(100.0 * sum(correct.values()) / total, 2),
        "no_boxed_pct": round(100.0 * (total - len(boxed)) / total, 2),
        "at_limit_pct": round(100.0 * sum(o.finish_reason == "length" for _, o in outputs) / total, 2),
        "tokens_mean": round(statistics.fmean(len(o.token_ids) for _, o in outputs), 1),
        "questions_all_correct_pct": round(100.0 * sum(c == n for c in per_question.values()) / len(questions), 1),
    }
    with open(args.json, "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
