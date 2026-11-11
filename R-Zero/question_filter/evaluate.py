#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
First half of the filter: for one shard of generated questions, run the *current
solver* m=10 times per question and save the boxed answers. cluster_answers.py
turns them into majority votes once this process has released the GPU.

Mirrors R-Zero question_evaluate/evaluate.py, split in two so the solver and the
verifier never share a GPU.
"""

import argparse
import json
import os
import sys

import vllm
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reward.answer_equiv import extract_boxed_content  # noqa: E402
from reward.prompts import SOLVER_SAMPLING, render, solver_chat  # noqa: E402
from reward.rzero_timing import gpu, timed  # noqa: E402


def main(args: argparse.Namespace) -> None:
    in_path = os.path.join(args.in_dir, f"{args.save_name}_{args.seed}.json")
    out_path = os.path.join(args.out_dir, f"{args.save_name}_{args.seed}_answers.json")
    with open(in_path) as fh:
        questions = [item["question"] for item in json.load(fh) if item["score"] == 0]

    out = []
    if questions:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        with timed("solver_model_load", gpu()):
            model = vllm.LLM(model=args.model, tokenizer=args.model, gpu_memory_utilization=0.85, seed=int(args.seed))
        sp = vllm.SamplingParams(
            max_tokens=4096, stop_token_ids=[tokenizer.eos_token_id], n=args.num_samples, **SOLVER_SAMPLING
        )
        print(f"[eval seed={args.seed}] generating {args.num_samples} per q for {len(questions)} questions")
        with timed("solver_answers", gpu()):
            responses = model.generate(render(tokenizer, [solver_chat(q) for q in questions]), sampling_params=sp, use_tqdm=True)
        # Empty boxes are dropped here and so leave the majority share's denominator, as in
        # the official filter. The challenger reward keeps them.
        out = [
            {"question": q, "results": [b for b in (extract_boxed_content(o.text) for o in r.outputs) if b]}
            for q, r in zip(questions, responses)
        ]

    os.makedirs(args.out_dir, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[eval seed={args.seed}] wrote {len(out)} -> {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--num_samples", type=int, required=True)
    p.add_argument("--seed", type=str, required=True)
    p.add_argument("--save_name", type=str, required=True)
    p.add_argument("--in_dir", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    main(p.parse_args())
