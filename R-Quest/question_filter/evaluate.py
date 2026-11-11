#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
First half of the filter: for one shard of generated questions, take the *current
solver's* nine validity votes per question, then m=10 math answers for those that
pass, and save them. cluster_answers.py turns the answers into majority votes once
this process has released the GPU.

Mirrors R-Quest question_evaluate/evaluate.py, split in two so the solver and the
verifier never share a GPU.
"""

import argparse
import json
import os
import sys

import vllm
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reward.rzero_timing import gpu, timed  # noqa: E402
from reward.validity import VALIDITY_VOTES, gate_sampling, gated_answers  # noqa: E402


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
        print(f"[eval seed={args.seed}] {VALIDITY_VOTES} votes, then {args.num_samples} answers, for {len(questions)} questions")
        rows = gated_answers(model, tokenizer, questions, *gate_sampling(vllm, tokenizer, args.num_samples))
        out = [{"question": q, **row} for q, row in zip(questions, rows)]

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
