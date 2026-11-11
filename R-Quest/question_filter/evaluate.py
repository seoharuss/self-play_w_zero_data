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

# Shared with vllm_service/start_vllm_server.py so the two cannot drift apart.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reward.rzero_timing import gpu, timed  # noqa: E402
from reward.validity import VALIDITY_VOTES, VOTE_SAMPLING, gated_answers  # noqa: E402


def main(args: argparse.Namespace) -> None:
    in_path = os.path.join(args.in_dir, f"{args.save_name}_{args.seed}.json")
    out_path = os.path.join(args.out_dir, f"{args.save_name}_{args.seed}_answers.json")
    if not os.path.exists(in_path):
        print(f"[eval seed={args.seed}] ERROR: no input file {in_path}", flush=True)
        raise SystemExit(2)

    with open(in_path) as fh:
        data = json.load(fh)
    correct = [item for item in data if item.get("score") == 0]
    if not correct:
        os.makedirs(args.out_dir, exist_ok=True)
        with open(out_path, "w") as fh:
            json.dump([], fh)
        print(f"[eval seed={args.seed}] nothing to do")
        return

    questions = [item["question"] for item in correct]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    with timed("solver_model_load", gpu()):
        model = vllm.LLM(
            model=args.model,
            tokenizer=args.model,
            gpu_memory_utilization=args.gpu_mem_util,
            seed=int(args.seed),
        )
    # Same sampling as ../R-Zero (its paper's top_p=0.99, no top_k), kept for the comparison.
    # The R-Quest paper and official code use top_p=1.0, top_k=40 here; see the README.
    sp = vllm.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=1.0,
        top_p=0.99,
        stop_token_ids=[tokenizer.eos_token_id],
        n=args.num_samples,
    )
    vote_sp = vllm.SamplingParams(
        max_tokens=args.max_tokens,
        stop_token_ids=[tokenizer.eos_token_id],
        n=VALIDITY_VOTES,
        **VOTE_SAMPLING,
    )

    print(f"[eval seed={args.seed}] {VALIDITY_VOTES} votes, then {args.num_samples} answers, for {len(questions)} questions")
    rows = gated_answers(model, tokenizer, questions, vote_sp, sp)
    out =[{"question": q, **row} for q, row in zip(questions, rows)]

    os.makedirs(args.out_dir, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[eval seed={args.seed}] wrote {len(out)} -> {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--num_samples", type=int, default=10)
    p.add_argument("--seed", type=str, default="0")
    p.add_argument("--save_name", type=str, required=True)
    p.add_argument("--in_dir", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--gpu_mem_util", type=float, default=0.85)
    p.add_argument("--max_tokens", type=int, default=4096)
    main(p.parse_args())
