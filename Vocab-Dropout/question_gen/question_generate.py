#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate `--num_samples` problems with the challenger on one GPU, under vocabulary dropout:
every MASK_BATCH prompts get a new mask (rollout/vocab_mask.py). Output: a JSON list of
{question, answer, score}, score 0 if the response passes the challenger reward's format
check and -1 otherwise.

Mirrors R-Zero's question_generate/question_generate.py, which accepts more: it takes
the last of several blocks.
"""

import argparse
import json
import os
import sys

import vllm
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reward.answer_equiv import parse_challenger_output  # noqa: E402
from reward.prompts import challenger_chat, render  # noqa: E402
from reward.rzero_timing import gpu, timed  # noqa: E402
from rollout import vocab_mask  # noqa: E402

MASK_BATCH = 256  # prompts per mask, as in the official question generation


def main(args: argparse.Namespace) -> None:
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    with timed("pool_model_load", gpu()):
        model = vllm.LLM(model=args.model, tokenizer=args.model, gpu_memory_utilization=0.85, seed=int(args.seed))
    sampling = dict(max_tokens=4096, temperature=1.0, top_p=0.99, n=1, stop_token_ids=[tokenizer.eos_token_id])
    # One generate() call, so the engine batches across masks; a prompt's mask is its batch's.
    masks, params = [], []
    for i in range(args.num_samples):
        if i % MASK_BATCH == 0:
            seed = vocab_mask.mask_seed(args.mask_seed, args.iteration, f"gen{args.seed}", i // MASK_BATCH)
            mask = vocab_mask.allowed_ids(tokenizer, args.alpha, seed)  # None without dropout
            batch_params = vllm.SamplingParams(allowed_token_ids=mask and mask[0], **sampling)
        masks.append((mask, seed))
        params.append(batch_params)
    print(f"[gen seed={args.seed}] generating {args.num_samples}")
    with timed("pool_generation", gpu()):
        completions = model.generate(render(tokenizer, [challenger_chat()]) * args.num_samples, sampling_params=params)

    results = []
    for c, (mask, seed) in zip(completions, masks):
        if mask:
            vocab_mask.check(c.outputs[0].token_ids, mask[1], seed)
        response = c.outputs[0].text
        parsed = parse_challenger_output(response)
        if parsed:
            results.append({"question": parsed[0], "answer": parsed[1], "score": 0})
        else:
            results.append({"question": response, "answer": "", "score": -1})

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{args.save_name}_{args.seed}.json")
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"[gen seed={args.seed}] wrote {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--num_samples", type=int, required=True)
    p.add_argument("--seed", type=str, required=True, help="seed and shard suffix")
    p.add_argument("--save_name", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--alpha", type=float, required=True, help="retention probability; 1.0 is no dropout")
    p.add_argument("--mask_seed", type=int, required=True, help="the run's mask seed")
    p.add_argument("--iteration", type=int, required=True)
    main(p.parse_args())
