#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate a solver's responses to the benchmark parquets on one GPU, for one shard of the
questions: those whose index % dp_total equals dp_shard.

  - AMC and AIME: 32 samples at temperature 0.6, for mean@32
  - the others:   greedy
  - 4096 new tokens, the solver's system prompt, the question as the user message

Output: <out_dir>/<dataset>.shard<i>of<n>.jsonl, one record per (question, sample):
  {"data_source", "question", "ground_truth", "sample_idx", "raw"}
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd
import vllm
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reward.prompts import render, solver_chat  # noqa: E402

SAMPLING_DATASETS = {"amc23", "aime24", "aime25"}
N_SAMPLES = 32
MAX_TOKENS = 4096


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data_dir", required=True, help="dir holding <dataset>.parquet in verl's format")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--dp_shard", type=int, required=True)
    p.add_argument("--dp_total", type=int, required=True)
    args = p.parse_args()
    tag = f"[gen {args.dp_shard}/{args.dp_total}]"

    os.makedirs(args.out_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # max_model_len bounds the KV cache; it must hold the longest prompt plus MAX_TOKENS.
    model = vllm.LLM(model=args.model, tokenizer=args.model, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.9)

    for ds in args.datasets:
        out_path = os.path.join(args.out_dir, f"{ds}.shard{args.dp_shard}of{args.dp_total}.jsonl")
        # A rerun continues an interrupted evaluation: finished shards and merged datasets stay.
        if os.path.isfile(out_path) or os.path.isfile(os.path.join(args.out_dir, f"{ds}.jsonl")):
            print(f"{tag} skip {ds} (output exists)", flush=True)
            continue
        df = pd.read_parquet(os.path.join(args.data_dir, f"{ds}.parquet"))
        recs = [
            {
                "data_source": row["data_source"],
                "question": next(m["content"] for m in row["prompt"] if m["role"] == "user"),
                "ground_truth": row["reward_model"]["ground_truth"],
            }
            for i, (_, row) in enumerate(df.iterrows())
            if i % args.dp_total == args.dp_shard
        ]
        if ds in SAMPLING_DATASETS:
            sampling = {"temperature": 0.6, "top_p": 1.0, "n": N_SAMPLES}
        else:
            sampling = {"temperature": 0.0, "top_p": 1.0, "n": 1}
        sp = vllm.SamplingParams(max_tokens=MAX_TOKENS, stop_token_ids=[tokenizer.eos_token_id], **sampling)
        print(f"{tag} {ds}: {len(recs)} questions of {len(df)}, {sampling}", flush=True)
        responses = model.generate(render(tokenizer, [solver_chat(r["question"]) for r in recs]), sampling_params=sp, use_tqdm=True)

        # Written under a temporary name: a shard cut off by a kill must not be taken for a
        # finished one on the rerun.
        with open(out_path + ".tmp", "w") as fh:
            for r, resp in zip(recs, responses):
                for idx, o in enumerate(resp.outputs):
                    fh.write(json.dumps({**r, "sample_idx": idx, "raw": o.text}) + "\n")
        os.replace(out_path + ".tmp", out_path)
        print(f"{tag} {ds}: wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
