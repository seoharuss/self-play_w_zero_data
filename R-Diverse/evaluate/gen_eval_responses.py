#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate a solver's responses to the benchmark parquets on one GPU, for one shard of the
questions: those whose index % dp_total equals dp_shard.

  - benchmarks.SAMPLES[dataset] sampled responses per question, for mean@k
  - temperature and the limit on new tokens from benchmarks.py, for every dataset
  - the solver's system prompt, the question as the user message

Output: <out_dir>/<dataset>.shard<i>of<n>.jsonl, one record per (question, sample):
  {"data_source", "question", "ground_truth", "sample_idx", "raw", "tokens", "finish_reason"}
`tokens` is the engine's count of generated tokens and `finish_reason` is "length" for a
response that ran to the limit: tokenizing `raw` again does not give either back.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd
import vllm
from transformers import AutoTokenizer

from benchmarks import MAX_TOKENS, SAMPLES, TEMPERATURE

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reward.prompts import render, solver_chat  # noqa: E402

# Room for the prompt in the engine's context. The longest benchmark prompt is 1,281 tokens.
MAX_PROMPT_TOKENS = 4096


def sampling_params(dataset: str, eos_token_id: int) -> vllm.SamplingParams:
    return vllm.SamplingParams(n=SAMPLES[dataset], temperature=TEMPERATURE, max_tokens=MAX_TOKENS, stop_token_ids=[eos_token_id])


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
    # vLLM ends a response where prompt and response together reach max_model_len.
    # The statistics are on so that the log shows KV cache usage and waiting requests: vLLM
    # preempts without a log line. No engine setting is tuned here because none measured
    # mattered: generation is bound by reading the KV cache (REPORT_FINAL.md, 10.5).
    model = vllm.LLM(
        model=args.model,
        tokenizer=args.model,
        dtype="bfloat16",
        max_model_len=MAX_PROMPT_TOKENS + MAX_TOKENS,
        gpu_memory_utilization=0.9,
        disable_log_stats=False,
    )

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
        sp = sampling_params(ds, tokenizer.eos_token_id)
        print(f"{tag} {ds}: {len(recs)} questions of {len(df)}, n={sp.n} temperature={sp.temperature} max_tokens={sp.max_tokens}", flush=True)
        prompts = render(tokenizer, [solver_chat(r["question"]) for r in recs])
        longest = max(len(ids) for ids in tokenizer(prompts, add_special_tokens=False)["input_ids"])
        if longest > MAX_PROMPT_TOKENS:
            raise ValueError(f"{ds}: a prompt of {longest} tokens leaves its responses fewer than {MAX_TOKENS}; raise MAX_PROMPT_TOKENS")
        responses = model.generate(prompts, sampling_params=sp, use_tqdm=True)

        # Written under a temporary name: a shard cut off by a kill must not be taken for a
        # finished one on the rerun.
        with open(out_path + ".tmp", "w") as fh:
            for r, resp in zip(recs, responses):
                for idx, o in enumerate(resp.outputs):
                    rec = {**r, "sample_idx": idx, "raw": o.text, "tokens": len(o.token_ids), "finish_reason": o.finish_reason}
                    fh.write(json.dumps(rec) + "\n")
        os.replace(out_path + ".tmp", out_path)
        preemptions = sum(m.value for m in model.get_metrics() if "preempt" in m.name)
        print(f"{tag} {ds}: wrote {out_path} (preemptions so far: {preemptions})", flush=True)


if __name__ == "__main__":
    main()
