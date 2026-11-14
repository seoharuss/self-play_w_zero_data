#!/usr/bin/env python
"""Measure how the evaluation's generation uses one GPU: tokens per second, how full the KV
cache is, how many requests run and wait, and how often the scheduler preempts.

Why a tool: vLLM 0.11 preempts without a log line (v1/core/sched/scheduler.py), and the
offline engine keeps its statistics off unless asked, so the logs of an evaluation cannot
show either. GPU utilisation cannot: it reads near 100% whether the engine decodes or
recomputes what a preemption threw away.

Generates one shard of one benchmark exactly as gen_eval_responses.py does (same prompts,
sampling and engine), with the statistics on and the settings under test replaced:
  --max_num_seqs             requests the scheduler runs at once (vLLM's default for this
                             GPU class when omitted)
  --gpu_memory_utilization   to try several engines on one GPU

Every VLLM_LOG_STATS_INTERVAL seconds (set it to 5 or so) it records the engine's own
throughput, running and waiting requests, KV cache usage and the preemption counter.
"saturated" in the result covers the samples taken while requests were waiting, which is
the state a full evaluation is in for most of its time.

"kv_token_reads_per_s" is throughput x cached tokens / running requests over the samples
with the cache at 95% or more and requests waiting: how many cached tokens the running
requests read per second, each decoding step reading the whole context of each. Where it
stays the same while the number of running requests changes, decoding is bound by reading
the cache, and throughput is that number divided by the mean context length. On a B200
with Qwen3-4B-Base it was 23.4M to 23.9M at max_num_seqs 256, 512 and 1024 and at
gpu_memory_utilization 0.9 and 0.97 (audit/measurements/eval_throughput_qwen3_4b_base.json).

Run in the training venv, with R-Zero/env_prelude.sh sourced as run_solver_eval.sh does:
    CUDA_VISIBLE_DEVICES=0 VLLM_LOG_STATS_INTERVAL=5 python audit/tools/measure_eval_throughput.py \
        --dataset gsm8k --dp_shard 0 --dp_total 8 --max_num_seqs 256 --json result.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "R-Zero", "evaluate"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    p.add_argument("--dataset", default="gsm8k")
    p.add_argument("--dp_shard", type=int, default=0)
    p.add_argument("--dp_total", type=int, default=8)
    p.add_argument("--max_num_seqs", type=int)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    p.add_argument("--json", required=True)
    args = p.parse_args()

    import pandas as pd
    import vllm
    from transformers import AutoTokenizer

    import gen_eval_responses as gen
    from benchmarks import MAX_TOKENS
    from reward.prompts import render, solver_chat

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    engine_kwargs = {} if args.max_num_seqs is None else {"max_num_seqs": args.max_num_seqs}
    model = vllm.LLM(
        model=args.model,
        tokenizer=args.model,
        dtype="bfloat16",
        max_model_len=gen.MAX_PROMPT_TOKENS + MAX_TOKENS,
        gpu_memory_utilization=args.gpu_memory_utilization,
        disable_log_stats=False,
        **engine_kwargs,
    )

    def preemptions() -> int:
        return sum(m.value for m in model.get_metrics() if "preempt" in m.name)

    rows = []

    class StatLines(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if "GPU KV cache usage" not in str(record.msg):
                return
            _, _, gen_tps, running, waiting, kv_pct, _ = record.args
            rows.append(
                {
                    "t": round(record.created - t0, 1),
                    "gen_tps": round(gen_tps, 1),
                    "running": running,
                    "waiting": waiting,
                    "kv_pct": round(kv_pct, 1),
                    "preemptions": preemptions(),
                }
            )

    logging.getLogger("vllm.v1.metrics.loggers").addHandler(StatLines())

    df = pd.read_parquet(os.path.join(REPO, "R-Zero", "benchmarks", "data", f"{args.dataset}.parquet"))
    questions = [
        next(m["content"] for m in row["prompt"] if m["role"] == "user")
        for i, (_, row) in enumerate(df.iterrows())
        if i % args.dp_total == args.dp_shard
    ]
    prompts = render(tokenizer, [solver_chat(q) for q in questions])
    sp = gen.sampling_params(args.dataset, tokenizer.eos_token_id)
    t0 = time.time()
    responses = model.generate(prompts, sampling_params=sp, use_tqdm=False)
    wall = time.time() - t0

    lengths = [len(o.token_ids) for r in responses for o in r.outputs]
    at_limit = sum(o.finish_reason == "length" for r in responses for o in r.outputs)
    saturated = [r for r in rows if r["waiting"] > 0]
    kv_tokens = model.llm_engine.vllm_config.cache_config.num_gpu_blocks * model.llm_engine.vllm_config.cache_config.block_size
    reads = [r["gen_tps"] * r["kv_pct"] / 100 * kv_tokens / r["running"] for r in saturated if r["kv_pct"] >= 95 and r["running"]]
    result = {
        "model": args.model,
        "dataset": args.dataset,
        "shard": f"{args.dp_shard}/{args.dp_total}",
        "max_num_seqs": model.llm_engine.vllm_config.scheduler_config.max_num_seqs,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "kv_cache_tokens": kv_tokens,
        "requests": len(lengths),
        "tokens": sum(lengths),
        "at_limit": at_limit,
        "wall_s": round(wall, 1),
        "tokens_per_s": round(sum(lengths) / wall, 1),
        "preemptions": preemptions(),
        "kv_pct_max": max((r["kv_pct"] for r in rows), default=None),
        "saturated": {
            "seconds": round(saturated[-1]["t"], 1) if saturated else 0.0,
            "gen_tps_mean": round(statistics.fmean(r["gen_tps"] for r in saturated), 1) if saturated else None,
            "running_mean": round(statistics.fmean(r["running"] for r in saturated), 1) if saturated else None,
            "kv_pct_mean": round(statistics.fmean(r["kv_pct"] for r in saturated), 1) if saturated else None,
            "preemptions": saturated[-1]["preemptions"] if saturated else 0,
            "kv_token_reads_per_s": round(statistics.fmean(reads)) if reads else None,
        },
        "samples": rows,
    }
    with open(args.json, "w") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
