#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Concatenate per-shard evaluator outputs, apply the delta-band filter, mix in replay rows
from the memory bank, and write a verl-format parquet for solver training.

Row schema matches the math500-style verl eval parquets: data_source / prompt
(chat messages) / ability / reward_model {ground_truth} / extra_info. A replay row is an
earlier iteration's question with the pseudo-label it had then; the solver reward treats
it like any other row.
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reward.memory_bank import band_rows, replay_rows  # noqa: E402
from reward.prompts import solver_chat  # noqa: E402


def main(args: argparse.Namespace) -> None:
    rows = band_rows(args.in_dir, args.save_name, args.min_score, args.max_score)
    # As in R-Zero, a batch of this iteration's own questions must survive: replay rows
    # must not let a run go on that R-Zero would stop.
    if len(rows) < args.min_rows:
        raise SystemExit(f"[upload] ERROR: {len(rows)} rows survive the filter, fewer than one batch of {args.min_rows}")
    replay = replay_rows(args.memory_dir, args.iteration, len(rows), args.replay_ratio)
    df = pd.DataFrame(
        [
            {
                "data_source": "rdiverse_self_play" if i < len(rows) else "rdiverse_replay",
                "prompt": solver_chat(r["question"]),
                "ability": "math",
                "reward_model": {"ground_truth": r["answer"]},
                "extra_info": {
                    "index": i,
                    # The verifier needs the question to grade a response.
                    "question": r["question"],
                    "p_hat": float(r["score"]),
                    "save_name": args.save_name,
                },
            }
            for i, r in enumerate(rows + replay)
        ]
    )
    os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
    df.to_parquet(args.out_path, index=False)
    print(f"[upload] wrote {len(df)} rows -> {args.out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in_dir", type=str, required=True)
    p.add_argument("--save_name", type=str, required=True)
    p.add_argument("--out_path", type=str, required=True)
    p.add_argument("--min_score", type=float, required=True)
    p.add_argument("--max_score", type=float, required=True)
    p.add_argument("--memory_dir", type=str, required=True)
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--replay_ratio", type=float, default=0.3)
    p.add_argument("--min_rows", type=int, required=True)
    main(p.parse_args())
