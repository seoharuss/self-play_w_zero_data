#!/usr/bin/env python
"""Print the actual values of one training stage from verl's rollout dump and trainer log.

    python inspect_rollouts.py --rollouts <trainer.rollout_data_dir> --n <rollout.n> \
        [--log <stage>.log] [--tokenizer <model dir or id>] [--max_response 4096]

Reports per step: reward distribution, the share of GRPO groups whose rewards are all
equal (their advantages are exactly 0, so they give no policy gradient), response
lengths and the share cut off at the response limit, and whether a response shows text
after the assistant's turn (which means generation ran past <|im_end|>).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import Counter

import numpy as np


def group_stats(scores: list, n: int) -> dict:
    """Rollouts of one prompt are adjacent in the dump (verl repeats interleaved)."""
    groups = [scores[i : i + n] for i in range(0, len(scores), n)]
    zero_var = sum(1 for g in groups if len(set(g)) == 1)
    adv = []
    for g in groups:
        mean, std = np.mean(g), np.std(g, ddof=1) if len(g) > 1 else 0.0
        adv.extend([(x - mean) / (std + 1e-6) for x in g])
    return {
        "groups": len(groups),
        "zero_variance_groups": zero_var,
        "zero_variance_share": zero_var / max(len(groups), 1),
        "zero_advantage_share": float(np.mean(np.abs(adv) < 1e-9)),
        "advantage_abs_max": float(np.max(np.abs(adv))) if adv else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--log", default="")
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--max_response", type=int, default=4096)
    ap.add_argument("--show", type=int, default=0, help="print this many raw outputs of the first step")
    args = ap.parse_args()

    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer)

    for path in sorted(glob.glob(os.path.join(args.rollouts, "*.jsonl")), key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)) or 0)):
        rows = [json.loads(line) for line in open(path)]
        scores = [float(r["score"]) for r in rows]
        out = {
            "file": os.path.basename(path),
            "rows": len(rows),
            "keys": sorted(rows[0].keys()),
            "score_mean": float(np.mean(scores)),
            "score_std": float(np.std(scores)),
            "score_min": float(np.min(scores)),
            "score_max": float(np.max(scores)),
            "score_histogram": dict(sorted(Counter(round(s, 2) for s in scores).items())),
            **group_stats(scores, args.n),
        }
        # Adjacent rows should share a prompt if the grouping assumption holds.
        inputs = [r["input"] for r in rows]
        out["groups_with_one_prompt"] = sum(
            1 for i in range(0, len(inputs), args.n) if len(set(inputs[i : i + args.n])) == 1
        )
        for key in ("format", "p_hat", "r_rep", "accuracy", "novelty", "validity_valid", "terra"):
            if key in rows[0]:
                vals = [float(r[key]) for r in rows]
                out[f"{key}_mean"] = float(np.mean(vals))
        outputs = [r["output"] for r in rows]
        out["empty_outputs"] = sum(1 for o in outputs if not o.strip())
        out["distinct_outputs"] = len(set(outputs))
        # A decoded response that still contains a role marker ran past the turn end.
        out["outputs_with_text_after_turn_end"] = sum(
            1 for o in outputs if re.search(r"\n(user|assistant|system)\n", o)
        )
        if tok is not None:
            lens = [len(tok(o, add_special_tokens=False)["input_ids"]) for o in outputs]
            out["response_tokens_mean"] = float(np.mean(lens))
            out["response_tokens_p50_p90_max"] = [int(np.percentile(lens, 50)), int(np.percentile(lens, 90)), int(max(lens))]
            # Decoding drops special tokens, so "at the limit" is approximate from text.
            out["responses_near_limit_share"] = float(np.mean([length >= args.max_response - 8 for length in lens]))
        print(json.dumps(out, indent=2))
        if args.show:
            for r in rows[: args.show]:
                print("-" * 80)
                print("SCORE", r["score"], {k: r[k] for k in r if k not in ("input", "output", "gts")})
                print(r["output"][:1500])
            args.show = 0

    if args.log:
        text = re.sub(r"\x1b\[[0-9;]*m", "", open(args.log, errors="replace").read())
        for m in re.finditer(r"step:(\d+) - (.*)", text):
            metrics = dict(kv.split(":", 1) for kv in m.group(2).split(" - ") if ":" in kv)
            keep = {
                k: metrics[k]
                for k in metrics
                if re.search(
                    r"actor/(pg_loss|kl_loss|kl_coef|grad_norm|lr|ppo_kl|pg_clipfrac|entropy)|critic/(score|rewards|advantages|returns)|response_length|prompt_length|training/",
                    k,
                )
            }
            print(f"step {m.group(1)} metrics:", json.dumps(keep, indent=1))


if __name__ == "__main__":
    main()
