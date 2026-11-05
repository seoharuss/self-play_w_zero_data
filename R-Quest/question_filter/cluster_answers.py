#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Second half of the filter: drop the questions the validity gate rejected, cluster the
others' solver answers with CoSineVerifier, apply the heuristic drops, and write the
results JSON. Runs after the solver's vLLM has exited, so the verifier has the GPU to
itself.
"""

import argparse
import json
import os
import sys
from typing import List

# Shared with reward/challenger_reward.py so the two cannot drift apart.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reward.answer_equiv import cluster_majority_batch  # noqa: E402


def main(args: argparse.Namespace) -> None:
    in_path = os.path.join(args.out_dir, f"{args.save_name}_{args.seed}_answers.json")
    out_path = os.path.join(args.out_dir, f"{args.save_name}_{args.seed}_results.json")
    with open(in_path) as fh:
        all_rows = json.load(fh)
    rows = [r for r in all_rows if r["validity_decision"] == "VALID"]
    print(f"[cluster seed={args.seed}] gate kept {len(rows)}/{len(all_rows)}", flush=True)

    # Empty answers do not count here, as in the official evaluator and R-Zero's filter.
    for r in rows:
        r["results"] = [b for b in r["results"] if b]
    clusters = cluster_majority_batch([r["question"] for r in rows], [r["results"] for r in rows])

    out: List[dict] = []
    for r, (maj, score, _) in zip(rows, clusters):
        question = r["question"]
        # Same heuristic drops as R-Zero.
        if not maj or "证明" in question or "box" in question.lower() or "text" in maj.lower():
            continue
        out.append({"question": question, "answer": maj, "score": score, "results": r["results"]})

    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[cluster seed={args.seed}] wrote {len(out)} -> {out_path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=str, required=True)
    p.add_argument("--save_name", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    main(p.parse_args())
