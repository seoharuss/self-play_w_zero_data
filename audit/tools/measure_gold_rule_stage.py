#!/usr/bin/env python
"""
Can the first grading stage read the ground truths as the benchmarks store them?

Benchmark grading gives the last \\boxed{} to verl's math_verify and sends what that rejects
to CoSineVerifier. Some benchmarks store a ground truth as written in a sentence, wrapped
in $...$ or ending in a period, which a response does not box. This counts those ground
truths per benchmark, and how many math_verify still accepts when the answer is the bare
expression. (A ground truth compared with itself says nothing: equal strings always pass.)

CPU only:
  python audit/tools/measure_gold_rule_stage.py --recipe R-Zero --out audit/measurements/gold_rule_stage.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd


def bare(gold: str) -> str:
    """`gold` without a final period and without the $...$ around the whole of it."""
    b = gold.strip().rstrip(".").strip()
    if len(b) > 1 and b[0] == "$" and b[-1] == "$" and "$" not in b[1:-1]:
        b = b[1:-1].strip()
    return b


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--recipe", required=True, help="a baseline directory, e.g. R-Zero")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    sys.path.insert(0, os.path.join(args.recipe, "evaluate"))
    import grade_responses
    from benchmarks import SAMPLES

    result = {}
    for ds in SAMPLES:
        df = pd.read_parquet(os.path.join(args.recipe, "benchmarks", "data", f"{ds}.parquet"))
        golds = [str(r["ground_truth"]) for r in df["reward_model"]]
        wrapped = [g for g in golds if bare(g) != g]
        accepted = grade_responses.rule_grades([(bare(g), g) for g in wrapped]) if wrapped else []
        result[ds] = {
            "questions": len(golds),
            "wrapped": len(wrapped),
            "bare_answer_accepted": sum(accepted),
            "bare_answer_rejected": [g for g, ok in zip(wrapped, accepted) if not ok],
        }
        print(f"{ds:<15} {len(golds):>5} questions, {len(wrapped):>4} wrapped, {sum(accepted):>4} of them accepted bare", flush=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
