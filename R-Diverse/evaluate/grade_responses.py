#!/usr/bin/env python
"""
Grade benchmark responses in two stages.

  1. Rule-based: verl's math_verify scorer compares the last \\boxed{} of the response
     with the ground truth.
  2. Answers the rule rejects go to CoSineVerifier-Tool-4B, which decides.

A response without a well-formed \\boxed{} is wrong, with no call to either stage.
A verifier outage raises. A verification that ends without a verdict counts as wrong
and is reported as `no_verdict`.

Reads <in_dir>/<dataset>.jsonl and writes <out_dir>/<dataset>.jsonl, every record with
its grade, and the totals to --summary.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Sequence, Tuple

from verl.utils.reward_score import math_verify

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reward"))
from solver_reward import boxed_answer  # noqa: E402
from verifier_client import verify_batch  # noqa: E402

GRADER = "math_verify, then CoSineVerifier-Tool-4B on the answers it rejects"


def _rule(answer: str, ground_truth: str) -> bool:
    return math_verify.compute_score("\\boxed{" + answer + "}", ground_truth) > 0.5


def rule_grades(pairs: Sequence[Tuple[str, str]]) -> List[bool]:
    """math_verify on (boxed answer, ground truth) pairs. An error or a timeout is a rejection."""
    # compute_score blocks on verl's own process pool, so threads are enough here.
    with ThreadPoolExecutor(max_workers=8) as pool:
        grades = list(pool.map(lambda p: _rule(*p), pairs))
    # compute_score turns every failure into a rejection, and a broken process pool fails on
    # every later call: without this check the grader would become verifier-only unnoticed.
    if not _rule("1", "1"):
        raise RuntimeError("math_verify rejects 1 = 1: its process pool is broken, the grades above cannot be trusted")
    return grades


def grade_dataset(in_path: str, out_path: str) -> Dict[str, float]:
    with open(in_path) as fh:
        records = [json.loads(line) for line in fh]
    if not records:
        raise ValueError(f"{in_path} has no records")

    preds = [boxed_answer(r["raw"]) for r in records]
    boxed = [i for i, pred in enumerate(preds) if pred]
    by_rule = dict(zip(boxed, rule_grades([(preds[i], str(records[i]["ground_truth"])) for i in boxed])))
    rejected = [i for i in boxed if not by_rule[i]]
    stats: collections.Counter = collections.Counter()
    verdicts = verify_batch(
        [(records[i]["question"], preds[i], str(records[i]["ground_truth"])) for i in rejected], tag="benchmark", stats=stats
    )
    by_verifier = dict(zip(rejected, verdicts))

    for i, r in enumerate(records):
        r["pred"] = preds[i]
        r["grade"] = "no_boxed" if i not in by_rule else "rule" if by_rule[i] else "verifier" if by_verifier[i] else "wrong"
        r["final_score"] = 1.0 if r["grade"] in ("rule", "verifier") else 0.0
    with open(out_path, "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

    n = len(records)
    count = {g: sum(r["grade"] == g for r in records) for g in ("rule", "verifier", "no_boxed")}
    correct = count["rule"] + count["verifier"]
    return {
        "n": n,
        "rule_correct": count["rule"],
        "verifier_correct": count["verifier"],
        "no_boxed": count["no_boxed"],
        "no_verdict": stats["no_verdict"],
        "final_correct": correct,
        "final_pct": 100.0 * correct / n,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in_dir", required=True, help="dir holding <dataset>.jsonl from gen_eval_responses.py")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--summary", required=True, help="path of the summary JSON to write")
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--model", required=True, help="recorded in summary.json")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    datasets = {}
    for ds in args.datasets:
        s = datasets[ds] = grade_dataset(os.path.join(args.in_dir, f"{ds}.jsonl"), os.path.join(args.out_dir, f"{ds}.jsonl"))
        print(
            f"[grade] {ds:<14} {s['final_pct']:6.2f}%  n={s['n']} rule={s['rule_correct']} "
            f"verifier={s['verifier_correct']} no_boxed={s['no_boxed']} no_verdict={s['no_verdict']}",
            flush=True,
        )
    with open(args.summary, "w") as fh:
        json.dump({"model": args.model, "grader": GRADER, "datasets": datasets}, fh, indent=2)


if __name__ == "__main__":
    main()
