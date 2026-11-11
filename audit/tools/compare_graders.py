#!/usr/bin/env python
"""Compare benchmark graders on one set of responses.

Reads the per-record files of two evaluations of the SAME responses:
  --old  <out_dir>/recheck  from the earlier pipeline (CoSineVerifier, then the 27B judge)
  --new  <out_dir>/grades   from the current one (math_verify, then CoSineVerifier)
and reports, per benchmark, each pipeline's score and how the stages agree. --new may be
omitted: the rule-based stage is then computed here, on CPU, which is enough to see what
it accepts.

Also reports what math_verify would accept if it were given the whole response, as verl
does, instead of the last \\boxed{} only, and how long the responses are in tokens.

Run in the training venv:  python audit/tools/compare_graders.py --old ... [--new ...] --out result.json
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from transformers import AutoTokenizer
from verl.utils.reward_score import math_verify

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "R-Zero", "reward"))
from solver_reward import boxed_answer  # noqa: E402

DATASETS = ["math500", "minervamath", "olympiadbench", "gsm8k", "amc23", "aime24", "aime25"]


def rule(pairs):
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(lambda p: math_verify.compute_score(p[0], p[1]) > 0.5, pairs))


def load(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old", required=True)
    p.add_argument("--new")
    p.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Base")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    result = {}
    for ds in DATASETS:
        old = load(os.path.join(args.old, f"{ds}_rechecked.jsonl"))
        n = len(old)
        gts = [str(r["ground_truth"]) for r in old]
        preds = [boxed_answer(r["raw"]) for r in old]
        cosine_first = [r["base_score"] > 0.5 for r in old]
        old_final = [r["final_score"] > 0.5 for r in old]
        rule_box = [bool(pred) and ok for pred, ok in zip(preds, rule([("\\boxed{" + pred + "}", gt) for pred, gt in zip(preds, gts)]))]
        rule_full = rule([(r["raw"], gt) for r, gt in zip(old, gts)])
        lengths = [len(ids) for ids in tok([r["raw"] for r in old], add_special_tokens=False)["input_ids"]]
        row = {
            "n": n,
            "old_cosine_first_pct": 100 * sum(cosine_first) / n,
            "old_final_pct": 100 * sum(old_final) / n,
            "old_judge_upgrades": sum(f and not c for f, c in zip(old_final, cosine_first)),
            "rule_on_last_box_pct": 100 * sum(rule_box) / n,
            # The union is the least the new pipeline can score: CoSineVerifier, as the second
            # stage, sees the same (question, answer, ground truth) it graded as the first.
            "rule_or_cosine_pct": 100 * sum(a or b for a, b in zip(rule_box, cosine_first)) / n,
            "rule_accepts_cosine_rejects": sum(a and not b for a, b in zip(rule_box, cosine_first)),
            "cosine_accepts_rule_rejects": sum(b and not a for a, b in zip(rule_box, cosine_first)),
            "rule_accepts_old_pipeline_rejects": sum(a and not b for a, b in zip(rule_box, old_final)),
            "rule_on_whole_response_pct": 100 * sum(rule_full) / n,
            "whole_accepts_box_rejects": sum(a and not b for a, b in zip(rule_full, rule_box)),
            "whole_accepts_without_any_box": sum(a and not pred for a, pred in zip(rule_full, preds)),
            "box_accepts_whole_rejects": sum(b and not a for a, b in zip(rule_full, rule_box)),
            "no_boxed": sum(not pred for pred in preds),
            "response_tokens_max": max(lengths),
            "responses_over_2048_tokens": sum(length > 2048 for length in lengths),
            "responses_at_4096_tokens": sum(length >= 4096 for length in lengths),
        }
        if args.new:
            new = load(os.path.join(args.new, f"{ds}.jsonl"))
            assert [r["raw"] for r in new] == [r["raw"] for r in old], f"{ds}: the two evaluations graded different responses"
            new_final = [r["final_score"] > 0.5 for r in new]
            row.update(
                new_final_pct=100 * sum(new_final) / n,
                new_rule_correct=sum(r["grade"] == "rule" for r in new),
                new_verifier_correct=sum(r["grade"] == "verifier" for r in new),
                new_accepts_old_rejects=sum(a and not b for a, b in zip(new_final, old_final)),
                old_accepts_new_rejects=sum(b and not a for a, b in zip(new_final, old_final)),
            )
        result[ds] = row
        print(ds, json.dumps(row), flush=True)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)


if __name__ == "__main__":
    main()
