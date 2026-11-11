#!/usr/bin/env python
"""Feed the same challenger rollouts to the official R-Zero reward code and to this repo's.

Compares, on real rollout text:
  * the format check / parsing (official: regex + mathruler box; here: parse_challenger_output)
  * the BLEU cluster share (official: cluster_share_per_problem; here: cluster_share)
  * the final reward, given the same p_hat (official code, paper formula, this repo)

Usage:
    python compare_official_rzero.py --rollouts <dir of verl rollout jsonl> \
        --mathruler <dir holding the `mathruler` package> [--recipe R-Zero]

The two official functions below are copied from
https://github.com/Chengsong-Huang/R-Zero examples/reward_function/caller_penalty.py
(Apache-2.0), unchanged apart from removed prints, so nothing is imported from a checkout.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter

import numpy as np
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from sklearn.cluster import AgglomerativeClustering


# ----------------------------- official code (verbatim logic) -----------------------------
def official_bleu_distance_matrix(sentences):
    n = len(sentences)
    dist = np.zeros((n, n))
    smoother = SmoothingFunction().method1
    for i in range(n):
        for j in range(i, n):
            if i == j:
                score = 1.0
            else:
                ref = [sentences[j].split()]
                hyp = sentences[i].split()
                score = sentence_bleu(ref, hyp, smoothing_function=smoother)
            dist[i, j] = dist[j, i] = 1 - score
    return dist


def official_cluster_share_per_problem(problems, distance_threshold: float = 0.5, linkage: str = "average"):
    if not problems:
        return []
    dist_mat = official_bleu_distance_matrix(problems)
    clustering = AgglomerativeClustering(
        n_clusters=None, distance_threshold=distance_threshold, metric="precomputed", linkage=linkage
    )
    labels = clustering.fit_predict(dist_mat)
    total = len(problems)
    cluster_size = Counter(labels)
    cluster_ratio = {lab: sz / total for lab, sz in cluster_size.items()}
    return [cluster_ratio[lab] for lab in labels]


def official_parse(predict: str, extract_boxed_content):
    """caller_penalty.compute_score's parsing: (question, answer), "" on failure."""
    questions = re.findall(r"<question>(.*?)</question>", predict, re.DOTALL)
    answers = extract_boxed_content(predict)
    if questions and answers:
        try:
            # The official code indexes the answer STRING, keeping its last character.
            return questions[-1].strip(), answers[-1].strip()
        except Exception:
            return "", ""
    return "", ""


def official_score(p_hat, has_question: bool, penalty: float) -> float:
    return (min(p_hat, 1 - p_hat) if has_question else -1) - penalty


def paper_score(p_hat, has_question: bool, penalty: float) -> float:
    return max(0.0, 1 - 2 * abs(p_hat - 0.5) - penalty) if has_question else 0.0


# ----------------------------------------- main -----------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True, help="trainer.rollout_data_dir of a challenger stage")
    ap.add_argument("--mathruler", required=True)
    ap.add_argument("--recipe", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "R-Zero"))
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    sys.path.insert(0, args.mathruler)
    sys.path.insert(0, os.path.join(args.recipe, "reward"))
    os.environ.setdefault("RZERO_CHUNK_EXPECT", "0")
    from mathruler.grader import extract_boxed_content as official_box  # noqa: E402

    import answer_equiv  # noqa: E402
    import challenger_reward  # noqa: E402

    report = {"steps": []}
    for path in sorted(glob.glob(os.path.join(args.rollouts, "*.jsonl"))):
        rows = [json.loads(line) for line in open(path)]
        outputs = [r["output"] for r in rows]

        ours = [answer_equiv.parse_challenger_output(o) for o in outputs]
        off = [official_parse(o, official_box) for o in outputs]
        ours_ok = [p is not None for p in ours]
        off_ok = [bool(q) for q, _ in off]
        same_question = sum(1 for o, (q, _) in zip(ours, off) if o is not None and o[0] == q)

        # Box extraction on every rollout: this repo's replacement vs mathruler.
        box_mismatch = sum(1 for o in outputs if answer_equiv.extract_boxed_content(o) != official_box(o))

        # Cluster share on the SAME question list (this repo's parse), official vs here.
        questions = [p[0] if p else "" for p in ours]
        share_off = official_cluster_share_per_problem(questions)
        share_here = challenger_reward.cluster_share(questions)
        max_share_diff = max((abs(a - b) for a, b in zip(share_off, share_here)), default=0.0)

        # Rewards from the logged p_hat: the logged score must equal the README formula.
        logged = [float(r["score"]) for r in rows]
        p_hat = [float(r.get("p_hat", 0.0)) for r in rows]
        r_rep = [float(r.get("r_rep", 0.0)) for r in rows]
        readme = [
            max(0.0, 1 - 2 * abs(p - 0.5) - rr) if ok else -1.0 - rr for p, rr, ok in zip(p_hat, r_rep, ours_ok)
        ]
        official = [official_score(p, ok, rr) for p, rr, ok in zip(p_hat, share_off, ours_ok)]
        paper = [paper_score(p, ok, rr) for p, rr, ok in zip(p_hat, share_off, ours_ok)]

        def corr(a, b):
            return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")

        report["steps"].append(
            {
                "file": os.path.basename(path),
                "n": len(rows),
                "format_ok_here": sum(ours_ok),
                "format_ok_official": sum(off_ok),
                "official_ok_but_rejected_here": sum(1 for a, b in zip(ours_ok, off_ok) if b and not a),
                "ok_here_but_rejected_official": sum(1 for a, b in zip(ours_ok, off_ok) if a and not b),
                "same_question_when_both_ok": same_question,
                "last_box_extraction_mismatches": box_mismatch,
                "r_rep_logged_vs_recomputed_max_diff": max((abs(a - b) for a, b in zip(r_rep, share_here)), default=0.0),
                "cluster_share_official_vs_here_max_diff": max_share_diff,
                "logged_score_vs_readme_formula_max_diff": max((abs(a - b) for a, b in zip(logged, readme)), default=0.0),
                "mean_reward_here": float(np.mean(logged)),
                "mean_reward_official_code": float(np.mean(official)),
                "mean_reward_paper": float(np.mean(paper)),
                "corr_here_vs_official_code": corr(logged, official),
                "corr_here_vs_paper": corr(logged, paper),
            }
        )
    print(json.dumps(report, indent=2))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
