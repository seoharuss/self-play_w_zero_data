#!/usr/bin/env python
"""How the challenger's own \\boxed{} answer relates to the solver's answers, on questions this
repo already generated and filtered. Vocabulary Dropout (arXiv 2604.03472) trains the solver
against the challenger's answer where R-Zero uses the solver's majority answer, so this
measures how often the two labels agree.

    python measure_challenger_label.py --out <json> <iteration dir> [<iteration dir> ...]

<iteration dir> holds generated/ ({question, answer, score}: the challenger's answer) and
filtered/ (*_results.json: majority answer, its share, the solver's boxed answers). Rows are
joined on the question text inside a shard. Without --verifier_urls the answers are compared
with math_verify on the CPU, which is stricter than the pipeline's CoSineVerifier, so "equal"
is a lower bound; with it (servers from R-Zero/verifier_service/start.sh) the comparison is the
solver reward's own.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "R-Zero", "evaluate"))
from grade_responses import rule_grades, verify_batch  # noqa: E402

BAND = (0.25, 0.75)


def load(iter_dir: str) -> list[dict]:
    rows = []
    for gen_path in sorted(glob.glob(os.path.join(iter_dir, "generated", "*.json"))):
        res_path = os.path.join(iter_dir, "filtered", os.path.basename(gen_path).replace(".json", "_results.json"))
        if not os.path.exists(res_path):
            continue
        with open(gen_path) as fh:
            gen = [r for r in json.load(fh) if r["score"] == 0]
        # A question generated twice with two answers has no single challenger answer.
        answers: dict[str, set] = {}
        for r in gen:
            answers.setdefault(r["question"], set()).add(r["answer"])
        with open(res_path) as fh:
            for r in json.load(fh):
                a = answers.get(r["question"], set())
                if len(a) == 1:
                    rows.append({**r, "challenger_answer": next(iter(a))})
    return rows


def main(args: argparse.Namespace) -> None:
    per_dir = {d: load(d) for d in args.iter_dirs}
    rows = [r for d in args.iter_dirs for r in per_dir[d]]
    # The rows upload_to_parquet.py keeps: in the band, and with a majority answer that parsed.
    # A majority of unparseable answers is the string "None" and never becomes solver data.
    band = [r for r in rows if BAND[0] <= r["score"] <= BAND[1] and r["answer"] not in ("", "None")]

    # One comparison per (row, distinct solver answer), against the row's challenger answer.
    pairs = [(i, s) for i, r in enumerate(band) for s in sorted(set(r["results"]) | {r["answer"]})]
    if args.verifier_urls:
        # The solver reward's own comparison: (question, solver answer, label).
        triples = [(band[i]["question"], s, band[i]["challenger_answer"]) for i, s in pairs]
        grades = verify_batch(triples, args.verifier_urls.split(","), tag="challenger_label")
    else:
        grades = rule_grades([(s, band[i]["challenger_answer"]) for i, s in pairs])
    equal: list[set] = [set() for _ in band]
    for (i, s), ok in zip(pairs, grades):
        if ok:
            equal[i].add(s)

    n = len(band)
    is_majority = sum(r["answer"] in eq for r, eq in zip(band, equal))
    matches = [sum(s in eq for s in r["results"]) for r, eq in zip(band, equal)]
    out = {
        "filtered_rows_per_dir": {d: len(per_dir[d]) for d in args.iter_dirs},
        "comparison": "CoSineVerifier, as the solver reward" if args.verifier_urls else "math_verify (lower bound on equality)",
        "compared_pairs": len(pairs),
        "filtered_rows": len(rows),
        "rows_in_band": sum(BAND[0] <= r["score"] <= BAND[1] for r in rows),
        "rows_kept_for_solver": n,
        "band": list(BAND),
        "challenger_answer_is_majority_answer": round(is_majority / n, 4),
        "challenger_answer_matches_some_solver_answer": round(sum(m > 0 for m in matches) / n, 4),
        "challenger_answer_matches_only_minority_answers": round(
            sum(m > 0 and r["answer"] not in eq for m, r, eq in zip(matches, band, equal)) / n, 4
        ),
        "challenger_answer_matches_no_solver_answer": round(sum(m == 0 for m in matches) / n, 4),
        # Among the solver's boxed answers of a question, the share equal to the challenger's.
        "mean_share_of_solver_answers_equal_to_challenger": round(
            sum(m / max(1, len(r["results"])) for m, r in zip(matches, band)) / n, 4
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("iter_dirs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--verifier_urls", default="", help="comma-separated CoSineVerifier servers; math_verify if empty")
    main(p.parse_args())
