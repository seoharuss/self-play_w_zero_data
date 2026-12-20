#!/usr/bin/env python3
"""Report format, semantic validity, label correctness, abstention and unique yield."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import math
from pathlib import Path
import random

from common import (atomic_text, checked_rows, file_hash, read_json, write_json,
                    write_jsonl)


def rate(count, total):
    if not total:
        return {"count": count, "denominator": 0, "rate": None, "wilson95": None}
    p, z = count / total, 1.959963984540054
    scale = 1 + z * z / total
    center = (p + z * z / (2 * total)) / scale
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / scale
    return {"count": count, "denominator": total, "rate": p,
            "wilson95": [max(0, center - radius), min(1, center + radius)]}


def label(review, stage):
    result = ((review or {}).get(stage) or {}).get("judgment") or {}
    return result.get("verdict")


def consensus(labels, positive, negative):
    # Missing responses and disagreements do not become either class.
    if len(labels) >= 2 and all(x == positive for x in labels):
        return positive
    if len(labels) >= 2 and all(x == negative for x in labels):
        return negative
    return "UNCERTAIN"


def outcomes(rows, reviews):
    results = []
    for q in rows:
        qs = [review.get(q["id"]) for review in reviews]
        validity = consensus([label(r, "validity") for r in qs], "VALID", "INVALID")
        answer = consensus([label(r, "answer") for r in qs], "CORRECT", "INCORRECT")
        results.append({"id": q["id"], "semantic": validity, "answer": answer,
                        "usable": q["raw_format_ok"] and validity == "VALID" and answer == "CORRECT"})
    return results


def summarize(rows, reviews=()):
    n = len(rows)
    extracted = [q for q in rows if q["question_hash"] is not None]
    hashes = {q["question_hash"] for q in extracted}
    out = {
        "generated": n,
        "raw_rzero_format": rate(sum(q["raw_format_ok"] for q in rows), n),
        "final_format_diagnostic": rate(sum(q["final_format_ok"] for q in rows), n),
        "question_extractable": rate(len(extracted), n),
        "length_capped": rate(sum(q["truncated"] for q in rows), n),
        "unfinished_thinking": rate(sum(q["reasoning_envelope"] == "unfinished" for q in rows), n),
        "exact_duplicate_excess": rate(len(extracted) - len(hashes), len(extracted)),
        "semantic_reviewers": len(reviews),
        "semantic_consensus": None,
        "per_reviewer": [],
        "notes": ["LLM judgments are estimates; validate on blinded human labels.",
                  "Wilson intervals describe sampling uncertainty, not judge error or correlated duplicates.",
                  "Final-format is a diagnostic; the original R-Zero metric always uses the entire raw response.",
                  "Deduplication normalizes whitespace only; it does not establish mathematical novelty."],
    }
    for review in reviews:
        labels = Counter(label(review.get(q["id"]), "validity") for q in rows)
        out["per_reviewer"].append({
            "valid_all_attempts": rate(labels["VALID"], n),
            "invalid_all_attempts": rate(labels["INVALID"], n),
            "uncertain_or_unreviewed": rate(n - labels["VALID"] - labels["INVALID"], n),
            "parsed_judgment": rate(sum(v for k, v in labels.items() if k is not None), n),
        })
    if len(reviews) >= 2:
        result = outcomes(rows, reviews)
        counts = Counter(r["semantic"] for r in result)
        valid = [r for r in result if r["semantic"] == "VALID"]
        eligible = [r for q, r in zip(rows, result) if r["semantic"] == "VALID" and q["challenger_answer"] is not None]
        usable_hashes = {q["question_hash"] for q, r in zip(rows, result) if r["usable"]}
        joint = sum(r["usable"] for r in result)
        out["semantic_consensus"] = {
            "valid_all_attempts": rate(counts["VALID"], n),
            "invalid_all_attempts": rate(counts["INVALID"], n),
            "uncertain_all_attempts": rate(counts["UNCERTAIN"], n),
            "decisive_coverage": rate(counts["VALID"] + counts["INVALID"], n),
            "valid_given_extractable": rate(counts["VALID"], len(extracted)),
            "answer_correct_given_valid_with_label": rate(sum(r["answer"] == "CORRECT" for r in eligible), len(eligible)),
            "answer_incorrect_given_valid_with_label": rate(sum(r["answer"] == "INCORRECT" for r in eligible), len(eligible)),
            "answer_unknown_given_valid_with_label": rate(sum(r["answer"] == "UNCERTAIN" for r in eligible), len(eligible)),
            "valid_question_missing_label": rate(len(valid) - len(eligible), len(valid)),
            "raw_format_and_valid_and_correct": rate(joint, n),
            "unique_usable_yield": rate(len(usable_hashes), n),
            "disagreement": rate(sum(len({label(r.get(q["id"]), "validity") for r in reviews}
                                         & {"VALID", "INVALID"}) == 2 for q in rows), n),
        }
    groups = sorted({q["seed_group"] for q in rows})
    if len(groups) > 1:
        out["by_seed"] = {str(s): summarize([q for q in rows if q["seed_group"] == s], reviews) for s in groups}
    return out


def write_review_csv(path, rows, count=200):
    """Uniform sample, randomized order, no author or proposed answer shown."""
    sample = random.Random(20261123).sample(rows, min(count, len(rows)))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=["id", "question", "validity", "evidence"])
    writer.writeheader()
    for q in sample:
        writer.writerow({"id": q["id"], "question": q["question"] or ""})
    atomic_text(path, stream.getvalue())


def human_calibration(rows, reviews, path):
    truth = {}
    known = {q["id"]: q for q in rows}
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if not row["validity"].strip():
                continue
            if row["id"] not in known or row["id"] in truth:
                raise ValueError("Unknown or duplicate human-review ID")
            if row["question"] != (known[row["id"]]["question"] or ""):
                raise ValueError("Human-review question changed or belongs to another run")
            if row["validity"] not in {"VALID", "INVALID", "UNCERTAIN"}:
                raise ValueError("Human validity must be VALID, INVALID, UNCERTAIN, or blank")
            truth[row["id"]] = row["validity"]
    pred = {r["id"]: r["semantic"] for r in outcomes(rows, reviews)}
    table = Counter((gold, pred[key]) for key, gold in truth.items())
    decisive_gold = sum(gold in {"VALID", "INVALID"} for gold in truth.values())
    decisive_both = sum(gold in {"VALID", "INVALID"} and pred[key] in {"VALID", "INVALID"}
                        for key, gold in truth.items())
    tp, fp = table["INVALID", "INVALID"], table["VALID", "INVALID"]
    return {
        "human_labeled": len(truth),
        "human_valid": rate(sum(v == "VALID" for v in truth.values()), len(truth)),
        "human_invalid": rate(sum(v == "INVALID" for v in truth.values()), len(truth)),
        "human_uncertain": rate(sum(v == "UNCERTAIN" for v in truth.values()), len(truth)),
        "consensus_coverage_on_decisive_human": rate(decisive_both, decisive_gold),
        "invalid_precision": rate(tp, tp + fp),
        # An abstention on a human-invalid example is not a detected invalid example.
        "invalid_recall_including_abstentions": rate(tp, sum(v == "INVALID" for v in truth.values())),
        "confusion": {f"human_{g}/auto_{a}": count for (g, a), count in table.items()},
        "note": "Extrapolate human rates only for the preselected uniform sample, not hand-picked failures.",
    }


def load_reviews(rows, questions_path, directories):
    reviews, identities, protocols = [], [], []
    seen_names = set()
    ids = {q["id"] for q in rows}
    for directory in directories:
        directory = Path(directory)
        manifest = read_json(directory / "manifest.json")
        if manifest["questions_sha256"] != file_hash(questions_path):
            raise ValueError(f"Review belongs to different questions: {directory}")
        identity = (manifest["model"]["repo"], manifest["model"]["revision"], manifest["seed"])
        if identity in identities or manifest["reviewer"] in seen_names:
            raise ValueError("Duplicate reviewer identity/name; repeated files are not independent votes")
        identities.append(identity)
        protocols.append({k: manifest[k] for k in ("model", "sampling", "engine", "sources", "packages", "reviewer", "seed")})
        seen_names.add(manifest["reviewer"])
        records = checked_rows(directory / "judgments.jsonl")
        done = read_json(directory / "complete.json")
        if done != {"count": len(records), "judgments_sha256": file_hash(directory / "judgments.jsonl")}:
            raise ValueError(f"Incomplete or modified review: {directory}")
        review = {r["id"]: r for r in records}
        if set(review) != ids or any(review[q["id"]]["question_hash"] != q["question_hash"] for q in rows):
            raise ValueError(f"Review IDs/question hashes mismatch: {directory}")
        reviews.append(review)
    return reviews, identities, protocols


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--questions", required=True)
    p.add_argument("--reviews", nargs="*", default=[])
    p.add_argument("--human-csv")
    p.add_argument("--out", required=True, help="New report directory")
    args = p.parse_args()
    rows = checked_rows(args.questions)
    reviews, identities, protocols = load_reviews(rows, args.questions, args.reviews)
    result = summarize(rows, reviews)
    result["questions_sha256"] = file_hash(args.questions)
    result["reviewer_identities"] = identities
    result["reviewer_protocols"] = protocols
    if identities and len({(r[0], r[1]) for r in identities}) < len(identities):
        result["notes"].append("Reviewers share weights; different seeds do not remove shared model bias.")
    if args.human_csv:
        result["human_calibration"] = human_calibration(rows, reviews, args.human_csv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "summary.json", result)
    write_jsonl(out / "per_question.jsonl", outcomes(rows, reviews))
    print(out / "summary.json")


if __name__ == "__main__":
    main()
