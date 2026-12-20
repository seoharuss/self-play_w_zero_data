#!/usr/bin/env python3
"""Compare completed runs under one generation protocol (optional reviewed reports)."""
import argparse
import csv
import io
from pathlib import Path

from common import atomic_text, checked_rows, file_hash, read_json, write_json
from metrics import summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", required=True, help="Per-model generation directories")
    p.add_argument("--reports", nargs="+", help="Optional metrics output directories, same order as --runs")
    p.add_argument("--out", required=True, help="New comparison directory")
    args = p.parse_args()
    if args.reports and len(args.runs) != len(args.reports):
        p.error("--reports and --runs must have equal length and matching order")
    protocol = None
    reports, table = [], []
    for i, directory in enumerate(args.runs):
        directory = Path(directory)
        manifest = read_json(directory / "manifest.json")
        this = {key: manifest[key] for key in ("sampling", "engine", "seeds", "samples_per_seed", "messages", "packages", "sources")}
        if protocol is not None and this != protocol:
            raise ValueError("Generation protocols/package versions differ; compare separately")
        protocol = this
        questions = directory / "questions.jsonl"
        rows = checked_rows(questions)
        if read_json(directory / "complete.json") != {"count": len(rows), "questions_sha256": file_hash(questions)}:
            raise ValueError(f"Generation is incomplete or modified: {directory}")
        if args.reports:
            report = read_json(Path(args.reports[i]) / "summary.json")
            if report.get("questions_sha256") != file_hash(questions):
                raise ValueError("Report/question provenance mismatch")
        else:
            report = summarize(rows)
        reports.append(report)
        semantic = report["semantic_consensus"] or {}
        table.append({"model": manifest["model"]["repo"], "N": len(rows),
                      "raw_format_rate": report["raw_rzero_format"]["rate"],
                      "length_capped_rate": report["length_capped"]["rate"],
                      "exact_duplicate_excess_rate": report["exact_duplicate_excess"]["rate"],
                      **{k: semantic.get(k, {}).get("rate") for k in (
                          "valid_all_attempts", "invalid_all_attempts", "uncertain_all_attempts",
                          "answer_correct_given_valid_with_label", "raw_format_and_valid_and_correct",
                          "unique_usable_yield")}})
    if args.reports and any(r.get("reviewer_protocols") != reports[0].get("reviewer_protocols") for r in reports):
        raise ValueError("Use the same fixed reviewer models/revisions/seeds/protocol for every Challenger")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
    atomic_text(out / "comparison.csv", stream.getvalue())
    write_json(out / "comparison.json", {"protocol": protocol, "table": table, "reports": reports})
    print(stream.getvalue())


if __name__ == "__main__":
    main()
