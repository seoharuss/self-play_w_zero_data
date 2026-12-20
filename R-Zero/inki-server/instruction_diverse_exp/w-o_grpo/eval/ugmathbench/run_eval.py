"""CPU preflight, immutable job snapshot, and the UGMathBench evaluation pipeline."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from common import (HERE, JUDGE_TIMEOUT_SECONDS, MAX_NEW_TOKENS, PRECISION, atomic_json,
                    check_inputs, digest, key, read_json, source_fingerprint,
                    summarize, variants, verify_assets)


def snapshot(destination):
    destination.mkdir(parents=True, exist_ok=False)
    for path in HERE.glob("*.py"):
        shutil.copy2(path, destination / path.name)
    for name in ("assets.lock.json", "sources.json", "requirements-grading.txt", "README.md"):
        shutil.copy2(HERE / name, destination / name)
    for name in ("upstream", "data", "runtime/grader_deps"):
        shutil.copytree(HERE / name, destination / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    print(f"Snapshot: {destination}", flush=True)


def read_responses(output, expected):
    mapping = {key(row): row for row in expected}
    rows = {}
    for path in sorted((output / "responses").glob("shard*/batch*.json")):
        for row in read_json(path):
            k = key(row)
            if k not in mapping or k in rows:
                raise ValueError(f"Unexpected or duplicate response: {k}")
            if any(row[field] != value for field, value in mapping[k].items()):
                raise ValueError(f"Response metadata differs from official data: {k}")
            if not isinstance(row.get("completion"), str) or digest(row["prompt"].encode()) != row["prompt_sha256"]:
                raise ValueError(f"Invalid saved response: {k}")
            rows[k] = row
    if set(rows) != set(mapping):
        raise ValueError(f"Incomplete generation: {len(rows)}/{len(mapping)}")
    return [rows[key(row)] for row in expected]


def generate(output):
    processes, logs = [], []
    previous_handler = signal.getsignal(signal.SIGTERM)

    def terminated(signum, frame):
        raise RuntimeError("Slurm terminated the evaluation; saved batches can be reused")

    signal.signal(signal.SIGTERM, terminated)
    try:
        for shard in range(2):
            log = (output / "logs" / f"generation_gpu{shard}.log").open("a")
            logs.append(log)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard))
            command = [sys.executable, "-u", str(HERE / "generate.py"),
                       "--output", str(output), "--shard", str(shard)]
            processes.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
        while any(p.poll() is None for p in processes):
            failed = [p.returncode for p in processes if p.poll() not in (None, 0)]
            if failed:
                raise RuntimeError(f"Generation failed ({failed}); see {output / 'logs'}")
            time.sleep(1)
        if any(p.returncode for p in processes):
            raise RuntimeError(f"Generation failed; see {output / 'logs'}")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for log in logs:
            log.close()
        signal.signal(signal.SIGTERM, previous_handler)


def write_csv(path, fieldnames, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def score_row(iteration, metric, subject=None):
    row = {"Model": f"Iter {iteration}"}
    if subject is not None:
        row["Subject"] = subject
    row.update(Problems=metric["problems"], Variants=metric["responses"])
    for name in ("AAcc_pct", "EAcc_pct", "Delta_pp", "RE_pct"):
        row[name] = "" if metric[name] is None else f"{metric[name]:.6f}"
    for v in (1, 2, 3):
        row[f"Acc_v{v}_pct"] = f"{metric['Acc_version_pct'][str(v)]:.6f}"
    return row


def collect_csv(root):
    with (root / ".results_csv.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        overall, subjects = [], []
        for i in range(11):
            path = root / f"iter{i}/summary.json"
            if path.exists():
                summary = read_json(path)
                overall.append(score_row(i, summary["overall"]))
                for subject, value in summary["subjects"].items():
                    subjects.append(score_row(i, value, subject))
        if overall:
            write_csv(root / "ugmathbench_results.csv", list(overall[0]), overall)
            write_csv(root / "ugmathbench_subject_results.csv", list(subjects[0]), subjects)


def run(args):
    started = time.monotonic()
    lock = verify_assets()
    items = variants(lock)
    inputs = check_inputs(args.run, args.iteration, items)
    manifest = {"benchmark": "UGMathBench", "protocol": "paper_greedy_rule_v1",
                "iteration": args.iteration, "training_run": str(args.run),
                "assets_lock_sha256": digest((HERE / "assets.lock.json").read_bytes()),
                "source_sha256": source_fingerprint(), "inputs": inputs,
                "temperature": 0, "top_p": 1, "n": 1, "max_new_tokens": MAX_NEW_TOKENS,
                "judge": "official_eval_rule.eval_for_single_item",
                "precision": PRECISION, "judge_timeout_seconds": JUDGE_TIMEOUT_SECONDS,
                "expression_probe_seed_per_item": 123, "shards": 2,
                "expected_responses": len(items)}
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "manifest.json"
    if target.exists() and read_json(target) != manifest:
        raise ValueError("Existing results have a different model, source, environment, or settings. Use a new output directory.")
    atomic_json(target, manifest)
    (args.output / "logs").mkdir(exist_ok=True)
    print(f"Iteration {args.iteration}, {lock['problems']:,} problems / {len(items):,} variants", flush=True)
    print(f"Model: {inputs['model']['path']}", flush=True)
    print(f"Greedy, max_new_tokens={MAX_NEW_TOKENS}, context={inputs['max_model_len']}", flush=True)
    generate(args.output)
    responses = read_responses(args.output, items)
    from grade import grade_all
    graded = grade_all(responses, args.output, args.workers)
    summary = summarize(graded)
    if summary["overall"]["problems"] != lock["problems"] or len(summary["subjects"]) != 16:
        raise ValueError("Incomplete official benchmark")
    summary.update(benchmark="UGMathBench", protocol=manifest["protocol"],
                   model=inputs["model"]["path"], iteration=args.iteration,
                   dataset_revision=lock["dataset_revision"], code_revision=lock["code_revision"],
                   public_release_problems=lock["problems"], paper_problems=lock["paper_problems"],
                   count_note=lock["count_note"], metadata=manifest,
                   grading_status=dict(Counter(row["grading_status"] for row in graded)),
                   generation_finish_reason=dict(Counter(row["finish_reason"] for row in responses)),
                   generated_tokens=sum(row["generated_tokens"] for row in responses),
                   invocation_wall_seconds=time.monotonic() - started,
                   completed_utc=datetime.now(timezone.utc).isoformat())
    atomic_json(args.output / "summary.json", summary)
    collect_csv(args.output.parent)
    print(json.dumps(summary["overall"], indent=2), flush=True)
    print(f"Verified complete: {args.output / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("snapshot")
    p.add_argument("--destination", type=Path, required=True)
    p = sub.add_parser("check")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--iterations", type=int, nargs="+", default=list(range(5)))
    p = sub.add_parser("run")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--iteration", type=int, required=True, choices=range(11))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12, choices=range(1, 17))
    args = parser.parse_args()
    if args.command == "snapshot":
        snapshot(args.destination)
    elif args.command == "check":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        lock = verify_assets()
        items = variants(lock)
        for iteration in args.iterations:
            result = check_inputs(args.run, iteration, items)
            print(json.dumps({"iteration": iteration, "problems": lock["problems"],
                              "responses": len(items), **result}, ensure_ascii=False), flush=True)
    else:
        run(args)


if __name__ == "__main__":
    main()
