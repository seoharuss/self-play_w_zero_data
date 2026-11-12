# Licensed under the Apache License, Version 2.0
"""
R-Diverse's memory bank: for every finished iteration, the questions that became solver
training data, with their pseudo-labels, SAM codes and embeddings.

One file per iteration, <memory_dir>/iter<N>.npz, written in one rename. A stage that is
run again rewrites its own file, where the supplementary code appends to a single file
and would then hold the questions twice. Rows are not deduplicated, as there: a question
generated twice counts twice in the mean similarity.

Iteration t reads the files of iterations 1..t-1, all of which must exist: the challenger
reward takes their embeddings (reward/challenger_reward.py) and the solver data takes
replay rows from them (question_filter/upload_to_parquet.py).

Run as a script after the filter, this writes iteration t's file:

    python memory_bank.py --in_dir <filtered> --save_name <exp> --min_score 0.25 --max_score 0.75 \\
        --iteration <t> --memory_dir <dir> --gpus "0 1 2 3" --log_dir <logs>
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
from typing import List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sam import EMBED_DIM, IDENTITY, run_sam  # noqa: E402


def band_rows(in_dir: str, save_name: str, min_score: float, max_score: float) -> List[dict]:
    """The filter's questions whose majority share is in the band: the solver's new data."""
    rows: List[dict] = []
    for path in sorted(glob.glob(os.path.join(in_dir, f"{save_name}_*_results.json"))):
        with open(path) as fh:
            rows.extend(json.load(fh))
    kept = [r for r in rows if min_score <= r["score"] <= max_score and r.get("answer", "") not in ("", "None", None)]
    print(f"[band] total={len(rows)} kept={len(kept)} [band {min_score}, {max_score}]")
    return kept


def _path(memory_dir: str, iteration: int) -> str:
    return os.path.join(memory_dir, f"iter{iteration}.npz")


def save(memory_dir: str, iteration: int, rows: List[dict], emb: np.ndarray) -> None:
    if not rows or len(rows) != len(emb):
        raise ValueError(f"memory bank of iteration {iteration}: {len(rows)} rows, {len(emb)} embeddings")
    os.makedirs(memory_dir, exist_ok=True)
    path = _path(memory_dir, iteration)
    tmp = path + ".tmp.npz"
    np.savez(tmp, emb=emb.astype(np.float32), rows=json.dumps(rows), identity=json.dumps(IDENTITY))
    os.replace(tmp, path)


def load(memory_dir: str, before: int) -> Tuple[List[dict], np.ndarray]:
    """Rows and embeddings of iterations 1..before-1, in order; empty for iteration 1."""
    rows: List[dict] = []
    embs = [np.zeros((0, EMBED_DIM), dtype=np.float32)]
    for iteration in range(1, before):
        path = _path(memory_dir, iteration)
        if not os.path.exists(path):
            raise FileNotFoundError(f"iteration {before} needs the memory bank of iteration {iteration}: {path}")
        with np.load(path) as data:
            if json.loads(str(data["identity"])) != IDENTITY:
                raise ValueError(f"{path} was made with other SAM settings: {data['identity']}")
            rows.extend(json.loads(str(data["rows"])))
            embs.append(data["emb"])
    return rows, np.concatenate(embs)


def replay_rows(memory_dir: str, iteration: int, n_current: int, ratio: float) -> List[dict]:
    """Earlier iterations' rows that make up `ratio` of the mixed solver data: a uniform
    sample, seeded by the iteration. They keep the pseudo-labels they were stored with."""
    if iteration == 1:  # no memory yet, which the shortage rule below would take for a short one
        return []
    rows, _ = load(memory_dir, iteration)
    wanted = math.floor(n_current * ratio / (1.0 - ratio))
    count = min(wanted, len(rows))  # a short memory gives what it has, as in the supplementary code
    print(
        f"[replay] {'WARNING: short memory, ' if count < wanted else ''}{count} of {len(rows)} memory rows "
        f"for {n_current} new rows: replay share {count / max(1, count + n_current):.3f}, target {ratio}"
    )
    return random.Random(iteration).sample(rows, count)


def main(args: argparse.Namespace) -> None:
    rows = band_rows(args.in_dir, args.save_name, args.min_score, args.max_score)
    work_dir = os.path.join(args.log_dir, "_memory_tmp")  # the workers' hand-off files, out of the filter's directory
    os.makedirs(work_dir, exist_ok=True)
    codes, emb = run_sam([r["question"] for r in rows], args.gpus.split(), work_dir, args.log_dir)
    kept = [{"question": r["question"], "answer": r["answer"], "score": r["score"], "code": c} for r, c in zip(rows, codes) if c is not None]
    save(args.memory_dir, args.iteration, kept, emb)
    print(f"[memory] iteration {args.iteration}: {len(kept)} of {len(rows)} band rows have code -> {_path(args.memory_dir, args.iteration)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in_dir", required=True)
    p.add_argument("--save_name", required=True)
    p.add_argument("--min_score", type=float, required=True)
    p.add_argument("--max_score", type=float, required=True)
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--memory_dir", required=True)
    p.add_argument("--gpus", required=True)
    p.add_argument("--log_dir", required=True)
    main(p.parse_args())
