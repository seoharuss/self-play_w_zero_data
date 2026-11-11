#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Concatenate per-shard evaluator outputs, apply the delta-band filter, mix in Terra
replay rows, and write a verl-format parquet for solver training.

Row schema matches the math500-style verl eval parquets: data_source / prompt
(chat messages) / ability / reward_model {ground_truth} / extra_info. Self-play rows
get the ordinary math prompt; replay rows keep the validity-aware prompt, and
extra_info.source tells reward/solver_reward.py which reward applies.
"""

import argparse
import glob
import json
import math
import os
import random
import sys
from typing import Dict, List

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reward.prompts import solver_chat  # noqa: E402
from reward.solver_reward import SELF_PLAY, TERRA  # noqa: E402
from reward.validity import INVALID_TARGET, validity_chat  # noqa: E402

TERRA_REPO = "jinyuan222/R-Quest-Validity-RL"
TERRA_REVISION = "c3b930792b51d60a208a6db7d4e60051ae5b24aa"


def load_terra_train() -> List[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(TERRA_REPO, "train.jsonl", repo_type="dataset", revision=TERRA_REVISION)
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def check_terra_row(row: dict) -> None:
    if row.get("split") != "train":
        raise ValueError(f"Terra row {row.get('id')} is not from the train split")
    if not row.get("question") or not row.get("validity_rl_target"):
        raise ValueError(f"Terra row {row.get('id')} is missing question or target")
    validity = row.get("terra_validity")
    if validity == "INVALID":
        ok = row["validity_rl_target"] == INVALID_TARGET
    elif validity == "VALID":
        ok = row.get("answer_verified") is True and row["validity_rl_target"] == row.get("canonical_final_answer")
    else:
        ok = False
    if not ok:
        raise ValueError(f"Terra row {row.get('id')} has an inconsistent target")


def replay_count(n_self_play: int, ratio: float) -> int:
    """Terra rows that make up `ratio` of the mixed dataset."""
    if not 0.0 < ratio < 1.0:
        raise ValueError("replay ratio must be in (0, 1)")
    return math.floor(n_self_play * ratio / (1.0 - ratio))


def _row(data_source, prompt, target, question, p_hat, save_name, source) -> Dict:
    return {
        "data_source": data_source,
        "prompt": prompt,
        "ability": "math",
        "reward_model": {"ground_truth": target},
        "extra_info": {
            "index": 0,  # set once the rows are shuffled
            # The verifier needs the question to grade a response.
            "question": question,
            "p_hat": p_hat,
            "save_name": save_name,
            "source": source,
        },
    }


def build_mixed_rows(
    rows: List[dict], terra_rows: List[dict], min_score: float, max_score: float, ratio: float, seed: int, data_source: str, save_name: str
) -> List[Dict]:
    filtered = [
        r
        for r in rows
        if min_score <= r["score"] <= max_score and r.get("answer", "") not in ("", "None", None)
    ]
    print(f"[upload] total={len(rows)} kept={len(filtered)} [band {min_score}, {max_score}]")
    if not filtered:
        raise ValueError("the validity gate and the band left no self-play rows")
    for row in terra_rows:
        check_terra_row(row)
    count = replay_count(len(filtered), ratio)
    if count == 0 or count > len(terra_rows):
        raise ValueError(f"{len(filtered)} self-play rows need {count} replay rows; {len(terra_rows)} are available")

    rng = random.Random(seed)
    selected = rng.sample(terra_rows, count)
    mixed = [
        _row(data_source, solver_chat(r["question"]), r["answer"], r["question"], float(r["score"]), save_name, SELF_PLAY)
        for r in filtered
    ] + [
        _row(data_source, validity_chat(r["question"]), r["validity_rl_target"], r["question"], None, save_name, TERRA)
        for r in selected
    ]
    rng.shuffle(mixed)
    for i, row in enumerate(mixed):
        row["extra_info"]["index"] = i
    print(f"[upload] mixed={len(mixed)} self_play={len(filtered)} terra={count} ({count / len(mixed):.3f}) seed={seed}")
    return mixed


def main(args: argparse.Namespace) -> None:
    rows: List[dict] = []
    for f in sorted(glob.glob(os.path.join(args.in_dir, f"{args.save_name}_*_results.json"))):
        with open(f) as fh:
            rows.extend(json.load(fh))
    mixed = build_mixed_rows(
        rows, load_terra_train(), args.min_score, args.max_score, args.replay_ratio, args.replay_seed, args.data_source, args.save_name
    )
    df = pd.DataFrame(mixed)
    os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
    df.to_parquet(args.out_path, index=False)
    print(f"[upload] wrote {len(df)} rows -> {args.out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in_dir", type=str, required=True)
    p.add_argument("--save_name", type=str, required=True)
    p.add_argument("--out_path", type=str, required=True)
    p.add_argument("--min_score", type=float, default=0.25)
    p.add_argument("--max_score", type=float, default=0.75)
    p.add_argument("--replay_ratio", type=float, default=0.1)
    p.add_argument("--replay_seed", type=int, required=True)
    p.add_argument("--data_source", type=str, default="rquest_self_play")
    main(p.parse_args())
