#!/usr/bin/env python
"""Recompute an R-Diverse run's challenger rewards from what it logged, without its code.

For every Challenger step of every iteration under <out_root>, the trainer's rollout dump
(score and its parts per rollout) is checked against a recomputation from the step's saved
embeddings (logs/sam_steps/step<k>.npz) and the memory-bank files of the earlier
iterations, using measure_sam.py's own clustering and penalty, and against the README's
reward table. Also checks each iteration's solver parquet against the filter's band and
the memory bank it was mixed from.

    python check_rdiverse_rewards.py --out_root <OUT_ROOT> --memory_dir <CKPT_ROOT>/rdiverse_memory_<tag>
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
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure_sam import map_penalty, sam_share  # noqa: E402  (also puts R-Zero/reward on the path)

from answer_equiv import parse_challenger_output  # noqa: E402  (the format check all baselines share)


def main(args) -> None:
    problems = []
    for iter_dir in sorted(glob.glob(os.path.join(args.out_root, "rdiverse_iter*_*")), key=lambda p: int(re.search(r"iter(\d+)", p).group(1))):
        t = int(re.search(r"iter(\d+)", iter_dir).group(1))
        earlier = [np.load(os.path.join(args.memory_dir, f"iter{i}.npz")) for i in range(1, t)]
        memory = np.concatenate([np.zeros((0, 1536), np.float32)] + [m["emb"] for m in earlier])
        steps = sorted(glob.glob(os.path.join(iter_dir, "logs/rollouts_challenger/*.jsonl")), key=lambda p: int(os.path.basename(p).split(".")[0]))
        for path in steps:
            k = int(os.path.basename(path).split(".")[0])
            rows = [json.loads(line) for line in open(path)]
            n = len(rows)
            saved = np.load(os.path.join(iter_dir, f"logs/sam_steps/step{k}.npz"))
            questions, emb = json.loads(str(saved["questions"])), saved["emb"]
            r_rep = sam_share(emb) * len(emb) / n  # measure_sam.py's share is among the coded
            p_map = map_penalty(emb, memory)["_pen"] if len(memory) else np.zeros(len(emb))
            expected = Counter((q, round(float(r), 5), round(float(p), 5)) for q, r, p in zip(questions, r_rep, p_map))
            logged = Counter()
            for r in rows:
                parsed = parse_challenger_output(r["output"])
                if (parsed is not None) != (r["format"] == 1.0):
                    problems.append(f"iter {t} step {k}: format flag disagrees with the format check")
                if r["format"] == 0.0:
                    want = -1 - 1 / n
                elif r["code_ok"] == 0.0:
                    want = -10.0
                else:
                    want = min(r["p_hat"], 1 - r["p_hat"]) - r["r_rep"] - r["p_map"]
                    logged[(parsed[0], round(r["r_rep"], 5), round(r["p_map"], 5))] += 1
                if abs(r["score"] - want) > 1e-6:
                    problems.append(f"iter {t} step {k}: score {r['score']} but the table gives {want}")
            if logged != expected:
                problems.append(f"iter {t} step {k}: {sum((logged - expected).values())} rollouts' penalties differ from the recomputation")
            fmt, coded = sum(r["format"] for r in rows), sum(r["code_ok"] for r in rows)
            print(f"iter {t} step {k}: rollouts {n}, format ok {fmt:.0f}, with code {coded:.0f}, memory {len(memory)}, mean r_rep {r_rep.mean() if len(emb) else 0:.4f}, mean p_map {p_map.mean() if len(emb) else 0:.4f}")

        # The solver's data: the filter's band, then replay rows drawn from the earlier iterations.
        parquet = glob.glob(os.path.join(iter_dir, "parquet/*.parquet"))
        if not parquet:
            continue
        df = pd.read_parquet(parquet[0])
        band = [r for f in sorted(glob.glob(os.path.join(iter_dir, "filtered/*_results.json"))) for r in json.load(open(f)) if 0.25 <= r["score"] <= 0.75 and r.get("answer", "") not in ("", "None", None)]
        new, replay = df[df["data_source"] == "rdiverse_self_play"], df[df["data_source"] == "rdiverse_replay"]
        labels = {r["question"]: r["answer"] for m in earlier for r in json.loads(str(m["rows"]))}
        if [e["question"] for e in new["extra_info"]] != [r["question"] for r in band] or len(new) + len(replay) != len(df):
            problems.append(f"iter {t}: the parquet's new rows are not the filter's band")
        if any(labels.get(e["question"]) != g["ground_truth"] for e, g in zip(replay["extra_info"], replay["reward_model"])):
            problems.append(f"iter {t}: a replay row is not an earlier iteration's question with its stored label")
        mine = json.loads(str(np.load(os.path.join(args.memory_dir, f"iter{t}.npz"))["rows"]))
        if [r["question"] for r in mine] != [r["question"] for r in band]:
            problems.append(f"iter {t}: the memory file's rows are not the band's questions (some may lack code: see memory.log)")
        want = min(len(band) * 3 // 7, len(labels))
        print(f"iter {t}: band {len(band)}, replay {len(replay)} of the {len(labels)} earlier rows, share {len(replay) / len(df):.3f}, memory rows written {len(mine)}")
        if len(replay) != want:
            problems.append(f"iter {t}: {len(replay)} replay rows, expected {want}")

    print("\n".join(problems) if problems else "OK: every logged reward and every solver dataset matches the recomputation")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out_root", required=True)
    p.add_argument("--memory_dir", required=True)
    main(p.parse_args())
