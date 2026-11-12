#!/usr/bin/env python
"""Does R-Diverse's SAM run safely beside the solver's answer servers on the reward GPUs?

R-Diverse/reward/challenger_reward.py starts SAM (the code model, then the embedder) while
the two solver servers generate answers. This drives that code path outside a trainer:
the real servers on the reward GPUs answer the questions of one training step, round after
round; in some rounds SAM runs beside them, as often as fits. Reports

  - how many SAM runs (two code-model start-ups each) succeeded,
  - the solver's answering time with and without SAM,
  - the GPUs' peak memory,
  - how often the greedy code of a question changes between runs (beside the solver,
    alone, alone again, and in measure_sam.py's single large batch), and what that does
    to the two penalties.

    source R-Diverse/env_prelude.sh
    python measure_sam_colocation.py --recipe <R-Diverse dir> --run_dir <iteration dir> --solo <measure_sam work dir> \\
        --work <dir> --out <json>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np


def gpu_memory(gpus: list) -> list:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", ",".join(gpus)], capture_output=True, text=True).stdout
    return [int(x) for x in out.split()]


def main(args) -> None:
    sys.path.insert(0, os.path.join(args.recipe, "reward"))
    os.makedirs(args.work, exist_ok=True)
    os.environ.update(RZERO_LOG_DIR=args.work, RZERO_TEMP_DIR=args.work, RZERO_SOLVER_MODEL=args.solver)
    import challenger_reward as cr
    from answer_equiv import parse_challenger_output
    from sam import cluster_sizes, extract_code, map_penalty, run_sam

    gpus = os.environ["RZERO_REWARD_GPUS"].split()
    step = max(int(os.path.basename(p).split(".")[0]) for p in os.listdir(os.path.join(args.run_dir, "logs/rollouts_challenger")))
    rows = [json.loads(line) for line in open(os.path.join(args.run_dir, f"logs/rollouts_challenger/{step}.jsonl"))]
    parsed = [parse_challenger_output(r["output"]) for r in rows]
    items = [{"question": p[0], "answer": p[1]} if p else {"question": "", "answer": ""} for p in parsed]
    questions = [i["question"] for i in items if i["question"]]

    peak = [0] * len(gpus)
    stop = threading.Event()

    def watch():
        while not stop.wait(2):
            peak[:] = [max(a, b) for a, b in zip(peak, gpu_memory(gpus))]

    result = {"questions": len(questions), "rounds": [], "sam_runs": [], "sam_failures": []}
    last = None
    cr._bash("vllm_service/start.sh", args.solver, args.work)
    threading.Thread(target=watch, daemon=True).start()
    try:
        for with_sam in [False] + [True] * args.rounds + [False]:
            done = {}

            def answer():
                t0 = time.time()
                cr._query_servers(items)
                done["secs"] = time.time() - t0

            solver = threading.Thread(target=answer)
            solver.start()
            runs = 0
            while with_sam and solver.is_alive():
                t0 = time.time()
                try:
                    last = run_sam(questions, gpus, args.work, args.work)
                    result["sam_runs"].append(round(time.time() - t0, 1))
                    runs += 1
                except Exception as exc:  # the point of the measurement
                    result["sam_failures"].append(repr(exc))
            solver.join()
            result["rounds"].append({"with_sam": with_sam, "solver_secs": round(done["secs"], 1), "sam_runs_started_inside": runs})
            print(result["rounds"][-1], flush=True)
    finally:
        stop.set()
        cr._bash("vllm_service/stop.sh", args.work)
    result["peak_memory_mib"] = dict(zip(gpus, peak))

    # The same questions with nothing else on the GPUs, twice, and in measure_sam.py's one
    # batch of 10,533: how often does the greedy code change, and what does that do to the
    # two penalties? The memory bank is measure_sam.py's, half of the pool's band.
    beside, alone, again = last, run_sam(questions, gpus, args.work, args.work), run_sam(questions, gpus, args.work, args.work)
    solo = json.load(open(os.path.join(args.solo, "codes.json")))["codes"]
    solo_rows = {c: i for i, c in enumerate(json.load(open(os.path.join(args.solo, "embed.json")))["codes"])}
    solo_emb = np.load(os.path.join(args.solo, "emb_mean.npy"))
    embed = lambda qs: np.stack([solo_emb[solo_rows[c]] for c in (extract_code(solo[q]["raw"]) for q in qs) if c])
    one_batch = ([extract_code(solo[q]["raw"]) for q in questions], embed(questions))
    memory = embed(
        [r["question"] for s in (0, 1) for r in json.load(open(glob.glob(os.path.join(args.run_dir, f"filtered/*_{s}_results.json"))[0])) if 0.25 <= r["score"] <= 0.75]
    )

    def compare(x, y) -> dict:
        (cx, ex), (cy, ey) = x, y
        cos = np.sum(ex * ey, axis=1)
        changed = [float(c) for c, a, b in zip(cos, cx, cy) if a != b]
        rx, ry = cluster_sizes(ex) / len(rows), cluster_sizes(ey) / len(rows)
        px, py = map_penalty(ex, memory)[0], map_penalty(ey, memory)[0]
        return {
            "codes_changed": len(changed),
            "of": len(cx),
            "cosine_of_changed_mean": round(float(np.mean(changed)), 4) if changed else None,
            "cosine_min": round(float(cos.min()), 4),
            "r_rep_mean_abs_diff": round(float(np.abs(rx - ry).mean()), 4),
            "p_map_mean_abs_diff": round(float(np.abs(px - py).mean()), 4),
        }

    if any(c is None for run in (beside, alone, again, one_batch) for c in run[0]):
        raise SystemExit("a question has no code in one of the runs; the rows would not align")
    result["code_changes"] = {
        "alone_repeated": compare(alone, again),
        "beside_solver_vs_alone": compare(beside, alone),
        "alone_vs_one_batch_of_10533": compare(alone, one_batch),
        "r_rep_std": round(float((cluster_sizes(alone[1]) / len(rows)).std()), 4),
        "p_map_std": round(float(map_penalty(alone[1], memory)[0].std()), 4),
        "memory_rows": len(memory),
    }
    json.dump(result, open(args.out, "w"), indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--recipe", required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--solo", required=True)
    p.add_argument("--solver", default="Qwen/Qwen3-4B-Base")
    p.add_argument("--work", required=True)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--out", required=True)
    main(p.parse_args())
