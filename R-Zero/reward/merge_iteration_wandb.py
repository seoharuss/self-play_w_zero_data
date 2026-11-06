#!/usr/bin/env python
# Licensed under the Apache License, Version 2.0
"""
Logs one finished iteration to a single wandb run, while the next iteration trains.

  challenger_<metric>, by challenger_step     the trainer's metrics, e.g. challenger_actor/entropy
  solver_<metric>, by solver_step             the same for the solver
  challenger_time/<name>, solver_time/<name>  durations per training step, in seconds
  timing/<stage>/<name>                       durations over the iteration, in seconds

Trainer metrics come from the trainer's console log, which carries everything it sends to
wandb, so this works offline too. Durations come from the file reward/rzero_timing.py writes.
A part run once per GPU in parallel counts as its slowest GPU. A failure here only costs
the merged run: training goes on, and the logs and the stage runs remain.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from itertools import zip_longest
from typing import Any, Dict, List, Optional, Tuple

STEP_LINE = re.compile(r"step:(\d+) - (.*)$")
START = "start"  # recorded when a stage begins: earlier rows belong to an abandoned attempt
# Every training step's reward writes these first and last, from one process. Rows between
# them belong to that step, whichever process wrote them and whichever parts were skipped.
STEP_FIRST, STEP_LAST = "rollout_tail", "reward_total"

Rows = List[Dict[str, Any]]


def parse_trainer_log(path: str) -> Dict[int, Dict[str, float]]:
    """{step: {metric: value}} from the lines verl prints as `step:N - key:value - ...`."""
    steps: Dict[int, Dict[str, float]] = {}
    if not os.path.exists(path):
        return steps
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            match = STEP_LINE.search(line.rstrip())
            if not match:
                continue
            metrics = steps.setdefault(int(match.group(1)), {})
            for field in match.group(2).split(" - "):
                key, sep, value = field.rpartition(":")
                if not sep:
                    continue
                try:
                    metrics[key.strip()] = float(value)
                except ValueError:
                    pass
    return steps


def read_timing(path: str) -> Rows:
    """The rows of each stage's latest attempt."""
    rows: Rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
                float(row["secs"]), row["stage"], row["name"]
                rows.append(row)
            except (ValueError, KeyError, TypeError):
                print(f"[merge] skipping a bad timing row: {line.strip()[:80]}", flush=True)
    last_start = {r["stage"]: i for i, r in enumerate(rows) if r["name"] == START}
    return [r for i, r in enumerate(rows) if r["name"] != START and i > last_start.get(r["stage"], -1)]


def durations(rows: Rows) -> Dict[str, float]:
    """Seconds per name. Repeats add up within a GPU, and GPUs count as the slowest."""
    by_shard: Dict[Tuple[str, Optional[str]], float] = {}
    for r in rows:
        key = (r["name"], r.get("shard"))
        by_shard[key] = by_shard.get(key, 0.0) + float(r["secs"])
    out: Dict[str, float] = {}
    for (name, _), secs in by_shard.items():
        out[name] = max(out.get(name, 0.0), secs)
    return out


def split_steps(rows: Rows) -> Tuple[List[Rows], Rows]:
    """A stage's rows as (one list per training step, rows outside any step)."""
    steps: List[Rows] = []
    rest: Rows = []
    current: Optional[Rows] = None
    for r in rows:
        if r["name"] == STEP_FIRST:
            current = []
            steps.append(current)
        (rest if current is None else current).append(r)
        if r["name"] == STEP_LAST:
            current = None
    return steps, rest


def build_payloads(
    challenger: Dict[int, Dict[str, float]], solver: Dict[int, Dict[str, float]], rows: Rows
) -> List[Dict[str, float]]:
    payloads: List[Dict[str, float]] = []
    totals: Dict[str, float] = {}

    def add(stage: str, times: Dict[str, float]) -> None:
        for name, secs in times.items():
            key = f"timing/{stage}/{name}"
            totals[key] = round(totals.get(key, 0.0) + secs, 3)

    for stage, metrics in (("challenger", challenger), ("solver", solver)):
        groups, rest = split_steps([r for r in rows if r["stage"] == stage])
        add(stage, durations(rest))
        # The logged steps and the timed steps pair up in order; either may run out first.
        for step, group in zip_longest(sorted(metrics), groups):
            times = durations(group or [])
            # verl's gen timer spans the rollouts and the reward, which blocks them.
            gen = metrics.get(step, {}).get("timing_s/gen")
            if gen is not None and STEP_LAST in times:
                times["rollouts"] = max(0.0, gen - times[STEP_LAST])
            add(stage, times)
            if step is None:
                continue
            payload = {f"{stage}_{key}": value for key, value in metrics[step].items()}
            payload[f"{stage}_step"] = step
            for name, secs in times.items():
                payload[f"{stage}_time/{name}"] = round(secs, 3)
            payloads.append(payload)

    add("filter", durations([r for r in rows if r["stage"] == "filter"]))
    if totals:
        # Each stage's latest attempt, so a crash and a rerun do not count twice.
        add("iteration", {"total": sum(totals.get(f"timing/{s}/total", 0.0) for s in ("challenger", "filter", "solver"))})
        payloads.append(totals)
    return payloads


def already_merged(marker: str, logs: List[str]) -> bool:
    """A log newer than the marker means the iteration was trained again since."""
    if not os.path.exists(marker):
        return False
    return all(os.path.getmtime(log) <= os.path.getmtime(marker) for log in logs if os.path.exists(log))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--project", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--challenger_log", required=True)
    p.add_argument("--solver_log", required=True)
    p.add_argument("--timing_file", required=True)
    p.add_argument("--marker", required=True, help="created once merged, so a rerun does not log it twice")
    args = p.parse_args()

    if already_merged(args.marker, [args.challenger_log, args.solver_log]):
        print(f"[merge] {args.name} already logged", flush=True)
        return 0
    challenger, solver = parse_trainer_log(args.challenger_log), parse_trainer_log(args.solver_log)
    rows = read_timing(args.timing_file)
    print(f"[merge] {args.name}: challenger steps={len(challenger)} solver steps={len(solver)} timing rows={len(rows)}", flush=True)
    if not challenger or not solver:
        # No marker: a later run that has the logs can still merge this iteration.
        print("[merge] ERROR: a stage has no metrics in its log; not logging this iteration", flush=True)
        return 1

    import wandb

    wandb.init(
        project=args.project,
        name=args.name,
        job_type="iteration",
        config={"iteration": args.iteration},
        settings=wandb.Settings(init_timeout=120),
    )
    for stage in ("challenger", "solver"):
        wandb.define_metric(f"{stage}_step")
        wandb.define_metric(f"{stage}_*", step_metric=f"{stage}_step")
    for payload in build_payloads(challenger, solver, rows):
        wandb.log(payload)
    wandb.finish()
    # With wandb disabled nothing was logged, so a later run may still merge this.
    if os.environ.get("WANDB_MODE") != "disabled":
        with open(args.marker, "w"):
            pass
    print(f"[merge] {args.name} done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
