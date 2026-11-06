# Licensed under the Apache License, Version 2.0
"""
Records how long each part of a run takes. Processes of every stage append one JSON
line per measurement to RZERO_TIMING_FILE, and merge_iteration_wandb.py sends them to wandb.
env_prelude.sh has the shell counterpart. A failed write must never stop training.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from typing import Iterator, Optional


def gpu() -> Optional[str]:
    """This process's GPU, for measurements taken once per GPU in parallel."""
    return os.environ.get("CUDA_VISIBLE_DEVICES") or None


def record(name: str, secs: float, shard: Optional[str] = None) -> None:
    path = os.environ.get("RZERO_TIMING_FILE")
    if not path:
        return
    row = {"stage": os.environ.get("RZERO_TIMING_STAGE", "other"), "name": name, "secs": round(secs, 3)}
    if shard is not None:
        row["shard"] = shard
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
    except OSError as exc:
        print(f"[timing] could not record {name}: {exc}", flush=True)


@contextmanager
def timed(name: str, shard: Optional[str] = None) -> Iterator[None]:
    t0 = time.time()
    try:
        yield
    finally:
        record(name, time.time() - t0, shard)
