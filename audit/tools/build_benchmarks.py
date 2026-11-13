#!/usr/bin/env python
"""
Build the benchmark parquets that were added to the original 7, from their public sources
at pinned revisions:

  aime26          math-ai/aime26                      Apache-2.0
  hmmt_feb_2025   MathArena/hmmt_feb_2025             CC BY-NC-SA 4.0
  hmmt_feb_2026   MathArena/hmmt_feb_2026             CC BY-NC-SA 4.0
  imoanswerbench  google-deepmind/superhuman, imobench/answerbench_v2.csv   CC BY 4.0
  beyondaime      ByteDance-Seed/BeyondAIME           CC0 1.0

A row is what the other benchmark parquets hold: the question alone as the user message,
and the source's answer as the ground truth. Both are the source's text, stripped of
surrounding whitespace and otherwise unchanged. One row of one source is malformed and is
repaired here: see imoanswerbench().

Needs network access (so not HF_HUB_OFFLINE=1). The files are then copied into every
baseline's benchmarks/data, which must stay byte-identical:

  python audit/tools/build_benchmarks.py --out_dir <dir>
  for b in R-Zero R-Quest R-Diverse Vocab-Dropout; do cp <dir>/*.parquet $b/benchmarks/data/; done
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import urllib.request
from typing import Callable, Dict, List, Tuple

import pandas as pd
from huggingface_hub import hf_hub_download

Rows = List[Tuple[str, str]]  # (question, answer), in the source's order


def _hf(repo: str, revision: str, filename: str) -> str:
    return hf_hub_download(repo, filename, repo_type="dataset", revision=revision)


def aime26() -> Rows:
    with open(_hf("math-ai/aime26", "79037aebdb6580008fb960d17cb21fd3099083e3", "aime2026.jsonl")) as fh:
        return [(r["problem"], r["answer"]) for r in map(json.loads, fh)]


def _matharena(repo: str, revision: str) -> Rows:
    df = pd.read_parquet(_hf(repo, revision, "data/train-00000-of-00001.parquet"))
    return list(zip(df["problem"], df["answer"]))


def hmmt_feb_2025() -> Rows:
    return _matharena("MathArena/hmmt_feb_2025", "6fdc4277120810ff75aa22d2d5489b91f7a262a1")


def hmmt_feb_2026() -> Rows:
    return _matharena("MathArena/hmmt_feb_2026", "589a53fe152febc0f4f99f3e561007bf8da8e664")


# The pinned CSV lacks the quote that closes the problem of imo-bench-algebra-036, so a CSV
# reader takes the answer for the end of the problem and the category for the answer.
_IMO_BROKEN = '\\]\n,"$Y(x)=A+\\frac{B}{x}-x$",Algebra,Functional Equation,Iran 2002'
_IMO_REPAIRED = '\\]\n","$Y(x)=A+\\frac{B}{x}-x$",Algebra,Functional Equation,Iran 2002'
_IMO_CATEGORY = {"algebra": "Algebra", "combinatorics": "Combinatorics", "geometry": "Geometry", "number_theory": "Number theory"}


def imoanswerbench() -> Rows:
    url = "https://raw.githubusercontent.com/google-deepmind/superhuman/955558ad67ef24dccd27545c326988bdad1b4471/imobench/answerbench_v2.csv"
    with urllib.request.urlopen(url, timeout=60) as resp:
        text = resp.read().decode("utf-8")
    if text.count(_IMO_BROKEN) != 1:
        raise ValueError("imoanswerbench: the row to repair is not in the source as expected")
    rows = list(csv.DictReader(io.StringIO(text.replace(_IMO_BROKEN, _IMO_REPAIRED), newline="")))
    for r in rows:
        # A row whose columns have shifted does not keep its ID's category in the category column.
        if None in r.values() or None in r or _IMO_CATEGORY.get(r["Problem ID"][len("imo-bench-") : -len("-000")]) != r["Category"]:
            raise ValueError(f"imoanswerbench: malformed row {r['Problem ID']}")
    return [(r["Problem"], r["Short Answer"]) for r in rows]


def beyondaime() -> Rows:
    df = pd.read_parquet(_hf("ByteDance-Seed/BeyondAIME", "c705198ae1043810b1e1693bd879250b51a7a523", "data/test.parquet"))
    return list(zip(df["problem"], df["answer"]))


# name -> (loader, number of questions the pinned revision holds)
SOURCES: Dict[str, Tuple[Callable[[], Rows], int]] = {
    "aime26": (aime26, 30),
    "hmmt_feb_2025": (hmmt_feb_2025, 30),
    "hmmt_feb_2026": (hmmt_feb_2026, 33),
    "imoanswerbench": (imoanswerbench, 400),
    "beyondaime": (beyondaime, 100),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for name, (load, expected) in SOURCES.items():
        rows = [(str(q).strip(), str(a).strip()) for q, a in load()]
        if len(rows) != expected or not all(q and a for q, a in rows):
            raise ValueError(f"{name}: {len(rows)} rows (expected {expected}), or an empty question or answer")
        df = pd.DataFrame(
            {
                "data_source": name,
                "prompt": [[{"content": q, "role": "user"}] for q, _ in rows],
                "ability": "math",
                "reward_model": [{"ground_truth": a, "style": "rule"} for _, a in rows],
                "extra_info": [{"index": i, "split": "test"} for i in range(len(rows))],
            }
        )
        out_path = os.path.join(args.out_dir, f"{name}.parquet")
        df.to_parquet(out_path, index=False)
        print(f"[build_benchmarks] {name}: {len(df)} questions -> {out_path}")


if __name__ == "__main__":
    main()
