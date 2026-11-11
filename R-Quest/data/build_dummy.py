#!/usr/bin/env python
"""
Build the challenger's training parquet in verl's format: every row is the same chat
asking for a new problem. challenger_train.sh passes enough rows that one epoch covers
every training step.
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reward.prompts import challenger_chat  # noqa: E402


def main(args: argparse.Namespace) -> None:
    df = pd.DataFrame(
        [
            {
                "data_source": "rzero_challenger_seed",
                "prompt": challenger_chat(),
                "ability": "math",
                "reward_model": {"ground_truth": ""},
                "extra_info": {"index": i, "split": "train"},
            }
            for i in range(args.n)
        ]
    )
    os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
    df.to_parquet(args.out_path, index=False)
    print(f"wrote {len(df)} rows -> {args.out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out_path", type=str, required=True)
    p.add_argument("--n", type=int, required=True)
    main(p.parse_args())
