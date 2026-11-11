#!/usr/bin/env python
"""Prototype for decision D1 in audit/REPORT.md: export a stage's FSDP shards to HF format
WITHOUT the bf16 cast that `verl.model_merger` applies.

It is not wired into the pipeline. The audit used it to check what an fp32 export costs
and whether the next consumers (transformers, vLLM) accept it.

Usage:
    python export_fp32.py --shards <.../global_step_N/actor> --target <out_dir>

`<shards>/huggingface` must hold the config and tokenizer that verl writes at save time.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure_precision import load_shards_fp32  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True)
    ap.add_argument("--target", required=True)
    args = ap.parse_args()

    hf_cfg_dir = os.path.join(args.shards, "huggingface")
    config = AutoConfig.from_pretrained(hf_cfg_dir)
    state = load_shards_fp32(args.shards)
    if getattr(config, "tie_word_embeddings", False):
        # save_pretrained re-ties the output head to the input embeddings.
        state.pop("lm_head.weight", None)
    assert all(t.dtype == torch.float32 for t in state.values()), "shards are not fp32"

    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float32)
    model.to_empty(device="cpu")
    model.save_pretrained(args.target, state_dict=state)
    AutoTokenizer.from_pretrained(hf_cfg_dir).save_pretrained(args.target)
    print(f"wrote fp32 export to {args.target}")


if __name__ == "__main__":
    main()
