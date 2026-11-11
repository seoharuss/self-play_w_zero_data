#!/usr/bin/env python
"""Measure what the bf16 HF export keeps of one training stage.

A stage trains fp32 master weights, then `verl.model_merger` casts them to bf16 for the
HF export that the next stage loads. This script compares three sets of weights:

    base    the model the stage started from (an HF directory, bf16 on disk)
    fp32    the stage's FSDP shards (model_world_size_*_rank_*.pt), merged without a cast
    export  the stage's HF export (bf16)

and reports how much of the fp32 update `fp32 - base` survives in `export - base`.

Usage:
    python measure_precision.py --base <hf_dir> --shards <.../global_step_N/actor> \
        --export <.../global_step_N/actor/huggingface> [--json out.json]

The shards exist only if the stage script was stopped from deleting them (the audit ran a
copy of the scripts with the two `find ... -exec rm -rf` lines removed).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
from collections import defaultdict

import torch
from safetensors.torch import load_file
from torch.distributed.tensor import DTensor


def load_hf(path: str) -> dict:
    out = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        out.update(load_file(f))
    if not out:
        raise SystemExit(f"no safetensors in {path}")
    return out


def load_shards_fp32(actor_dir: str) -> dict:
    files = glob.glob(os.path.join(actor_dir, "model_world_size_*_rank_*.pt"))
    if not files:
        raise SystemExit(f"no FSDP shards in {actor_dir}")
    world = int(re.search(r"world_size_(\d+)_", files[0]).group(1))
    parts = defaultdict(list)
    for rank in range(world):
        sd = torch.load(
            os.path.join(actor_dir, f"model_world_size_{world}_rank_{rank}.pt"), map_location="cpu", weights_only=False
        )
        for key, tensor in sd.items():
            if isinstance(tensor, DTensor):
                placement = tensor.placements[-1]
                parts[key].append((tensor._local_tensor, placement))
            else:
                parts[key].append((tensor, None))
    merged = {}
    for key, items in parts.items():
        tensors = [t for t, _ in items]
        placement = items[0][1]
        if placement is not None and placement.is_replicate():
            merged[key] = tensors[0]
        else:
            dim = placement.dim if placement is not None else 0
            merged[key] = torch.cat(tensors, dim=dim).contiguous()
    return merged


def half_ulp_bf16(x: torch.Tensor) -> torch.Tensor:
    """Half the spacing of bf16 values around |x| (8 significant bits)."""
    mag = x.abs().double().clamp_min(torch.finfo(torch.float32).tiny)
    return torch.pow(2.0, torch.floor(torch.log2(mag)) - 7) / 2


def group_of(name: str) -> str:
    if "embed_tokens" in name or "lm_head" in name:
        return "embedding"
    if "norm" in name:
        return "norm"
    if "mlp" in name:
        return "mlp"
    if "attn" in name:
        return "attention"
    return "other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--export", required=True)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    base, fp32, export = load_hf(args.base), load_shards_fp32(args.shards), load_hf(args.export)
    dtypes = {
        "base": sorted({str(t.dtype) for t in base.values()}),
        "fp32_shards": sorted({str(t.dtype) for t in fp32.values()}),
        "export": sorted({str(t.dtype) for t in export.values()}),
    }
    keys = sorted(set(base) & set(fp32) & set(export))
    missing = {
        "only_base": sorted(set(base) - set(fp32))[:5],
        "only_shards": sorted(set(fp32) - set(base))[:5],
        "export_minus_base": sorted(set(export) ^ set(base))[:5],
    }

    tot = defaultdict(float)
    per_group = defaultdict(lambda: defaultdict(float))
    export_is_round = True
    h = {name: hashlib.sha256() for name in ("base", "fp32", "export")}
    for k in keys:
        b = base[k].float().double()
        w = fp32[k].double()
        e = export[k].float().double()
        if b.shape != w.shape:
            raise SystemExit(f"shape mismatch for {k}: {b.shape} vs {w.shape}")
        h["base"].update(base[k].float().numpy().tobytes())
        h["fp32"].update(fp32[k].float().numpy().tobytes())
        h["export"].update(export[k].float().numpy().tobytes())
        if not torch.equal(fp32[k].to(torch.bfloat16), export[k].to(torch.bfloat16)):
            export_is_round = False
        d32, dex = w - b, e - b
        stats = {
            "n": b.numel(),
            "n_fp32_changed": (d32 != 0).sum().item(),
            "n_export_changed": (dex != 0).sum().item(),
            "n_above_half_ulp": (d32.abs() > half_ulp_bf16(b)).sum().item(),
            "l1_d32": d32.abs().sum().item(),
            "l1_dex": dex.abs().sum().item(),
            "l2sq_d32": (d32**2).sum().item(),
            "l2sq_dex": (dex**2).sum().item(),
            "dot": (d32 * dex).sum().item(),
            "l2sq_err": ((dex - d32) ** 2).sum().item(),
            "l2sq_base": (b**2).sum().item(),
        }
        stats["max_abs_d32"] = d32.abs().max().item()
        for name, v in stats.items():
            for bucket in (tot, per_group[group_of(k)]):
                bucket[name] = max(bucket[name], v) if name == "max_abs_d32" else bucket[name] + v

    def summarize(s: dict) -> dict:
        n = max(s["n"], 1.0)
        l2_d32, l2_dex = s["l2sq_d32"] ** 0.5, s["l2sq_dex"] ** 0.5
        return {
            "params": int(s["n"]),
            "fp32_changed_frac": s["n_fp32_changed"] / n,
            "export_changed_frac": s["n_export_changed"] / n,
            "above_half_ulp_frac": s["n_above_half_ulp"] / n,
            "mean_abs_delta_fp32": s["l1_d32"] / n,
            "max_abs_delta_fp32": s["max_abs_d32"],
            "l2_delta_fp32": l2_d32,
            "l2_delta_export": l2_dex,
            "rel_l2_delta_fp32": l2_d32 / max(s["l2sq_base"] ** 0.5, 1e-30),
            "cosine_export_vs_fp32": s["dot"] / max(l2_d32 * l2_dex, 1e-30),
            "rel_error_of_export_delta": s["l2sq_err"] ** 0.5 / max(l2_d32, 1e-30),
            "l1_kept_ratio": s["l1_dex"] / max(s["l1_d32"], 1e-30),
        }

    report = {
        "dtypes": dtypes,
        "n_tensors_compared": len(keys),
        "key_mismatch_samples": missing,
        "export_equals_bf16_cast_of_fp32": export_is_round,
        "sha256": {name: hh.hexdigest()[:16] for name, hh in h.items()},
        "total": summarize(tot),
        "by_group": {g: summarize(s) for g, s in sorted(per_group.items())},
    }
    print(json.dumps(report, indent=2))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
