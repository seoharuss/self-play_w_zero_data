"""Reproducible vLLM 0.34.0 backport; apply on login, verify on workers.

Upstream: https://github.com/vllm-project/vllm/pull/66461
Only excludes unused HC padding from checkpoint-shard tracking. Real weights
and the strict missing-weight check are unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import sys

RELATIVE_PATH = "vllm/models/qwen4_exp/nvidia/hyperconnection.py"
BEFORE = "af2bc3e56e0f07450b679cbba37506f11f73d6e3eac2afc3a9160ace92429d35"
AFTER = "01fab01137e36913c7c4d396ba0001f969dac35150fcda85007cdc8a25088f3a"
ANCHOR = "            weight = self.input_mix_weight_down_block_inject.weight\n"
REPLACEMENT = (
    "            # Padding is discarded and is not a checkpoint shard (vLLM PR #66461).\n"
    "            self.input_mix_weight_down_block_inject.shard_ids = (0, 1)\n"
    + ANCHOR
)


def verify_patch():
    package = distribution("vllm")
    path = Path(package.locate_file(RELATIVE_PATH))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if package.version != "0.34.0" or digest != AFTER:
        raise RuntimeError("Expected vLLM 0.34.0 with the Qwen4Exp HC fix; "
                           "run python vllm_compat.py --apply on login in r-self2")
    return {"vllm": package.version, "file": RELATIVE_PATH, "sha256": digest,
            "upstream": "https://github.com/vllm-project/vllm/pull/66461"}


def apply_patch():
    if os.environ.get("SLURM_JOB_ID") or Path(sys.prefix).name != "r-self2":
        raise RuntimeError("Apply only on login in the dedicated r-self2 environment")
    package = distribution("vllm")
    path = Path(package.locate_file(RELATIVE_PATH))
    original = path.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    if package.version != "0.34.0" or digest not in {BEFORE, AFTER}:
        raise RuntimeError("Unexpected vLLM source; refusing to modify it")
    if digest == BEFORE:
        patched = original.decode().replace(ANCHOR, REPLACEMENT).encode()
        assert hashlib.sha256(patched).hexdigest() == AFTER
        backup = path.with_suffix(".py.qvalid-original")
        if backup.exists():
            assert backup.read_bytes() == original
        else:
            with backup.open("xb") as stream:
                stream.write(original)
        temporary = path.with_suffix(".py.qvalid-tmp")
        temporary.write_bytes(patched)
        temporary.chmod(path.stat().st_mode & 0o777)
        temporary.replace(path)
    return verify_patch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    print(json.dumps(apply_patch() if args.apply else verify_patch(), indent=2))
