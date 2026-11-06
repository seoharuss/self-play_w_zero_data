# Licensed under the Apache License, Version 2.0
"""One GPU's share of the novelty judge: raw prompts, no chat template, on the frozen
base model. Ported from R-Quest's methods/rquest/judge_worker.py."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Callable, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from novelty import JUDGE_MEM_UTIL, JUDGE_SEED, parse_label, sampling_options  # noqa: E402
from rzero_timing import gpu, timed  # noqa: E402

BATCH_SIZE = 8192


def generate_with_deferred_retry(
    tasks: List[dict], generate: Callable[[List[str]], List[str]]
) -> Dict[str, str | None]:
    """Run every first pass, then retry each parse failure once, as the official code
    does. The per-request seed is the same, so a retry mostly repeats its output."""
    labels: Dict[str, str | None] = {}

    def run(pending: List[dict]) -> None:
        for start in range(0, len(pending), BATCH_SIZE):
            batch = pending[start : start + BATCH_SIZE]
            responses = generate([t["prompt"] for t in batch])
            if len(responses) != len(batch):
                raise RuntimeError("judge returned the wrong number of responses")
            for task, response in zip(batch, responses):
                labels[task["cache_key"]] = parse_label(response)

    run(tasks)
    retry = [t for t in tasks if labels[t["cache_key"]] is None]
    run(retry)
    print(f"[judge] pairs={len(tasks)} retried={len(retry)}", flush=True)
    return labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as fh:
        tasks = [json.loads(line) for line in fh]

    print(f"[judge] model={args.model}", flush=True)
    labels: Dict[str, str | None] = {}
    if tasks:
        from vllm import LLM, SamplingParams

        sampling = SamplingParams(**sampling_options())
        with timed("judge_load", gpu()):
            model = LLM(
                model=args.model,
                tokenizer=args.model,
                dtype="bfloat16",
                tensor_parallel_size=1,
                gpu_memory_utilization=JUDGE_MEM_UTIL,
                seed=JUDGE_SEED,
                enable_prefix_caching=True,
            )
        with timed("judge_generate", gpu()):
            labels = generate_with_deferred_retry(
                tasks,
                lambda prompts: [o.outputs[0].text for o in model.generate(prompts, sampling, use_tqdm=True)],
            )

    with open(args.output, "w", encoding="utf-8") as fh:
        for key, label in labels.items():
            fh.write(json.dumps({"cache_key": key, "parsed_label": label}) + "\n")


if __name__ == "__main__":
    main()
