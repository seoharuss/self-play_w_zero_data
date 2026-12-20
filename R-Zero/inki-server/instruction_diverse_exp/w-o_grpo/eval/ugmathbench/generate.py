"""One GPU replica. Resume from atomically saved batches of official greedy answers."""

import argparse
import os
from pathlib import Path

from common import (HERE, MAX_NEW_TOKENS, atomic_json, digest, key, official_prompts,
                    official_stop_tokens, read_json, variants)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--shards", type=int, default=2)
    args = p.parse_args()
    if args.shards != 2 or args.shard not in range(2):
        p.error("This evaluation has two independent GPU replicas")
    manifest = read_json(args.output / "manifest.json")
    items = variants(read_json(HERE / "assets.lock.json"))[args.shard::args.shards]
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(manifest["inputs"]["model"]["path"], local_files_only=True)
    prompts = official_prompts(items, tokenizer)
    batches = []
    directory = args.output / "responses" / f"shard{args.shard}"
    directory.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(items), 64):
        batch, texts = items[start:start + 64], prompts[start:start + 64]
        target = directory / f"batch{start // 64:04d}.json"
        if target.exists():
            old = read_json(target)
            expected = [(key(i), digest(t.encode())) for i, t in zip(batch, texts)]
            actual = [(key(i), i["prompt_sha256"]) for i in old]
            if actual != expected:
                raise ValueError(f"Incompatible saved batch: {target}")
            continue
        batches.append((target, batch, texts))
    print(f"GPU shard {args.shard}: total={len(items)}, pending={sum(len(b) for _, b, _ in batches)}", flush=True)
    if not batches:
        return
    from vllm import LLM, SamplingParams
    llm = LLM(model=manifest["inputs"]["model"]["path"], tensor_parallel_size=1,
              dtype="bfloat16", max_model_len=manifest["inputs"]["max_model_len"],
              gpu_memory_utilization=0.85,
              disable_log_stats=False, seed=0)
    params = SamplingParams(n=1, temperature=0, top_p=1, max_tokens=MAX_NEW_TOKENS,
                            stop=official_stop_tokens(), seed=0)
    completed = 0
    for target, batch, texts in batches:
        outputs = llm.generate(texts, params)
        if len(outputs) != len(batch):
            raise ValueError("vLLM returned an incomplete batch")
        rows = []
        for item, prompt, result in zip(batch, texts, outputs):
            response = result.outputs[0]
            row = dict(item, prompt=prompt, prompt_sha256=digest(prompt.encode()),
                       completion=response.text, prompt_tokens=len(result.prompt_token_ids),
                       generated_tokens=len(response.token_ids), finish_reason=response.finish_reason,
                       stop_reason=response.stop_reason)
            rows.append(row)
        atomic_json(target, rows)
        completed += len(batch)
        print(f"shard={args.shard} saved={completed} batch={target.name}", flush=True)


if __name__ == "__main__":
    main()
