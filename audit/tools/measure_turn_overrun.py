#!/usr/bin/env python
"""Measure how often a model keeps generating after its own turn has ended.

Every generation call in both baselines (and in the official R-Zero code) stops only on
`tokenizer.eos_token_id`. For Qwen3-4B-Base that is <|endoftext|> (151643), while the chat
template ends a turn with <|im_end|> (151645). A model that emits <|im_end|> and carries
on writes a second, invented turn into the same response, and the pipeline takes the LAST
\\boxed{} of the whole text as the answer.

For the solver prompt this script reports, per model:
  * how responses ended (eos / length),
  * the share that contain <|im_end|> or <|im_start|> followed by more text,
  * the share whose final answer changes if the text is cut at the first such marker.

Usage:
    CUDA_VISIBLE_DEVICES=0 python measure_turn_overrun.py --model <hf dir or id> \
        --questions <json list of {"question": ...} or a benchmark parquet> \
        [--n 10] [--temperature 1.0] [--top_p 0.99] [--limit 200]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "R-Zero", "reward"))

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."


def load_questions(path: str, limit: int) -> list:
    if path.endswith(".parquet"):
        import pandas as pd

        df = pd.read_parquet(path)
        qs = [[m["content"] for m in row if m["role"] == "user"][0] for row in df["prompt"]]
    else:
        qs = [x["question"] for x in json.load(open(path)) if x.get("score", 0) == 0]
    return qs[:limit]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.99)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    import vllm
    from answer_equiv import extract_boxed_content
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    # Either marker inside a response means the text left the assistant's own turn.
    markers = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|im_start|>")}
    questions = load_questions(args.questions, args.limit)
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for q in questions
    ]
    llm = vllm.LLM(model=args.model, tokenizer=args.model, gpu_memory_utilization=0.85, seed=0)
    # Exactly the pipeline's stop condition.
    sp = vllm.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        stop_token_ids=[tok.eos_token_id],
        n=args.n,
    )
    outs = llm.generate(prompts, sampling_params=sp, use_tqdm=True)

    stats = Counter()
    for req in outs:
        for o in req.outputs:
            ids = list(o.token_ids)
            stats["responses"] += 1
            stats[f"finish_{o.finish_reason}"] += 1
            full_answer = extract_boxed_content(o.text)
            if markers & set(ids):
                first = min(i for i, t in enumerate(ids) if t in markers)
                stats["has_turn_marker"] += 1
                tail = tok.decode(ids[first + 1 :], skip_special_tokens=True).strip()
                if tail:
                    stats["text_after_turn_marker"] += 1
                    cut_answer = extract_boxed_content(tok.decode(ids[:first], skip_special_tokens=True))
                    if cut_answer != full_answer:
                        stats["answer_changes_if_cut_at_marker"] += 1
                        if cut_answer != "None":
                            stats["answer_replaced_by_later_turn"] += 1
            else:
                stats["no_turn_marker"] += 1
            if full_answer == "None":
                stats["no_parsable_box"] += 1
    n = max(stats["responses"], 1)
    report = {
        "model": args.model,
        "eos_token_id": tok.eos_token_id,
        "turn_marker_ids": sorted(markers),
        "questions": len(questions),
        "counts": dict(stats),
        "shares": {k: round(v / n, 4) for k, v in stats.items() if k != "responses"},
    }
    print(json.dumps(report, indent=2))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
