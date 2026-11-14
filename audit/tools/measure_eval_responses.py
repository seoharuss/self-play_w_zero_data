#!/usr/bin/env python
"""Check one evaluation's responses against its plan and measure how long they are.

Reads <out_dir>/grades/<benchmark>.jsonl of run_solver_eval.sh (or responses/ where an
evaluation was not graded) for every benchmark of evaluate/benchmarks.py and reports:

  * records, questions and whether every question has exactly k responses,
  * the length of the responses in tokens, the share that ran to the limit on new tokens
    (`finish_reason` "length") and the share of all generated tokens those account for,
  * the share of the KV cache traffic that the responses at the limit account for. A decoding
    step reads the whole context of its response, so a response of L tokens after a prompt
    of P reads P*L + L*(L+1)/2 cached tokens in all, and generation on a B200 is bound by
    these reads (measure_eval_throughput.py): this share is close to their share of the time,
  * how the grades split (rule, verifier, wrong, no_boxed) and mean@k,
  * the share of questions with any response correct, with the most frequent answer correct
    and with all k correct: where the first two are high and the last is near zero, the
    model has the answer and loses it sample by sample,
  * for Minerva, the same for the "Subproblem k" questions and for the rest, and the share
    of responses that go on to write a subproblem of their own (REPORT_FINAL.md, F2).

Lengths are the engine's, recorded by gen_eval_responses.py as `tokens`. Tokenizing the
text again does not give them back: of 3,712 base-model responses, 747 counted differently
that way (by -1,020 to +10,526 tokens), 18 came out above the limit of 16384, and 17 of the
84 that had run to the limit came out more than 64 tokens below it.

Run in the training venv (CPU, seconds):
    python audit/tools/measure_eval_responses.py --out_dir <eval out_dir> [--model <evaluated model>] [--json result.json]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import statistics
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(REPO, "R-Zero", "evaluate"), os.path.join(REPO, "R-Zero")]
from benchmarks import MAX_TOKENS, SAMPLES  # noqa: E402
from reward.prompts import render, solver_chat  # noqa: E402

GRADES = ("rule", "verifier", "wrong", "no_boxed")
_SUBPROBLEM = re.compile(r"Subproblem\s+(\d+)")


def load(out_dir: str, ds: str) -> list:
    for sub in ("grades", "responses"):
        path = os.path.join(out_dir, sub, f"{ds}.jsonl")
        if os.path.isfile(path):
            with open(path) as fh:
                return [json.loads(line) for line in fh]
    raise FileNotFoundError(f"no {ds}.jsonl under {out_dir}/grades or {out_dir}/responses")


def writes_own_subproblem(question: str, raw: str) -> bool:
    """The response names a subproblem numbered after the last one of the question."""
    asked = max((int(m) for m in _SUBPROBLEM.findall(question)), default=None)
    if asked is None:
        return False
    return any(int(m) > asked for m in _SUBPROBLEM.findall(raw))


def kv_reads(records: list, prompt_tokens: dict) -> int:
    """Cached tokens read while generating these responses: the context of every step."""
    return sum(prompt_tokens[r["question"]] * r["tokens"] + r["tokens"] * (r["tokens"] + 1) // 2 for r in records)


def summarize(records: list, prompt_tokens: dict) -> dict:
    n = len(records)
    tokens = [r["tokens"] for r in records]
    at = [r for r in records if r["finish_reason"] == "length"]
    reads = kv_reads(records, prompt_tokens)
    out = {
        "records": n,
        "tokens_mean": round(statistics.fmean(tokens), 1),
        "tokens_median": statistics.median(tokens),
        "tokens_p90": sorted(tokens)[int(0.9 * (n - 1))],
        "tokens_max": max(tokens),
        "over_limit": sum(t > MAX_TOKENS for t in tokens),
        "at_limit": len(at),
        "at_limit_pct": round(100.0 * len(at) / n, 2),
        "tokens_total": sum(tokens),
        "at_limit_token_share_pct": round(100.0 * sum(r["tokens"] for r in at) / max(1, sum(tokens)), 1),
        "kv_reads": reads,
        "at_limit_kv_read_share_pct": round(100.0 * kv_reads(at, prompt_tokens) / max(1, reads), 1),
    }
    if "grade" in records[0]:
        grades = collections.Counter(r["grade"] for r in records)
        out.update({g: grades[g] for g in GRADES})
        out["mean_pct"] = round(100.0 * (grades["rule"] + grades["verifier"]) / n, 2)
        out["at_limit_correct"] = sum(r["grade"] in ("rule", "verifier") for r in at)
        out["at_limit_no_boxed"] = sum(r["grade"] == "no_boxed" for r in at)
    return out


def per_question(records: list, k: int) -> dict:
    """Shares of questions by how their k responses were graded."""
    by_question = collections.defaultdict(list)
    for r in records:
        by_question[(r["question"], str(r["ground_truth"]))].append(r)
    any_correct = majority = all_correct = 0
    for group in by_question.values():
        right = [r for r in group if r["grade"] in ("rule", "verifier")]
        answers = collections.Counter(r["pred"] for r in group if r["pred"])
        top = answers.most_common(1)[0][0] if answers else None
        any_correct += bool(right)
        majority += any(r["pred"] == top for r in right)
        all_correct += len(right) == len(group)
    n = len(by_question)
    return {
        "questions_any_correct_pct": round(100.0 * any_correct / n, 1),
        "questions_majority_correct_pct": round(100.0 * majority / n, 1),
        "questions_all_correct_pct": round(100.0 * all_correct / n, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True, help="<out_dir> of run_solver_eval.sh")
    p.add_argument("--model", default="Qwen/Qwen3-4B-Base", help="whose tokenizer renders the prompts")
    p.add_argument("--json", default="")
    args = p.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    result = {"out_dir": args.out_dir, "max_tokens": MAX_TOKENS, "datasets": {}}
    for ds, k in SAMPLES.items():
        records = load(args.out_dir, ds)
        questions = sorted({r["question"] for r in records})
        prompts = render(tokenizer, [solver_chat(q) for q in questions])
        prompt_tokens = dict(zip(questions, map(len, tokenizer(prompts, add_special_tokens=False)["input_ids"])))
        counts = collections.Counter((r["question"], str(r["ground_truth"])) for r in records)
        s = summarize(records, prompt_tokens)
        s["k"] = k
        # Two rows of a benchmark with the same question and answer would show as one of 2k.
        s["questions"] = sum(r["sample_idx"] == 0 for r in records)
        s["k_as_planned"] = len(records) == s["questions"] * k and all(c % k == 0 for c in counts.values())
        if "grade" in records[0]:
            s.update(per_question(records, k))
        if ds == "minervamath":
            for name, flag in (("subproblem", True), ("other", False)):
                part = [r for r in records if ("Subproblem" in r["question"]) is flag]
                if part:
                    s[name] = summarize(part, prompt_tokens)
                    s[name]["writes_own_subproblem"] = sum(writes_own_subproblem(r["question"], r["raw"]) for r in part)
        result["datasets"][ds] = s
        line = (
            f"{ds:<15} n={s['records']:>6} q={s['questions']:>5} k={k:>2} ok={s['k_as_planned']} "
            f"tok mean={s['tokens_mean']:>8} med={s['tokens_median']:>7} max={s['tokens_max']:>6} "
            f"over={s['over_limit']} at_limit={s['at_limit']} ({s['at_limit_pct']}%, {s['at_limit_token_share_pct']}% of tokens, "
            f"{s['at_limit_kv_read_share_pct']}% of KV reads)"
        )
        if "mean_pct" in s:
            line += f" mean@{k}={s['mean_pct']}% " + " ".join(f"{g}={s[g]}" for g in GRADES)
            line += f" questions any/majority/all correct={s['questions_any_correct_pct']}/{s['questions_majority_correct_pct']}/{s['questions_all_correct_pct']}%"
        print(line, flush=True)

    total = sum(s["tokens_total"] for s in result["datasets"].values())
    at = sum(s["at_limit"] for s in result["datasets"].values())
    n = sum(s["records"] for s in result["datasets"].values())
    reads = sum(s["kv_reads"] for s in result["datasets"].values())
    at_reads = sum(s["kv_reads"] * s["at_limit_kv_read_share_pct"] / 100 for s in result["datasets"].values())
    result["total"] = {
        "records": n,
        "tokens": total,
        "at_limit": at,
        "at_limit_pct": round(100.0 * at / n, 2),
        "kv_reads": reads,
        "at_limit_kv_read_share_pct": round(100.0 * at_reads / reads, 1),
    }
    print(
        f"total: {n} responses, {total} tokens, {at} at the limit ({result['total']['at_limit_pct']}%), "
        f"{reads} KV reads, {result['total']['at_limit_kv_read_share_pct']}% of them by responses at the limit"
    )
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(result, fh, indent=2)


if __name__ == "__main__":
    main()
