#!/usr/bin/env python
"""Measure the vocabulary-dropout mask (arXiv 2604.03472) on this repo's challenger setting.
The mask is the official code's (ARC-ASU/vocab_dropout @ 5d6b4cf, verl/utils/vocab_constraint.py),
retyped here: one seeded stream gives all of a stage's masks, where
Vocab-Dropout/rollout/vocab_mask.py seeds every mask on its own.

    python measure_vocab_mask.py tokens   --model Qwen/Qwen3-4B-Base --out <json>
    python measure_vocab_mask.py generate --model Qwen/Qwen3-4B-Base --alpha 0.85 --protect official \
        --n 1024 --work <dir> --out <json>

tokens (CPU): which token ids the official mask can and cannot allow on this tokenizer, how a
well-formed challenger output tokenizes, and whether a seed repeats its masks.
generate (1 GPU): challenger responses of one model under one mask setting, with this repo's
challenger prompt and question-generation sampling; a fresh mask for every `--mask_batch`
prompts. Reports the format pass rate (this repo's strict check and the official regexes), the
response lengths and the generation time. --alpha 1.0 sends no mask at all.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "R-Zero"))

# --- the official mask ----------------------------------------------------------------
# ensure_format_tokens(): every string is encoded on its own and all of its ids are allowed.
OFFICIAL_FORMAT_STRINGS = [
    "<question>", "</question>", "<structure>", "</structure>",
    "{", "}", "[", "]", "(", ")", '"', ":", ",",
    "vars", "query",
    "+", "-", "*", "/",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "_", " ", "\n",
    "\\boxed", "\\boxed{", "\\frac", "\\sqrt", "\\left", "\\right", "\\cdot", "\\times", "\\div", "$",
]  # fmt: skip
# The paper's description of the protected set: "the question tags and boxed-answer syntax".
MINIMAL_FORMAT_STRINGS = ["<question>", "</question>", "\\boxed{", "}"]


def special_ids(tok) -> set[int]:
    """ensure_special_tokens(): eos, pad, bos, unk and the additional special tokens."""
    ids = {getattr(tok, a, None) for a in ("eos_token_id", "pad_token_id", "bos_token_id", "unk_token_id")}
    ids.discard(None)
    return ids | set(tok.additional_special_tokens_ids)


def format_ids(tok, strings: list[str]) -> set[int]:
    return {i for s in strings for i in tok.encode(s, add_special_tokens=False)}


def mask_stream(vocab_size: int, alpha: float, seed: int):
    """VocabDropout.get_allowed_tokens(): one random.Random(seed) for all of a stage's masks,
    one draw per id below tokenizer.vocab_size, kept when the draw is below alpha."""
    rng = random.Random(seed)
    while True:
        yield [i for i in range(vocab_size) if rng.random() < alpha]


# --- tokens ---------------------------------------------------------------------------
def cmd_tokens(args: argparse.Namespace) -> None:
    from transformers import AutoConfig, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model_vocab = AutoConfig.from_pretrained(args.model).vocab_size
    name = tok.convert_ids_to_tokens
    added = {i: t for t, i in tok.get_added_vocab().items()}
    sp, fm_off, fm_min = special_ids(tok), format_ids(tok, OFFICIAL_FORMAT_STRINGS), format_ids(tok, MINIMAL_FORMAT_STRINGS)
    official, minimal = sp | fm_off, sp | fm_min
    never = sorted(i for i in range(tok.vocab_size, model_vocab) if i not in official)

    out = {
        "model": args.model,
        "tokenizer_vocab_size": tok.vocab_size,
        "len_tokenizer": len(tok),
        "model_vocab_size": model_vocab,
        "eos": [tok.eos_token_id, tok.eos_token],
        "pad": [tok.pad_token_id, tok.pad_token],
        "special_protected": {i: name(i) for i in sorted(sp)},
        "official_format_protected": {i: name(i) for i in sorted(fm_off)},
        "minimal_format_protected": {i: name(i) for i in sorted(fm_min)},
        # Ids the Bernoulli draw never reaches and no protected set adds: blocked in every mask.
        "ids_never_allowed": {"count": len(never), "named": {i: added[i] for i in never if i in added}},
    }

    masks = {}
    for alpha in args.alphas:
        a, b = mask_stream(tok.vocab_size, alpha, 42), mask_stream(tok.vocab_size, alpha, 42)
        first, second = next(a), next(a)
        full = set(first) | official
        masks[str(alpha)] = {
            "bernoulli_kept": len(first),
            "allowed_with_official_protection": len(full),
            "share_of_model_vocab": round(len(full) / model_vocab, 4),
            "same_seed_same_first_mask": first == next(b),
            "second_mask_differs": first != second,
        }
    out["masks_seed42"] = masks

    # Which tokens of a well-formed output are protected, and so in every mask.
    examples = [
        "<question>\nLet $x$ satisfy $x^2-5x+6=0$. Find the sum of all such $x$.\n</question>\n\n\\boxed{5}",
        "<question>\nFind the value of $\\frac{3}{4}+\\frac{1}{4}$.\n</question>\n\n\\boxed{\\frac{3}{4}}",
    ]
    out["example_tokenization"] = [
        [[name(i), i in official, i in minimal] for i in tok.encode(e, add_special_tokens=False)] for e in examples
    ]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k not in ("official_format_protected", "example_tokenization")}, indent=2, ensure_ascii=False))
    print("official format ids:", len(fm_off), " minimal format ids:", len(fm_min))
    for row in out["example_tokenization"]:
        print(" ".join(f"{t!r}{'' if o else '[-off]'}{'' if m else '[-min]'}" for t, o, m in row))


# --- generate -------------------------------------------------------------------------
_OFFICIAL_Q = re.compile(r"<question>(.*?)</question>", re.DOTALL)
_OFFICIAL_A = re.compile(r"\\boxed\{([^}]+)\}")


def official_format_ok(text: str) -> bool:
    """caller_no_rm.py: a non-empty first <question> block and a first \\boxed{} without "}" inside."""
    q, a = _OFFICIAL_Q.search(text), _OFFICIAL_A.search(text)
    return bool(q and q.group(1).strip() and a and a.group(1).strip())


def cmd_generate(args: argparse.Namespace) -> None:
    import vllm
    from transformers import AutoTokenizer

    from reward.answer_equiv import parse_challenger_output
    from reward.prompts import challenger_chat, render

    tok = AutoTokenizer.from_pretrained(args.model)
    prompt = render(tok, [challenger_chat()])[0]
    base = dict(max_tokens=4096, temperature=1.0, top_p=0.99, n=1, stop_token_ids=[tok.eos_token_id])

    n_masks = -(-args.n // args.mask_batch)
    masks: list[set] = []  # the allowed ids of each; none at alpha 1.0
    params = [vllm.SamplingParams(**base)] * args.n
    if args.alpha < 1.0:
        stream = mask_stream(tok.vocab_size, args.alpha, args.mask_seed)
        keep = special_ids(tok) | format_ids(tok, OFFICIAL_FORMAT_STRINGS if args.protect == "official" else MINIMAL_FORMAT_STRINGS)
        masks = [set(next(stream)) | keep for _ in range(n_masks)]
        per_mask = [vllm.SamplingParams(allowed_token_ids=sorted(m), **base) for m in masks]
        params = [per_mask[i // args.mask_batch] for i in range(args.n)]

    model = vllm.LLM(model=args.model, tokenizer=args.model, gpu_memory_utilization=0.85, seed=args.seed)
    t0 = time.time()
    completions = model.generate([prompt] * args.n, sampling_params=params)
    secs = time.time() - t0

    rows = []
    outside = 0  # generated tokens that their mask does not allow: must stay 0
    for i, c in enumerate(completions):
        o = c.outputs[0]
        if masks:
            outside += sum(t not in masks[i // args.mask_batch] for t in o.token_ids)
        parsed = parse_challenger_output(o.text)
        rows.append(
            {
                "mask": i // args.mask_batch,
                "text": o.text,
                "tokens": len(o.token_ids),
                "finish": o.finish_reason,
                "strict_ok": parsed is not None,
                "official_ok": official_format_ok(o.text),
                "question": parsed[0] if parsed else "",
                "answer": parsed[1] if parsed else "",
            }
        )
    tag = f"a{args.alpha}_{args.protect}_seed{args.seed}"
    os.makedirs(args.work, exist_ok=True)
    with open(os.path.join(args.work, f"responses_{tag}.json"), "w") as fh:
        json.dump(rows, fh, ensure_ascii=False)

    ok = [r for r in rows if r["strict_ok"]]
    per_mask_ok = [round(statistics.mean(r["strict_ok"] for r in rows if r["mask"] == m), 4) for m in range(n_masks)]
    summary = {
        "model": args.model,
        "alpha": args.alpha,
        "protect": args.protect if args.alpha < 1.0 else "none",
        "n": args.n,
        "mask_batch": args.mask_batch,
        "allowed_ids_per_mask": [len(m) for m in masks],
        "generated_tokens_outside_mask": outside if masks else None,
        "generation_secs": round(secs, 1),
        "output_tokens_total": sum(r["tokens"] for r in rows),
        "tokens_per_sec": round(sum(r["tokens"] for r in rows) / secs, 1),
        "strict_format_pass": round(len(ok) / args.n, 4),
        "strict_format_pass_per_mask": per_mask_ok,
        "official_format_pass": round(sum(r["official_ok"] for r in rows) / args.n, 4),
        "hit_4096_cap": round(sum(r["finish"] == "length" for r in rows) / args.n, 4),
        "tokens_median": statistics.median(r["tokens"] for r in rows),
        "tokens_mean": round(statistics.mean(r["tokens"] for r in rows), 1),
        "distinct_questions_among_pass": len({r["question"] for r in ok}),
        "question_words_mean_among_pass": round(statistics.mean(len(r["question"].split()) for r in ok), 1) if ok else None,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    results = []
    if os.path.exists(args.out):
        with open(args.out) as fh:
            results = json.load(fh)
    results.append(summary)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tokens")
    t.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    t.add_argument("--alphas", type=float, nargs="+", default=[0.85, 0.75])
    t.add_argument("--out", required=True)
    t.set_defaults(fn=cmd_tokens)
    g = sub.add_parser("generate")
    g.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    g.add_argument("--alpha", type=float, required=True)
    g.add_argument("--protect", choices=["official", "minimal"], default="official")
    g.add_argument("--n", type=int, default=1024)
    g.add_argument("--mask_batch", type=int, default=256, help="prompts per mask (the official generation uses 256)")
    g.add_argument("--mask_seed", type=int, default=42)
    g.add_argument("--seed", type=int, default=0, help="vLLM engine seed")
    g.add_argument("--work", required=True, help="directory for the raw responses")
    g.add_argument("--out", required=True, help="json list the summary is appended to")
    g.set_defaults(fn=cmd_generate)
    args = p.parse_args()
    args.fn(args)
