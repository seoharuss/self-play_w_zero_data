"""The vocabulary-dropout mask (arXiv 2604.03472): the token ids the challenger may sample
from. One definition for the two places that mask, the challenger's training rollouts
(vd_agent_loop.py) and question generation (question_gen/question_generate.py).

A mask keeps each id below tokenizer.vocab_size with probability alpha, and always keeps the
protected ids. Both sets are the official code's (ARC-ASU/vocab_dropout @ 5d6b4cf,
verl/utils/vocab_constraint.py). What differs is the seed: the official code restarts one
stream from the same seed at every stage, so every iteration repeats the same masks; here a
mask's seed names the run, the iteration, the phase and the mask's index, and no two masks of
a run share one.
"""

from __future__ import annotations

import random

# Each string is tokenized on its own and all of its ids are protected. The official list,
# its unused DAG and JSON entries included: on Qwen3 it comes to 44 ids.
FORMAT_STRINGS = [
    "<question>", "</question>", "<structure>", "</structure>",
    "{", "}", "[", "]", "(", ")", '"', ":", ",",
    "vars", "query",
    "+", "-", "*", "/",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "_", " ", "\n",
    "\\boxed", "\\boxed{", "\\frac", "\\sqrt", "\\left", "\\right", "\\cdot", "\\times", "\\div", "$",
]  # fmt: skip

_masks: dict = {}  # per process: an agent loop object lives for one rollout only


def protected_ids(tokenizer) -> set[int]:
    """EOS, PAD, BOS, UNK, the additional special tokens and the format tokens."""
    ids = {getattr(tokenizer, a, None) for a in ("eos_token_id", "pad_token_id", "bos_token_id", "unk_token_id")}
    ids.discard(None)
    ids.update(tokenizer.additional_special_tokens_ids)
    ids.update(i for s in FORMAT_STRINGS for i in tokenizer.encode(s, add_special_tokens=False))
    return ids


def mask_seed(run_seed: int, iteration: int, phase: str, index: int) -> str:
    """A string, not a hash: random.Random seeds from it the same way in every process."""
    return f"{run_seed}/iter{iteration}/{phase}/{index}"


def allowed_ids(tokenizer, alpha: float, seed: str) -> tuple[list[int], frozenset[int]] | None:
    """The mask of `seed`, sorted for vLLM's allowed_token_ids and as a set for check().
    None at alpha 1.0: no dropout, which is R-Zero's sampling.

    Ids from tokenizer.vocab_size up are never drawn, so only the protected ones among them
    are allowed: on Qwen3 the other 279, <think> and the tool-call tokens among them, are
    blocked in every mask.
    """
    if alpha >= 1.0:
        return None
    key = (tokenizer.name_or_path, alpha, seed)
    if key not in _masks:
        rng = random.Random(seed)
        kept = {i for i in range(tokenizer.vocab_size) if rng.random() < alpha} | protected_ids(tokenizer)
        _masks[key] = (sorted(kept), frozenset(kept))
        print(f"[vocab-dropout] mask {seed}: alpha={alpha}, {len(kept)} ids allowed", flush=True)
    return _masks[key]


def check(token_ids, allowed: frozenset[int], seed: str) -> None:
    """Stop the run if a response holds a token its mask blocks: the mask was not applied."""
    outside = sum(t not in allowed for t in token_ids)
    if outside:
        raise RuntimeError(f"vocabulary dropout: {outside} of {len(token_ids)} generated tokens are outside mask {seed}")
