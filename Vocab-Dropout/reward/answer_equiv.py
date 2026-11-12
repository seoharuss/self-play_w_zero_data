# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""
Boxed-answer extraction, the challenger format check, and self-consistency clustering.

Shared by the two places that need a majority vote over solver samples:

  - `reward/challenger_reward.py`        (p_hat per question)
  - `question_filter/cluster_answers.py` (delta-band filter + pseudo-label)

Answers are compared by CoSineVerifier (verifier_client.py). Each answer is
compared only with the representative of each existing cluster, stopping at the
first match, so n answers take n(n-1)/2 comparisons only in the worst case where
all of them differ. Questions are clustered concurrently.
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from verifier_client import Verifier, log_stats  # noqa: E402

_BOXED_TOKEN = "\\boxed{"
# extract_boxed_content's "nothing parsed" value. Unparseable samples only match
# each other, so they are never sent to the verifier.
UNPARSED = "None"


def closing_brace(text: str, start: int) -> int:
    """Index of the "}" closing a brace opened just before `start`, or -1 if none does."""
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_boxed_content(text: str) -> str:
    """Content of the LAST `\\boxed{...}` in `text`, brace-counted, stripped.

    Drop-in replacement for `mathruler.grader.extract_boxed_content`, including
    its return value when nothing parses: the *string* ``"None"``, not "". Do not
    "fix" that — R-Zero relies on it. Unparseable samples cluster together under
    the literal answer "None" and count toward the p_hat denominator; returning
    "" would drop them, shifting every p_hat and the delta-band survivors.
    """
    token_pos = text.rfind(_BOXED_TOKEN)
    if token_pos == -1:
        return UNPARSED
    start = token_pos + len(_BOXED_TOKEN)
    end = closing_brace(text, start)
    return UNPARSED if end == -1 else text[start:end].strip()


_BOXED_OPEN_RE = re.compile(r"\\boxed\s*\{")


def parse_challenger_output(text: str) -> Optional[Tuple[str, str]]:
    """(question, answer) if `text` passes the format check, else None.

    The one format check: a rollout the challenger is penalized for must not become
    solver training data either.
    """
    if text.count("<question>") != 1 or text.count("</question>") != 1:
        return None
    start, end = text.index("<question>") + len("<question>"), text.index("</question>")
    if end < start:
        return None
    question = text[start:end].strip()
    boxes = list(_BOXED_OPEN_RE.finditer(text))
    if not question or len(boxes) != 1:
        return None
    box_start = boxes[0].end()
    box_end = closing_brace(text, box_start)
    if box_end == -1:
        return None
    answer = text[box_start:box_end].strip()
    # Reject the prompt's literal placeholder and its spellings, e.g. final\\_answer.
    if not answer or "finalanswer" in re.sub(r"[^a-z]", "", answer.lower()):
        return None
    return question, answer


async def _same_answer(v: Verifier, question: str, a: str, b: str) -> bool:
    # Cheap checks kept from R-Zero, before any model call.
    if a == b or ("no " in a.lower() and "no " in b.lower()):
        return True
    if a == UNPARSED or b == UNPARSED:
        return False
    return await v.equivalent(question, a, b)


async def _cluster_one(v: Verifier, question: str, boxed: Sequence[str]) -> Tuple[str, float, int]:
    answers = [res for res in boxed if res]
    counts: Dict[str, int] = {}
    for res in answers:
        for exist in counts:
            if await _same_answer(v, question, res, exist):
                counts[exist] += 1
                break
        else:
            counts[res] = 1
    if not counts:
        return "", 0.0, 0
    maj = max(counts, key=counts.get)
    return maj, counts[maj] / len(boxed), len(answers)


def cluster_majority_batch(
    questions: Sequence[str], boxed_lists: Sequence[Sequence[str]], urls: Optional[Sequence[str]] = None
) -> List[Tuple[str, float, int]]:
    """For each question, cluster its answers; return (majority, p_hat, n).

    `p_hat` is the majority cluster's share of the whole list, empty entries included,
    as in the official solver server, and `n` is the number of non-empty entries.
    Blocking: call from a thread with no running loop.
    """

    async def _run() -> List[Tuple[str, float, int]]:
        async with Verifier(urls) as v:
            out = await asyncio.gather(*(_cluster_one(v, q, b) for q, b in zip(questions, boxed_lists)))
            log_stats("cluster", v.stats)
            return list(out)

    return asyncio.run(_run())
