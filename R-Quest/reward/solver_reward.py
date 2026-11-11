# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""
Solver reward, by the source of the row:

  - self-play question: binary CoSineVerifier grade against the pseudo-label, as in R-Zero
  - Terra replay: the validity-aware reward table
        correct answer, or correct rejection    +1
        wrong answer, or answering a bad item    0
        rejecting a valid question              -0.5
        no usable boxed answer                  -0.1

Multiple \\boxed{} blocks are allowed; only the LAST counts as the model's answer,
as in the benchmark grading (evaluate/grade_responses.py).

Called by RZeroBatchManager, so all of a step's responses are verified in one
concurrent pass.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from answer_equiv import UNPARSED, extract_boxed_content  # noqa: E402
from validity import is_invalid_answer  # noqa: E402
from verifier_client import verify_batch  # noqa: E402

SELF_PLAY, TERRA = "self_play", "terra"


def boxed_answer(text: str) -> str:
    """Content of the last \\boxed{}, or "" if it is missing or unbalanced."""
    answer = extract_boxed_content(text or "")
    return "" if answer == UNPARSED else answer


def terra_rule(pred: str, target: str) -> float | None:
    """The table's value where no model is needed; None if the verifier must decide."""
    if not pred:
        return -0.1
    if is_invalid_answer(pred):
        return 1.0 if is_invalid_answer(target) else -0.5
    return 0.0 if is_invalid_answer(target) else None


def compute_score(
    data_sources: List[str],
    solution_strs: List[str],
    ground_truths: List,
    extra_infos: List[dict],
    **kwargs,
) -> List[Dict[str, float]]:
    """verl BatchRewardManager signature, as in challenger_reward.compute_score."""
    preds = [boxed_answer(sol) for sol in solution_strs]
    infos = [info or {} for info in extra_infos]
    decided: Dict[int, float] = {}
    triples, todo = [], []
    for i, pred in enumerate(preds):
        source, question, target = infos[i].get("source"), infos[i].get("question"), str(ground_truths[i])
        if source not in (SELF_PLAY, TERRA) or not question:
            raise ValueError("extra_info needs source and question; rebuild the parquet with upload_to_parquet.py")
        if source == TERRA:
            rule = terra_rule(pred, target)
        else:
            rule = None if pred else 0.0
        if rule is None:
            todo.append(i)
            triples.append((question, pred, target))
        else:
            decided[i] = rule
    for i, verdict in zip(todo, verify_batch(triples, tag="solver_reward")):
        decided[i] = 1.0 if verdict else 0.0
    return [
        {
            "score": decided[i],
            "accuracy": 1.0 if decided[i] == 1.0 else 0.0,
            "format": 1.0 if pred else 0.0,
            "terra": 1.0 if infos[i]["source"] == TERRA else 0.0,
        }
        for i, pred in enumerate(preds)
    ]
