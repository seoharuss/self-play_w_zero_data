# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""
Solver reward: binary CoSineVerifier grade against the pseudo-label answer.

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
from verifier_client import verify_batch  # noqa: E402


def boxed_answer(text: str) -> str:
    """Content of the last \\boxed{}, or "" if it is missing or unbalanced."""
    answer = extract_boxed_content(text or "")
    return "" if answer == UNPARSED else answer


def compute_score(
    data_sources: List[str],
    solution_strs: List[str],
    ground_truths: List,
    extra_infos: List[dict],
    **kwargs,
) -> List[Dict[str, float]]:
    """verl BatchRewardManager signature, as in challenger_reward.compute_score."""
    preds = [boxed_answer(sol) for sol in solution_strs]
    todo = [i for i, pred in enumerate(preds) if pred]
    triples = []
    for i in todo:
        question = (extra_infos[i] or {}).get("question")
        if not question:
            raise ValueError("extra_info.question is missing; rebuild the parquet with upload_to_parquet.py")
        triples.append((question, preds[i], str(ground_truths[i])))
    verdicts = dict(zip(todo, verify_batch(triples, tag="solver_reward")))
    out = []
    for i, pred in enumerate(preds):
        score = 1.0 if verdicts.get(i) else 0.0
        out.append({"score": score, "accuracy": score, "format": 1.0 if pred else 0.0})
    return out
