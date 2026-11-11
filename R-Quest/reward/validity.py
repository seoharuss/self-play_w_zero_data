# Licensed under the Apache License, Version 2.0
"""
Validity gate. Before a question is answered, the frozen solver gets it nine times
under the validity-aware prompt (validity_solver.jinja), which allows INVALID as the
final answer. Five or more INVALID votes reject the question; the others go on to the
ordinary math answers. Used by the challenger reward and by the solver-data filter.

Ported from R-Quest's methods/rquest/validity.py.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Any, Dict, Iterable, List

from jinja2 import Template

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from answer_equiv import extract_boxed_content  # noqa: E402
from prompts import SOLVER_SAMPLING, Chat, render, solver_chat  # noqa: E402
from rzero_timing import gpu, timed  # noqa: E402

VALIDITY_VOTES = 9
# The votes are R-Quest's own task, so they use its sampling. Ordinary math answers use
# prompts.SOLVER_SAMPLING, the same as the R-Zero baseline, for the comparison; the R-Quest
# paper and official code use top_p=1.0, top_k=40 there too (see the README).
VOTE_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 40}
INVALID_MAJORITY = 5
INVALID_TARGET = "INVALID"

_TEXT_WRAP = re.compile(r"\\text[a-z]*\s*\{(.*)\}", re.DOTALL)

with open(os.path.join(_HERE, "validity_solver.jinja"), encoding="utf-8") as _fh:
    _VALIDITY_TEMPLATE = Template(_fh.read().strip())


def validity_chat(question: str) -> Chat:
    return [{"role": "user", "content": _VALIDITY_TEMPLATE.render(content=question).strip()}]


def is_invalid_answer(answer: str) -> bool:
    """INVALID in any case, bare or wrapped as in \\text{INVALID}."""
    answer = answer.strip()
    wrapped = _TEXT_WRAP.fullmatch(answer)
    if wrapped:
        answer = wrapped.group(1).strip()
    return answer.upper() == INVALID_TARGET


def evaluate_validity_responses(responses: Iterable[str]) -> Dict[str, Any]:
    """Classify a problem from exactly nine validity-aware responses."""
    responses = list(responses)
    if len(responses) != VALIDITY_VOTES:
        raise ValueError(f"expected {VALIDITY_VOTES} validity responses, got {len(responses)}")
    invalid_votes = sum(is_invalid_answer(extract_boxed_content(response)) for response in responses)
    is_invalid = invalid_votes >= INVALID_MAJORITY
    return {
        "invalid_votes": invalid_votes,
        "validity_decision": INVALID_TARGET if is_invalid else "VALID",
        "validity_penalty": 0.5 - invalid_votes / VALIDITY_VOTES if is_invalid else 0.0,
    }


def gate_sampling(vllm, tokenizer, n_answers: int):
    """SamplingParams for the votes and for the math answers, in gated_answers' order."""
    common = {"max_tokens": 4096, "stop_token_ids": [tokenizer.eos_token_id]}
    return (
        vllm.SamplingParams(n=VALIDITY_VOTES, **common, **VOTE_SAMPLING),
        vllm.SamplingParams(n=n_answers, **common, **SOLVER_SAMPLING),
    )


def gated_answers(model, tokenizer, questions: List[str], validity_params, math_params) -> List[Dict[str, Any]]:
    """Validity votes for every question, then fresh math answers for those that pass.

    One dict per question: the gate's fields plus `results`, the boxed math answers,
    which stay empty for rejected questions.
    """
    if not questions:
        return []
    with timed("solver_votes", gpu()):
        votes = model.generate(render(tokenizer, [validity_chat(q) for q in questions]), validity_params, use_tqdm=True)
    rows = [{**evaluate_validity_responses(o.text for o in r.outputs), "results": []} for r in votes]
    passed = [i for i, row in enumerate(rows) if row["validity_decision"] == "VALID"]
    if passed:
        with timed("solver_answers", gpu()):
            answers = model.generate(render(tokenizer, [solver_chat(questions[i]) for i in passed]), math_params, use_tqdm=True)
        for i, r in zip(passed, answers):
            rows[i]["results"] = [extract_boxed_content(o.text) for o in r.outputs]
    return rows
