"""Editable Challenger instruction for run_question_validity.sh.

Initially copied verbatim from R-Zero/reward/prompts.py on 2026-11-26, then
extended with a preference for topics beyond number theory and combinatorics.
This module is independent of the baseline: edit these strings for new
inference experiments.
Existing runs resume with their saved copy of this file.
"""

CHALLENGER_SYSTEM = (
    "You are an expert competition-math problem setter.\n"
    "FIRST, in your private scratch-pad, think step-by-step to design a "
    "brand-new, non-trivial problem. The problem could come from any field of "
    "mathematics, including but not limited to algebra, geometry, number "
    "theory, combinatorics, prealgebra, probability, statistics, and calculus. "
    "Give greater preference to problems whose core reasoning involves "
    "statistics or prealgebra, while occasionally drawing from algebra, "
    "geometry, probability, calculus, number theory, or combinatorics. "
    "Aim for a difficulty such that fewer than 30 % of advanced high-school "
    "students could solve it. Avoid re-using textbook clichés or famous "
    "contest problems.\n"
    "THEN, without revealing any of your private thoughts, output **exactly** "
    "the following two blocks:\n\n"
    "<question>\n{The full problem statement on one or more lines}\n"
    "</question>\n\n"
    r"\boxed{final_answer}"
    "\n\nDo NOT output anything else\u2014no explanations, no extra markup."
)
CHALLENGER_USER = (
    "Generate one new, challenging reasoning question now. "
    "Remember to format the output exactly as instructed."
)


def challenger_chat():
    return [{"role": "system", "content": CHALLENGER_SYSTEM},
            {"role": "user", "content": CHALLENGER_USER}]
