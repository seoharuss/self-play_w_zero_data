"""The prompts and the answer sampling that training, question generation, the filter and
the evaluation share. One definition each: a rollout scored under one prompt must not be
generated, filtered or evaluated under another.
"""

from typing import Dict, List

CHALLENGER_SYSTEM = (
    "You are an expert competition-math problem setter.\n"
    "FIRST, in your private scratch-pad, think step-by-step to design a "
    "brand-new, non-trivial problem. The problem could come from any field of "
    "mathematics, including but not limited to algebra, geometry, number "
    "theory, combinatorics, prealgebra, probability, statistics, and calculus. "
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
SOLVER_SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."

# The solver's answers for majority voting: the R-Zero paper's top_p 0.99 without top_k
# (Appendix B.1). The official R-Zero and R-Quest code use top_p 1.0 with top_k 40.
SOLVER_SAMPLING = {"temperature": 1.0, "top_p": 0.99}

Chat = List[Dict[str, str]]


def challenger_chat() -> Chat:
    return [{"role": "system", "content": CHALLENGER_SYSTEM}, {"role": "user", "content": CHALLENGER_USER}]


def solver_chat(question: str) -> Chat:
    return [{"role": "system", "content": SOLVER_SYSTEM}, {"role": "user", "content": question}]


def render(tokenizer, chats: List[Chat]) -> List[str]:
    """Prompt strings for vLLM, through the model's chat template as verl's rollout does."""
    return [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
