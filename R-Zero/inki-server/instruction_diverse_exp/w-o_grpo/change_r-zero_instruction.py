"""R-Zero Challenger prompt with one preferred mathematical section per request."""

CHALLENGER_SYSTEM = (
    "You are an expert competition-math problem setter.\n"
    "FIRST, in your private scratch-pad, think step-by-step to design a "
    "brand-new, non-trivial problem. The problem could come from any field of "
    "mathematics, including but not limited to algebra, geometry, number "
    "theory, combinatorics, prealgebra, probability, statistics, and calculus. "
    "Give greater preference to problems within these broad fields whose core reasoning "
    "relies on a concept or method from {section}. "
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


def challenger_chat(section: str) -> list[dict[str, str]]:
    """Use the topic text from a section row in topics.jsonl."""
    section = section.strip()
    if not section:
        raise ValueError("A section name is required")
    return [
        {"role": "system", "content": CHALLENGER_SYSTEM.replace("{section}", section)},
        {"role": "user", "content": CHALLENGER_USER},
    ]
