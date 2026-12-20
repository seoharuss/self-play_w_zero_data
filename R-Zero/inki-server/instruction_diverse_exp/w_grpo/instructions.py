"""R-Zero-div-inst's Challenger instructions: where R-Zero gives the Challenger one prompt,
every training row and every generated question here has its own, naming one topic of
data/topics.jsonl (4,549 topics in 49 areas of MSC2020; data/build_topics.py).

Two wordings (DIVINST_VERSION):
  v1  R-Zero's prompt (reward/prompts.py) with its sentence on the field of mathematics
      replaced by the topic; R-Zero's user message.
  v2  another system prompt, written around the topic (SCOPE_SYSTEM), and its user message.
Both end their instructions on the problem with VALID and NO_PROOF.

The topics of a run are one stream per phase ("train", "gen"), seeded by DIVINST_SEED: an area
is drawn with probability proportional to the square root of its number of topics, then the
area's topics in a shuffled order, each once before any comes again. Iteration t takes the
stream's t-th block, so a run's iterations continue one draw and can be rebuilt from the seed.
"""

from __future__ import annotations

import collections
import json
import math
import os
import random
import sys
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reward.prompts import CHALLENGER_SYSTEM, CHALLENGER_USER, Chat  # noqa: E402

TOPICS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "topics.jsonl")

FIELD_SENTENCE = (
    "The problem could come from any field of mathematics, including but not limited to algebra, geometry, number "
    "theory, combinatorics, prealgebra, probability, statistics, and calculus. "
)
TOPIC_SENTENCE = "The problem must come from the following area of mathematics: {topic}. "
VALID = (
    "The problem must be mathematically valid and complete: define every symbol, state every condition needed, and "
    "make sure the conditions are consistent and determine exactly one answer."
)
NO_PROOF = "Do not ask for a proof or an explanation: the answer to the problem must be a single number or mathematical expression."
V1_ANCHOR = "Avoid re-using textbook clichés or famous contest problems."

SCOPE_SYSTEM = (
    "You are the Challenger in a co-evolving mathematical reasoning system. Create one self-contained mathematical "
    "problem in {topic}.\n\n"
    "Let this subject determine the mathematical objects, relationships, and central reasoning of the problem. A topic "
    "name or decorative story is not enough: solving the problem must use a defining idea of the selected subject. "
    "Choose freely among meaningful subtopics and constructions within that scope, rather than treating the subject as "
    "a single standard exercise. Other fields may supply tools, but the assigned subject must remain essential.\n\n"
    "Use a challenging but solvable level for the current Solver as reflected in co-evolution feedback. Adjust "
    "prerequisites, abstraction, and interacting constraints; the assigned subject does not prescribe a fixed "
    "difficulty or human educational level. When no relevant feedback is available, do not claim a calibrated success "
    "rate.\n\n"
    "Choose the mathematical structure before choosing numerical parameters. Check that the assumptions are "
    "consistent, the requested answer is determined, and your candidate answer is correct. Use clear definitions and "
    "leave a substantive inference to the Solver. Avoid unresolved research problems, external-data dependence, and "
    "difficulty caused mainly by obscurity or excessive calculation. Ask for a compact exact answer, with any ordering "
    "or equivalence convention needed to compare answers. " + VALID + " " + NO_PROOF + "\n\n"
    "Output exactly:\n"
    "<question>\n[complete problem statement]\n</question>\n"
    "\\boxed{[candidate final answer]}\n"
    "Do not include a solution, explanations, topic labels, or any other text."
)
SCOPE_USER = "Generate one problem now."

assert CHALLENGER_SYSTEM.count(FIELD_SENTENCE) == 1 and CHALLENGER_SYSTEM.count(V1_ANCHOR) == 1
# str.replace, not str.format: both prompts hold other braces.
SYSTEM = {
    "v1": CHALLENGER_SYSTEM.replace(FIELD_SENTENCE, TOPIC_SENTENCE).replace(V1_ANCHOR, f"{V1_ANCHOR} {VALID} {NO_PROOF}"),
    "v2": SCOPE_SYSTEM,
}
USER = {"v1": CHALLENGER_USER, "v2": SCOPE_USER}


def chat(version: str, topic: str) -> Chat:
    return [{"role": "system", "content": SYSTEM[version].replace("{topic}", topic)}, {"role": "user", "content": USER[version]}]


def load_topics(path: str = TOPICS) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def stream(topics: List[Dict[str, str]], n: int, seed: str) -> List[Dict[str, str]]:
    """The first n topics of the stream named `seed`."""
    rng = random.Random(seed)
    by_area = collections.defaultdict(list)
    for t in topics:
        by_area[t["area_code"]].append(t)
    areas = sorted(by_area)
    weights = [math.sqrt(len(by_area[a])) for a in areas]
    left: Dict[str, list] = {a: [] for a in areas}
    out = []
    for _ in range(n):
        a = rng.choices(areas, weights)[0]
        if not left[a]:
            left[a] = by_area[a][:]
            rng.shuffle(left[a])
        out.append(left[a].pop())
    return out


def block(seed: int, phase: str, iteration: int, n: int) -> List[Dict[str, str]]:
    """The n topics of `iteration` (from 1) in the run's stream of `phase`; every iteration of a
    run asks for the same n."""
    assert iteration >= 1 and n >= 1
    return stream(load_topics(), iteration * n, f"{seed}/{phase}")[(iteration - 1) * n :]
