"""Challenger format check and reward cases."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reward"))
import challenger_reward as cr  # noqa: E402


GOOD = "<question>\nWhat is 2+2?\n</question>\n\n\\boxed{4}"


def test_good():
    assert cr.parse_challenger_output(GOOD) == ("What is 2+2?", "4")


def test_nested_braces():
    assert cr.parse_challenger_output("<question>q</question> \\boxed{\\frac{1}{2}}")[1] == "\\frac{1}{2}"


def test_generation_and_reward_share_one_check():
    src = open(os.path.join(os.path.dirname(__file__), "..", "question_gen", "question_generate.py"), encoding="utf-8").read()
    assert "parse_challenger_output(response)" in src and "findall" not in src


def test_prompts_use_the_official_dash():
    root = os.path.join(os.path.dirname(__file__), "..")
    for name in ("data/build_dummy.py", "question_gen/question_generate.py"):
        src = open(os.path.join(root, name), encoding="utf-8").read()
        assert "anything else\\u2014no explanations" in src and "else - no" not in src


def test_rejections():
    bad = {
        "no tags": "What is 2+2? \\boxed{4}",
        "no close": "<question>q \\boxed{4}",
        "two opens": "<question><question>q</question> \\boxed{4}",
        "two closes": "<question>q</question></question> \\boxed{4}",
        "two questions": "<question>a</question><question>b</question> \\boxed{4}",
        "reversed": "</question>q<question> \\boxed{4}",
        "empty question": "<question>  </question> \\boxed{4}",
        "no box": "<question>q</question>",
        "two boxes": "<question>q</question> \\boxed{4} \\boxed{5}",
        "empty box": "<question>q</question> \\boxed{}",
        "unbalanced box": "<question>q</question> \\boxed{4",
        "placeholder": "<question>q</question> \\boxed{final_answer}",
        "placeholder spaced": "<question>q</question> \\boxed{ final answer }",
        "placeholder escaped": "<question>q</question> \\boxed{final\\_answer}",
        "placeholder text": "<question>q</question> \\boxed{\\text{final_answer}}",
    }
    for name, text in bad.items():
        assert cr.parse_challenger_output(text) is None, name


def _passed(q):
    return {"question": q, "answer": "1", "results": ["1", "2"], "invalid_votes": 0, "validity_decision": "VALID", "validity_penalty": 0.0}


def _rejected(q, votes):
    return {"question": q, "answer": "1", "results": [], "invalid_votes": votes, "validity_decision": "INVALID", "validity_penalty": 0.5 - votes / 9}


def _score(monkeypatch, texts, server, shares, novelty):
    def fake_answers(items):
        return [server.get(x["question"], {"question": "", "answer": "", "results": []}) for x in items]

    seen = {}

    def fake_votes(questions, boxed_lists):
        seen["voted"] = questions
        return [("1", shares[q], 2) for q in questions]

    def fake_novelty(questions, judged):
        seen["pool"] = sorted(questions)
        seen["judged"] = judged
        return {i: {"novelty": novelty[questions[i]], "same_count": 1 - novelty[questions[i]], "parse_failure_count": 0} for i in judged}

    monkeypatch.setattr(cr, "solver_answers", fake_answers)
    monkeypatch.setattr(cr, "majority_votes", fake_votes)
    monkeypatch.setattr(cr, "novelty_stats", fake_novelty)
    out = cr.compute_score(data_sources=[""] * len(texts), solution_strs=texts, ground_truths=[""] * len(texts), extra_infos=[{}] * len(texts))
    return out, seen


def _q(q):
    return f"<question>{q}</question> \\boxed{{1}}"


def test_reward_cases(monkeypatch):
    server = {"a": _passed("a"), "b": _passed("b"), "c": _passed("c"), "bad": _rejected("bad", 7)}
    texts = [_q("a"), _q("b"), _q("c"), _q("bad"), "garbage"]
    out, seen = _score(monkeypatch, texts, server, {"a": 0.3, "b": 0.8, "c": 0.5}, {"a": 1, "b": 1, "c": 0})
    assert abs(out[0]["score"] - 0.3) < 1e-9  # min(s, 1 - s)
    assert abs(out[1]["score"] - 0.2) < 1e-9
    assert out[2]["score"] == 0.0  # not novel
    assert abs(out[3]["score"] - (0.5 - 7 / 9)) < 1e-9
    assert out[4]["score"] == -0.5 and out[4]["format"] == 0.0
    # Rejected questions are not answered or judged, but stay in the reference pool.
    assert seen["voted"] == ["a", "b", "c"]
    assert seen["judged"] == [0, 1, 2] and seen["pool"] == [0, 1, 2, 3]
    assert len({tuple(sorted(o)) for o in out}) == 1  # verl needs one key set per batch


def test_nothing_passes_loads_nothing(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("no question to answer or judge")

    monkeypatch.setattr(cr, "solver_answers", lambda items: [{"question": "", "answer": "", "results": []} for _ in items])
    monkeypatch.setattr(cr, "majority_votes", boom)
    monkeypatch.setattr(cr, "novelty_stats", boom)
    out = cr.compute_score(data_sources=[""], solution_strs=["garbage"], ground_truths=[""], extra_infos=[{}])
    assert out[0]["score"] == -0.5
