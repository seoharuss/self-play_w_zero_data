"""Challenger format check (shared with R-Zero) and the R-Diverse reward table."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reward"))
import challenger_reward as cr  # noqa: E402
import memory_bank  # noqa: E402


GOOD = "<question>\nWhat is 2+2?\n</question>\n\n\\boxed{4}"


def test_good():
    assert cr.parse_challenger_output(GOOD) == ("What is 2+2?", "4")


def test_nested_braces():
    assert cr.parse_challenger_output("<question>q</question> \\boxed{\\frac{1}{2}}")[1] == "\\frac{1}{2}"


def test_generation_and_reward_share_one_check():
    src = open(os.path.join(os.path.dirname(__file__), "..", "question_gen", "question_generate.py"), encoding="utf-8").read()
    assert "parse_challenger_output(response)" in src and "findall" not in src


def test_prompt_uses_the_official_dash():
    import prompts

    assert "anything else\u2014no explanations" in prompts.CHALLENGER_SYSTEM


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


OTHER = "<question>other distinct problem text here</question> \\boxed{7}"
THIRD = "<question>a third problem</question> \\boxed{1}"
ROLLOUTS = [GOOD, "garbage", OTHER, "<question>q</question> \\boxed{final_answer}", THIRD, GOOD]
N = len(ROLLOUTS)


def _score(monkeypatch, tmp_path, iteration, codes, emb):
    """compute_score on ROLLOUTS with the solver, the verifier and SAM replaced: every
    question gets p_hat 0.3, and SAM returns `codes` and `emb` for the format-OK ones."""
    seen = {}

    def fake_answers(items, questions):
        seen["sam"] = questions
        return [{"question": x["question"], "answer": x["answer"], "results": []} for x in items], codes, np.array(emb, dtype=np.float32)

    def fake_votes(questions, boxed_lists):
        seen["votes"] = questions
        return [("1", 0.3, 10) for _ in questions]

    monkeypatch.setattr(cr, "solver_answers_and_sam", fake_answers)
    monkeypatch.setattr(cr, "majority_votes", fake_votes)
    monkeypatch.setenv("RZERO_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("RDIVERSE_MEMORY_DIR", str(tmp_path / "memory"))
    monkeypatch.setenv("RDIVERSE_ITER", str(iteration))
    cr.memory_embeddings.cache_clear()
    return cr.compute_score(data_sources=[""] * N, solution_strs=ROLLOUTS, ground_truths=[""] * N, extra_infos=[{}] * N), seen


def _unit(*xs):
    v = np.zeros(1536)
    v[: len(xs)] = xs
    return v / np.linalg.norm(v)


def test_reward_table_without_memory(monkeypatch, tmp_path):
    # Format-OK rollouts 0, 2, 4, 5: the two copies of GOOD share a code, OTHER has its own, THIRD has none.
    out, seen = _score(monkeypatch, tmp_path, 1, ["a", "b", None, "a"], [_unit(1), _unit(0, 1), _unit(1)])
    assert seen["sam"] == seen["votes"] == ["What is 2+2?", "other distinct problem text here", "a third problem", "What is 2+2?"]
    for i in (1, 3):  # format failures: R-Zero's value, never sent to the solver, the verifier or SAM
        assert out[i]["format"] == 0.0 and abs(out[i]["score"] - (-1 - 1 / N)) < 1e-12
    assert out[4]["score"] == -10.0 and out[4]["format"] == 1.0 and out[4]["code_ok"] == 0.0
    # min(0.3, 0.7) minus the cluster's share of ALL N rollouts; an empty memory adds nothing.
    assert abs(out[0]["score"] - (0.3 - 2 / N)) < 1e-9 and abs(out[5]["score"] - (0.3 - 2 / N)) < 1e-9
    assert abs(out[2]["score"] - (0.3 - 1 / N)) < 1e-9 and out[2]["p_map"] == 0.0
    # verl needs the same keys on every rollout.
    assert len({tuple(sorted(o)) for o in out}) == 1
    # The step's codes and embeddings are kept for an independent check.
    kept = np.load(tmp_path / "sam_steps" / "step1.npz")
    assert kept["rollout"].tolist() == [0, 2, 5] and json.loads(str(kept["codes"])) == ["a", "b", "a"] and kept["emb"].shape == (3, 1536)


def test_reward_with_memory(monkeypatch, tmp_path):
    # Memory: two questions, e1 and e2. Rollout 0 repeats e1; rollout 2 is orthogonal to both.
    memory_bank.save(str(tmp_path / "memory"), 1, [{"question": "m1"}, {"question": "m2"}], np.stack([_unit(1), _unit(0, 1)]))
    out, _ = _score(monkeypatch, tmp_path, 2, ["a", "b", "c", "d"], [_unit(1), _unit(0, 0, 1), _unit(0, 0, 0, 1), _unit(0, 0, 0, 0, 1)])
    # max cosine 1, mean cosine 0.5: 0.5 * (1 - 0.5) + 0.5 * (0.5 - 0.25) = 0.375
    assert abs(out[0]["p_map"] - 0.375) < 1e-6 and abs(out[0]["max_sim"] - 1) < 1e-6 and abs(out[0]["mean_sim"] - 0.5) < 1e-6
    assert abs(out[0]["score"] - (0.3 - 1 / N - 0.375)) < 1e-6
    assert out[2]["p_map"] == 0.0 and abs(out[2]["score"] - (0.3 - 1 / N)) < 1e-6


def test_missing_memory_stops_the_reward(monkeypatch, tmp_path):
    with pytest.raises(FileNotFoundError):
        _score(monkeypatch, tmp_path, 2, ["a", "b", "c", "d"], [_unit(1), _unit(0, 1), _unit(0, 0, 1), _unit(0, 0, 0, 1)])
