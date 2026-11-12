"""Benchmark grading: math_verify first, CoSineVerifier only on the answers it rejects."""

import json
import os
import sys

RECIPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RECIPE, "evaluate"))
import grade_responses as gr  # noqa: E402


def test_rule_accepts_equivalent_forms_only():
    assert gr.rule_grades([("\\frac{1}{2}", "0.5"), ("3", "4"), ("1+x", "x+1"), ("not math", "4")]) == [True, False, True, False]


def test_verifier_sees_only_what_the_rule_rejects(tmp_path, monkeypatch):
    seen = []

    def fake_verify_batch(triples, tag, stats):
        seen.extend(triples)
        stats["no_verdict"] += 1
        return [pred == "four" for _, pred, _ in triples]

    monkeypatch.setattr(gr, "verify_batch", fake_verify_batch)
    raws = ["so \\boxed{4}", "\\boxed{four}", "\\boxed{5}", "the answer is 4", "first \\boxed{4}, then \\boxed{5}", "\\boxed{4"]
    in_path, out_path = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    in_path.write_text("".join(json.dumps({"question": f"q{i}", "ground_truth": "4", "raw": raw}) + "\n" for i, raw in enumerate(raws)))

    summary = gr.grade_dataset(str(in_path), str(out_path))

    graded = [json.loads(line) for line in out_path.read_text().splitlines()]
    assert [r["grade"] for r in graded] == ["rule", "verifier", "wrong", "no_boxed", "wrong", "no_boxed"]
    assert [r["final_score"] for r in graded] == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    # Only the last box counts, and an answer the rule accepts never reaches the model.
    assert seen == [("q1", "four", "4"), ("q2", "5", "4"), ("q4", "5", "4")]
    assert summary == {
        "n": 6, "rule_correct": 1, "verifier_correct": 1, "no_boxed": 2, "no_verdict": 1,
        "final_correct": 2, "final_pct": 100.0 * 2 / 6,
    }


def test_a_broken_rule_stage_stops_the_grading(monkeypatch):
    # verl's scorer reports every failure as 0.0.
    monkeypatch.setattr(gr.math_verify, "compute_score", lambda answer, ground_truth: 0.0)
    try:
        gr.rule_grades([("4", "4")])
    except RuntimeError as exc:
        assert "process pool is broken" in str(exc)
    else:
        raise AssertionError("a rule stage that rejects everything went unnoticed")
