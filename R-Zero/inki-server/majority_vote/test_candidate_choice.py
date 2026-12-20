"""CPU checks for blinded candidate choice, strict parsing and agreement denominators."""
import asyncio
import collections
import contextlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import candidate_choice as cc
import majority_vote as mv


def vote_row(i, answers, majority, count):
    row = {"id": f"q{i}", "question": f"Question {i}?", "validity": "VALID",
           "samples": [{"index": n, "response": "unboxed" if a == "None" else f"\\boxed{{{a}}}",
                        "boxed_answer": a} for n, a in enumerate(answers)]}
    return mv.vote_record(row, (majority, count / 10, 10))


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    source = tmp_path / "old"
    source.mkdir()
    rows = [vote_row(0, ["7"] * 7 + ["1"] * 2 + ["0"], "7", 7),
            vote_row(1, ["5"] * 10, "5", 10),
            vote_row(2, ["0.5", "\\frac{1}{2}"] * 5, "0.5", 10),
            vote_row(3, ["None"] * 7 + ["2"] * 3, "None", 7),
            vote_row(4, ["None"] * 10, "None", 10),
            vote_row(5, ["8"] * 5 + ["9"] * 5, "8", 5)]
    monkeypatch.setattr(mv, "packages", lambda: {"test": "1"})
    monkeypatch.setattr(mv, "check_weights", lambda path: Path(path))
    old = {"env": sys.prefix, "packages": mv.packages(), "models": {
        role: {"repo": repo, "path": "unused", "revision": "a" * 40} for role, repo in mv.REPOS.items()},
        "protocol": mv.protocol(0, 16), "source_hashes": mv.snapshot(source)}
    mv.write_jsonl(source / "majority_vote.jsonl", rows)
    mv.write_json(source / "plan.json", old)
    mv.write_json(source / "summary.json", {"questions": len(rows),
        "output_sha256": mv.digest(source / "majority_vote.jsonl")})
    out = tmp_path / "new"
    cc.prepare(cc.parser().parse_args(["prepare", "--source", str(source), "--out", str(out), "--batch-size", "2"]))
    return out


def test_dedup_is_blinded_deterministic_and_retains_each_distinct_answer():
    row = vote_row(0, ["7"] * 7 + ["1"] * 2 + ["0"], "7", 7)
    cs = cc.candidates_from(row, 123)
    assert {c["answer"] for c in cs} == {"7", "1", "0"}
    assert cs == cc.candidates_from(row, 123)
    assert [c["label"] for c in cs] == ["A", "B", "C"]
    row["candidates"] = cs
    messages = cc.chat(row, {"system_prompt": cc.SYSTEM, "user_template": cc.USER_TEMPLATE})
    assert [m["role"] for m in messages] == ["system", "user"]
    text = json.dumps(messages)
    for private in ("majority_vote", "samples", "boxed_answer", "count", "share", "validity", "q0"):
        assert private not in text
    missing = vote_row(1, ["None"] * 9 + ["2"], "None", 9)
    assert cc.candidates_from(missing, 0) == [{"label": "A", "answer": "2"}]


@pytest.mark.parametrize("text,expected", [
    ("Reasoning. <choice>A</choice>", ("A", "7")),
    ("<choice> b </choice>", ("B", "1")),
    ("I choose A", (None, None)),
    ("<choice>C</choice>", (None, None)),
    ("<choice>7</choice>", (None, None)),
    ("<choice>A</choice> then <choice>B</choice>", (None, None)),
    ("<choice>A</choice> <choice>bad</choice>", (None, None)),
])
def test_strict_choice_parser(text, expected):
    assert cc.parse_choice(text, [{"label": "A", "answer": "7"}, {"label": "B", "answer": "1"}]) == expected


def test_frozen_settings_and_saved_data_are_checked(prepared):
    plan, rows, refs = cc.load_plan(prepared)
    assert len(rows) == 6 and sum(r["comparison_eligible"] for r in refs) == 4
    assert plan["protocol"]["sampling"] == {"temperature": 1., "top_p": .99, "top_k": -1, "max_tokens": 12288}
    assert plan["protocol"]["responses_per_question"] == 1
    old = Path(plan["source_run"])
    for name in mv.SHARED:
        relative = "source/R-Zero/reward/" + name
        assert (prepared / relative).read_bytes() == (old / relative).read_bytes()
    p = prepared / "references.jsonl"
    p.write_text(p.read_text() + "\n")
    with pytest.raises(ValueError, match="Saved input changed"):
        cc.load_plan(prepared)


class FakeVerifier:
    def __init__(self, urls): self.stats = collections.Counter()
    async def __aenter__(self): return self
    async def __aexit__(self, *args): pass
    async def equivalent(self, question, a, b):
        self.stats["compared"] += 1
        return {a, b} <= {"0.5", "\\frac{1}{2}"}


def fake_engine(monkeypatch, calls):
    class Tokenizer:
        eos_token_id = 99
        def apply_chat_template(self, messages, **kwargs): return json.dumps(messages)
        def encode(self, text, **kwargs): return [1] * 50
    class Engine:
        def __init__(self, **kwargs):
            assert kwargs["max_model_len"] == 16384 and kwargs["generation_config"] == "vllm"
        def get_tokenizer(self): return Tokenizer()
        def generate(self, prompts, sampling_params, **kwargs):
            calls.extend(prompts)
            assert sampling_params == {"n": 1, "temperature": 1., "top_p": .99, "top_k": -1,
                                       "max_tokens": 12288, "stop_token_ids": [99]}
            outputs = []
            for prompt in prompts:
                user = json.loads(prompt)[1]["content"]
                candidates = json.loads(user.split("Candidate answers (JSON):\n")[1].split("\n\n")[0])
                target = "7" if "Question 0?" in user else ("\\frac{1}{2}" if "Question 2?" in user else candidates[0]["answer"])
                label = next(c["label"] for c in candidates if c["answer"] == target)
                text = "no tag" if "Question 5?" in user else f"Reasoning. <choice>{label}</choice>"
                outputs.append(SimpleNamespace(outputs=[SimpleNamespace(text=text, token_ids=[1, 2],
                                                finish_reason="stop", stop_reason=None)]))
            return outputs
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=lambda **kw: kw))


def test_single_job_generation_comparison_and_resume(prepared, monkeypatch):
    import answer_equiv
    import verifier_client
    calls, events = [], []
    monkeypatch.setattr(cc, "HERE", mv.source_directory(prepared))
    monkeypatch.setenv("SLURM_JOB_ID", "test")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "n0")
    monkeypatch.setattr(cc.signal, "signal", lambda *a: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(
        device_count=lambda: 1, get_device_name=lambda i: "B200"), version=SimpleNamespace(cuda="test")))
    monkeypatch.setattr(mv, "tool_selftest", lambda: None)
    monkeypatch.setattr(mv, "wait_healthy", lambda *a: None)
    monkeypatch.setattr(verifier_client, "selftest", lambda *a: None)
    monkeypatch.setattr(answer_equiv, "Verifier", FakeVerifier)
    fake_engine(monkeypatch, calls)
    @contextlib.contextmanager
    def child(argv, log):
        if "generate" in argv:
            events.append("solver-start")
            cc.generate(prepared)
            yield SimpleNamespace(wait=lambda: 0)
            events.append("solver-exit")
        else:
            assert events[-1] == "solver-exit"
            events.append("verifier-start")
            yield SimpleNamespace()
            events.append("verifier-exit")
    monkeypatch.setattr(mv, "child", child)
    cc.execute(prepared)
    assert events == ["solver-start", "solver-exit", "verifier-start", "verifier-exit"]
    assert len(calls) == 5  # all-UNPARSED row gets no invented model response
    rows = mv.read_jsonl(prepared / "candidate_choice.jsonl")
    assert rows[2]["exact_match"] is False and rows[2]["rzero_equivalent_match"] is True
    assert rows[3]["exact_match"] is None and rows[4]["selection"]["status"] == "no_candidates"
    assert rows[5]["selection"]["status"] == "invalid_selection" and rows[5]["exact_match"] is False
    summary = mv.read_json(prepared / "summary.json")
    assert summary["all"]["comparable_questions"] == 4
    assert summary["all"]["exact_agreement"] == .5
    assert summary["all"]["rzero_equivalent_agreement"] == .75
    assert summary["multiple_candidates"]["comparable_questions"] == 3
    before = (prepared / "candidate_choice.jsonl").read_bytes()
    cc.execute(prepared)
    assert (prepared / "candidate_choice.jsonl").read_bytes() == before
    assert len(calls) == 5 and len(events) == 4


def test_changed_source_and_dry_run(prepared, tmp_path):
    source = Path(mv.read_json(prepared / "plan.json")["source_run"])
    out = tmp_path / "dry"
    cc.prepare(cc.parser().parse_args(["prepare", "--source", str(source), "--out", str(out), "--dry-run"]))
    assert not out.exists()
    with (source / "majority_vote.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="differs from its completed summary"):
        cc.prepare(cc.parser().parse_args(["prepare", "--source", str(source), "--out", str(out)]))


def test_shell_dry_run_does_not_submit_or_write(tmp_path):
    out = tmp_path / "absent"
    result = subprocess.run(["bash", str(cc.HERE / "run_candidate_choice.sh"), "--dry-run", "--out", str(out)],
                            capture_output=True, text=True, check=True)
    assert '"questions": 500' in result.stdout and '"comparable_questions": 493' in result.stdout
    assert not out.exists()
    script = (cc.HERE / "run_candidate_choice.sh").read_text()
    assert "#SBATCH --gres=gpu:1" in script and "#SBATCH --export=NONE" in script
    assert "cleanup_between_phases" not in script
