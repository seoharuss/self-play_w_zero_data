"""CPU checks for baseline parity, resume provenance, and the one-job driver."""
import asyncio
import collections
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

import majority_vote as mv
from answer_equiv import _cluster_one, extract_boxed_content


def input_row(i=0):
    return {"id": f"q{i}", "question": f"What is {i}+1?", "validity": "VALID"}


def response_row(answers):
    return {**input_row(), "samples": [
        {"index": i, "response": "unboxed" if a == "None" else f"\\boxed{{{a}}}",
         "boxed_answer": a, "output_tokens": 3, "finish_reason": "stop", "stop_reason": None}
        for i, a in enumerate(answers)
    ]}


class FakeVerifier:
    def __init__(self, urls=None):
        self.stats = collections.Counter()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def equivalent(self, question, a, b):
        self.stats["comparisons"] += 1
        def key(text):
            if text in ("0.5", "\\frac{1}{2}"):
                return "half"
            try:
                return int(text)
            except ValueError:
                return text
        return key(a) == key(b)


@pytest.mark.parametrize("answers", [
    ["1", "01", "+1", "2", "2", "3", "4", "5", "6", "7"],
    ["0.5", "\\frac{1}{2}"] * 5,
    ["None"] * 7 + ["1"] * 3,
    [""] * 2 + ["None"] * 3 + ["2"] * 5,
    ["1"] * 5 + ["2"] * 5,
    ["no solution", "no real solution"] * 5,
    [""] * 10,
])
def test_votes_match_rzero_and_preserve_all_samples(monkeypatch, answers):
    import answer_equiv
    monkeypatch.setattr(answer_equiv, "Verifier", FakeVerifier)
    row = response_row(answers)
    result = asyncio.run(mv.vote_batch([row], ["http://unused"]))[0]
    expected = asyncio.run(_cluster_one(FakeVerifier(), row["question"], [a for a in answers if a]))
    v = result["majority_vote"]
    assert (v["answer"], v["share"], v["denominator"]) == expected
    assert v["challenger_share"] == v["count"] / 10
    assert result["samples"] == row["samples"]
    mv.validate_vote(result)
    if not any(answers):
        assert v["answer"] == "" and not v["rzero_filter_keep"]
    if answers == ["1"] * 5 + ["2"] * 5:
        assert v["answer"] == "1"


def test_empty_boxes_and_missing_boxes_have_different_denominators(monkeypatch):
    import answer_equiv
    monkeypatch.setattr(answer_equiv, "Verifier", FakeVerifier)
    row = response_row([""]*2 + ["None"]*3 + ["2"]*5)
    vote = asyncio.run(mv.vote_batch([row], ["http://unused"]))[0]["majority_vote"]
    assert vote["share"] == 5/8
    assert vote["challenger_share"] == 5/10
    assert vote["missing_boxed_count"] == 3 and vote["empty_boxed_count"] == 2


def test_invalid_or_duplicate_inputs_are_rejected(tmp_path):
    p = tmp_path / "questions.jsonl"
    for rows in ([input_row(), input_row()], [{**input_row(), "validity": "UNCERTAIN"}],
                 [input_row(), {**input_row(), "id": "different"}], []):
        mv.write_jsonl(p, rows)
        with pytest.raises(ValueError):
            mv.questions(p)


def test_same_id_with_changed_question_or_broken_sample_is_rejected(tmp_path):
    p = tmp_path / "batch.jsonl"
    row = response_row(["1"] * 10)
    mv.write_jsonl(p, [row])
    with pytest.raises(ValueError, match="IDs differ"):
        mv.completed(p, [{**input_row(), "question": "changed"}], mv.validate_responses)
    row["samples"][0]["boxed_answer"] = "wrong"
    mv.write_jsonl(p, [row])
    with pytest.raises(ValueError, match="extraction"):
        mv.completed(p, [input_row()], mv.validate_responses)


def prepared(tmp_path, monkeypatch):
    inp = tmp_path / "input.jsonl"
    mv.write_jsonl(inp, [input_row(), input_row(1)])
    out = tmp_path / "run"
    monkeypatch.setattr(mv, "install_missing_pint", lambda *a: None)
    monkeypatch.setattr(mv, "packages", lambda: {"test": "1"})
    monkeypatch.setattr(mv, "resolve_model", lambda repo, *a: {"repo": repo, "path": "unused", "revision": "a"*40})
    monkeypatch.setattr(mv, "check_weights", lambda p: Path(p))
    args = mv.parser().parse_args(["prepare", "--input", str(inp), "--out", str(out), "--batch-size", "1"])
    mv.prepare(args)
    return out


def test_snapshot_is_byte_identical_and_resume_rejects_changes(tmp_path, monkeypatch):
    out = prepared(tmp_path, monkeypatch)
    plan, rows = mv.load_plan(out)
    assert len(rows) == 2
    assert plan["protocol"]["solver_max_model_len"] == 16384
    for name in mv.SHARED:
        assert (out / "source/R-Zero/reward" / name).read_bytes() == (mv.BASELINE / "reward" / name).read_bytes()
    assert plan["protocol"]["sampling"] == {"temperature": 1.0, "top_p": 0.99, "top_k": -1, "max_tokens": 12288}
    frozen = mv.source_directory(out) / "majority_vote.py"
    frozen.write_text(frozen.read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match="Saved code changed"):
        mv.load_plan(out)


def test_generation_records_ten_full_responses_and_reuses_completed_batches(tmp_path, monkeypatch):
    out = prepared(tmp_path, monkeypatch)
    monkeypatch.setenv("SLURM_JOB_ID", "test")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "n0")
    called = []
    params = []
    class Tokenizer:
        eos_token_id = 99
        def apply_chat_template(self, chat, **kwargs):
            assert [m["role"] for m in chat] == ["system", "user"]
            return json.dumps(chat)
        def encode(self, text, **kwargs):
            return list(range(20))
    class Engine:
        def __init__(self, **kwargs):
            assert kwargs["generation_config"] == "vllm" and kwargs["tensor_parallel_size"] == 1
            assert kwargs["max_model_len"] == 16384
        def get_tokenizer(self):
            return Tokenizer()
        def generate(self, prompts, sampling_params, **kwargs):
            called.append(prompts)
            return [SimpleNamespace(outputs=[SimpleNamespace(text=f"proof \\boxed{{{i%2}}}",
                        token_ids=[1,2,3], finish_reason="stop", stop_reason=None) for i in range(10)])
                    for _ in prompts]
    def sampling(**kwargs):
        params.append(kwargs)
        return kwargs
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=sampling))
    mv.generate(out)
    assert len(called) == 2
    assert params[0] == {"n": 10, "temperature": 1.0, "top_p": .99, "top_k": -1,
                         "max_tokens": 12288, "stop_token_ids": [99]}
    rows = mv.read_jsonl(out / "responses.jsonl")
    assert len(rows) == 2 and all(len(r["samples"]) == 10 for r in rows)
    assert all(s["response"].startswith("proof") for r in rows for s in r["samples"])
    mv.generate(out)
    assert len(called) == 2


def test_worker_guard_and_missing_dependency_do_not_run_on_login(monkeypatch, tmp_path):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(ValueError, match="only inside"):
        mv.worker_guard()
    def missing(name):
        raise mv.importlib.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(mv.importlib.metadata, "version", missing)
    with pytest.raises(ValueError, match="Pint is missing"):
        mv.install_missing_pint(tmp_path / "cache", offline=True)
    assert not (tmp_path / "cache").exists()


def test_script_dry_run_does_not_write_or_submit(tmp_path):
    out = tmp_path / "never-created"
    result = subprocess.run(["bash", str(mv.HERE / "run_majority_vote.sh"), "--dry-run", "--out", str(out)],
                            capture_output=True, text=True, check=True)
    assert '"questions": 500' in result.stdout
    assert '"samples_per_question": 10' in result.stdout
    assert not out.exists()
    header = (mv.HERE / "run_majority_vote.sh").read_text()
    assert "#SBATCH --gres=gpu:1" in header and "#SBATCH --export=NONE" in header
    assert "cleanup_between_phases" not in header


def test_single_job_orders_phases_and_resumes_without_restarting_models(tmp_path, monkeypatch):
    import contextlib
    import answer_equiv
    import verifier_client
    out = prepared(tmp_path, monkeypatch)
    monkeypatch.setattr(mv, "HERE", mv.source_directory(out))
    monkeypatch.setenv("SLURM_JOB_ID", "test")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "n0")
    monkeypatch.setattr(mv.signal, "signal", lambda *a: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(device_count=lambda: 1, get_device_name=lambda i: "Mock B200"),
        version=SimpleNamespace(cuda="test")))
    monkeypatch.setattr(mv, "tool_selftest", lambda: None)
    monkeypatch.setattr(mv, "wait_healthy", lambda *a: None)
    monkeypatch.setattr(verifier_client, "selftest", lambda *a: None)
    monkeypatch.setattr(answer_equiv, "Verifier", FakeVerifier)
    class Socket:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def bind(self, *a): pass
        def getsockname(self): return ("127.0.0.1", 18000)
    monkeypatch.setattr(mv, "socket", SimpleNamespace(socket=Socket))
    events = []
    @contextlib.contextmanager
    def fake_child(argv, log):
        if "generate" in argv:
            events.append("solver-start")
            for i, inp in enumerate(mv.questions(out / "questions.jsonl")):
                row = response_row(["1"]*10 if i == 0 else ["1"]*5+["2"]*5)
                row.update(inp)
                mv.write_jsonl(out / "responses" / f"{i:06d}.jsonl", [row])
            yield SimpleNamespace(wait=lambda: 0)
            events.append("solver-exit")
        else:
            assert events[-1] == "solver-exit"
            assert "--served-model-name" in argv
            events.append("verifier-start")
            yield SimpleNamespace()
            events.append("verifier-exit")
    monkeypatch.setattr(mv, "child", fake_child)
    mv.execute(out)
    assert events == ["solver-start", "solver-exit", "verifier-start", "verifier-exit"]
    result = mv.read_jsonl(out / "majority_vote.jsonl")
    assert [r["id"] for r in result] == ["q0", "q1"]
    assert mv.read_json(out / "summary.json")["responses"] == 20
    assert result[1]["majority_vote"]["answer"] == "1"
    before = (out / "majority_vote.jsonl").read_bytes()
    mv.execute(out)
    assert (out / "majority_vote.jsonl").read_bytes() == before
    assert events == ["solver-start", "solver-exit", "verifier-start", "verifier-exit"]


@pytest.mark.parametrize('complete', [True, False])
def test_offline_model_reuses_commit_snapshot_without_main_ref(tmp_path, monkeypatch, complete):
    import huggingface_hub
    repo = 'Qwen/Qwen3-4B-Instruct-2507'
    cache = tmp_path / 'hub'
    revision = 'a' * 40
    model = cache / 'models--Qwen--Qwen3-4B-Instruct-2507' / 'snapshots' / revision
    model.mkdir(parents=True)
    for name in ('config.json', 'tokenizer_config.json'):
        (model / name).write_text('{}')
    if complete:
        (model / 'model.safetensors').write_bytes(b'weight fixture')
    def cache_miss(*args, **kwargs):
        assert kwargs['local_files_only'] is True
        raise FileNotFoundError('No refs/main')
    def no_network(*args, **kwargs):
        raise AssertionError('Offline lookup must never contact the Hub')
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', cache_miss)
    monkeypatch.setattr(huggingface_hub, 'HfApi', no_network)
    if complete:
        assert mv.resolve_model(repo, [cache], offline=True) == {
            'repo': repo, 'path': str(model), 'revision': revision}
    else:
        with pytest.raises(ValueError, match='Model not cached'):
            mv.resolve_model(repo, [cache], offline=True)
