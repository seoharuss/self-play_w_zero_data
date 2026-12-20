"""CPU tests: denominator integrity, blind judging, preemption and provenance."""
import json
import os
import tempfile
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

import common
import infer
from judge_prompts import parse_judgment, validity_chat
from metrics import consensus, human_calibration, load_reviews, rate, summarize

GOOD = r"<question>What is 1+1?</question>\boxed{2}"
BAD_LABEL = r"<question>What is 1+1?</question>\boxed{7}"


def question(raw, identifier="q", capped=False):
    return dict(id=identifier, raw_response=raw, seed_group=0, truncated=capped,
                **common.describe_question(raw))


def review_record(verdict, answer="CORRECT"):
    return {"validity": {"judgment": {"verdict": verdict}},
            "answer": {"judgment": {"verdict": answer}}}


@pytest.mark.parametrize("selection,expected", [
    (["all"], {"qwen35-27b", "qwen36-27b", "qwen38-27b", "qwen38-flash-next"}),
    (["qwen3-4b-base"], {"qwen3-4b-base"}),
])
def test_prepare_keeps_untrained_control_explicit(tmp_path, monkeypatch, selection, expected):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    requested = []

    def download(repo, **kwargs):
        requested.append(repo)
        assert kwargs["revision"] == "fixed-revision"
        return str(tmp_path / repo.replace("/", "--"))

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=lambda: SimpleNamespace(model_info=lambda *a, **k: SimpleNamespace(sha="fixed-revision")),
        snapshot_download=download))
    lock = tmp_path / "lock.json"
    infer.main(["prepare", "--models", *selection, "--lock", str(lock),
                "--cache-dir", str(tmp_path / "cache")])
    assert set(common.read_json(lock)) == expected
    assert set(requested) == {infer.MODELS[k]["repo"] for k in expected}


@pytest.mark.parametrize("text,ok", [
    (GOOD, True), (BAD_LABEL, True),  # Label correctness is not format validity.
    (r"<question>x</question>\boxed{\frac{1}{2}}", True),
    (r"<question>x</question>\boxed{final_answer}", False),
    (r"<question>x</question>\boxed{}", False),
    (GOOD + GOOD, False), (r"<question>x</question>\boxed{2", False),
    (r"<question>x</question>", False), (r"</question>x<question>\boxed{1}", False),
])
def test_original_format(text, ok):
    assert common.describe_question(text)["raw_format_ok"] is ok


def test_reasoning_is_only_a_diagnostic():
    raw = r"<think>Try \boxed{3}.</think>" + GOOD
    q = common.describe_question(raw)
    assert not q["raw_format_ok"] and q["final_format_ok"]
    assert q["question"] == "What is 1+1?"
    unfinished = common.describe_question(GOOD, prompt_opens_think=True)
    assert unfinished["question"] is None  # A draft in unfinished thinking is not a final question.
    assert unfinished["reasoning_envelope"] == "unfinished"
    assert common.final_view("draft</think>" + GOOD, True)[0] == GOOD


def test_no_convenient_last_question_or_response_cut():
    assert common.describe_question(GOOD + GOOD)["question"] is None
    assert common.describe_question(GOOD + r" Subproblem 2: \boxed{9}")["final_format_ok"] is False
    assert common.describe_question("<question>Find x.</question>")["question"] == "Find x."


def test_exact_duplicate_hash_preserves_case():
    a = common.describe_question(r"<question>Find x.</question>\boxed{2}")
    b = common.describe_question(r"<question>Find X.</question>\boxed{2}")
    assert a["question_hash"] != b["question_hash"]


def test_metrics_do_not_confuse_format_semantics_label_or_missing():
    rows = [question(GOOD, "1"), question(BAD_LABEL, "2"), question("unparseable", "3", True)]
    r = {"1": review_record("VALID"), "2": review_record("VALID", "INCORRECT")}
    summary = summarize(rows, [r, r])
    assert summary["raw_rzero_format"]["count"] == 2
    s = summary["semantic_consensus"]
    assert s["valid_all_attempts"]["count"] == 2
    assert s["invalid_all_attempts"]["count"] == 0
    assert s["uncertain_all_attempts"]["count"] == 1
    assert s["raw_format_and_valid_and_correct"]["rate"] == 1 / 3
    assert s["answer_incorrect_given_valid_with_label"]["rate"] == 1 / 2
    assert summarize(rows)["semantic_consensus"] is None
    assert summarize(rows, [r])["semantic_consensus"] is None


def test_consensus_disagreement_missing_and_duplicate_denominator():
    assert consensus(["VALID", "INVALID"], "VALID", "INVALID") == "UNCERTAIN"
    assert consensus(["VALID", None], "VALID", "INVALID") == "UNCERTAIN"
    rows = [question(GOOD, "1"), question(GOOD, "2")]
    r = {q["id"]: review_record("VALID") for q in rows}
    report = summarize(rows, [r, r])
    assert report["exact_duplicate_excess"]["rate"] == 0.5
    assert report["semantic_consensus"]["unique_usable_yield"]["rate"] == 0.5
    assert rate(0, 0)["rate"] is None
    lo, hi = rate(50, 100)["wilson95"]
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60


def test_blind_prompt_contains_only_question():
    prompt = validity_chat("Find x.")
    assert json.loads(prompt[1]["content"]) == {"question": "Find x."}
    assert "Qwen" not in prompt[1]["content"]


def test_judge_errors_are_unknown():
    good = dict(verdict="VALID", self_contained=True, consistent=True,
                determinate=True, defects=[], evidence="1+1=2", independent_answer="2")
    assert parse_judgment(json.dumps(good), "validity", "stop")[0] == good
    assert parse_judgment(json.dumps(good), "validity", "length")[0] is None
    assert parse_judgment('not JSON', "validity", "stop")[0] is None
    good["consistent"] = None
    assert parse_judgment(json.dumps(good), "validity", "stop")[0] is None
    invalid = dict(good, verdict="INVALID", defects=["inconsistent_premises"], consistent=False)
    assert parse_judgment(json.dumps(invalid), "validity", "stop")[0] == invalid


def test_manifest_refuses_settings_changes_and_concurrent_writer(tmp_path):
    out = tmp_path / "run"
    with common.experiment(out, {"model": "A"}):
        with pytest.raises(ValueError, match="Another process"):
            with common.experiment(out, {"model": "A"}, resume=True):
                pass
    with pytest.raises(ValueError, match="Output exists"):
        with common.experiment(out, {"model": "A"}):
            pass
    with pytest.raises(ValueError, match="mismatch"):
        with common.experiment(out, {"model": "B"}, resume=True):
            pass
    with common.experiment(out, {"model": "A"}, resume=True):
        pass


class FakeTokenizer:
    eos_token_id = 0

    def apply_chat_template(self, chat, tokenize, add_generation_prompt, **kwargs):
        text = json.dumps(chat)
        if tokenize and kwargs.get("return_dict", True):
            return {"input_ids": list(text.encode())}  # Transformers 5 default
        return list(text.encode()) if tokenize else text


class FakeEngine:
    def __init__(self):
        self.calls = 0

    def get_tokenizer(self):
        return FakeTokenizer()

    def generate(self, prompts, params, use_tqdm):
        self.calls += 1
        assert len({p.seed for p in params}) == len(params)
        return [SimpleNamespace(outputs=[SimpleNamespace(text=GOOD if i == 0 else "bad format",
                    token_ids=[1, 2], finish_reason="stop", stop_reason=None)])
                for i, _ in enumerate(prompts)]


def test_generation_end_to_end_and_resume(tmp_path, monkeypatch):
    engine = FakeEngine()
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    monkeypatch.setattr(infer, "check_environment", lambda: {"vllm": "fake"})
    monkeypatch.setattr(infer, "model_entry", lambda args: {"repo": "test", "gpus": 1})
    monkeypatch.setattr(infer, "make_engine", lambda model, args: engine)
    argv = ["generate", "--model", "test", "--lock", "unused", "--out", str(tmp_path / "run"),
            "--samples-per-seed", "3", "--seeds", "0", "--batch-size", "2"]
    infer.main(argv)
    before = (tmp_path / "run/questions.jsonl").read_bytes()
    assert len(common.read_jsonl(tmp_path / "run/questions.jsonl")) == 3
    assert engine.calls == 2
    infer.main([*argv, "--resume"])
    assert engine.calls == 2
    assert (tmp_path / "run/questions.jsonl").read_bytes() == before
    assert common.read_json(tmp_path / "run/summary.json")["generated"] == 3


@pytest.mark.parametrize("use_local", [False, True])
def test_generation_instruction_source_reaches_engine_and_provenance(tmp_path, monkeypatch, use_local):
    import instruction
    monkeypatch.setattr(instruction, "CHALLENGER_SYSTEM", "Experiment-only system instruction")
    monkeypatch.setattr(instruction, "CHALLENGER_USER", "Experiment-only user instruction")
    expected = instruction.challenger_chat() if use_local else common.challenger_chat()
    engine = FakeEngine()
    original = engine.generate

    def capture(prompts, params, use_tqdm):
        for prompt in prompts:
            assert json.loads(bytes(prompt["prompt_token_ids"]).decode()) == expected
        return original(prompts, params, use_tqdm)

    def wrong_source():
        raise AssertionError("Generation used the unselected instruction source")

    monkeypatch.setattr(engine, "generate", capture)
    if use_local:
        monkeypatch.setattr(infer, "challenger_chat", wrong_source)
    else:
        monkeypatch.setattr(instruction, "challenger_chat", wrong_source)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    monkeypatch.setattr(infer, "check_environment", lambda: {"vllm": "fake"})
    monkeypatch.setattr(infer, "model_entry", lambda args: {"repo": "test", "gpus": 1})
    monkeypatch.setattr(infer, "make_engine", lambda model, args: engine)
    out = tmp_path / "run"
    argv = ["generate", "--model", "test", "--lock", "unused", "--out", str(out),
            "--samples-per-seed", "1", "--seeds", "0"]
    if use_local:
        argv.extend(["--instruction-source", "local"])
    infer.main(argv)
    spec = common.read_json(out / "manifest.json")
    assert spec["instruction_source"] == ("local" if use_local else "rzero")
    assert spec["messages"] == common.read_json(out / "prompt.json")["messages"] == expected
    assert "inki-server/question_validity_inference/instruction.py" in spec["sources"]
    if use_local:
        monkeypatch.setattr(instruction, "CHALLENGER_SYSTEM", "Changed instruction")
        with pytest.raises(ValueError, match="Resume manifest mismatch"):
            infer.main([*argv, "--resume"])


def test_partial_batch_resume(tmp_path, monkeypatch):
    engine = FakeEngine()
    original = engine.generate

    def fail_second(*args, **kwargs):
        if engine.calls == 1:
            engine.calls += 1
            raise RuntimeError("simulated preemption")
        return original(*args, **kwargs)

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    monkeypatch.setattr(engine, "generate", fail_second)
    args = SimpleNamespace(batch_size=1, thinking="native", max_tokens=16, max_model_len=10000,
                           temperature=1.0, top_p=0.99)
    tasks = [{"id": str(i), "seed": i, "chat": validity_chat("Find x.")} for i in range(2)]
    with pytest.raises(RuntimeError, match="preemption"):
        infer.batches(engine, tasks, tmp_path, args)
    assert (tmp_path / "00000000.jsonl").exists()
    assert not (tmp_path / "00000001.jsonl").exists()
    rows = infer.batches(engine, tasks, tmp_path, args)
    assert len(rows) == 2 and engine.calls == 3


def test_context_is_not_silently_truncated(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    args = SimpleNamespace(batch_size=1, thinking="native", max_tokens=16, max_model_len=17)
    task = {"id": "q", "seed": 0, "chat": validity_chat("Find x.")}
    with pytest.raises(ValueError, match="no silent truncation"):
        infer.batches(FakeEngine(), [task], tmp_path / "shards", args)


def test_two_pass_judge_end_to_end(tmp_path, monkeypatch):
    seen = []

    class Reviewer(FakeEngine):
        def generate(self, prompts, params, use_tqdm):
            outputs = []
            for prompt in prompts:
                chat = json.loads(bytes(prompt["prompt_token_ids"]).decode())
                data = json.loads(chat[1]["content"])
                seen.append(data)
                if "proposed_answer" not in data:
                    assert set(data) == {"question"}
                    result = dict(verdict="VALID", self_contained=True, consistent=True,
                                  determinate=True, defects=[], evidence="1+1=2", independent_answer="2")
                else:
                    result = {"verdict": "CORRECT" if data["proposed_answer"] == "2" else "INCORRECT",
                              "evidence": "1+1=2"}
                outputs.append(SimpleNamespace(outputs=[SimpleNamespace(text=json.dumps(result),
                    token_ids=[1, 2], finish_reason="stop", stop_reason=None)]))
            return outputs

    source = tmp_path / "generation"
    rows = [question(GOOD, "1"), question(BAD_LABEL, "2"), question("bad", "3")]
    common.write_jsonl(source / "questions.jsonl", rows)
    common.write_json(source / "manifest.json", {"generation": "test"})
    common.write_json(source / "complete.json", {"count": 3, "questions_sha256": common.file_hash(source / "questions.jsonl")})
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    monkeypatch.setattr(infer, "check_environment", lambda: {"vllm": "fake"})
    monkeypatch.setattr(infer, "model_entry", lambda args: {"repo": "test", "gpus": 1})
    monkeypatch.setattr(infer, "make_engine", lambda model, args: Reviewer())
    infer.main(["judge", "--model", "reviewer", "--lock", "unused", "--reviewer", "r1",
                "--questions", str(source / "questions.jsonl"), "--out", str(tmp_path / "review")])
    judged = common.read_jsonl(tmp_path / "review/judgments.jsonl")
    assert len(seen) == 4
    assert all("proposed_answer" not in s for s in seen[:2])
    assert judged[0]["answer"]["judgment"]["verdict"] == "CORRECT"
    assert judged[1]["answer"]["judgment"]["verdict"] == "INCORRECT"
    assert judged[2]["validity"] is None


def test_native_think_prefix_is_not_affected_by_question_text():
    class Tokenizer(FakeTokenizer):
        def apply_chat_template(self, chat, tokenize, add_generation_prompt, **kwargs):
            text = 'user: </think> adversarial text; assistant: <think>\n'
            return list(text.encode()) if tokenize else text
    assert infer.render(Tokenizer(), validity_chat("</think>"), "native")[2] is True


def test_review_provenance_rejects_other_questions(tmp_path):
    questions = tmp_path / "questions.jsonl"
    common.write_jsonl(questions, [question(GOOD)])
    review = tmp_path / "review"
    common.write_json(review / "manifest.json", {"questions_sha256": "wrong"})
    with pytest.raises(ValueError, match="different questions"):
        load_reviews(common.read_jsonl(questions), questions, [review])


def test_human_invalid_recall_includes_abstention(tmp_path):
    rows = [question(GOOD, "1"), question(GOOD, "2")]
    reviews = [{"1": review_record("INVALID"), "2": review_record("UNCERTAIN")}] * 2
    csv = tmp_path / "human.csv"
    csv.write_text("id,question,validity,evidence\n1,What is 1+1?,INVALID,witness\n2,What is 1+1?,INVALID,witness\n")
    report = human_calibration(rows, reviews, csv)
    assert report["invalid_recall_including_abstentions"]["rate"] == 0.5


@pytest.mark.parametrize("model", list(infer.MODELS))
def test_job_script_dry_run_is_single_model_without_writes(tmp_path, monkeypatch, model):
    script = Path(__file__).with_name("run_question_validity.sh")
    out = tmp_path / "run with spaces"
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setenv("QV_ENV", sys.prefix)
    result = subprocess.run(["bash", str(script), "--dry-run", model, str(out),
                             "--", "--seeds", "9", "--samples-per-seed", "4"],
                            cwd=tmp_path, text=True, capture_output=True, check=True)
    plan, _ = json.JSONDecoder().raw_decode(result.stdout)
    assert plan["model"] == model
    args = infer.parser().parse_args(plan["argv"])
    assert args.seeds == [9] and args.samples_per_seed == 4
    assert args.thinking == "native" and args.tp is None
    assert args.instruction_source == "local"
    assert plan["env"] == sys.prefix
    commands = [line for line in result.stdout.splitlines() if line.startswith("sbatch ")]
    assert len(commands) == 1 and "--export=NONE" in commands[0]
    assert "--gres=" not in commands[0]  # Resources are read from the script header.
    assert "#SBATCH --gres=gpu:1" in result.stdout
    assert "#SBATCH --cpus-per-gpu=8" in result.stdout
    assert "#SBATCH --mem=128G" in result.stdout
    assert not out.exists()


def fake_model_lock(tmp_path):
    weights = tmp_path / "model"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    (weights / "model.safetensors").write_bytes(b"test-only; never load on a GPU")
    lock = tmp_path / "models.lock.json"
    common.write_json(lock, {"qwen35-27b": dict(infer.MODELS["qwen35-27b"],
                                              path=str(weights), revision="test")})
    return lock


def test_snapshot_is_self_contained(tmp_path):
    from runtime import snapshot
    target = snapshot(tmp_path)
    assert target.joinpath("infer.py").is_file()
    assert target.joinpath("run_question_validity.sh").is_file()
    assert target.joinpath("instruction.py").read_bytes() == Path(__file__).with_name("instruction.py").read_bytes()
    assert not target.joinpath("job.sbatch").exists()
    assert target.parents[1].joinpath("reward/prompts.py").read_bytes() == common.BASELINE.joinpath("reward/prompts.py").read_bytes()
    result = subprocess.run([sys.executable, str(target / "infer.py"), "--help"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_runtime_prepares_and_resumes_saved_protocol(tmp_path, monkeypatch):
    import runtime
    monkeypatch.setattr(runtime, "check_environment", lambda: {})
    lock = fake_model_lock(tmp_path)
    out = tmp_path / "run"
    runtime.main(["--out", str(out), "--lock", str(lock), "--", "--seeds", "7", "--samples-per-seed", "3"])
    before = (out / "plan.json").read_bytes()
    assert common.read_json(out / "models.lock.json") == common.read_json(lock)
    assert runtime.source_dir(out).joinpath("runtime.py").is_file()
    runtime.main(["--out", str(out), "--resume"])
    assert (out / "plan.json").read_bytes() == before
    with pytest.raises(ValueError, match="overrides are not allowed"):
        runtime.main(["--out", str(out), "--resume", "--", "--samples-per-seed", "5"])
    with pytest.raises(ValueError, match="new output directory"):
        runtime.main(["--out", str(out), "--lock", str(lock)])


@pytest.mark.parametrize("extra", [["--tp", "2"], ["--out", "wrong"], ["--resume"],
                                   ["--samples-per-seed", "0"]])
def test_runtime_rejects_overrides_and_bad_protocol_before_writing(tmp_path, extra):
    import runtime
    out = tmp_path / "run"
    with pytest.raises(ValueError):
        runtime.main(["--out", str(out), "--dry-run", "--", *extra])
    assert not out.exists()


def test_worker_uses_allocated_gpu_count_for_tp_and_preserves_resume(tmp_path, monkeypatch):
    import runtime
    out = tmp_path / "run"
    common.write_json(out / "plan.json", {"env": sys.prefix, "model": "qwen35-27b", "argv": [
        "generate", "--model", "qwen35-27b", "--lock", str(out / "models.lock.json"),
        "--out", str(out / "data")]})
    common.write_json(out / "data/manifest.json", {"existing": "run"})
    monkeypatch.setenv("SLURM_JOB_ID", "test-123")
    monkeypatch.setenv("SLURM_NNODES", "1")
    monkeypatch.setattr(runtime, "HERE", runtime.source_dir(out))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(device_count=lambda: 2, get_device_name=lambda i: f"fake-B200-{i}"),
        version=SimpleNamespace(cuda="test")))
    monkeypatch.setattr(runtime.importlib.metadata, "distributions", lambda: [])
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda *a, **kw: "test-driver")
    seen = []
    monkeypatch.setattr(runtime, "infer_main", lambda argv: seen.append(argv))
    runtime.execute(out)
    args = infer.parser().parse_args(seen[0])
    assert args.tp == 2 and args.resume
    recorded = common.read_json(out / "environment-test-123.json")
    assert recorded["tensor_parallel_size"] == 2
    monkeypatch.delenv("SLURM_JOB_ID")
    with pytest.raises(ValueError, match="Slurm worker"):
        runtime.execute(out)


def test_bash_entry_submits_only_frozen_script_via_mock(tmp_path, monkeypatch):
    # A workspace-local executable also works on hosts where /tmp is noexec.
    root = Path(__file__).resolve().parent
    out = tmp_path / "run with spaces"
    receipt = tmp_path / "mock-sbatch.json"
    lock = fake_model_lock(tmp_path)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setenv("QV_ENV", sys.prefix)
    monkeypatch.setenv("QV_MODEL_LOCK", str(lock))
    monkeypatch.setenv("QV_TEST_RECEIPT", str(receipt))
    with tempfile.TemporaryDirectory(prefix=".test-sbatch-", dir=root) as directory:
        stub = Path(directory) / "sbatch"
        stub.write_text(f"#!{sys.executable}\n" +
                        "import json, os, sys\nfrom pathlib import Path\n" +
                        "Path(os.environ['QV_TEST_RECEIPT']).write_text(json.dumps(sys.argv[1:]))\n")
        stub.chmod(0o755)
        monkeypatch.setenv("PATH", directory + os.pathsep + os.environ["PATH"])
        result = subprocess.run(["bash", str(root / "run_question_validity.sh"), "qwen35-27b", str(out),
                                 "--", "--samples-per-seed", "4"], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    argv = common.read_json(receipt)
    frozen = out / "source/R-Zero/inki-server/question_validity_inference/run_question_validity.sh"
    assert argv == ["--export=NONE", str(frozen), "--run", str(out)]
    assert frozen.read_bytes() == (root / "run_question_validity.sh").read_bytes()
    assert (out / "plan.json").is_file()
    assert not (out / "data").exists()  # No GPU execution on login.


def test_direct_sbatch_spooled_entry_runs_snapshot_without_resubmission(tmp_path, monkeypatch):
    # Simulate Slurm's spooled script and worker environment, with no GPU code.
    root = Path(__file__).resolve().parent
    source = tmp_path / "checkout"
    source.mkdir()
    script_text = (root / "run_question_validity.sh").read_text().replace(
        f"QV_SOURCE_DIR={root}", f"QV_SOURCE_DIR='{source}'")
    (source / "run_question_validity.sh").write_text(script_text)
    (source / "environment.sh").write_text(f"export QV_ENV='{sys.prefix}'\n")
    (source / "runtime.py").write_text('''import json, sys
from pathlib import Path
import shutil
args = sys.argv[1:]
out = Path(args[args.index('--out') + 1])
if '--execute' in args:
    (out / 'worker.json').write_text(json.dumps({'file': __file__, 'args': args}))
else:
    target = out / 'source/R-Zero/inki-server/question_validity_inference'
    target.mkdir(parents=True)
    for name in ('run_question_validity.sh', 'environment.sh', 'runtime.py'):
        shutil.copy2(Path(__file__).parent / name, target / name)
    (out / 'plan.json').write_text(json.dumps({'env': sys.prefix, 'args': args}))
    print(out)
''')
    spooled = tmp_path / "slurm_script"
    spooled.write_text(script_text)
    out = tmp_path / "run"
    job_id = f"test-{os.getpid()}-{tmp_path.name}"
    monkeypatch.setenv("SLURM_JOB_ID", job_id)
    monkeypatch.setenv("QV_ENV", sys.prefix)
    import shutil
    try:
        result = subprocess.run(["bash", str(spooled), "qwen38-flash-next", str(out),
                                 "--", "--samples-per-seed", "4"],
                                cwd=tmp_path, text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        worker = common.read_json(out / "worker.json")
        assert worker["file"] == str(out / "source/R-Zero/inki-server/question_validity_inference/runtime.py")
        assert worker["args"] == ["--execute", "--out", str(out)]
        plan = common.read_json(out / "plan.json")
        assert plan["args"][plan["args"].index("--model") + 1] == "qwen38-flash-next"
    finally:
        shutil.rmtree(Path("/tmp") / f"qvalid-{job_id}", ignore_errors=True)
