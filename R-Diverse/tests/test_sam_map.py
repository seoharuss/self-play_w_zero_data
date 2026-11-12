"""SAM, the memory penalty, the memory bank and replay (CPU only: no model is loaded),
and that every file R-Diverse does not change is still R-Zero's."""
import hashlib
import json
import math
import os
import re
import subprocess
import sys

import numpy as np
import pytest

RECIPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RZERO = os.path.join(os.path.dirname(RECIPE), "R-Zero")
sys.path.insert(0, os.path.join(RECIPE, "reward"))
sys.path.insert(0, RECIPE)
import memory_bank  # noqa: E402
import sam  # noqa: E402


def _vec(degrees):
    v = np.zeros(sam.EMBED_DIM)
    v[0], v[1] = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return v


def _at_cosine(c):
    return _vec(math.degrees(math.acos(c)))


# --- prompt and code extraction -------------------------------------------------------
def test_prompt_is_the_supplementary_codes():
    # sha256 of QUESTION_TO_CODE_PROMPT in the supplementary code's utils/prompts.py.
    assert hashlib.sha256(sam.PROMPT.encode("utf-8")).hexdigest() == "a382a126f4ed0b29d669c4e2ab2c5e4007f052504d54c1115734780b2ae22710"
    assert sam.CODER_SAMPLING == {"max_tokens": 1024, "temperature": 0.0, "top_p": 1.0, "stop": ["</CODE>"]}


def test_rendered_prompt():
    # The chat template adds Qwen's default system prompt, as it does in the supplementary code.
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(sam.CODER, local_files_only=True)
    except OSError:
        pytest.skip("the code model is not in the HF cache")
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": sam.PROMPT.format(question="What is 2+2?")}], tokenize=False, add_generation_prompt=True
    )
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == "71c268da735c405811464ed650177b46ed9b382b9fd7f613f90de721c27ad229"
    assert tokenizer.eos_token == "<|im_end|>"


def test_extract_code():
    code = "def solver(n1=5):\n    return n1"
    assert sam.extract_code(f"<CODE>\n{code}\n") == code  # the stop string cut the closing tag
    assert sam.extract_code(f"<CODE>\n{code}\n</CODE> trailing") == code
    assert sam.extract_code(f"text\n```python\n{code}\n```") == code
    assert sam.extract_code("<CODE>\ndef optimizeTeam(n):\n    return n") is None
    assert sam.extract_code("I cannot help with that.") is None
    assert sam.extract_code("") is None


# --- batch penalty --------------------------------------------------------------------
def test_cluster_threshold():
    assert sam.cluster_sizes(np.stack([_vec(0), _at_cosine(0.71)])).tolist() == [2, 2]  # distance 0.29
    assert sam.cluster_sizes(np.stack([_vec(0), _at_cosine(0.69)])).tolist() == [1, 1]  # distance 0.31
    assert sam.cluster_sizes(np.stack([_vec(0)])).tolist() == [1]
    assert sam.cluster_sizes(np.zeros((0, sam.EMBED_DIM))).tolist() == []


def test_clustering_keeps_multiplicity():
    # Average linkage: C is 0.25 from A and 0.61 from B. Ten copies of A pull the average to
    # (10 * 0.25 + 0.61) / 11 = 0.28 and C joins; with one A it is 0.43 and C stays out.
    a, b, c = _vec(0), _at_cosine(0.9), _vec(-math.degrees(math.acos(0.75)))
    assert sam.cluster_sizes(np.stack([a] * 10 + [b, c])).tolist() == [12] * 12
    assert sam.cluster_sizes(np.stack([a, b, c])).tolist() == [2, 2, 1]


# --- memory penalty -------------------------------------------------------------------
def test_map_penalty():
    memory = np.stack([_vec(0), _vec(90), _vec(90)])
    penalty, max_sim, mean_sim = sam.map_penalty(np.stack([_vec(0), _at_cosine(0.6), _vec(180)]), memory)
    # [1, 0, 0]: max 1, mean 1/3 -> 0.5 * 0.5 + 0.5 * (1/3 - 0.25)
    assert abs(penalty[0] - (0.25 + 0.5 * (1 / 3 - 0.25))) < 1e-9 and abs(max_sim[0] - 1) < 1e-9
    # [0.6, 0.8, 0.8]: max 0.8, mean 2.2/3
    assert abs(penalty[1] - (0.5 * 0.3 + 0.5 * (2.2 / 3 - 0.25))) < 1e-9 and abs(mean_sim[1] - 2.2 / 3) < 1e-9
    # Below both thresholds: no penalty.
    assert penalty[2] == 0.0 and max_sim[2] < sam.TAU_MAX
    for out in sam.map_penalty(np.stack([_vec(0)]), np.zeros((0, sam.EMBED_DIM))):
        assert out.tolist() == [0.0]


# --- SAM workers ----------------------------------------------------------------------
def test_no_questions_start_no_worker(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("a worker was started"))
    codes, emb = sam.run_sam([], ["0", "1"], str(tmp_path), str(tmp_path))
    assert codes == [] and emb.shape == (0, sam.EMBED_DIM)


# Stands in for sam_worker.py: question "<words> k" gets a solver returning k, whose
# embedding is the k-th unit vector, so a row that lands in the wrong place shows.
FAKE_WORKER = """
import json, sys, time
import numpy as np
mode, in_path, out_path = sys.argv[1:]
items = json.load(open(in_path))
if any("HANG" in i for i in items):
    time.sleep(60)
if mode == "code":
    json.dump(["no code here" if "FAIL" in q else "<CODE>\\ndef solver():\\n    return " + q.split()[-1] for q in items], open(out_path, "w"))
else:
    emb = np.zeros((len(items), 1536), dtype=np.float32)
    for row, code in enumerate(items):
        emb[row, int(code.split()[-1])] = 1
    np.save(out_path, emb)
sys.exit(3 if any("CRASH" in i for i in items) else 0)
"""


@pytest.fixture
def fake_worker(monkeypatch, tmp_path):
    path = tmp_path / "fake_worker.py"
    path.write_text(FAKE_WORKER)
    monkeypatch.setattr(sam, "WORKER", str(path))
    return lambda questions, gpus: sam.run_sam(questions, gpus, str(tmp_path), str(tmp_path))


@pytest.mark.parametrize("n,gpus", [(1, 2), (3, 4), (7, 2), (50, 4)])
def test_workers_results_keep_the_questions_order(fake_worker, n, gpus):
    questions = [f"{'FAIL' if k % 5 == 3 else 'q'} {k}" for k in range(n)]
    codes, emb = fake_worker(questions, [str(g) for g in range(gpus)])
    assert [None if k % 5 == 3 else f"def solver():\n    return {k}" for k in range(n)] == codes
    assert emb.argmax(axis=1).tolist() == [k for k in range(n) if k % 5 != 3] and emb.shape == (len(emb), sam.EMBED_DIM)


def test_a_failed_or_hung_worker_stops_the_run(fake_worker, monkeypatch):
    with pytest.raises(RuntimeError, match=r"exit codes \[0, 3\]"):
        fake_worker(["q 0", "q 1", "q 2", "CRASH 3"], ["0", "1"])
    monkeypatch.setattr(sam, "PHASE_TIMEOUT_SECS", 1)
    with pytest.raises(RuntimeError, match="timed out"):
        fake_worker(["q 0", "HANG 1"], ["0", "1"])


def test_a_broken_code_model_stops_the_run(fake_worker):
    # More than half and more than 10 without code; a small step with a failure goes on.
    with pytest.raises(RuntimeError, match="only 10 of 30"):
        fake_worker([f"{'q' if k < 10 else 'FAIL'} {k}" for k in range(30)], ["0"])
    assert fake_worker(["FAIL 0", "FAIL 1", "q 2"], ["0"])[0][:2] == [None, None]


def test_cleanup_takes_the_workers_parent():
    script = open(os.path.join(RECIPE, "cleanup_between_phases.sh"), encoding="utf-8").read()
    parent_rx = re.search(r"^PARENT_RX='(.*)'$", script, re.MULTILINE).group(1)
    assert re.search(parent_rx, "/venv/bin/python /repo/R-Diverse/reward/sam_worker.py code in.json out.json")


# --- memory bank and replay -----------------------------------------------------------
def _rows(prefix, n):
    return [{"question": f"{prefix}{i}", "answer": str(i), "score": 0.5, "code": "def solver(): pass"} for i in range(n)]


def _emb(n):
    return np.stack([_vec(i) for i in range(n)])


def test_memory_round_trip_and_rewrite(tmp_path):
    d = str(tmp_path)
    memory_bank.save(d, 1, _rows("a", 3), _emb(3))
    memory_bank.save(d, 2, _rows("b", 2), _emb(2))
    assert memory_bank.load(d, 1)[1].shape == (0, sam.EMBED_DIM)
    rows, emb = memory_bank.load(d, 3)
    assert [r["question"] for r in rows] == ["a0", "a1", "a2", "b0", "b1"] and emb.shape == (5, sam.EMBED_DIM) and emb.dtype == np.float32
    # Running a stage again replaces its file; nothing is appended and other files are untouched.
    before = open(os.path.join(d, "iter1.npz"), "rb").read()
    memory_bank.save(d, 2, _rows("c", 4), _emb(4))
    assert [r["question"] for r in memory_bank.load(d, 3)[0]] == ["a0", "a1", "a2", "c0", "c1", "c2", "c3"]
    assert open(os.path.join(d, "iter1.npz"), "rb").read() == before
    assert sorted(os.listdir(d)) == ["iter1.npz", "iter2.npz"]


def test_memory_refuses_what_would_corrupt_it(tmp_path):
    d = str(tmp_path)
    with pytest.raises(ValueError):
        memory_bank.save(d, 1, _rows("a", 3), _emb(2))
    with pytest.raises(ValueError):
        memory_bank.save(d, 1, [], _emb(0))
    memory_bank.save(d, 2, _rows("b", 2), _emb(2))
    with pytest.raises(FileNotFoundError, match="iteration 1"):  # iteration 3 needs 1 and 2
        memory_bank.load(d, 3)
    np.savez(os.path.join(d, "iter1.npz"), emb=_emb(1), rows=json.dumps(_rows("a", 1)), identity=json.dumps({**sam.IDENTITY, "embedder": "another"}))
    with pytest.raises(ValueError, match="other SAM settings"):
        memory_bank.load(d, 2)


def test_replay(tmp_path, capsys):
    d = str(tmp_path)
    assert memory_bank.replay_rows(d, 1, 1000, 0.3) == []  # nothing to replay, and no file needed
    memory_bank.save(d, 1, _rows("a", 30), _emb(30))
    memory_bank.save(d, 2, _rows("b", 30), _emb(30))
    # floor(n * 0.3 / 0.7): 30% of the mixed data.
    for n, count in ((7, 3), (10, 4), (100, 42), (140, 60)):
        assert len(memory_bank.replay_rows(d, 3, n, 0.3)) == count
    picked = memory_bank.replay_rows(d, 3, 100, 0.3)
    assert picked == memory_bank.replay_rows(d, 3, 100, 0.3) and len({r["question"] for r in picked}) == 42
    assert {r["question"][0] for r in picked} == {"a", "b"}
    # Iteration 2 replays iteration 1 only, never its own questions.
    assert {r["question"][0] for r in memory_bank.replay_rows(d, 2, 50, 0.3)} == {"a"}
    # A memory short of the 60 rows that 140 new ones call for gives all it has, and says so.
    assert "WARNING" not in capsys.readouterr().out
    assert len(memory_bank.replay_rows(d, 2, 140, 0.3)) == 30
    assert "WARNING: short memory, 30 of 30" in capsys.readouterr().out


def test_parquet_mixes_replay_and_keeps_r_zeros_schema(tmp_path):
    import pandas as pd

    filtered = tmp_path / "filtered"
    filtered.mkdir()
    results = [{"question": f"q{i}", "answer": str(i), "score": s, "results": []} for i, s in enumerate([0.2, 0.3, 0.5, 0.7, 0.8, 0.3, 0.4, 0.6, 0.7])]
    results.append({"question": "unlabelled", "answer": "None", "score": 0.5, "results": []})
    (filtered / "exp_0_results.json").write_text(json.dumps(results))
    memory_bank.save(str(tmp_path / "memory"), 1, _rows("old", 10), _emb(10))

    def build(recipe, *extra):
        out = tmp_path / f"{os.path.basename(recipe)}.parquet"
        script = os.path.join(recipe, "question_filter", "upload_to_parquet.py")
        subprocess.run([sys.executable, script, "--in_dir", str(filtered), "--save_name", "exp", "--out_path", str(out), "--min_score", "0.25", "--max_score", "0.75", *extra], check=True)
        return pd.read_parquet(out)

    ours = ("--memory_dir", str(tmp_path / "memory"), "--iteration", "2", "--min_rows")
    # R-Zero's rule: a batch of this iteration's own questions, whatever replay could add.
    with pytest.raises(subprocess.CalledProcessError):
        build(RECIPE, *ours, "8")
    df = build(RECIPE, *ours, "7")
    assert df["data_source"].tolist() == ["rdiverse_self_play"] * 7 + ["rdiverse_replay"] * 3
    questions = [e["question"] for e in df["extra_info"]]
    # 7 questions in [0.25, 0.75] with a label, then floor(7 * 0.3 / 0.7) = 3 replay rows.
    assert questions[:7] == ["q1", "q2", "q3", "q5", "q6", "q7", "q8"] and len(questions) == 10
    assert all(q.startswith("old") for q in questions[7:])
    assert [e["index"] for e in df["extra_info"]] == list(range(10))
    replayed = df.iloc[7]
    assert replayed["reward_model"]["ground_truth"] == replayed["extra_info"]["question"][3:] and replayed["prompt"][1]["content"] == replayed["extra_info"]["question"]

    if os.path.isdir(RZERO):
        ref = build(RZERO)
        assert list(ref.columns) == list(df.columns) and set(ref["extra_info"][0]) == set(df["extra_info"][0])
        assert ref["prompt"][0].tolist() == df["prompt"][0].tolist() and len(ref) == 7


# --- what must stay the same as R-Zero ------------------------------------------------
# Everything else R-Zero has is shared: the trainer call, the solver reward, the format
# check, the prompts, the filter, the verifier and the evaluation.
DIFFERS_FROM_RZERO = {
    "README.md",
    "run_rzero.sh",
    "launchers/common.sh",
    "launchers/launch_rzero_4b.sh",
    "launchers/launch_rzero_8b.sh",
    "challenger_train.sh",
    "solver_train.sh",
    "env_prelude.sh",
    "cleanup_between_phases.sh",
    "setup_env.sh",
    "reward/challenger_reward.py",
    "question_filter/upload_to_parquet.py",
    "tests/test_format_and_penalty.py",
}


def test_shared_files_are_r_zeros():
    if not os.path.isdir(RZERO):
        pytest.skip("no ../R-Zero to compare with")
    # Every file of R-Zero, found without git so that this also runs in a `git archive` snapshot.
    files = [
        os.path.relpath(os.path.join(root, name), RZERO)
        for root, dirs, names in os.walk(RZERO)
        if "__pycache__" not in root
        for name in names
    ]
    differing = [
        f
        for f in files
        if f not in DIFFERS_FROM_RZERO
        and (not os.path.exists(os.path.join(RECIPE, f)) or open(os.path.join(RECIPE, f), "rb").read() != open(os.path.join(RZERO, f), "rb").read())
    ]
    assert len(files) > 40 and differing == []
