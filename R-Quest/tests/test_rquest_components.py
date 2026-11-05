"""Validity gate, novelty judge logic, Terra replay mixing, and the mixed solver reward."""
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "reward"))
sys.path.insert(0, os.path.join(ROOT, "question_filter"))
import judge_worker  # noqa: E402
import novelty as nv  # noqa: E402
import solver_reward as sr  # noqa: E402
import upload_to_parquet as up  # noqa: E402
import validity as vd  # noqa: E402

# Port checks against the official code, where a checkout of it is available.
OFFICIAL = os.environ.get("RQUEST_OFFICIAL_DIR", "/home/mlilab/R-Quest")
needs_official = pytest.mark.skipif(not os.path.isdir(OFFICIAL), reason="no official R-Quest checkout")


def _votes(invalid, other="\\boxed{3}"):
    return ["\\boxed{INVALID}"] * invalid + [other] * (9 - invalid)


def test_gate_threshold_and_penalty():
    four = vd.evaluate_validity_responses(_votes(4))
    five = vd.evaluate_validity_responses(_votes(5))
    nine = vd.evaluate_validity_responses(_votes(9))
    assert four["validity_decision"] == "VALID" and four["validity_penalty"] == 0.0
    assert five["validity_decision"] == "INVALID" and abs(five["validity_penalty"] - (0.5 - 5 / 9)) < 1e-12
    assert abs(nine["validity_penalty"] + 0.5) < 1e-12


def test_gate_counts_only_the_final_box():
    assert vd.evaluate_validity_responses(["\\boxed{INVALID} then \\boxed{3}"] * 9)["invalid_votes"] == 0
    assert vd.evaluate_validity_responses(["no box at all, INVALID"] * 9)["invalid_votes"] == 0
    assert vd.evaluate_validity_responses(["\\boxed{ invalid }"] * 9)["invalid_votes"] == 9


@pytest.mark.parametrize("answer", ["INVALID", "invalid", " Invalid ", "\\text{INVALID}", "\\text{ invalid }", "\\textbf{INVALID}"])
def test_invalid_spellings(answer):
    assert vd.is_invalid_answer(answer)


@pytest.mark.parametrize("answer", ["3", "\\text{3}", "INVALID question", "\\text{INVALID} 3", "not INVALID", ""])
def test_not_invalid(answer):
    assert not vd.is_invalid_answer(answer)


def test_wrapped_invalid_votes_and_reward():
    assert vd.evaluate_validity_responses(["\\boxed{\\text{INVALID}}"] * 9)["invalid_votes"] == 9
    assert sr.terra_rule("\\text{INVALID}", "INVALID") == 1.0
    assert sr.terra_rule("\\text{INVALID}", "3") == -0.5


def test_gate_needs_nine():
    with pytest.raises(ValueError):
        vd.evaluate_validity_responses(_votes(0)[:8])


@needs_official
def test_validity_prompt_is_the_official_one_and_user_only():
    with open(f"{OFFICIAL}/methods/validity_rl/validity_solver.jinja", encoding="utf-8") as fh:
        official = fh.read()
    chat = vd.validity_chat("  What is {{ 1 }}?  ")
    assert [m["role"] for m in chat] == ["user"]
    # The question is a value, not template source.
    assert chat[0]["content"].startswith("What is {{ 1 }}?\n\nSolve the problem carefully")
    assert chat[0]["content"].endswith(official.strip().split("\n")[-1])


class _Output:
    def __init__(self, text):
        self.text = text


class _Response:
    def __init__(self, texts):
        self.outputs = [_Output(t) for t in texts]


class _Tokenizer:
    def apply_chat_template(self, chat, **kwargs):
        return "|".join(m["role"] + ":" + m["content"] for m in chat)


class _Model:
    def __init__(self):
        self.calls = []

    def generate(self, prompts, params, use_tqdm=True):
        self.calls.append((list(prompts), params))
        if params == "votes":
            return [_Response(_votes(9 if "bad" in p else 1)) for p in prompts]
        return [_Response(["\\boxed{1}", "none"]) for _ in prompts]


def test_math_answers_only_after_the_gate_with_the_plain_prompt():
    model = _Model()
    rows = vd.gated_answers(model, _Tokenizer(), ["good", "bad one"], "votes", "math")
    assert rows[0]["validity_decision"] == "VALID" and rows[0]["results"] == ["1", "None"]
    assert rows[1]["validity_decision"] == "INVALID" and rows[1]["results"] == []
    assert [c[1] for c in model.calls] == ["votes", "math"]
    assert model.calls[1][0] == ["system:" + vd.SOLVER_SYSTEM + "|user:good"]


@needs_official
def test_prompt_and_sampling_match_official():
    src = open(f"{OFFICIAL}/methods/rquest/judge.py", encoding="utf-8").read()
    ns = {}
    exec(src[src.index("PROMPT_TEMPLATE = ("):src.index("def build_prompt")], ns)
    assert nv.PROMPT_TEMPLATE == ns["PROMPT_TEMPLATE"]
    a, b = src.index("def sampling_options"), src.index("def load_generation_config")
    ns = {"Any": object, "STOP_STRINGS": nv.STOP_STRINGS}
    exec(src[a:b], ns)
    assert nv.sampling_options() == ns["sampling_options"](1024, 42)


@needs_official
def test_vote_sampling_matches_official():
    src = open(f"{OFFICIAL}/vllm_service_init/start_vllm_server.py", encoding="utf-8").read()
    block = src[src.index("validity_sample_params = vllm.SamplingParams("):]
    block = block[: block.index(")\nVALIDITY_TEMPLATE")]
    for key, value in vd.VOTE_SAMPLING.items():
        assert f"{key}={value}," in block
    assert "n=9," in block


@needs_official
def test_challenger_prompt_matches_official():
    import importlib.util

    path = os.path.join(ROOT, "data", "build_dummy.py")
    spec = importlib.util.spec_from_file_location("build_dummy", path)
    dummy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dummy)
    src = open(f"{OFFICIAL}/verl/utils/dataset.py", encoding="utf-8").read()
    start = src.index('if "questioner_format" in format_prompt:')
    block = src[src.index("return [", start) + len("return "):]
    block = block[: block.index("\n            ]\n") + len("\n            ]")]
    system, user = eval(block)  # the official literal, read from a trusted local checkout
    assert dummy.SYSTEM_PROMPT == system["content"]
    assert dummy.USER_PROMPT == user["content"]


def test_labels_come_only_from_boxes():
    assert nv.parse_label("so \\boxed{SAME_TYPE}") == "SAME_TYPE"
    assert nv.parse_label("\\boxed{\\text{DIFFERENT}}") == "DIFFERENT"
    assert nv.parse_label("\\boxed{SAME\\_TYPE}") == "SAME_TYPE"
    assert nv.parse_label("they are SAME_TYPE") is None
    assert nv.parse_label("\\boxed{SAME_TYPE} \\boxed{DIFFERENT}") is None


def test_references_match_official_sampling():
    import hashlib
    import random

    candidates = list(range(0, 40, 3))
    refs = nv.sample_references(candidates, 8, 43)
    for c in candidates:
        population = [i for i in candidates if i != c]
        seed = int.from_bytes(hashlib.sha256(f"43:{c}".encode()).digest()[:8], "big")
        assert refs[c] == random.Random(seed).sample(population, 8)
    assert nv.sample_references([1, 2], 8, 43) == {1: [2], 2: [1]}
    assert nv.sample_references([1], 8, 43) == {1: []}


def test_any_same_type_is_not_novel():
    questions = {0: "a", 1: "b", 2: "c", 3: "a"}
    instances, tasks = nv.build_pair_plan(questions, [0, 3], {0: [1, 2], 3: [1]})
    # Candidate 3 repeats candidate 0's question, so its pair is judged only once.
    assert len(instances) == 3 and len(tasks) == 2
    key_ab, key_ac = instances[0].cache_key, instances[1].cache_key
    assert tasks[key_ab]["prompt"] == nv.build_prompt("a", "b")
    out = nv.aggregate_novelty([0, 3], instances, {key_ab: "DIFFERENT", key_ac: "SAME_TYPE"})
    assert out[0]["novelty"] == 0 and out[0]["same_count"] == 1 and out[0]["compared_count"] == 2
    assert out[3]["novelty"] == 1
    # A parse failure is neither same nor different.
    out = nv.aggregate_novelty([0], instances[:2], {key_ab: None, key_ac: "DIFFERENT"})
    assert out[0] == {"same_count": 0, "compared_count": 1, "parse_failure_count": 1, "novelty": 1}


def _worker_script(tmp_path, body):
    path = tmp_path / "worker.py"
    path.write_text(body)
    return str(path)


def _run_fake_judge(monkeypatch, tmp_path, script, timeout=60):
    # run_judge starts judge_worker.py; point it at a stand-in by replacing the file path.
    real_popen = nv.subprocess.Popen

    def popen(cmd, **kwargs):
        return real_popen([cmd[0], script, *cmd[2:]], **kwargs)

    monkeypatch.setattr(nv.subprocess, "Popen", popen)
    monkeypatch.setattr(nv, "JUDGE_TIMEOUT_SECS", timeout)
    tasks = [{"cache_key": str(i), "candidate_index": i, "prompt": "p"} for i in range(2)]
    return nv.run_judge(tasks, "model", ["0", "1"], str(tmp_path), str(tmp_path), 18000)


def test_judge_returns_all_labels(monkeypatch, tmp_path):
    script = _worker_script(tmp_path, """
import json, sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
tasks = [json.loads(line) for line in open(args["--input"])]
with open(args["--output"], "w") as fh:
    for t in tasks:
        fh.write(json.dumps({"cache_key": t["cache_key"], "parsed_label": "DIFFERENT"}) + "\\n")
""")
    assert _run_fake_judge(monkeypatch, tmp_path, script) == {"0": "DIFFERENT", "1": "DIFFERENT"}


def test_judge_failure_does_not_wait_for_a_hung_worker(monkeypatch, tmp_path):
    import time

    script = _worker_script(tmp_path, """
import os, sys, time
if os.environ["CUDA_VISIBLE_DEVICES"] == "1":
    sys.exit(3)
time.sleep(120)
""")
    t0 = time.time()
    with pytest.raises(RuntimeError, match="exit codes"):
        _run_fake_judge(monkeypatch, tmp_path, script)
    assert time.time() - t0 < 30


def test_judge_deadline(monkeypatch, tmp_path):
    script = _worker_script(tmp_path, "import time\ntime.sleep(120)\n")
    with pytest.raises(RuntimeError, match="still running"):
        _run_fake_judge(monkeypatch, tmp_path, script, timeout=1)


def test_shards_keep_candidates_together():
    tasks = [{"cache_key": str(i), "candidate_index": i // 8, "prompt": ""} for i in range(40)]
    shards = nv.shard_by_candidate(tasks, 2)
    assert sum(map(len, shards)) == 40
    seen = [{t["candidate_index"] for t in s} for s in shards]
    assert not seen[0] & seen[1]


def test_judge_retries_failures_once():
    calls = []

    def generate(prompts):
        calls.append(prompts)
        if len(calls) == 1:
            return ["\\boxed{DIFFERENT}", "cut off"]
        return ["still cut off"]

    tasks = [{"cache_key": "x", "prompt": "p1"}, {"cache_key": "y", "prompt": "p2"}]
    labels = judge_worker.generate_with_deferred_retry(tasks, generate)
    assert labels == {"x": "DIFFERENT", "y": None}
    assert calls == [["p1", "p2"], ["p2"]]


def _terra(i, invalid=False):
    base = {"id": f"t{i}", "question": f"terra {i}", "split": "train"}
    if invalid:
        return {**base, "terra_validity": "INVALID", "validity_rl_target": "INVALID"}
    return {**base, "terra_validity": "VALID", "validity_rl_target": str(i), "answer_verified": True, "canonical_final_answer": str(i)}


def _mix(n=18, seed=1):
    rows = [{"question": f"q{i}", "answer": str(i), "score": 0.5} for i in range(n)]
    rows += [{"question": "easy", "answer": "1", "score": 0.9}, {"question": "hard", "answer": "1", "score": 0.2}, {"question": "none", "answer": "None", "score": 0.5}]
    terra = [_terra(i, i % 2 == 0) for i in range(10)]
    return up.build_mixed_rows(rows, terra, 0.25, 0.75, 0.1, seed, "src", "name")


def test_replay_share_and_prompts():
    mixed = _mix()
    self_play = [r for r in mixed if r["extra_info"]["source"] == sr.SELF_PLAY]
    terra = [r for r in mixed if r["extra_info"]["source"] == sr.TERRA]
    assert len(self_play) == 18 and len(terra) == 2  # exactly 10% of 20
    assert {r["extra_info"]["question"] for r in self_play} == {f"q{i}" for i in range(18)}
    assert [m["role"] for m in self_play[0]["prompt"]] == ["system", "user"]
    assert [m["role"] for m in terra[0]["prompt"]] == ["user"] and "INVALID" in terra[0]["prompt"][0]["content"]
    assert terra[0]["extra_info"]["question"].startswith("terra")
    assert sorted(r["extra_info"]["index"] for r in mixed) == list(range(20))
    assert len({tuple(sorted(r["extra_info"])) for r in mixed}) == 1  # one parquet schema


def test_replay_differs_by_seed_and_repeats_with_it():
    def questions(mixed):
        return [r["extra_info"]["question"] for r in mixed]

    assert questions(_mix(seed=1)) == questions(_mix(seed=1))
    assert questions(_mix(seed=1)) != questions(_mix(seed=2))


def test_replay_fills_the_batch_from_116_survivors():
    assert 115 + up.replay_count(115, 0.1) == 127
    assert 116 + up.replay_count(116, 0.1) == 128


def test_replay_needs_enough_rows():
    with pytest.raises(ValueError):
        _mix(n=5)  # 5 rows need floor(5/9) = 0 replay rows
    assert up.replay_count(1023, 0.1) == 113
    with pytest.raises(ValueError):
        up.check_terra_row({**_terra(1), "answer_verified": False})
    with pytest.raises(ValueError):
        up.check_terra_row({**_terra(1), "split": "validation"})
    with pytest.raises(ValueError):
        up.check_terra_row({**_terra(1, True), "validity_rl_target": "3"})


@pytest.mark.parametrize(
    "pred,target,score",
    [
        ("INVALID", "INVALID", 1.0),
        ("invalid", "INVALID", 1.0),
        ("INVALID", "3", -0.5),
        ("3", "INVALID", 0.0),
        ("", "3", -0.1),
        ("", "INVALID", -0.1),
        ("3", "3", None),
    ],
)
def test_terra_table(pred, target, score):
    assert sr.terra_rule(pred, target) == score


def test_mixed_solver_reward(monkeypatch):
    sent = []

    def fake_verify(triples, tag):
        sent.extend(triples)
        return [t[1] == t[2] for t in triples]

    monkeypatch.setattr(sr, "verify_batch", fake_verify)
    self_play = {"source": sr.SELF_PLAY, "question": "s"}
    terra = {"source": sr.TERRA, "question": "t"}
    cases = [
        ("\\boxed{1}", "1", self_play, 1.0),
        ("\\boxed{2}", "1", self_play, 0.0),
        ("no box", "1", self_play, 0.0),  # R-Zero's reward: 0 and no -0.1
        ("\\boxed{INVALID}", "1", self_play, 0.0),  # and no -0.5
        ("\\boxed{1}", "1", terra, 1.0),
        ("\\boxed{2}", "1", terra, 0.0),
        ("no box", "1", terra, -0.1),
        ("\\boxed{INVALID}", "1", terra, -0.5),
        ("\\boxed{INVALID}", "INVALID", terra, 1.0),
        ("\\boxed{1}", "INVALID", terra, 0.0),
    ]
    out = sr.compute_score([""] * len(cases), [c[0] for c in cases], [c[1] for c in cases], [c[2] for c in cases])
    assert [o["score"] for o in out] == [c[3] for c in cases]
    assert len({tuple(sorted(o)) for o in out}) == 1
    # Only what the table cannot decide reaches the verifier.
    assert sent == [("s", "1", "1"), ("s", "2", "1"), ("s", "INVALID", "1"), ("t", "1", "1"), ("t", "2", "1")]


def test_solver_reward_needs_source():
    with pytest.raises(ValueError):
        sr.compute_score([""], ["\\boxed{1}"], ["1"], [{"question": "q"}])
