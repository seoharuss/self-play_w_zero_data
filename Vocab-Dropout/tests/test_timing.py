"""Timing records and the per-iteration wandb merge."""
import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "reward"))
import merge_iteration_wandb as mw  # noqa: E402
import rzero_timing as rt  # noqa: E402


def _rows(path):
    return [json.loads(line) for line in open(path)]


def test_record_and_timed(monkeypatch, tmp_path):
    path = tmp_path / "t.jsonl"
    monkeypatch.setenv("RZERO_TIMING_FILE", str(path))
    monkeypatch.setenv("RZERO_TIMING_STAGE", "filter")
    rt.record("x", 1.23456, shard="2")
    with rt.timed("y"):
        pass
    a, b = _rows(path)
    assert a == {"stage": "filter", "name": "x", "secs": 1.235, "shard": "2"}
    assert b["name"] == "y" and "shard" not in b


def test_timed_records_failures_too(monkeypatch, tmp_path):
    path = tmp_path / "t.jsonl"
    monkeypatch.setenv("RZERO_TIMING_FILE", str(path))
    try:
        with rt.timed("boom"):
            raise RuntimeError
    except RuntimeError:
        pass
    assert _rows(path)[0]["name"] == "boom"


def test_recording_never_breaks_training(monkeypatch, tmp_path):
    monkeypatch.setenv("RZERO_TIMING_FILE", str(tmp_path / "no" / "such" / "dir" / "t.jsonl"))
    rt.record("x", 1.0)
    monkeypatch.delenv("RZERO_TIMING_FILE")
    rt.record("x", 1.0)


def test_shell_helper(tmp_path):
    path = tmp_path / "t.jsonl"
    prelude = os.path.join(ROOT, "env_prelude.sh")
    # Under the scripts' strict mode; only the helper is taken from the prelude.
    script = f"""
set -euo pipefail
source <(sed -n '/^timing_record() {{/,/^}}/p' {prelude})
export RZERO_TIMING_FILE={path} RZERO_TIMING_STAGE=solver
timing_record trainer 30
unset RZERO_TIMING_FILE
timing_record ignored 1
export RZERO_TIMING_FILE=/no/such/dir/t.jsonl
timing_record lost 1
"""
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    assert _rows(path) == [{"stage": "solver", "name": "trainer", "secs": 30}]


LOG = (
    "noise before\n"
    "\x1b[36m(TaskRunner pid=9)\x1b[0m step:1 - actor/entropy:1.5 - critic/rewards/mean:-0.25 - timing_s/gen:12.5 - note:abc\n"
    "(TaskRunner pid=9) 'Final validation metrics: None'\n"
    "(TaskRunner pid=9) step:2 - actor/entropy:1.25 - actor/lr:1e-06\n"
)


def test_parse_trainer_log(tmp_path):
    path = tmp_path / "x.log"
    path.write_text(LOG)
    steps = mw.parse_trainer_log(str(path))
    assert steps[1] == {"actor/entropy": 1.5, "critic/rewards/mean": -0.25, "timing_s/gen": 12.5}
    assert steps[2] == {"actor/entropy": 1.25, "actor/lr": 1e-06}
    assert mw.parse_trainer_log(str(tmp_path / "missing.log")) == {}


def _t(stage, name, secs, shard=None):
    row = {"stage": stage, "name": name, "secs": secs}
    if shard is not None:
        row["shard"] = shard
    return row


def test_read_timing_keeps_the_latest_attempt_of_each_stage(tmp_path):
    path = tmp_path / "t.jsonl"
    rows = [
        _t("challenger", "start", 0),
        _t("challenger", "reward_total", 999),  # the attempt that crashed
        _t("challenger", "start", 0),
        _t("challenger", "reward_total", 10),
        _t("solver", "trainer", 7),  # a stage that never recorded a start
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n")
    got = mw.read_timing(str(path))
    assert [(r["stage"], r["name"], r["secs"]) for r in got] == [("challenger", "reward_total", 10), ("solver", "trainer", 7)]
    assert mw.read_timing(str(tmp_path / "missing")) == []


def test_durations_add_up_per_gpu_and_take_the_slowest():
    rows = [_t("filter", "votes", 50, "0"), _t("filter", "votes", 30, "1"), _t("filter", "wait", 2), _t("filter", "wait", 3)]
    assert mw.durations(rows) == {"votes": 50, "wait": 5}


def _reward_step(*parts, tail=1, reward=100):
    return [_t("challenger", "rollout_tail", tail), *parts, _t("challenger", "reward_total", reward)]


def test_each_gpu_is_compared_within_its_own_step():
    # GPU 2 has nothing to do on step 1, which must not shift its later values forward.
    rows = (
        _reward_step(_t("challenger", "answers", 300, "3"), reward=301)
        + _reward_step(_t("challenger", "answers", 10, "2"), _t("challenger", "answers", 20, "3"), reward=21)
        + _reward_step(_t("challenger", "answers", 30, "2"), _t("challenger", "answers", 15, "3"), reward=31)
    )
    metrics = {i: {"timing_s/gen": 400.0} for i in (1, 2, 3)}
    payloads = mw.build_payloads(metrics, {}, rows)
    assert [p["challenger_time/answers"] for p in payloads[:3]] == [300, 20, 30]
    assert payloads[-1]["timing/challenger/answers"] == 350


def test_a_step_that_skips_parts_keeps_the_series_of_the_others():
    # Nothing passes the gate on step 2: no verifier, no judge, one gpu_wait instead of three.
    wait = _t("challenger", "gpu_wait", 1)
    rows = (
        _reward_step(wait, wait, wait, _t("challenger", "verifier_load", 40))
        + _reward_step(wait)
        + _reward_step(wait, wait, wait, _t("challenger", "verifier_load", 50))
    )
    a, b, c, totals = mw.build_payloads({1: {}, 2: {}, 3: {}}, {}, rows)
    assert (a["challenger_time/gpu_wait"], b["challenger_time/gpu_wait"], c["challenger_time/gpu_wait"]) == (3, 1, 3)
    assert a["challenger_time/verifier_load"] == 40 and c["challenger_time/verifier_load"] == 50
    assert "challenger_time/verifier_load" not in b
    assert totals["timing/challenger/verifier_load"] == 90


def test_payloads_prefix_metrics_and_separate_stage_level_times():
    challenger = {1: {"actor/entropy": 1.5, "timing_s/gen": 130.0}, 2: {"actor/entropy": 1.25, "timing_s/gen": 210.0}}
    solver = {1: {"actor/entropy": 0.5}}
    rows = (
        _reward_step(tail=2, reward=100)
        + _reward_step(tail=3, reward=200)
        + [
            _t("challenger", "trainer", 400),
            _t("challenger", "total", 500),
            _t("filter", "pool_generate", 7),
            _t("filter", "pool_model_load", 3, "0"),
            _t("filter", "pool_model_load", 4, "1"),
            _t("filter", "total", 60),
            _t("solver", "verifier_load", 9),
            _t("solver", "rollout_tail", 1),
            _t("solver", "reward_total", 3),
            _t("solver", "total", 40),
        ]
    )
    a, b, c, totals = mw.build_payloads(challenger, solver, rows)
    assert a == {
        "challenger_actor/entropy": 1.5,
        "challenger_timing_s/gen": 130.0,
        "challenger_step": 1,
        "challenger_time/rollout_tail": 2,
        "challenger_time/reward_total": 100,
        "challenger_time/rollouts": 30,  # gen - reward_total
    }
    assert b["challenger_time/rollouts"] == 10 and b["challenger_step"] == 2
    assert c == {"solver_actor/entropy": 0.5, "solver_step": 1, "solver_time/rollout_tail": 1, "solver_time/reward_total": 3}
    assert totals == {
        "timing/challenger/rollout_tail": 5,
        "timing/challenger/reward_total": 300,
        "timing/challenger/rollouts": 40,
        "timing/challenger/trainer": 400,
        "timing/challenger/total": 500,
        "timing/filter/pool_generate": 7,
        "timing/filter/pool_model_load": 4,
        "timing/filter/total": 60,
        "timing/solver/verifier_load": 9,
        "timing/solver/rollout_tail": 1,
        "timing/solver/reward_total": 3,
        "timing/solver/total": 40,
        "timing/iteration/total": 600,
    }


def _merge(tmp_path, env_extra=None):
    env = {**os.environ, "WANDB_MODE": "offline", "WANDB_DIR": str(tmp_path), "WANDB_SILENT": "true", **(env_extra or {})}
    return subprocess.run(
        [
            sys.executable, os.path.join(ROOT, "reward", "merge_iteration_wandb.py"),
            "--iteration", "1", "--project", "p", "--name", "n",
            "--challenger_log", str(tmp_path / "c.log"), "--solver_log", str(tmp_path / "s.log"),
            "--timing_file", str(tmp_path / "t.jsonl"), "--marker", str(tmp_path / "merged"),
        ],
        env=env, capture_output=True, text=True, timeout=180,
    )


def test_merge_logs_once_and_a_rerun_does_nothing(tmp_path):
    (tmp_path / "c.log").write_text(LOG)
    (tmp_path / "s.log").write_text(LOG)
    (tmp_path / "t.jsonl").write_text(json.dumps(_t("solver", "total", 5)) + "\n")
    first = _merge(tmp_path)
    assert first.returncode == 0, first.stdout + first.stderr
    assert "challenger steps=2 solver steps=2 timing rows=1" in first.stdout
    assert (tmp_path / "merged").exists()
    runs = list(tmp_path.glob("wandb/offline-run-*"))
    assert len(runs) == 1
    second = _merge(tmp_path)
    assert second.returncode == 0 and "already logged" in second.stdout
    assert list(tmp_path.glob("wandb/offline-run-*")) == runs


def test_training_again_merges_again(tmp_path):
    (tmp_path / "c.log").write_text(LOG)
    (tmp_path / "s.log").write_text(LOG)
    assert _merge(tmp_path).returncode == 0
    marker = os.path.getmtime(tmp_path / "merged")
    os.utime(tmp_path / "s.log", (marker + 10, marker + 10))
    again = _merge(tmp_path)
    assert again.returncode == 0 and "already logged" not in again.stdout
    assert len(list(tmp_path.glob("wandb/offline-run-*"))) == 2


def test_disabled_wandb_leaves_no_marker(tmp_path):
    (tmp_path / "c.log").write_text(LOG)
    (tmp_path / "s.log").write_text(LOG)
    done = _merge(tmp_path, {"WANDB_MODE": "disabled"})
    assert done.returncode == 0 and not (tmp_path / "merged").exists()


def test_missing_metrics_leave_it_to_a_later_merge(tmp_path):
    (tmp_path / "c.log").write_text(LOG)
    failed = _merge(tmp_path)
    assert failed.returncode == 1 and "no metrics" in failed.stdout
    assert not (tmp_path / "merged").exists() and not list(tmp_path.glob("wandb/offline-run-*"))


def test_failed_merge_leaves_no_marker(tmp_path):
    (tmp_path / "c.log").write_text(LOG)
    (tmp_path / "s.log").write_text(LOG)
    (tmp_path / "wandb.py").write_text("raise ImportError('no wandb here')\n")
    failed = _merge(tmp_path, {"PYTHONPATH": str(tmp_path)})
    assert failed.returncode != 0 and not (tmp_path / "merged").exists()
