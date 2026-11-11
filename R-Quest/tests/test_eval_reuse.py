"""run_solver_eval.sh reuses responses that already exist in <out_dir>, so it must refuse
a directory that holds another model's responses or another subsample's. Both checks
happen before any model is loaded, so no GPU is needed here."""

import os
import subprocess
import sys

RECIPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(RECIPE, "evaluate", "run_solver_eval.sh")


def _run(out_dir, model, extra_env=None):
    env = {
        **os.environ,
        "RZERO_VENV": sys.prefix,
        "RZERO_CACHE_ROOT": os.path.join(str(out_dir), "_cache"),
        "RAY_TMPDIR": os.path.join(str(out_dir), "_ray"),
        "DATA_DIR": os.path.join(RECIPE, "benchmarks", "data"),
        **(extra_env or {}),
    }
    return subprocess.run(["bash", SCRIPT, model, str(out_dir)], env=env, capture_output=True, text=True, timeout=120)


def test_refuses_another_models_responses(tmp_path):
    resp = tmp_path / "responses"
    resp.mkdir()
    (resp / ".eval_source").write_text("model=/ckpt/iter1 dp_total=4\n")
    (resp / "math500.jsonl").write_text("{}\n")
    done = _run(tmp_path, "/ckpt/iter2")
    assert done.returncode == 1
    assert "holds responses for 'model=/ckpt/iter1 dp_total=4'" in done.stderr


def test_refuses_another_subsample(tmp_path):
    resp = tmp_path / "responses"
    resp.mkdir()
    (resp / ".eval_source").write_text("model=/ckpt/iter1 dp_total=100\n")
    done = _run(tmp_path, "/ckpt/iter1")
    assert done.returncode == 1
    assert "dp_total=100" in done.stderr


def test_refuses_responses_of_unknown_origin(tmp_path):
    resp = tmp_path / "responses"
    resp.mkdir()
    (resp / "math500.jsonl").write_text("{}\n")
    done = _run(tmp_path, "/ckpt/iter1")
    assert done.returncode == 1
    assert "unknown origin" in done.stderr
