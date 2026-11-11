"""cleanup_between_phases.sh must kill this run's leftovers and nothing else: processes on
the GPUs in RZERO_GPUS with their children, and the ray daemons of this run's RAY_TMPDIR.

The script kills whatever nvidia-smi reports on its GPUs, so this test must never reach
the real nvidia-smi. Two guards: a bash function replaces the command (a PATH entry would
be skipped on a noexec /tmp), checked before the script runs, and the fake GPUs carry
indices no machine has."""

import os
import signal
import subprocess
import time

RECIPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.environ.get("CLEANUP_SCRIPT", os.path.join(RECIPE, "cleanup_between_phases.sh"))

FAKE_GPUS = "9997, GPU-in\n9998, GPU-out\n"
FAKE_NVIDIA_SMI = """() { case "$*" in
  *--query-gpu=index,uuid*) printf '9997, GPU-in\\n9998, GPU-out\\n' ;;
  *--query-compute-apps=pid,gpu_uuid*) cat "$FAKE_GPU_APPS" ;;
esac
}"""


def _alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def test_kills_only_this_runs_processes(tmp_path):
    ray_dir = tmp_path / "ray_run_a"
    (ray_dir / "session_1").mkdir(parents=True)
    env = {
        **os.environ,
        "BASH_FUNC_nvidia-smi%%": FAKE_NVIDIA_SMI,
        "FAKE_GPU_APPS": str(tmp_path / "apps"),
        "RZERO_GPUS": "9997",
        "RAY_TMPDIR": str(ray_dir),
        "RZERO_VERIFIER_PID_DIR": str(tmp_path / "no_verifier"),
        "RZERO_CLEANUP_SETTLE_SECS": "0",
    }
    env.pop("RZERO_KILL_EXCLUDE_RX", None)
    probe = subprocess.run(["bash", "-c", "nvidia-smi --query-gpu=index,uuid --format=csv,noheader"], env=env, capture_output=True, text=True)
    assert probe.stdout == FAKE_GPUS, "the fake nvidia-smi is not in effect; refusing to run the cleanup"

    procs = {
        # A process on an in-scope GPU, with a child that holds no GPU context itself.
        "in_scope": subprocess.Popen(["bash", "-c", "sleep 300 & echo $! > child.pid; wait"], cwd=tmp_path, start_new_session=True),
        "other_gpu": subprocess.Popen(["sleep", "300"], start_new_session=True),
        "no_gpu": subprocess.Popen(["sleep", "300"], start_new_session=True),
        "our_ray": subprocess.Popen(["bash", "-c", f"exec -a 'raylet --temp-dir={ray_dir}' sleep 300"], start_new_session=True),
        "other_ray": subprocess.Popen(["bash", "-c", f"exec -a 'raylet --temp-dir={tmp_path}/ray_run_b' sleep 300"], start_new_session=True),
    }
    try:
        time.sleep(0.5)
        child = int((tmp_path / "child.pid").read_text())
        (tmp_path / "apps").write_text(f"{procs['in_scope'].pid}, GPU-in\n{procs['other_gpu'].pid}, GPU-out\n")
        done = subprocess.run(["bash", SCRIPT, "test"], env=env, capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        alive = {name: _alive(p.pid) for name, p in procs.items()}
        assert alive == {"in_scope": False, "other_gpu": True, "no_gpu": True, "our_ray": False, "other_ray": True}, done.stdout
        assert not _alive(child)
        assert not (ray_dir / "session_1").exists()

        # The same GPU process survives when RZERO_KILL_EXCLUDE_RX names it.
        spared = subprocess.Popen(["bash", "-c", "exec -a other_project_trainer sleep 300"], start_new_session=True)
        procs["spared"] = spared
        time.sleep(0.3)
        (tmp_path / "apps").write_text(f"{spared.pid}, GPU-in\n")
        subprocess.run(["bash", SCRIPT, "test"], env={**env, "RZERO_KILL_EXCLUDE_RX": "other_project"}, capture_output=True, text=True, timeout=120)
        assert _alive(spared.pid)
    finally:
        for p in procs.values():
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
