"""Adversarial checks: untrusted tool code must be confined and useful code must work."""
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reward"))
import verifier_client as vc  # noqa: E402


def run(code):
    async def go():
        return await vc.run_python(code, asyncio.Semaphore(1))
    return asyncio.run(go())


def out(r):
    return r["run_result"]["stdout"]


def test_legitimate_math_runs():
    r = run("def main():\n    print(math.sqrt(16), Fraction(1, 2) + Fraction(1, 3))\nif __name__ == '__main__':\n    main()")
    assert r["status"] == "Success" and out(r) == "4.0 5/6"


def test_markdown_fence_stripped():
    assert out(run("```python\nprint(2 + 2)\n```")) == "4"


def test_sympy_and_numpy_work():
    code = "import sympy as sp, numpy as np\nx = sp.symbols('x')\nprint(sp.simplify((x**2-1)/(x-1)), int(np.arange(4).sum()))"
    assert out(run(code)) == "x + 1 6"


def _denied(code, marker="DENIED"):
    code = f"try:\n" + "".join(f"    {l}\n" for l in code.splitlines()) + f"    print('ALLOWED')\nexcept BaseException as e:\n    print('{marker}', type(e).__name__)"
    r = run(code)
    assert r["status"] == "Success", r
    assert out(r).startswith(marker), out(r)


def test_cannot_read_home_or_secrets():
    # Its own file: not every $HOME this runs under has a ~/.bashrc.
    path = os.path.join(os.path.expanduser("~"), ".cosine_sandbox_secret")
    with open(path, "w") as fh:
        fh.write("secret")
    try:
        _denied(f"open({path!r}).read()")
    finally:
        os.remove(path)


def test_cannot_list_home():
    _denied(f"import os\nos.listdir({os.path.expanduser('~')!r})")


def test_cannot_write_outside_workdir():
    _denied("open('/tmp/cosine_sandbox_escape','w').write('x')")
    assert not os.path.exists("/tmp/cosine_sandbox_escape")


def test_can_write_inside_workdir():
    assert out(run("open('a.txt','w').write('x'); print(open('a.txt').read())")) == "x"


def test_no_network():
    _denied("import socket\nsocket.socket()")


def test_no_exec_or_fork():
    _denied("import os\nos.execv('/bin/true', ['true'])")
    _denied("import os\nos.fork()")
    _denied("import subprocess\nsubprocess.run(['/bin/true'])")


def test_cannot_signal_other_processes():
    victim = os.getppid()
    _denied(f"import os\nos.kill({victim}, 0)")


def test_environment_not_inherited():
    os.environ["HF_TOKEN"] = "must-not-leak"
    assert out(run("import os; print(os.environ.get('HF_TOKEN', 'absent'))")) == "absent"


def test_infinite_loop_is_killed():
    t = time.time()
    r = run("while True:\n    pass")
    assert time.time() - t < vc.TOOL_TIMEOUT + 3
    assert r["status"] == "Error" or r["run_result"]["exit_success"] is False


def test_memory_bomb_contained():
    r = run("x = bytearray(16 << 30)\nprint('ALLOCATED')")
    assert "ALLOCATED" not in r.get("run_result", {}).get("stdout", "")


def test_output_truncated():
    r = run("print('x' * 100000)")
    assert len(out(r)) <= 4000


def _tool(call):
    return asyncio.run(vc.run_tool(call, asyncio.Semaphore(1)))


def test_unit_conversion():
    ok = _tool({"name": "unit_conversion", "arguments": {"value": 1, "source_unit": "km/h", "target_unit": "m/s"}})
    assert ok["status"] == "Success" and ok["run_result"]["stdout"].startswith("0.2777")
    bad = _tool({"name": "unit_conversion", "arguments": {"value": 1, "source_unit": "kg", "target_unit": "m"}})
    assert bad["run_result"]["exit_success"] is False


def test_malicious_unit_string_is_contained():
    t = time.time()
    r = _tool({"name": "unit_conversion", "arguments": {"value": 1, "source_unit": "m*10**10**10", "target_unit": "m"}})
    assert time.time() - t < vc.TOOL_TIMEOUT + 3
    assert r["status"] == "Error" or r["run_result"]["exit_success"] is False


def test_cannot_truncate_or_chmod_outside_workdir():
    path = os.path.join(os.path.expanduser("~"), ".cosine_sandbox_victim")
    with open(path, "w") as fh:
        fh.write("keep")
    os.chmod(path, 0o600)
    try:
        _denied(f"import os\nos.truncate({path!r}, 0)")
        _denied(f"import os\nos.chmod({path!r}, 0o666)")
        assert open(path).read() == "keep" and (os.stat(path).st_mode & 0o777) == 0o600
    finally:
        os.remove(path)


def test_raw_signal_syscalls_blocked():
    import subprocess
    victim = subprocess.Popen(["sleep", "30"])
    try:
        code = (
            "import ctypes\nlibc = ctypes.CDLL(None, use_errno=True)\n"
            "info = (ctypes.c_int * 32)(9, 0, -1)\n"
            f"print('rc', libc.syscall(129, {victim.pid}, 9, ctypes.byref(info)))"
        )
        run(code)
        time.sleep(0.2)
        assert victim.poll() is None
    finally:
        victim.kill()
        victim.wait()


def test_output_flood_does_not_reach_parent_memory():
    t = time.time()
    r = run("while True:\n    print('x' * 10**6)")
    assert time.time() - t < vc.TOOL_TIMEOUT + 3
    assert len(r.get("run_result", {}).get("stdout", "")) <= 4000


def test_removing_own_output_does_not_break_the_caller():
    code = (
        "import os, shutil\n"
        "for name in os.listdir('.'):\n"
        "    shutil.rmtree(name, ignore_errors=True) if os.path.isdir(name) else os.remove(name)\n"
        "os.mkdir('stdout'); os.mkdir('.stdout'); print('still here')"
    )
    r = run(code)
    assert r["status"] == "Success" and out(r) == "still here"


def test_cannot_signal_through_fcntl_owner():
    import subprocess
    victim = subprocess.Popen(["sleep", "30"])
    try:
        code = (
            "import fcntl, os, sys\n"
            f"fcntl.fcntl(0, fcntl.F_SETOWN, {victim.pid})\n"
            "fcntl.fcntl(0, fcntl.F_SETFL, fcntl.fcntl(0, fcntl.F_GETFL) | os.O_ASYNC)\n"
            "print('ALLOWED')"
        )
        assert "ALLOWED" not in out(run(code))
        time.sleep(0.2)
        assert victim.poll() is None
    finally:
        victim.kill()
        victim.wait()


def test_prlimit_only_on_self():
    import subprocess
    victim = subprocess.Popen(["sleep", "30"])
    try:
        before = open(f"/proc/{victim.pid}/limits").read()
        _denied(f"import resource\nresource.prlimit({victim.pid}, resource.RLIMIT_CPU, (0, 0))")
        assert open(f"/proc/{victim.pid}/limits").read() == before
        assert out(run("import resource\nprint(resource.prlimit(0, resource.RLIMIT_CORE)[0])")) == "0"
    finally:
        victim.kill()
        victim.wait()
