"""API workflow checks against a local mock server; never call OpenAI."""
import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import threading

from openai import AsyncOpenAI
import pytest

import api_solver as api

SECRET = "test-only-credential-not-a-real-key"


def input_rows(count=4):
    return [{"id": f"q{i}", "question": f"Compute {i}+1.", "validity": "VALID",
             "validity_evidence": "DO_NOT_SEND_THIS", "source_answer": "DO_NOT_SEND_THIS"}
            for i in range(count)]


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.delenv(api.KEY_FILE_ENV, raising=False)
    monkeypatch.setenv(api.KEY_ENV, SECRET)
    inp = tmp_path / "questions.jsonl"
    api.write_jsonl(inp, input_rows())
    out = tmp_path / "run"
    args = api.parser().parse_args(["prepare", "--input", str(inp), "--out", str(out),
        "--expected-questions", "4", "--model", "mock-model", "--concurrency", "1", "--max-retries", "0", "--timeout", "3"])
    api.prepare(args)
    return out


def mock_response(question, status="completed"):
    return {"id": "resp_" + question.replace(" ", "_"), "object": "response", "created_at": 1,
            "model": "mock-model-snapshot", "status": status, "error": None,
            "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
            "output": [{"id": "msg1", "type": "message", "role": "assistant", "status": status,
                "content": [{"type": "output_text", "text": r"A solution. \boxed{42}", "annotations": []}]}],
            "usage": {"input_tokens": 11, "output_tokens": 22, "total_tokens": 33,
                      "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 2}}}


@contextmanager
def mock_server(responder):
    state = {"requests": []}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_POST(self):
            assert self.path == "/v1/responses"
            assert self.headers["Authorization"] == "Bearer " + SECRET
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append(body)
            status, value = responder(body, state)
            encoded = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Retry-After", "0")
            self.end_headers()
            self.wfile.write(encoded)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def run_mock(out, url):
    plan, rows = api.load_plan(out)
    async def run():
        async with AsyncOpenAI(api_key=SECRET, base_url=url, max_retries=0, timeout=3) as client:
            await api.solve(out, plan, rows, client, asyncio.Event(), SECRET)
    asyncio.run(run())
    return api.assemble(out, plan, rows)


def test_real_sdk_question_only_output_and_resume(prepared):
    with mock_server(lambda body, state: (200, mock_response(body["input"]))) as (url, state):
        summary = run_mock(prepared, url)
        assert len(state["requests"]) == 4
        for request in state["requests"]:
            assert request["model"] == "mock-model"
            assert request["instructions"] == api.INSTRUCTIONS
            assert request["input"].startswith("Compute ")
            assert "DO_NOT_SEND_THIS" not in json.dumps(request)
            assert request["max_output_tokens"] == 12288
            assert request["reasoning"] == {"effort": "medium"}
            assert "temperature" not in request and "top_p" not in request
            assert request["store"] is False
        rows = api.read_jsonl(prepared / "api_answers.jsonl")
        assert [r["id"] for r in rows] == ["q0", "q1", "q2", "q3"]
        assert all(r["boxed_answer"] == "42" and r["status"] == "received" for r in rows)
        assert all(r["api_model_returned"] == "mock-model-snapshot" for r in rows)
        assert summary["usage"]["reasoning_tokens"] == 8 and summary["usage"]["total_tokens"] == 132
        assert summary["received_responses"] == 4
        run_mock(prepared, url)
        assert len(state["requests"]) == 4
    for file in prepared.rglob("*"):
        if file.is_file(): assert SECRET not in file.read_text()


def test_transient_http_error_resumes_only_unsaved_question(prepared):
    def responder(body, state):
        if body["input"] == "Compute 0+1." and not state.get("recovered"):
            return 503, {"error": {"message": f"temporary failure {SECRET}", "type": "server_error", "code": None}}
        return 200, mock_response(body["input"])
    with mock_server(responder) as (url, state):
        summary = run_mock(prepared, url)
        assert summary["request_status"] == {"error": 1, "received": 3}
        error = (prepared / "errors/000000.json").read_text()
        assert SECRET not in error and "REDACTED" in error
        state["recovered"] = True
        summary = run_mock(prepared, url)
        assert len(state["requests"]) == 5
        assert summary["request_status"] == {"received": 4}


def test_auth_error_stops_following_requests(prepared):
    with mock_server(lambda body, state: (401, {"error": {
        "message": f"invalid key {SECRET}", "type": "invalid_request_error", "code": "invalid_api_key"}})) as (url, state):
        summary = run_mock(prepared, url)
        assert len(state["requests"]) == 1
        assert summary["request_status"] == {"error": 1, "not_attempted": 3}
        assert SECRET not in (prepared / "api_answers.jsonl").read_text()


def test_retry_preserves_attempt_count(prepared, monkeypatch):
    plan, _ = api.load_plan(prepared)
    plan["config"]["max_retries"] = 1
    api.write_json(prepared / "plan.json", plan)
    monkeypatch.setattr(api.random, "random", lambda: 0.)
    def responder(body, state):
        if len(state["requests"]) == 1:
            return 429, {"error": {"message": "rate limit", "type": "rate_limit_error", "code": "rate_limit_exceeded"}}
        return 200, mock_response(body["input"])
    with mock_server(responder) as (url, state):
        summary = run_mock(prepared, url)
        assert len(state["requests"]) == 5 and summary["received_responses"] == 4
        assert api.read_jsonl(prepared / "api_answers.jsonl")[0]["attempts"] == 2


def test_received_incomplete_response_is_preserved_without_recalling(prepared):
    with mock_server(lambda body, state: (200, mock_response(body["input"], "incomplete"))) as (url, state):
        summary = run_mock(prepared, url)
        assert summary["response_status"] == {"incomplete": 4}
        assert api.read_jsonl(prepared / "api_answers.jsonl")[0]["incomplete_details"] == {"reason": "max_output_tokens"}
        run_mock(prepared, url)
        assert len(state["requests"]) == 4


@pytest.mark.parametrize("text,expected", [
    (r"\boxed{1} then \boxed{2}", "2"),
    (r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"),
    (r"\boxed{ 7 }", "7"), (r"\boxed{}", ""),
    (r"answer only", "None"), (r"\boxed{1} then \boxed{broken", "None"),
])
def test_last_box_protocol(text, expected):
    assert api.extract_boxed(text) == expected


def test_saved_input_code_and_response_changes_are_rejected(prepared):
    with mock_server(lambda body, state: (200, mock_response(body["input"]))) as (url, _):
        run_mock(prepared, url)
    plan, rows = api.load_plan(prepared)
    plan["config"]["model"] = "changed-model"
    with pytest.raises(ValueError, match="Saved response or request changed"):
        api.saved_response(prepared, 0, rows[0], plan["config"])
    file = prepared / "source/api_solver.py"
    file.write_text(file.read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match="Saved code changed"):
        api.load_plan(prepared)


def test_missing_key_and_wrong_input_do_not_prepare(tmp_path, monkeypatch):
    monkeypatch.delenv(api.KEY_ENV, raising=False)
    monkeypatch.delenv(api.KEY_FILE_ENV, raising=False)
    inp = tmp_path / "questions.jsonl"
    api.write_jsonl(inp, input_rows())
    out = tmp_path / "out"
    args = api.parser().parse_args(["prepare", "--input", str(inp), "--out", str(out), "--expected-questions", "4"])
    with pytest.raises(ValueError, match="OPENAI_API_KEY is not set"):
        api.prepare(args)
    assert not out.exists()
    api.write_jsonl(inp, [input_rows()[0]] * 4)
    with pytest.raises(ValueError, match="Duplicate"):
        api.questions(inp, expected=4)


def test_script_dry_run_uses_500_questions_and_does_not_submit(tmp_path):
    out = tmp_path / "absent"
    result = subprocess.run(["bash", str(api.HERE / "run_api_solver.sh"), "--dry-run", "--out", str(out)],
                            capture_output=True, text=True, check=True, env={**os.environ,"API_MODEL":"gpt-5.1"})
    data = json.loads(result.stdout)
    assert data["questions"] == 500 and data["api_key_environment_variable"] == "OPENAI_API_KEY"
    assert data["config"]["model"] == "gpt-5.1"
    assert set(data["example_request"]) == {"model", "instructions", "input", "max_output_tokens", "store", "reasoning", "service_tier"}
    assert not out.exists()
    script = (api.HERE / "run_api_solver.sh").read_text()
    assert "--gres=gpu" not in script and "exec sbatch --export=OPENAI_API_KEY" in script


def test_key_file_is_loaded_without_copying_key_into_snapshot(tmp_path, monkeypatch):
    key = tmp_path / "private-key"
    key.write_text(SECRET + "\n")
    monkeypatch.setenv(api.KEY_FILE_ENV, str(key))
    monkeypatch.delenv(api.KEY_ENV, raising=False)
    assert api.api_key() == SECRET
    inp = tmp_path / "input.jsonl"
    api.write_jsonl(inp, input_rows())
    out = tmp_path / "run"
    api.prepare(api.parser().parse_args(["prepare", "--input", str(inp), "--out", str(out), "--expected-questions", "4"]))
    plan, _ = api.load_plan(out)
    assert plan["credentials"] == {"type": "file", "path": str(key)}
    for file in out.rglob("*"):
        if file.is_file(): assert SECRET not in file.read_text()
    key.write_text("OPENAI_API_KEY=" + SECRET)
    with pytest.raises(ValueError, match="only the raw key"):
        api.api_key()


def test_smoke_dry_run_is_always_one_question_without_retries(tmp_path):
    out = tmp_path / "absent"
    result = subprocess.run(["bash", str(api.HERE / "run_api_solver.sh"), "--smoke", "--dry-run",
                             "--limit", "500", "--concurrency", "8", "--max-retries", "4", "--out", str(out)],
                            capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    assert data["questions"] == 1
    assert data["config"]["concurrency"] == 1 and data["config"]["max_retries"] == 0
    assert data["credentials"]["type"] == "file"
    assert not out.exists()


def test_execute_requires_worker(prepared, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(ValueError, match="CPU Slurm job"):
        api.execute(prepared)
