"""Client behavior against a fake OpenAI endpoint: tool loop, early exit, memo, outage."""
import asyncio
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("RZERO_VERIFIER_RETRIES", "2")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reward"))
import answer_equiv as ae  # noqa: E402
import verifier_client as vc  # noqa: E402

CALLS = []


def respond(messages):
    user = messages[1]["content"]
    pred = user.split('Output sentence: """')[1].split('"""')[0]
    ref = user.split("Correct answer: ")[1].split("\n")[0]
    if "TOOL" in pred and len(messages) == 2:
        return '<tool_call>\n{"name":"python_interpreter","arguments":{"code":"print(6*7)"}}\n</tool_call>'
    if "TOOL" in pred:
        assert "42" in messages[-1]["content"]
        return "\\boxed{Correct}"
    if pred == "SILENT":
        return "I am not sure."
    same = {"1/2": "half", "half": "1/2", "0.5": "1/2", "1/2 ": "0.5"}
    # One-sided on purpose: anything is accepted against the junk reference "D".
    return "\\boxed{Correct}" if same.get(pred) == ref or ref == "D" else "\\boxed{Incorrect}"


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        CALLS.append(body)
        text = respond(body["messages"])
        data = json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def setup_module():
    global URL, SRV
    SRV = ThreadingHTTPServer(("127.0.0.1", 0), H)
    URL = f"http://127.0.0.1:{SRV.server_address[1]}"
    threading.Thread(target=SRV.serve_forever, daemon=True).start()


def teardown_module():
    SRV.shutdown()


def setup_function():
    CALLS.clear()


def test_verdict_parsing():
    assert vc.parse_verdict("x \\boxed{Correct}") is True
    assert vc.parse_verdict("\\boxed{[Incorrect]}") is False
    assert vc.parse_verdict("\\boxed{Correct} no wait \\boxed{Incorrect}") is False
    assert vc.parse_verdict("nothing") is None


def test_fastpath_makes_no_call():
    assert vc.verify_batch([("q", "13", "5"), ("q", "5", "5"), ("q", "-3", "+3")], [URL]) == [False, True, False]
    assert CALLS == []


def test_huge_integers_do_not_raise():
    big = "1" + "0" * 5000
    assert vc.verify_batch([("q", big, big + "0"), ("q", "007", "7"), ("q", "-0", "0")], [URL]) == [False, True, True]
    assert CALLS == []


def test_non_ascii_digits_go_to_the_model():
    assert vc.trivially_decided("\u0663", "3") is None


def test_truncated_last_box_is_not_graded_as_earlier_box():
    import solver_reward as sr
    assert sr.boxed_answer("\\boxed{5} then \\boxed{6") == ""
    assert sr.boxed_answer("\\boxed{5} then \\boxed{6}") == "6"
    assert sr.boxed_answer("no box") == ""


def test_tool_round_trip():
    assert vc.verify_batch([("q", "TOOL", "x")], [URL]) == [True]
    assert len(CALLS) == 2 and CALLS[1]["messages"][-1]["content"].startswith("<tool_response>")


def test_no_verdict_is_a_mismatch():
    assert vc.verify_batch([("q", "SILENT", "x")], [URL]) == [False]


def test_memo_dedupes():
    assert vc.verify_batch([("q", "a", "b"), ("q", "a", "b"), ("q2", "a", "b")], [URL]) == [False, False, False]
    assert len(CALLS) == 2


def test_cluster_stops_at_first_match():
    # r1, r2 identical; r3 needs comparing with one representative only, in AND mode twice
    # when it matches, never against the duplicate.
    out = ae.cluster_majority_batch(["q"], [["1/2", "1/2", "half", "None", ""]], [URL])
    assert out == [("1/2", 3 / 5, 4)]  # the empty answer stays in the denominator
    pairs = [m["messages"][1]["content"] for m in CALLS]
    assert len(pairs) == 2


def test_and_mode_rejects_one_sided_accept():
    out = ae.cluster_majority_batch(["q"], [["D", "5", "13"]], [URL])
    # "5" vs reference "D" is accepted, but the reverse is not; all stay separate.
    assert out[0][1] == 1 / 3


def test_outage_raises():
    try:
        vc.verify_batch([("q", "a", "b")], ["http://127.0.0.1:9"])
    except vc.VerifierError:
        return
    raise AssertionError("expected VerifierError")
