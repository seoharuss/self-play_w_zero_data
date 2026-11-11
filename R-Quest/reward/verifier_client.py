#!/usr/bin/env python
"""Async client for CoSineVerifier-Tool-4B behind `vllm serve`.

The single entry point for "are these two answers equal?" in the recipe:
majority voting, solver reward and benchmark base grading all come through here.

  * Every request carries (question, candidate answer, reference answer); one
    verification may take several turns when the model calls a tool.
  * Requests to one service are bounded by a semaphore, so callers can hand over
    tens of thousands of comparisons at once.
  * Verdicts are memoized per (question, pred, ref).
  * A service that stays unreachable raises VerifierError. Rewards must not quietly
    turn into zeros because the grader is down.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import itertools
import json
import os
import re
import shutil
import sys
import tempfile
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import aiohttp

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from cosine_prompts import SYSTEM_PROMPT, USER_TEMPLATE  # noqa: E402

MODEL = os.getenv("RZERO_VERIFIER_MODEL", "Nanbeige/CoSineVerifier-Tool-4B")
# Output budget for a single turn. Verdicts average under 100 tokens; this only
# bounds the rare model that rambles (0.6% hit 512 in testing).
MAX_TOKENS = 1024
# Same bound as the model repo's demo.py.
MAX_TOOL_ROUNDS = 5
CONCURRENCY_PER_URL = int(os.getenv("RZERO_VERIFIER_CONCURRENCY", "64"))
TOOL_CONCURRENCY = 16
TOOL_TIMEOUT = 8.0
REQUEST_TIMEOUT = 600.0
HTTP_RETRIES = int(os.getenv("RZERO_VERIFIER_RETRIES", "6"))
# Guards the prompt against a pathological answer or question overflowing the
# served --max-model-len.
MAX_FIELD_CHARS = 12000

_VERDICT_RE = re.compile(r"\\boxed\{\s*\[?(Correct|Incorrect)\]?\s*\}", re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_INT_RE = re.compile(r"[+-]?[0-9]+")


class VerifierError(RuntimeError):
    """The verifier service could not be reached or keeps failing."""


def parse_verdict(text: str) -> Optional[bool]:
    matches = _VERDICT_RE.findall(text or "")
    return matches[-1].lower() == "correct" if matches else None


def parse_tool_call(text: str) -> Optional[dict]:
    m = _TOOL_CALL_RE.search(text or "")
    if not m:
        return None
    try:
        obj = json.loads(m.group(1))
    except ValueError:
        return None
    if isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), dict):
        return {"name": obj["name"], "arguments": obj["arguments"]}
    return None


def _canonical_int(s: str) -> str:
    # String form: int() rejects model output longer than 4300 digits.
    digits = s.lstrip("+-").lstrip("0") or "0"
    return "-" + digits if s.startswith("-") and digits != "0" else digits


def trivially_decided(pred: str, ref: str) -> Optional[bool]:
    """Verdict needing no model: identical strings, or two plain integers."""
    a, b = pred.strip(), ref.strip()
    if a == b:
        return True
    if _INT_RE.fullmatch(a) and _INT_RE.fullmatch(b):
        return _canonical_int(a) == _canonical_int(b)
    return None


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
async def run_python(code: str, sem: asyncio.Semaphore) -> dict:
    async with sem:
        base = tempfile.mkdtemp(prefix="cosine_tool_")
        workdir = os.path.join(base, "work")
        os.mkdir(workdir)
        proc = None
        try:
            env = {
                "PATH": "/usr/bin:/bin",
                "HOME": workdir,
                "TMPDIR": workdir,
                "LANG": "C.UTF-8",
                "PYTHONDONTWRITEBYTECODE": "1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "TOOL_CPU_SECS": str(max(1, int(TOOL_TIMEOUT))),
            }
            # Output goes to files, where the sandbox's RLIMIT_FSIZE bounds it. A pipe
            # would buffer whatever the code prints in this process. They sit outside
            # the directory the code may write to, so it cannot remove or replace them.
            out_path, err_path = os.path.join(base, "stdout"), os.path.join(base, "stderr")
            with open(out_path, "wb") as out, open(err_path, "wb") as err:
                proc = await asyncio.create_subprocess_exec(
                    sys.executable, "-I", os.path.join(_HERE, "tool_sandbox.py"), workdir,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=out,
                    stderr=err,
                    env=env,
                    cwd=workdir,
                    start_new_session=True,
                )
            await asyncio.wait_for(proc.communicate(code.encode("utf-8", "replace")), TOOL_TIMEOUT)
            if proc.returncode == 99:
                return {"status": "Error", "error": "tool sandbox unavailable"}
            with open(out_path, "rb") as fh:
                stdout = fh.read(4000)
            with open(err_path, "rb") as fh:
                stderr = fh.read(2000)
            return {
                "status": "Success",
                "run_result": {
                    "stdout": stdout.decode("utf-8", "replace").strip(),
                    "stderr": stderr.decode("utf-8", "replace").strip(),
                    "exit_success": proc.returncode == 0,
                    "return_code": proc.returncode,
                    "status": "Finished",
                },
            }
        except asyncio.TimeoutError:
            return {"status": "Error", "error": "Timeout"}
        finally:
            if proc is not None and proc.returncode is None:
                try:
                    os.killpg(proc.pid, 9)
                except ProcessLookupError:
                    pass
                await proc.wait()
            shutil.rmtree(base, ignore_errors=True)


# Unit strings come from the model, and pint evaluates them ("m*10**10**10" never
# returns), so they get the same confinement and timeout as generated code.
_UNIT_CODE = """
import json, pint
a = json.loads({args!r})
q = pint.UnitRegistry(system="mks").Quantity(float(a["value"]), str(a["source_unit"])).to(str(a["target_unit"]))
print(float(q.magnitude), q.units)
"""


async def run_tool(call: dict, sem: asyncio.Semaphore) -> dict:
    if call["name"] == "python_interpreter":
        result = await run_python(str(call["arguments"].get("code", "")), sem)
    elif call["name"] == "unit_conversion":
        result = await run_python(_UNIT_CODE.format(args=json.dumps(call["arguments"])), sem)
    else:
        result = {"status": "Error", "error": f"Unknown tool '{call['name']}'"}
    return {"name": call["name"], **result}


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
def default_urls() -> List[str]:
    urls = [u.strip().rstrip("/") for u in os.getenv("RZERO_VERIFIER_URLS", "").split(",") if u.strip()]
    if not urls:
        raise VerifierError("RZERO_VERIFIER_URLS is not set; start verifier_service/start.sh first")
    return urls


class Verifier:
    """One instance belongs to one event loop; see verify_batch for sync callers."""

    def __init__(self, urls: Optional[Sequence[str]] = None) -> None:
        self.urls = list(urls) if urls else default_urls()
        self._next_url = itertools.cycle(self.urls)
        self._sem = asyncio.Semaphore(CONCURRENCY_PER_URL * len(self.urls))
        self._tool_sem = asyncio.Semaphore(TOOL_CONCURRENCY)
        self._memo: Dict[Tuple[str, str, str], asyncio.Future] = {}
        self._session: Optional[aiohttp.ClientSession] = None
        self.stats: collections.Counter = collections.Counter()

    async def __aenter__(self) -> "Verifier":
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT),
            connector=aiohttp.TCPConnector(limit=0),
        )
        return self

    async def __aexit__(self, *exc) -> None:
        await self._session.close()

    async def _chat(self, messages: List[dict]) -> Tuple[str, str]:
        delay = 1.0
        last: object = None
        for _ in range(HTTP_RETRIES):
            url = next(self._next_url)
            try:
                async with self._sem:
                    async with self._session.post(
                        f"{url}/v1/chat/completions",
                        json={"model": MODEL, "messages": messages, "temperature": 0.0, "max_tokens": MAX_TOKENS},
                    ) as resp:
                        body = await resp.text()
                        if resp.status == 400:
                            # Prompt too long or similar: retrying cannot help.
                            self.stats["bad_request"] += 1
                            return "", "bad_request"
                        if resp.status != 200:
                            last = f"HTTP {resp.status}: {body[:200]}"
                            self.stats["http_retry"] += 1
                        else:
                            choice = json.loads(body)["choices"][0]
                            return choice["message"].get("content") or "", choice.get("finish_reason") or ""
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError) as exc:
                last = repr(exc)
                self.stats["http_retry"] += 1
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30.0)
        raise VerifierError(f"verifier failed after {HTTP_RETRIES} attempts on {self.urls}: {last}")

    async def _verify_uncached(self, question: str, pred: str, ref: str) -> bool:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": USER_TEMPLATE.format(
                    question=question[:MAX_FIELD_CHARS], pred=pred[:MAX_FIELD_CHARS], reference=ref[:MAX_FIELD_CHARS]
                ),
            },
        ]
        self.stats["verifications"] += 1
        rounds = 0
        while True:
            self.stats["llm_calls"] += 1
            text, finish = await self._chat(messages)
            call = parse_tool_call(text)
            if call is None or rounds >= MAX_TOOL_ROUNDS:
                break
            rounds += 1
            self.stats["tool_calls"] += 1
            payload = await run_tool(call, self._tool_sem)
            if payload.get("status") == "Error":
                self.stats["tool_errors"] += 1
            messages.append({"role": "assistant", "content": text})
            messages.append(
                {"role": "user", "content": "<tool_response>\n" + json.dumps(payload, ensure_ascii=False) + "\n</tool_response>"}
            )
        self.stats[f"tool_rounds_{rounds}"] += 1
        verdict = parse_verdict(text)
        if verdict is None:
            # No verdict means not verified: counted, and scored as a mismatch.
            self.stats["no_verdict"] += 1
            if finish == "length":
                self.stats["no_verdict_length"] += 1
            return False
        return verdict

    async def verify(self, question: str, pred: str, ref: str) -> bool:
        """True if `pred` matches reference `ref` for `question`."""
        decided = trivially_decided(pred, ref)
        if decided is not None:
            self.stats["fastpath"] += 1
            return decided
        key = (question, pred, ref)
        fut = self._memo.get(key)
        if fut is None:
            fut = asyncio.ensure_future(self._verify_uncached(question, pred, ref))
            self._memo[key] = fut
        else:
            self.stats["memo_hit"] += 1
        return await fut

    async def equivalent(self, question: str, a: str, b: str) -> bool:
        """Whether two candidate answers are the same answer: both directions must agree.

        The first "no" ends it, so this costs barely more than one direction, since
        most pairs differ. It also avoids a one-sided failure: with a junk reference
        like "D" the model tends to accept anything, while the reverse order says no.
        """
        return await self.verify(question, a, b) and await self.verify(question, b, a)


def log_stats(tag: str, stats: collections.Counter) -> None:
    print(f"[verifier:{tag}] {json.dumps(dict(sorted(stats.items())))}", flush=True)


def verify_batch(
    triples: Iterable[Tuple[str, str, str]],
    urls: Optional[Sequence[str]] = None,
    tag: str = "batch",
    stats: Optional[collections.Counter] = None,
) -> List[bool]:
    """Blocking helper for threads without a running event loop. `stats` receives the counters."""

    async def _run() -> List[bool]:
        async with Verifier(urls) as v:
            out = await asyncio.gather(*(v.verify(q, p, r) for q, p, r in triples))
            log_stats(tag, v.stats)
            if stats is not None:
                stats.update(v.stats)
            return list(out)

    return asyncio.run(_run())


def selftest(urls: Optional[Sequence[str]] = None) -> None:
    """Raise unless the service actually discriminates. Run once at service start."""
    q = "What is one half, written as a number?"
    got = verify_batch([(q, "0.5", "\\frac{1}{2}"), (q, "\\frac{3}{4}", "\\frac{1}{2}")], urls, tag="selftest")
    if got != [True, False]:
        raise VerifierError(f"verifier self-test failed: expected [True, False], got {got}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--urls", default="")
    a = p.parse_args()
    if a.selftest:
        selftest([u for u in a.urls.split(",") if u] or None)
        print("[verifier] self-test ok", flush=True)
