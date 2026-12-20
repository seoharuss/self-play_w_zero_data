#!/usr/bin/env python3
"""Solve the saved questions using OpenAI Responses, one independent call per question."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import shutil
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
KEY_ENV = "OPENAI_API_KEY"
KEY_FILE_ENV = "OPENAI_API_KEY_FILE"
BASE_URL = "https://api.openai.com/v1"
INSTRUCTIONS = r"Please reason step by step, and put your final answer within \boxed{}."
DEFAULTS = {"model": "gpt-5.1", "max_output_tokens": 12288, "reasoning_effort": "medium",
            "temperature": None, "top_p": None, "concurrency": 8, "timeout": 600., "max_retries": 4}
CONFIG_KEYS = tuple(DEFAULTS)


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def write_json(path, value):
    atomic(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path, rows):
    atomic(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def questions(path, expected=500, limit=None):
    original = read_jsonl(path)
    if not original or len(original) != expected or (limit is not None and limit < 1):
        raise ValueError(f"Expected {expected} questions; input has {len(original)}")
    rows = []
    for row in original:
        if not isinstance(row.get("id"), str) or not row["id"] or not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError("Every question needs a nonempty string ID and text")
        if row.get("validity") != "VALID":
            raise ValueError(f"Question was not judged VALID: {row['id']}")
        # Only the question text is sent; no validity evidence or previous answers.
        rows.append({"id": row["id"], "question": row["question"]})
    if len({r["id"] for r in rows}) != len(rows) or len({" ".join(r["question"].split()) for r in rows}) != len(rows):
        raise ValueError("Duplicate question ID or text")
    return rows if limit is None else rows[:limit]


def credential_source():
    filename = os.environ.get(KEY_FILE_ENV, "").strip()
    if filename:
        return {"type": "file", "path": str(Path(filename).expanduser().resolve())}
    return {"type": "environment", "variable": KEY_ENV}


def api_key(source=None):
    source = source or credential_source()
    if source["type"] == "file":
        path = Path(source["path"])
        try:
            key = path.read_text(encoding="utf-8-sig").strip()
        except OSError:
            raise ValueError(f"Cannot read OpenAI API key file: {path}") from None
        if not key or any(c.isspace() for c in key) or "=" in key:
            raise ValueError("API key file must contain only the raw key on one line")
        return key
    key = os.environ.get(KEY_ENV, "").strip()
    if not key:
        raise ValueError(f"{KEY_ENV} is not set; export your OpenAI API key before running the script")
    return key


def request_for(row, config):
    request = {"model": config["model"], "instructions": INSTRUCTIONS, "input": row["question"],
               "max_output_tokens": config["max_output_tokens"], "store": False, "service_tier": "default"}
    if config["reasoning_effort"]:
        request["reasoning"] = {"effort": config["reasoning_effort"]}
    for name in ("temperature", "top_p"):
        if config[name] is not None:
            request[name] = config[name]
    return request


def validate_config(config):
    if not config["model"].strip() or config["model"].strip() != config["model"]:
        raise ValueError("Set a nonempty API model name without surrounding whitespace")
    if config["max_output_tokens"] < 1 or config["concurrency"] < 1 or config["timeout"] <= 0 or config["max_retries"] < 0:
        raise ValueError("Token limit, concurrency and timeout must be positive; retries must be nonnegative")
    if config["temperature"] is not None and not 0 <= config["temperature"] <= 2:
        raise ValueError("Temperature must be in [0,2]")
    if config["top_p"] is not None and not 0 < config["top_p"] <= 1:
        raise ValueError("top_p must be in (0,1]")


def prepare(args):
    if args.resume:
        if args.input or args.out or args.limit is not None or any(getattr(args, k) is not None for k in CONFIG_KEYS):
            raise ValueError("--resume retains the saved input, model, code and request settings")
        out = args.resume.resolve()
        plan, rows = load_plan(out)
    else:
        inp = (args.input or HERE / "question_data/qwen35_27b_valid_questions.jsonl").resolve()
        rows = questions(inp, args.expected_questions, args.limit)
        config = {k: DEFAULTS[k] if getattr(args, k) is None else getattr(args, k) for k in CONFIG_KEYS}
        validate_config(config)
        slug = re.sub(r"[^A-Za-z0-9_.-]", "_", config["model"])
        out = (args.out or HERE / "results" / f"api_solver_{slug}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}").resolve()
        plan = {"schema": 1, "experiment": "question_only_api_solver", "created_at": now(),
                "env": sys.prefix, "openai_version": importlib.metadata.version("openai"),
                "api_base_url": BASE_URL, "api_key_environment_variable": KEY_ENV,
                "credentials": credential_source(),
                "api": "Responses", "questions": len(rows), "input_original": str(inp),
                "input_original_sha256": digest(inp), "instructions": INSTRUCTIONS, "config": config}
    if args.dry_run:
        print(json.dumps({"run_directory": str(out), **plan,
                          "api_key_is_set": bool(os.environ.get(KEY_ENV)),
                          "example_request": request_for(rows[0], plan["config"])}, ensure_ascii=False, indent=2))
        return
    api_key(plan.get("credentials"))  # Check presence; never save the key value.
    if not args.resume:
        if out.exists():
            raise ValueError("Output already exists; use a new --out or --resume")
        (out / "source").mkdir(parents=True)
        for name in ("api_solver.py", "run_api_solver.sh"):
            shutil.copy2(HERE / name, out / "source" / name)
        plan["source_hashes"] = {name: digest(out / "source" / name) for name in ("api_solver.py", "run_api_solver.sh")}
        write_jsonl(out / "questions.jsonl", rows)
        plan["questions_sha256"] = digest(out / "questions.jsonl")
        write_json(out / "plan.json", plan)
    print(out)


def load_plan(out):
    plan = read_json(out / "plan.json")
    if Path(plan["env"]).resolve() != Path(sys.prefix).resolve() or importlib.metadata.version("openai") != plan["openai_version"]:
        raise ValueError("Use the original Conda environment and OpenAI SDK version")
    if digest(out / "questions.jsonl") != plan["questions_sha256"]:
        raise ValueError("Saved question data changed")
    for name, expected in plan["source_hashes"].items():
        if digest(out / "source" / name) != expected:
            raise ValueError(f"Saved code changed: {name}")
    rows = read_jsonl(out / "questions.jsonl")
    if len(rows) != plan["questions"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Saved question count/IDs differ")
    if plan["instructions"] != INSTRUCTIONS or plan["api_base_url"] != BASE_URL or plan["api_key_environment_variable"] != KEY_ENV:
        raise ValueError("Saved API protocol changed")
    validate_config(plan["config"])
    return plan, rows


def extract_boxed(text):
    """Same last-box and brace-counting rule as R-Zero; UNPARSED is the string None."""
    token = r"\boxed{"
    pos = text.rfind(token)
    if pos < 0:
        return "None"
    start, depth = pos + len(token), 1
    for i in range(start, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if not depth:
            return text[start:i].strip()
    return "None"


def response_record(row, raw, config, attempts, elapsed):
    texts, refusals = [], []
    for output in raw.get("output", []):
        if output.get("type") == "message":
            for item in output.get("content", []):
                if item.get("type") == "output_text" and item.get("text") is not None:
                    texts.append(item["text"])
                elif item.get("type") == "refusal":
                    refusals.append(item.get("refusal", ""))
    text = "".join(texts)
    boxed = extract_boxed(text)
    return {**row, "status": "received", "api_model_requested": config["model"],
            "api_model_returned": raw.get("model"), "response_id": raw.get("id"),
            "service_tier": raw.get("service_tier"),
            "response_status": raw.get("status"), "response": text, "boxed_answer": boxed,
            "answer_status": "unparsed" if boxed == "None" else ("empty" if boxed == "" else "parsed"),
            "refusals": refusals, "incomplete_details": raw.get("incomplete_details"),
            "api_error": raw.get("error"), "usage": raw.get("usage"),
            "attempts": attempts, "elapsed_seconds": round(elapsed, 3)}


def saved_response(out, index, row, config):
    path = out / "responses" / f"{index:06d}.json"
    if not path.exists():
        return None
    saved = read_json(path)
    record = saved["record"]
    expected = response_record(row, saved["raw_api_response"], config, record["attempts"], record["elapsed_seconds"])
    if record != expected or saved["request"] != request_for(row, config):
        raise ValueError(f"Saved response or request changed: {path}")
    return record


def error_record(row, config, error, attempts, secret):
    # SDK exception strings may include provider details; redact the actual key.
    message = str(error).replace(secret, "[REDACTED]") if secret else str(error)
    message = re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", message)
    return {**row, "status": "error", "api_model_requested": config["model"],
            "response": None, "boxed_answer": "None", "answer_status": "unparsed",
            "error": {"type": type(error).__name__, "http_status": getattr(error, "status_code", None),
                      "message": message[:2000]}, "attempts": attempts, "recorded_at": now()}


async def solve(out, plan, rows, client, stop, secret):
    from openai import APIConnectionError, APIStatusError, APITimeoutError
    config = plan["config"]
    semaphore = asyncio.Semaphore(config["concurrency"])
    done = sum(saved_response(out, i, row, config) is not None for i, row in enumerate(rows))
    print(f"[start] {done}/{len(rows)} responses already saved; model={config['model']}", flush=True)

    async def one(index, row):
        nonlocal done
        async with semaphore:
            if stop.is_set() or saved_response(out, index, row, config) is not None:
                return
            started = time.monotonic()
            for attempt in range(1, config["max_retries"] + 2):
                if stop.is_set():
                    return
                try:
                    response = await client.responses.create(**request_for(row, config))
                except (APIConnectionError, APITimeoutError, APIStatusError) as error:
                    code = getattr(error, "status_code", None)
                    body = getattr(error, "body", None)
                    error_code = body.get("code") if isinstance(body, dict) else None
                    fatal = code in (400, 401, 403, 404, 422) or error_code in ("insufficient_quota", "billing_hard_limit_reached")
                    retryable = not fatal and (code is None or code in (408, 409, 429) or code >= 500)
                    if retryable and attempt <= config["max_retries"]:
                        delay = min(60., 2. ** (attempt - 1) + random.random())
                        headers = getattr(getattr(error, "response", None), "headers", {})
                        try:
                            delay = max(delay, min(60., float(headers.get("retry-after", 0))))
                        except (TypeError, ValueError):
                            pass
                        print(f"[retry] {row['id']} attempt={attempt} http_status={code} delay={delay:.1f}s", flush=True)
                        try:
                            await asyncio.wait_for(stop.wait(), timeout=delay)
                            return
                        except asyncio.TimeoutError:
                            continue
                    write_json(out / "errors" / f"{index:06d}.json", error_record(row, config, error, attempt, secret))
                    print(f"[error] {row['id']} http_status={code}; details saved with credentials redacted", flush=True)
                    if fatal:
                        stop.set()
                    return
                raw = response.model_dump(mode="json")
                record = response_record(row, raw, config, attempt, time.monotonic() - started)
                # One atomic checkpoint includes the full response and exact request.
                write_json(out / "responses" / f"{index:06d}.json", {
                    "received_at": now(), "request": request_for(row, config), "record": record,
                    "raw_api_response": raw})
                done += 1
                print(f"[saved] {done}/{len(rows)} id={row['id']} api_status={record['response_status']} answer={record['answer_status']}", flush=True)
                return
    await asyncio.gather(*(one(i, row) for i, row in enumerate(rows)))


def assemble(out, plan, inputs):
    rows = []
    for i, row in enumerate(inputs):
        saved = saved_response(out, i, row, plan["config"])
        error = out / "errors" / f"{i:06d}.json"
        if saved is not None:
            rows.append(saved)
        elif error.exists():
            failed = read_json(error)
            if any(failed[k] != row[k] for k in ("id", "question")):
                raise ValueError("Saved error question differs")
            rows.append(failed)
        else:
            rows.append({**row, "status": "not_attempted", "api_model_requested": plan["config"]["model"],
                         "response": None, "boxed_answer": "None", "answer_status": "unparsed"})
    write_jsonl(out / "api_answers.jsonl", rows)
    received = [r for r in rows if r["status"] == "received"]
    total = Counter()
    for row in received:
        usage = row.get("usage") or {}
        total.update({name: usage.get(name) or 0 for name in ("input_tokens", "output_tokens", "total_tokens")})
        total["cached_input_tokens"] += (usage.get("input_tokens_details") or {}).get("cached_tokens") or 0
        total["reasoning_tokens"] += (usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
    summary = {"questions": len(rows), "received_responses": len(received),
               "request_status": dict(Counter(r["status"] for r in rows)),
               "response_status": dict(Counter(r["response_status"] for r in received)),
               "answer_status": dict(Counter(r["answer_status"] for r in received)),
               "refusals": sum(bool(r["refusals"]) for r in received), "usage": dict(total),
               "ground_truth_checked": False, "model": plan["config"]["model"],
               "api_key_environment_variable": KEY_ENV, "updated_at": now(),
               "output_sha256": digest(out / "api_answers.jsonl")}
    write_json(out / "summary.json", summary)
    return summary


async def execute_async(out, plan, rows):
    from openai import AsyncOpenAI
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    secret = api_key(plan.get("credentials"))
    async with AsyncOpenAI(api_key=secret, base_url=BASE_URL, max_retries=0,
                           timeout=plan["config"]["timeout"]) as client:
        await solve(out, plan, rows, client, stop, secret)


def execute(out):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Full API inference runs only in the CPU Slurm job")
    if HERE != out / "source":
        raise ValueError("Execute the frozen code snapshot")
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, rows = load_plan(out)
        write_json(out / f"environment-{os.environ['SLURM_JOB_ID']}.json", {
            "job_id": os.environ["SLURM_JOB_ID"], "python": sys.version, "executable": sys.executable,
            "openai_version": importlib.metadata.version("openai"), "api_key_environment_variable": KEY_ENV,
            "credential_source": plan.get("credentials", credential_source())})
        try:
            asyncio.run(execute_async(out, plan, rows))
        finally:
            summary = assemble(out, plan, rows)
            print(f"[summary] received={summary['received_responses']}/{len(rows)}; {out / 'api_answers.jsonl'}", flush=True)
        if summary["received_responses"] != len(rows) or any(status in summary["response_status"] for status in ("failed", "cancelled")):
            raise SystemExit(1)


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", allow_abbrev=False)
    prep.add_argument("--input", type=Path)
    prep.add_argument("--out", type=Path)
    prep.add_argument("--resume", type=Path)
    prep.add_argument("--expected-questions", type=int, default=500)
    prep.add_argument("--limit", type=int)
    prep.add_argument("--dry-run", action="store_true")
    prep.add_argument("--model")
    prep.add_argument("--max-output-tokens", type=int)
    prep.add_argument("--reasoning-effort", choices=("", "none", "minimal", "low", "medium", "high", "xhigh"))
    prep.add_argument("--temperature", type=float)
    prep.add_argument("--top-p", type=float)
    prep.add_argument("--concurrency", type=int)
    prep.add_argument("--timeout", type=float)
    prep.add_argument("--max-retries", type=int)
    stage = sub.add_parser("execute", allow_abbrev=False)
    stage.add_argument("--out", type=Path, required=True)
    return p


def main():
    args = parser().parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        execute(args.out.resolve())


if __name__ == "__main__":
    main()
