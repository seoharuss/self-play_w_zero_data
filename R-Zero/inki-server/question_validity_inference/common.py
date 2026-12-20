"""Shared experiment I/O and the original R-Zero prompt/format parser."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys

BASELINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASELINE))
from reward.answer_equiv import parse_challenger_output  # noqa: E402
from reward.prompts import challenger_chat  # noqa: E402


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("w") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    atomic_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def source_hashes():
    paths = list(Path(__file__).parent.glob("*.py"))
    paths += [BASELINE / "reward" / f for f in (
        "prompts.py", "answer_equiv.py", "verifier_client.py", "cosine_prompts.py")]
    return {str(p.relative_to(BASELINE)): file_hash(p) for p in sorted(paths)}


@contextlib.contextmanager
def experiment(out, manifest, resume=False):
    """Never reuse results for a different model, protocol, input or code revision."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another process owns {out}") from exc
        target = out / "manifest.json"
        if target.exists():
            if not resume:
                raise ValueError(f"Output exists: {out}; use --resume with identical settings")
            if read_json(target) != manifest:
                raise ValueError("Resume manifest mismatch; use a new output directory")
        else:
            if any(p.name != ".lock" for p in out.iterdir()):
                raise ValueError(f"Nonempty output without manifest: {out}")
            write_json(target, manifest)
        yield out


def final_view(raw, prompt_opens_think=False):
    """Diagnostic only. Never feed this back into the baseline's raw format metric.

    Strip only a leading reasoning envelope, never a later subproblem or box.
    An unfinished envelope has no final answer yet.
    """
    leading = raw.lstrip().startswith("<think>")
    if leading or prompt_opens_think:
        if "</think>" not in raw:
            return "", "unfinished"
        return raw.split("</think>", 1)[1].strip(), "complete"
    return raw, "absent"


def describe_question(raw, prompt_opens_think=False):
    parsed = parse_challenger_output(raw)
    final, reasoning = final_view(raw, prompt_opens_think)
    parsed_final = parse_challenger_output(final)
    question = None
    # Recover a unique question even when the claimed answer is missing/wrongly formatted.
    # Multiple question blocks are ambiguous; do not choose a convenient last block.
    if final.count("<question>") == final.count("</question>") == 1:
        start = final.index("<question>") + len("<question>")
        end = final.index("</question>")
        if end >= start:
            question = final[start:end].strip() or None
    return {
        "raw_format_ok": parsed is not None,
        "final_format_ok": parsed_final is not None,
        "final_response": final,
        "reasoning_envelope": reasoning,
        "question": question,
        "challenger_answer": parsed_final[1] if parsed_final else None,
        # Preserve case/punctuation: x and X may be different mathematical variables.
        "question_hash": digest(re.sub(r"\s+", " ", question).strip()) if question else None,
    }


def sample_seed(seed, index):
    return int(digest([seed, index])[:8], 16)


def checked_rows(path):
    rows = read_jsonl(path)
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate sample IDs: {path}")
    return rows
