#!/usr/bin/env python3
"""Choose among distinct Solver answers and compare with the saved R-Zero vote."""
from __future__ import annotations

import argparse
import asyncio
import collections
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import signal
import socket
import sys
import time

import majority_vote as mv

HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = HERE / "results/qwen3_4b_instruct_20261126_fixed"
SYSTEM = (
    "You are solving a mathematics problem. Reason step by step and select the candidate "
    "that best answers the question. Choose exactly one of the supplied candidate labels. "
    "End your response with exactly one <choice>LABEL</choice> tag, replacing LABEL with "
    "the selected label. Do not put the answer value inside this tag."
)
USER_TEMPLATE = (
    "Question:\n{question}\n\nCandidate answers (JSON):\n{candidates}\n\n"
    "Which candidate best answers the question? Select one label."
)


def candidates_from(row, seed):
    # Deduplicate answer strings, not full reasoning or semantic equivalence classes.
    answers = list(dict.fromkeys(s["boxed_answer"] for s in row["samples"]
                                if s["boxed_answer"] not in ("", "None")))
    key = hashlib.sha256(f"{seed}\0{row['id']}".encode()).digest()
    random.Random(int.from_bytes(key, "big")).shuffle(answers)
    return [{"label": chr(65 + i), "answer": a} for i, a in enumerate(answers)]


def chat(row, protocol):
    # Whitelist the only data that the selection model may see.
    return [{"role": "system", "content": protocol["system_prompt"]},
            {"role": "user", "content": protocol["user_template"].format(
                question=row["question"], candidates=json.dumps(row["candidates"], ensure_ascii=False))}]


def parse_choice(text, candidates):
    tags = re.findall(r"<choice>\s*([A-Z])\s*</choice>", text, flags=re.I)
    # Reject multiple or malformed tags instead of guessing from the reasoning.
    if (len(tags) != 1 or len(re.findall(r"<\s*/?\s*choice\b", text, flags=re.I)) != 2):
        return None, None
    label = tags[0].upper()
    answer = next((c["answer"] for c in candidates if c["label"] == label), None)
    return (label, answer) if answer is not None else (None, None)


def prepare(args):
    if args.resume:
        if args.source or args.out or args.limit is not None or args.batch_size != 16 or args.order_seed != 20261126:
            raise ValueError("--resume retains the saved input, code, environment and settings")
        out = args.resume.resolve()
        load_plan(out)
        print(out)
        return
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("Batch size and limit must be positive")
    source = (args.source or DEFAULT_SOURCE).resolve()
    old = mv.read_json(source / "plan.json")
    summary = mv.read_json(source / "summary.json")
    source_file = source / "majority_vote.jsonl"
    source_hash = mv.digest(source_file)
    if source_hash != summary["output_sha256"]:
        raise ValueError("Source majority_vote.jsonl differs from its completed summary")
    rows = mv.read_jsonl(source_file)
    if len(rows) != summary["questions"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Source question count or IDs differ")
    for row in rows:
        mv.validate_vote(row)
    if args.limit is not None:
        rows = rows[:args.limit]
    inputs = [{"id": r["id"], "question": r["question"],
               "candidates": candidates_from(r, args.order_seed)} for r in rows]
    refs = [{"id": r["id"], "majority_vote": r["majority_vote"],
             "comparison_eligible": r["majority_vote"]["answer"] not in ("", "None")} for r in rows]
    protocol = {
        "system_prompt": SYSTEM, "user_template": USER_TEMPLATE,
        "deduplication": "Exact boxed-answer string; exclude empty strings and UNPARSED sentinel None",
        "candidate_order": "Per-question SHA256(seed, id)-seeded shuffle", "order_seed": args.order_seed,
        "responses_per_question": 1, "sampling": old["protocol"]["sampling"],
        "engine_seed": old["protocol"]["engine_seed"], "batch_size": args.batch_size,
        "prompt_token_limit": old["protocol"]["prompt_token_limit"],
        "solver_max_model_len": old["protocol"]["solver_max_model_len"],
        "comparison": "Frozen source R-Zero _same_answer and CoSineVerifier (both directions)",
        "denominator": "Valid original majority answer; invalid selections count as disagreement",
    }
    out = (args.out or HERE / "results" / time.strftime("candidate_choice_%Y%m%dT%H%M%SZ")).resolve()
    plan = {"schema": 1, "experiment": "distinct_candidate_choice", "env": sys.prefix,
            "source_run": str(source), "source_sha256": source_hash,
            "source_plan_sha256": mv.digest(source / "plan.json"), "models": old["models"],
            "questions": len(inputs), "protocol": protocol, "packages": mv.packages(),
            "candidate_count_histogram": dict(sorted(collections.Counter(len(r["candidates"]) for r in inputs).items())),
            "comparable_questions": sum(r["comparison_eligible"] for r in refs)}
    if args.dry_run:
        print(json.dumps({"run_directory": str(out), **plan}, ensure_ascii=False, indent=2))
        return
    if out.exists():
        raise ValueError("Output exists; choose a new --out or use --resume")
    if Path(sys.prefix).resolve() != Path(old["env"]).resolve() or plan["packages"] != old["packages"]:
        raise ValueError("Use the same Conda environment and package versions as the source run")
    for model in plan["models"].values():
        mv.check_weights(model["path"])
    out.mkdir(parents=True)
    mv.snapshot(out)
    frozen = mv.source_directory(out)
    for name in ("candidate_choice.py", "run_candidate_choice.sh"):
        shutil.copy2(HERE / name, frozen / name)
    # Comparison must use the old run's actual helper code, even if the baseline changed.
    for name in mv.SHARED:
        relative = f"R-Zero/reward/{name}"
        original = source / "source" / relative
        if mv.digest(original) != old["source_hashes"][relative]:
            raise ValueError(f"Source helper changed: {relative}")
        shutil.copy2(original, out / "source" / relative)
    plan["source_hashes"] = {str(p.relative_to(out / "source")): mv.digest(p)
                             for p in (out / "source").rglob("*") if p.is_file()}
    mv.write_jsonl(out / "unique_answers.jsonl", inputs)
    mv.write_jsonl(out / "references.jsonl", refs)
    plan["data_hashes"] = {name: mv.digest(out / name) for name in ("unique_answers.jsonl", "references.jsonl")}
    mv.write_json(out / "plan.json", plan)
    print(out)


def load_plan(out):
    plan = mv.read_json(out / "plan.json")
    if Path(sys.prefix).resolve() != Path(plan["env"]).resolve() or mv.packages() != plan["packages"]:
        raise ValueError("Environment differs from the saved plan")
    for name, expected in plan["data_hashes"].items():
        if mv.digest(out / name) != expected:
            raise ValueError(f"Saved input changed: {name}")
    for name, expected in plan["source_hashes"].items():
        if mv.digest(out / "source" / name) != expected:
            raise ValueError(f"Saved code changed: {name}")
    rows = mv.read_jsonl(out / "unique_answers.jsonl")
    refs = mv.read_jsonl(out / "references.jsonl")
    if len(rows) != plan["questions"] or [r["id"] for r in rows] != [r["id"] for r in refs]:
        raise ValueError("Saved question IDs differ")
    for model in plan["models"].values():
        mv.check_weights(model["path"])
    return plan, rows, refs


def selection(row, response=None, **metadata):
    label, answer = parse_choice(response or "", row["candidates"])
    return {**row, "selection": {"status": "no_candidates" if not row["candidates"] else (
                "ok" if label is not None else "invalid_selection"),
            "label": label, "answer": answer, "response": response, **metadata}}


def validate_selection(row):
    selected = row["selection"]
    expected = selection(row, selected["response"])["selection"]
    if any(selected[k] != v for k, v in expected.items()):
        raise ValueError("Saved selection differs from strict tag parsing")


def saved_batch(out, start, batch):
    saved = mv.completed(out / "selections" / f"{start:06d}.jsonl", batch, validate_selection)
    if saved is not None and any(r["candidates"] != q["candidates"] for r, q in zip(saved, batch, strict=True)):
        raise ValueError("Saved candidate order differs")
    return saved


def generate(out):
    mv.worker_guard()
    plan, rows, _ = load_plan(out)
    from prompts import render
    from vllm import LLM, SamplingParams
    p = plan["protocol"]
    engine = LLM(model=plan["models"]["solver"]["path"], dtype="bfloat16", tensor_parallel_size=1,
                 seed=p["engine_seed"], generation_config="vllm", max_model_len=p["solver_max_model_len"],
                 gpu_memory_utilization=0.7)
    tokenizer = engine.get_tokenizer()
    if tokenizer.eos_token_id is None:
        raise ValueError("Solver tokenizer must define EOS")
    sp = SamplingParams(n=1, **p["sampling"], stop_token_ids=[tokenizer.eos_token_id])
    size = p["batch_size"]
    for start in range(0, len(rows), size):
        batch = rows[start:start + size]
        if saved_batch(out, start, batch) is not None:
            continue
        active = [r for r in batch if r["candidates"]]
        prompts = render(tokenizer, [chat(r, p) for r in active])
        lengths = [len(tokenizer.encode(text, add_special_tokens=False)) for text in prompts]
        if any(n > p["prompt_token_limit"] for n in lengths):
            raise ValueError("Candidate prompt exceeds the saved token limit; no truncation applied")
        outputs = engine.generate(prompts, sampling_params=sp, use_tqdm=True) if active else []
        answers = {}
        for row, prompt, length, result in zip(active, prompts, lengths, outputs, strict=True):
            if len(result.outputs) != 1:
                raise ValueError("Expected one choice response per question")
            c = result.outputs[0]
            answers[row["id"]] = selection(row, c.text, prompt=prompt, prompt_tokens=length,
                output_tokens=len(c.token_ids), finish_reason=c.finish_reason, stop_reason=c.stop_reason)
        saved = [answers[r["id"]] if r["candidates"] else selection(r) for r in batch]
        mv.write_jsonl(out / "selections" / f"{start:06d}.jsonl", saved)
        print(f"[choose] {min(start + size, len(rows))}/{len(rows)} questions", flush=True)


async def compare_batch(rows, refs, urls):
    from answer_equiv import Verifier, _same_answer, log_stats
    async with Verifier(urls) as verifier:
        async def compare(row, ref):
            eligible = ref["comparison_eligible"]
            answer = row["selection"]["answer"]
            reference = ref["majority_vote"]["answer"]
            exact = answer == reference if eligible else None
            equivalent = (await _same_answer(verifier, row["question"], answer, reference)
                          if eligible and answer is not None else (False if eligible else None))
            return {**row, "majority_vote": ref["majority_vote"], "comparison_eligible": eligible,
                    "exact_match": exact, "rzero_equivalent_match": equivalent,
                    "ground_truth_checked": False}
        results = await asyncio.gather(*(compare(r, ref) for r, ref in zip(rows, refs, strict=True)))
        log_stats("candidate_choice", verifier.stats)
        return results, dict(verifier.stats)


def summarize(rows):
    def cohort(items):
        eligible = [r for r in items if r["comparison_eligible"]]
        exact = sum(r["exact_match"] is True for r in eligible)
        equivalent = sum(r["rzero_equivalent_match"] is True for r in eligible)
        return {"questions": len(items), "comparable_questions": len(eligible),
                "valid_selections": sum(r["selection"]["status"] == "ok" for r in items),
                "exact_matches": exact, "exact_agreement": exact / len(eligible) if eligible else None,
                "rzero_equivalent_matches": equivalent,
                "rzero_equivalent_agreement": equivalent / len(eligible) if eligible else None}
    return {"all": cohort(rows),
            "single_candidate": cohort([r for r in rows if len(r["candidates"]) == 1]),
            "multiple_candidates": cohort([r for r in rows if len(r["candidates"]) > 1]),
            "unparsed_majority": sum(not r["comparison_eligible"] for r in rows),
            "selection_status": dict(collections.Counter(r["selection"]["status"] for r in rows)),
            "ground_truth_checked": False}


def execute(out):
    mv.worker_guard()
    if HERE != mv.source_directory(out):
        raise ValueError("Execute the frozen code snapshot")
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, inputs, refs = load_plan(out)
        import torch
        if torch.cuda.device_count() != 1:
            raise ValueError("Request exactly one GPU")
        mv.write_json(out / f"environment-{os.environ['SLURM_JOB_ID']}.json", {
            "python": sys.version, "executable": sys.executable, "packages": mv.packages(),
            "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
            "job_id": os.environ["SLURM_JOB_ID"]})
        def terminate(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, terminate)
        mv.tool_selftest()
        size = plan["protocol"]["batch_size"]
        starts = list(range(0, len(inputs), size))
        if any(saved_batch(out, i, inputs[i:i+size]) is None for i in starts):
            with mv.child([sys.executable, str(HERE / "candidate_choice.py"), "generate", "--out", str(out)],
                          out / "generation.log") as proc:
                if proc.wait() != 0:
                    raise RuntimeError("Choice generation failed; see generation.log. Completed batches can resume.")
        choices = [r for i in starts for r in saved_batch(out, i, inputs[i:i+size])]
        mv.write_jsonl(out / "selection_responses.jsonl", choices)
        missing = [i for i in starts if not (out / "comparisons" / f"{i:06d}.json").exists()]
        if missing:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            url = f"http://127.0.0.1:{port}"
            argv = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model",
                    plan["models"]["verifier"]["path"], "--served-model-name", mv.REPOS["verifier"],
                    "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16",
                    "--tensor-parallel-size", "1", "--gpu-memory-utilization", "0.5",
                    "--max-model-len", "16384", "--generation-config", "vllm"]
            with mv.child(argv, out / "verifier.log") as proc:
                mv.wait_healthy(proc, url)
                from verifier_client import selftest
                selftest([url])
                for i in missing:
                    result, stats = asyncio.run(compare_batch(choices[i:i+size], refs[i:i+size], [url]))
                    mv.write_json(out / "comparisons" / f"{i:06d}.json", {"rows": result, "verifier_stats": stats})
                    print(f"[compare] {min(i + size, len(inputs))}/{len(inputs)} questions", flush=True)
        results, stats = [], collections.Counter()
        for i in starts:
            batch = mv.read_json(out / "comparisons" / f"{i:06d}.json")
            if [r["id"] for r in batch["rows"]] != [r["id"] for r in inputs[i:i+size]]:
                raise ValueError("Saved comparison IDs differ")
            for row, choice, ref in zip(batch["rows"], choices[i:i+size], refs[i:i+size], strict=True):
                if (any(row[k] != v for k, v in choice.items()) or row["majority_vote"] != ref["majority_vote"]
                        or row["comparison_eligible"] != ref["comparison_eligible"]):
                    raise ValueError("Saved comparison input differs")
            results.extend(batch["rows"])
            stats.update(batch["verifier_stats"])
        mv.write_jsonl(out / "candidate_choice.jsonl", results)
        mv.write_json(out / "summary.json", {**summarize(results), "verifier_stats": dict(stats),
                      "output_sha256": mv.digest(out / "candidate_choice.jsonl")})
        print(f"[done] {out / 'candidate_choice.jsonl'}", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", allow_abbrev=False)
    prep.add_argument("--source", type=Path, help="Completed majority-vote run directory")
    prep.add_argument("--out", type=Path)
    prep.add_argument("--limit", type=int)
    prep.add_argument("--batch-size", type=int, default=16)
    prep.add_argument("--order-seed", type=int, default=20261126)
    prep.add_argument("--resume", type=Path)
    prep.add_argument("--dry-run", action="store_true")
    for name in ("execute", "generate"):
        stage = sub.add_parser(name)
        stage.add_argument("--out", type=Path, required=True)
    return p


def main():
    args = parser().parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        {"execute": execute, "generate": generate}[args.command](args.out.resolve())


if __name__ == "__main__":
    main()
