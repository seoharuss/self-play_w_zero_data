#!/usr/bin/env python3
"""Compare saved GPT answers with every Qwen candidate using frozen R-Zero grading."""
import argparse
import asyncio
import collections
import fcntl
import os
from pathlib import Path
import shutil
import signal
import socket
import sys
import time

import majority_vote as mv

HERE = Path(__file__).resolve().parent
CHOICE = HERE / "results/candidate_choice_qwen3_4b_instruct_20261126T045714Z"
GPT = HERE / "results/api_solver_gpt-6.1-terra_20261126T085919Z"


def available(answer):
    return isinstance(answer, str) and answer not in ("", "None")


def prepare(args):
    if args.resume:
        load(args.resume.resolve())
        print(args.resume.resolve())
        return
    choice, gpt = CHOICE.resolve(), GPT.resolve()
    cp, gp = mv.read_json(choice / "plan.json"), mv.read_json(gpt / "plan.json")
    paths = {"choice": choice / "candidate_choice.jsonl", "gpt": gpt / "api_answers.jsonl"}
    for key, path in paths.items():
        if mv.digest(path) != mv.read_json(path.parent / "summary.json")["output_sha256"]:
            raise ValueError(f"Source output changed: {key}")
    choices = mv.read_jsonl(paths["choice"])
    answers = mv.read_jsonl(paths["gpt"])
    if len(choices) != 500 or len(answers) != 500 or len({r["id"] for r in answers}) != 500:
        raise ValueError("Expected 500 unique questions in both completed experiments")
    lookup = {r["id"]: r for r in answers}
    rows = []
    for r in choices:
        g = lookup[r["id"]]
        if g["question"] != r["question"] or g["status"] != "received":
            raise ValueError("Question mismatch or missing GPT response")
        rows.append({"id": r["id"], "question": r["question"], "candidates": r["candidates"],
                     "majority_vote": r["majority_vote"], "selection_answer": r["selection"]["answer"],
                     "selection_status": r["selection"]["status"], "old_equivalent_match": r["rzero_equivalent_match"],
                     "gpt_answer": g["boxed_answer"], "gpt_response_status": g["response_status"]})
    out = (args.out or HERE / "results" / time.strftime("gpt_reference_analysis_%Y%m%dT%H%M%SZ", time.gmtime())).resolve()
    plan = {"questions": len(rows), "env": sys.prefix, "packages": mv.packages(),
            "choice_run": str(choice), "gpt_run": str(gpt), "gpt_model": gp["config"]["model"],
            "sources": {k: {"path": str(p), "sha256": mv.digest(p)} for k, p in paths.items()},
            "verifier": cp["models"]["verifier"], "batch_size": 16,
            "protocol": "Original R-Zero _same_answer, bidirectional CoSineVerifier; unknown verdicts separately recorded"}
    if args.dry_run:
        print({"out": str(out), "questions": len(rows), "verifier": plan["verifier"]["repo"]})
        return
    if out.exists():
        raise ValueError("Use a new output directory or --resume")
    mv.check_weights(plan["verifier"]["path"])
    out.mkdir(parents=True)
    mv.snapshot(out)
    for name in ("gpt_comparison.py", "run_gpt_comparison.sh"):
        shutil.copy2(HERE / name, mv.source_directory(out) / name)
    for name in mv.SHARED:
        relative = f"R-Zero/reward/{name}"
        original = choice / "source" / relative
        if mv.digest(original) != cp["source_hashes"][relative]:
            raise ValueError("Original comparison helper changed")
        shutil.copy2(original, out / "source" / relative)
    mv.write_jsonl(out / "questions.jsonl", rows)
    plan["input_sha256"] = mv.digest(out / "questions.jsonl")
    plan["source_hashes"] = {str(p.relative_to(out / "source")): mv.digest(p)
                             for p in (out / "source").rglob("*") if p.is_file()}
    mv.write_json(out / "plan.json", plan)
    print(out)


def load(out):
    p = mv.read_json(out / "plan.json")
    if Path(sys.prefix).resolve() != Path(p["env"]).resolve() or mv.packages() != p["packages"]:
        raise ValueError("Use the original environment")
    if mv.digest(out / "questions.jsonl") != p["input_sha256"]:
        raise ValueError("Input changed")
    for name, sha in p["source_hashes"].items():
        if mv.digest(out / "source" / name) != sha:
            raise ValueError(f"Frozen source changed: {name}")
    rows = mv.read_jsonl(out / "questions.jsonl")
    if len(rows) != p["questions"]:
        raise ValueError("Question count differs")
    return p, rows


async def compare_question(row, urls):
    from answer_equiv import Verifier, _same_answer
    from verifier_client import trivially_decided
    g = row["gpt_answer"]
    cache = {}
    async with Verifier(urls) as verifier:
        async def pair(answer):
            if answer in cache:
                return cache[answer]
            if not available(g) or not available(answer):
                result = {"match": None, "exact": None, "decisive": False, "method": "unparsed", "stats": {}}
            else:
                before = verifier.stats.copy()
                match = await _same_answer(verifier, row["question"], g, answer)
                delta = dict(verifier.stats - before)
                method = ("exact" if g == answer else "rzero_no_heuristic" if "no " in g.lower() and "no " in answer.lower()
                          else "integer_or_whitespace" if trivially_decided(g, answer) is not None else "cosine_model")
                result = {"match": match, "exact": g == answer,
                          "decisive": not (delta.get("no_verdict") or delta.get("bad_request")),
                          "method": method, "stats": delta}
            cache[answer] = result
            return result
        majority = await pair(row["majority_vote"]["answer"])
        selected = await pair(row["selection_answer"])
        candidates = [{**c, "comparison": await pair(c["answer"])} for c in row["candidates"]]
        hits = [c["label"] for c in candidates if c["comparison"]["match"] is True]
        coverage = (True if hits else False if available(g) and candidates and all(c["comparison"]["decisive"] for c in candidates) else None)
        m, s = majority["match"], selected["match"]
        support = ("unresolved" if not majority["decisive"] or not selected["decisive"]
                   else "both" if m and s else "majority_only" if m else "selection_only" if s else "neither")
        return {**row, "gpt_vs_majority": majority, "gpt_vs_selection": selected,
                "gpt_vs_candidates": candidates, "gpt_in_candidates": coverage, "gpt_matching_labels": hits,
                "support": support, "old_valid_disagreement": row["selection_status"] == "ok" and row["old_equivalent_match"] is False,
                "verifier_stats": dict(verifier.stats)}


def summarize(rows):
    def group(items):
        comparable = [r for r in items if available(r["gpt_answer"]) and available(r["majority_vote"]["answer"])]
        decisive = [r for r in comparable if r["gpt_vs_majority"]["decisive"]]
        mismatches = [r for r in decisive if r["gpt_vs_majority"]["match"] is False]
        return {"questions": len(items), "gpt_majority_comparable": len(comparable), "decisive_comparisons": len(decisive),
                "gpt_majority_matches": sum(r["gpt_vs_majority"]["match"] is True for r in decisive),
                "gpt_majority_mismatches": len(mismatches), "unknown_majority_comparisons": len(comparable)-len(decisive),
                "mismatch_candidate_coverage": dict(collections.Counter(str(r["gpt_in_candidates"]) for r in mismatches)),
                "supports": dict(collections.Counter(r["support"] for r in items)),
                "old_valid_disagreements": sum(r["old_valid_disagreement"] for r in items)}
    stats = collections.Counter()
    for r in rows: stats.update(r["verifier_stats"])
    return {"all": group(rows), "training_filter_kept": group([r for r in rows if r["majority_vote"]["rzero_filter_keep"]]),
            "old_valid_disagreements": group([r for r in rows if r["old_valid_disagreement"]]),
            "unanimous": group([r for r in rows if r["majority_vote"]["count"] == 10]),
            "verifier_stats": dict(stats), "gpt_is_reference_not_certified_ground_truth": True}


def execute(out):
    mv.worker_guard()
    if HERE != mv.source_directory(out): raise ValueError("Run the frozen snapshot")
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        p, rows = load(out)
        import torch
        if torch.cuda.device_count() != 1: raise ValueError("Request one GPU")
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128+signum))
        mv.tool_selftest()
        size = p["batch_size"]
        missing = [i for i in range(0,len(rows),size) if not (out/"batches"/f"{i:06d}.jsonl").exists()]
        if missing:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
            url=f"http://127.0.0.1:{port}"
            argv=[sys.executable,"-m","vllm.entrypoints.openai.api_server","--model",p["verifier"]["path"],
                  "--served-model-name",p["verifier"]["repo"],"--host","127.0.0.1","--port",str(port),
                  "--dtype","bfloat16","--tensor-parallel-size","1","--gpu-memory-utilization","0.5",
                  "--max-model-len","16384","--generation-config","vllm"]
            with mv.child(argv,out/"verifier.log") as proc:
                mv.wait_healthy(proc,url)
                from verifier_client import selftest
                selftest([url])
                async def batch(items):return await asyncio.gather(*(compare_question(r,[url]) for r in items))
                for i in missing:
                    result=asyncio.run(batch(rows[i:i+size]))
                    mv.write_jsonl(out/"batches"/f"{i:06d}.jsonl",result)
                    print(f"[compare] {min(i+size,len(rows))}/{len(rows)}",flush=True)
        results=[]
        for i in range(0,len(rows),size):
            batch=mv.read_jsonl(out/"batches"/f"{i:06d}.jsonl")
            if [r['id'] for r in batch]!=[r['id'] for r in rows[i:i+size]]:raise ValueError("Saved batch IDs differ")
            if any(any(r[k]!=v for k,v in source.items()) for r,source in zip(batch,rows[i:i+size],strict=True)):
                raise ValueError("Saved comparison inputs differ")
            results.extend(batch)
        mv.write_jsonl(out/"gpt_comparison.jsonl",results)
        mv.write_json(out/"summary.json",{**summarize(results),"output_sha256":mv.digest(out/"gpt_comparison.jsonl")})
        print(f"[done] {out/'gpt_comparison.jsonl'}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    prep=sub.add_parser("prepare");prep.add_argument("--out",type=Path);prep.add_argument("--resume",type=Path);prep.add_argument("--dry-run",action="store_true")
    run=sub.add_parser("execute");run.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    prepare(args) if args.command=="prepare" else execute(args.out.resolve())
