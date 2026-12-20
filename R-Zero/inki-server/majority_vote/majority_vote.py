#!/usr/bin/env python3
"""One-job R-Zero majority voting; prepare on login, infer only in Slurm."""
from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import fcntl
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parents[1]
REPOS = {"solver": "Qwen/Qwen3-4B-Instruct-2507", "verifier": "Nanbeige/CoSineVerifier-Tool-4B"}
SHARED = ("prompts.py", "answer_equiv.py", "verifier_client.py", "cosine_prompts.py", "tool_sandbox.py")
PACKAGES = ("vllm", "torch", "transformers", "huggingface-hub", "aiohttp", "pint")
N = 10
# Inki run.sh applies this Solver response cap to new training/reward/filter snapshots.
MAX_TOKENS = 12288
PROMPT_LIMIT = 4096
sys.path.insert(0, str(BASELINE / "reward"))


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def write_json(path, value):
    atomic(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path, rows):
    atomic(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def questions(path, limit=None):
    rows = read_jsonl(path)
    if not rows or (limit is not None and limit < 1):
        raise ValueError("Input must be nonempty and --limit must be positive")
    ids, texts = set(), set()
    for r in rows:
        if not isinstance(r.get("id"), str) or not r["id"] or r["id"] in ids:
            raise ValueError("Each question needs a unique, nonempty string id")
        if not isinstance(r.get("question"), str) or not r["question"].strip():
            raise ValueError("Each question needs nonempty text")
        if r.get("validity") != "VALID":
            raise ValueError(f"Input question was not judged VALID: {r['id']}")
        text = " ".join(r["question"].split())
        if text in texts:
            raise ValueError("Duplicate question text")
        ids.add(r["id"])
        texts.add(text)
    return rows if limit is None else rows[:limit]


def packages():
    return {name: importlib.metadata.version(name) for name in PACKAGES}


def install_missing_pint(cache, offline):
    try:
        importlib.metadata.version("pint")
    except importlib.metadata.PackageNotFoundError:
        if offline or os.environ.get("SLURM_JOB_ID"):
            raise ValueError("Pint is missing in r-self2. Run bash run_majority_vote.sh on login first.")
        cache.mkdir(parents=True, exist_ok=True)
        constraints = cache / "installed-constraints.txt"
        atomic(constraints, "".join(sorted(
            f"{d.metadata['Name']}=={d.version}\n" for d in importlib.metadata.distributions()
        )))
        subprocess.run([sys.executable, "-m", "pip", "install", "--constraint", str(constraints),
                        "pint==0.24.4"], check=True, stdout=sys.stderr)


def check_weights(path):
    path = Path(path)
    for name in ("config.json", "tokenizer_config.json"):
        if not (path / name).is_file():
            raise ValueError(f"Missing model file: {path / name}")
    index = path / "model.safetensors.index.json"
    names = set(read_json(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not names or any(not (path / n).is_file() or (path / n).stat().st_size == 0 for n in names):
        raise ValueError(f"Incomplete model weights: {path}")
    return path


def resolve_model(repo, caches, offline):
    from huggingface_hub import HfApi, snapshot_download
    for cache in caches:
        try:
            path = check_weights(snapshot_download(repo, cache_dir=str(cache), local_files_only=True))
            return {"repo": repo, "path": str(path), "revision": path.name}
        except (OSError, ValueError):
            pass
        # A download pinned to a commit SHA need not create refs/main. Reuse
        # complete commit snapshots directly instead of reporting a false miss.
        snapshots = Path(cache) / ("models--" + repo.replace("/", "--")) / "snapshots"
        if snapshots.is_dir():
            candidates = sorted((p for p in snapshots.iterdir() if p.is_dir()),
                                key=lambda p: p.stat().st_mtime, reverse=True)
            for candidate in candidates:
                if len(candidate.name) != 40 or any(c not in "0123456789abcdef" for c in candidate.name):
                    continue
                try:
                    path = check_weights(candidate)
                    return {"repo": repo, "path": str(path.resolve()), "revision": path.name}
                except (OSError, ValueError):
                    continue
    if offline:
        raise ValueError(f"Model not cached: {repo}. Run bash run_majority_vote.sh on login first.")
    revision = HfApi().model_info(repo).sha
    path = check_weights(snapshot_download(
        repo, revision=revision, cache_dir=str(caches[0]),
        allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt", "*.model", "*.tiktoken"],
    ))
    return {"repo": repo, "path": str(path), "revision": revision}


def snapshot(out):
    root = BASELINE.parent
    relative = [f"R-Zero/reward/{name}" for name in SHARED]
    archive = subprocess.run(["git", "archive", "HEAD", *relative], cwd=root,
                             capture_output=True, check=True).stdout
    target = out / "source"
    target.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(target, filter="data")
    # Keep authorized uncommitted fixes, byte-for-byte, in the frozen snapshot.
    for name in relative:
        shutil.copy2(root / name, target / name)
    local = target / HERE.relative_to(root)
    local.mkdir(parents=True)
    for name in ("majority_vote.py", "run_majority_vote.sh", "environment.sh"):
        shutil.copy2(HERE / name, local / name)
    return {str(p.relative_to(target)): digest(p) for p in target.rglob("*") if p.is_file()}


def source_directory(out):
    return out / "source/R-Zero/inki-server/majority_vote"


def protocol(seed, batch_size):
    from prompts import SOLVER_SAMPLING, SOLVER_SYSTEM
    return {"samples_per_question": N, "sampling": dict(SOLVER_SAMPLING, top_k=-1, max_tokens=MAX_TOKENS),
            "system_prompt": SOLVER_SYSTEM, "prompt_token_limit": PROMPT_LIMIT,
            "solver_max_model_len": PROMPT_LIMIT + MAX_TOKENS, "engine_seed": seed,
            "sampling_seed": None, "batch_size": batch_size,
            "voting": "R-Zero answer_equiv._cluster_one; filter drops empty strings before voting",
            "unparsed_answer": "None", "verifier_max_model_len": 16384,
            "verifier_temperature": 0.0, "verifier_turn_max_tokens": 1024,
            "engine": {"dtype": "bfloat16", "tensor_parallel_size": 1, "generation_config": "vllm"}}


def prepare(args):
    if args.batch_size < 1 or args.seed < 0:
        raise ValueError("--batch-size must be positive and --seed nonnegative")
    if args.resume:
        if args.input or args.out or args.limit is not None or args.batch_size != 16 or args.seed != 0:
            raise ValueError("--resume uses only the saved input, models, code and settings")
        out = args.resume.resolve()
        plan = read_json(out / "plan.json")
        if Path(sys.prefix).resolve() != Path(plan["env"]).resolve():
            raise ValueError("Resume requires the original Conda environment")
        if not (source_directory(out) / "majority_vote.py").is_file():
            raise ValueError("Missing saved code snapshot")
    else:
        inp = (args.input or HERE / "question_data/qwen35_27b_valid_questions.jsonl").resolve()
        rows = questions(inp, args.limit)
        out = (args.out or HERE / "results" / time.strftime("qwen3_4b_instruct_%Y%m%dT%H%M%SZ")).resolve()
        plan = {"schema": 1, "env": sys.prefix, "input_original": str(inp), "input_sha256": digest(inp),
                "limit": args.limit, "questions": len(rows), "protocol": protocol(args.seed, args.batch_size)}
        if not args.dry_run:
            if out.exists():
                raise ValueError("Output exists; use a new --out or --resume <run_dir>")
            install_missing_pint(HERE / "cache/setup", args.offline)
            plan["packages"] = packages()
            caches = [HERE / "cache/huggingface/hub", BASELINE / "inki-server/cache/huggingface/hub"]
            plan["models"] = {name: resolve_model(repo, caches, args.offline) for name, repo in REPOS.items()}
            out.mkdir(parents=True)
            plan["source_hashes"] = snapshot(out)
            shutil.copy2(inp, out / "questions.jsonl")
            write_json(out / "plan.json", plan)
    if args.dry_run:
        print(json.dumps({"run_directory": str(out), **plan}, ensure_ascii=False, indent=2))
        print("No files, model downloads, package installs, GPU work or submissions performed.")
    else:
        print(out)


def load_plan(out):
    plan = read_json(out / "plan.json")
    if digest(out / "questions.jsonl") != plan["input_sha256"]:
        raise ValueError("Saved input hash changed")
    for relative, expected in plan["source_hashes"].items():
        if digest(out / "source" / relative) != expected:
            raise ValueError(f"Saved code changed: {relative}")
    if Path(sys.prefix).resolve() != Path(plan["env"]).resolve() or packages() != plan["packages"]:
        raise ValueError("Environment differs from the saved plan")
    rows = questions(out / "questions.jsonl", plan["limit"])
    if len(rows) != plan["questions"]:
        raise ValueError("Saved question count differs")
    for model in plan["models"].values():
        check_weights(model["path"])
    return plan, rows


def worker_guard():
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_JOB_NODELIST"):
        raise ValueError("Inference runs only inside the submitted Slurm job")
    if int(os.environ.get("SLURM_NNODES", "1")) != 1:
        raise ValueError("This experiment requires one node and one GPU")


def completed(path, expected, validator):
    if not path.exists():
        return None
    rows = read_jsonl(path)
    if ([r["id"] for r in rows] != [r["id"] for r in expected]
            or any(r["question"] != q["question"] for r, q in zip(rows, expected))):
        raise ValueError(f"Saved batch IDs differ: {path}")
    for r in rows:
        validator(r)
    return rows


def validate_responses(row):
    from answer_equiv import extract_boxed_content
    if len(row["samples"]) != N:
        raise ValueError("A question must have exactly ten responses")
    for i, sample in enumerate(row["samples"]):
        if sample["index"] != i or sample["boxed_answer"] != extract_boxed_content(sample["response"]):
            raise ValueError("Saved response extraction differs from R-Zero")


def generate(out):
    worker_guard()
    plan, rows = load_plan(out)
    from prompts import render, solver_chat
    from answer_equiv import extract_boxed_content
    from vllm import LLM, SamplingParams
    engine = LLM(model=plan["models"]["solver"]["path"], dtype="bfloat16", tensor_parallel_size=1,
                 seed=plan["protocol"]["engine_seed"], generation_config="vllm",
                 max_model_len=PROMPT_LIMIT + MAX_TOKENS, gpu_memory_utilization=0.7)
    tokenizer = engine.get_tokenizer()
    if tokenizer.eos_token_id is None:
        raise ValueError("Solver tokenizer must define an EOS token")
    sp = SamplingParams(n=N, **plan["protocol"]["sampling"], stop_token_ids=[tokenizer.eos_token_id])
    size = plan["protocol"]["batch_size"]
    all_rows = []
    for start in range(0, len(rows), size):
        batch = rows[start:start + size]
        path = out / "responses" / f"{start:06d}.jsonl"
        saved = completed(path, batch, validate_responses)
        if saved is None:
            prompts = render(tokenizer, [solver_chat(r["question"]) for r in batch])
            lengths = [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
            if any(n > PROMPT_LIMIT for n in lengths):
                raise ValueError("Question prompt exceeds 4096 tokens; no truncation was applied")
            outputs = engine.generate(prompts, sampling_params=sp, use_tqdm=True)
            if len(outputs) != len(batch):
                raise ValueError("Solver returned the wrong number of questions")
            saved = []
            for row, prompt, length, result in zip(batch, prompts, lengths, outputs, strict=True):
                samples = [{"index": i, "response": c.text, "boxed_answer": extract_boxed_content(c.text),
                            "output_tokens": len(c.token_ids), "finish_reason": c.finish_reason,
                            "stop_reason": c.stop_reason} for i, c in enumerate(result.outputs)]
                item = {**row, "solver_model": REPOS["solver"], "prompt": prompt,
                        "prompt_tokens": length, "samples": samples}
                validate_responses(item)
                saved.append(item)
            write_jsonl(path, saved)
        all_rows.extend(saved)
        print(f"[generate] {len(all_rows)}/{len(rows)} questions", flush=True)
    write_jsonl(out / "responses.jsonl", all_rows)


async def vote_batch(rows, urls):
    from answer_equiv import Verifier, _cluster_one, log_stats
    async with Verifier(urls) as verifier:
        votes = await asyncio.gather(*(
            _cluster_one(verifier, r["question"], [s["boxed_answer"] for s in r["samples"] if s["boxed_answer"]])
            for r in rows
        ))
        log_stats("majority_vote", verifier.stats)
    return [vote_record(r, vote) for r, vote in zip(rows, votes, strict=True)]


def vote_record(row, vote):
    from answer_equiv import UNPARSED
    answer, share, nonempty = vote
    denominator = sum(bool(s["boxed_answer"]) for s in row["samples"])
    count = round(share * denominator)
    if (nonempty != denominator or not 0 <= count <= denominator <= N
            or (denominator and (count < 1 or answer not in [s["boxed_answer"] for s in row["samples"]]
                                 or abs(share - count / denominator) > 1e-12))
            or (not denominator and (answer != "" or share != 0))):
        raise ValueError("Unexpected baseline vote result")
    keep = (0.25 <= share <= 0.75 and answer not in ("", UNPARSED)
            and "证明" not in row["question"] and "box" not in row["question"].lower()
            and "text" not in answer.lower())
    return {**row, "majority_vote": {"answer": answer, "count": count, "share": share,
            "denominator": denominator, "challenger_share": count / N, "challenger_denominator": N,
            "missing_boxed_count": sum(s["boxed_answer"] == UNPARSED for s in row["samples"]),
            "empty_boxed_count": N - denominator, "rzero_filter_keep": keep,
            "tie_break": "first encountered cluster representative", "ground_truth_checked": False}}


def validate_vote(row):
    validate_responses(row)
    v = row["majority_vote"]
    expected = vote_record(row, (v["answer"], v["share"], v["denominator"]))["majority_vote"]
    if v != expected:
        raise ValueError("Saved vote metadata differs")


@contextlib.contextmanager
def child(argv, log):
    with Path(log).open("a") as stream:
        proc = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            yield proc
        finally:
            # Only this job's own child group; never baseline account-wide cleanup.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def wait_healthy(proc, url, timeout=900):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("Verifier exited; see verifier.log")
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(2)
    raise RuntimeError("Verifier startup timeout; see verifier.log")


def tool_selftest():
    from verifier_client import run_tool
    async def check():
        for call, prefix in [({"name": "python_interpreter", "arguments": {"code": "print(2+2)"}}, "4"),
                             ({"name": "unit_conversion", "arguments": {"value": 1, "source_unit": "m", "target_unit": "cm"}}, "100.0")]:
            r = await run_tool(call, asyncio.Semaphore(1))
            if r.get("status") != "Success" or not r["run_result"]["exit_success"] or not r["run_result"]["stdout"].startswith(prefix):
                raise RuntimeError(f"Verifier tool sandbox self-test failed: {r}")
    asyncio.run(check())


def execute(out):
    worker_guard()
    if HERE != source_directory(out):
        raise ValueError("Execute the frozen code snapshot")
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, inputs = load_plan(out)
        import torch
        if torch.cuda.device_count() != 1:
            raise ValueError("Request exactly one GPU")
        write_json(out / f"environment-{os.environ['SLURM_JOB_ID']}.json", {
            "python": sys.version, "executable": sys.executable, "packages": packages(),
            "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
            "job_id": os.environ["SLURM_JOB_ID"],
        })
        # SIGTERM unwinds child contexts and preserves completed atomic batches.
        def terminate(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, terminate)
        tool_selftest()
        ids = [r["id"] for r in inputs]
        size = plan["protocol"]["batch_size"]
        gen_complete = all(completed(out / "responses" / f"{i:06d}.jsonl", inputs[i:i+size], validate_responses) is not None
                           for i in range(0, len(ids), size))
        if not gen_complete:
            with child([sys.executable, str(HERE / "majority_vote.py"), "generate", "--out", str(out)], out / "generation.log") as proc:
                if proc.wait() != 0:
                    raise RuntimeError("Solver failed; see generation.log. Completed batches can resume.")
        responses = []
        for i in range(0, len(ids), size):
            responses.extend(completed(out / "responses" / f"{i:06d}.jsonl", inputs[i:i+size], validate_responses))
        write_jsonl(out / "responses.jsonl", responses)
        missing = [i for i in range(0, len(ids), size)
                   if completed(out / "votes" / f"{i:06d}.jsonl", inputs[i:i+size], validate_vote) is None]
        if missing:
            # Solver and its engine workers have exited before this server starts.
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            url = f"http://127.0.0.1:{port}"
            model = plan["models"]["verifier"]["path"]
            argv = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model,
                    "--served-model-name", REPOS["verifier"], "--host", "127.0.0.1", "--port", str(port),
                    "--dtype", "bfloat16", "--tensor-parallel-size", "1", "--gpu-memory-utilization", "0.5",
                    "--max-model-len", "16384", "--generation-config", "vllm"]
            with child(argv, out / "verifier.log") as proc:
                wait_healthy(proc, url)
                from verifier_client import selftest
                selftest([url])
                for i in missing:
                    results = asyncio.run(vote_batch(responses[i:i+size], [url]))
                    write_jsonl(out / "votes" / f"{i:06d}.jsonl", results)
                    print(f"[vote] {min(i+size,len(ids))}/{len(ids)} questions", flush=True)
        results = []
        for i in range(0, len(ids), size):
            results.extend(completed(out / "votes" / f"{i:06d}.jsonl", inputs[i:i+size], validate_vote))
        write_jsonl(out / "majority_vote.jsonl", results)
        write_json(out / "summary.json", {"questions": len(results), "responses": len(results)*N,
                   "majority_unparsed": sum(r["majority_vote"]["answer"] == "None" for r in results),
                   "rzero_filter_keep": sum(r["majority_vote"]["rzero_filter_keep"] for r in results),
                   "output_sha256": digest(out / "majority_vote.jsonl"), "ground_truth_checked": False})
        print(f"[done] {out / 'majority_vote.jsonl'}", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", allow_abbrev=False)
    prep.add_argument("--input", type=Path)
    prep.add_argument("--out", type=Path)
    prep.add_argument("--limit", type=int)
    prep.add_argument("--batch-size", type=int, default=16)
    prep.add_argument("--seed", type=int, default=0)
    prep.add_argument("--resume", type=Path)
    prep.add_argument("--offline", action="store_true")
    prep.add_argument("--dry-run", action="store_true")
    for name in ("execute", "generate"):
        stage = sub.add_parser(name)
        stage.add_argument("--out", type=Path, required=True)
    return p


def main():
    args = parser().parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "execute":
        execute(args.out.resolve())
    else:
        generate(args.out.resolve())


if __name__ == "__main__":
    main()
