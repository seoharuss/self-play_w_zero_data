#!/usr/bin/env python3
"""Offline, inference-only generation and optional blind mathematical review."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path

from common import (challenger_chat, checked_rows, describe_question,
                    digest, experiment, file_hash, final_view, read_json,
                    read_jsonl, sample_seed, source_hashes, write_json, write_jsonl)
from judge_prompts import answer_chat, parse_judgment, validity_chat

MODELS = {
    "qwen35-27b": {"repo": "Qwen/Qwen3.5-27B", "gpus": 1, "mem_gb": 128},
    "qwen36-27b": {"repo": "Qwen/Qwen3.6-27B", "gpus": 1, "mem_gb": 128},
    "qwen38-27b": {"repo": "Qwen/Qwen3.8-27B", "gpus": 1, "mem_gb": 128},
    "qwen38-flash-next": {"repo": "Qwen/Qwen3.8-Flash-Next", "gpus": 4, "mem_gb": 512},
}
# Keep `prepare --models all` scoped to the original four-model experiment.
DEFAULT_MODELS = tuple(MODELS)
MODELS["qwen3-4b-base"] = {"repo": "Qwen/Qwen3-4B-Base", "gpus": 1, "mem_gb": 128}
MODELS["qwen3-4b-instruct-2507"] = {
    "repo": "Qwen/Qwen3-4B-Instruct-2507", "gpus": 1, "mem_gb": 128,
}


def packages():
    return {p: version(p) for p in ("vllm", "torch", "transformers", "huggingface-hub")}


def check_environment():
    from packaging.version import Version
    from vllm_compat import verify_patch
    installed = packages()
    if Version(installed["vllm"]) < Version("0.30.0"):
        raise ValueError("The four-model protocol requires vLLM >= 0.30.0. Activate r-self2; "
                         f"installed: {installed}")
    verify_patch()
    return installed


def prepare(args):
    """Downloads are explicit, on login, before a worker enters offline mode."""
    from huggingface_hub import HfApi, snapshot_download
    if os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Prepare models on login before submitting GPU jobs")
    lock_path = Path(args.lock).resolve()
    if lock_path.exists():
        raise ValueError(f"Lock exists: {lock_path}; use a new --lock file")
    keys = DEFAULT_MODELS if args.models == ["all"] else args.models
    specs = {k: MODELS[k] for k in keys}
    if args.repo:
        specs = {"reviewer": {"repo": args.repo, "gpus": args.gpus, "mem_gb": args.mem_gb}}
    locked = {}
    for key, spec in specs.items():
        info = HfApi().model_info(spec["repo"], revision=args.revision)
        path = snapshot_download(
            spec["repo"], revision=info.sha, cache_dir=str(Path(args.cache_dir).resolve()),
            allow_patterns=["*.json", "*.jinja", "*.model", "*.txt", "*.safetensors", "*.tiktoken"],
        )
        locked[key] = dict(spec, revision=info.sha, path=str(Path(path).resolve()))
        print(f"Prepared {key}: {info.sha}", flush=True)
    write_json(lock_path, locked)


def model_entry(args):
    models = read_json(args.lock)
    if args.model not in models:
        raise ValueError(f"Model {args.model!r} absent from {args.lock}")
    model = models[args.model]
    root = Path(model["path"])
    if not (root / "config.json").is_file():
        raise ValueError(f"Model is not prepared: {root}")
    indices = list(root.glob("*.safetensors.index.json"))
    if indices:
        weights = set(read_json(indices[0])["weight_map"].values())
        if any(not (root / w).is_file() for w in weights):
            raise ValueError(f"Incomplete weights: {root}; finish prepare on login")
    elif not list(root.glob("*.safetensors")):
        raise ValueError(f"No safetensors weights: {root}")
    if args.tp is not None:
        model = dict(model, gpus=args.tp)
    return model


def make_engine(model, args):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Use sbatch run_question_validity.sh; GPU inference cannot run on login")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from vllm import LLM
    return LLM(
        model=model["path"], tokenizer=model["path"], dtype="bfloat16",
        tensor_parallel_size=model["gpus"], seed=0, generation_config="vllm",
        max_model_len=args.max_model_len, max_num_seqs=args.batch_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        language_model_only=True, enforce_eager=args.enforce_eager,
        enable_expert_parallel="Flash-Next" in model["repo"] and model["gpus"] > 1,
    )


def render(tokenizer, chat, thinking):
    kwargs = {} if thinking == "native" else {"enable_thinking": thinking == "on"}
    text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, **kwargs)
    # Transformers 5 defaults to a BatchEncoding; vLLM expects the flat ID list.
    ids = tokenizer.apply_chat_template(chat, tokenize=True, return_dict=False,
                                        add_generation_prompt=True, **kwargs)
    # Qwen templates can open <think> in the prompt, outside generated text.
    opens = text.rstrip().endswith("<think>")
    return text, ids, opens


def batches(engine, tasks, folder, args):
    """Atomic batches survive preemption; an incomplete batch is regenerated on resume."""
    from vllm import SamplingParams
    tokenizer = engine.get_tokenizer()
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for start in range(0, len(tasks), args.batch_size):
        batch = tasks[start:start + args.batch_size]
        path = folder / f"{start:08d}.jsonl"
        if path.exists():
            completed = read_jsonl(path)
            if [r["id"] for r in completed] != [r["id"] for r in batch]:
                raise ValueError(f"Resume batch IDs mismatch: {path}")
        else:
            rendered = [render(tokenizer, t["chat"], args.thinking) for t in batch]
            if any(len(ids) + args.max_tokens > args.max_model_len for _, ids, _ in rendered):
                raise ValueError("Prompt + response budget exceeds --max-model-len; no silent truncation")
            params = [SamplingParams(
                n=1, seed=t["seed"], temperature=args.temperature, top_p=args.top_p,
                top_k=-1, max_tokens=args.max_tokens,
                stop_token_ids=[tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else [],
            ) for t in batch]
            outputs = engine.generate([{"prompt_token_ids": ids} for _, ids, _ in rendered],
                                      params, use_tqdm=True)
            if len(outputs) != len(batch):
                raise RuntimeError("Engine returned a different number of responses than requested")
            completed = []
            for task, prompt, output in zip(batch, rendered, outputs, strict=True):
                if len(output.outputs) != 1:
                    raise RuntimeError("Expected exactly one completion per request")
                c = output.outputs[0]
                completed.append({
                    "id": task["id"], "seed": task["seed"], "raw_response": c.text,
                    "finish_reason": c.finish_reason, "stop_reason": c.stop_reason,
                    "output_tokens": len(c.token_ids), "prompt_tokens": len(prompt[1]),
                    "prompt_sha256": digest(prompt[0]), "prompt_opens_think": prompt[2],
                })
            write_jsonl(path, completed)
        rows.extend(completed)
        print(f"{folder.name}: {len(rows)}/{len(tasks)}", flush=True)
    return rows


def manifest(args, model, installed):
    return {
        "schema": 1, "stage": args.command, "model": model, "packages": installed,
        "sources": source_hashes(),
        "sampling": {"temperature": args.temperature, "top_p": args.top_p, "top_k": -1,
                     "max_tokens": args.max_tokens, "thinking": args.thinking},
        "engine": {"dtype": "bfloat16", "max_model_len": args.max_model_len,
                   "batch_size": args.batch_size, "generation_config": "vllm",
                   "gpu_memory_utilization": args.gpu_memory_utilization,
                   "enforce_eager": args.enforce_eager, "seed": 0},
    }


def generate(args):
    installed = check_environment()
    model = model_entry(args)
    if args.instruction_source == "local":
        from instruction import challenger_chat as local_challenger_chat
        messages = local_challenger_chat()
    else:
        messages = challenger_chat()
    spec = manifest(args, model, installed)
    spec.update(seeds=args.seeds, samples_per_seed=args.samples_per_seed,
                instruction_source=args.instruction_source, messages=messages)
    tasks = [{"id": f"s{seed}-q{i:05d}", "seed": sample_seed(seed, i),
              "chat": messages, "seed_group": seed}
             for seed in args.seeds for i in range(args.samples_per_seed)]
    with experiment(args.out, spec, args.resume) as out:
        if (out / "complete.json").exists():
            done = read_json(out / "complete.json")
            if done != {"count": len(tasks), "questions_sha256": file_hash(out / "questions.jsonl")}:
                raise ValueError("Completed generation has been modified")
            print(f"Already complete: {out}")
            return
        engine = make_engine(model, args)
        text, ids, _ = render(engine.get_tokenizer(), messages, args.thinking)
        write_json(out / "prompt.json", {"messages": messages, "rendered": text, "token_ids": ids})
        rows = batches(engine, tasks, out / "shards", args)
        for row, task in zip(rows, tasks, strict=True):
            row.update(describe_question(row["raw_response"], row["prompt_opens_think"]))
            row.update(model=args.model, model_repo=model["repo"], seed_group=task["seed_group"],
                       truncated=row["finish_reason"] == "length")
        write_jsonl(out / "questions.jsonl", rows)
        from metrics import summarize, write_review_csv
        write_json(out / "summary.json", summarize(rows))
        if not (out / "human_review.csv").exists():
            write_review_csv(out / "human_review.csv", rows)
        write_json(out / "complete.json", {"count": len(rows), "questions_sha256": file_hash(out / "questions.jsonl")})
        print(f"Questions: {out / 'questions.jsonl'}", flush=True)


def judgment(row, stage):
    final, _ = final_view(row["raw_response"], row["prompt_opens_think"])
    verdict, error = parse_judgment(final, stage, row["finish_reason"])
    return dict(row, judgment=verdict, parse_error=error)


def judge(args):
    installed = check_environment()
    model = model_entry(args)
    input_path = Path(args.questions).resolve()
    questions = checked_rows(input_path)
    if not questions:
        raise ValueError("Empty question file")
    completion = read_json(input_path.parent / "complete.json")
    if completion != {"count": len(questions), "questions_sha256": file_hash(input_path)}:
        raise ValueError("Input must be an intact, completed generation run")
    spec = manifest(args, model, installed)
    spec.update(questions_sha256=file_hash(input_path),
                generation_manifest_sha256=file_hash(input_path.parent / "manifest.json"),
                reviewer=args.reviewer, seed=args.seed)
    with experiment(args.out, spec, args.resume) as out:
        if (out / "complete.json").exists():
            done = read_json(out / "complete.json")
            if done != {"count": len(questions), "judgments_sha256": file_hash(out / "judgments.jsonl")}:
                raise ValueError("Completed review has been modified")
            print(f"Already complete: {out}")
            return
        engine = make_engine(model, args)
        # Neither model name nor Challenger's answer is present in this first pass.
        tasks = [{"id": q["id"], "chat": validity_chat(q["question"]),
                  "seed": sample_seed(args.seed, i)}
                 for i, q in enumerate(questions) if q["question"]]
        raw = batches(engine, tasks, out / "validity_shards", args)
        audits = {r["id"]: judgment(r, "validity") for r in raw}
        answer_tasks = []
        for i, q in enumerate(questions):
            audit = audits.get(q["id"], {}).get("judgment")
            if audit and audit["verdict"] == "VALID" and q["challenger_answer"] is not None:
                answer_tasks.append({"id": q["id"], "seed": sample_seed(args.seed + 1, i),
                                     "chat": answer_chat(q["question"], q["challenger_answer"], audit)})
        answers = {r["id"]: judgment(r, "answer") for r in
                   batches(engine, answer_tasks, out / "answer_shards", args)}
        rows = [{"id": q["id"], "question_hash": q["question_hash"],
                 "validity": audits.get(q["id"]), "answer": answers.get(q["id"])} for q in questions]
        write_jsonl(out / "judgments.jsonl", rows)
        write_json(out / "complete.json", {"count": len(rows), "judgments_sha256": file_hash(out / "judgments.jsonl")})
        print(f"Judgments: {out / 'judgments.jsonl'}", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Download and pin model snapshots on login")
    prep.add_argument("--models", nargs="+", choices=["all", *MODELS], default=["all"])
    prep.add_argument("--repo", help="Prepare a fixed reviewer model instead of challengers")
    prep.add_argument("--gpus", type=int, default=1)
    prep.add_argument("--mem-gb", type=int, default=128)
    prep.add_argument("--revision", default="main")
    prep.add_argument("--cache-dir", default=str(Path(__file__).parent / "cache" / "huggingface" / "hub"))
    prep.add_argument("--lock", default=str(Path(__file__).parent / "models.lock.json"))
    sub.add_parser("check-env", help="CPU-only package check")
    for name in ("generate", "judge"):
        q = sub.add_parser(name)
        q.add_argument("--model", required=True, help="Key in model lock")
        q.add_argument("--lock", required=True)
        q.add_argument("--out", required=True)
        q.add_argument("--resume", action="store_true")
        q.add_argument("--tp", type=int)
        q.add_argument("--batch-size", type=int, default=16)
        q.add_argument("--max-tokens", type=int, default=8192 if name == "generate" else 16384)
        q.add_argument("--max-model-len", type=int, default=32768)
        q.add_argument("--temperature", type=float, default=1.0 if name == "generate" else 0.6)
        q.add_argument("--top-p", type=float, default=0.99)
        q.add_argument("--thinking", choices=["native", "on", "off"], default="native")
        q.add_argument("--gpu-memory-utilization", type=float, default=0.85)
        q.add_argument("--enforce-eager", action="store_true")
        if name == "generate":
            q.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
            q.add_argument("--samples-per-seed", type=int, default=640)
            q.add_argument("--instruction-source", choices=["rzero", "local"], default="rzero",
                           help="rzero: baseline reward/prompts.py; local: this experiment's instruction.py")
        else:
            q.add_argument("--questions", required=True)
            q.add_argument("--reviewer", required=True, help="Stable reviewer identifier")
            q.add_argument("--seed", type=int, default=42)
    return p


def validate_args(args):
    if args.command in {"generate", "judge"}:
        for key in ("batch_size", "max_tokens", "max_model_len"):
            if getattr(args, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if args.tp is not None and args.tp <= 0:
            raise ValueError("--tp must be positive")
        if not 0 < args.top_p <= 1 or args.temperature < 0:
            raise ValueError("Invalid sampling parameters")
        if args.command == "generate" and (args.samples_per_seed <= 0 or len(set(args.seeds)) != len(args.seeds)):
            raise ValueError("Use positive samples-per-seed and distinct seeds")


def main(argv=None):
    args = parser().parse_args(argv)
    validate_args(args)
    if args.command == "check-env":
        print(json.dumps(check_environment(), indent=2))
    else:
        {"prepare": prepare, "generate": generate, "judge": judge}[args.command](args)


if __name__ == "__main__":
    main()
