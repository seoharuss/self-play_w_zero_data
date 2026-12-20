"""Section-conditioned question generation with a fixed Challenger and Solver GRPO."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import random
from runpy import run_path

HERE = Path(__file__).resolve().parent
SETTINGS = {
    "iterations": 10,
    "seed": 42,
    "topics_per_iteration": 422,
    "candidates_per_iteration": 8000,
    "solver_steps": 15,
    "solver_batch_size": 128,
    "solver_mini_batch_size": 32,
    "solver_rollouts": 5,
    "solver_answer_samples": 10,
    "challenger_max_tokens": 4096,
    "solver_max_prompt_tokens": 4096,
    "solver_max_tokens": 16384,
    "max_model_len": 32768,
    "filter_min_score": 0.25,
    "filter_max_score": 0.75,
}


def model_spec():
    path = HERE / "models.qwen3-4b-instruct-2507.lock.json"
    return json.loads(path.read_text())["qwen3-4b-instruct-2507"]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def build_plan(iteration):
    with (HERE / "topics.jsonl").open() as handle:
        sections = [row for row in map(json.loads, handle) if row["level"] == "section"]
    sections.sort(key=lambda row: row["code"])
    if len(sections) != 422 or len({row["code"] for row in sections}) != 422:
        raise ValueError("Expected 422 distinct section codes")

    stream = f"{SETTINGS['seed']}/section/{iteration}"
    topics = sections
    make_chat = run_path(str(HERE / "change_r-zero_instruction.py"))["challenger_chat"]
    for topic in topics:
        topic["messages"] = make_chat(topic["topic"])

    codes = [topic["code"] for topic in topics]
    per_section, remainder = divmod(SETTINGS["candidates_per_iteration"], len(codes))
    generator = random.Random(f"{stream}/generation")
    schedule = codes * per_section + generator.sample(codes, remainder)
    generator.shuffle(schedule)
    model = model_spec()
    manifest = {
        **SETTINGS,
        "iteration": iteration,
        "condition": "section",
        "challenger_grpo": False,
        "challenger_model": model["path"],
        "model_revision": model["revision"],
        "instruction": "change_r-zero_instruction.py",
        "topics": topics,
    }
    return manifest, schedule


def prepare(run, iteration, solver_model):
    from transformers import AutoTokenizer

    manifest, schedule = build_plan(iteration)
    tokenizer = AutoTokenizer.from_pretrained(manifest["challenger_model"], local_files_only=True)
    for topic in manifest["topics"]:
        tokens = tokenizer.apply_chat_template(
            topic["messages"], tokenize=True, add_generation_prompt=True
        )
        if len(tokens) > 2048:
            raise ValueError(f"Overlong Challenger instruction for {topic['code']}")
    manifest["solver_init_model"] = str(solver_model)
    write_json(run / "manifest.json", manifest)
    write_json(run / "generation_sections.json", schedule)
    print(f"[prepare] iteration={iteration} topics={len(manifest['topics'])} candidates={len(schedule)}")


def generation_shard(out_dir, shard, size, challenger_model):
    run = Path(out_dir).parent
    manifest = json.loads((run / "manifest.json").read_text())
    schedule = json.loads((run / "generation_sections.json").read_text())
    if Path(challenger_model).resolve() != Path(manifest["challenger_model"]).resolve():
        raise ValueError("Question generation requires the pinned frozen Challenger")
    if len(schedule) != manifest["candidates_per_iteration"] or len(schedule) != 4 * size:
        raise ValueError("The four generation shards must cover the candidate schedule")
    if shard not in range(4):
        raise ValueError("Generation shard must be 0..3")
    messages = {topic["code"]: topic["messages"] for topic in manifest["topics"]}
    start = shard * size
    return [(i, schedule[i], messages[schedule[i]]) for i in range(start, start + size)]


def summarize(run, experiment_name):
    import pyarrow.parquet as pq

    manifest = json.loads((run / "manifest.json").read_text())
    schedule = json.loads((run / "generation_sections.json").read_text())
    assignments = Counter(schedule)
    generated = {}
    majority = {}
    for shard in range(4):
        generated_path = run / "generated" / f"{experiment_name}_{shard}.json"
        for row in json.loads(generated_path.read_text()):
            candidate, code = row["candidate_id"], row["topic_code"]
            if candidate not in range(len(schedule)) or candidate in generated or schedule[candidate] != code:
                raise ValueError(f"Unexpected generated candidate {candidate} in {generated_path}")
            generated[candidate] = row
        majority_path = run / "filtered" / f"{experiment_name}_{shard}_majority.json"
        for row in json.loads(majority_path.read_text()):
            candidate = row["candidate_id"]
            if candidate in majority or candidate not in generated:
                raise ValueError(f"Unexpected majority result {candidate}")
            if row["topic_code"] != generated[candidate]["topic_code"]:
                raise ValueError(f"Section mismatch for majority result {candidate}")
            majority[candidate] = row

    if set(generated) != set(range(len(schedule))):
        raise ValueError("Generated candidates do not cover the complete schedule")
    valid = {key for key, row in generated.items() if row["score"] == 0}
    if set(majority) != valid:
        raise ValueError("Majority results do not cover every format-valid candidate")

    parquet = run / "parquet" / f"{experiment_name}.parquet"
    rows = pq.read_table(parquet).to_pylist()
    retained = set()
    kept_counts = Counter()
    for row in rows:
        info = row["extra_info"]
        candidate = info["candidate_id"]
        result = majority.get(candidate)
        if result is None or candidate in retained:
            raise ValueError(f"Unexpected retained candidate {candidate}")
        if info["topic_code"] != result["topic_code"] or info["question"] != generated[candidate]["question"]:
            raise ValueError(f"Question metadata mismatch for {candidate}")
        if info["p_hat"] != result["score"] or row["reward_model"]["ground_truth"] != result["answer"]:
            raise ValueError(f"Pseudo-label mismatch for {candidate}")
        retained.add(candidate)
        kept_counts[info["topic_code"]] += 1
    expected = {
        key for key, row in majority.items()
        if row["heuristic_kept"]
        and SETTINGS["filter_min_score"] <= row["score"] <= SETTINGS["filter_max_score"]
        and row["answer"] not in ("", "None", None)
    }
    if retained != expected:
        raise ValueError("The training parquet differs from the original filter criteria")

    valid_counts = Counter(generated[key]["topic_code"] for key in valid)
    write_json(run / "section_counts.json", {
        code: {"generated": count, "format_ok": valid_counts[code], "filter_kept": kept_counts[code]}
        for code, count in sorted(assignments.items())
    })
    write_json(run / "summary.json", {
        "iteration": manifest["iteration"],
        "challenger_model": manifest["challenger_model"],
        "solver_init_model": manifest["solver_init_model"],
        "candidates": len(generated),
        "format_ok": len(valid),
        "filter_kept": len(retained),
        "sections_with_kept_questions": len(kept_counts),
        "all_ten_none": sum(row["n_answers"] == 10 and row["n_none"] == 10 for row in majority.values()),
        "p_hat_counts": dict(sorted(Counter(row["score"] for row in majority.values()).items())),
    })
    temporary = run / "questions.jsonl.tmp"
    with temporary.open("w") as handle:
        for candidate in sorted(generated):
            question = generated[candidate]
            result = majority.get(candidate, {})
            record = {
                "candidate_id": candidate,
                "topic_code": question["topic_code"],
                "question": question["question"],
                "challenger_answer": question["answer"],
                "format_ok": question["score"] == 0,
                "solver_answer": result.get("answer"),
                "p_hat": result.get("score"),
                "filter_kept": candidate in retained,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(run / "questions.jsonl")
    print(f"[summarize] candidates={len(generated)} format_ok={len(valid)} filter_kept={len(retained)}")


def preflight():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    model = model_spec()
    verifier = Path(snapshot_download("Nanbeige/CoSineVerifier-Tool-4B", local_files_only=True))
    for path in (Path(model["path"]), verifier):
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            if not (path / name).is_file():
                raise FileNotFoundError(path / name)
        index = path / "model.safetensors.index.json"
        weights = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
        if not weights or any(not (path / name).is_file() or (path / name).stat().st_size == 0 for name in weights):
            raise ValueError(f"Incomplete model weights at {path}")

    spec = importlib.util.find_spec("verl")
    if spec is None or spec.origin is None:
        raise RuntimeError("The r-self environment requires verl")
    reward_loop = Path(spec.origin).parent / "experimental/reward_loop/reward_loop.py"
    if "VERL_REWARD_WORKER_MAX_CONCURRENCY" not in reward_loop.read_text():
        raise RuntimeError("verl requires the existing R-Zero reward concurrency patch")

    tokenizer = AutoTokenizer.from_pretrained(model["path"], local_files_only=True)
    longest = 0
    for iteration in range(1, SETTINGS["iterations"] + 1):
        manifest, schedule = build_plan(iteration)
        inputs = [tuple(tokenizer.apply_chat_template(topic["messages"], tokenize=True, add_generation_prompt=True))
                  for topic in manifest["topics"]]
        longest = max(longest, max(map(len, inputs)))
        if len(set(inputs)) != SETTINGS["topics_per_iteration"] or longest > 2048:
            raise ValueError("Section instructions must be distinct and fit 2048 tokens")
        allocations = Counter(Counter(schedule).values())
        print(f"iteration={iteration} topics={len(inputs)} candidates={len(schedule)} allocation={dict(sorted(allocations.items()))}")
    print(json.dumps({"model": model, "verifier": str(verifier), "settings": SETTINGS,
                      "longest_instruction_tokens": longest}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight")
    plan = commands.add_parser("prepare")
    plan.add_argument("run", type=Path)
    plan.add_argument("iteration", type=int, choices=range(1, SETTINGS["iterations"] + 1))
    plan.add_argument("solver_model")
    stats = commands.add_parser("summarize")
    stats.add_argument("run", type=Path)
    stats.add_argument("experiment_name")
    args = parser.parse_args()
    if args.command == "preflight":
        preflight()
    elif args.command == "prepare":
        prepare(args.run, args.iteration, args.solver_model)
    else:
        summarize(args.run, args.experiment_name)
