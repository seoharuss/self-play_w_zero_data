"""Build one shared section schedule per R-Zero iteration and audit the Solver pool."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from runpy import run_path

HERE = Path(__file__).resolve().parent


def prepare(run, iteration, seed, batch, steps, candidates):
    import pandas as pd
    from transformers import AutoTokenizer

    from experiment import topic_pool, write_json

    make_chat = run_path(str(HERE / "change_r-zero_instruction.py"))["challenger_chat"]
    model_lock = HERE.parent / "question_validity_inference/models.qwen3-4b-instruct-2507.lock.json"
    model = json.loads(model_lock.read_text())["qwen3-4b-instruct-2507"]
    tokenizer = AutoTokenizer.from_pretrained(model["path"], local_files_only=True)

    sections = topic_pool("section")
    if len(sections) != len({s["code"] for s in sections}):
        raise ValueError("Section codes must be unique")
    stream = f"{seed}/section/{iteration}"
    topics = random.Random(f"{stream}/select").sample(sections, batch)
    for topic in topics:
        topic["messages"] = make_chat(topic["topic"])
        tokens = tokenizer.apply_chat_template(topic["messages"], tokenize=True, add_generation_prompt=True)
        if len(tokens) > 2048:
            raise ValueError(f"Challenger input exceeds 2048 tokens for {topic['code']}")
        topic["logged_input"] = tokenizer.decode(tokens, skip_special_tokens=True)
    if len({t["logged_input"] for t in topics}) != batch:
        raise ValueError("Section prompts must be distinguishable in the rollout log")

    rows = []
    for step in range(1, steps + 1):
        order = random.Random(f"{stream}/train/{step}").sample(topics, batch)
        for topic in order:
            rows.append(dict(
                data_source="rzero_challenger_seed", ability="math", prompt=topic["messages"],
                reward_model={"ground_truth": ""},
                extra_info=dict(index=len(rows), split="train", step=step, topic_code=topic["code"]),
            ))
    logs = run / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    parquet = logs / "challenger_prompts.parquet"
    temporary = parquet.with_suffix(".tmp")
    pd.DataFrame(rows).to_parquet(temporary, index=False)
    temporary.replace(parquet)

    codes = [t["code"] for t in topics]
    per_section, remainder = divmod(candidates, batch)
    generation_rng = random.Random(f"{stream}/generation")
    schedule = codes * per_section + generation_rng.sample(codes, remainder)
    generation_rng.shuffle(schedule)
    write_json(run / "generation_sections.json", schedule)
    write_json(run / "manifest.json", dict(
        condition="section", instruction="change_r-zero_instruction.py", seed=seed, iteration=iteration,
        topics=topics, steps=steps, batch_size=batch, minibatch=32, repeats=1, rollout_n=4,
        candidate_count=candidates, self_play_model=model["repo"], revision=model["revision"],
        model_path=model["path"], verifier="Nanbeige/CoSineVerifier-Tool-4B",
    ))


def generation_shard(out_dir, shard, size):
    """Candidate IDs index the global schedule across all four generation workers."""
    run = Path(out_dir).parent
    manifest = json.loads((run / "manifest.json").read_text())
    schedule = json.loads((run / "generation_sections.json").read_text())
    if len(schedule) != manifest["candidate_count"] or len(schedule) != 4 * size or shard not in range(4):
        raise ValueError("The four generation shards must cover the scheduled candidates exactly")
    messages = {t["code"]: t["messages"] for t in manifest["topics"]}
    start = shard * size
    return [(i, schedule[i], messages[schedule[i]]) for i in range(start, start + size)]


def summarize(run, experiment_name):
    import pandas as pd

    from experiment import write_json

    schedule = json.loads((run / "generation_sections.json").read_text())
    expected = Counter(schedule)
    formatted = {}
    seen = set()
    for shard in range(4):
        path = run / "generated" / f"{experiment_name}_{shard}.json"
        for row in json.loads(path.read_text()):
            i, code = row["candidate_id"], row["topic_code"]
            if i not in range(len(schedule)) or i in seen or code != schedule[i]:
                raise ValueError(f"Candidate ID or section mismatch in {path}: {i}, {code}")
            seen.add(i)
            if row["score"] == 0:
                formatted[i] = code
    if len(seen) != len(schedule):
        raise ValueError(f"Generated {len(seen)} of {len(schedule)} scheduled candidates")

    parquet = run / "parquet" / f"{experiment_name}.parquet"
    kept = Counter()
    retained = set()
    for row in pd.read_parquet(parquet).itertuples(index=False):
        metadata = row.extra_info
        i, code = metadata["candidate_id"], metadata["topic_code"]
        if i in retained or formatted.get(i) != code:
            raise ValueError(f"Unexpected retained candidate {i} in section {code}")
        retained.add(i)
        kept[code] += 1
    valid = Counter(formatted.values())
    write_json(run / "section_counts.json", {
        code: dict(generated=count, format_ok=valid[code], filter_kept=kept[code])
        for code, count in sorted(expected.items())
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("prepare")
    plan.add_argument("run", type=Path)
    for name in ("iteration", "seed", "batch", "steps", "candidates"):
        plan.add_argument(name, type=int)
    stats = commands.add_parser("summarize")
    stats.add_argument("run", type=Path)
    stats.add_argument("experiment_name")
    args = cli.parse_args()
    if args.command == "prepare":
        prepare(args.run, args.iteration, args.seed, args.batch, args.steps, args.candidates)
    else:
        summarize(args.run, args.experiment_name)
