"""Prepare fixed v1 batches and collect questions from the five Challenger updates."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parents[1]
sys.path.insert(0, str(BASELINE))
sys.path.insert(0, str(HERE.parent / "question_validity_inference"))
from common import describe_question, write_json
from instructions import chat, load_topics


def topic_pool(condition):
    sections = [row for row in load_topics() if row["level"] == "section"]
    if condition == "section":
        return sorted(sections, key=lambda row: row["code"])
    areas = {}
    for row in sections:
        match = re.search(r" \(([^()]+)\)$", row["topic"])
        if not match:
            raise ValueError(f"Missing area name in {row}")
        code, name = row["area_code"], match[1]
        if areas.setdefault(code, name) != name:
            raise ValueError(f"Inconsistent names for {code}")
    return [dict(code=code, area_code=code, level="area", topic=areas[code]) for code in sorted(areas)]


def prepare(run, condition, seed, smoke):
    import pandas as pd
    from transformers import AutoTokenizer

    lock = json.loads((HERE.parent / "question_validity_inference/models.qwen3-4b-instruct-2507.lock.json").read_text())
    model = lock["qwen3-4b-instruct-2507"]
    tokenizer = AutoTokenizer.from_pretrained(model["path"], local_files_only=True)
    batch, steps, minibatch = (8, 1, 8) if smoke else (128, 5, 32)
    repeats = 4 if condition == "area" else 1
    topics = random.Random(f"{seed}/{condition}/select").sample(topic_pool(condition), batch // repeats)
    for topic in topics:
        topic["messages"] = chat("v1", topic["topic"])
        ids = tokenizer.apply_chat_template(topic["messages"], tokenize=True, add_generation_prompt=True)
        if len(ids) > 2048:
            raise ValueError(f"Would drop overlong prompt {topic['code']}")
        topic["logged_input"] = tokenizer.decode(ids, skip_special_tokens=True)
    if len({t["logged_input"] for t in topics}) != len(topics):
        raise ValueError("Topic prompts must be distinguishable in the rollout dump")

    rows = []
    for step in range(1, steps + 1):
        block = topics * repeats
        random.Random(f"{seed}/{condition}/order/{step}").shuffle(block)
        for topic in block:
            rows.append(dict(
                data_source="rzero_challenger_seed", prompt=topic["messages"], ability="math",
                reward_model={"ground_truth": ""},
                extra_info=dict(index=len(rows), split="train", step=step, topic_code=topic["code"]),
            ))
    (run / "logs").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(run / "logs/challenger_prompts.parquet", index=False)
    write_json(run / "manifest.json", dict(
        condition=condition, seed=seed, topics=topics, batch_size=batch, steps=steps, minibatch=minibatch,
        rollout_n=4, repeats=repeats, self_play_model=model["repo"], revision=model["revision"],
        model_path=model["path"], verifier="Nanbeige/CoSineVerifier-Tool-4B", instruction="v1",
    ))


def collect(run):
    manifest = json.loads((run / "manifest.json").read_text())
    topics = {t["logged_input"]: t for t in manifest["topics"]}
    expected = Counter({t["code"]: manifest["repeats"] * manifest["rollout_n"] for t in topics.values()})
    files = run / "logs/rollouts_challenger"
    steps = range(1, manifest["steps"] + 1)
    if {p.name for p in files.glob("*.jsonl")} != {f"{step}.jsonl" for step in steps}:
        raise ValueError(f"Unexpected rollout step files in {files}")
    summary = []
    temp = run / "questions.jsonl.tmp"
    with temp.open("w", encoding="utf-8") as out:
        for step in steps:
            counts = Counter()
            extracted = 0
            with (files / f"{step}.jsonl").open(encoding="utf-8") as dump:
                for i, line in enumerate(dump):
                    row = json.loads(line)
                    topic = topics[row["input"]]
                    if row["step"] != step:
                        raise ValueError(f"Wrong step at {step}.jsonl line {i + 1}")
                    counts[topic["code"]] += 1
                    parsed = describe_question(row["output"])
                    question = parsed["question"]
                    extracted += int(question is not None)
                    record = dict(
                        condition=manifest["condition"], step=step, rollout_in_step=i,
                        topic_code=topic["code"], area_code=topic["area_code"], topic=topic["topic"],
                        input=row["input"], output=row["output"], question=question,
                        extracted=question is not None, format_ok=parsed["raw_format_ok"], score=row["score"],
                    )
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
            if counts != expected:
                raise ValueError(f"Step {step}: expected {expected}, got {counts}")
            summary.append(dict(step=step, rollouts=counts.total(), extracted=extracted,
                                unextractable=counts.total() - extracted, by_topic=dict(counts)))
    temp.replace(run / "questions.jsonl")
    write_json(run / "summary.json", dict(steps=summary, rollouts=sum(s["rollouts"] for s in summary),
                                          extracted=sum(s["extracted"] for s in summary)))


def configure_snapshot():
    # The sibling inki-server launcher also sets the Solver response cap in its run snapshot.
    # Both vLLM engines otherwise reserve for the Instruct config's full 262K context.
    if not (BASELINE / "source-commit.txt").is_file():
        raise ValueError("configure_snapshot requires a run's extracted baseline archive")
    edits = {
        "challenger_train.sh": [
            ('python "$SCRIPT_DIR/data/build_dummy.py" --out_path "$PROMPTS_PARQUET" --n $((TRAIN_BATCH * (STEPS + 1)))',
             'test -s "$PROMPTS_PARQUET"'),
            ("actor_rollout_ref.rollout.n=$ROLLOUT_N", "actor_rollout_ref.rollout.max_model_len=32768 "
             "actor_rollout_ref.rollout.n=$ROLLOUT_N"),
        ],
        "vllm_service/start_vllm_server.py": [
            ("max_tokens=4096,", "max_tokens=12288,"),
            ("gpu_memory_utilization=0.7)", "gpu_memory_utilization=0.7, max_model_len=32768)"),
        ],
    }
    for relative, replacements in edits.items():
        path = BASELINE / relative
        source = path.read_text()
        for old, new in replacements:
            if source.count(old) != 1:
                raise ValueError(f"Cannot configure {relative}: expected one {old!r}")
            source = source.replace(old, new)
        path.write_text(source)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("run", type=Path)
    prep.add_argument("condition", choices=("area", "section"))
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--smoke", action="store_true")
    sub = subs.add_parser("collect")
    sub.add_argument("run", type=Path)
    args = cli.parse_args()
    if args.action == "prepare":
        prepare(args.run, args.condition, args.seed, args.smoke)
    else:
        collect(args.run)
