"""Measure pooled and per-step Vendi Scores for one completed area or section run."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

DIVERSITY = Path(__file__).resolve().parents[1] / "question_diversity"
sys.path.insert(0, str(DIVERSITY))
from dataset import digest, write_json
from embedding import encode
from metrics import vendi_embeddings


def read_population(run):
    """Keep each extracted question at its original frequency and verify the completed steps."""
    config = json.loads((run / "manifest.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    steps = range(1, config["steps"] + 1)
    per_step = config["batch_size"] * config["rollout_n"]
    condition = config["condition"]
    if condition not in ("area", "section") or condition != run.name:
        raise ValueError(f"Condition mismatch in {run}/manifest.json")

    source_hash = hashlib.sha256()
    seen = set()
    counts = Counter()
    records = []
    with (run / "questions.jsonl").open("rb") as stream:
        for line in stream:
            source_hash.update(line)
            row = json.loads(line)
            step, index = row["step"], row["rollout_in_step"]
            if row["condition"] != condition or step not in steps or index not in range(per_step):
                raise ValueError(f"Unexpected rollout {condition}/{step}/{index}")
            if (step, index) in seen:
                raise ValueError(f"Repeated rollout ID {step}/{index}")
            seen.add((step, index))
            question = row["question"]
            extracted = isinstance(question, str) and bool(question.strip())
            if row["extracted"] != extracted:
                raise ValueError(f"Inconsistent extraction flag for {step}/{index}")
            if extracted:
                counts[step] += 1
                records.append(dict(embedding_row=len(records), step=step, rollout_in_step=index,
                                    topic_code=row["topic_code"], question=question))

    if len(seen) != per_step * len(steps) or len(seen) != summary["rollouts"]:
        raise ValueError("Incomplete rollout population")
    step_counts = [(s["step"], s["rollouts"], s["extracted"]) for s in summary["steps"]]
    if step_counts != [(s, per_step, counts[s]) for s in steps] or len(records) != summary["extracted"]:
        raise ValueError("Question counts differ from the training summary")
    if not records:
        raise ValueError("No question text to embed")
    return records, summary, source_hash.hexdigest()


def score_group(vectors, rollouts):
    n = len(vectors)
    # The normalized kernel of a singleton is [1]. An empty set has no score.
    score = None
    if n == 1:
        score = 1.0
    elif n > 1:
        score = vendi_embeddings(vectors)
    return dict(rollouts=rollouts, questions=n, excluded=rollouts - n, vendi_score=score)


def measure(run):
    records, summary, source_hash = read_population(run)
    out = run / "vendi"
    out.mkdir(exist_ok=True)
    with (out / ".lock").open("a") as lock, TemporaryDirectory(dir=out) as scratch:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # The shared encoder reads physical JSONL lines; their order is the embedding row order.
        data = Path(scratch)
        questions = data / "questions.jsonl"
        with questions.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        rows_hash = digest(questions)
        write_json(data / "manifest.json", {"exposures": len(records), "questions_sha256": rows_hash})
        embedding_dir = out / "embeddings"
        info = encode(data, embedding_dir, DIVERSITY / "model.lock.json",
                      batch_size=16, max_tokens=8192, instruction="")
        vectors = np.load(embedding_dir / "embeddings.npy", allow_pickle=False)
        if vectors.ndim != 2 or len(vectors) != len(records) or list(vectors.shape) != info["shape"]:
            raise ValueError("Embedding rows do not match the question index")

        step_ids = np.array([r["step"] for r in records])
        by_step = []
        for s in summary["steps"]:
            group = vectors[step_ids == s["step"]]
            by_step.append({"step": s["step"], **score_group(group, s["rollouts"])})
        result = dict(
            condition=run.name, campaign=run.parent.name, input_sha256=source_hash,
            question_rows_sha256=rows_hash, embeddings_sha256=info["embeddings_sha256"],
            model=info["config"]["model"], kernel="uncentered cosine", unique_questions=info["unique_encoded_questions"],
            overall=score_group(vectors, summary["rollouts"]), by_step=by_step,
        )
        questions.replace(out / "question_rows.jsonl")
        write_json(out / "scores.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed condition directory, e.g. runs/full-317577/area")
    args = parser.parse_args()
    print(json.dumps(measure(args.run.resolve()), ensure_ascii=False, indent=2))
