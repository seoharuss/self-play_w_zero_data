# Licensed under the Apache License, Version 2.0
"""
Semantic novelty. Each candidate is compared with K=8 other candidates of the same
batch by the frozen base model. Any SAME_TYPE verdict makes its novelty 0.

The prompt, the sampling, the reference sampling and the aggregation are ported from
R-Quest's methods/rquest/{judge,novelty}.py. An unparseable verdict counts as neither
same nor different.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Tuple

NOVELTY_K = 8
NOVELTY_SEED = 43
JUDGE_SEED = 42
JUDGE_MAX_TOKENS = 1024
JUDGE_MEM_UTIL = 0.80
JUDGE_TIMEOUT_SECS = float(os.getenv("RZERO_HTTP_TIMEOUT", "7200"))
SEMANTIC_LABELS = {"SAME_TYPE", "DIFFERENT"}

PROMPT_TEMPLATE = (
    "You are judging whether two generated math problems are repetitions of the\n"
    "same recurring exercise pattern.\n\n"
    "Choose SAME_TYPE when the two problems have essentially the same distinctive\n"
    "mathematical setup and ask the same kind of task, so that they feel like\n"
    "variations of the same exercise.\n\n"
    "Differences in constants, coefficients, variables, formulas, bounds, or other\n"
    "local details do not by themselves make the problems different.\n\n"
    "Do not choose SAME_TYPE merely because the problems share a broad topic,\n"
    "similar wording, presentation style.\n\n"
    "If the common pattern is not clear and specific, choose DIFFERENT.\n\n"
    "Briefly compare the exercise pattern of the two problems, then end with exactly\n\n"
    "\\boxed{SAME_TYPE}\n\n"
    "or\n\n"
    "\\boxed{DIFFERENT}.\n\n"
    "Question A:\n{question_a}\n\n"
    "Question B:\n{question_b}\n\n"
    "Analysis:"
)
STOP_STRINGS = (r"\boxed{SAME_TYPE}", r"\boxed{DIFFERENT}")
SEMANTIC_BOX = re.compile(
    r"\\boxed\s*\{\s*(?:"
    r"(?P<plain>SAME(?:\\)?_TYPE|DIFFERENT)"
    r"|\\text\s*\{\s*(?P<text>SAME(?:\\)?_TYPE|DIFFERENT)\s*\}"
    r")\s*\}"
)


def build_prompt(question_a: str, question_b: str) -> str:
    return PROMPT_TEMPLATE.replace("{question_a}", question_a).replace("{question_b}", question_b)


def parse_label(response: str) -> str | None:
    """The boxed label, or None if absent or conflicting. Never read from prose."""
    labels = {
        (m.group("plain") or m.group("text")).replace(r"\_", "_") for m in SEMANTIC_BOX.finditer(response)
    }
    return next(iter(labels)) if len(labels) == 1 else None


def sampling_options() -> Dict[str, Any]:
    return {
        "n": 1,
        "max_tokens": JUDGE_MAX_TOKENS,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "frequency_penalty": 0.0,
        "repetition_penalty": 1.0,
        "seed": JUDGE_SEED,
        "stop": list(STOP_STRINGS),
        "include_stop_str_in_output": True,
        "skip_special_tokens": True,
    }


@dataclass(frozen=True)
class PairInstance:
    candidate_index: int
    cache_key: str


def sample_references(candidates: Iterable[int], k: int, seed: int) -> Dict[int, List[int]]:
    """Up to k others per candidate, seeded per candidate."""
    indices = list(candidates)
    references: Dict[int, List[int]] = {}
    for candidate in indices:
        population = [i for i in indices if i != candidate]
        digest = hashlib.sha256(f"{seed}:{candidate}".encode("utf-8")).digest()
        references[candidate] = random.Random(int.from_bytes(digest[:8], "big")).sample(
            population, min(k, len(population))
        )
    return references


def _cache_key(question_a: str, question_b: str) -> str:
    payload = json.dumps([question_a, question_b], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_pair_plan(
    questions: Mapping[int, str], judged: Iterable[int], references: Mapping[int, List[int]]
) -> Tuple[List[PairInstance], Dict[str, Dict[str, Any]]]:
    """Pairs for the `judged` candidates, candidate first; identical pairs run once."""
    instances: List[PairInstance] = []
    tasks: Dict[str, Dict[str, Any]] = {}
    for candidate in judged:
        for reference in references[candidate]:
            question_a, question_b = questions[candidate], questions[reference]
            key = _cache_key(question_a, question_b)
            instances.append(PairInstance(candidate, key))
            tasks.setdefault(
                key,
                {"cache_key": key, "candidate_index": candidate, "prompt": build_prompt(question_a, question_b)},
            )
    return instances, tasks


def aggregate_novelty(
    candidates: Iterable[int], instances: Iterable[PairInstance], labels: Mapping[str, str | None]
) -> Dict[int, Dict[str, int]]:
    out = {i: {"same_count": 0, "compared_count": 0, "parse_failure_count": 0} for i in candidates}
    for instance in instances:
        label = labels.get(instance.cache_key)
        item = out[instance.candidate_index]
        if label not in SEMANTIC_LABELS:
            item["parse_failure_count"] += 1
            continue
        item["compared_count"] += 1
        item["same_count"] += int(label == "SAME_TYPE")
    for item in out.values():
        item["novelty"] = int(item["same_count"] == 0)
    return out


def shard_by_candidate(tasks: List[Dict[str, Any]], shard_count: int) -> List[List[Dict[str, Any]]]:
    """Keep a candidate's pairs together on one worker, where prefix caching helps them."""
    groups: Dict[int, List[Dict[str, Any]]] = {}
    for task in tasks:
        groups.setdefault(task["candidate_index"], []).append(task)
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(shard_count)]
    for position, group in enumerate(groups.values()):
        shards[position % shard_count].extend(group)
    return shards


def run_judge(
    tasks: List[Dict[str, Any]], model: str, gpu_ids: List[str], work_dir: str, log_dir: str, base_port: int
) -> Dict[str, str | None]:
    """One judge process per GPU. Returns {cache_key: label}; fails if any worker does."""
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "judge_worker.py")
    procs, outputs, logs = [], [], []
    try:
        for i, (gpu, shard) in enumerate(zip(gpu_ids, shard_by_candidate(tasks, len(gpu_ids)))):
            in_path = os.path.join(work_dir, f"judge_tasks_{i}.jsonl")
            out_path = os.path.join(work_dir, f"judge_labels_{i}.jsonl")
            with open(in_path, "w", encoding="utf-8") as fh:
                for task in shard:
                    fh.write(json.dumps(task, ensure_ascii=False) + "\n")
            # Distinct ports: each vLLM engine opens a torch.distributed master port.
            port = str(base_port + 200 + i)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu,"VLLM_DP_MASTER_PORT": port, "MASTER_PORT": port}
            log = open(os.path.join(log_dir, f"judge_{i}.log"), "w")
            logs.append(log)
            procs.append(
                subprocess.Popen(
                    [sys.executable, worker, "--input", in_path, "--output", out_path, "--model", model],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,  # the group below takes vLLM's engine process with it
                )
            )
            outputs.append(out_path)
        deadline = time.time() + JUDGE_TIMEOUT_SECS
        while True:
            codes = [p.poll() for p in procs]
            if any(codes):  # a None is still running, 0 has finished
                raise RuntimeError(f"novelty judge failed, exit codes {codes}; see {log_dir}/judge_*.log")
            if None not in codes:
                break
            if time.time() > deadline:
                raise RuntimeError(f"novelty judge still running after {JUDGE_TIMEOUT_SECS}s; see {log_dir}/judge_*.log")
            time.sleep(2)
    finally:
        for p in procs:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for log in logs:
            log.close()

    labels: Dict[str, str | None] = {}
    for path in outputs:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                labels[row["cache_key"]] = row["parsed_label"]
    if len(labels) != len(tasks):
        raise RuntimeError(f"novelty judge returned {len(labels)} labels for {len(tasks)} pairs")
    return labels
