# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""
R-Quest challenger reward (batched).

Per-rollout score:
    format failure:              -0.5
    rejected by the validity gate: 1/2 - u        (u = INVALID share of 9 votes, u >= 5/9)
    otherwise:                   novelty * min(s, 1 - s)

where
    - format OK means exactly one <question> and one </question> in that order,
      with a non-empty question between them, and exactly one balanced \\boxed{}
      whose content is non-empty and not the prompt's "final_answer" placeholder.
    - `s` is the majority share over m=10 fresh math answers from the current solver,
      taken only for questions that passed the gate.
    - `novelty` is 0 if the frozen base model judges the question SAME_TYPE as any of
      K=8 others sampled from the batch's format-OK questions, else 1.

Each call swaps the reward GPUs through three models, each unloaded before the next
loads: the solver (votes and answers), CoSineVerifier (clusters answers into s), and
the base model (novelty).

Returned dicts include `score` (used by GRPO), plus diagnostics for logging.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple

import requests

_RECIPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_RECIPE, "reward"))
from answer_equiv import cluster_majority_batch, parse_challenger_output  # noqa: E402
from novelty import (  # noqa: E402
    NOVELTY_K,
    NOVELTY_SEED,
    aggregate_novelty,
    build_pair_plan,
    run_judge,
    sample_references,
)
from rzero_timing import timed  # noqa: E402


# As in the official code; the paper's text says -1. This is R-Zero's -1 on R-Quest's
# reward scale, half of R-Zero's, so GRPO's normalized advantages stay comparable.
FORMAT_FAILURE_REWARD = -0.5

NUM_SERVERS = int(os.getenv("RZERO_NUM_SERVERS", "2"))
BASE_PORT = int(os.getenv("RZERO_BASE_PORT", "5000"))
# JSON handoff files exchanged with the Flask vLLM servers; the training scripts
# point RZERO_TEMP_DIR at the run's log dir.
TEMP_DIR = os.getenv(
    "RZERO_TEMP_DIR",
    os.path.join(tempfile.gettempdir(), "rzero_reward_tmp"),
)
os.makedirs(TEMP_DIR, exist_ok=True)
os.environ["NO_PROXY"] = "0.0.0.0,127.0.0.1"

HTTP_TIMEOUT = float(os.getenv("RZERO_HTTP_TIMEOUT", "3600"))


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def _split_list(lst: List, n: int) -> List[List]:
    k, m = divmod(len(lst), n)
    return [lst[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)] for i in range(n)]


def _tmpfile(prefix: str) -> str:
    ts = int(time.time() * 1000)
    rnd = random.randint(0, 99999)
    return os.path.join(TEMP_DIR, f"{prefix}_{ts}_{rnd}.json")


def _fetch(index: int, path: str) -> None:
    port = BASE_PORT + index
    resp = requests.get(
        f"http://127.0.0.1:{port}/hello",
        params={"name": path},
        timeout=HTTP_TIMEOUT,
    )
    resp.raise_for_status()


def _bash(script: str, *args: str) -> None:
    subprocess.run(["bash", os.path.join(_RECIPE, script), *args], check=True)


def solver_answers(items: List[Dict]) -> List[Dict]:
    """Load the solver on the reward GPUs, generate m answers per question, unload."""
    gpus, log_dir = os.environ["RZERO_REWARD_GPUS"], os.environ["RZERO_LOG_DIR"]
    with timed("gpu_wait"):
        _bash("wait_gpu_free.sh", gpus)
    try:
        with timed("solver_load"):
            _bash("vllm_service/start.sh", os.environ["RZERO_SOLVER_MODEL"], log_dir)
        with timed("solver_generate"):
            return _query_servers(items)
    finally:
        with timed("solver_unload"):
            _bash("vllm_service/stop.sh", log_dir)


def majority_votes(questions: List[str], boxed_lists: List[List[str]]) -> List[Tuple[str, float, int]]:
    """Load the verifier on the reward GPUs, cluster every question's answers, unload."""
    gpus, log_dir = os.environ["RZERO_REWARD_GPUS"], os.environ["RZERO_LOG_DIR"]
    base = int(os.environ["RZERO_VERIFIER_BASE_PORT"])
    with timed("gpu_wait"):
        _bash("wait_gpu_free.sh", gpus)
    try:
        with timed("verifier_load"):
            _bash("verifier_service/start.sh", gpus, log_dir)
        urls = [f"http://127.0.0.1:{base + int(g)}" for g in gpus.split()]
        with timed("verifier_cluster"):
            return cluster_majority_batch(questions, boxed_lists, urls)
    finally:
        with timed("verifier_unload"):
            _bash("verifier_service/stop.sh")


def _query_servers(items: List[Dict]) -> List[Dict]:
    """Shard across NUM_SERVERS Flask vLLM servers; return results in order,
    each {question, answer, results}."""
    t0 = time.time()
    shards = _split_list(items, NUM_SERVERS)
    paths = [_tmpfile(f"chal_{i}") for i in range(NUM_SERVERS)]
    for path, shard in zip(paths, shards):
        with open(path, "w") as fh:
            json.dump(shard, fh)
    with ThreadPoolExecutor(max_workers=NUM_SERVERS) as pool:
        futures = [pool.submit(_fetch, i, paths[i]) for i in range(NUM_SERVERS)]
        for f in as_completed(futures):
            f.result()
    out: List[Dict] = []
    for path in paths:
        rpath = path.replace(".json", "_results.json")
        with open(rpath) as fh:
            out.extend(json.load(fh))
        try:
            os.remove(rpath)
        except FileNotFoundError:
            pass
    print(f"[reward] solver answers n={len(items)} in {time.time() - t0:.1f}s", flush=True)
    return out


def novelty_stats(questions: Dict[int, str], judged: List[int]) -> Dict[int, Dict[str, int]]:
    """Novelty of the `judged` questions; references come from all of `questions`.

    The rejected questions' novelty would be discarded, so they are not judged, though
    they remain possible references, as they are in R-Quest.
    """
    references = sample_references(questions, NOVELTY_K, NOVELTY_SEED)
    instances, tasks = build_pair_plan(questions, judged, references)
    if not tasks:
        return aggregate_novelty(judged, instances, {})
    gpus, log_dir = os.environ["RZERO_REWARD_GPUS"], os.environ["RZERO_LOG_DIR"]
    with timed("gpu_wait"):
        _bash("wait_gpu_free.sh", gpus)
    t0 = time.time()
    with timed("judge_total"):
        labels = run_judge(list(tasks.values()), os.environ["RQUEST_JUDGE_MODEL"], gpus.split(), TEMP_DIR, log_dir, BASE_PORT)
    print(f"[reward] novelty pairs={len(instances)} unique={len(tasks)} in {time.time() - t0:.1f}s", flush=True)
    return aggregate_novelty(judged, instances, labels)


# ---------------------------------------------------------------------------
# Public entrypoint expected by verl's custom_reward_function
# ---------------------------------------------------------------------------
def compute_score(
    data_sources: List[str],
    solution_strs: List[str],
    ground_truths: List,
    extra_infos: List[Dict],
    **kwargs,
) -> List[Dict[str, float]]:
    """verl BatchRewardManager signature; see the module docstring for the score."""
    parsed: List[Dict[str, str]] = []
    for s in solution_strs:
        out = parse_challenger_output(s)
        parsed.append({"question": out[0], "answer": out[1]} if out else {"question": "", "answer": ""})

    server_out = solver_answers(parsed)
    # One entry per input, in order, empty placeholders included. A mismatch means
    # the pairing below would be wrong, so it must not be papered over.
    if len(server_out) != len(parsed):
        raise RuntimeError(f"solver servers returned {len(server_out)} results for {len(parsed)} prompts")

    well_formed = {i: r["question"] for i, r in enumerate(server_out) if r["question"]}
    passed = [i for i in well_formed if server_out[i]["validity_decision"] == "VALID"]
    shares: Dict[int, float] = {}
    novelty: Dict[int, Dict[str, int]] = {}
    if passed:
        votes = majority_votes([server_out[i]["question"] for i in passed], [server_out[i]["results"] for i in passed])
        shares = {i: s for i, (_, s, _) in zip(passed, votes)}
        novelty = novelty_stats(well_formed, passed)

    scores: List[Dict[str, float]] = []
    for i, r in enumerate(server_out):
        share = shares.get(i, 0.0)
        stats = novelty.get(i, {})
        if i not in well_formed:
            final = FORMAT_FAILURE_REWARD
        elif i in shares:
            final = stats["novelty"] * min(share, 1.0 - share)
        else:
            final = r["validity_penalty"]
        scores.append(
            {
                "score": float(final),
                "format": 1.0 if i in well_formed else 0.0,
                "validity_valid": 1.0 if i in shares else 0.0,
                "invalid_votes": float(r.get("invalid_votes", 0)),
                "p_hat": share,
                "novelty": float(stats.get("novelty", 0)),
                "same_count": float(stats.get("same_count", 0)),
                "judge_parse_failures": float(stats.get("parse_failure_count", 0)),
            }
        )
    print(
        f"[reward] rollouts={len(scores)} format_ok={len(well_formed)} gate_passed={len(passed)} "
        f"novel={sum(s['novelty'] for s in scores):.0f}",
        flush=True,
    )
    return scores
