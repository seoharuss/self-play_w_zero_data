# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""
R-Diverse challenger reward (batched).

Per-rollout score, over one step's whole rollout batch of n:
    format failure:       -1 - 1/n                              # as in ../R-Zero
    no solver code:       -10                                   # supplementary code
    otherwise:            min(s, 1 - s) - r_rep - p_map         # paper Eq. (11), alpha = beta = 1

where
    - the format check is R-Zero's (answer_equiv.parse_challenger_output).
    - `s` is the majority-vote share over m=10 answers from the *current* solver,
      clustered by CoSineVerifier (logged as `p_hat`).
    - `r_rep` is the share of the n rollouts in the question's SAM cluster and `p_map`
      its penalty against the memory bank of the earlier iterations (reward/sam.py).
      Format failures have no question to encode: they join no cluster and are not
      sent to the code model, which would otherwise invent a problem for them.

Each call swaps the reward GPUs: the solver's Flask vLLM servers (ports RZERO_BASE_PORT+i)
answer while SAM's code model and then its embedder run beside them, all unload, then
CoSineVerifier clusters the answers and unloads.

Returned dicts include `score` (used by GRPO), plus diagnostics for logging.
"""

from __future__ import annotations

import functools
import itertools
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests

_RECIPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_RECIPE, "reward"))
import memory_bank  # noqa: E402
from answer_equiv import cluster_majority_batch, parse_challenger_output  # noqa: E402
from rzero_timing import timed  # noqa: E402
from sam import ALPHA, BETA, cluster_sizes, map_penalty, run_sam  # noqa: E402

CODE_FAILURE_REWARD = -10.0
# verl does not pass the step number: this counts the calls of compute_score, one per step.
_STEP = itertools.count(1)

os.environ["NO_PROXY"] = "0.0.0.0,127.0.0.1"


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def _split_list(lst: List, n: int) -> List[List]:
    k, m = divmod(len(lst), n)
    return [lst[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)] for i in range(n)]


def _tmpfile(prefix: str) -> str:
    # JSON handoff files exchanged with the Flask vLLM servers, in the run's log dir.
    ts = int(time.time() * 1000)
    rnd = random.randint(0, 99999)
    return os.path.join(os.environ["RZERO_TEMP_DIR"], f"{prefix}_{ts}_{rnd}.json")


def _fetch(index: int, path: str) -> None:
    port = int(os.environ["RZERO_BASE_PORT"]) + index
    resp = requests.get(
        f"http://127.0.0.1:{port}/hello",
        params={"name": path},
        timeout=float(os.environ["RZERO_HTTP_TIMEOUT"]),
    )
    resp.raise_for_status()


def _bash(script: str, *args: str) -> None:
    subprocess.run(["bash", os.path.join(_RECIPE, script), *args], check=True)


def solver_answers_and_sam(items: List[Dict], questions: List[str]) -> Tuple[List[Dict], List[Optional[str]], np.ndarray]:
    """Load the solver on the reward GPUs, generate m answers per question, unload.
    SAM needs only the questions, so it runs on the same GPUs while the solver answers:
    returns the answers, and the codes and embeddings of `questions` (see sam.run_sam)."""
    gpus, log_dir = os.environ["RZERO_REWARD_GPUS"], os.environ["RZERO_LOG_DIR"]
    with timed("gpu_wait"):
        _bash("wait_gpu_free.sh", gpus)
    try:
        with timed("solver_load"):
            _bash("vllm_service/start.sh", os.environ["RZERO_SOLVER_MODEL"], log_dir)
        with ThreadPoolExecutor(max_workers=1) as pool:
            sam_future = pool.submit(run_sam, questions, gpus.split(), os.environ["RZERO_TEMP_DIR"], log_dir)
            with timed("solver_generate"):
                answers = _query_servers(items)
            with timed("sam_wait"):  # 0 unless SAM outlasts the solver, as in a smoke run
                codes, emb = sam_future.result()
        return answers, codes, emb
    finally:
        with timed("solver_unload"):
            _bash("vllm_service/stop.sh", log_dir)


@functools.lru_cache(maxsize=1)
def memory_embeddings() -> np.ndarray:
    """Embeddings of the earlier iterations' training questions; fixed during a stage."""
    return memory_bank.load(os.environ["RDIVERSE_MEMORY_DIR"], int(os.environ["RDIVERSE_ITER"]))[1]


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
    """Shard across the Flask vLLM servers, one per reward GPU; return results in order,
    each {question, answer, results}."""
    t0 = time.time()
    n_servers = len(os.environ["RZERO_REWARD_GPUS"].split())
    shards = _split_list(items, n_servers)
    paths = [_tmpfile(f"chal_{i}") for i in range(n_servers)]
    for path, shard in zip(paths, shards):
        with open(path, "w") as fh:
            json.dump(shard, fh)
    with ThreadPoolExecutor(max_workers=n_servers) as pool:
        futures = [pool.submit(_fetch, i, paths[i]) for i in range(n_servers)]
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
    n = len(parsed)
    valid = [i for i, p in enumerate(parsed) if p["question"]]
    questions = [parsed[i]["question"] for i in valid]
    memory = memory_embeddings()  # first, so that a missing or foreign memory bank stops the run at once

    server_out, codes, emb = solver_answers_and_sam(parsed, questions)
    # One entry per input, in order, empty placeholders included. A mismatch means
    # the pairing below would be wrong, so it must not be papered over.
    if len(server_out) != n:
        raise RuntimeError(f"solver servers returned {len(server_out)} results for {n} prompts")

    votes = majority_votes(questions, [server_out[i]["results"] for i in valid])
    p_hats = {i: p for i, (_, p, _) in zip(valid, votes)}

    coded = [i for i, code in zip(valid, codes) if code is not None]  # the rollout of each row of emb
    # ALL rollouts count toward n, format failures included, as for R-Zero's r_rep.
    r_rep = cluster_sizes(emb) / n
    p_map, max_sim, mean_sim = map_penalty(emb, memory)

    # The module docstring's three cases, each overriding the one before. A format failure
    # logs the singleton share 1/n that its score contains; -10 replaces the formula, so
    # it logs no penalty.
    scores: List[Dict[str, float]] = [
        {"score": -1.0 - 1.0 / n, "format": 0.0, "code_ok": 0.0, "p_hat": 0.0, "r_rep": 1.0 / n, "p_map": 0.0, "max_sim": 0.0, "mean_sim": 0.0}
        for _ in range(n)
    ]
    for i, p_hat in p_hats.items():  # format OK
        scores[i].update(score=CODE_FAILURE_REWARD, format=1.0, p_hat=p_hat, r_rep=0.0)
    for k, i in enumerate(coded):  # and solver code
        p_hat = p_hats[i]
        scores[i].update(
            score=min(p_hat, 1.0 - p_hat) - ALPHA * float(r_rep[k]) - BETA * float(p_map[k]),
            code_ok=1.0,
            r_rep=float(r_rep[k]),
            p_map=float(p_map[k]),
            max_sim=float(max_sim[k]),
            mean_sim=float(mean_sim[k]),
        )

    # What the two penalties were computed from, for checking them independently.
    sam_dir = os.path.join(os.environ["RZERO_LOG_DIR"], "sam_steps")
    os.makedirs(sam_dir, exist_ok=True)
    np.savez(
        os.path.join(sam_dir, f"step{next(_STEP)}.npz"),
        emb=emb,
        rollout=np.array(coded),
        questions=json.dumps([parsed[i]["question"] for i in coded]),
        codes=json.dumps([code for code in codes if code is not None]),
    )
    below = sum(1 for i in coded if scores[i]["score"] < -1.0 - 1.0 / n)
    print(f"[reward] rollouts={n} format_ok={len(valid)} code_ok={len(coded)} memory={len(memory)} below_format_failure={below}", flush=True)
    return scores
