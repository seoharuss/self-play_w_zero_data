# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""
R-Zero challenger reward (batched).

Per-rollout score:
    format OK:   max(0, 1 - 2 * |p_hat - 0.5| - r_rep)        # paper Eq. (Sec 3)
    format FAIL: -1 - 1/n                                      # R-Zero official

where
    - format OK means exactly one <question> and one </question> in that order,
      with a non-empty question between them, and exactly one balanced \\boxed{}
      whose content is non-empty and not the prompt's "final_answer" placeholder.
    - `p_hat` is the majority-vote fraction over m=10 answers from the *current*
      solver. Each call swaps the reward GPUs: load the solver's Flask vLLM servers
      (ports RZERO_BASE_PORT+i), generate, unload, then load CoSineVerifier, cluster
      the answers, unload.
    - `r_rep` is the BLEU-based repetition penalty: the share of the whole rollout
      batch (train_batch_size * rollout.n) in the same agglomerative cluster as
      this question, using distance = 1 - BLEU and `distance_threshold=tau`.
    - n is that batch size. As in the official code, BLEU against an empty string
      is 0, so each format-failed rollout is a cluster of its own, hence 1/n.

Returned dicts include `score` (used by GRPO), plus `format`, `p_hat`,
`r_rep` for logging.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import regex as re
import requests
from joblib import Parallel, delayed
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from sklearn.cluster import AgglomerativeClustering

_RECIPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_RECIPE, "reward"))
from answer_equiv import closing_brace, cluster_majority_batch  # noqa: E402


_BOXED_OPEN_RE = re.compile(r"\\boxed\s*\{")


def parse_challenger_output(text: str) -> Optional[Tuple[str, str]]:
    """(question, answer) if `text` passes the format check, else None."""
    if text.count("<question>") != 1 or text.count("</question>") != 1:
        return None
    start, end = text.index("<question>") + len("<question>"), text.index("</question>")
    if end < start:
        return None
    question = text[start:end].strip()
    boxes = list(_BOXED_OPEN_RE.finditer(text))
    if not question or len(boxes) != 1:
        return None
    box_start = boxes[0].end()
    box_end = closing_brace(text, box_start)
    if box_end == -1:
        return None
    answer = text[box_start:box_end].strip()
    # Reject the prompt's literal placeholder and its spellings, e.g. final\\_answer.
    if not answer or "finalanswer" in re.sub(r"[^a-z]", "", answer.lower()):
        return None
    return question, answer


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

BLEU_TAU = float(os.getenv("RZERO_BLEU_TAU", "0.5"))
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
    _bash("wait_gpu_free.sh", gpus)
    try:
        _bash("vllm_service/start.sh", os.environ["RZERO_SOLVER_MODEL"], log_dir)
        return _query_servers(items)
    finally:
        _bash("vllm_service/stop.sh", log_dir)


def majority_votes(questions: List[str], boxed_lists: List[List[str]]) -> List[Tuple[str, float, int]]:
    """Load the verifier on the reward GPUs, cluster every question's answers, unload."""
    gpus, log_dir = os.environ["RZERO_REWARD_GPUS"], os.environ["RZERO_LOG_DIR"]
    base = int(os.environ["RZERO_VERIFIER_BASE_PORT"])
    _bash("wait_gpu_free.sh", gpus)
    try:
        _bash("verifier_service/start.sh", gpus, log_dir)
        urls = [f"http://127.0.0.1:{base + int(g)}" for g in gpus.split()]
        return cluster_majority_batch(questions, boxed_lists, urls)
    finally:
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


# ---------------------------------------------------------------------------
# BLEU repetition penalty
# ---------------------------------------------------------------------------
def _bleu_row(i: int, tokens: List[List[str]]) -> Tuple[int, List[float]]:
    smoother = SmoothingFunction().method1
    return i, [
        1.0 - float(sentence_bleu([tokens[j]], tokens[i], smoothing_function=smoother))
        for j in range(i + 1, len(tokens))
    ]


def _bleu_distance_matrix(sentences: List[str]) -> np.ndarray:
    # O(n^2) in pure Python, about 5 CPU-minutes at n=2048, hence processes.
    n = len(sentences)
    tokens = [s.split() for s in sentences]
    dist = np.zeros((n, n), dtype=np.float32)
    jobs = 1 if n <= 256 else 32
    rows = Parallel(n_jobs=jobs, batch_size=8)(delayed(_bleu_row)(i, tokens) for i in range(n))
    for i, row in rows:
        dist[i, i + 1 :] = row
        dist[i + 1 :, i] = row
    return dist


def cluster_share(problems: List[str]) -> List[float]:
    """Per-problem share of the batch in its BLEU cluster (official `cluster_share_per_problem`).

    Empty strings (format failures) have BLEU 0 with everything, itself included,
    so each one is a singleton and cannot join a cluster at threshold < 1. BLEU is
    computed once per distinct question, but the clustering sees every copy: average
    linkage depends on how many there are.
    """
    n = len(problems)
    if n == 0:
        return []
    uniq: Dict[str, int] = {}
    for p in problems:
        if p:
            uniq.setdefault(p, len(uniq))
    present = [p for p in problems if p]
    labels = [0] * len(present)
    if len(uniq) >= 2:
        t0 = time.time()
        ids = np.array([uniq[p] for p in present])
        labels = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=BLEU_TAU,
            metric="precomputed",
            linkage="average",
        ).fit_predict(_bleu_distance_matrix(list(uniq))[np.ix_(ids, ids)])
        print(f"[reward] clustered n={n} n_unique={len(uniq)} in {time.time() - t0:.1f}s", flush=True)
    sizes = Counter(labels)
    share = iter(sizes[lab] / n for lab in labels)
    return [next(share) if p else 1.0 / n for p in problems]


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
    """
    verl BatchRewardManager signature.

    Each `solution_str` is a challenger rollout; we extract:
        <question>...</question>  and  \\boxed{...}
    then query the solver servers for p_hat and compute the BLEU penalty.
    """
    parsed: List[Dict[str, str]] = []
    for s in solution_strs:
        out = parse_challenger_output(s)
        parsed.append({"question": out[0], "answer": out[1]} if out else {"question": "", "answer": ""})

    server_out = solver_answers(parsed)
    # One entry per input, in order, empty placeholders included. A mismatch means
    # the pairing below would be wrong, so it must not be papered over.
    if len(server_out) != len(parsed):
        raise RuntimeError(f"solver servers returned {len(server_out)} results for {len(parsed)} prompts")

    valid = [i for i, r in enumerate(server_out) if r["question"]]
    votes = majority_votes([server_out[i]["question"] for i in valid], [server_out[i]["results"] for i in valid])
    p_hats = {i: p for i, (_, p, _) in zip(valid, votes)}

    # ALL rollouts count toward n, format failures included, as in the official
    # caller_penalty.py.
    all_q = [r["question"] for r in server_out]
    r_rep = cluster_share(all_q)

    scores: List[Dict[str, float]] = []
    for i, r in enumerate(server_out):
        fmt = 1.0 if r["question"] else 0.0
        p_hat = p_hats.get(i, 0.0)
        rrep_i = float(r_rep[i])
        if fmt == 0.0:
            # R-Zero official: -1 minus the singleton penalty, i.e. -1 - 1/n.
            final = -1.0 - rrep_i
        else:
            # paper-spec: max(0, 1 - 2|p_hat - 0.5| - r_rep)
            final = max(0.0, 1.0 - 2.0 * abs(p_hat - 0.5) - rrep_i)
        scores.append(
            {
                "score": float(final),
                "format": fmt,
                "p_hat": p_hat,
                "r_rep": rrep_i,
            }
        )
    return scores
