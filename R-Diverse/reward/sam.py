# Licensed under the Apache License, Version 2.0
"""
R-Diverse's Skill-Aware Measurement (SAM) and its two penalties.

SAM turns a question into a canonical Python `solver` function with a code model and
embeds that code; two questions are similar when their embeddings' cosine is high.

  - batch penalty: the share of the step's rollouts in the question's cluster
    (average linkage on 1 - cosine, threshold 0.3), R-Zero's r_rep with SAM for BLEU.
  - memory penalty (MAP): gamma * [max cos - tau_max]+ + (1 - gamma) * [mean cos - tau_mean]+
    against the embeddings of every earlier iteration's training questions.

The prompt, the generation settings, the code extraction, the pooling and the clustering
are the supplementary code's (utils/prompts.py, start_vllm_server_code.py,
caller_penalty.py). The pooling is not the embedding model card's: the paper's thresholds
fit the mean-pooled values (random question pairs average a cosine of 0.55).

run_sam() runs on the GPUs it is given, beside the solver's servers in a reward step, in
two phases of one process per GPU: the code model, which exits, then the embedder. SAM's
two models are never loaded together. The code model takes RDIVERSE_CODER_MEM_UTIL of a
GPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rzero_timing import timed  # noqa: E402

CODER = "Qwen/Qwen2.5-Coder-7B-Instruct"
EMBEDDER = "jinaai/jina-code-embeddings-1.5b"
# Greedy, as in the paper. There is no retry: it would be the same request, and the one
# failure measured failed again on both of the supplementary code's retries.
CODER_SAMPLING = {"max_tokens": 1024, "temperature": 0.0, "top_p": 1.0, "stop": ["</CODE>"]}
EMBED_MAX_TOKENS = 1024
EMBED_DIM = 1536

# A phase takes about a minute; a worker that hangs must not hold a reward step for hours.
PHASE_TIMEOUT_SECS = 1800

CLUSTER_TAU = 0.3
ALPHA, BETA, GAMMA = 1.0, 1.0, 0.5
TAU_MAX, TAU_MEAN = 0.5, 0.25

# The supplementary code's utils/prompts.py, character for character (tests pin its hash).
PROMPT = """# Role
You are a Strict Python Logic Encoder for Mathematical Problems.

# Objective
Convert the user's Math Question into a **pure, comment-free Python solver function**. The code must represent the abstract solution logic used to solve or prove the problem.

# Critical Constraints (MUST FOLLOW)

1.  **Strictly NO Comments**:
    - The output code must NOT contain any comments (`#` or `\"\"\"`).
    - No docstrings. Pure code only.

2.  **Function Signature (Separating Data from Logic)**:
    - You must define a single function named `solver`.
    - **Extract all numerical values** from the question and put them as **default arguments** in the function definition (e.g., `def solver(n1=35, n2=94):`).
    - The function body should ONLY contain variable definitions (unknowns) and operations/assertions.

3.  **Variable Naming (Abstract Only)**:
    - **FORBIDDEN**: Semantic names (e.g., `apple`, `speed`, `price`).
    - **REQUIRED**: 
        - Arguments: `n1`, `n2`, `n3`...
        - Variables: `x`, `y`, `z`, `a`, `b`, `c`.
        - Constants/Limits: `k`, `m`.

4.  **Handling Proof/Proving Questions**:
    - If the question asks to "Prove X", the code must construct the hypothesis using `sympy` symbols and return a **Boolean** value (`True` if the proof holds).
    - Do not print "Proven". Return the result of the logical check (e.g., `return sympy.simplify(lhs - rhs) == 0`).

5.  **Robustness for Flawed Input**:
    - If the input question is ambiguous, logically flawed, or poorly phrased, **do not complain**.
    - Infer the most likely intended mathematical logic and generate code for that valid interpretation.

6.  **Output Format**:
    - Output ONLY the code block enclosed in `<CODE>` tags.

# Few-Shot Examples

## User Input (Arithmetic):
"John has 5 apples and buys 3 more. How many does he have?"

## Your Output:
<CODE>
def solver(n1=5, n2=3):
    res = n1 + n2
    return res
</CODE>

## User Input (Algebra):
"A farm has chickens and rabbits. There are 35 heads and 94 legs. Find the number of rabbits."

## Your Output:
<CODE>
from sympy import symbols, Eq, solve
def solver(n1=35, n2=94):
    x, y = symbols('x y')
    eq1 = Eq(x + y, n1)
    eq2 = Eq(2*x + 4*y, n2)
    sol = solve((eq1, eq2), (x, y))
    return sol[y]
</CODE>

## User Input (Proof/Theorem):
"Prove that (a+b)^2 is always equal to a^2 + 2ab + b^2."

## Your Output:
<CODE>
from sympy import symbols, simplify
def solver():
    a, b = symbols('a b')
    expr1 = (a + b)**2
    expr2 = a**2 + 2*a*b + b**2
    return simplify(expr1 - expr2) == 0
</CODE>

## User Input (Flawed/Noisy Question):
"Calculate velocity if distance is 100, voltage is 20V... um... and time is 20."

## Your Output:
<CODE>
def solver(n1=100, n2=20):
    v = n1 / n2
    return v
</CODE>

# Begin Task
Input Question:
{question}"""

# What a memory bank's embeddings depend on; one made under other settings is refused.
IDENTITY = {
    "coder": CODER,
    "embedder": EMBEDDER,
    "pooling": f"mean, {EMBED_MAX_TOKENS} tokens",
    "prompt_sha256": hashlib.sha256(PROMPT.encode("utf-8")).hexdigest(),
}


def extract_code(raw: str) -> Optional[str]:
    """The solver code in a response, or None. The stop string removes the closing tag,
    so the usual response is `<CODE>` followed by the code."""
    match = re.search(r"<CODE>(.*?)</CODE>", raw, re.DOTALL) or re.search(r"<CODE>(.*)", raw, re.DOTALL)
    code = match.group(1).strip() if match else ""
    if not code:
        match = re.search(r"```(?:python)?\s*(.*?)```", raw, re.DOTALL)
        code = match.group(1).strip() if match else ""
    return code if "def solver" in code else None


def cluster_sizes(emb: np.ndarray) -> np.ndarray:
    """For each row, how many rows share its cluster. Rows are L2-normalized embeddings."""
    if len(emb) < 2:
        return np.ones(len(emb), dtype=int)
    from sklearn.cluster import AgglomerativeClustering

    dist = 1.0 - emb @ emb.T
    np.fill_diagonal(dist, 0.0)
    labels = AgglomerativeClustering(
        n_clusters=None, distance_threshold=CLUSTER_TAU, metric="precomputed", linkage="average"
    ).fit_predict(dist)
    return np.bincount(labels)[labels]


def map_penalty(emb: np.ndarray, memory: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(penalty, max cosine, mean cosine) of each row against the memory; zeros if it is empty."""
    if len(emb) == 0 or len(memory) == 0:
        zeros = np.zeros(len(emb))
        return zeros, zeros, zeros
    sims = emb @ memory.T
    max_sim, mean_sim = sims.max(axis=1), sims.mean(axis=1)
    penalty = GAMMA * np.maximum(0.0, max_sim - TAU_MAX) + (1.0 - GAMMA) * np.maximum(0.0, mean_sim - TAU_MEAN)
    return penalty, max_sim, mean_sim


WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sam_worker.py")


def _run_workers(mode: str, items: Sequence[str], gpus: Sequence[str], work_dir: str, log_dir: str) -> List[str]:
    """One sam_worker.py per GPU over contiguous shards of `items`; the output paths in order."""
    shards = [s.tolist() for s in np.array_split(np.array(items, dtype=object), len(gpus)) if len(s)]
    procs, outputs = [], []
    try:
        for gpu, shard in zip(gpus, shards):
            in_path = os.path.join(work_dir, f"sam_{mode}_{gpu}_in.json")
            out_path = os.path.join(work_dir, f"sam_{mode}_{gpu}_out.{'json' if mode == 'code' else 'npy'}")
            with open(in_path, "w", encoding="utf-8") as fh:
                json.dump(shard, fh)
            with open(os.path.join(log_dir, f"sam_{mode}_{gpu}.log"), "w") as log:  # the worker keeps its own handle
                procs.append(
                    subprocess.Popen(
                        [sys.executable, WORKER, mode, in_path, out_path],
                        env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,  # the group below takes vLLM's engine process with it
                    )
                )
            outputs.append(out_path)
        deadline = time.time() + PHASE_TIMEOUT_SECS
        while True:
            exit_codes = [p.poll() for p in procs]  # a None is still running, 0 has finished
            if not any(exit_codes) and None not in exit_codes:
                return outputs
            if any(exit_codes) or time.time() > deadline:
                raise RuntimeError(f"SAM {mode} workers failed or timed out, exit codes {exit_codes}; see {log_dir}/sam_{mode}_*.log")
            time.sleep(1)
    finally:
        for p in procs:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def run_sam(questions: Sequence[str], gpus: Sequence[str], work_dir: str, log_dir: str) -> Tuple[List[Optional[str]], np.ndarray]:
    """Codes for `questions` (None where the response has no solver) and the embeddings
    of the codes that exist, in order."""
    codes: List[Optional[str]] = []
    if questions:
        with timed("sam_code"):
            responses: List[str] = []
            for path in _run_workers("code", questions, gpus, work_dir, log_dir):
                with open(path, encoding="utf-8") as fh:
                    responses.extend(json.load(fh))
        codes = [extract_code(raw) for raw in responses]
        for question, raw, code in zip(questions, responses, codes):
            if code is None:  # the next step overwrites the workers' files, so the reason goes to the log
                print(f"[sam] no solver code for {question[:300]!r}: response {raw[:300]!r}", flush=True)
    present = [c for c in codes if c is not None]
    # Measured failure rate: 1 in 10,532. A code model that fails on most questions is
    # broken, and would hand the challenger -10 or empty the memory bank.
    missing = len(codes) - len(present)
    if missing > max(10, len(codes) // 2):
        raise RuntimeError(f"only {len(present)} of {len(codes)} questions got solver code; see {log_dir}/sam_code_*.log")
    emb = np.zeros((0, EMBED_DIM), dtype=np.float32)
    if present:
        with timed("sam_embed"):
            emb = np.concatenate([np.load(path) for path in _run_workers("embed", present, gpus, work_dir, log_dir)])
    if len(codes) != len(questions) or len(emb) != len(present):
        raise RuntimeError(f"SAM returned {len(codes)} codes and {len(emb)} embeddings for {len(questions)} questions")
    return codes, emb
