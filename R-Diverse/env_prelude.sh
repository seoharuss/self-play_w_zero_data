#!/bin/bash
# Environment, GPU layout and small helpers shared by all R-Diverse recipe scripts.
# Sourced (not executed) by every script that starts a model or a trainer. Every value is
# a default: a caller-set variable wins.

# --- Caches ---------------------------------------------------------------------
# On hosts with /tmp mounted noexec, triton writes .so files under /tmp/torchinductor_$USER/
# and dlopen()s them, which fails with "failed to map segment from shared object" at vLLM
# warmup. A sibling run on other GPUs should set RZERO_CACHE_ROOT to its own path:
# concurrent writes to a shared inductor/triton cache can kill vLLM EngineCore workers.
RZERO_CACHE_ROOT="${RZERO_CACHE_ROOT:-$HOME/.cache/rzero}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$RZERO_CACHE_ROOT/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$RZERO_CACHE_ROOT/torchinductor}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$RZERO_CACHE_ROOT/vllm_compile}"
# triton also stages the compiled .so through TMPDIR before moving it.
export TMPDIR="${TMPDIR:-$RZERO_CACHE_ROOT/tmp}"
export PYTORCH_KERNEL_CACHE_PATH="${PYTORCH_KERNEL_CACHE_PATH:-$RZERO_CACHE_ROOT/torchinductor}"

# Ray's AF_UNIX socket paths (<tmpdir>/ray/session_<long>/sockets/...) can exceed Linux's
# 107-byte limit under a long $HOME, so they stay on a short /tmp path; nothing is executed
# from there. cleanup_between_phases.sh kills the ray daemons whose command line contains
# this path, so concurrent runs need values that are not substrings of each other.
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/ray_rzero}"
mkdir -p "$RAY_TMPDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT" "$TMPDIR"

# --- vLLM 0.11 --------------------------------------------------------------------
export VLLM_DISABLE_COMPILE_CACHE=${VLLM_DISABLE_COMPILE_CACHE:-1}
export VLLM_USE_DEEP_GEMM=${VLLM_USE_DEEP_GEMM:-0}
# Attention backend and sampler, pinned away from FlashInfer for two reasons:
#  1. Without a CUDA toolkit (no nvcc), FlashInfer's JIT compilation crashes with
#     "FileNotFoundError: 'nvcc'".
#  2. On SM100 (B200-class), an unpinned backend selects FlashInfer with TRTLLM-gen
#     attention, and a colocated rollout EngineCore can then futex-deadlock on idle/resume.
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}

# transformers >= 5 calls list_repo_templates() inside AutoTokenizer.from_pretrained, which
# hits the Hub even when every file is cached, so runs are offline unless the caller says
# otherwise (export HF_HUB_OFFLINE=0).
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}

# --- wandb ------------------------------------------------------------------------
export RZERO_WANDB_PROJECT=${RZERO_WANDB_PROJECT:-R-Diverse}
# Bounds wandb's end-of-stage flush: without it an unreachable backend hangs every stage at
# teardown with the GPUs idle. Unsent data stays on disk for `wandb sync`. The verl patch
# adds a coarser outer bound (JZERO_WANDB_SHUTDOWN_TIMEOUT, default 120s).
export WANDB_FINISH_TIMEOUT=${WANDB_FINISH_TIMEOUT:-120}

# --- GPU layout (one node, 4 GPUs) ------------------------------------------------
export RZERO_GPUS=${RZERO_GPUS:-0,1,2,3}                            # all of them: cleanup_between_phases.sh scope
export RZERO_CHAL_TRAIN_GPUS=${RZERO_CHAL_TRAIN_GPUS:-0,1}          # challenger trainer and rollout
export RZERO_REWARD_GPUS=${RZERO_REWARD_GPUS:-2 3}                  # challenger reward: solver with SAM beside it, then verifier
export RZERO_SOLVER_TRAIN_GPUS=${RZERO_SOLVER_TRAIN_GPUS:-0,1,2,3}  # solver trainer and rollout
export RZERO_SOLVER_VERIFIER_GPUS=${RZERO_SOLVER_VERIFIER_GPUS:-3}  # small verifier beside the solver trainer
export RZERO_GEN_GPUS=${RZERO_GEN_GPUS:-0 1 2 3}                    # question generation, filter, memory bank

# --- Reward services ---------------------------------------------------------------
# The solver's Flask servers listen on RZERO_BASE_PORT + <server index>.
export RZERO_BASE_PORT=${RZERO_BASE_PORT:-18000}
# One reward step asks the solver for 512 * 10 = 5120 generations.
export RZERO_HTTP_TIMEOUT=${RZERO_HTTP_TIMEOUT:-7200}
# SAM's code model shares a reward GPU with a solver server, which takes 0.7 of it. 0.15 is
# 27 GiB on a B200: 14 GiB of weights and a KV cache for a few hundred 1,000-token prompts.
export RDIVERSE_CODER_MEM_UTIL=${RDIVERSE_CODER_MEM_UTIL:-0.15}
# CoSineVerifier (verifier_service/start.sh): one server per GPU, on port BASE + <gpu index>.
export RZERO_VERIFIER_MODEL=${RZERO_VERIFIER_MODEL:-Nanbeige/CoSineVerifier-Tool-4B}
export RZERO_VERIFIER_BASE_PORT=${RZERO_VERIFIER_BASE_PORT:-18200}
export RZERO_VERIFIER_MEM_UTIL=${RZERO_VERIFIER_MEM_UTIL:-0.5}
export RZERO_VERIFIER_MAX_MODEL_LEN=${RZERO_VERIFIER_MAX_MODEL_LEN:-16384}
export RZERO_VERIFIER_PID_DIR=${RZERO_VERIFIER_PID_DIR:-$RAY_TMPDIR/verifier_pids}

# --- Helpers ----------------------------------------------------------------------
# Timing record, read by reward/merge_iteration_wandb.py. reward/rzero_timing.py is the
# Python side. A failed write must never stop training.
timing_record() {  # name seconds
    [[ -n "${RZERO_TIMING_FILE:-}" ]] || return 0
    printf '{"stage": "%s", "name": "%s", "secs": %s}\n' \
        "${RZERO_TIMING_STAGE:-other}" "$1" "$2" >> "$RZERO_TIMING_FILE" || true
}

# Comma-separated URLs of the verifier servers on the given GPUs, for RZERO_VERIFIER_URLS.
verifier_urls() {  # "<gpu indices>"
    local g urls=""
    for g in $1; do
        urls+="${urls:+,}http://127.0.0.1:$((RZERO_VERIFIER_BASE_PORT + g))"
    done
    echo "$urls"
}

# Wait for every pid; fails if any of them did.
wait_all() {
    local fail=0 pid
    for pid in "$@"; do
        wait "$pid" || fail=1
    done
    return $fail
}
