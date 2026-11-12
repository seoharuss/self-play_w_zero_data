#!/bin/bash
# R-Diverse on Qwen3-4B-Base, on 4 GPUs (layout in env_prelude.sh).
# SMOKE=1 runs a tiny end-to-end check; RZERO_START_ITER>1 resumes (see run_rdiverse.sh).
set -uo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

# RZERO_ENV_FILE: an env file holding WANDB_API_KEY, or WANDB_MODE=offline.
RZERO_ENV_FILE="${RZERO_ENV_FILE:?export RZERO_ENV_FILE=/path/to/env file with WANDB_API_KEY or WANDB_MODE=offline}"
set -a
source "$RZERO_ENV_FILE"
set +a

export RZERO_VENV="${RZERO_VENV:?export RZERO_VENV=/path/to/venv built from requirements/requirements-train-vllm011.txt}"
# OUT_ROOT: run artifacts (questions, logs, evals). CKPT_ROOT: checkpoints and the memory bank.
export OUT_ROOT="${OUT_ROOT:?export OUT_ROOT=/path/to/output root for this run}"
export CKPT_ROOT="${CKPT_ROOT:?export CKPT_ROOT=/path/to/checkpoint root}"
export BASE_MODEL=Qwen/Qwen3-4B-Base

# Run isolation, see env_prelude.sh: concurrent runs need RAY_TMPDIR values that are not
# substrings of each other.
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/ray_rdv_4b}"
export RZERO_CACHE_ROOT="${RZERO_CACHE_ROOT:-$HOME/.cache/r_diverse_baseline}"

echo "=== [launch_rdiverse_4b] $(date '+%F %T') SMOKE=${SMOKE:-0} ==="
exec bash run_rdiverse.sh
