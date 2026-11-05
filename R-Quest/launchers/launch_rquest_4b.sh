#!/bin/bash
# R-Quest on Qwen3-4B-Base, 10 iterations, vllm-0.11 training env.
# RZERO_START_ITER>1 resumes from existing iter(START-1) checkpoints under
# CKPT_ROOT. Set SMOKE=1 for a quick end-to-end layout check (1-step, 400 q,
# 1 iter).
set -uo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
cd "$SCRIPT_DIR/.."

# RZERO_ENV_FILE: env file exporting secrets (HF_TOKEN, WANDB_API_KEY).
RZERO_ENV_FILE="${RZERO_ENV_FILE:?export RZERO_ENV_FILE=/path/to/.env with HF_TOKEN and WANDB_API_KEY}"
set -a
source "$RZERO_ENV_FILE"
set +a

# RZERO_VENV: venv built from requirements/requirements-train-vllm011.txt.
export RZERO_VENV="${RZERO_VENV:?export RZERO_VENV=/path/to/venv built from requirements-train-vllm011.txt}"
# OUT_ROOT: run artifacts (questions/logs/evals). CKPT_ROOT: checkpoint root.
export OUT_ROOT="${OUT_ROOT:?export OUT_ROOT=/path/to/output root for this run}"
export CKPT_ROOT="${CKPT_ROOT:?export CKPT_ROOT=/path/to/checkpoint root}"
export BASE_MODEL=Qwen/Qwen3-4B-Base
export INITIAL_SOLVER=jinyuan222/R-Quest-Qwen3-4B-Validity-RL
export RQUEST_JUDGE_MODEL=Qwen/Qwen3-4B-Base

# --- GPU layout (4 GPU: 0-3) --- same as the script defaults, restated here so
# the whole layout is visible at the launcher.
export RZERO_GPUS="0,1,2,3"                # cleanup_between_phases scope
export RZERO_CHAL_TRAIN_GPUS="0,1"         # challenger FSDP trainer (2 GPU)
export RZERO_REWARD_GPUS="2 3"             # solver, verifier, novelty judge, in turn (2)
export RZERO_NUM_SERVERS=2                 # must == #reward GPUs
export RZERO_SOLVER_TRAIN_GPUS="0,1,2,3"   # solver FSDP trainer (4 GPU)
export RZERO_GEN_GPUS="0 1 2 3"            # gen/filter parallel (4 GPU)

# --- Run isolation (see env_prelude.sh) ---
# cleanup_between_phases.sh kills ray by SUBSTRING match on $RAY_TMPDIR, so concurrent
# runs need paths that are not substrings of each other.
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/ray_rqb_4b}"
export RZERO_CACHE_ROOT="${RZERO_CACHE_ROOT:-$HOME/.cache/r_quest_baseline}"

export RZERO_START_ITER=${RZERO_START_ITER:-1}
export RZERO_NITER=${RZERO_NITER:-10}
export RZERO_SKIP_PER_ITER_EVAL=${RZERO_SKIP_PER_ITER_EVAL:-1}

# SMOKE=1 makes run_rquest.sh use RZERO_SMOKE_NITER (default 1), not RZERO_NITER.
if [[ "${SMOKE:-0}" == "1" ]]; then EFF_NITER="${RZERO_SMOKE_NITER:-1}"; else EFF_NITER="$RZERO_NITER"; fi
echo "=== [launch_rquest_4b] $(date '+%F %T') SMOKE=${SMOKE:-0} START=$RZERO_START_ITER NITER=$EFF_NITER venv=vllm011 ==="
exec bash run_rquest.sh
