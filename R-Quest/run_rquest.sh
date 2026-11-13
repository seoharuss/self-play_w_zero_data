#!/bin/bash
# Orchestrate R-Quest self-play iterations (RZERO_NITER, default 10).
#
# SMOKE=1 runs a tiny end-to-end check instead: 1 iteration, 1 challenger step on 32
# prompts, 400 questions, 1 solver step on 8 prompts. Each is overridable through
# RZERO_SMOKE_{NITER,CHAL_STEPS,CHAL_BATCH,NUM_Q,SOLVER_STEPS,SOLVER_BATCH,SOLVER_MINI_BATCH}.
#
# Usage: bash run_rquest.sh

set -euo pipefail
set -x

RZERO_VENV="${RZERO_VENV:?export RZERO_VENV=/path/to/venv built from requirements/requirements-train-vllm011.txt}"
source "$RZERO_VENV/bin/activate"

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
source "$SCRIPT_DIR/env_prelude.sh"

# OUT_ROOT: run artifacts (generated questions, filtered data, logs, evals).
OUT_ROOT="${OUT_ROOT:?export OUT_ROOT=/path/to/output root for this run}"
CKPT_ROOT=${CKPT_ROOT:-"$SCRIPT_DIR/checkpoints"}
mkdir -p "$CKPT_ROOT"

# The challenger starts from the base model, the solver from its validity-trained
# checkpoint.
BASE_MODEL=${BASE_MODEL:-"Qwen/Qwen3-4B-Base"}
INITIAL_SOLVER=${INITIAL_SOLVER:-"jinyuan222/R-Quest-Qwen3-4B-Validity-RL"}

# Without this hunk of patches/verl-core-rzero-fixes.patch a full rollout batch can
# never gather: catch it now rather than hours into the first reward step.
python - <<'CHECK'
import inspect
from verl.experimental.reward_loop import reward_loop
if "VERL_REWARD_WORKER_MAX_CONCURRENCY" not in inspect.getsource(reward_loop):
    raise SystemExit("verl is missing patches/verl-core-rzero-fixes.patch; re-run setup_env.sh")
CHECK

# The replay data is first read after question generation and filtering, and runs are
# usually offline: find out now, not hours in, if anything was never downloaded.
PYTHONPATH="$SCRIPT_DIR" python - "$INITIAL_SOLVER" "$BASE_MODEL" "${RQUEST_JUDGE_MODEL:-Qwen/Qwen3-4B-Base}" <<'CHECK'
import os, sys
from huggingface_hub import snapshot_download
from question_filter.upload_to_parquet import check_terra_row, load_terra_train
for model in set(sys.argv[1:]):
    if not os.path.isdir(model):
        snapshot_download(model)
for row in load_terra_train():
    check_terra_row(row)
CHECK

if [[ "${SMOKE:-0}" == "1" ]]; then
    TAG="smoke"
    NITER=${RZERO_SMOKE_NITER:-1}
    CHAL_STEPS=${RZERO_SMOKE_CHAL_STEPS:-1}
    CHAL_BATCH=${RZERO_SMOKE_CHAL_BATCH:-32}
    NUM_Q=${RZERO_SMOKE_NUM_Q:-400}
    SOLVER_STEPS=${RZERO_SMOKE_SOLVER_STEPS:-1}
    SOLVER_BATCH=${RZERO_SMOKE_SOLVER_BATCH:-8}
    SOLVER_MINI_BATCH=${RZERO_SMOKE_SOLVER_MINI_BATCH:-4}
else
    TAG="full"
    NITER=${RZERO_NITER:-10}
    CHAL_STEPS=5
    CHAL_BATCH=128
    NUM_Q=10000
    SOLVER_STEPS=15
    SOLVER_BATCH=128
    SOLVER_MINI_BATCH=32
fi
CHAL_MINI_BATCH=32

# RZERO_START_ITER > 1 skips the earlier iterations and starts from their exports.
START_ITER=${RZERO_START_ITER:-1}
echo "[run_rquest] BASE=$BASE_MODEL INITIAL_SOLVER=$INITIAL_SOLVER TAG=$TAG NITER=$NITER START_ITER=$START_ITER"

# A stage's export, the only thing it leaves behind (see export_hf in grpo_stage.sh).
stage_export() {  # exp_name steps
    echo "$CKPT_ROOT/$1/global_step_$2/actor/huggingface"
}
is_exported() {  # exp_name steps
    [[ -f "$(stage_export "$1" "$2")/.export_complete" ]]
}

# "rquest_": rerunning skips any stage whose export exists, so sharing a CKPT_ROOT with
# an R-Zero run must not make its checkpoints look like this run's.
stage_name() {  # iter role
    echo "rquest_iter${1}_${2}_${TAG}"
}

PREV_SOLVER="$INITIAL_SOLVER"
PREV_CHALLENGER="$BASE_MODEL"
if [[ "$START_ITER" -gt 1 ]]; then
    PREV_ITER=$((START_ITER - 1))
    for STAGE in "$(stage_name "$PREV_ITER" challenger) $CHAL_STEPS" "$(stage_name "$PREV_ITER" solver) $SOLVER_STEPS"; do
        if ! is_exported $STAGE; then
            echo "ERROR: cannot start at iteration $START_ITER: no finished export at $(stage_export $STAGE)" >&2
            exit 1
        fi
    done
    PREV_CHALLENGER=$(stage_export "$(stage_name "$PREV_ITER" challenger)" "$CHAL_STEPS")
    PREV_SOLVER=$(stage_export "$(stage_name "$PREV_ITER" solver)" "$SOLVER_STEPS")
fi

# --- One wandb run per iteration -------------------------------------------
# Runs in the background on the CPU, so the next iteration does not wait for it.
merge_iteration() {  # iter challenger_exp solver_exp iter_dir
    timeout 600 python "$SCRIPT_DIR/reward/merge_iteration_wandb.py" \
        --iteration "$1" --project "$RZERO_WANDB_PROJECT" --name "rquest_iter${1}_$TAG" \
        --challenger_log "$4/logs/$2.log" --solver_log "$4/logs/$3.log" \
        --timing_file "$4/logs/timing.jsonl" --marker "$4/logs/.wandb_merged" \
        > "$4/logs/wandb_merge.log" 2>&1 \
        || echo "[run_rquest] WARN: wandb merge of iter $1 failed; see $4/logs/wandb_merge.log"
}
trap 'wait' EXIT

for ITER in $(seq "$START_ITER" "$NITER"); do
    ITER_DIR="$OUT_ROOT/rquest_iter${ITER}_${TAG}"
    mkdir -p "$ITER_DIR/logs"
    # Every stage appends its durations here, for the merged run below.
    export RZERO_TIMING_FILE="$ITER_DIR/logs/timing.jsonl"

    # --- (a) Train Challenger ---------------------------------------------
    # A stage whose export exists is skipped, so rerunning after a crash continues from
    # the first unfinished stage.
    CHAL_EXP=$(stage_name "$ITER" challenger)
    if is_exported "$CHAL_EXP" "$CHAL_STEPS"; then
        echo "[run_rquest] iter $ITER challenger already exported — skipping stage"
    else
        bash "$SCRIPT_DIR/challenger_train.sh" \
            "$PREV_SOLVER" "$PREV_CHALLENGER" "$CHAL_EXP" "$ITER_DIR/logs" "$CKPT_ROOT" \
            "$CHAL_STEPS" "$CHAL_BATCH" "$CHAL_MINI_BATCH"
    fi
    PREV_CHALLENGER=$(stage_export "$CHAL_EXP" "$CHAL_STEPS")

    # --- (b) Train Solver (gen -> filter -> train) ------------------------
    SOL_EXP=$(stage_name "$ITER" solver)
    if is_exported "$SOL_EXP" "$SOLVER_STEPS"; then
        echo "[run_rquest] iter $ITER solver already exported — skipping stage"
    else
        # A different replay sample each round.
        RQUEST_REPLAY_SEED=$ITER bash "$SCRIPT_DIR/solver_train.sh" \
            "$PREV_SOLVER" "$PREV_CHALLENGER" "$SOL_EXP" "$ITER_DIR" "$CKPT_ROOT" \
            "$NUM_Q" "$SOLVER_STEPS" "$SOLVER_BATCH" "$SOLVER_MINI_BATCH"
    fi
    PREV_SOLVER=$(stage_export "$SOL_EXP" "$SOLVER_STEPS")

    echo "[run_rquest] iter $ITER done. solver=$PREV_SOLVER"
    merge_iteration "$ITER" "$CHAL_EXP" "$SOL_EXP" "$ITER_DIR" &

    # --- (c) Evaluate on the benchmarks, if asked ---------------------------
    # Off by default: evaluate the checkpoints you want afterwards instead.
    if [[ "$TAG" == "full" && "${RZERO_SKIP_PER_ITER_EVAL:-1}" != "1" ]]; then
        bash "$SCRIPT_DIR/evaluate/run_solver_eval.sh" "$PREV_SOLVER" "$OUT_ROOT/eval_${TAG}/iter${ITER}" \
            || echo "[run_rquest] WARN: iter $ITER eval failed (training continues)"
    fi
done

echo "[run_rquest] all training iters done."
