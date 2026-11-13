#!/bin/bash
# Orchestrate Vocabulary Dropout self-play iterations (RZERO_NITER, default 10): R-Zero's
# loop with the challenger's sampling masked in training and in question generation.
#
# SMOKE=1 runs a tiny end-to-end check instead: 1 iteration, 1 challenger step on 32
# prompts, 400 questions, 1 solver step on 8 prompts. Each is overridable through
# RZERO_SMOKE_{NITER,CHAL_STEPS,CHAL_BATCH,NUM_Q,SOLVER_STEPS,SOLVER_BATCH,SOLVER_MINI_BATCH}.
#
# Usage: VD_ALPHA=<retention probability> bash run_vocab_dropout.sh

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

BASE_MODEL=${BASE_MODEL:-"Qwen/Qwen3-4B-Base"}
# The mask: each token is kept with probability VD_ALPHA (1.0 is R-Zero), from the seed VD_SEED.
export VD_ALPHA="${VD_ALPHA:?export VD_ALPHA=retention probability (the paper: 0.85 for 4B, 0.75 for 8B)}"
# Checked here, before a stage's cleanup trap exists. A value above 1, such as 85, would run
# R-Zero under this baseline's name.
if [[ ! "$VD_ALPHA" =~ ^(0?\.[0-9]+|1(\.0*)?)$ || "$VD_ALPHA" =~ ^0?\.0*$ || ! "$VD_SEED" =~ ^[0-9]+$ ]]; then
    echo "ERROR: VD_ALPHA=$VD_ALPHA must be in (0, 1] and VD_SEED=$VD_SEED a non-negative integer" >&2
    exit 1
fi
# A rollout's mask is named in its dataset row, one mask per step, which holds only while the
# trainer takes the rows in order, a batch at a step, and hands them to this recipe's agent loop.
if [[ "${RZERO_EXTRA_HYDRA:-}" =~ data\.|rollout\.agent\. ]]; then
    echo "ERROR: RZERO_EXTRA_HYDRA must not set data.* or rollout.agent.* keys" >&2
    exit 1
fi
# A rerun skips every stage whose export exists, so exports made with another mask or model
# must not pass as this run's.
SETTINGS="base=$BASE_MODEL alpha=$VD_ALPHA seed=$VD_SEED"
if [[ -f "$CKPT_ROOT/vd_settings" && "$(cat "$CKPT_ROOT/vd_settings")" != "$SETTINGS" ]]; then
    echo "ERROR: $CKPT_ROOT holds a run with [$(cat "$CKPT_ROOT/vd_settings")], this one is [$SETTINGS]: use a new CKPT_ROOT" >&2
    exit 1
fi
echo "$SETTINGS" > "$CKPT_ROOT/vd_settings"

# Without this hunk of patches/verl-core-rzero-fixes.patch a full rollout batch can
# never gather: catch it now rather than hours into the first reward step.
python - <<'CHECK'
import inspect
from verl.experimental.reward_loop import reward_loop
if "VERL_REWARD_WORKER_MAX_CONCURRENCY" not in inspect.getsource(reward_loop):
    raise SystemExit("verl is missing patches/verl-core-rzero-fixes.patch; re-run setup_env.sh")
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
    NUM_Q=8000
    SOLVER_STEPS=15
    SOLVER_BATCH=128
    SOLVER_MINI_BATCH=32
fi
CHAL_MINI_BATCH=32

# RZERO_START_ITER > 1 skips the earlier iterations and starts from their exports.
START_ITER=${RZERO_START_ITER:-1}
echo "[run_vd] BASE=$BASE_MODEL TAG=$TAG NITER=$NITER START_ITER=$START_ITER VD_ALPHA=$VD_ALPHA VD_SEED=$VD_SEED"

# A stage's export, the only thing it leaves behind (see export_hf in grpo_stage.sh).
stage_export() {  # exp_name steps
    echo "$CKPT_ROOT/$1/global_step_$2/actor/huggingface"
}
is_exported() {  # exp_name steps
    [[ -f "$(stage_export "$1" "$2")/.export_complete" ]]
}

# "vd_": rerunning skips any stage whose export exists, so sharing a CKPT_ROOT with
# another baseline's run must not make its checkpoints look like this run's.
stage_name() {  # iter role
    echo "vd_iter${1}_${2}_${TAG}"
}

PREV_SOLVER="$BASE_MODEL"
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
        --iteration "$1" --project "$RZERO_WANDB_PROJECT" --name "vd_iter${1}_$TAG" \
        --challenger_log "$4/logs/$2.log" --solver_log "$4/logs/$3.log" \
        --timing_file "$4/logs/timing.jsonl" --marker "$4/logs/.wandb_merged" \
        > "$4/logs/wandb_merge.log" 2>&1 \
        || echo "[run_vd] WARN: wandb merge of iter $1 failed; see $4/logs/wandb_merge.log"
}
trap 'wait' EXIT

for ITER in $(seq "$START_ITER" "$NITER"); do
    ITER_DIR="$OUT_ROOT/vd_iter${ITER}_${TAG}"
    export VD_ITER=$ITER  # part of every mask's seed
    mkdir -p "$ITER_DIR/logs"
    # Every stage appends its durations here, for the merged run below.
    export RZERO_TIMING_FILE="$ITER_DIR/logs/timing.jsonl"

    # --- (a) Train Challenger ---------------------------------------------
    # A stage whose export exists is skipped, so rerunning after a crash continues from
    # the first unfinished stage.
    CHAL_EXP=$(stage_name "$ITER" challenger)
    if is_exported "$CHAL_EXP" "$CHAL_STEPS"; then
        echo "[run_vd] iter $ITER challenger already exported — skipping stage"
    else
        bash "$SCRIPT_DIR/challenger_train.sh" \
            "$PREV_SOLVER" "$PREV_CHALLENGER" "$CHAL_EXP" "$ITER_DIR/logs" "$CKPT_ROOT" \
            "$CHAL_STEPS" "$CHAL_BATCH" "$CHAL_MINI_BATCH"
    fi
    PREV_CHALLENGER=$(stage_export "$CHAL_EXP" "$CHAL_STEPS")

    # --- (b) Train Solver (gen -> filter -> train) ------------------------
    SOL_EXP=$(stage_name "$ITER" solver)
    if is_exported "$SOL_EXP" "$SOLVER_STEPS"; then
        echo "[run_vd] iter $ITER solver already exported — skipping stage"
    else
        bash "$SCRIPT_DIR/solver_train.sh" \
            "$PREV_SOLVER" "$PREV_CHALLENGER" "$SOL_EXP" "$ITER_DIR" "$CKPT_ROOT" \
            "$NUM_Q" "$SOLVER_STEPS" "$SOLVER_BATCH" "$SOLVER_MINI_BATCH"
    fi
    PREV_SOLVER=$(stage_export "$SOL_EXP" "$SOLVER_STEPS")

    echo "[run_vd] iter $ITER done. solver=$PREV_SOLVER"
    merge_iteration "$ITER" "$CHAL_EXP" "$SOL_EXP" "$ITER_DIR" &

    # --- (c) Evaluate on the benchmarks, if asked ---------------------------
    # Off by default: evaluate the checkpoints you want afterwards instead.
    if [[ "$TAG" == "full" && "${RZERO_SKIP_PER_ITER_EVAL:-1}" != "1" ]]; then
        bash "$SCRIPT_DIR/evaluate/run_solver_eval.sh" "$PREV_SOLVER" "$OUT_ROOT/eval_${TAG}/iter${ITER}" \
            || echo "[run_vd] WARN: iter $ITER eval failed (training continues)"
    fi
done

echo "[run_vd] all training iters done."
