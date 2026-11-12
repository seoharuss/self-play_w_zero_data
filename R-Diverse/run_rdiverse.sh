#!/bin/bash
# Orchestrate R-Diverse self-play iterations (RZERO_NITER, default 10).
#
# SMOKE=1 runs a tiny end-to-end check instead: 1 iteration, 1 challenger step on 32
# prompts, 400 questions, 1 solver step on 8 prompts. Each is overridable through
# RZERO_SMOKE_{NITER,CHAL_STEPS,CHAL_BATCH,NUM_Q,SOLVER_STEPS,SOLVER_BATCH,SOLVER_MINI_BATCH}.
#
# Usage: bash run_rdiverse.sh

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

# Without this hunk of patches/verl-core-rzero-fixes.patch a full rollout batch can
# never gather: catch it now rather than hours into the first reward step.
python - <<'CHECK'
import inspect
from verl.experimental.reward_loop import reward_loop
if "VERL_REWARD_WORKER_MAX_CONCURRENCY" not in inspect.getsource(reward_loop):
    raise SystemExit("verl is missing patches/verl-core-rzero-fixes.patch; re-run setup_env.sh")
CHECK

# SAM's two models are first loaded inside the first reward step, and runs are usually
# offline: find out now if one was never downloaded.
PYTHONPATH="$SCRIPT_DIR/reward" python -c "
from huggingface_hub import snapshot_download
import sam
for model in (sam.CODER, sam.EMBEDDER):
    snapshot_download(model)
"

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
echo "[run_rdiverse] BASE=$BASE_MODEL TAG=$TAG NITER=$NITER START_ITER=$START_ITER"

# A stage's export, the only thing it leaves behind (see export_hf in grpo_stage.sh).
stage_export() {  # exp_name steps
    echo "$CKPT_ROOT/$1/global_step_$2/actor/huggingface"
}
is_exported() {  # exp_name steps
    [[ -f "$(stage_export "$1" "$2")/.export_complete" ]]
}

# "rdiverse_": rerunning skips any stage whose export exists, so sharing a CKPT_ROOT with
# another baseline's run must not make its checkpoints look like this run's.
stage_name() {  # iter role
    echo "rdiverse_iter${1}_${2}_${TAG}"
}
# The memory bank is run state like the exports, so it lives beside them: one file per
# finished iteration (reward/memory_bank.py).
export RDIVERSE_MEMORY_DIR="$CKPT_ROOT/rdiverse_memory_$TAG"
require_memory() {  # iter
    if [[ ! -f "$RDIVERSE_MEMORY_DIR/iter$1.npz" ]]; then
        echo "ERROR: iteration $1 has no memory bank at $RDIVERSE_MEMORY_DIR; later iterations need it" >&2
        exit 1
    fi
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
    for I in $(seq 1 "$PREV_ITER"); do require_memory "$I"; done
    PREV_CHALLENGER=$(stage_export "$(stage_name "$PREV_ITER" challenger)" "$CHAL_STEPS")
    PREV_SOLVER=$(stage_export "$(stage_name "$PREV_ITER" solver)" "$SOLVER_STEPS")
fi

# --- One wandb run per iteration -------------------------------------------
# Runs in the background on the CPU, so the next iteration does not wait for it.
merge_iteration() {  # iter challenger_exp solver_exp iter_dir
    timeout 600 python "$SCRIPT_DIR/reward/merge_iteration_wandb.py" \
        --iteration "$1" --project "$RZERO_WANDB_PROJECT" --name "rdiverse_iter${1}_$TAG" \
        --challenger_log "$4/logs/$2.log" --solver_log "$4/logs/$3.log" \
        --timing_file "$4/logs/timing.jsonl" --marker "$4/logs/.wandb_merged" \
        > "$4/logs/wandb_merge.log" 2>&1 \
        || echo "[run_rdiverse] WARN: wandb merge of iter $1 failed; see $4/logs/wandb_merge.log"
}
trap 'wait' EXIT

for ITER in $(seq "$START_ITER" "$NITER"); do
    ITER_DIR="$OUT_ROOT/rdiverse_iter${ITER}_${TAG}"
    export RDIVERSE_ITER=$ITER
    mkdir -p "$ITER_DIR/logs"
    # Every stage appends its durations here, for the merged run below.
    export RZERO_TIMING_FILE="$ITER_DIR/logs/timing.jsonl"

    # --- (a) Train Challenger ---------------------------------------------
    # A stage whose export exists is skipped, so rerunning after a crash continues from
    # the first unfinished stage.
    CHAL_EXP=$(stage_name "$ITER" challenger)
    if is_exported "$CHAL_EXP" "$CHAL_STEPS"; then
        echo "[run_rdiverse] iter $ITER challenger already exported — skipping stage"
    else
        bash "$SCRIPT_DIR/challenger_train.sh" \
            "$PREV_SOLVER" "$PREV_CHALLENGER" "$CHAL_EXP" "$ITER_DIR/logs" "$CKPT_ROOT" \
            "$CHAL_STEPS" "$CHAL_BATCH" "$CHAL_MINI_BATCH"
    fi
    PREV_CHALLENGER=$(stage_export "$CHAL_EXP" "$CHAL_STEPS")

    # --- (b) Train Solver (gen -> filter -> train) ------------------------
    SOL_EXP=$(stage_name "$ITER" solver)
    if is_exported "$SOL_EXP" "$SOLVER_STEPS"; then
        echo "[run_rdiverse] iter $ITER solver already exported — skipping stage"
    else
        bash "$SCRIPT_DIR/solver_train.sh" \
            "$PREV_SOLVER" "$PREV_CHALLENGER" "$SOL_EXP" "$ITER_DIR" "$CKPT_ROOT" \
            "$NUM_Q" "$SOLVER_STEPS" "$SOLVER_BATCH" "$SOLVER_MINI_BATCH"
    fi
    PREV_SOLVER=$(stage_export "$SOL_EXP" "$SOLVER_STEPS")
    require_memory "$ITER"  # also when the stage was skipped

    echo "[run_rdiverse] iter $ITER done. solver=$PREV_SOLVER"
    merge_iteration "$ITER" "$CHAL_EXP" "$SOL_EXP" "$ITER_DIR" &

    # --- (c) Evaluate on the 7 benchmarks, if asked -------------------------
    # Off by default: evaluate the checkpoints you want afterwards instead.
    if [[ "$TAG" == "full" && "${RZERO_SKIP_PER_ITER_EVAL:-1}" != "1" ]]; then
        bash "$SCRIPT_DIR/evaluate/run_solver_eval.sh" "$PREV_SOLVER" "$OUT_ROOT/eval_${TAG}/iter${ITER}" \
            || echo "[run_rdiverse] WARN: iter $ITER eval failed (training continues)"
    fi
done

echo "[run_rdiverse] all training iters done."
