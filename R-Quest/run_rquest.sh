#!/bin/bash
# Orchestrate R-Quest self-play iterations (RZERO_NITER, default 10).
#
# env vars:
#   SMOKE=1   -> 1-step challenger, 400 total questions, 1-step solver, 1 iteration.
#                Each of those is overridable via RZERO_SMOKE_{CHAL_STEPS,CHAL_SAVE,
#                SOLVER_STEPS,SOLVER_SAVE,NUM_Q,NITER}.
#
# Usage: bash run_rquest.sh

set -euo pipefail
set -x

RZERO_VENV="${RZERO_VENV:?export RZERO_VENV=/path/to/venv built from requirements/requirements-train-vllm011.txt}"
source "$RZERO_VENV/bin/activate"

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
# Cache redirects away from a noexec /tmp, offline flags, vLLM backend pins.
source "$SCRIPT_DIR/env_prelude.sh"

# OUT_ROOT: run artifacts (generated questions, filtered data, logs, evals).
OUT_ROOT="${OUT_ROOT:?export OUT_ROOT=/path/to/output root for this run}"
CKPT_ROOT=${CKPT_ROOT:-"$SCRIPT_DIR/checkpoints"}
mkdir -p "$OUT_ROOT/logs" "$CKPT_ROOT"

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
    # Every smoke knob is overridable, e.g. RZERO_SMOKE_NITER=2 to exercise the
    # iteration hand-off rather than a single round.
    CHAL_STEPS=${RZERO_SMOKE_CHAL_STEPS:-1}
    CHAL_SAVE=${RZERO_SMOKE_CHAL_SAVE:-$CHAL_STEPS}
    SOLVER_STEPS=${RZERO_SMOKE_SOLVER_STEPS:-1}
    SOLVER_SAVE=${RZERO_SMOKE_SOLVER_SAVE:-$SOLVER_STEPS}
    NUM_Q=${RZERO_SMOKE_NUM_Q:-400}
    NITER=${RZERO_SMOKE_NITER:-1}
    TAG="smoke"
    export SMOKE=1   # propagate to solver_train.sh
    export RZERO_CHAL_BATCH=${RZERO_SMOKE_CHAL_BATCH:-32}
else
    CHAL_STEPS=5
    CHAL_SAVE=5
    SOLVER_STEPS=15
    SOLVER_SAVE=15
    NUM_Q=10000
    NITER=${RZERO_NITER:-10}
    TAG="full"
fi

# Per-iter eval: off by default, since the evaluation also needs the judge env.
SKIP_PER_ITER_EVAL=${RZERO_SKIP_PER_ITER_EVAL:-1}

echo "[run_rquest] BASE=$BASE_MODEL INITIAL_SOLVER=$INITIAL_SOLVER TAG=$TAG NITER=$NITER"

# "rquest_": rerunning skips any stage whose export exists, so sharing a CKPT_ROOT with
# an R-Zero run must not make its checkpoints look like this run's.
stage_name() { echo "rquest_iter${1}_${2}_${TAG}"; }

# Optional resume: when RZERO_START_ITER > 1, skip iter 1..(START-1) and bootstrap
# PREV_SOLVER / PREV_CHALLENGER from iter(START-1) checkpoints under CKPT_ROOT.
START_ITER=${RZERO_START_ITER:-1}
echo "[run_rquest] START_ITER=$START_ITER"

latest_hf_ckpt() {
    # <ckpt_root>/<exp>/global_step_X/actor/huggingface for the largest X.
    local exp_dir="$1"
    local latest
    latest=$(ls -1 "$exp_dir" 2>/dev/null | grep '^global_step_[0-9]\+$' | sort -t_ -k3 -n | tail -1 || true)
    if [[ -z "$latest" ]]; then
        echo "ERROR: no checkpoint in $exp_dir" >&2
        exit 1
    fi
    if [[ ! -f "$exp_dir/$latest/actor/huggingface/.export_complete" ]]; then
        echo "ERROR: unfinished export in $exp_dir/$latest; rerun that stage" >&2
        exit 1
    fi
    echo "$exp_dir/$latest/actor/huggingface"
}

if [[ "$START_ITER" -gt 1 ]]; then
    PREV_ITER=$((START_ITER - 1))
    PREV_SOLVER=$(latest_hf_ckpt "$CKPT_ROOT/$(stage_name "$PREV_ITER" solver)")
    PREV_CHALLENGER=$(latest_hf_ckpt "$CKPT_ROOT/$(stage_name "$PREV_ITER" challenger)")
    echo "[run_rquest] resume: PREV_SOLVER=$PREV_SOLVER"
    echo "[run_rquest] resume: PREV_CHALLENGER=$PREV_CHALLENGER"
else
    PREV_SOLVER="$INITIAL_SOLVER"
    PREV_CHALLENGER="$BASE_MODEL"
fi

# --- One wandb run per iteration -------------------------------------------
# Runs in the background on the CPU, so the next iteration does not wait for it.
merge_iteration() {  # iter challenger_exp solver_exp iter_dir
    timeout 600 python "$SCRIPT_DIR/reward/merge_iteration_wandb.py" \
        --iteration "$1" --project "R-Quest" --name "rquest_iter${1}_$TAG" \
        --challenger_log "$4/logs/$2.log" --solver_log "$4/logs/$3.log" \
        --timing_file "$4/logs/timing.jsonl" --marker "$4/logs/.wandb_merged" \
        > "$4/logs/wandb_merge.log" 2>&1 \
        || echo "[run_rquest] WARN: wandb merge of iter $1 failed; see $4/logs/wandb_merge.log"
}
MERGE_PIDS=()
wait_for_merges() {
    if (( ${#MERGE_PIDS[@]} )); then
        wait "${MERGE_PIDS[@]}" 2>/dev/null || true
    fi
}
trap wait_for_merges EXIT

for ITER in $(seq "$START_ITER" $NITER); do
    ITER_DIR="$OUT_ROOT/rquest_iter${ITER}_${TAG}"
    mkdir -p "$ITER_DIR/logs"
    # Every stage appends its durations here, for the merged run below.
    export RZERO_TIMING_FILE="$ITER_DIR/logs/timing.jsonl"

    # --- (a) Train Challenger ---------------------------------------------
    # Stages whose HF export already exists are skipped, so rerunning after a
    # crash continues from the first unfinished stage.
    CHAL_EXP=$(stage_name "$ITER" challenger)
    if compgen -G "$CKPT_ROOT/$CHAL_EXP/global_step_*/actor/huggingface/.export_complete" >/dev/null; then
        echo "[run_rquest] iter $ITER challenger already exported — skipping stage"
    else
        bash "$SCRIPT_DIR/challenger_train.sh" \
            "$PREV_SOLVER" \
            "$PREV_CHALLENGER" \
            "$CHAL_EXP" \
            "$ITER_DIR/logs" \
            "$CKPT_ROOT" \
            "$CHAL_STEPS" "$CHAL_SAVE"
    fi

    NEW_CHALLENGER=$(latest_hf_ckpt "$CKPT_ROOT/$CHAL_EXP")

    # --- (b) Train Solver (gen -> filter -> train) ------------------------
    SOL_EXP=$(stage_name "$ITER" solver)
    if compgen -G "$CKPT_ROOT/$SOL_EXP/global_step_*/actor/huggingface/.export_complete" >/dev/null; then
        echo "[run_rquest] iter $ITER solver already exported — skipping stage"
    else
        # A different replay sample each round.
        RQUEST_REPLAY_SEED=$ITER bash "$SCRIPT_DIR/solver_train.sh" \
            "$PREV_SOLVER" \
            "$NEW_CHALLENGER" \
            "$SOL_EXP" \
            "$ITER_DIR" \
            "$CKPT_ROOT" \
            "$NUM_Q" "$SOLVER_STEPS" "$SOLVER_SAVE"
    fi

    NEW_SOLVER=$(latest_hf_ckpt "$CKPT_ROOT/$SOL_EXP")
    PREV_SOLVER="$NEW_SOLVER"
    PREV_CHALLENGER="$NEW_CHALLENGER"

    echo "[run_rquest] iter $ITER done. solver=$NEW_SOLVER"
    merge_iteration "$ITER" "$CHAL_EXP" "$SOL_EXP" "$ITER_DIR" &
    MERGE_PIDS+=($!)

    # --- (c) Per-iter 7-benchmark eval (CoSineVerifier + LLM recheck, local judge) ---
    # OFF by default: evaluate the checkpoints you want afterwards instead.
    # See SKIP_PER_ITER_EVAL above.
    if [[ "${SMOKE:-0}" != "1" && "$SKIP_PER_ITER_EVAL" != "1" ]]; then
        EVAL_ROOT="$OUT_ROOT/eval_${TAG}"
        mkdir -p "$EVAL_ROOT"
        echo "[run_rquest] iter $ITER eval starting"
        bash "$SCRIPT_DIR/evaluate/run_solver_eval.sh" "$NEW_SOLVER" "$EVAL_ROOT/iter${ITER}" \
            || echo "[run_rquest] WARN: iter $ITER eval failed (training continues)"
        echo "[run_rquest] iter $ITER eval done"
    fi
done

echo "[run_rquest] all training iters done."
