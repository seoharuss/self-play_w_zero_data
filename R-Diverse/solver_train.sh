#!/bin/bash
# Solver iteration:
#   1) generate N questions with the (just-trained) challenger (4 GPU parallel)
#   2) for each question, generate m=10 solver answers, majority-vote, filter
#   3) write this iteration's memory bank: SAM codes and embeddings of the questions in the band
#   4) build verl parquet, 30% of it replay rows from the earlier iterations' memory bank
#   5) GRPO train solver on it (4 GPU FSDP)
#
# Usage: bash solver_train.sh <solver_init_model> <challenger_model> <exp_name> <iter_root> <ckpt_root> <num_questions> <steps> <batch> <mini_batch>

set -euo pipefail
set -x

RZERO_VENV="${RZERO_VENV:?export RZERO_VENV=/path/to/venv built from requirements/requirements-train-vllm011.txt}"
source "$RZERO_VENV/bin/activate"

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
source "$SCRIPT_DIR/env_prelude.sh"
source "$SCRIPT_DIR/grpo_stage.sh"

SOLVER_INIT=${1:?"solver_init_model required"}
CHALLENGER_MODEL=${2:?"challenger_model required"}
EXP_NAME=${3:?"exp_name required"}
ITER_ROOT=${4:?"iter_root required (output dir for this iter)"}
CKPT_DIR=${5:?"ckpt_root required"}/$EXP_NAME
NUM_Q_TOTAL=${6:?"num_questions required"}
STEPS=${7:?"steps required"}
TRAIN_BATCH=${8:?"batch required"}
PPO_MINI_BATCH=${9:?"mini_batch required"}
ROLLOUT_N=5
MIN_SCORE=0.25
MAX_SCORE=0.75
: "${RDIVERSE_ITER:?set by run_rdiverse.sh}" "${RDIVERSE_MEMORY_DIR:?set by run_rdiverse.sh}"

LOG_DIR="$ITER_ROOT/logs"
GEN_DIR="$ITER_ROOT/generated"
FILT_DIR="$ITER_ROOT/filtered"
TRAIN_PARQUET="$ITER_ROOT/parquet/${EXP_NAME}.parquet"
mkdir -p "$LOG_DIR" "$GEN_DIR" "$FILT_DIR"

# Redundant with challenger_train.sh's EXIT trap, but needed when this script is
# launched standalone or that trap was bypassed: no stale ray cluster / verl
# trainer / vLLM worker may be alive when we ray.init() below.
bash "$SCRIPT_DIR/cleanup_between_phases.sh" "solver-entry" || true
# Also on exit, so the *next* iteration's challenger starts clean.
trap 'bash "$SCRIPT_DIR/cleanup_between_phases.sh" "post-solver" || true' EXIT

# --- 1. Generate questions, one process per GPU in RZERO_GEN_GPUS -------------
export RZERO_TIMING_STAGE=filter
timing_record start 0
FILTER_T0=$SECONDS
PER_GPU=$((NUM_Q_TOTAL / $(echo $RZERO_GEN_GPUS | wc -w)))
bash "$SCRIPT_DIR/question_gen/run_parallel.sh" \
    "$CHALLENGER_MODEL" "$EXP_NAME" "$GEN_DIR" "$PER_GPU" \
    2>&1 | tee "$LOG_DIR/gen.log"
timing_record pool_generate $((SECONDS - FILTER_T0))

# --- 2. Filter: m=10 answers of the current solver, then majority vote ---------
bash "$SCRIPT_DIR/question_filter/run_parallel.sh" \
    "$SOLVER_INIT" "$EXP_NAME" "$GEN_DIR" "$FILT_DIR" 10 \
    2>&1 | tee "$LOG_DIR/filter.log"

# --- 3. Memory bank: one SAM worker per GPU, on the GPUs the filter just released ----
MEMORY_T0=$SECONDS
python "$SCRIPT_DIR/reward/memory_bank.py" \
    --in_dir "$FILT_DIR" \
    --save_name "$EXP_NAME" \
    --min_score $MIN_SCORE --max_score $MAX_SCORE \
    --iteration "$RDIVERSE_ITER" \
    --memory_dir "$RDIVERSE_MEMORY_DIR" \
    --gpus "$RZERO_GEN_GPUS" \
    --log_dir "$LOG_DIR" \
    2>&1 | tee "$LOG_DIR/memory.log"
timing_record memory_update $((SECONDS - MEMORY_T0))

# --- 4. Build the training parquet ---------------------------------------------
BUILD_T0=$SECONDS
python "$SCRIPT_DIR/question_filter/upload_to_parquet.py" \
    --in_dir "$FILT_DIR" \
    --save_name "$EXP_NAME" \
    --out_path "$TRAIN_PARQUET" \
    --min_score $MIN_SCORE --max_score $MAX_SCORE \
    --memory_dir "$RDIVERSE_MEMORY_DIR" \
    --iteration "$RDIVERSE_ITER" \
    --min_rows "$TRAIN_BATCH" \
    2>&1 | tee "$LOG_DIR/upload.log"
timing_record build_dataset $((SECONDS - BUILD_T0))
timing_record total $((SECONDS - FILTER_T0))

# The run stops unless the filter leaves a whole batch: shrinking the batch instead would
# change a hyperparameter the baselines are compared on, without anyone noticing. Above
# that the dataset is reused as often as the steps require; rollouts are sampled afresh.
ROW_COUNT=$(python -c "import pandas as pd; print(len(pd.read_parquet('$TRAIN_PARQUET')))")
if [[ "$ROW_COUNT" -lt "$TRAIN_BATCH" ]]; then
    echo "[solver_train.sh] ERROR: $ROW_COUNT rows survive the filter, fewer than one batch of $TRAIN_BATCH" >&2
    exit 1
fi
echo "[solver_train.sh] $ROW_COUNT rows, batch $TRAIN_BATCH x $STEPS steps: each row seen about $(awk "BEGIN { printf \"%.1f\", $TRAIN_BATCH * $STEPS / $ROW_COUNT }") times"

# --- 5. GRPO train the solver ---------------------------------------------------
export RZERO_TIMING_STAGE=solver
timing_record start 0
SOLVER_T0=$SECONDS
# The gen + filter vLLM workers leave their torch.distributed TCPStores holding
# the rendezvous port, breaking the trainer's process_group init.
bash "$SCRIPT_DIR/cleanup_between_phases.sh" "pre-solver-trainer" || true

# A small verifier stays loaded on one training GPU. It never competes with the
# rollout engines for compute: the reward manager holds the batch until the last
# rollout has finished, and the actor update starts only after the reward returns.
# It starts before the rollout engines, which measure GPU memory at startup.
VERIFIER_T0=$SECONDS
RZERO_VERIFIER_MEM_UTIL=0.12 bash "$SCRIPT_DIR/verifier_service/start.sh" "$RZERO_SOLVER_VERIFIER_GPUS" "$LOG_DIR"
timing_record verifier_load $((SECONDS - VERIFIER_T0))
export RZERO_VERIFIER_URLS=$(verifier_urls "$RZERO_SOLVER_VERIFIER_GPUS")
# Each step's responses are verified in one pass, once the last rollout has arrived.
export RZERO_CHUNK_EXPECT=$((TRAIN_BATCH * ROLLOUT_N))
export VERL_REWARD_WORKER_MAX_CONCURRENCY=$((RZERO_CHUNK_EXPECT + 64))

# In-training validation is off: the evaluation is evaluate/run_solver_eval.sh. verl still
# wants a val file that loads, so it gets the training data, not a benchmark.
grpo_train "$RZERO_SOLVER_TRAIN_GPUS" "$LOG_DIR" "$EXP_NAME" "$CKPT_DIR" "$STEPS" \
    reward.custom_reward_function.path="$SCRIPT_DIR/reward/solver_reward.py" \
    data.shuffle=True \
    data.train_files="$TRAIN_PARQUET" \
    data.val_files="[$TRAIN_PARQUET]" \
    data.train_batch_size=$TRAIN_BATCH \
    data.max_prompt_length=4096 \
    actor_rollout_ref.model.path="$SOLVER_INIT" \
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384 \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    trainer.rollout_data_dir="$LOG_DIR/rollouts_solver"

export_hf "$CKPT_DIR" "$STEPS"
timing_record total $((SECONDS - SOLVER_T0))
