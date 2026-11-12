#!/bin/bash
# Train the challenger with verl GRPO, its rollouts under the vocabulary-dropout mask.
#   RZERO_CHAL_TRAIN_GPUS (0,1): FSDP trainer and rollout (n=4, per R-Zero questioner_train_penalty.sh).
#   RZERO_REWARD_GPUS (2 3):     per step, reward/challenger_reward.py loads the *current* solver to
#                                answer each problem, unloads it, then loads CoSineVerifier to cluster
#                                the answers into p_hat, and unloads that too.
#
# The mask comes from VD_ALPHA and VD_ITER (run_vocab_dropout.sh) and VD_SEED (env_prelude.sh).
#
# Usage: bash challenger_train.sh <solver_model> <challenger_init_model> <exp_name> <log_dir> <ckpt_root> <steps> <batch> <mini_batch>

set -euo pipefail
set -x

RZERO_VENV="${RZERO_VENV:?export RZERO_VENV=/path/to/venv built from requirements/requirements-train-vllm011.txt}"
source "$RZERO_VENV/bin/activate"

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
source "$SCRIPT_DIR/env_prelude.sh"
source "$SCRIPT_DIR/grpo_stage.sh"
export RZERO_TIMING_STAGE=challenger
timing_record start 0

SOLVER_MODEL=${1:?"solver_model required"}
INIT_MODEL=${2:?"challenger_init_model required"}
EXP_NAME=${3:?"exp_name required"}
LOG_DIR=${4:?"log_dir required"}
CKPT_DIR=${5:?"ckpt_root required"}/$EXP_NAME
STEPS=${6:?"steps required"}
TRAIN_BATCH=${7:?"batch required"}
PPO_MINI_BATCH=${8:?"mini_batch required"}
ROLLOUT_N=4

# Read by reward/challenger_reward.py, which runs inside the trainer.
export RZERO_SOLVER_MODEL="$SOLVER_MODEL" RZERO_LOG_DIR="$LOG_DIR" RZERO_TEMP_DIR="$LOG_DIR/_reward_tmp"
mkdir -p "$RZERO_TEMP_DIR"
# The penalty and rewards are computed over one step's rollouts as a single batch.
export RZERO_CHUNK_EXPECT=$((TRAIN_BATCH * ROLLOUT_N))
export VERL_REWARD_WORKER_MAX_CONCURRENCY=$((RZERO_CHUNK_EXPECT + 64))

cleanup() {
    bash "$SCRIPT_DIR/vllm_service/stop.sh" "$LOG_DIR" || true
    # Required so solver_train.sh can ray.init() a fresh cluster: stale ray head
    # daemons hold the TCPStore ports the next phase needs.
    bash "$SCRIPT_DIR/cleanup_between_phases.sh" "post-challenger" || true
}
trap cleanup EXIT

# Every row is the same prompt; one more batch than the steps need. A row names its step's
# mask (data/build_dummy.py): run_vocab_dropout.sh keeps RZERO_EXTRA_HYDRA from breaking that.
PROMPTS_PARQUET="$LOG_DIR/challenger_prompts.parquet"
python "$SCRIPT_DIR/data/build_dummy.py" --out_path "$PROMPTS_PARQUET" --n $((TRAIN_BATCH * (STEPS + 1))) \
    --alpha "${VD_ALPHA:?}" --seed "${VD_SEED:?}" --iteration "${VD_ITER:?}" --rows_per_mask "$TRAIN_BATCH"
# The rollout workers import the agent loop by module name.
export PYTHONPATH="$SCRIPT_DIR/rollout${PYTHONPATH:+:$PYTHONPATH}"

grpo_train "$RZERO_CHAL_TRAIN_GPUS" "$LOG_DIR" "$EXP_NAME" "$CKPT_DIR" "$STEPS" \
    reward.custom_reward_function.path="$SCRIPT_DIR/reward/challenger_reward.py" \
    data.shuffle=False \
    data.train_files="$PROMPTS_PARQUET" \
    data.val_files="[$PROMPTS_PARQUET]" \
    data.train_batch_size=$TRAIN_BATCH \
    data.max_prompt_length=2048 \
    actor_rollout_ref.model.path="$INIT_MODEL" \
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=10240 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=10240 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=10240 \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.rollout.agent.default_agent_loop=vocab_dropout_agent \
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$SCRIPT_DIR/rollout/agent_loops.yaml" \
    trainer.rollout_data_dir="$LOG_DIR/rollouts_challenger"

export_hf "$CKPT_DIR" "$STEPS"
timing_record total "$SECONDS"
