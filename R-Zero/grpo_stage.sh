#!/bin/bash
# What a challenger stage and a solver stage share: the verl GRPO trainer call and the HF
# export. Sourced by challenger_train.sh and solver_train.sh after env_prelude.sh; expects
# SCRIPT_DIR to be this directory.

# wandb needs a key unless it runs offline or disabled. Trace is off across the check so
# that the key is never echoed.
{ set +x; } 2>/dev/null
if [[ "${WANDB_MODE:-}" != "disabled" && "${WANDB_MODE:-}" != "offline" ]]; then
    : "${WANDB_API_KEY:?WANDB_API_KEY must be exported by the caller (or set WANDB_MODE=offline)}"
fi
set -x
export HYDRA_FULL_ERROR=1

# Usage: grpo_train <gpus> <log_dir> <exp_name> <ckpt_dir> <steps> <the stage's own Hydra overrides...>
# The settings below are the same for both stages. RZERO_EXTRA_HYDRA appends overrides,
# one per line; a later duplicate key wins.
grpo_train() {
    local gpus=$1 log_dir=$2 exp_name=$3 ckpt_dir=$4 steps=$5 t0=$SECONDS
    shift 5
    # The export is found at global_step_<steps>: the step count comes from the run script.
    if [[ "${RZERO_EXTRA_HYDRA:-}" == *trainer.total_training_steps* || "${RZERO_EXTRA_HYDRA:-}" == *trainer.save_freq* ]]; then
        echo "ERROR: RZERO_EXTRA_HYDRA must not set trainer.total_training_steps or trainer.save_freq" >&2
        return 1
    fi
    mkdir -p "$ckpt_dir"
    PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 CUDA_VISIBLE_DEVICES=$gpus python3 -u -m verl.trainer.main_ppo \
        algorithm.adv_estimator=grpo \
        algorithm.norm_adv_by_std_in_grpo=True \
        algorithm.use_kl_in_reward=False \
        reward.reward_manager.source=importlib \
        reward.reward_manager.name=RZeroBatchManager \
        reward.reward_manager.module.path="file://$SCRIPT_DIR/reward/rzero_batch_manager.py" \
        reward.num_workers=1 \
        reward.custom_reward_function.name=compute_score \
        data.max_response_length=4096 \
        data.filter_overlong_prompts=True \
        actor_rollout_ref.model.use_fused_kernels=False \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.model.enable_activation_offload=False \
        actor_rollout_ref.actor.strategy="fsdp2" \
        actor_rollout_ref.actor.ulysses_sequence_parallel_size=2 \
        actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
        actor_rollout_ref.actor.fsdp_config.param_offload=${RZERO_ACTOR_PARAM_OFFLOAD:-False} \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=${RZERO_ACTOR_OPT_OFFLOAD:-False} \
        actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.actor.optim.weight_decay=0.0 \
        actor_rollout_ref.actor.optim.lr_scheduler_type=constant \
        actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
        actor_rollout_ref.actor.use_dynamic_bsz=True \
        actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
        actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.01 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl+ \
        actor_rollout_ref.actor.clip_ratio_low=0.20 \
        actor_rollout_ref.actor.clip_ratio_high=0.28 \
        actor_rollout_ref.actor.entropy_coeff=0.0 \
        actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2560 \
        actor_rollout_ref.rollout.enforce_eager=False \
        actor_rollout_ref.rollout.free_cache_engine=${RZERO_FREE_CACHE:-False} \
        actor_rollout_ref.rollout.gpu_memory_utilization=${RZERO_ROLLOUT_MEM_UTIL:-0.55} \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.temperature=1.0 \
        actor_rollout_ref.rollout.top_p=0.99 \
        trainer.balance_batch=False \
        trainer.val_before_train=False \
        trainer.test_freq=-1 \
        trainer.n_gpus_per_node=$(echo "$gpus" | tr ',' '\n' | grep -c .) \
        trainer.nnodes=1 \
        trainer.logger=['console','wandb'] \
        trainer.project_name="$RZERO_WANDB_PROJECT" \
        trainer.experiment_name="$exp_name" \
        trainer.default_local_dir="$ckpt_dir" \
        trainer.default_hdfs_dir=null \
        trainer.resume_mode=disable \
        trainer.total_training_steps=$steps \
        trainer.save_freq=$steps \
        "$@" \
        ${RZERO_EXTRA_HYDRA:-} \
        2> >(tee "$log_dir/trainer.stderr" >&2) \
        | tee "$log_dir/${exp_name}.log"
    timing_record trainer $((SECONDS - t0))
}

# Usage: export_hf <ckpt_dir> <steps>
# Merges the stage's final FSDP checkpoint, global_step_<steps>, into the HF model that
# the next stages load, at <ckpt_dir>/global_step_<steps>/actor/huggingface.
export_hf() {
    local actor="$1/global_step_$2/actor" t0=$SECONDS
    if [[ ! -d "$actor" ]]; then
        echo "ERROR: the trainer left no checkpoint at $actor" >&2
        return 1
    fi
    python -m verl.model_merger merge --backend fsdp --local_dir "$actor" --target_dir "$actor/huggingface"
    # The run script takes a stage as finished only once this exists: a crash mid-merge
    # leaves some shards behind, which must not pass as an export.
    touch "$actor/huggingface/.export_complete"
    # Only the export is used from here on, and a rerun restarts an unfinished stage from its
    # beginning. The model and optimizer shards take about 45 GB per stage.
    find "$1/global_step_$2" -mindepth 1 -maxdepth 1 ! -name actor -exec rm -rf {} +
    find "$actor" -mindepth 1 -maxdepth 1 ! -name huggingface -exec rm -rf {} +
    echo "HF weights written to $actor/huggingface"
    timing_record export $((SECONDS - t0))
}
