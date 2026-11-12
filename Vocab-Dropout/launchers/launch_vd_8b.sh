#!/bin/bash
# Vocabulary Dropout on Qwen3-8B-Base, on 4 GPUs (layout in env_prelude.sh), at the paper's
# retention probability for 8B. Download the model first:
# BASE_MODEL=Qwen/Qwen3-8B-Base bash setup_env.sh <install_root>.
BASE_MODEL=Qwen/Qwen3-8B-Base
RUN_TAG=8b
VD_ALPHA=${VD_ALPHA:-0.75}

# 8B memory fit. The trainer does not fit with the 4B settings: the challenger is killed
# at the first optimizer step, with an empty log and no traceback.
export RZERO_ACTOR_OPT_OFFLOAD=${RZERO_ACTOR_OPT_OFFLOAD:-True}      # Adam states -> CPU (biggest saving)
export RZERO_ACTOR_PARAM_OFFLOAD=${RZERO_ACTOR_PARAM_OFFLOAD:-True}
export RZERO_FREE_CACHE=${RZERO_FREE_CACHE:-True}                    # free vLLM's KV cache during the actor update
export RZERO_ROLLOUT_MEM_UTIL=${RZERO_ROLLOUT_MEM_UTIL:-0.45}
# Leave PYTORCH_CUDA_ALLOC_CONF unset: expandable_segments breaks the colocated rollout.

source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
