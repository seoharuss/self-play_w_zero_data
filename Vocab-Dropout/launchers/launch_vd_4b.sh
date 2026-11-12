#!/bin/bash
# Vocabulary Dropout on Qwen3-4B-Base, on 4 GPUs (layout in env_prelude.sh). The retention
# probability is the one the paper reports as best at 4B (Table 1; the official README).
BASE_MODEL=Qwen/Qwen3-4B-Base
RUN_TAG=4b
VD_ALPHA=${VD_ALPHA:-0.85}
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
