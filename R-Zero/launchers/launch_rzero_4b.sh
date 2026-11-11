#!/bin/bash
# R-Zero baseline on Qwen3-4B-Base, on 4 GPUs (layout in env_prelude.sh).
BASE_MODEL=Qwen/Qwen3-4B-Base
RUN_TAG=4b
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
