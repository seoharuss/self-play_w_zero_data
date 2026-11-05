#!/bin/bash
# Block until the given GPUs have released their memory. The swap stages unload one
# model and immediately load another, and vLLM refuses to start if the memory it
# wants is still held by the exiting process.
#
# Usage: bash wait_gpu_free.sh "<gpu indices>" [timeout_secs]
set -u
GPUS=(${1:?"gpu indices required"})
TIMEOUT=${2:-120}
LIMIT_MIB=${RZERO_GPU_FREE_LIMIT_MIB:-2048}
for ((t = 0; t <= TIMEOUT; t += 2)); do
    busy=""
    for G in "${GPUS[@]}"; do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$G")
        [[ "$used" -gt "$LIMIT_MIB" ]] && busy+=" GPU$G=${used}MiB"
    done
    [[ -z "$busy" ]] && exit 0
    sleep 2
done
echo "[wait_gpu_free] FATAL: still in use after ${TIMEOUT}s:$busy" >&2
exit 1
