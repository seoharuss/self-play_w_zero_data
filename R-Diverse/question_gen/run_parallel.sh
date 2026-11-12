#!/bin/bash
# Run question_generate.py on every GPU in RZERO_GEN_GPUS in parallel.
#
# Usage: bash run_parallel.sh <challenger_model> <save_name> <out_dir> <per_gpu_samples>

set -euo pipefail

RZERO_VENV="${RZERO_VENV:?export RZERO_VENV=/path/to/venv built from requirements/requirements-train-vllm011.txt}"
source "$RZERO_VENV/bin/activate"

MODEL=${1:?"challenger_model required"}
SAVE_NAME=${2:?"save_name required"}
OUT_DIR=${3:?"out_dir required"}
PER_GPU=${4:?"per_gpu_samples required"}

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
source "$SCRIPT_DIR/../env_prelude.sh"
LOG_DIR="$OUT_DIR/_logs"
mkdir -p "$LOG_DIR"

GPUS=($RZERO_GEN_GPUS)
PIDS=()
for i in "${!GPUS[@]}"; do
    GPU=${GPUS[$i]}
    CUDA_VISIBLE_DEVICES=$GPU python "$SCRIPT_DIR/question_generate.py" \
        --model "$MODEL" \
        --num_samples "$PER_GPU" \
        --seed "$i" \
        --save_name "$SAVE_NAME" \
        --out_dir "$OUT_DIR" \
        > "$LOG_DIR/gen_gpu${GPU}.log" 2>&1 &
    PIDS[$i]=$!
    sleep 3  # stagger the engines' start-up
done

echo "[run_parallel.sh] generation pids: ${PIDS[*]}"
if ! wait_all "${PIDS[@]}"; then
    echo "[run_parallel.sh] generation failed; see $LOG_DIR" >&2
    exit 1
fi
