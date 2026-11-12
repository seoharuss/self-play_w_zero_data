#!/bin/bash
# Run question_generate.py on every GPU in RZERO_GEN_GPUS in parallel, under the
# vocabulary-dropout mask of VD_ALPHA, VD_ITER (run_vocab_dropout.sh) and VD_SEED (env_prelude.sh).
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
    # vLLM writes each request's mask on the CPU. With torch's default of one thread per core,
    # the engines of all GPUs contend there: 1,024 masked responses took 177 s, and 148 s with 8.
    CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} python "$SCRIPT_DIR/question_generate.py" \
        --model "$MODEL" \
        --num_samples "$PER_GPU" \
        --seed "$i" \
        --save_name "$SAVE_NAME" \
        --out_dir "$OUT_DIR" \
        --alpha "${VD_ALPHA:?}" --mask_seed "${VD_SEED:?}" --iteration "${VD_ITER:?}" \
        > "$LOG_DIR/gen_gpu${GPU}.log" 2>&1 &
    PIDS[$i]=$!
    sleep 3  # stagger the engines' start-up
done

echo "[run_parallel.sh] generation pids: ${PIDS[*]}"
if ! wait_all "${PIDS[@]}"; then
    echo "[run_parallel.sh] generation failed; see $LOG_DIR" >&2
    exit 1
fi
