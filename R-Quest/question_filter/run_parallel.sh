#!/bin/bash
# Filter in two phases that swap the GPUs, 4 parallel processes each:
#   1) the solver votes on each generated question's validity, then answers the
#      ones that pass m=10 times
#   2) with the solver unloaded, CoSineVerifier clusters those answers
#
# Usage: bash run_parallel.sh <solver_model> <save_name> <in_dir> <out_dir> [num_samples]

set -euo pipefail

RZERO_VENV="${RZERO_VENV:?export RZERO_VENV=/path/to/venv built from requirements/requirements-train-vllm011.txt}"
source "$RZERO_VENV/bin/activate"

MODEL=${1:?"solver_model required"}
SAVE_NAME=${2:?"save_name required"}
IN_DIR=${3:?"in_dir required"}
OUT_DIR=${4:?"out_dir required"}
NUM_SAMPLES=${5:-10}

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
source "$SCRIPT_DIR/../env_prelude.sh"
LOG_DIR="$OUT_DIR/_logs"
mkdir -p "$LOG_DIR"

export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_USE_DEEP_GEMM=0
export VLLM_SKIP_DEEP_GEMM_WARMUP=1

GPUS=(${RZERO_GEN_GPUS:-0 1 2 3})
bash "$SCRIPT_DIR/../wait_gpu_free.sh" "${GPUS[*]}"
PHASE_T0=$SECONDS
PIDS=()
for i in "${!GPUS[@]}"; do
    GPU=${GPUS[$i]}
    # Unique per GPU: the torch.distributed default port would race.
    MASTER_PORT=$((39500 + GPU * 7))
    CUDA_VISIBLE_DEVICES=$GPU MASTER_PORT=$MASTER_PORT python "$SCRIPT_DIR/evaluate.py" \
        --model "$MODEL" \
        --num_samples "$NUM_SAMPLES" \
        --seed "$i" \
        --save_name "$SAVE_NAME" \
        --in_dir "$IN_DIR" \
        --out_dir "$OUT_DIR" \
        > "$LOG_DIR/eval_gpu${GPU}.log" 2>&1 &
    PIDS[$i]=$!
    sleep 3
done

wait_all() {
    local fail=0 pid
    for pid in "$@"; do
        if ! wait "$pid"; then
            echo "[run_parallel.sh] pid $pid failed"
            fail=1
        fi
    done
    return $fail
}

echo "[run_parallel.sh] answer pids: ${PIDS[*]}"
wait_all "${PIDS[@]}"
timing_record answers_phase $((SECONDS - PHASE_T0))

# --- Phase 2: cluster answers with the verifier -----------------------------
bash "$SCRIPT_DIR/../wait_gpu_free.sh" "${GPUS[*]}"
PHASE_T0=$SECONDS
bash "$SCRIPT_DIR/../verifier_service/start.sh" "${GPUS[*]}" "$LOG_DIR"
timing_record verifier_load $((SECONDS - PHASE_T0))
PHASE_T0=$SECONDS

PIDS=()
for i in "${!GPUS[@]}"; do
    GPU=${GPUS[$i]}
    # Each client talks only to the verifier on its own GPU.
    RZERO_VERIFIER_URLS="http://127.0.0.1:$((RZERO_VERIFIER_BASE_PORT + GPU))" \
        python "$SCRIPT_DIR/cluster_answers.py" \
        --seed "$i" \
        --save_name "$SAVE_NAME" \
        --out_dir "$OUT_DIR" \
        > "$LOG_DIR/cluster_gpu${GPU}.log" 2>&1 &
    PIDS[$i]=$!
done
echo "[run_parallel.sh] cluster pids: ${PIDS[*]}"
RC=0
wait_all "${PIDS[@]}" || RC=1
timing_record verifier_cluster $((SECONDS - PHASE_T0))
PHASE_T0=$SECONDS
bash "$SCRIPT_DIR/../verifier_service/stop.sh"
timing_record verifier_unload $((SECONDS - PHASE_T0))
bash "$SCRIPT_DIR/../wait_gpu_free.sh" "${GPUS[*]}" || RC=1
exit $RC
