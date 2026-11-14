#!/bin/bash
# Score 4% of one benchmark under four sampling settings, one per GPU: greedy, temperature
# 0.6, temperature 1.0 with top_p 0.99, and the evaluation's own (temperature 1.0, no top_p).
# Graded by math_verify alone (measure_eval_sampling.py). Uses GPUs 0-3: run it only when
# they are free.
#
#   source <install_root>/env.sh
#   bash audit/tools/run_eval_sampling.sh <model> <new out_dir> [benchmark, default gsm8k]

RZERO_VENV="${RZERO_VENV:?source env.sh first}"
source "$RZERO_VENV/bin/activate"
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
source "$SCRIPT_DIR/../../R-Zero/env_prelude.sh"

MODEL=${1:?"model required"}
OUT_DIR=${2:?"out_dir required"}
DATASET=${3:-gsm8k}
mkdir -p "$OUT_DIR"

PIDS=()
run() {  # <gpu> <tag> <sampling arguments...>
    local gpu=$1 tag=$2
    shift 2
    CUDA_VISIBLE_DEVICES=$gpu VLLM_PORT=$((52000 + gpu * 100)) \
        python "$SCRIPT_DIR/measure_eval_sampling.py" --model "$MODEL" --dataset "$DATASET" --json "$OUT_DIR/$tag.json" "$@" \
        > "$OUT_DIR/$tag.log" 2>&1 &
    PIDS+=($!)
}
run 0 greedy --temperature 0
run 1 t0.6 --temperature 0.6
run 2 t1.0_top_p0.99 --temperature 1.0 --top_p 0.99
run 3 t1.0 --temperature 1.0
for pid in "${PIDS[@]}"; do
    wait "$pid"
done
tail -qn 1 "$OUT_DIR"/*.log
