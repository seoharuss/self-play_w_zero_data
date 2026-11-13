#!/bin/bash
# Evaluate a solver on the math benchmarks of benchmarks.py, on 4 GPUs.
#
# Usage: bash run_solver_eval.sh <solver_model_path> <out_dir>
#
#   1. gen_eval_responses.py, one process per GPU: each answers, for every dataset, the
#      questions whose index % 4 is its shard. Merged into <out_dir>/responses/<ds>.jsonl.
#   2. grade_responses.py: math_verify first, then CoSineVerifier-Tool-4B on the answers
#      it rejects. Writes <out_dir>/grades/<ds>.jsonl and <out_dir>/summary.json.

set -euo pipefail

RZERO_VENV="${RZERO_VENV:?export RZERO_VENV=/path/to/venv built from requirements/requirements-train-vllm011.txt}"
source "$RZERO_VENV/bin/activate"

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
source "$SCRIPT_DIR/../env_prelude.sh"

MODEL=${1:?"solver model path required"}
OUT_DIR=${2:?"out_dir required"}
DATA_DIR=${DATA_DIR:-$SCRIPT_DIR/../benchmarks/data}
DATASETS=$(python "$SCRIPT_DIR/benchmarks.py")
RESP_DIR="$OUT_DIR/responses"
LOG_DIR="$RESP_DIR/logs"
mkdir -p "$LOG_DIR" "$OUT_DIR/grades"

# Exactly 4 GPU indices: the first listed takes shard 0, and so on.
IFS=',' read -ra EVAL_GPU_ARR <<< "${EVAL_GPUS:-0,1,2,3}"
if [[ ${#EVAL_GPU_ARR[@]} -ne 4 ]]; then
    echo "[run_solver_eval] FATAL: EVAL_GPUS must list exactly 4 indices, got '${EVAL_GPUS:-}'" >&2
    exit 1
fi
# Only shards 0..3 ever run, so a value above 4 evaluates 4/SOLV_DP_TOTAL of every dataset:
# the eval smoke knob (100 -> about 4% of each benchmark).
DPT=${SOLV_DP_TOTAL:-4}
echo "[run_solver_eval] model=$MODEL out_dir=$OUT_DIR gpus=${EVAL_GPU_ARR[*]} dp_total=$DPT"

# Existing responses are reused, so that an interrupted evaluation can continue. A
# directory holding another model's responses, another subsample's, or responses sampled
# under other settings must not be reused: they would be graded and reported as this
# evaluation's.
EVAL_STAMP="$RESP_DIR/.eval_source"
EVAL_SOURCE="model=$MODEL dp_total=$DPT $(python "$SCRIPT_DIR/benchmarks.py" settings)"
if [[ -f "$EVAL_STAMP" ]]; then
    if [[ "$(cat "$EVAL_STAMP")" != "$EVAL_SOURCE" ]]; then
        echo "[run_solver_eval] FATAL: $RESP_DIR holds responses for '$(cat "$EVAL_STAMP")', not '$EVAL_SOURCE'." >&2
        echo "  Use a new <out_dir>, or delete this one to evaluate again." >&2
        exit 1
    fi
elif compgen -G "$RESP_DIR/*.jsonl" >/dev/null; then
    echo "[run_solver_eval] FATAL: $RESP_DIR holds responses of unknown origin (no .eval_source)." >&2
    echo "  Use a new <out_dir>, or delete this one to evaluate again." >&2
    exit 1
else
    echo "$EVAL_SOURCE" > "$EVAL_STAMP"
fi

# --- 1. Generate --------------------------------------------------------------
T0=$SECONDS
PIDS=()
for SHARD in "${!EVAL_GPU_ARR[@]}"; do
    GPU=${EVAL_GPU_ARR[$SHARD]}
    # A distinct VLLM_PORT base per GPU: vLLM 0.11 picks its ports by probing upwards
    # from it, and four engines starting together would otherwise race for the same one.
    CUDA_VISIBLE_DEVICES=$GPU VLLM_PORT=$((51000 + GPU * 100)) \
        python "$SCRIPT_DIR/gen_eval_responses.py" \
        --model "$MODEL" --data_dir "$DATA_DIR" --out_dir "$RESP_DIR" \
        --datasets $DATASETS --dp_shard "$SHARD" --dp_total "$DPT" \
        > "$LOG_DIR/gpu${GPU}.log" 2>&1 &
    PIDS+=($!)
    sleep 5  # stagger engine start-up
done
if ! wait_all "${PIDS[@]}"; then
    echo "[run_solver_eval] FATAL: generation failed; see $LOG_DIR/gpu*.log" >&2
    exit 1
fi
echo "[run_solver_eval] generation done in $((SECONDS - T0))s"

for DS in $DATASETS; do
    MERGED="$RESP_DIR/${DS}.jsonl"
    [[ -f "$MERGED" ]] && continue
    SHARDS=( "$RESP_DIR/${DS}".shard*of${DPT}.jsonl )
    cat "${SHARDS[@]}" > "$MERGED.tmp"
    mv "$MERGED.tmp" "$MERGED"
    rm -f "${SHARDS[@]}"
    echo "[run_solver_eval] $DS: merged $(wc -l < "$MERGED") records"
done

# --- 2. Grade -----------------------------------------------------------------
bash "$SCRIPT_DIR/../wait_gpu_free.sh" "${EVAL_GPU_ARR[*]}"
trap 'bash "$SCRIPT_DIR/../verifier_service/stop.sh"' EXIT
bash "$SCRIPT_DIR/../verifier_service/start.sh" "${EVAL_GPU_ARR[*]}" "$LOG_DIR"
RZERO_VERIFIER_URLS=$(verifier_urls "${EVAL_GPU_ARR[*]}") python "$SCRIPT_DIR/grade_responses.py" \
    --in_dir "$RESP_DIR" --out_dir "$OUT_DIR/grades" --summary "$OUT_DIR/summary.json" \
    --datasets $DATASETS --model "$MODEL" \
    2>&1 | tee "$LOG_DIR/grade.log"
echo "[run_solver_eval] done: $OUT_DIR/summary.json"
