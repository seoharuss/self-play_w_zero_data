#!/bin/bash
# Serve CoSineVerifier-Tool-4B with one `vllm serve` per GPU on 127.0.0.1, on port
# RZERO_VERIFIER_BASE_PORT + <gpu index>.
#
# Normally the verifier has the GPU to itself (see challenger_reward.py and
# question_filter/run_parallel.sh). The exception is solver training: start it BEFORE
# the rollout engines, since vLLM measures GPU memory during startup.
#
# Usage: bash start.sh "<gpu indices>" <log_dir>

set -euo pipefail

RZERO_VENV="${RZERO_VENV:?export RZERO_VENV=/path/to/venv built from requirements/requirements-train-vllm011.txt}"
source "$RZERO_VENV/bin/activate"

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
source "$SCRIPT_DIR/../env_prelude.sh"

GPUS=(${1:?"gpu indices required"})
LOG_DIR=${2:?"log_dir required"}
mkdir -p "$LOG_DIR" "$RZERO_VERIFIER_PID_DIR"

BASE_PORT=$RZERO_VERIFIER_BASE_PORT
for GPU in "${GPUS[@]}"; do
    if curl -fs "http://127.0.0.1:$((BASE_PORT + GPU))/health" >/dev/null 2>&1; then
        echo "[verifier] FATAL: port $((BASE_PORT + GPU)) already serving; a stale verifier is running." >&2
        exit 1
    fi
done

PORTS=()
for GPU in "${GPUS[@]}"; do
    PORT=$((BASE_PORT + GPU))
    # setsid: vLLM forks its engine process, and stop.sh kills the whole group.
    CUDA_VISIBLE_DEVICES=$GPU VLLM_PORT=$((BASE_PORT + 100 + GPU * 10)) \
        setsid vllm serve "$RZERO_VERIFIER_MODEL" \
        --host 127.0.0.1 --port "$PORT" \
        --gpu-memory-utilization "$RZERO_VERIFIER_MEM_UTIL" \
        --max-model-len "$RZERO_VERIFIER_MAX_MODEL_LEN" \
        --dtype bfloat16 \
        > "$LOG_DIR/verifier_${PORT}.log" 2>&1 &
    echo $! > "$RZERO_VERIFIER_PID_DIR/$PORT.pid"
    PORTS+=("$PORT")
done

# Usage: die <message> [port whose log to show]
die() {
    echo "[verifier] FATAL: $1" >&2
    if [[ -n "${2:-}" ]]; then
        tail -40 "$LOG_DIR/verifier_${2}.log" >&2 || true
    fi
    bash "$SCRIPT_DIR/stop.sh" || true
    exit 1
}

for PORT in "${PORTS[@]}"; do
    PID=$(cat "$RZERO_VERIFIER_PID_DIR/$PORT.pid")
    ok=0
    for _ in $(seq 1 180); do
        if ! kill -0 "$PID" 2>/dev/null; then
            die "server on port $PORT died; tail of its log:" "$PORT"
        fi
        if curl -fs "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
            ok=1
            break
        fi
        sleep 2
    done
    if [[ "$ok" != "1" ]]; then
        die "port $PORT not healthy after 360s" "$PORT"
    fi
    # A healthy server that cannot discriminate would silently corrupt every reward.
    if ! python "$SCRIPT_DIR/../reward/verifier_client.py" --selftest --urls "http://127.0.0.1:$PORT"; then
        die "self-test failed on port $PORT"
    fi
done
echo "[verifier] ready on GPUs ${GPUS[*]} ports ${PORTS[*]}"
