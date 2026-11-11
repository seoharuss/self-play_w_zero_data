#!/bin/bash
# Launch one vLLM Flask reward server per GPU in RZERO_REWARD_GPUS for a challenger
# training step, on port RZERO_BASE_PORT + i (server index), where
# reward/challenger_reward.py queries them.
#
# Usage: bash start.sh <solver_model_path> <log_dir>

set -euo pipefail

RZERO_VENV="${RZERO_VENV:?export RZERO_VENV=/path/to/venv built from requirements/requirements-train-vllm011.txt}"
source "$RZERO_VENV/bin/activate"

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
source "$SCRIPT_DIR/../env_prelude.sh"

MODEL_PATH=${1:?"solver_model_path required"}
LOG_DIR=${2:?"log_dir required"}

REWARD_GPUS=($RZERO_REWARD_GPUS)
NSRV=${#REWARD_GPUS[@]}

mkdir -p "$LOG_DIR"

PORTS=()
for i in "${!REWARD_GPUS[@]}"; do
    GPU=${REWARD_GPUS[$i]}
    PORT=$((RZERO_BASE_PORT + i))
    PORTS[$i]=$PORT
    # setsid: stop.sh kills the whole group, including vLLM's engine process.
    CUDA_VISIBLE_DEVICES=$GPU \
        setsid python "$SCRIPT_DIR/start_vllm_server.py" \
        --port "$PORT" --model_path "$MODEL_PATH" \
        > "$LOG_DIR/vllm_${PORT}.log" 2>&1 &
    echo $! > "$LOG_DIR/vllm_${PORT}.pid"
    # Stagger the engines' start-up: they pick their ports by probing for a free one.
    sleep 8
done
echo "[start.sh] Launched $NSRV vLLM servers on GPUs ${REWARD_GPUS[*]} ports ${PORTS[*]}"

reap_all() {
    for p in $(cat "$LOG_DIR"/vllm_*.pid 2>/dev/null); do
        kill -TERM "$p" 2>/dev/null || true
    done
}

# Usage: die_with_log <port> <reason>
die_with_log() {
    echo "[start.sh] FATAL: $2" >&2
    echo "[start.sh]   tail of log $LOG_DIR/vllm_${1}.log:" >&2
    tail -40 "$LOG_DIR/vllm_${1}.log" >&2 || true
    reap_all
    exit 1
}

# Wait for every /health endpoint; fail fast if a server dies or times out.
WAIT_SECS=${VLLM_WAIT_SECS:-1200}      # default 20 min: vLLM compile + warmup
POLL_INTERVAL=5
ITERS=$(( WAIT_SECS / POLL_INTERVAL ))

for port in "${PORTS[@]}"; do
    pid=$(cat "$LOG_DIR/vllm_${port}.pid")
    echo "[start.sh] waiting for port $port (pid=$pid, up to ${WAIT_SECS}s) ..."
    ok=0
    for i in $(seq 1 $ITERS); do
        if ! kill -0 "$pid" 2>/dev/null; then
            die_with_log "$port" "vllm server pid $pid (port $port) died."
        fi
        if curl -fs "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
            echo "[start.sh] port $port is up"
            ok=1
            break
        fi
        sleep $POLL_INTERVAL
    done
    if [[ "$ok" != "1" ]]; then
        die_with_log "$port" "port $port did not respond within ${WAIT_SECS}s."
    fi
done

echo "[start.sh] all $NSRV servers ready"
