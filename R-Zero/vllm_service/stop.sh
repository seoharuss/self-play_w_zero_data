#!/bin/bash
# Kill the vLLM Flask servers started by start.sh.
#
# Usage: bash stop.sh <log_dir>

set -u

LOG_DIR=${1:?"log_dir required"}

# Iterating start.sh's pid files scopes the kill to exactly this run's servers,
# for any N = RZERO_NUM_SERVERS.
shopt -s nullglob
for PID_FILE in "$LOG_DIR"/vllm_*.pid; do
    port=$(basename "$PID_FILE" .pid); port=${port#vllm_}
    PID=$(cat "$PID_FILE")
    # vLLM's multiprocessing children (EngineCore, resource_tracker) outlive their
    # parent and HOLD GPU memory, so signal the group even if the leader is gone. The
    # direct kills cover servers started before start.sh used setsid.
    kill -KILL -- "-$PID" 2>/dev/null || true
    pkill -KILL -P "$PID" 2>/dev/null || true
    kill -KILL "$PID" 2>/dev/null || true
    echo "[stop.sh] killed process group $PID (port $port)"
    rm -f "$PID_FILE"
done

# NEVER add a host-wide `pkill -f` for start_vllm_server.py / VLLM::EngineCore /
# multiprocessing.resource_tracker here: those match every such process on the
# host regardless of GPU, killing unrelated concurrent runs. Orphans on our own
# GPUs are handled by the GPU-scoped cleanup_between_phases.sh at the end of the stage.

# Give CUDA a moment to actually release device memory.
sleep 3
echo "[stop.sh] done"
