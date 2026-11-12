#!/bin/bash
# Stop the verifier servers started by start.sh, along with their API-server
# children. Scoped to this run's pid files, so a concurrent run is untouched.
set -u
RZERO_VERIFIER_PID_DIR="${RZERO_VERIFIER_PID_DIR:-${RAY_TMPDIR:-/tmp/ray_rzero}/verifier_pids}"
[[ -d "$RZERO_VERIFIER_PID_DIR" ]] || exit 0
PIDS=()
for f in "$RZERO_VERIFIER_PID_DIR"/*.pid; do
    [[ -f "$f" ]] || continue
    PID=$(cat "$f")
    # Signal the group even if the leader is gone: its engine may have survived it.
    kill -TERM -- "-$PID" 2>/dev/null || true
    PIDS+=("$PID")
    rm -f "$f"
done
if [[ ${#PIDS[@]} -gt 0 ]]; then
    for _ in $(seq 1 15); do
        alive=0
        for PID in "${PIDS[@]}"; do kill -0 -- "-$PID" 2>/dev/null && alive=1; done
        [[ "$alive" == "0" ]] && break
        sleep 1
    done
    for PID in "${PIDS[@]}"; do kill -KILL -- "-$PID" 2>/dev/null || true; done
    echo "[verifier] stopped ${#PIDS[@]} server(s)"
fi
exit 0
