#!/bin/bash
# Kill what a stage left behind, so that the next `verl.trainer.main_ppo` starts a fresh ray
# cluster instead of colliding with stale TCPStore endpoints and dashboard ports, and the
# next model finds its GPU memory free. Killing only `ray::` workers is not enough: ray's
# head daemons (gcs_server, raylet, dashboard_agent, ...) hold the ports the new cluster
# races for.
#
# *** SCOPING ***
# Never use a global `pkill -f '<pattern>'` or `ray stop --force` here: they match every such
# process of this account on the host, other runs included. What is killed:
#   - every process holding a CUDA context on a GPU in RZERO_GPUS (default 0,1,2,3), with
#     its descendants and a parent that is a ray/vLLM/verl process. This takes ANY job of
#     this account on those GPUs, so nothing else may run there; RZERO_KILL_EXCLUDE_RX
#     spares the processes whose own or ancestors' command line matches it.
#   - the ray daemons whose command line contains RAY_TMPDIR, this run's session path.
#
# Usage: bash cleanup_between_phases.sh [tag]     (tag: free-form, for the log lines)
set -u

TAG=${1:-cleanup}
RZERO_GPUS="${RZERO_GPUS:-0,1,2,3}"
RAY_DIR=${RAY_TMPDIR:-/tmp/ray_rzero}
echo "[$TAG] cleanup: GPUs $RZERO_GPUS, ray dir $RAY_DIR"

# The verifier's API process holds no GPU context, so the sweep below would orphan it with
# its port still bound.
bash "$(dirname -- "${BASH_SOURCE[0]}")/verifier_service/stop.sh" || true

# PIDs holding a CUDA context on RZERO_GPUS, per nvidia-smi.
gpu_pids() {
    local idx uuid pid
    declare -A in_scope
    while IFS=',' read -r idx uuid; do
        [[ ",$RZERO_GPUS," == *",${idx// /},"* ]] && in_scope["${uuid// /}"]=1
    done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null)
    while IFS=',' read -r pid uuid; do
        [[ -n "${in_scope[${uuid// /}]:-}" ]] && echo "${pid// /}"
    done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null)
    return 0
}

# The given pid and its ancestors, nearest first, up to 8 levels and never init.
lineage() {
    local cur=$1
    for _ in 1 2 3 4 5 6 7 8; do
        [[ -z "$cur" || "$cur" == "0" || "$cur" == "1" ]] && break
        echo "$cur"
        cur=$(ps -o ppid= -p "$cur" 2>/dev/null | tr -d ' ')
    done
}

# stdin: pids. stdout: those pids and all their descendants.
with_descendants() {
    local frontier pid
    frontier=$(cat)
    while [[ -n "$frontier" ]]; do
        echo "$frontier"
        frontier=$(for pid in $frontier; do pgrep -P "$pid" 2>/dev/null; done)
    done
}

# The parent of a VLLM::EngineCore (e.g. python -m verl.trainer.main_ppo) is CPU-only and
# never appears in nvidia-smi. A parent is added only if its command line matches, so an
# unrelated daemon or the caller's shell is never swept up.
PARENT_RX='ray::|VLLM::EngineCore|start_vllm_server\.py|judge_worker\.py|verl\.trainer\.main_ppo|verl\.model_merger|gcs_server|raylet|dashboard_agent\.py|log_monitor\.py|monitor\.py.*--logs-dir|default_worker\.py|multiprocessing\.resource_tracker'
with_matching_parents() {
    local pid parent
    while read -r pid; do
        echo "$pid"
        parent=$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d ' ')
        [[ -n "$parent" && "$parent" != "0" && "$parent" != "1" ]] \
            && ps -o args= -p "$parent" 2>/dev/null | grep -Eq "$PARENT_RX" && echo "$parent"
    done
    return 0
}

# stdin: pids. stdout: those not spared by RZERO_KILL_EXCLUDE_RX.
without_excluded() {
    local pid anc
    while read -r pid; do
        if [[ -n "${RZERO_KILL_EXCLUDE_RX:-}" ]]; then
            for anc in $(lineage "$pid"); do
                if ps -o args= -p "$anc" 2>/dev/null | grep -Eq "$RZERO_KILL_EXCLUDE_RX"; then
                    echo "[$TAG] sparing pid $pid (RZERO_KILL_EXCLUDE_RX)" >&2
                    continue 2
                fi
            done
        fi
        echo "$pid"
    done
}

# Never this shell or the scripts that called it: their command lines may mention RAY_TMPDIR.
SELF=$(lineage $$)
KILL=$( { gpu_pids | with_descendants | with_matching_parents | without_excluded; pgrep -f "$RAY_DIR" 2>/dev/null; } \
    | sort -un | grep -vxFf <(echo "$SELF") )

if [[ -n "$KILL" ]]; then
    echo "[$TAG] killing $(echo "$KILL" | wc -l) processes:"
    for pid in $KILL; do
        # pid and name only: a full command line could carry a token.
        echo "[$TAG]   pid=$pid comm=$(ps -o comm= -p "$pid" 2>/dev/null)"
    done
    kill -TERM $KILL 2>/dev/null
    sleep 3
    kill -KILL $KILL 2>/dev/null
else
    echo "[$TAG] nothing to kill"
fi

# The session dirs hold the old cluster's AF_UNIX sockets and locks.
if [[ -d "$RAY_DIR" ]]; then
    find "$RAY_DIR" -mindepth 1 -maxdepth 1 -name 'session_*' -exec rm -rf {} + 2>/dev/null
    rm -f "$RAY_DIR/ray_current_cluster"
fi

# Let the kernel release TIME_WAIT sockets and GPU memory: ray's head daemons and vLLM's
# engines are slow to let go of their ports.
sleep "${RZERO_CLEANUP_SETTLE_SECS:-30}"

SURVIVORS=$(gpu_pids)
if [[ -n "$SURVIVORS" ]]; then
    echo "[$TAG] WARNING: still holding a GPU in RZERO_GPUS: $(echo $SURVIVORS)"
fi
echo "[$TAG] cleanup done"
