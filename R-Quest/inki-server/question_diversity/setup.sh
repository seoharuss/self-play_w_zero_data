#!/usr/bin/env bash
# Run on login: reuse r-self packages, install missing dependencies, pin/download model.
set -euo pipefail
[[ -z "${SLURM_JOB_ID:-}" ]] || { echo 'Prepare packages on login, not inside a worker job' >&2; exit 1; }
QD_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ $# -eq 0 || ( $# -eq 1 && "$1" == --packages-only ) ]] || {
    echo 'Usage: bash setup.sh [--packages-only]' >&2; exit 2;
}
source "$QD_DIR/environment.sh"
cd -- "$QD_DIR"
QD_STATE="$QD_DIR/cache/setup/$(date -u +%Y%m%dT%H%M%S)_$$"
mkdir -p "$QD_STATE"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_CACHE_DIR="$QD_DIR/cache/pip"
# Pin every currently installed distribution during resolution. Adding a missing
# package must not silently replace torch/numpy/transformers or another training dependency.
"$QD_PYTHON" -m pip list --format=freeze > "$QD_STATE/constraints.before.txt"
"$QD_PYTHON" -m pip freeze --all > "$QD_STATE/freeze.before.txt"
"$QD_PYTHON" -m pip install --only-binary=:all: \
    --constraint "$QD_STATE/constraints.before.txt" --requirement "$QD_DIR/requirements.txt" \
    --report "$QD_STATE/install.json"
"$QD_PYTHON" -m pip freeze --all > "$QD_STATE/freeze.after.txt"
"$QD_PYTHON" -m pip check
"$QD_PYTHON" - <<'PY'
import sys
from embedding import versions
from transformers import Qwen3Model
print('Python:', sys.executable)
print('Analysis packages:', versions())
PY
echo "Package record: $QD_STATE"
if [[ "${1:-}" == --packages-only ]]; then
    exit 0
fi
if [[ ! -f "$QD_DIR/model.lock.json" ]]; then
    HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$QD_PYTHON" "$QD_DIR/analyze.py" prepare-model \
        --cache "$QD_DIR/cache/huggingface" --lock "$QD_DIR/model.lock.json"
fi
echo "Ready: QD_PYTHON=$QD_PYTHON"
