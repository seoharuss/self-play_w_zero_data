#!/bin/bash
# One-time install of everything R-Diverse needs. Re-running skips what exists.
#
# Usage: bash setup_env.sh <install_root>
#   <install_root>/venv        training env (Python 3.12, vLLM 0.11, torch 2.8)
#   <install_root>/verl        verl at the pinned revision, patched, installed editable
#   ~/.cache/huggingface       base model, verifier, and SAM's code model and embedder
# BASE_MODEL selects the model to download (default Qwen/Qwen3-4B-Base).

set -euo pipefail

ROOT=${1:?"install root required"}
REPO=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
VERL_COMMIT=accb1a07d22b516a2a4e607a7891b8dea0897b91
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-4B-Base}
mkdir -p "$ROOT/.tmp"
# /tmp is mounted noexec on some hosts, which breaks wheel builds.
export TMPDIR="$ROOT/.tmp"

make_venv() {
    if [[ ! -x "$1/bin/python" ]]; then
        uv venv --seed --python 3.12 "$1"
    fi
}

hf_download() {
    HF_HUB_ENABLE_HF_TRANSFER=1 "$ROOT/venv/bin/hf" download "$@"
}

make_venv "$ROOT/venv"
uv pip install --python "$ROOT/venv/bin/python" -r "$REPO/requirements/requirements-train-vllm011.txt"

if [[ ! -d "$ROOT/verl/.git" ]]; then
    git clone https://github.com/volcengine/verl "$ROOT/verl"
    git -C "$ROOT/verl" checkout "$VERL_COMMIT"
fi
# Also catches an older clone patched before the current version of the patch.
if ! git -C "$ROOT/verl" apply --reverse --check "$REPO/patches/verl-core-rzero-fixes.patch" 2>/dev/null; then
    git -C "$ROOT/verl" apply "$REPO/patches/verl-core-rzero-fixes.patch"
fi
uv pip install --python "$ROOT/venv/bin/python" -e "$ROOT/verl" --no-deps

hf_download "$BASE_MODEL"
hf_download Nanbeige/CoSineVerifier-Tool-4B --exclude "pics/*"
# Named in reward/sam.py.
hf_download Qwen/Qwen2.5-Coder-7B-Instruct
hf_download jinaai/jina-code-embeddings-1.5b

echo "[setup_env] done. Next: copy env.example.sh, fill in the paths, and source it."
