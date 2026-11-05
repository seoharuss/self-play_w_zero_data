#!/bin/bash
# One-time install of everything R-Zero needs. Re-running skips what exists.
#
# Usage: bash setup_env.sh <install_root>
#   <install_root>/venv        training env (Python 3.12, vLLM 0.11, torch 2.8)
#   <install_root>/venv-eval   recheck judge env (vLLM 0.23)
#   <install_root>/verl        verl at the pinned revision, patched, installed editable
#   ~/.cache/huggingface       base model, verifier and judge weights
#
# SKIP_EVAL=1 skips the judge env and its 56 GB model (needed only for evaluation).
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

if [[ "${SKIP_EVAL:-0}" != "1" ]]; then
    make_venv "$ROOT/venv-eval"
    # The +cu130 torch pins live on the PyTorch index, everything else on PyPI.
    uv pip install --python "$ROOT/venv-eval/bin/python" --index-strategy unsafe-best-match \
        -r "$REPO/requirements/requirements-eval.txt"
    SITE=$("$ROOT/venv-eval/bin/python" -c "import site; print(site.getsitepackages()[0])")
    if ! grep -q VLLM_DISABLE_TRTLLM_ATTN "$SITE/vllm/utils/flashinfer.py"; then
        ( cd "$SITE" && patch -p1 < "$REPO/patches/vllm023-disable-trtllm-attn.patch" )
    fi
    hf_download Qwen/Qwen3.8-27B
fi
echo "[setup_env] done. Next: copy env.example.sh, fill in the paths, and source it."
