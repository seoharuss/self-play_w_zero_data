#!/usr/bin/env bash
# Package installation is login-only; checks/model preparation also run on workers.
set -euo pipefail
SERVER=${RZERO_SERVER_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)}
RECIPE=$(dirname -- "$SERVER")
CONDA_SH=${RZERO_CONDA_SH:-/home/nas_main/youngwoo/.miniconda3/etc/profile.d/conda.sh}
VERL_COMMIT=accb1a07d22b516a2a4e607a7891b8dea0897b91
MODE=${1:---check}
[[ $# -le 1 && "$MODE" =~ ^--(check|check-packages|prepare-models|plan|install-packages|install)$ ]] || {
    echo 'Usage: bash setup.sh --check | --check-packages | --prepare-models | --plan | --install-packages | --install' >&2; exit 2;
}
[[ -r "$CONDA_SH" ]] || { echo "Missing conda hook: $CONDA_SH" >&2; exit 1; }
source "$CONDA_SH"
conda activate r-self
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE

check_packages() {
    python - <<'PY'
import importlib.metadata as md
import sys
expected = {'torch': '2.8.0', 'vllm': '0.11.0', 'transformers': '4.56.1',
            'ray': '2.55.1', 'triton': '3.4.0', 'flash-attn': '2.8.1',
            'numpy': '1.26.4', 'pint': '0.24.4', 'math-verify': '0.9.0',
            'sentence-transformers': '5.5.1', 'tensordict': '0.10.0'}
errors = []
print('Python:', sys.executable)
if sys.version_info[:2] != (3, 12):
    errors.append('Python 3.12 required; this script does not replace Python')
for name, want in expected.items():
    try:
        got = md.version(name)
    except md.PackageNotFoundError:
        got = 'missing'
    print(f'{name}: {got} (required {want})')
    if got.split('+')[0] != want:
        errors.append(f'{name}: {got} != {want}')
try:
    print('verl:', md.version('verl'))
except md.PackageNotFoundError:
    errors.append('verl is missing')
if errors:
    raise SystemExit('Environment is not ready:\n  ' + '\n  '.join(errors))
PY
}

if [[ "$MODE" == --check || "$MODE" == --check-packages || "$MODE" == --prepare-models ]]; then
    export HF_HOME="$SERVER/cache/huggingface" HF_HUB_CACHE="$SERVER/cache/huggingface/hub"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    if [[ "$MODE" == --prepare-models ]]; then
        export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
        export HF_HUB_DOWNLOAD_TIMEOUT=300 HF_HUB_ETAG_TIMEOUT=30
    fi
    check_packages
    [[ $(git -C "$SERVER/verl" rev-parse HEAD) == "$VERL_COMMIT" ]]
    git -C "$SERVER/verl" apply --reverse --check "$RECIPE/patches/verl-core-rzero-fixes.patch"
    python - "$SERVER" "$MODE" <<'PY'
import importlib.util
import json
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
root = Path(sys.argv[1])
spec = importlib.util.find_spec('verl')
assert spec and Path(spec.origin).resolve().is_relative_to(root / 'verl'), 'wrong verl installation'
if sys.argv[2] == '--check-packages':
    raise SystemExit(0)
def validate(path):
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
        assert (path / name).is_file(), f'missing {path / name}'
    index = path / 'model.safetensors.index.json'
    weights = (set(json.loads(index.read_text())['weight_map'].values())
               if index.is_file() else {p.name for p in path.glob('*.safetensors')})
    assert weights and all((path / name).is_file() and (path / name).stat().st_size > 0
                           for name in weights), f'missing weights: {path}'

for model in ('Qwen/Qwen3-4B-Base', 'Nanbeige/CoSineVerifier-Tool-4B'):
    try:
        path = Path(snapshot_download(model, cache_dir=str(root / 'cache/huggingface/hub'),
                                      local_files_only=True, token=False))
        validate(path)
    except (OSError, ValueError, AssertionError) as exc:
        if sys.argv[2] != '--prepare-models':
            raise SystemExit(f'{model} is not cached completely; run setup.sh --prepare-models') from exc
        print('Downloading:', model, flush=True)
        path = Path(snapshot_download(model, cache_dir=str(root / 'cache/huggingface/hub'),
                                      ignore_patterns=['pics/*'], max_workers=4, token=False))
        validate(path)
    print('Model ready:', model, 'revision:', path.name, flush=True)

PY
    exit 0
fi

[[ -z ${SLURM_JOB_ID:-} ]] || { echo 'Install/resolve on login, not a worker.' >&2; exit 1; }
python -c 'import sys; assert sys.version_info[:2] == (3, 12), "r-self must use Python 3.12"'
command -v uv >/dev/null
mkdir -p "$SERVER/cache/setup" "$SERVER/cache/tmp"
# Bound installer I/O on the shared NAS.
export UV_CONCURRENT_DOWNLOADS=${UV_CONCURRENT_DOWNLOADS:-4}
export UV_CONCURRENT_INSTALLS=${UV_CONCURRENT_INSTALLS:-4}
export UV_CONCURRENT_BUILDS=${UV_CONCURRENT_BUILDS:-2}
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300}
export UV_CACHE_DIR="$SERVER/cache/uv" PIP_CACHE_DIR="$SERVER/cache/pip"
export TMPDIR="$SERVER/cache/tmp" HF_HOME="$SERVER/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" XDG_CACHE_HOME="$SERVER/cache/xdg"
export VLLM_CACHE_ROOT="$SERVER/cache/vllm" TORCH_HOME="$SERVER/cache/torch"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
export FLASHINFER_WORKSPACE_BASE="$SERVER/cache/flashinfer"
export TRITON_CACHE_DIR="$SERVER/cache/triton" TORCH_EXTENSIONS_DIR="$SERVER/cache/torch_extensions"
# All four recipes currently share these requirements and the same verl patch.
for baseline in R-Zero R-Quest R-Diverse Vocab-Dropout; do
    cmp "$RECIPE/requirements/requirements-train-vllm011.txt" "$(dirname -- "$RECIPE")/$baseline/requirements/requirements-train-vllm011.txt"
    cmp "$RECIPE/patches/verl-core-rzero-fixes.patch" "$(dirname -- "$RECIPE")/$baseline/patches/verl-core-rzero-fixes.patch"
done
# All original pins stay intact except the wheel's C++ ABI, selected after torch installation.
sed '/^flash-attn @ /d' "$RECIPE/requirements/requirements-train-vllm011.txt" \
    > "$SERVER/cache/setup/requirements.txt"
if [[ "$MODE" == --plan ]]; then
    uv pip install --dry-run --python "$CONDA_PREFIX/bin/python" -r "$SERVER/cache/setup/requirements.txt"
    echo 'Next: --install-packages installs ABI-matched flash-attn and pinned/patched verl. --install also downloads R-Zero models.'
    exit 0
fi

# Install only into the dedicated r-self environment; record the previous package state.
python -m pip freeze > "$SERVER/cache/setup/packages-before-$(date -u +%Y%m%dT%H%M%S).txt"
uv pip install --python "$CONDA_PREFIX/bin/python" -r "$SERVER/cache/setup/requirements.txt"
ABI=$(python - <<'PY'
import torch
assert torch.__version__.split('+')[0] == '2.8.0'
assert torch.version.cuda and torch.version.cuda.startswith('12.'), torch.version.cuda
print(str(torch.compiled_with_cxx11_abi()).upper())
PY
)
WHEEL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/flash_attn-2.8.1%2Bcu12torch2.8cxx11abi${ABI}-cp312-cp312-linux_x86_64.whl"
uv pip install --python "$CONDA_PREFIX/bin/python" --no-deps "$WHEEL"

if [[ ! -d "$SERVER/verl" ]]; then
    git init "$SERVER/verl"
    git -C "$SERVER/verl" remote add origin https://github.com/verl-project/verl.git
    git -C "$SERVER/verl" fetch --depth 1 origin "$VERL_COMMIT"
    git -C "$SERVER/verl" checkout --detach "$VERL_COMMIT"
fi
[[ $(git -C "$SERVER/verl" rev-parse HEAD) == "$VERL_COMMIT" ]] || {
    echo 'Existing verl has a different revision; refusing to reset it.' >&2; exit 1;
}
PATCH="$RECIPE/patches/verl-core-rzero-fixes.patch"
if ! git -C "$SERVER/verl" apply --reverse --check "$PATCH" 2>/dev/null; then
    git -C "$SERVER/verl" apply --check "$PATCH"
    git -C "$SERVER/verl" apply "$PATCH"
fi
uv pip install --python "$CONDA_PREFIX/bin/python" --no-deps -e "$SERVER/verl"
# decord 0.6.0 has an incorrect internal cp36 wheel tag (dmlc/decord#356).
# Keep the original package intact; pip checks dependencies, and imports check binaries.
python -m pip check
# Importing catches a mismatched flash-attn binary without allocating a GPU.
python -c 'import torch, flash_attn, vllm, verl, decord; from verl.experimental.reward_loop import reward_loop; import inspect; assert "VERL_REWARD_WORKER_MAX_CONCURRENCY" in inspect.getsource(reward_loop)'
if [[ "$MODE" == --install-packages ]]; then
    bash "$SERVER/setup.sh" --check-packages
    exit 0
fi
bash "$SERVER/setup.sh" --prepare-models
