#!/usr/bin/env bash
# Reuse r-self and R-Zero's editable verl; only model preparation may download files.
set -euo pipefail
SERVER=${RDIVERSE_SERVER_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)}
RECIPE=${RDIVERSE_RECIPE_DIR:-$(dirname -- "$SERVER")}
SHARED=${RDIVERSE_SHARED_SERVER:-$(dirname -- "$(dirname -- "$SERVER")")/R-Zero/inki-server}
CONDA_SH=${RDIVERSE_CONDA_SH:-/home/nas_main/youngwoo/.miniconda3/etc/profile.d/conda.sh}
VERL_COMMIT=accb1a07d22b516a2a4e607a7891b8dea0897b91
MODE=${1:---check}
[[ $# -le 1 && "$MODE" =~ ^--(check|check-packages|prepare-models)$ ]] || {
    echo 'Usage: bash setup.sh --check | --check-packages | --prepare-models' >&2; exit 2;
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
            'sentence-transformers': '5.5.1', 'tensordict': '0.10.0',
            'scikit-learn': '1.8.0', 'scipy': '1.17.1'}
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

export HF_HOME="$SHARED/cache/huggingface" HF_HUB_CACHE="$SHARED/cache/huggingface/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ "$MODE" == --prepare-models ]]; then
    export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
    export HF_HUB_DOWNLOAD_TIMEOUT=300 HF_HUB_ETAG_TIMEOUT=30
fi
check_packages
[[ $(git -C "$SHARED/verl" rev-parse HEAD) == "$VERL_COMMIT" ]]
git -C "$SHARED/verl" apply --reverse --check "$RECIPE/patches/verl-core-rzero-fixes.patch"
python - "$SHARED" "$MODE" "$RECIPE" <<'PY'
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
def validate(path, model):
    assert (path / 'config.json').is_file(), f'missing config: {path}'
    index = path / 'model.safetensors.index.json'
    weights = (set(json.loads(index.read_text())['weight_map'].values())
               if index.is_file() else {'model.safetensors'})
    assert weights and all((path / name).is_file() and (path / name).stat().st_size > 0
                           for name in weights), f'missing weights: {path}'
    # Jina ships vocab.json + merges.txt, without tokenizer.json/tokenizer_config.json.
    # Validate with the same offline AutoTokenizer loader the SAM worker uses.
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if model == sam.CODER:
        assert tokenizer.chat_template, 'SAM coder needs a chat template'
    if model == sam.EMBEDDER:
        assert config.hidden_size == sam.EMBED_DIM, 'SAM embedding dimension mismatch'

sys.path.insert(0, str(Path(sys.argv[3]) / 'reward'))
import sam
from transformers import AutoConfig, AutoTokenizer
models = ('Qwen/Qwen3-4B-Base', 'Nanbeige/CoSineVerifier-Tool-4B', sam.CODER, sam.EMBEDDER)
for model in models:
    try:
        path = Path(snapshot_download(model, cache_dir=str(root / 'cache/huggingface/hub'),
                                      local_files_only=True, token=False))
        validate(path, model)
    except (OSError, ValueError, TypeError, AssertionError) as exc:
        if sys.argv[2] != '--prepare-models':
            raise SystemExit(f'{model} is not cached completely; run setup.sh --prepare-models') from exc
        print('Downloading:', model, flush=True)
        path = Path(snapshot_download(model, cache_dir=str(root / 'cache/huggingface/hub'),
                                      ignore_patterns=['pics/*'], max_workers=4, token=False))
        validate(path, model)
    print('Model ready:', model, 'revision:', path.name, flush=True)

PY
