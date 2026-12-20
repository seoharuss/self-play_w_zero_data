#!/usr/bin/env bash
# Reuse r-self and R-Zero's editable verl; only model preparation may download files.
set -euo pipefail
SERVER=${VD_SERVER_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)}
RECIPE=${VD_RECIPE_DIR:-$(dirname -- "$SERVER")}
SHARED=${VD_SHARED_SERVER:-$(dirname -- "$(dirname -- "$SERVER")")/R-Zero/inki-server}
CONDA_SH=${VD_CONDA_SH:-/home/nas_main/youngwoo/.miniconda3/etc/profile.d/conda.sh}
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
def validate(path):
    assert (path / 'config.json').is_file(), f'missing config: {path}'
    index = path / 'model.safetensors.index.json'
    weights = (set(json.loads(index.read_text())['weight_map'].values())
               if index.is_file() else {'model.safetensors'})
    assert weights and all((path / name).is_file() and (path / name).stat().st_size > 0
                           for name in weights), f'missing weights: {path}'
    from transformers import AutoConfig, AutoTokenizer
    AutoConfig.from_pretrained(path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    assert tokenizer.chat_template, f'missing chat template: {path}'

sys.path.insert(0, sys.argv[3])
models = ('Qwen/Qwen3-4B-Base', 'Nanbeige/CoSineVerifier-Tool-4B')
for model in models:
    try:
        path = Path(snapshot_download(model, cache_dir=str(root / 'cache/huggingface/hub'),
                                      local_files_only=True, token=False))
        validate(path)
    except (OSError, ValueError, TypeError, AssertionError) as exc:
        if sys.argv[2] != '--prepare-models':
            raise SystemExit(f'{model} is not cached completely; run setup.sh --prepare-models') from exc
        print('Downloading:', model, flush=True)
        path = Path(snapshot_download(model, cache_dir=str(root / 'cache/huggingface/hub'),
                                      ignore_patterns=['pics/*'], max_workers=4, token=False))
        validate(path)
    print('Model ready:', model, 'revision:', path.name, flush=True)

# Check the actual baseline tokenizer/mask path without allocating a GPU.
from transformers import AutoTokenizer
from rollout import vocab_mask

tokenizer = AutoTokenizer.from_pretrained(models[0], local_files_only=True)
protected = vocab_mask.protected_ids(tokenizer)
seed = vocab_mask.mask_seed(42, 1, 'train', 0)
ids, allowed = vocab_mask.allowed_ids(tokenizer, 0.85, seed)
assert len(protected) == 58, f'unexpected protected tokens: {len(protected)}'
assert protected <= allowed and len(ids) == len(allowed)
assert vocab_mask.allowed_ids(tokenizer, 1.0, seed) is None
print(f'Vocabulary mask ready: {len(protected)} protected, {len(ids)} allowed; seed {seed}')
PY
