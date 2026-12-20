#!/usr/bin/env bash
# Reuse r-self and R-Zero's editable verl; only model preparation may download files.
set -euo pipefail
SERVER=${RQUEST_SERVER_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)}
RECIPE=${RQUEST_RECIPE_DIR:-$(dirname -- "$SERVER")}
SHARED=${RQUEST_SHARED_SERVER:-$(dirname -- "$(dirname -- "$SERVER")")/R-Zero/inki-server}
CONDA_SH=${RQUEST_CONDA_SH:-/home/nas_main/youngwoo/.miniconda3/etc/profile.d/conda.sh}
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
from question_filter.upload_to_parquet import TERRA_REPO, TERRA_REVISION, check_terra_row, load_terra_train
models = ('Qwen/Qwen3-4B-Base', 'Nanbeige/CoSineVerifier-Tool-4B',
          'jinyuan222/R-Quest-Qwen3-4B-Validity-RL')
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

# Use exactly the train file and revision consumed by the baseline, not a datasets cache.
from huggingface_hub import hf_hub_download
kwargs = dict(repo_id=TERRA_REPO, filename='train.jsonl', repo_type='dataset',
              revision=TERRA_REVISION, token=False)
try:
    replay_path = hf_hub_download(**kwargs, local_files_only=True)
except (OSError, ValueError) as exc:
    if sys.argv[2] != '--prepare-models':
        raise SystemExit('Terra train split is missing; run setup.sh --prepare-models') from exc
    print('Downloading Terra train split:', TERRA_REPO, TERRA_REVISION, flush=True)
    replay_path = hf_hub_download(**kwargs)
with open(replay_path, encoding='utf-8') as fh:
    rows = [json.loads(line) for line in fh if line.strip()]
assert len(rows) == 1943, f'unexpected Terra train row count: {len(rows)}'
for row in rows:
    check_terra_row(row)
# --check runs in offline mode: verify the actual training loader resolves this cache too.
if sys.argv[2] == '--check':
    assert load_terra_train() == rows, 'training loader resolves a different Terra train split'
print('Terra ready:', len(rows), 'validated train rows; revision:', TERRA_REVISION, flush=True)

PY
