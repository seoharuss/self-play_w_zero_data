#!/usr/bin/env bash
#SBATCH --job-name=rdiverse-4b-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=512G
#SBATCH --qos=own
#SBATCH --time=06:00:00
#SBATCH --array=0-10%1
#SBATCH --container=docker.io/library/python:3.12-bookworm
#SBATCH --export=NONE
#SBATCH --chdir=/home/nas_main/youngwoo/home/inki/r-palette/R-Diverse/inki-server
#SBATCH --output=/home/nas_main/youngwoo/home/inki/r-palette/R-Diverse/inki-server/slurm_log/eval-%j.log
# Task 0 evaluates base; tasks 1..10 evaluate their Solver. One checkpoint per job.
# Repeating the same arguments resumes saved responses. Completed targets are skipped.
# Temperature 0.7, approved by the user on 2026-11-20 to match R-Zero.
set -euo pipefail

SERVER=${RDIVERSE_SERVER_DIR:-/home/nas_main/youngwoo/home/inki/r-palette/R-Diverse/inki-server}
CONDA_SH=${RDIVERSE_CONDA_SH:-/home/nas_main/youngwoo/.miniconda3/etc/profile.d/conda.sh}
DEFAULT_RUN=rdiverse4b_full_20261118T000102_277531
usage() {
    cat <<'HELP'
Usage: sbatch eval.sh                          # base + Solver iterations 1..10
       sbatch --array=0 eval.sh                # base only (5 for iteration 5)
       sbatch --array=1-10%1 eval.sh            # Solver iterations 1..10 only
       bash eval.sh [--dry-run] [all|1..10|base] [training_run_name]
       sbatch eval.sh all <training_run_name>  # another training run
Default: all 11 models from rdiverse4b_full_20261118T000102_277531, one task at a time.
Each task gets 4 GPUs and a separate 6-hour limit. Task 0 is base.
With direct sbatch, select models with --array; omit the first script argument or use all.
Results: runs/<training_run_name>/eval/iter<N>/ or eval/base/.
HELP
}
DRY=0
case ${1:-} in
    --help|-h) usage; exit 0 ;;
    --dry-run) DRY=1; shift ;;
esac
[[ $# -le 2 ]] || { usage >&2; exit 2; }
SELECTOR=${1:-all}
RUN_NAME=${2:-$DEFAULT_RUN}
[[ "$SELECTOR" =~ ^([1-9]|10|base|all)$ ]] || { usage >&2; exit 2; }
[[ "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ ]] || { echo 'Invalid training run name' >&2; exit 2; }
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    [[ "$SLURM_ARRAY_TASK_ID" =~ ^([0-9]|10)$ ]] || { echo 'Array index must be 0..10.' >&2; exit 2; }
    TASK_SELECTOR=$SLURM_ARRAY_TASK_ID
    [[ "$TASK_SELECTOR" != 0 ]] || TASK_SELECTOR=base
    if [[ "$SELECTOR" != all ]] && { [[ ${SLURM_ARRAY_TASK_COUNT:-1} -gt 1 ]] || [[ "$SELECTOR" != "$TASK_SELECTOR" ]]; }; then
        echo 'With sbatch, select models using --array (0=base, 1..10=Solver), not a script argument.' >&2
        exit 2
    fi
    SELECTOR=$TASK_SELECTOR
elif [[ -n ${SLURM_JOB_ID:-} && "$SELECTOR" == all ]]; then
    echo 'All-model evaluation requires sbatch --array=0-10%1 eval.sh.' >&2
    exit 2
fi
RUN="$SERVER/runs/$RUN_NAME"
TRAIN_SOURCE="$RUN/source"
SOURCE="$TRAIN_SOURCE"
EVAL_ROOT="$RUN/eval"
for file in "$SOURCE/evaluate/run_solver_eval.sh" "$SOURCE/evaluate/benchmarks.py" \
            "$SOURCE/reward/verifier_client.py" "$RUN/runtime/conda/bin/activate" "$RUN/setup.sh"; do
    [[ -r "$file" ]] || { echo "Missing training-run file: $file" >&2; exit 1; }
done
case "$SELECTOR" in
    all) TARGETS=(base {1..10}); ARRAY=0-10%1 ;;
    base) TARGETS=(base); ARRAY=0 ;;
    *) TARGETS=("$SELECTOR"); ARRAY=$SELECTOR ;;
esac
printf 'SOURCE=%s\n' "$SOURCE"
for target in "${TARGETS[@]}"; do
    if [[ "$target" == base ]]; then
        MODEL=Qwen/Qwen3-4B-Base
        OUT="$RUN/eval/base"
    else
        MODEL="$RUN/checkpoints/rdiverse_iter${target}_solver_full/global_step_15/actor/huggingface"
        OUT="$RUN/eval/iter${target}"
        [[ -f "$MODEL/.export_complete" ]] || { echo "Solver export is incomplete: $MODEL" >&2; exit 1; }
    fi
    printf 'TARGET=%s\nMODEL=%s\nOUT=%s\n' "$target" "$MODEL" "$OUT"
done
if [[ "$DRY" == 1 ]]; then
    echo 'Per model: 4 GPU / 32 CPU / 512 GiB / extra / 06:00:00; 12 benchmarks, full evaluation.'
    printf 'Evaluation settings: '
    python3 - "$SOURCE/evaluate/benchmarks.py" <<'PYSET'
import re, sys
text = re.sub(r'^TEMPERATURE = [0-9.]+$', 'TEMPERATURE = 0.7', open(sys.argv[1]).read(), flags=re.M)
namespace = {'__name__':'protocol'}
exec(compile(text, sys.argv[1], 'exec'), namespace)
print(namespace['SETTINGS'])
PYSET
    printf 'Submit: sbatch --array=%q %q all %q\n' "$ARRAY" "$SERVER/eval.sh" "$RUN_NAME"
    echo 'Dry-run only: no files created, downloads, GPU work, or job submission.'
    exit 0
fi
# Prepare only small source/data files on login; all evaluation runs on workers.
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
source "$CONDA_SH"
conda activate r-self
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    python "$SERVER/eval_artifacts.py" prepare "$RUN" --server "$SERVER"
    sbatch --parsable --array="$ARRAY" "$EVAL_ROOT/driver.sh" all "$RUN_NAME" | tee -a "$EVAL_ROOT/job-ids.txt"
    exit 0
fi
# Direct sbatch also supports one-time preparation. Array tasks share a preparation lock.
if [[ ! -f "$EVAL_ROOT/provenance.json" ]]; then
    python "$SERVER/eval_artifacts.py" prepare "$RUN" --server "$SERVER"
fi
SOURCE="$EVAL_ROOT/source"
ARTIFACTS="$EVAL_ROOT/eval_artifacts.py"
python "$ARTIFACTS" verify-source "$RUN"

# GPU work is worker-only. The evaluation snapshot pins the approved temperature 0.7.
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
source "$CONDA_SH"
conda activate r-self
export RDIVERSE_SERVER_DIR="$SERVER" RDIVERSE_CONDA_SH="$CONDA_SH"
export RDIVERSE_SHARED_SERVER="$(dirname -- "$(dirname -- "$SERVER")")/R-Zero/inki-server"
export RDIVERSE_RECIPE_DIR="$SOURCE"
export RZERO_VENV="$RUN/runtime/conda"
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset TORCHELASTIC_USE_AGENT_STORE ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
unset PYTHONPATH PYTORCH_CUDA_ALLOC_CONF TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
[[ ${CUDA_VISIBLE_DEVICES:-} == 0,1,2,3 ]] || { echo 'Expected four worker GPUs: 0,1,2,3' >&2; exit 1; }
[[ ${SLURM_CPUS_PER_GPU:-0} -ge 8 ]] || { echo 'At least 8 CPUs/GPU required' >&2; exit 1; }
for cmd in gcc g++ curl timeout flock vllm; do command -v "$cmd" >/dev/null; done

mkdir -p "$OUT"
exec 8>"$OUT/.eval.lock"
flock -n 8 || { echo "Evaluation is already active: $OUT" >&2; exit 1; }
if python "$ARTIFACTS" check "$RUN" --target "$SELECTOR"; then
    python "$ARTIFACTS" report "$RUN"
    echo "Already validated: $OUT"
    exit 0
fi
RUNTIME="$OUT/runtime/$SLURM_JOB_ID"
mkdir -p "$RUNTIME/tmp"
# Keep Unix socket paths short while storing actual runtime files on NAS.
# Ordinary symlinks are compatible with the verifier's tool sandbox.
SHORT_DIR=$(mktemp -d /tmp/rde.XXXXXXXX)
ln -s "$RUNTIME" "$SHORT_DIR/r"
export TMPDIR="$SHORT_DIR/r/tmp" TMP="$SHORT_DIR/r/tmp" TEMP="$SHORT_DIR/r/tmp"
export RAY_TMPDIR="$SHORT_DIR/r/ray" VLLM_RPC_BASE_PATH="$SHORT_DIR/r/tmp"
export RZERO_VERIFIER_PID_DIR="$RAY_TMPDIR/verifier_pids"
cleanup() {
    local status=$?
    trap - EXIT
    bash "$SOURCE/verifier_service/stop.sh" || true
    rm -f -- "$SHORT_DIR/r"
    rmdir -- "$SHORT_DIR" || true
    python "$ARTIFACTS" report "$RUN" || true
    exit "$status"
}
trap cleanup EXIT
export RZERO_CACHE_ROOT="$RUNTIME/cache"
export XDG_CACHE_HOME="$RZERO_CACHE_ROOT/xdg" XDG_CONFIG_HOME="$RUNTIME/config"
export TRITON_CACHE_DIR="$RZERO_CACHE_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$RZERO_CACHE_ROOT/inductor"
export VLLM_CACHE_ROOT="$RZERO_CACHE_ROOT/vllm" VLLM_CONFIG_ROOT="$RUNTIME/config/vllm"
export FLASHINFER_WORKSPACE_BASE="$RZERO_CACHE_ROOT/flashinfer"
export PYTORCH_KERNEL_CACHE_PATH="$RZERO_CACHE_ROOT/kernels" TORCH_EXTENSIONS_DIR="$RZERO_CACHE_ROOT/extensions"
export TORCH_HOME="$RZERO_CACHE_ROOT/torch"
export HF_HOME="$RDIVERSE_SHARED_SERVER/cache/huggingface" HF_HUB_CACHE="$RDIVERSE_SHARED_SERVER/cache/huggingface/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false NCCL_SOCKET_IFNAME=eth0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0
export EVAL_GPUS=0,1,2,3 SOLV_DP_TOTAL=4 DATA_DIR="$SOURCE/benchmarks/data"
export RZERO_VERIFIER_MODEL=Nanbeige/CoSineVerifier-Tool-4B
printf 'JOB=%s EVALUATION=%s\n' "$SLURM_JOB_ID" "$SELECTOR"

# Checks only: packages/models were installed and downloaded before training.
bash "$RUN/setup.sh" --check
python - "$SOURCE" "$MODEL" <<'PY'
import asyncio
import json
import sys
from pathlib import Path
import pyarrow.parquet as pq
import torch

assert torch.cuda.device_count() == 4, 'Four worker GPUs required'
assert all('B200' in torch.cuda.get_device_name(i) for i in range(4)), 'B200 GPUs required'
source, model = Path(sys.argv[1]), Path(sys.argv[2])
if model.is_dir():
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
        assert (model / name).is_file(), f'Missing model file: {name}'
    index = model / 'model.safetensors.index.json'
    weights = set(json.loads(index.read_text())['weight_map'].values()) if index.is_file() else {p.name for p in model.glob('*.safetensors')}
    assert weights and all((model / n).is_file() and (model / n).stat().st_size > 0 for n in weights), 'Missing model weights'
sys.path.insert(0, str(source / 'evaluate'))
from benchmarks import SAMPLES, SETTINGS
count = sum(pq.ParquetFile(source / 'benchmarks/data' / f'{ds}.parquet').metadata.num_rows * k for ds, k in SAMPLES.items())
print(f'Evaluation settings: {SETTINGS}; expected responses: {count}')
sys.path.insert(0, str(source / 'reward'))
from verifier_client import run_python
async def check_tool():
    result = await run_python('print(2 + 2)', asyncio.Semaphore(1))
    assert result['status'] == 'Success' and result['run_result']['stdout'].strip() == '4', 'Verifier Python tool failed'
asyncio.run(check_tool())
print('GPU layout, model files, benchmark files, and verifier Python tool: OK')
PY

cd "$SOURCE"
bash evaluate/run_solver_eval.sh "$MODEL" "$OUT"
python "$ARTIFACTS" validate "$RUN" --target "$SELECTOR"
echo "Complete evaluation: $OUT/summary.json"
