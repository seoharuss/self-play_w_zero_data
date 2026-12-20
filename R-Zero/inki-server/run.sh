#!/usr/bin/env bash
#SBATCH --job-name=rzero-4b-full
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=512G
#SBATCH --qos=own
#SBATCH --time=30:00:00
#SBATCH --container=docker.io/library/python:3.12-bookworm
#SBATCH --export=NONE
#SBATCH --chdir=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server
#SBATCH --output=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/slurm_log/slurm-%j.log
# sbatch run.sh: full run, including model download and worker checks.
# bash run.sh [--dry-run] [--resume] [full|smoke] [run_name]: submit from login.
set -euo pipefail

SERVER=${RZERO_SERVER_DIR:-/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server}
CONDA_SH=${RZERO_CONDA_SH:-/home/nas_main/youngwoo/.miniconda3/etc/profile.d/conda.sh}

create_or_resume() {
    if [[ "$RESUME" == 1 ]]; then
        [[ -f "$RUN/mode" && $(cat "$RUN/mode") == "$MODE" && -d "$RUN/source" && -f "$RUN/driver.sh" && -f "$RUN/setup.sh" ]] || {
            echo 'Missing run snapshot or mode mismatch; cannot resume.' >&2; exit 1;
        }
        return
    fi
    mkdir -p "$SERVER/runs"
    mkdir "$RUN"  # Refuse existing names; do not mix checkpoints from different runs.
    printf '%s\n' "$MODE" > "$RUN/mode"
    python - "$(dirname -- "$SERVER")" "$RUN/source" <<'PY'
import shutil
import sys
from pathlib import Path

shutil.copytree(sys.argv[1], sys.argv[2], ignore=shutil.ignore_patterns(
    'inki-server', '.git', '__pycache__', '.pytest_cache', 'outputs', 'checkpoints', 'wandb'))
# User-selected response caps (2026-11-25). Change only a NEW run's snapshot;
# resumed runs keep their original source and driver. Stage overrides come after
# grpo_stage.sh's shared defaults, so the last Hydra value takes effect.
snapshot = Path(sys.argv[2])
replacements = {
    "challenger_train.sh": [
        ("data.max_prompt_length=2048", "data.max_prompt_length=2048 data.max_response_length=8192"),
    ],
    "solver_train.sh": [
        ("data.max_prompt_length=4096", "data.max_prompt_length=4096 data.max_response_length=12288"),
    ],
    "question_gen/question_generate.py": [("max_tokens=4096", "max_tokens=8192")],
    "question_filter/evaluate.py": [("max_tokens=4096", "max_tokens=12288")],
    "vllm_service/start_vllm_server.py": [("max_tokens=4096", "max_tokens=12288")],
    "README.md": [
        ("| Max prompt / response tokens | 2048 / 4096 | 4096 / 4096 |",
         "| Max prompt / response tokens | 2048 / 8192 | 4096 / 12288 |"),
        ("### Challenger reward",
         "Inki server setting (2026-11-25): these response caps also apply to Challenger\n"
         "question generation and Solver answers for Challenger rewards and band filtering.\n"
         "Benchmark evaluation has its own response cap.\n\n### Challenger reward"),
        ("| Iterations | 3 to 4 reported | 5 | 10 |",
         "| Iterations | 3 to 4 reported | 5 | 10 |\n"
         "| Response cap, Challenger / Solver | not stated | 4096 / 4096 | 8192 / 12288 (Inki server) |"),
    ],
}
updated = {}
for relative, edits in replacements.items():
    path = snapshot / relative
    content = path.read_text()
    for old, new in edits:
        if content.count(old) != 1:
            raise SystemExit(f"Cannot apply response cap: expected one {old!r} in {relative}")
        content = content.replace(old, new, 1)
    updated[path] = content
for path, content in updated.items():
    path.write_text(content)
print("[snapshot] Max response tokens: Challenger=8192; Solver=12288 (training/reward/filter)")
PY
    git -C "$SERVER" rev-parse HEAD > "$RUN/source-commit.txt"
    cp -- "${BASH_SOURCE[0]}" "$RUN/driver.sh"
    cp -- "$SERVER/setup.sh" "$RUN/setup.sh"
}

if [[ ${1:-} == --worker ]]; then
    [[ $# == 4 && -n ${SLURM_JOB_ID:-} ]] || { echo 'Invalid worker invocation' >&2; exit 2; }
    SERVER=$2 NAME=$3 CONDA_SH=$4
    [[ "$NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ ]] || exit 2
    RUN="$SERVER/runs/$NAME"
    MODE=$(cat "$RUN/mode")
else
    DRY=0 RESUME=0
    while [[ ${1:-} == --* ]]; do
        case $1 in
            --dry-run) DRY=1 ;;
            --resume) RESUME=1 ;;
            *) echo "Unknown option: $1" >&2; exit 2 ;;
        esac
        shift
    done
    MODE=${1:-full}
    [[ $# -le 2 && "$MODE" =~ ^(smoke|full)$ ]] || {
        echo 'Usage: bash run.sh [--dry-run] [--resume] [full|smoke] [run_name]' >&2; exit 2;
    }
    [[ "$RESUME" == 0 || $# == 2 ]] || { echo '--resume requires an existing run_name' >&2; exit 2; }
    NAME=${2:-rzero4b_${MODE}_$(date -u +%Y%m%dT%H%M%S)_${SLURM_JOB_ID:-submit}}
    [[ "$NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ ]] || { echo 'Invalid run_name' >&2; exit 2; }
    RUN="$SERVER/runs/$NAME"
    LIMIT=30:00:00
    [[ "$MODE" == full ]] || LIMIT=01:00:00
    CMD=(sbatch --parsable --job-name="rz4b-$MODE" --time="$LIMIT" --chdir="$RUN"
        --output="$RUN/slurm-%j.log" "$RUN/driver.sh" --worker "$SERVER" "$NAME" "$CONDA_SH")
    if [[ "$DRY" == 1 ]]; then
        [[ -z ${SLURM_JOB_ID:-} ]] || { echo '--dry-run is for login, without sbatch.' >&2; exit 2; }
        printf 'Mode: %s; resume: %s; 4 GPU / 32 CPU / 512 GiB / own / %s\n' "$MODE" "$RESUME" "$LIMIT"
        printf 'Run directory: %s\nCommand: ' "$RUN"
        printf '%q ' "${CMD[@]}"; printf '\n'
        if [[ "$RESUME" == 0 ]]; then
            echo 'New snapshot: Challenger max response=8192; Solver max response=12288 (training/reward/filter).'
        else
            echo 'Resume: response caps are preserved from the existing source/driver snapshot.'
        fi
        echo 'Worker: GPU/compiler/tool checks -> prepare HF models -> training with online WandB.'
        echo 'WandB: https://forge.coreweave.com/wandb/seoharuss-kaist/r-zero'
        echo 'Dry-run only: no download, snapshot, or job submission.'
        exit 0
    fi
    source "$CONDA_SH"
    conda activate r-self
    export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
    if [[ -z ${SLURM_JOB_ID:-} ]]; then
        bash "$SERVER/setup.sh" --check-packages
        create_or_resume
        "${CMD[@]}" | tee -a "$RUN/job-ids.txt"
        exit 0
    fi
    # Direct sbatch: freeze the working tree when this worker starts.
    [[ "$RESUME" == 0 ]] || { echo 'Resume from login: bash run.sh --resume full RUN_NAME' >&2; exit 2; }
    create_or_resume
fi

# From here on, only the allocated worker may proceed.
[[ -n ${SLURM_JOB_ID:-} && "$MODE" =~ ^(smoke|full)$ && -d "$RUN/source" ]] || exit 2
source "$CONDA_SH"
conda activate r-self
export RZERO_SERVER_DIR="$SERVER" RZERO_CONDA_SH="$CONDA_SH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
exec 8>"$RUN/.run.lock"
flock -n 8 || { echo 'This run is already active' >&2; exit 1; }
printf 'RUN=%s MODE=%s JOB=%s\n' "$RUN" "$MODE" "$SLURM_JOB_ID"
echo 'Training uses the source snapshot; benchmark evaluation is a separate job.'
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset TORCHELASTIC_USE_AGENT_STORE PYTHONPATH PYTORCH_CUDA_ALLOC_CONF TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
# NVIDIA B200: preserve CUDA_VISIBLE_DEVICES and remove conflicting AMD variables.
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES

mkdir -p "$RUN/runtime/tmp" "$RUN/runtime/conda/bin" "$RUN/outputs" "$RUN/checkpoints"
# Short AF_UNIX paths to NAS. Ordinary symlinks also work inside the tool sandbox;
# /proc/<pid>/fd aliases fail its chdir after confinement. /tmp holds only this alias.
SHORT=$(mktemp -d /tmp/rz.XXXXXXXX)
ln -s "$RUN/runtime" "$SHORT/r"
SHORT="$SHORT/r"
export TMPDIR="$SHORT/tmp" TMP="$SHORT/tmp" TEMP="$SHORT/tmp"
export RAY_TMPDIR="$SHORT/ray" VLLM_RPC_BASE_PATH="$SHORT/tmp"
export RZERO_CACHE_ROOT="$RUN/runtime/cache"
export FLASHINFER_WORKSPACE_BASE="$RZERO_CACHE_ROOT/flashinfer"
export XDG_CACHE_HOME="$RZERO_CACHE_ROOT/xdg" XDG_CONFIG_HOME="$RUN/runtime/config"
export TRITON_CACHE_DIR="$RZERO_CACHE_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$RZERO_CACHE_ROOT/inductor"
export VLLM_CACHE_ROOT="$RZERO_CACHE_ROOT/vllm" VLLM_CONFIG_ROOT="$RUN/runtime/config/vllm"
export PYTORCH_KERNEL_CACHE_PATH="$RZERO_CACHE_ROOT/kernels" TORCH_EXTENSIONS_DIR="$RZERO_CACHE_ROOT/extensions"
export TORCH_HOME="$RZERO_CACHE_ROOT/torch"
export HF_HOME="$SERVER/cache/huggingface" HF_HUB_CACHE="$SERVER/cache/huggingface/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OUT_ROOT="$RUN/outputs" CKPT_ROOT="$RUN/checkpoints"
export WANDB_MODE=online WANDB_DIR="$OUT_ROOT" WANDB_CACHE_DIR="$RUN/runtime/wandb/cache"
export WANDB_CONFIG_DIR="$RUN/runtime/wandb/config" WANDB_DATA_DIR="$RUN/runtime/wandb/data"
# The dashboard is on Forge; this credential uses the compatible W&B API host.
export WANDB_BASE_URL=https://api.wandb.ai WANDB_APP_URL=https://forge.coreweave.com/wandb
export WANDB_ENTITY=seoharuss-kaist RZERO_WANDB_PROJECT=r-zero
export NETRC=/home/nas_main/youngwoo/home/inki/cache/wandb/netrc
[[ -r "$NETRC" ]] || { echo "WandB credential file is not readable: $NETRC" >&2; exit 1; }
# grpo_stage.sh requires the key in the environment even when the SDK can use NETRC.
# Keep the key out of shell traces and the saved runtime env file.
_wandb_trace=$-
{ set +x; } 2>/dev/null
WANDB_API_KEY=$(python - <<'PY'
import netrc
import os
from urllib.parse import urlsplit

try:
    auth = netrc.netrc(os.environ["NETRC"]).authenticators(urlsplit(os.environ["WANDB_BASE_URL"]).hostname)
except (OSError, netrc.NetrcParseError):
    raise SystemExit("Cannot parse the WandB credential file") from None
if not auth or not auth[2]:
    raise SystemExit("No API key for WANDB_BASE_URL in the WandB credential file")
print(auth[2], end="")
PY
)
export WANDB_API_KEY
[[ $_wandb_trace != *x* ]] || set -x
unset _wandb_trace
export RZERO_ENV_FILE="$RUN/runtime/wandb.env"
printf 'WANDB_MODE=online\n' > "$RZERO_ENV_FILE"
export RZERO_VENV="$RUN/runtime/conda"
cat > "$RZERO_VENV/bin/activate" <<'SH'
source "$RZERO_CONDA_SH"
conda activate r-self
SH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false NCCL_SOCKET_IFNAME=eth0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0
export RZERO_NITER=10 RZERO_START_ITER=1 RZERO_SKIP_PER_ITER_EVAL=1
unset RZERO_EXTRA_HYDRA
export SMOKE=0
[[ "$MODE" == full ]] || export SMOKE=1

[[ ${CUDA_VISIBLE_DEVICES:-} == 0,1,2,3 ]] || {
    echo "Expected Slurm's four local GPUs 0,1,2,3; refusing to remap them." >&2; exit 1;
}
[[ ${SLURM_CPUS_PER_GPU:-0} -ge 8 ]] || { echo 'At least 8 CPUs/GPU required.' >&2; exit 1; }
for cmd in gcc g++ curl timeout torchrun; do command -v "$cmd" >/dev/null; done
bash "$RUN/setup.sh" --check-packages
python -m pip check
python - "$RUN/source" "$MODE" "$RUN" <<'PY'
import asyncio
import shutil
import sys
from pathlib import Path
free_gib = shutil.disk_usage(sys.argv[3]).free / 2**30
minimum = 250 if sys.argv[2] == 'full' else 50
print(f'NAS free: {free_gib:.1f} GiB; minimum: {minimum} GiB (filesystem free space, not user quota)')
assert free_gib >= minimum, 'Not enough space for models, checkpoints and exports'
sys.path.insert(0, str(Path(sys.argv[1]) / 'reward'))
from verifier_client import run_python, run_tool
async def check_tools():
    sem = asyncio.Semaphore(1)
    result = await run_python('print(2 + 2)', sem)
    assert result['status'] == 'Success' and result['run_result']['stdout'].strip() == '4', result
    result = await run_tool({'name': 'unit_conversion', 'arguments': {'value': 1, 'source_unit': 'km', 'target_unit': 'm'}}, sem)
    assert result['status'] == 'Success' and result['run_result']['exit_success'], result
asyncio.run(check_tools())
print('Verifier Python/unit-conversion tools: OK')
PY

# A tiny correctness check on the worker; no model training or benchmark here.
cat > "$RUN/runtime/preflight.py" <<'PY'
import os
from datetime import timedelta
import torch
import torch.distributed as dist
import triton
import triton.language as tl
from flash_attn import flash_attn_func

@triton.jit
def add_one(src, dst, N: tl.constexpr):
    i = tl.arange(0, N)
    tl.store(dst + i, tl.load(src + i) + 1)

rank = int(os.environ['LOCAL_RANK'])
assert int(os.environ['WORLD_SIZE']) == 4
torch.cuda.set_device(rank)
assert torch.cuda.device_count() == 4
assert 'B200' in torch.cuda.get_device_name(rank)
dist.init_process_group('nccl', timeout=timedelta(seconds=240))
try:
    x = torch.tensor([rank + 1.0], device=f'cuda:{rank}')
    dist.all_reduce(x)
    assert x.item() == 10.0
    q = torch.randn(1, 32, 2, 64, device=f'cuda:{rank}', dtype=torch.bfloat16, requires_grad=True)
    out = flash_attn_func(q, q, q, causal=True)
    out.float().sum().backward()
    assert torch.isfinite(out).all() and torch.isfinite(q.grad).all()
    if rank == 0:
        import vllm._C
        src = torch.arange(128, dtype=torch.float32, device='cuda:0')
        dst = torch.empty_like(src)
        add_one[(1,)](src, dst, N=128)
        torch.testing.assert_close(dst, src + 1)
    dist.barrier()
    print(f'[preflight rank={rank}] B200 / NCCL / FlashAttention forward-backward: OK', flush=True)
    if rank == 0:
        print('[preflight] vLLM binary / Triton JIT: OK', flush=True)
finally:
    dist.destroy_process_group()
PY
timeout 300 torchrun --standalone --nnodes=1 --nproc_per_node=4 --max_restarts=0 "$RUN/runtime/preflight.py"

# Public HF models: reuse complete cache, download missing files before going offline.
bash "$RUN/setup.sh" --prepare-models
echo '[ready] Models and worker checks passed; starting the requested training mode.'
cd "$RUN/source"
# Keep the job attached until all training stages finish.
bash launchers/launch_rzero_4b.sh
