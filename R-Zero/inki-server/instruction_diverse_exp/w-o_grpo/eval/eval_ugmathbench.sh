#!/usr/bin/env bash
#SBATCH --job-name=solver-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=256G
#SBATCH --qos=own
#SBATCH --time=12:00:00
#SBATCH --array=0-4%1
#SBATCH --container=docker.io/library/python:3.12-bookworm
#SBATCH --export=NONE
#SBATCH --chdir=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/instruction_diverse_exp/w-o_grpo/eval
#SBATCH --output=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/instruction_diverse_exp/w-o_grpo/eval/slrum_log/ugmathbench-%A_%a.log
set -euo pipefail

# Default: pretrained model and Solver iterations 1..4, one checkpoint per array task.
# sbatch --qos=own --array=4 eval_ugmathbench.sh
# bash eval_ugmathbench.sh --dry-run 0 4    # CPU only; no response generation.
experiment=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/instruction_diverse_exp/w-o_grpo
run="$experiment/runs/section-frozen-328607"
package="$experiment/eval/ugmathbench"

export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset TORCHELASTIC_USE_AGENT_STORE ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export RZERO_CONDA_SH=/home/nas_main/youngwoo/.miniconda3/etc/profile.d/conda.sh
source "$run/runtime/conda/bin/activate"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false NCCL_SOCKET_IFNAME=eth0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_USE_DEEP_GEMM=0 VLLM_DISABLE_COMPILE_CACHE=1

if [[ ${1:-} == --dry-run ]]; then
    shift
    iterations=("$@")
    if (( ${#iterations[@]} == 0 )); then iterations=(0 1 2 3 4); fi
    exec python "$package/run_eval.py" check --run "$run" --iterations "${iterations[@]}"
fi
if (( $# != 0 )) || [[ -z ${SLURM_JOB_ID:-} ]] || [[ ! ${SLURM_ARRAY_TASK_ID:-} =~ ^([0-9]|10)$ ]]; then
    echo 'Use sbatch eval_ugmathbench.sh, or bash eval_ugmathbench.sh --dry-run [iterations].' >&2
    exit 2
fi
[[ ${CUDA_VISIBLE_DEVICES:-} == 0,1 ]] || { echo 'Expected two worker GPUs: 0,1' >&2; exit 1; }

out="$package/results/section-frozen-328607/iter$SLURM_ARRAY_TASK_ID"
mkdir -p "$out"
exec 9>"$out/.eval.lock"
flock -n 9 || { echo "Evaluation already active: $out" >&2; exit 1; }

runtime="$out/runtime/$SLURM_JOB_ID"
mkdir -p "$runtime/tmp"
short=$(mktemp -d /tmp/ugmath.XXXXXXXX)
ln -s "$runtime" "$short/r"
cleanup() {
    rm -f -- "$short/r"
    rmdir -- "$short"
}
trap cleanup EXIT
export TMPDIR="$short/r/tmp" TMP="$short/r/tmp" TEMP="$short/r/tmp"
export RAY_TMPDIR="$short/r/ray" VLLM_RPC_BASE_PATH="$short/r/tmp"
export XDG_CACHE_HOME="$runtime/cache/xdg" XDG_CONFIG_HOME="$runtime/config"
export VLLM_CACHE_ROOT="$runtime/cache/vllm" VLLM_CONFIG_ROOT="$runtime/config/vllm"
export FLASHINFER_WORKSPACE_BASE="$runtime/cache/flashinfer"
export TRITON_CACHE_DIR="$runtime/cache/triton" TORCHINDUCTOR_CACHE_DIR="$runtime/cache/inductor"
export TORCH_EXTENSIONS_DIR="$runtime/cache/extensions" TORCH_HOME="$runtime/cache/torch"

python "$package/run_eval.py" snapshot --destination "$runtime/source"
python -u "$runtime/source/run_eval.py" run --run "$run" \
    --iteration "$SLURM_ARRAY_TASK_ID" --output "$out" --workers 12
