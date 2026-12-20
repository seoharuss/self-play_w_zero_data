#!/usr/bin/env bash
#SBATCH --job-name=rzero-section128
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=512G
#SBATCH --qos=own
#SBATCH --time=7-00:00:00
#SBATCH --container=docker.io/library/python:3.12-bookworm
#SBATCH --export=NONE
#SBATCH --chdir=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/instruction_diverse_exp
#SBATCH --output=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/instruction_diverse_exp/slrum_log/slurm-%j.log
# New: sbatch run_r-zero.sh
# Continue a stopped run from its completed stages: sbatch run_r-zero.sh --resume ORIGINAL_JOB_ID
set -euo pipefail

: "${SLURM_JOB_ID:?Submit this script with sbatch}"
experiment=$PWD
server=$(dirname "$experiment")
qos=${SLURM_JOB_QOS:-}
if [[ -z $qos ]]; then qos=$(squeue -h -j "$SLURM_JOB_ID" -o %q); fi
case "${qos//[[:space:]]/}" in
    own|*-own) ;;
    *) echo "Expected --qos=own, got $qos" >&2; exit 1 ;;
esac
[[ ${CUDA_VISIBLE_DEVICES:-} == 0,1,2,3 ]] || { echo 'Expected four allocated GPUs (0,1,2,3)' >&2; exit 1; }

if [[ $# == 0 ]]; then
    run="$experiment/runs/section-rzero-$SLURM_JOB_ID"
    mkdir -p "$experiment/runs"
    mkdir "$run"
elif [[ $# == 2 && $1 == --resume && $2 =~ ^[0-9]+$ ]]; then
    run="$experiment/runs/section-rzero-$2"
    frozen_driver="$run/source/inki-server/instruction_diverse_exp/run_r-zero.sh"
    [[ -f "$frozen_driver" ]] || { echo "Missing run snapshot: $run/source" >&2; exit 1; }
    if [[ ! "$0" -ef "$frozen_driver" ]]; then
        exec bash "$frozen_driver" --resume "$2"
    fi
else
    echo 'Usage: sbatch run_r-zero.sh [--resume ORIGINAL_JOB_ID]' >&2
    exit 2
fi
exec 9>"$run/.run.lock"
flock -n 9 || { echo "Run is active: $run" >&2; exit 1; }
echo "RUN=$run SLURM_JOB_ID=$SLURM_JOB_ID"

if [[ $# == 0 ]]; then
    repo=$(git -C "$experiment" rev-parse --show-toplevel)
    commit=$(git -C "$repo" rev-parse HEAD)
    staging="$run/source.tmp"
    dest="$staging/inki-server/instruction_diverse_exp"
    helpers="$staging/inki-server/question_validity_inference"
    mkdir -p "$dest" "$helpers"
    git -C "$repo" archive "$commit:R-Zero" -- \
        run_rzero.sh challenger_train.sh solver_train.sh grpo_stage.sh env_prelude.sh \
        cleanup_between_phases.sh wait_gpu_free.sh reward vllm_service verifier_service \
        question_gen question_filter evaluate benchmarks | tar -x -C "$staging"
    cp "$experiment"/{change_r-zero_instruction.py,section_selfplay.py,section_selfplay.patch,topics.jsonl,experiment.py,instructions.py} "$dest/"
    cp "$server/question_validity_inference"/{common.py,models.qwen3-4b-instruct-2507.lock.json} "$helpers/"
    cp "$0" "$dest/run_r-zero.sh"
    patch --batch --forward --fuzz=0 -d "$staging" -p1 < "$dest/section_selfplay.patch"
    printf '%s\n' "$commit" > "$staging/source-commit.txt"
    mv "$staging" "$run/source"
fi

unset PYTHONPATH RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset TORCHELASTIC_USE_AGENT_STORE ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export RZERO_CONDA_SH=/home/nas_main/youngwoo/.miniconda3/etc/profile.d/conda.sh
source "$RZERO_CONDA_SH"
conda activate r-self
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false NCCL_SOCKET_IFNAME=eth0
export OUT_ROOT="$run/outputs" CKPT_ROOT="$run/checkpoints"
export SECTION_EXPERIMENT="$run/source/inki-server/instruction_diverse_exp" SECTION_SEED=42
export PYTHONPATH="$SECTION_EXPERIMENT"
model_lock="$run/source/inki-server/question_validity_inference/models.qwen3-4b-instruct-2507.lock.json"
BASE_MODEL=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["qwen3-4b-instruct-2507"]["path"])' "$model_lock")
export BASE_MODEL
[[ -s "$BASE_MODEL/config.json" ]] || { echo "Missing pinned Qwen model: $BASE_MODEL" >&2; exit 1; }

export HF_HOME="$server/cache/huggingface" HF_HUB_CACHE="$server/cache/huggingface/hub"
export HF_DATASETS_CACHE="$run/runtime/cache/datasets"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export RZERO_VENV="$run/runtime/conda" RZERO_CACHE_ROOT="$run/runtime/cache"
mkdir -p "$RZERO_VENV/bin" "$run/runtime/tmp" "$OUT_ROOT" "$CKPT_ROOT"
printf '%s\n' 'source "$RZERO_CONDA_SH"' 'conda activate r-self' > "$RZERO_VENV/bin/activate"
short=$(mktemp -d /tmp/rzsec.XXXXXXXX)
ln -s "$run/runtime" "$short/r"
export TMPDIR="$short/r/tmp" TEMP="$short/r/tmp" TMP="$short/r/tmp"
export RAY_TMPDIR="$short/r/ray" VLLM_RPC_BASE_PATH="$short/r/tmp"
export FLASHINFER_WORKSPACE_BASE="$RZERO_CACHE_ROOT/flashinfer"
export XDG_CACHE_HOME="$RZERO_CACHE_ROOT/xdg" XDG_CONFIG_HOME="$run/runtime/config"
export TORCH_HOME="$RZERO_CACHE_ROOT/torch" TORCH_EXTENSIONS_DIR="$RZERO_CACHE_ROOT/extensions"
export VLLM_CONFIG_ROOT="$run/runtime/config/vllm"
export WANDB_MODE=offline WANDB_DIR="$OUT_ROOT" RZERO_WANDB_PROJECT=r-zero
export WANDB_CACHE_DIR="$RZERO_CACHE_ROOT/wandb" WANDB_CONFIG_DIR="$run/runtime/config/wandb"

export RZERO_GPUS=0,1,2,3 RZERO_CHAL_TRAIN_GPUS=0,1 RZERO_REWARD_GPUS="2 3"
export RZERO_GEN_GPUS="0 1 2 3" RZERO_SOLVER_TRAIN_GPUS=0,1,2,3 RZERO_SOLVER_VERIFIER_GPUS=3
export RZERO_VERIFIER_MODEL=Nanbeige/CoSineVerifier-Tool-4B
# Both GRPO stages use the R-Zero generation budget. The vLLM context window is 32768.
export RZERO_FREE_CACHE=True RZERO_EXTRA_HYDRA="actor_rollout_ref.rollout.max_model_len=32768 data.max_response_length=4096"
export SMOKE=0 RZERO_NITER=10 RZERO_START_ITER=1 RZERO_SKIP_PER_ITER_EVAL=1
cd "$run/source"
exec bash run_rzero.sh
