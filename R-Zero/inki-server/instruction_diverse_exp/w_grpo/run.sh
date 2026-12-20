#!/usr/bin/env bash
#SBATCH --job-name=rz-v1-topics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=320G
#SBATCH --qos=own
#SBATCH --time=12:00:00
#SBATCH --array=0-1%1
#SBATCH --container=docker.io/library/python:3.12-bookworm
#SBATCH --export=NONE
#SBATCH --chdir=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/instruction_diverse_exp
#SBATCH --output=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/instruction_diverse_exp/slurm-%A_%a.log
set -euo pipefail

mode=${1:-full}
seed=${2:-42}
[[ $# -le 2 && $mode =~ ^(full|smoke)$ && $seed =~ ^[0-9]+$ ]] || {
    echo "Usage: sbatch experiment.sbatch [full|smoke] [topic_seed]" >&2; exit 2;
}
: "${SLURM_ARRAY_JOB_ID:?submit this file with sbatch}"
qos=${SLURM_JOB_QOS:-}
if [[ -z $qos ]]; then
    qos=$(squeue -h -j "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" -o %q)
fi
case "${qos//[[:space:]]/}" in
    own|*-own) ;;
    *) echo "This experiment requires --qos=own (received $qos)" >&2; exit 1 ;;
esac
[[ ${CUDA_VISIBLE_DEVICES:-} == 0,1 && ${SLURM_ARRAY_TASK_ID:-} =~ ^[01]$ ]] || {
    echo "Expected an array task 0 or 1 with two allocated GPUs" >&2; exit 1;
}
topics=(area section)
condition=${topics[SLURM_ARRAY_TASK_ID]}
experiment=$PWD
server=$(dirname "$experiment")
campaign="$experiment/runs/$mode-$SLURM_ARRAY_JOB_ID"
source_dir="$campaign/source"
run="$campaign/$condition"
mkdir -p "$campaign"
mkdir "$run"  # A second attempt must have its own Slurm submission ID.
echo "RUN=$run CONDITION=$condition MODE=$mode SEED=$seed"

unset PYTHONPATH RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset TORCHELASTIC_USE_AGENT_STORE ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false NCCL_SOCKET_IFNAME=eth0
export HF_HOME="$server/cache/huggingface" HF_HUB_CACHE="$server/cache/huggingface/hub"
export HF_DATASETS_CACHE="$run/runtime/cache/datasets"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export RZERO_CONDA_SH=/home/nas_main/youngwoo/.miniconda3/etc/profile.d/conda.sh
source "$RZERO_CONDA_SH"
conda activate r-self

# Freeze both arms against the same baseline commit and the same untracked experiment inputs.
(
    flock -x 9
    if [[ ! -d $source_dir ]]; then
        staging=$(mktemp -d "$campaign/.source.XXXXXXXX")
        repo=$(git -C "$experiment" rev-parse --show-toplevel)
        commit=$(git -C "$repo" rev-parse HEAD)
        git -C "$repo" archive "$commit:R-Zero" -- \
            challenger_train.sh grpo_stage.sh env_prelude.sh cleanup_between_phases.sh wait_gpu_free.sh \
            reward vllm_service verifier_service | tar -x -C "$staging"
        dest="$staging/inki-server/instruction_diverse_exp"
        helpers="$staging/inki-server/question_validity_inference"
        mkdir -p "$dest" "$helpers"
        cp "$experiment"/{experiment.py,instructions.py,topics.jsonl} "$dest/"
        cp "$server/question_validity_inference"/{common.py,models.qwen3-4b-instruct-2507.lock.json} "$helpers/"
        cp "$0" "$dest/experiment.sbatch"
        printf '%s\n' "$commit" > "$staging/source-commit.txt"
        (cd "$dest" && python -c 'from experiment import configure_snapshot; configure_snapshot()')
        mv "$staging" "$source_dir"
    fi
) 9>"$campaign/.snapshot.lock"
driver="$source_dir/inki-server/instruction_diverse_exp/experiment.py"
options=()
if [[ $mode == smoke ]]; then
    options+=(--smoke)
fi
python "$driver" prepare "$run" "$condition" --seed "$seed" "${options[@]}"
read -r model steps batch mini < <(python - "$run/manifest.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    m = json.load(stream)
print(m["model_path"], m["steps"], m["batch_size"], m["minibatch"])
PY
)

# The two reward services run successively on device 1. Ray sees only device 0.
export RZERO_GPUS=0,1 RZERO_CHAL_TRAIN_GPUS=0 RZERO_REWARD_GPUS=1
export RZERO_EXTRA_HYDRA="actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 data.max_response_length=8192"
export RZERO_FREE_CACHE=True
export RZERO_VERIFIER_MODEL=Nanbeige/CoSineVerifier-Tool-4B
export RZERO_VENV="$run/runtime/conda" RZERO_CACHE_ROOT="$run/runtime/cache"
mkdir -p "$RZERO_VENV/bin" "$run/runtime/tmp"
printf '%s\n' 'source "$RZERO_CONDA_SH"' 'conda activate r-self' > "$RZERO_VENV/bin/activate"
short=$(mktemp -d /tmp/rzv1.XXXXXXXX)
ln -s "$run/runtime" "$short/r"
export TMPDIR="$short/r/tmp" TEMP="$short/r/tmp" TMP="$short/r/tmp"
export RAY_TMPDIR="$short/r/ray" VLLM_RPC_BASE_PATH="$short/r/tmp"
export FLASHINFER_WORKSPACE_BASE="$RZERO_CACHE_ROOT/flashinfer"
export XDG_CACHE_HOME="$RZERO_CACHE_ROOT/xdg" XDG_CONFIG_HOME="$run/runtime/config"
export TORCH_HOME="$RZERO_CACHE_ROOT/torch" TORCH_EXTENSIONS_DIR="$RZERO_CACHE_ROOT/extensions"
export VLLM_CONFIG_ROOT="$run/runtime/config/vllm" RZERO_TIMING_FILE="$run/logs/timing.jsonl"
export WANDB_MODE=offline WANDB_DIR="$run/logs" RZERO_WANDB_PROJECT=r-zero
export WANDB_CACHE_DIR="$RZERO_CACHE_ROOT/wandb" WANDB_CONFIG_DIR="$run/runtime/config/wandb"
cd "$run"
bash "$source_dir/challenger_train.sh" "$model" "$model" "v1_$condition" "$run/logs" \
    "$run/checkpoints" "$steps" "$batch" "$mini"
python "$driver" collect "$run"
cat "$run/summary.json"
if [[ $mode == smoke ]]; then
    # Only this completed smoke's export and temporary worker caches are disposable.
    rm -rf -- "$run/checkpoints" "$run/runtime"
fi
