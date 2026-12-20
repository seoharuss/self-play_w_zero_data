#!/usr/bin/env bash
#SBATCH --job-name=wo_grpo
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=512G
#SBATCH --qos=own
#SBATCH --time=4-00:00:00
#SBATCH --container=docker.io/library/python:3.12-bookworm
#SBATCH --export=NONE
#SBATCH --chdir=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/instruction_diverse_exp/w-o_grpo
#SBATCH --output=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/instruction_diverse_exp/w-o_grpo/slrum_log/slurm-%j.log
# Submit a new run with sbatch run_r-zero.sh.
# Resume with sbatch run_r-zero.sh --resume ORIGINAL_JOB_ID.
# CPU preflight runs with bash run_r-zero.sh --dry-run.
set -euo pipefail

experiment=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/instruction_diverse_exp/w-o_grpo
server=$(dirname "$(dirname "$experiment")")
baseline_commit=f11b0fe4a26aaae4c10bc30e4bbb18c7e15dedc6
export RZERO_CONDA_SH=/home/nas_main/youngwoo/.miniconda3/etc/profile.d/conda.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset TORCHELASTIC_USE_AGENT_STORE ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
source "$RZERO_CONDA_SH"
conda activate r-self
export HF_HOME="$server/cache/huggingface" HF_HUB_CACHE="$server/cache/huggingface/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false NCCL_SOCKET_IFNAME=eth0

if [[ $# == 1 && $1 == --dry-run ]]; then
    exec python "$experiment/frozen_selfplay.py" preflight
fi
: "${SLURM_JOB_ID:?Submit training with sbatch}"
qos=${SLURM_JOB_QOS:-}
if [[ -z "$qos" ]]; then qos=$(squeue -h -j "$SLURM_JOB_ID" -o %q); fi
case "${qos//[[:space:]]/}" in
    own|*-own) ;;
    *) echo 'Expected --qos=own' >&2; exit 1 ;;
esac
[[ ${CUDA_VISIBLE_DEVICES:-} == 0,1,2,3 ]] || { echo 'Expected four worker GPUs (0,1,2,3)' >&2; exit 1; }

if [[ $# == 0 ]]; then
    run="$experiment/runs/section-frozen-$SLURM_JOB_ID"
    mkdir -p "$experiment/runs"
    mkdir "$run"
elif [[ $# == 2 && $1 == --resume && $2 =~ ^[0-9]+$ ]]; then
    run="$experiment/runs/section-frozen-$2"
    [[ -d "$run" ]] || { echo "Missing run directory $run" >&2; exit 1; }
    frozen_driver="$run/source/inki-server/instruction_diverse_exp/w-o_grpo/run_r-zero.sh"
    if [[ -f "$frozen_driver" && ! "$0" -ef "$frozen_driver" ]]; then
        exec bash "$frozen_driver" --resume "$2"
    fi
else
    echo 'Usage is sbatch run_r-zero.sh [--resume ORIGINAL_JOB_ID] or bash run_r-zero.sh --dry-run' >&2
    exit 2
fi
exec 9>"$run/.run.lock"
flock -n 9 || { echo "Run is already active $run" >&2; exit 1; }
printf 'RUN=%s SLURM_JOB_ID=%s\n' "$run" "$SLURM_JOB_ID"

source_dir="$run/source"
if [[ ! -d "$source_dir" ]]; then
    repo=$(git -C "$experiment" rev-parse --show-toplevel)
    commit="$baseline_commit"
    staging=$(mktemp -d "$run/source.build.XXXXXXXX")
    package="$staging/inki-server/instruction_diverse_exp/w-o_grpo"
    mkdir -p "$package"
    git -C "$repo" archive "$commit:R-Zero" -- \
        solver_train.sh grpo_stage.sh env_prelude.sh cleanup_between_phases.sh wait_gpu_free.sh \
        reward verifier_service vllm_service question_gen question_filter evaluate benchmarks | tar -x -C "$staging"
    cp "$experiment"/{frozen_selfplay.py,frozen_selfplay.patch,change_r-zero_instruction.py,topics.jsonl,models.qwen3-4b-instruct-2507.lock.json,README.md} "$package/"
    cp "$0" "$package/run_r-zero.sh"
    patch --batch --forward --fuzz=0 -d "$staging" -p1 < "$package/frozen_selfplay.patch"
    printf '%s\n' "$commit" > "$staging/source-commit.txt"
    mv "$staging" "$source_dir"
fi

package="$source_dir/inki-server/instruction_diverse_exp/w-o_grpo"
export SECTION_EXPERIMENT="$package" PYTHONPATH="$package"
export OUT_ROOT="$run/outputs" CKPT_ROOT="$run/checkpoints"
export RZERO_VENV="$run/runtime/conda" RZERO_CACHE_ROOT="$run/runtime/cache"
mkdir -p "$RZERO_VENV/bin" "$run/runtime/tmp" "$OUT_ROOT" "$CKPT_ROOT"
printf '%s\n' 'source "$RZERO_CONDA_SH"' 'conda activate r-self' > "$RZERO_VENV/bin/activate"

short=$(mktemp -d /tmp/rzfreeze.XXXXXXXX)
ln -s "$run/runtime" "$short/r"
export TMPDIR="$short/r/tmp" TEMP="$short/r/tmp" TMP="$short/r/tmp"
export RAY_TMPDIR="$short/r/ray" VLLM_RPC_BASE_PATH="$short/r/tmp"
export RZERO_VERIFIER_PID_DIR="$RAY_TMPDIR/verifier_pids"
export TRITON_CACHE_DIR="$RZERO_CACHE_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$RZERO_CACHE_ROOT/inductor"
export VLLM_CACHE_ROOT="$RZERO_CACHE_ROOT/vllm" VLLM_CONFIG_ROOT="$run/runtime/config/vllm"
export FLASHINFER_WORKSPACE_BASE="$RZERO_CACHE_ROOT/flashinfer"
export PYTORCH_KERNEL_CACHE_PATH="$RZERO_CACHE_ROOT/kernels"
export TORCH_HOME="$RZERO_CACHE_ROOT/torch" TORCH_EXTENSIONS_DIR="$RZERO_CACHE_ROOT/extensions"
export XDG_CACHE_HOME="$RZERO_CACHE_ROOT/xdg" XDG_CONFIG_HOME="$run/runtime/config"
export HF_DATASETS_CACHE="$run/runtime/cache/datasets"
export WANDB_MODE=offline WANDB_DIR="$OUT_ROOT" RZERO_WANDB_PROJECT=r-zero
export WANDB_CACHE_DIR="$RZERO_CACHE_ROOT/wandb" WANDB_CONFIG_DIR="$run/runtime/config/wandb"
export RZERO_GPUS=0,1,2,3 RZERO_GEN_GPUS="0 1 2 3" RZERO_SOLVER_TRAIN_GPUS=0,1,2,3
export RZERO_SOLVER_VERIFIER_GPUS=3 RZERO_VERIFIER_MODEL=Nanbeige/CoSineVerifier-Tool-4B
export RZERO_FREE_CACHE=True RZERO_EXTRA_HYDRA="actor_rollout_ref.rollout.max_model_len=32768"

cleanup() {
    local status=$?
    trap - EXIT
    bash "$source_dir/cleanup_between_phases.sh" frozen-exit || true
    rm -f -- "$short/r"
    rmdir -- "$short" || true
    exit "$status"
}
trap cleanup EXIT
cd "$source_dir"
source "$source_dir/env_prelude.sh"
python "$package/frozen_selfplay.py" preflight
model_lock="$package/models.qwen3-4b-instruct-2507.lock.json"
frozen_challenger=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["qwen3-4b-instruct-2507"]["path"])' "$model_lock")
previous_solver="$frozen_challenger"

for iteration in $(seq 1 10); do
    iteration_dir="$OUT_ROOT/iter${iteration}_full"
    experiment_name="iter${iteration}_solver_full"
    solver_export="$CKPT_ROOT/$experiment_name/global_step_15/actor/huggingface"
    mkdir -p "$iteration_dir/logs"
    export RZERO_TIMING_FILE="$iteration_dir/logs/timing.jsonl" RZERO_TIMING_STAGE=iteration
    started=$SECONDS
    if [[ -f "$solver_export/.export_complete" ]]; then
        echo "[frozen] iteration=$iteration completed export=$solver_export"
    else
        python "$package/frozen_selfplay.py" prepare "$iteration_dir" "$iteration" "$previous_solver"
        printf 'ITERATION=%s FROZEN_CHALLENGER=%s SOLVER_INIT=%s\n' "$iteration" "$frozen_challenger" "$previous_solver"
        bash "$source_dir/solver_train.sh" \
            "$previous_solver" "$frozen_challenger" "$experiment_name" "$iteration_dir" "$CKPT_ROOT" \
            8000 15 128 32
        [[ -f "$solver_export/.export_complete" ]] || { echo "Incomplete Solver export $solver_export" >&2; exit 1; }
        timing_record total $((SECONDS - started))
    fi
    previous_solver="$solver_export"
done
echo "[frozen] completed 10 iterations solver=$previous_solver"
