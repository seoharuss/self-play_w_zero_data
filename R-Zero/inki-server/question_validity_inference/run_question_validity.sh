#!/usr/bin/env bash
#SBATCH --job-name=rzero-question-validity
#SBATCH --partition=compute
#SBATCH --qos=own
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --container=nvcr.io/nvidia/pytorch:25.04-py3
#SBATCH --export=NONE
#SBATCH --chdir=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/question_validity_inference
#SBATCH --output=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/question_validity_inference/question-validity-%j.log
set -euo pipefail

# Edit the SBATCH lines above for resources. One job runs one model.
# For Flash-Next, set --gres=gpu:4 and --mem=512G (or override via sbatch).
# Tensor parallelism automatically uses the GPUs allocated to this job.
# New jobs use the editable instruction.py next to this script (saved in the snapshot).
QV_MODEL=qwen35-27b  # qwen35-27b | qwen36-27b | qwen38-27b | qwen38-flash-next | qwen3-4b-base
QV_OUT=""           # Empty: results/<model>_<UTC timestamp>_<job ID or PID>
QV_SEEDS=(0 1 2 3)
QV_SAMPLES_PER_SEED=640  # 4 seeds x 640 = 2,560 questions per model and thinking mode
QV_MAX_TOKENS=8192
QV_TEMPERATURE=1.0
QV_TOP_P=0.99
QV_THINKING=native  # native | on | off; CLI: -- --thinking on (or off)
QV_ENV=${QV_ENV:-/home/nas_main/youngwoo/.miniconda3/envs/r-self2}
QV_SOURCE_DIR=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/question_validity_inference
QV_MODEL_LOCK=${QV_MODEL_LOCK:-}  # Empty: models.lock.json next to the source code

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    cat <<'HELP'
Usage: sbatch [Slurm options] run_question_validity.sh [model] [new_out_dir] [-- generation options]
   or: bash run_question_validity.sh [model] [new_out_dir] [-- generation options]
       bash run_question_validity.sh --dry-run [model] [new_out_dir] [-- generation options]
       sbatch [Slurm options] run_question_validity.sh --resume <existing_out_dir>

Edit #SBATCH resource settings and QV_* generation settings at the top of this file.
One job runs one model/thinking mode, using r-self2. No LLM judge is run.
New jobs use local instruction.py; edit CHALLENGER_SYSTEM / CHALLENGER_USER there.
Defaults: seeds 0,1,2,3 x 640 = 2,560 questions; max_tokens=8192.
This job only generates Challenger questions; it does not run a Solver.
The four newer models support --thinking on/off; native keeps the template default.
For the untrained qwen3-4b-base control, use --thinking native and its own model lock.
Prepare weights on login first: python infer.py prepare --models all

27B example (defaults: 1 GPU, 128G RAM):
  sbatch run_question_validity.sh qwen35-27b results/native_8192/qwen35-27b
Flash-Next example:
  sbatch --gres=gpu:4 --mem=512G run_question_validity.sh qwen38-flash-next results/native_8192/qwen38-flash-next
Thinking on/off pair (2,560 questions each, separate output directories):
  sbatch run_question_validity.sh qwen35-27b results/thinking_on/qwen35-27b -- --thinking on
  sbatch run_question_validity.sh qwen35-27b results/thinking_off/qwen35-27b -- --thinking off
Small generation example:
  sbatch --time=01:00:00 run_question_validity.sh qwen35-27b results/smoke35 -- --seeds 0 --samples-per-seed 4

--dry-run only prints settings; it does not download, write run files, or submit.
Generation options after -- override QV_* defaults. --tp is controlled by Slurm.
Resume reuses the saved code, model lock, environment and generation settings.
HELP
    exit 0
fi

QV_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Slurm runs a spooled copy. The source directory is only used to take a snapshot.
if [[ -f "$QV_SCRIPT_DIR/runtime.py" ]]; then
    QV_DIR=$QV_SCRIPT_DIR
else
    QV_DIR=$QV_SOURCE_DIR
fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH

if [[ "${1:-}" != --run ]]; then
    QV_DRY_RUN=()
    if [[ "${1:-}" == --dry-run ]]; then
        QV_DRY_RUN=(--dry-run)
        shift
    fi
    if [[ "${1:-}" == --resume ]]; then
        [[ $# == 2 ]] || { echo 'Usage: --resume <existing_out_dir>; no setting overrides.' >&2; exit 1; }
        QV_PREPARE=(--out "$2" --resume)
    else
        if [[ $# -gt 0 && "$1" != -- ]]; then QV_MODEL=$1; shift; fi
        if [[ $# -gt 0 && "$1" != -- ]]; then QV_OUT=$1; shift; fi
        if [[ "${1:-}" == -- ]]; then shift; fi
        QV_OUT=${QV_OUT:-"$QV_DIR/results/${QV_MODEL}_$(date -u +%Y%m%dT%H%M%SZ)_${SLURM_JOB_ID:-$$}"}
        QV_MODEL_LOCK=${QV_MODEL_LOCK:-"$QV_DIR/models.lock.json"}
        QV_PREPARE=(--model "$QV_MODEL" --out "$QV_OUT" --lock "$QV_MODEL_LOCK" --
            --seeds "${QV_SEEDS[@]}" --samples-per-seed "$QV_SAMPLES_PER_SEED"
            --max-tokens "$QV_MAX_TOKENS" --temperature "$QV_TEMPERATURE"
            --top-p "$QV_TOP_P" --thinking "$QV_THINKING" "$@"
            --instruction-source local)
    fi
    if [[ ${#QV_DRY_RUN[@]} -gt 0 ]]; then
        exec "$QV_ENV/bin/python" "$QV_DIR/runtime.py" --dry-run "${QV_PREPARE[@]}"
    fi
    QV_OUT=$("$QV_ENV/bin/python" "$QV_DIR/runtime.py" "${QV_PREPARE[@]}")
    QV_SNAPSHOT="$QV_OUT/source/R-Zero/inki-server/question_validity_inference"
    echo "Run directory: $QV_OUT"
    if [[ -z "${SLURM_JOB_ID:-}" ]]; then
        # Read resource directives from the frozen copy, with no hard-coded overrides.
        exec sbatch --export=NONE "$QV_SNAPSHOT/run_question_validity.sh" --run "$QV_OUT"
    fi
    exec bash "$QV_SNAPSHOT/run_question_validity.sh" --run "$QV_OUT"
fi

# Internal entry point for an already prepared run; never submits another job.
[[ -n "${SLURM_JOB_ID:-}" && $# == 2 ]] || { echo '--run requires a Slurm worker and a run directory.' >&2; exit 1; }
QV_OUT=$2
QV_SNAPSHOT="$QV_OUT/source/R-Zero/inki-server/question_validity_inference"
if [[ "$QV_DIR" != "$QV_SNAPSHOT" ]]; then
    exec bash "$QV_SNAPSHOT/run_question_validity.sh" --run "$QV_OUT"
fi
QV_ENV=$("$QV_ENV/bin/python" - "$QV_OUT/plan.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))['env'])
PY
)
source "$QV_SNAPSHOT/environment.sh"
unset TORCHELASTIC_USE_AGENT_STORE RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_GPU:-8} VLLM_WORKER_MULTIPROC_METHOD=spawn
export TRITON_CACHE_DIR="/tmp/qvalid-$SLURM_JOB_ID/triton"
export VLLM_CACHE_ROOT="/tmp/qvalid-$SLURM_JOB_ID/vllm"
mkdir -p "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"
exec "$QV_ENV/bin/python" "$QV_SNAPSHOT/runtime.py" --execute --out "$QV_OUT"
