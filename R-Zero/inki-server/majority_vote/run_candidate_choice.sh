#!/usr/bin/env bash
#SBATCH --job-name=rzero-candidate-choice
#SBATCH --partition=compute
#SBATCH --qos=own
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --container=nvcr.io/nvidia/pytorch:25.04-py3
#SBATCH --export=NONE
#SBATCH --chdir=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/majority_vote
#SBATCH --output=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/majority_vote/candidate-choice-%j.log
set -euo pipefail

CC_ENV=/home/nas_main/youngwoo/.miniconda3/envs/r-self2
CC_SOURCE_DIR=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/majority_vote
CC_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -f "$CC_SCRIPT_DIR/candidate_choice.py" ]]; then CC_DIR=$CC_SCRIPT_DIR; else CC_DIR=$CC_SOURCE_DIR; fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    cat <<'HELP'
Usage: bash run_candidate_choice.sh [--source COMPLETED_VOTE_DIR] [--out NEW_DIR]
                                  [--limit N] [--batch-size N] [--order-seed N] [--dry-run]
       bash run_candidate_choice.sh --resume EXISTING_CHOICE_DIR

Freeze distinct candidate answers and code, then submit one 1-GPU Slurm job.
The same Qwen3-4B-Instruct-2507 selects one answer without seeing vote counts.
The job generates choices, compares them with the original majority, and writes
candidate_choice.jsonl and summary.json. All packages/models must already be cached.
Direct sbatch is also supported. No installs or downloads occur on either path.
HELP
    exit 0
fi
[[ -x "$CC_ENV/bin/python" ]] || { echo "Missing r-self2: $CC_ENV" >&2; exit 1; }
if [[ "${1:-}" != --run ]]; then
    if [[ " $* " == *" --dry-run "* ]]; then
        exec "$CC_ENV/bin/python" "$CC_DIR/candidate_choice.py" prepare "$@"
    fi
    CC_OUT=$("$CC_ENV/bin/python" "$CC_DIR/candidate_choice.py" prepare "$@")
    CC_SNAPSHOT="$CC_OUT/source/R-Zero/inki-server/majority_vote"
    echo "Run directory: $CC_OUT"
    if [[ -z "${SLURM_JOB_ID:-}" ]]; then
        exec sbatch --export=NONE "$CC_SNAPSHOT/run_candidate_choice.sh" --run "$CC_OUT"
    fi
    exec bash "$CC_SNAPSHOT/run_candidate_choice.sh" --run "$CC_OUT"
fi

[[ -n "${SLURM_JOB_ID:-}" && $# == 2 ]] || { echo '--run requires a Slurm worker and run directory.' >&2; exit 1; }
CC_OUT=$2
CC_SNAPSHOT="$CC_OUT/source/R-Zero/inki-server/majority_vote"
export QV_ENV="$CC_ENV"
source "$CC_SNAPSHOT/environment.sh"
unset TORCHELASTIC_USE_AGENT_STORE RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export RZERO_VERIFIER_MODEL=Nanbeige/CoSineVerifier-Tool-4B
export RZERO_VERIFIER_CONCURRENCY=64 RZERO_VERIFIER_RETRIES=6
export OMP_NUM_THREADS=${SLURM_CPUS_PER_GPU:-8} VLLM_WORKER_MULTIPROC_METHOD=spawn
export TMPDIR="/tmp/rpalette-candidate-choice-$SLURM_JOB_ID"
export TRITON_CACHE_DIR="$TMPDIR/triton" VLLM_CACHE_ROOT="$TMPDIR/vllm"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"
exec "$CC_ENV/bin/python" "$CC_SNAPSHOT/candidate_choice.py" execute --out "$CC_OUT"
