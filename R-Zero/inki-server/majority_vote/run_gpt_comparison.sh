#!/usr/bin/env bash
#SBATCH --job-name=rzero-gpt-comparison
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
#SBATCH --output=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/majority_vote/gpt-comparison-%j.log
set -euo pipefail
GC_ENV=/home/nas_main/youngwoo/.miniconda3/envs/r-self2
GC_SOURCE=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/majority_vote
GC_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ -f "$GC_DIR/gpt_comparison.py" ]] || GC_DIR=$GC_SOURCE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH OPENAI_API_KEY OPENAI_API_KEY_FILE API_KEY_FILE
if [[ "${1:-}" != --run ]]; then
    if [[ " $* " == *" --dry-run "* ]]; then exec "$GC_ENV/bin/python" "$GC_DIR/gpt_comparison.py" prepare "$@"; fi
    GC_OUT=$("$GC_ENV/bin/python" "$GC_DIR/gpt_comparison.py" prepare "$@")
    echo "Run directory: $GC_OUT"
    GC_SNAPSHOT="$GC_OUT/source/R-Zero/inki-server/majority_vote"
    if [[ -z "${SLURM_JOB_ID:-}" ]]; then exec sbatch --export=NONE "$GC_SNAPSHOT/run_gpt_comparison.sh" --run "$GC_OUT"; fi
    exec bash "$GC_SNAPSHOT/run_gpt_comparison.sh" --run "$GC_OUT"
fi
[[ -n "${SLURM_JOB_ID:-}" && $# == 2 ]] || { echo '--run needs a worker and directory' >&2; exit 1; }
GC_OUT=$2
GC_SNAPSHOT="$GC_OUT/source/R-Zero/inki-server/majority_vote"
export QV_ENV="$GC_ENV"
source "$GC_SNAPSHOT/environment.sh"
unset TORCHELASTIC_USE_AGENT_STORE RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export RZERO_VERIFIER_MODEL=Nanbeige/CoSineVerifier-Tool-4B RZERO_VERIFIER_CONCURRENCY=64 RZERO_VERIFIER_RETRIES=6
export OMP_NUM_THREADS=8 VLLM_WORKER_MULTIPROC_METHOD=spawn
export TMPDIR="/tmp/rpalette-gpt-comparison-$SLURM_JOB_ID"
export TRITON_CACHE_DIR="$TMPDIR/triton" VLLM_CACHE_ROOT="$TMPDIR/vllm"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"
exec "$GC_ENV/bin/python" "$GC_SNAPSHOT/gpt_comparison.py" execute --out "$GC_OUT"
