#!/usr/bin/env bash
#SBATCH --job-name=rzero-majority-vote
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
#SBATCH --chdir=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/majority_vote
#SBATCH --output=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/majority_vote/majority-vote-%j.log
set -euo pipefail

MV_ENV=${MV_ENV:-/home/nas_main/youngwoo/.miniconda3/envs/r-self2}
MV_SOURCE_DIR=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/majority_vote
MV_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -f "$MV_SCRIPT_DIR/majority_vote.py" ]]; then MV_DIR=$MV_SCRIPT_DIR; else MV_DIR=$MV_SOURCE_DIR; fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    cat <<'HELP'
Usage: bash run_majority_vote.sh [--input FILE] [--out NEW_DIR] [--limit N] [--batch-size N] [--seed N]
       bash run_majority_vote.sh --dry-run [same options]
       bash run_majority_vote.sh --resume EXISTING_DIR

One entry script: on login, prepare missing Pint/models and freeze code/input;
then submit exactly one 1-GPU job for ten answers per question and CoSine majority voting.
Defaults: all 500 questions, Qwen3-4B-Instruct-2507, r-self2, seed 0.
Direct sbatch is also supported when Pint and both models are already cached:
  sbatch run_majority_vote.sh [options]
Worker preparation is offline and never installs packages.
Resume retains original settings and completed batches; incomplete stochastic batches may differ.
Output: <run_dir>/majority_vote.jsonl (one row per question, all ten responses included).
HELP
    exit 0
fi
[[ -x "$MV_ENV/bin/python" ]] || { echo "Missing r-self2: $MV_ENV" >&2; exit 1; }

if [[ "${1:-}" != --run ]]; then
    MV_PREPARE=()
    if [[ -z "${SLURM_JOB_ID:-}" ]]; then
        export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
    fi
    [[ -z "${SLURM_JOB_ID:-}" ]] || MV_PREPARE+=(--offline)
    # --dry-run does not activate CUDA, install, download, write, or submit.
    if [[ " $* " == *" --dry-run "* ]]; then
        exec "$MV_ENV/bin/python" "$MV_DIR/majority_vote.py" prepare "${MV_PREPARE[@]}" "$@"
    fi
    MV_OUT=$("$MV_ENV/bin/python" "$MV_DIR/majority_vote.py" prepare "${MV_PREPARE[@]}" "$@")
    MV_SNAPSHOT="$MV_OUT/source/R-Zero/inki-server/majority_vote"
    echo "Run directory: $MV_OUT"
    if [[ -z "${SLURM_JOB_ID:-}" ]]; then
        exec sbatch --export=NONE "$MV_SNAPSHOT/run_majority_vote.sh" --run "$MV_OUT"
    fi
    exec bash "$MV_SNAPSHOT/run_majority_vote.sh" --run "$MV_OUT"
fi

[[ -n "${SLURM_JOB_ID:-}" && $# == 2 ]] || { echo '--run requires a Slurm worker and run directory.' >&2; exit 1; }
MV_OUT=$2
MV_SNAPSHOT="$MV_OUT/source/R-Zero/inki-server/majority_vote"
MV_ENV=$("$MV_ENV/bin/python" - "$MV_OUT/plan.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))['env'])
PY
)
# Same portable CUDA environment as question_validity_inference, copied into the snapshot.
export QV_ENV="$MV_ENV"
source "$MV_SNAPSHOT/environment.sh"
unset TORCHELASTIC_USE_AGENT_STORE RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export RZERO_VERIFIER_MODEL=Nanbeige/CoSineVerifier-Tool-4B
export RZERO_VERIFIER_CONCURRENCY=64 RZERO_VERIFIER_RETRIES=6
export OMP_NUM_THREADS=${SLURM_CPUS_PER_GPU:-8} VLLM_WORKER_MULTIPROC_METHOD=spawn
export TMPDIR="/tmp/rpalette-majority-$SLURM_JOB_ID"
export TRITON_CACHE_DIR="$TMPDIR/triton" VLLM_CACHE_ROOT="$TMPDIR/vllm"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"
exec "$MV_ENV/bin/python" "$MV_SNAPSHOT/majority_vote.py" execute --out "$MV_OUT"
