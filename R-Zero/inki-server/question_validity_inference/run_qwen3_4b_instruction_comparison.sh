#!/usr/bin/env bash
#SBATCH --job-name=qwen3-4b-instruction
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
#SBATCH --output=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/question_validity_inference/qwen3-4b-instruction-%j.log
set -euo pipefail

# One job = one instruction condition. Edit SBATCH lines for resources.
# Both conditions use identical generation settings and the same model revision.
QV_MODEL=qwen3-4b-instruct-2507
QV_SEEDS=(0 1 2 3)
QV_SAMPLES_PER_SEED=640
QV_MAX_TOKENS=8192
QV_TEMPERATURE=1.0
QV_TOP_P=0.99
# Instruct-2507 supports only non-thinking; keep its native chat template.
QV_THINKING=native
QV_ENV=/home/nas_main/youngwoo/.miniconda3/envs/r-self2
QV_SOURCE_DIR=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/question_validity_inference

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    cat <<'HELP'
Usage: sbatch [Slurm options] run_qwen3_4b_instruction_comparison.sh original|modified [new_out_dir]
   or: bash run_qwen3_4b_instruction_comparison.sh original|modified [new_out_dir]
       bash run_qwen3_4b_instruction_comparison.sh --dry-run original|modified [new_out_dir]

original: R-Zero/reward/prompts.py (unchanged R-Zero instruction)
modified: question_validity_inference/instruction.py (topic preference added)
Each job: Qwen3-4B-Instruct-2507, 2,560 generations, max_tokens=8192,
temperature=1.0, top_p=0.99, top_k=-1, native non-thinking, own QOS.
No Solver, LLM judge or question-type classification runs in this job.

First prepare weights on login in r-self2:
  python infer.py prepare --models qwen3-4b-instruct-2507 --lock models.qwen3-4b-instruct-2507.lock.json

Use bash to snapshot before submission; it submits the frozen script with sbatch.
Direct sbatch is also supported; it snapshots when the worker starts.
--dry-run prints settings without writing files, downloading or submitting.
HELP
    exit 0
fi

QV_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -f "$QV_SCRIPT_DIR/runtime.py" ]]; then
    QV_DIR=$QV_SCRIPT_DIR
else
    QV_DIR=$QV_SOURCE_DIR
fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH

# Reuse the existing worker entry point and its saved environment/plan.
if [[ "${1:-}" == --run ]]; then
    [[ -n "${SLURM_JOB_ID:-}" && $# == 2 ]] || {
        echo '--run requires a Slurm worker and a prepared run directory.' >&2
        exit 1
    }
    exec bash "$QV_DIR/run_question_validity.sh" --run "$2"
fi

QV_DRY_RUN=()
if [[ "${1:-}" == --dry-run ]]; then
    QV_DRY_RUN=(--dry-run)
    shift
fi
[[ $# -ge 1 && $# -le 2 ]] || {
    echo 'Usage: original|modified [new_out_dir]; see --help.' >&2
    exit 1
}
QV_CONDITION=$1
case "$QV_CONDITION" in
    original) QV_INSTRUCTION=rzero ;;
    modified) QV_INSTRUCTION=local ;;
    *) echo 'Instruction condition must be original or modified.' >&2; exit 1 ;;
esac
QV_OUT=${2:-"$QV_DIR/results/${QV_MODEL}_${QV_CONDITION}_$(date -u +%Y%m%dT%H%M%SZ)_${SLURM_JOB_ID:-$$}"}
QV_PREPARE=(--model "$QV_MODEL" --out "$QV_OUT"
    --lock "$QV_DIR/models.qwen3-4b-instruct-2507.lock.json" --
    --seeds "${QV_SEEDS[@]}" --samples-per-seed "$QV_SAMPLES_PER_SEED"
    --max-tokens "$QV_MAX_TOKENS" --temperature "$QV_TEMPERATURE"
    --top-p "$QV_TOP_P" --thinking "$QV_THINKING"
    --instruction-source "$QV_INSTRUCTION")

if [[ ${#QV_DRY_RUN[@]} -gt 0 ]]; then
    exec "$QV_ENV/bin/python" "$QV_DIR/runtime.py" --dry-run "${QV_PREPARE[@]}"
fi
QV_OUT=$("$QV_ENV/bin/python" "$QV_DIR/runtime.py" "${QV_PREPARE[@]}")
QV_SNAPSHOT="$QV_OUT/source/R-Zero/inki-server/question_validity_inference"
echo "Condition: $QV_CONDITION; run directory: $QV_OUT"
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    exec sbatch --qos=own --export=NONE \
        --job-name="qwen3-4b-$QV_CONDITION" \
        "$QV_SNAPSHOT/run_qwen3_4b_instruction_comparison.sh" --run "$QV_OUT"
fi
exec bash "$QV_SNAPSHOT/run_qwen3_4b_instruction_comparison.sh" --run "$QV_OUT"
