#!/usr/bin/env bash
#SBATCH --job-name=rz-v1-vendi
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --qos=own
#SBATCH --container=docker.io/library/python:3.12-bookworm
#SBATCH --export=NONE
#SBATCH --chdir=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/instruction_diverse_exp
#SBATCH --output=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/instruction_diverse_exp/vendi-%j.log
set -euo pipefail

# sbatch --qos=own run_vendi.sh area
# sbatch --qos=own run_vendi.sh section [runs/full-<array_job_id>]
condition=${1:-area}
campaign=${2:-runs/full-317577}
if [[ $# -gt 2 || ! $condition =~ ^(area|section)$ ]]; then
    echo "Usage: sbatch --qos=own run_vendi.sh [area|section] [campaign_directory]" >&2
    exit 2
fi
: "${SLURM_JOB_ID:?submit this script with sbatch --qos=own}"
qos=${SLURM_JOB_QOS:-}
if [[ -z $qos ]]; then
    qos=$(squeue -h -j "$SLURM_JOB_ID" -o %q)
fi
case "${qos//[[:space:]]/}" in
    own|*-own) ;;
    *) echo "Expected own QOS, received '$qos'" >&2; exit 1 ;;
esac
run="$campaign/$condition"
for file in manifest.json summary.json questions.jsonl; do
    [[ -s "$run/$file" ]] || { echo "Completed input required: $run/$file" >&2; exit 1; }
done

export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_GPU:-8}
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
unset PYTHONPATH
python=/home/nas_main/youngwoo/.miniconda3/envs/r-self/bin/python
snapshot=$(mktemp -d)
trap 'rm -rf -- "$snapshot"' EXIT
mkdir "$snapshot/instruction_diverse_exp" "$snapshot/question_diversity"
cp measure_vendi.py "$snapshot/instruction_diverse_exp/"
cp ../question_diversity/{dataset.py,embedding.py,metrics.py,model.lock.json} "$snapshot/question_diversity/"
echo "Scoring $run/questions.jsonl -> $run/vendi/scores.json"
"$python" "$snapshot/instruction_diverse_exp/measure_vendi.py" "$run"
