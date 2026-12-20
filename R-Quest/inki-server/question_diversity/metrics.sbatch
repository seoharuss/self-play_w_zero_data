#!/usr/bin/env bash
#SBATCH --job-name=rquest-question-diversity
#SBATCH --partition=compute
#SBATCH --qos=own
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --container=docker.io/library/python:3.12-bookworm
set -euo pipefail
QD_OUT=${1:?analysis output directory required}
read -r QD_PYTHON < "$QD_OUT/python.path"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
unset PYTHONPATH
exec "$QD_PYTHON" "$QD_OUT/source/analyze.py" metrics \
    --data "$QD_OUT/data" --embeddings "$QD_OUT/embeddings" --out "$QD_OUT/metrics" \
    --matched-size 0 --matched-repeats 5
