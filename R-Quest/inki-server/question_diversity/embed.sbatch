#!/usr/bin/env bash
#SBATCH --job-name=rquest-question-embed
#SBATCH --partition=compute
#SBATCH --qos=own
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --container=docker.io/library/python:3.12-bookworm
set -euo pipefail
QD_OUT=${1:?analysis output directory required}
read -r QD_PYTHON < "$QD_OUT/python.path"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
unset PYTHONPATH
exec "$QD_PYTHON" "$QD_OUT/source/analyze.py" embed \
    --data "$QD_OUT/data" --out "$QD_OUT/embeddings" --lock "$QD_OUT/model.lock.json"
