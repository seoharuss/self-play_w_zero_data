#!/usr/bin/env bash
#SBATCH --job-name=rquest-question-diversity
#SBATCH --partition=compute
#SBATCH --qos=own
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --container=docker.io/library/python:3.12-bookworm
#SBATCH --export=NONE
#SBATCH --chdir=/home/nas_main/youngwoo/home/inki/r-palette/R-Quest/inki-server/question_diversity
#SBATCH --output=/home/nas_main/youngwoo/home/inki/r-palette/R-Quest/inki-server/question_diversity/question-diversity-%j.log
# Direct sbatch entry point; bash invocation submits the same two-stage analysis.
set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Usage: sbatch run_question_diversity.sh [training_run_dir] [new_analysis_dir]'
    echo '   or: bash run_question_diversity.sh [training_run_dir] [new_analysis_dir]'
    echo 'Uses the existing r-self conda environment; prepare missing packages and the model with bash setup.sh.'
    echo 'Includes final Challenger candidates, all actual Solver inputs, and their self-play-only subset, iterations 1-10.'
    echo 'solver_train includes Terra replay; solver_selfplay excludes it. Embeddings use bare questions.'
    echo 'Reports six metrics separately for each cohort/iteration, plus matched-size comparisons.'
    echo 'Challenger training-step rollouts are not included; format failures are counted separately.'
    echo 'GPU embedding is followed by a dependent CPU metrics job.'
    exit 0
fi
QD_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Slurm executes a spooled copy, whose directory contains no analysis code.
if [[ -f "$QD_SCRIPT_DIR/submit.sh" ]]; then
    QD_DIR="$QD_SCRIPT_DIR"
else
    QD_DIR=${QD_SOURCE_DIR:-/home/nas_main/youngwoo/home/inki/r-palette/R-Quest/inki-server/question_diversity}
fi
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    exec bash "$QD_DIR/submit.sh" --allocated-worker "$@"
fi
exec bash "$QD_DIR/submit.sh" "$@"
