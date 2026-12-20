#!/usr/bin/env bash
# Snapshot code; verify actual questions; submit dependent GPU and CPU stages.
set -euo pipefail
QD_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
QD_ALLOCATED_WORKER=0
if [[ "${1:-}" == --allocated-worker ]]; then
    [[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Allocated-worker mode requires a Slurm job' >&2; exit 1; }
    QD_ALLOCATED_WORKER=1
    shift
fi
if [[ "${1:-}" == --help ]]; then
    echo 'Usage: bash submit.sh [training_run_dir] [new_analysis_dir]'
    echo 'Environment: QD_PYTHON (default r-self/bin/python), QD_MODEL_LOCK (default model.lock.json)'
    exit 0
fi
QD_RUN=${1:-"$QD_DIR/../runs/rquest4b_full_20261117T121730_284010"}
QD_OUT=${2:-"$QD_DIR/results/$(date -u +%Y%m%dT%H%M%S)_$$"}
source "$QD_DIR/environment.sh"
QD_MODEL_LOCK=${QD_MODEL_LOCK:-"$QD_DIR/model.lock.json"}
QD_PYTHON=$("$QD_PYTHON" -c 'import sys; print(sys.executable)')
[[ -f "$QD_MODEL_LOCK" ]] || { echo 'Missing model.lock.json; run prepare-model first' >&2; exit 1; }
[[ -d "$QD_RUN" ]] || { echo "Training run not found: $QD_RUN" >&2; exit 1; }
[[ ! -e "$QD_OUT" ]] || { echo "Use a new output directory: $QD_OUT" >&2; exit 1; }
command -v sbatch >/dev/null || { echo 'sbatch is required' >&2; exit 1; }
mkdir -p "$QD_OUT/source"
QD_OUT=$(cd -- "$QD_OUT" && pwd)
cp "$QD_DIR"/{analyze.py,dataset.py,embedding.py,metrics.py,reporting.py,environment.sh,setup.sh,embed.sbatch,metrics.sbatch,run_question_diversity.sh,submit.sh,requirements.txt,README.md} "$QD_OUT/source/"
cp "$QD_MODEL_LOCK" "$QD_OUT/model.lock.json"
printf '%s\n' "$QD_PYTHON" > "$QD_OUT/python.path"
export PYTHONDONTWRITEBYTECODE=1
"$QD_PYTHON" "$QD_OUT/source/analyze.py" extract --run "$QD_RUN" --out "$QD_OUT/data" \
    --iterations 1 2 3 4 5 6 7 8 9 10 --cohorts challenger_final solver_train solver_selfplay
echo "Analysis: $QD_OUT"
if [[ "$QD_ALLOCATED_WORKER" == 1 ]]; then
    QD_EMBED_JOB=$SLURM_JOB_ID
    printf 'embedding=%s\n' "$QD_EMBED_JOB" > "$QD_OUT/jobs.txt"
    # Use this job's GPU. The helper's SBATCH comments do not submit another job.
    bash "$QD_OUT/source/embed.sbatch" "$QD_OUT" > "$QD_OUT/embed-$QD_EMBED_JOB.log" 2>&1
else
    QD_EMBED_JOB=$(sbatch --parsable --export=NONE --output="$QD_OUT/embed-%j.log" \
        "$QD_OUT/source/embed.sbatch" "$QD_OUT")
    QD_EMBED_JOB=${QD_EMBED_JOB%%;*}
fi
printf 'embedding=%s\n' "$QD_EMBED_JOB" > "$QD_OUT/jobs.txt"
QD_METRICS_JOB=$(sbatch --parsable --export=NONE --dependency="afterok:$QD_EMBED_JOB" \
    --kill-on-invalid-dep=yes --output="$QD_OUT/metrics-%j.log" \
    "$QD_OUT/source/metrics.sbatch" "$QD_OUT")
QD_METRICS_JOB=${QD_METRICS_JOB%%;*}
printf 'metrics=%s\n' "$QD_METRICS_JOB" >> "$QD_OUT/jobs.txt"
echo "Analysis: $QD_OUT"
cat "$QD_OUT/jobs.txt"
