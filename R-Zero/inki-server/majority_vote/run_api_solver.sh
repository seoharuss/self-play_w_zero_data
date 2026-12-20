#!/usr/bin/env bash
#SBATCH --job-name=rzero-openai-solver
#SBATCH --partition=compute
#SBATCH --qos=own
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=08:00:00
#SBATCH --export=NONE
#SBATCH --chdir=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/majority_vote
#SBATCH --output=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/majority_vote/api-solver-%j.log
set -euo pipefail

# Edit these settings here, or set the named environment variables before bash.
API_MODEL="${API_MODEL:-gpt-6.1-terra}"
API_MAX_OUTPUT_TOKENS="${API_MAX_OUTPUT_TOKENS:-12288}" # Includes reasoning tokens in Responses API.
API_REASONING_EFFORT="${API_REASONING_EFFORT-medium}" # Empty string omits the parameter.
API_TEMPERATURE="${API_TEMPERATURE-}" # Empty: use provider default (reasoning model compatibility).
API_TOP_P="${API_TOP_P-}"
API_CONCURRENCY="${API_CONCURRENCY:-8}"
API_TIMEOUT="${API_TIMEOUT:-600}"
API_MAX_RETRIES="${API_MAX_RETRIES:-4}"
# The file contains only the raw key. Only its path is passed to Slurm.
# Set API_KEY_FILE="" to use OPENAI_API_KEY from the caller's environment instead.
API_KEY_FILE="${API_KEY_FILE-/home/nas_main/youngwoo/home/inki/openai_api/api_key}"
export OPENAI_API_KEY_FILE="$API_KEY_FILE"
API_ENV=/home/nas_main/youngwoo/.miniconda3/envs/r-self2
API_SOURCE_DIR=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/majority_vote
API_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -f "$API_SCRIPT_DIR/api_solver.py" ]]; then API_DIR=$API_SCRIPT_DIR; else API_DIR=$API_SOURCE_DIR; fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    cat <<'HELP'
Usage: bash run_api_solver.sh [--input FILE] [--out NEW_DIR] [--limit N]
       bash run_api_solver.sh --smoke [--dry-run] [--out NEW_DIR]
       bash run_api_solver.sh --dry-run [same options]
       bash run_api_solver.sh --resume EXISTING_RUN_DIR

Edit API_MODEL and request settings at the top of this script.
By default, read the raw key from API_KEY_FILE (path configured above).
Alternatively set API_KEY_FILE="" and export OPENAI_API_KEY before running.
On login: freeze 500 question-only inputs and code, then submit ONE CPU-only job.
File mode exports only the path, never the key value, into the job.
--smoke: exactly the first question, concurrency 1, retries 0, 20-minute job limit.
--dry-run: no API requests, files, installs, or submission; no key is required.
Resume preserves the original settings and never recalls a saved API response.
Output: <run_dir>/api_answers.jsonl, responses/*.json, summary.json.

Direct submission is also supported (only when you choose to run):
  sbatch run_api_solver.sh
No GPU, package installation, model download or vLLM server is used.
HELP
    exit 0
fi
[[ -x "$API_ENV/bin/python" ]] || { echo "Missing r-self2: $API_ENV" >&2; exit 1; }

if [[ "${1:-}" != --run ]]; then
    API_SMOKE=0
    if [[ "${1:-}" == --smoke ]]; then API_SMOKE=1; shift; fi
    if [[ "$API_SMOKE" == 1 && "${1:-}" == --resume ]]; then
        echo '--smoke requires a new run; resume a completed smoke using --resume alone.' >&2
        exit 1
    fi
    if [[ "${1:-}" == --resume ]]; then
        [[ $# == 2 ]] || { echo 'Use --resume RUN_DIR alone; saved settings are retained.' >&2; exit 1; }
        API_PREPARE=(--resume "$2")
    else
        API_PREPARE=(--model "$API_MODEL" --max-output-tokens "$API_MAX_OUTPUT_TOKENS"
            --reasoning-effort "$API_REASONING_EFFORT" --concurrency "$API_CONCURRENCY"
            --timeout "$API_TIMEOUT" --max-retries "$API_MAX_RETRIES")
        [[ -z "$API_TEMPERATURE" ]] || API_PREPARE+=(--temperature "$API_TEMPERATURE")
        [[ -z "$API_TOP_P" ]] || API_PREPARE+=(--top-p "$API_TOP_P")
        API_PREPARE+=("$@")
        # Append last so --smoke cannot accidentally be expanded with --limit.
        [[ "$API_SMOKE" == 0 ]] || API_PREPARE+=(--limit 1 --concurrency 1 --max-retries 0)
    fi
    if [[ " $* " == *" --dry-run "* ]]; then
        exec "$API_ENV/bin/python" "$API_DIR/api_solver.py" prepare "${API_PREPARE[@]}"
    fi
    API_OUT=$("$API_ENV/bin/python" "$API_DIR/api_solver.py" prepare "${API_PREPARE[@]}")
    echo "Run directory: $API_OUT"
    if [[ -z "${SLURM_JOB_ID:-}" ]]; then
        API_SBATCH=()
        [[ "$API_SMOKE" == 0 ]] || API_SBATCH+=(--time=00:20:00 --job-name=rzero-openai-smoke)
        if [[ -n "$API_KEY_FILE" ]]; then
            export API_KEY_FILE
            exec sbatch --export=API_KEY_FILE "${API_SBATCH[@]}" "$API_OUT/source/run_api_solver.sh" --run "$API_OUT"
        fi
        # Environment mode: pass the name only, never the secret as an argv value.
        export OPENAI_API_KEY API_KEY_FILE
        exec sbatch --export=OPENAI_API_KEY,API_KEY_FILE "${API_SBATCH[@]}" "$API_OUT/source/run_api_solver.sh" --run "$API_OUT"
    fi
    exec bash "$API_OUT/source/run_api_solver.sh" --run "$API_OUT"
fi

[[ -n "${SLURM_JOB_ID:-}" && $# == 2 ]] || { echo '--run requires a Slurm worker and run directory.' >&2; exit 1; }
API_OUT=$2
export PATH="$API_ENV/bin:$PATH" CONDA_PREFIX="$API_ENV" OMP_NUM_THREADS=1
unset TORCHELASTIC_USE_AGENT_STORE RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT
exec "$API_ENV/bin/python" "$API_OUT/source/api_solver.py" execute --out "$API_OUT"
