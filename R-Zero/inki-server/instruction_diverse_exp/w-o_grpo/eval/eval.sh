#!/usr/bin/env bash
#SBATCH --job-name=section-frozen-solver-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-gpu=8
#SBATCH --mem=256G
#SBATCH --qos=own
#SBATCH --time=12:00:00
#SBATCH --array=2
#SBATCH --container=docker.io/library/python:3.12-bookworm
#SBATCH --export=NONE
#SBATCH --chdir=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/instruction_diverse_exp/w-o_grpo/eval
#SBATCH --output=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/instruction_diverse_exp/w-o_grpo/eval/slrum_log/eval-%A_%a.log
set -euo pipefail

# sbatch eval.sh                  Evaluate the completed iteration-2 Solver export.
# sbatch --array=0 eval.sh        Evaluate the pretrained Qwen3-4B-Instruct-2507.
# sbatch --array=1 eval.sh        Evaluate iteration 1 explicitly.
# bash eval.sh --dry-run          Check iteration 2 on the login node, without GPU use.
server=/home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server
experiment="$server/instruction_diverse_exp/w-o_grpo"
run_name=section-frozen-328607
run="$experiment/runs/$run_name"
# The November server evaluation used temperature 0.7. Its snapshot includes the
# exact evaluator, prompts, verifier client, and benchmark parquets for that comparison.
reference="$server/runs/rzero4b_full_20261115T030507_274105/source"
evaluator="$reference/evaluate"
gpus=(0 1)
shard_count=${#gpus[@]}

dry_run=0
if [[ $# == 1 && $1 == --dry-run ]]; then
    dry_run=1
    targets=(2)
elif [[ $# == 0 && -n ${SLURM_JOB_ID:-} && ${SLURM_ARRAY_TASK_ID:-} =~ ^([0-9]|10)$ ]]; then
    targets=("$SLURM_ARRAY_TASK_ID")
else
    echo 'Use sbatch eval.sh to evaluate, or bash eval.sh --dry-run to check the inputs.' >&2
    exit 2
fi

export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT
unset TORCHELASTIC_USE_AGENT_STORE ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export RZERO_CONDA_SH=/home/nas_main/youngwoo/.miniconda3/etc/profile.d/conda.sh
export RZERO_VENV="$run/runtime/conda"
source "$RZERO_VENV/bin/activate"
for program in gen_eval_responses.py grade_responses.py; do
    [[ -r "$evaluator/$program" ]] || { echo "Missing reference evaluator: $program" >&2; exit 1; }
done

# Read only metadata. After grading, also check every benchmark's response count.
check_inputs_and_scores() {
    python - "$reference" "$model" "$@" <<'PY'
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

source, model = map(Path, sys.argv[1:3])
sys.path.insert(0, str(source / "evaluate"))
from benchmarks import MAX_TOKENS, SAMPLES, TEMPERATURE

for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
    if not (model / name).is_file():
        sys.exit(f"Missing model file: {model / name}")
index = model / "model.safetensors.index.json"
shards = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
if not shards or any(not (model / shard).is_file() or (model / shard).stat().st_size == 0 for shard in shards):
    sys.exit(f"Missing model weights: {model}")

counts = {ds: pq.ParquetFile(source / "benchmarks/data" / f"{ds}.parquet").metadata.num_rows * k
          for ds, k in SAMPLES.items()}
if (TEMPERATURE, MAX_TOKENS, len(counts), sum(counts.values())) != (0.7, 16384, 12, 64592):
    sys.exit("Evaluation settings differ from the November server run")
print(f"{len(counts)} benchmarks, {sum(counts.values()):,} responses, temperature={TEMPERATURE}, max_tokens={MAX_TOKENS}")
if len(sys.argv) == 4:
    summary = json.loads(Path(sys.argv[3]).read_text())
    actual = {ds: row["n"] for ds, row in summary["datasets"].items()}
    if summary["model"] != str(model) or actual != counts:
        sys.exit(f"Incomplete or mismatched evaluation: {sys.argv[3]}")
    print(f"Verified {sys.argv[3]}")
PY
}

printf 'Full evaluation on %s GPUs, one question shard per GPU.\n' "$shard_count"
for iteration in "${targets[@]}"; do
    if [[ "$iteration" == 0 ]]; then
        model_lock="$run/source/inki-server/instruction_diverse_exp/w-o_grpo/models.qwen3-4b-instruct-2507.lock.json"
        model=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["qwen3-4b-instruct-2507"]["path"])' "$model_lock")
    else
        model="$run/checkpoints/iter${iteration}_solver_full/global_step_15/actor/huggingface"
        [[ -f "$model/.export_complete" ]] || { echo "Incomplete Solver export: $model" >&2; exit 1; }
    fi
    out="$experiment/eval/$run_name/iter$iteration"
    printf 'Iteration %s\n  Model: %s\n  Output: %s\n' "$iteration" "$model" "$out"
    check_inputs_and_scores
done
if (( dry_run )); then exit 0; fi

[[ ${CUDA_VISIBLE_DEVICES:-} == 0,1 ]] || { echo 'Expected two worker GPUs (0,1).' >&2; exit 1; }
mkdir -p "$out"
exec 8>"$out/.eval.lock"
flock -n 8 || { echo "Evaluation already active: $out" >&2; exit 1; }

runtime="$out/runtime/$SLURM_JOB_ID"
mkdir -p "$runtime/tmp"
short=$(mktemp -d /tmp/rzse.XXXXXXXX)
ln -s "$runtime" "$short/r"
export TMPDIR="$short/r/tmp" TMP="$short/r/tmp" TEMP="$short/r/tmp"
export RAY_TMPDIR="$short/r/ray" VLLM_RPC_BASE_PATH="$short/r/tmp"
export RZERO_CACHE_ROOT="$runtime/cache"
export XDG_CACHE_HOME="$RZERO_CACHE_ROOT/xdg" XDG_CONFIG_HOME="$runtime/config"
export VLLM_CONFIG_ROOT="$runtime/config/vllm" FLASHINFER_WORKSPACE_BASE="$RZERO_CACHE_ROOT/flashinfer"
export TORCH_EXTENSIONS_DIR="$RZERO_CACHE_ROOT/extensions" TORCH_HOME="$RZERO_CACHE_ROOT/torch"
export HF_HOME="$server/cache/huggingface" HF_HUB_CACHE="$server/cache/huggingface/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false NCCL_SOCKET_IFNAME=eth0
export RZERO_VERIFIER_MODEL=Nanbeige/CoSineVerifier-Tool-4B

cd "$reference"
source "$reference/env_prelude.sh"
cleanup() {
    bash "$reference/verifier_service/stop.sh" || true
    rm -f -- "$short/r"
    rmdir -- "$short"
}
trap cleanup EXIT

responses="$out/responses"
logs="$responses/logs"
mkdir -p "$logs" "$out/grades"
benchmark_names=$(python "$evaluator/benchmarks.py")
read -r -a datasets <<< "$benchmark_names"
settings=$(python "$evaluator/benchmarks.py" settings)
stamp="$responses/.eval_source"
signature="model=$model dp_total=$shard_count $settings"
if [[ -f "$stamp" ]]; then
    [[ $(<"$stamp") == "$signature" ]] || { echo "Incompatible saved responses: $responses" >&2; exit 1; }
elif compgen -G "$responses/*.jsonl" >/dev/null; then
    echo "Missing settings for existing responses: $responses" >&2
    exit 1
else
    printf '%s\n' "$signature" > "$stamp.tmp"
    mv -- "$stamp.tmp" "$stamp"
fi

pids=()
for shard in "${!gpus[@]}"; do
    gpu=${gpus[shard]}
    CUDA_VISIBLE_DEVICES="$gpu" VLLM_PORT=$((51000 + gpu * 100)) \
        python "$evaluator/gen_eval_responses.py" --model "$model" \
        --data_dir "$reference/benchmarks/data" --out_dir "$responses" --datasets "${datasets[@]}" \
        --dp_shard "$shard" --dp_total "$shard_count" > "$logs/gpu$gpu.log" 2>&1 &
    pids+=("$!")
    if (( shard + 1 < shard_count )); then sleep 5; fi
done
wait_all "${pids[@]}" || { echo "Response generation failed. See $logs/gpu*.log" >&2; exit 1; }

for dataset in "${datasets[@]}"; do
    merged="$responses/$dataset.jsonl"
    [[ -f "$merged" ]] && continue
    shards=()
    for shard in "${!gpus[@]}"; do
        shards+=("$responses/$dataset.shard${shard}of${shard_count}.jsonl")
    done
    cat -- "${shards[@]}" > "$merged.tmp"
    mv -- "$merged.tmp" "$merged"
    rm -- "${shards[@]}"
done

bash "$reference/wait_gpu_free.sh" "${gpus[*]}"
bash "$reference/verifier_service/start.sh" "${gpus[*]}" "$logs"
RZERO_VERIFIER_URLS=$(verifier_urls "${gpus[*]}") \
    python "$evaluator/grade_responses.py" --in_dir "$responses" --out_dir "$out/grades" \
    --summary "$out/summary.json" --datasets "${datasets[@]}" --model "$model" 2>&1 | tee "$logs/grade.log"
check_inputs_and_scores "$out/summary.json"
