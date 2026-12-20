#!/usr/bin/env bash
# Explicit setup only; submission/worker scripts never install or update packages.
set -euo pipefail
[[ -z "${SLURM_JOB_ID:-}" ]] || { echo 'Install packages on login, not a worker.' >&2; exit 1; }
QV_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
QV_CONDA=${QV_CONDA:-/home/nas_main/youngwoo/.miniconda3/bin/conda}
QV_ENV=${QV_ENV:-/home/nas_main/youngwoo/.miniconda3/envs/r-self2}
[[ "$(basename -- "$QV_ENV")" == r-self2 ]] || { echo 'This setup is restricted to r-self2.' >&2; exit 1; }
if [[ ! -x "$QV_ENV/bin/python" ]]; then
    "$QV_CONDA" create -y --prefix "$QV_ENV" python=3.12 pip
fi
uv pip install --python "$QV_ENV/bin/python" --torch-backend auto -r "$QV_DIR/requirements.txt"
# FlashInfer on B200 requires cu13 even when PyTorch uses another runtime.
QV_SITE=$("$QV_ENV/bin/python" -c 'import site; print(site.getsitepackages()[0])')
if [[ ! -f "$QV_SITE/nvidia/cu13/lib/libcudart.so.13" ]]; then
    uv pip install --python "$QV_ENV/bin/python" --index-url https://pypi.nvidia.com 'nvidia-cuda-runtime>=13,<14'
fi
# Match PyTorch's CUDA 13.0 build; pip dependencies may contain a newer nvcc.
CONDA_REPORT_ERRORS=false "$QV_CONDA" install -y --prefix "$QV_ENV" --solver classic \
    --override-channels -c nvidia/label/cuda-13.0.2 -c defaults \
    'cuda-nvcc=13.0' 'cuda-cudart-dev=13.0'
PYTHONDONTWRITEBYTECODE=1 "$QV_ENV/bin/python" "$QV_DIR/vllm_compat.py" --apply
"$QV_ENV/bin/python" -m pip check
"$QV_ENV/bin/python" -m pip freeze > "$QV_DIR/environment.freeze.txt"
PYTHONDONTWRITEBYTECODE=1 "$QV_ENV/bin/python" "$QV_DIR/infer.py" check-env
