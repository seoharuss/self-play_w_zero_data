#!/usr/bin/env bash
# Source this after conda activate r-self2; also used by the isolated worker.
QV_ENV=${QV_ENV:-/home/nas_main/youngwoo/.miniconda3/envs/r-self2}
[[ -x "$QV_ENV/bin/python" ]] || { echo "Missing environment: $QV_ENV" >&2; return 1; }
export PATH="$QV_ENV/bin:$PATH" CONDA_PREFIX="$QV_ENV"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH
QV_SITE=$("$QV_ENV/bin/python" -c 'import site; print(site.getsitepackages()[0])')
export LD_LIBRARY_PATH="$QV_SITE/nvidia/cu13/lib:$QV_SITE/nvidia/cuda_runtime/lib:$QV_ENV/lib:${LD_LIBRARY_PATH:-}"
if [[ -x "$QV_ENV/bin/nvcc" ]]; then
    export CUDA_HOME="$QV_ENV"
elif [[ -x "$QV_SITE/nvidia/cu13/bin/nvcc" ]]; then
    export CUDA_HOME="$QV_SITE/nvidia/cu13"
    export PATH="$CUDA_HOME/bin:$PATH"
else
    echo 'No portable nvcc found in r-self2; run setup.sh on login.' >&2
    return 1
fi
# CUDA libraries from pip keep their headers outside the Conda toolkit prefix.
# FlashInfer sampling needs cuRAND as well as the toolkit's own CUDA headers.
QV_CUDA_HEADERS="$QV_SITE/nvidia/cu13/include"
[[ -f "$QV_CUDA_HEADERS/curand.h" ]] || { echo "Missing cuRAND headers: $QV_CUDA_HEADERS" >&2; return 1; }
export CPATH="$QV_CUDA_HEADERS${CPATH:+:$CPATH}"
# FlashInfer links against CUDA_HOME/lib64, but Conda installs libcudart in lib.
# LD_LIBRARY_PATH handles runtime loading; GCC also needs its link-time path.
export LIBRARY_PATH="$QV_ENV/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
