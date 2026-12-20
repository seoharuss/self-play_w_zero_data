#!/usr/bin/env bash
# Use the existing R-Zero experiment environment, regardless of the caller's conda env.
QD_PYTHON=${QD_PYTHON:-/home/nas_main/youngwoo/.miniconda3/envs/r-self/bin/python}
[[ -x "$QD_PYTHON" ]] || { echo "r-self Python not found: $QD_PYTHON" >&2; return 1; }
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
# Select this user's HF credential file instead of the shared shell's account.
export QD_HF_TOKEN_PATH=${QD_HF_TOKEN_PATH:-/home/nas_main/youngwoo/home/inki/.hf-inki/token}
export HF_TOKEN_PATH="$QD_HF_TOKEN_PATH"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
