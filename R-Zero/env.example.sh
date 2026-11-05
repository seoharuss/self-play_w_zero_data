# Copy, fill in, and source before running any launcher.
export RZERO_HOME=/abs/path/to/install_root           # <install_root> from setup_env.sh
export RZERO_VENV=$RZERO_HOME/venv
export JUDGE_VENV_PY=$RZERO_HOME/venv-eval/bin/python # evaluation only
export RZERO_ENV_FILE=$RZERO_HOME/rzero.env           # see below
export OUT_ROOT=${OUT_ROOT:-$RZERO_HOME/outputs}
# On the 4B model each stage keeps 7.6 GB, its HF export: 10 iterations need about
# 155 GB, plus about 53 GB while a stage is saving and exporting.
export CKPT_ROOT=${CKPT_ROOT:-$RZERO_HOME/checkpoints}
export WANDB_DIR=${WANDB_DIR:-$OUT_ROOT}

# $RZERO_ENV_FILE holds:
#   HF_TOKEN=hf_...      # scripts require a non-empty value. It is never sent while
#                        # HF_HUB_OFFLINE=1, so a placeholder works for public models.
#   WANDB_MODE=offline   # or WANDB_API_KEY=...
