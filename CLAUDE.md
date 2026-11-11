# R-Palette

Research repo. `R-Zero/` and `R-Quest/` are baselines for the paper's comparison; `R-Palette-Ours/` (our method) is not in the repo yet. Baseline numbers go into the paper, so a change that alters training behaviour is a research decision, not a cleanup.

Read `audit/REPORT.md` (Korean) before changing either baseline. It lists every known difference from the papers and official code, what was measured, and the open decisions.

## Environment (this server, 4x B200)

- Install root: `/home/mlilab/rpalette_env` (built with `R-Quest/setup_env.sh`; serves both baselines).
  - `venv/` training env (Python 3.12, vLLM 0.11.0, torch 2.8.0), `venv-eval/` judge env (vLLM 0.23).
  - `verl/` at commit `accb1a07` with `patches/verl-core-rzero-fixes.patch` applied, installed editable.
  - `env.sh` exports `RZERO_VENV`, `JUDGE_VENV_PY`, `RZERO_ENV_FILE`, `OUT_ROOT`, `CKPT_ROOT`. `rzero.env` holds a placeholder `HF_TOKEN` and `WANDB_MODE=offline`; put a real `WANDB_API_KEY` there to log online.
- Models and data are in `~/.cache/huggingface`: `Qwen/Qwen3-4B-Base`, `Nanbeige/CoSineVerifier-Tool-4B`, `jinyuan222/R-Quest-Qwen3-4B-Validity-RL`, dataset `jinyuan222/R-Quest-Validity-RL`, `Qwen/Qwen3.8-27B` (eval judge). Runs are offline (`HF_HUB_OFFLINE=1`).
- `/home/mlilab/verl`, `/home/mlilab/venvs/*` and `/home/mlilab/J-Zero-ablation-1108` belong to another project (J-Zero). Do not modify them: that verl checkout carries a different patch (no `reward_loop.py` hunk) and `venvs/train011` lacks `pint`, so they are not usable for this repo anyway.

## Running

```bash
source /home/mlilab/rpalette_env/env.sh
export OUT_ROOT=/home/mlilab/rpalette_env/outputs/<run> CKPT_ROOT=/home/mlilab/rpalette_env/checkpoints/<run> WANDB_DIR=$OUT_ROOT
SMOKE=1 bash R-Zero/launchers/launch_rzero_4b.sh      # about 22 min per iteration on this server
SMOKE=1 bash R-Quest/launchers/launch_rquest_4b.sh
bash R-Zero/launchers/launch_rzero_4b.sh              # full run, 10 iterations: ask the user first
bash R-Zero/evaluate/run_solver_eval.sh <hf checkpoint> <new out_dir>
cd R-Zero && python -m pytest -q tests -p no:cacheprovider   # same in R-Quest; CPU only, about 90 s
```

- Use a new `CKPT_ROOT` and `OUT_ROOT` per run. A rerun skips every stage whose export exists and does not compare settings.
- A stage keeps only its bf16 HF export (7.6 GB). Smoke knobs: `RZERO_SMOKE_{NITER,CHAL_STEPS,CHAL_BATCH,NUM_Q,SOLVER_STEPS,SOLVER_BATCH,SOLVER_MINI_BATCH}`.
- `RZERO_EXTRA_HYDRA` appends Hydra overrides (one per line) to both trainers; a later duplicate key wins.
- Files that are identical in `R-Zero/` and `R-Quest/` (check with `diff -rq`) must stay identical: fix both.

## Facts established by the audit (2026-11-11)

Each item was measured or re-read in code; details and evidence are in `audit/REPORT.md`.

- No code bug that invalidates training was found. Stage hand-off, reward formulas, GRPO grouping, reward-to-sample pairing and question-to-label pairing are correct. R-Zero's BLEU cluster share and box extraction equal the official functions on 2,560 real rollouts.
- Updates per stage: Challenger 5 steps x 4 = 20 optimizer updates, Solver 15 x 4 = 60 (read from the optimizer state). Official R-Zero does about 128 Challenger updates per stage and official R-Quest 512, both on 4x the rollouts (512 prompts per step, here 128).
- Loss aggregation is verl's default `token-mean`. The papers and official code average per response. About 10% of early Challenger responses hit the 4096-token cap and carry more than half of the loss weight.
- Precision: fp32 master weights and optimizer state, bf16 forward, bf16 weights pushed to vLLM, and a bf16 HF export between stages (`verl/model_merger/fsdp_model_merger.py:169,181`). After a full-length stage the export differs from its start in 7.2% (Challenger) and 10.2% (Solver) of parameters; 81-87% of the fp32 update is dropped. Behaviour learned inside a stage is kept, because forward and rollout use the same bf16 cast. The official code and the official R-Quest checkpoint show the same.
- A Challenger stage does train: format pass rate went 39% -> 88% in 5 steps, and its export generated 91.8% well-formed questions.
- Generation stops only on `<|endoftext|>` (151643); `<|im_end|>` is not a stop token. Measured on 1,820 responses of the base model and the R-Quest initial solver: neither `<|im_end|>` nor `<|im_start|>` is ever generated, so nothing needs fixing there.
- The format check is stricter than the official one on purpose (README). On the base model it rejects 38% of what the official check accepts; after 5 training steps 6%.
- Official code details that differ from the papers: first training step of every stage runs at lr 0; Challenger reward is `min(p,1-p) - r_rep` without the clamp; format failure scores -1 (R-Zero paper says 0) or -0.5 (R-Quest paper says -1); solver reward is 0.9*correct + 0.1*format; filter uses m=9 and band [0.3, 0.8].
- Hydra overrides with no effect on this code path: `data.truncation`, `reward.reward_manager.module.name`, `algorithm.kl_ctrl.kl_coef`, `rollout.val_kwargs.*`, `ref.fsdp_config.param_offload`. `actor.grad_clip` is a dead key; `optim.clip_grad` is the live one.
- R-Quest replay data (1,943 rows) has no overlap with the 7 benchmarks.
- `evaluate/run_solver_eval.sh` now records the model and subsample in `<out_dir>/responses/.eval_source` and refuses a mismatch, because existing responses are reused.
- The eval judge (vLLM 0.23, Qwen3.8-27B) stalled on one request during the audit's 4% eval smoke (aime25). `llm_recheck.py` then waited about 27 min before giving up (worst case 180 s timeout x 3 client retries x 3 judge retries), left 6 samples at their base grade and exited 0. Check `judge_failures` in `summary.json`; rerun the recheck when it is not 0. The cause of the stall is unknown.
- Timing on this server: R-Zero iteration about 2 h 20 min at full settings (estimate from a full-length stage run with 2,000 questions); smoke about 22 min per iteration for R-Zero and 19 min for R-Quest.

## Open decisions (the user decides; see REPORT.md section 6)

- D1 export precision: keep bf16 (recommended, same as official) or export fp32 (`audit/tools/export_fp32.py` is a bit-exact prototype, 15 GB per export).
- D2 rollout batch and Challenger update count: official settings (4x compute), or keep 128 prompts and state the difference in the paper.
- D3 loss aggregation: switch to `seq-mean-token-mean` (recommended, matches papers and official code) or keep `token-mean`.
- D4 weight decay: 0.01 as in the paper and official code (recommended) or keep 0.0.
- D5 format check: keep strict (recommended) or use the official lenient parse.
- D6 add a "differences from paper and official code" table to `R-Zero/README.md`; remove no-op overrides.
- D7 merge `audit/baselines` into `main` and push.

Whatever is chosen must be applied to R-Zero, R-Quest and R-Palette-Ours alike. D3 and D4 can be set without code changes through `RZERO_EXTRA_HYDRA`.

## Working rules for this repo

- The user owns the design. Fix confirmed errors minimally and attach a test or a measurement; put design-level differences in the report as options instead of changing them. Reason: every hyperparameter here is part of a published comparison.
- Ask before: committing to `main`, pushing, starting a full baseline run, touching J-Zero files, deleting anything other than smoke outputs.
- Measure instead of concluding from reading. Two claims that looked certain from the code were wrong or needed numbers: generation running past `<|im_end|>` (measured: never happens with these models), and the size of the bf16 export loss.
- Audit tools are in `audit/tools/` (`measure_precision.py`, `inspect_rollouts.py`, `compare_official_rzero.py`, `measure_turn_overrun.py`, `export_fp32.py`). `measure_precision.py` needs the fp32 FSDP shards, which the stage scripts delete after export; the audit ran a scratch copy of the scripts with the two `find ... -exec rm -rf` lines removed.
