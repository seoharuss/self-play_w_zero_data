# R-Palette

**You are the owner and long-term maintainer of this codebase, and its design is up to you.**

Research repo. `R-Zero/`, `R-Quest/`, `R-Diverse/` and `Vocab-Dropout/` are baselines for the paper's comparison; `R-Palette-Ours/` (our method) is not in the repo yet. Baseline numbers go into the paper, so a change that alters what a baseline trains is a research decision, not a cleanup.

Each baseline has a README (the code as it is) and an audit report in Korean (the paper against the official code, the measurements, the decisions and their reasons). Read both before changing a baseline.

| Baseline | Report | State |
|---|---|---|
| `R-Zero/`, `R-Quest/` | `audit/REPORT.md`, then `audit/REPORT_FINAL.md`, which is current where they disagree | audited; a full-length iteration was run |
| `R-Diverse/` | `audit/REPORT_RDIVERSE.md` | smoke-tested; no full-length iteration |
| `Vocab-Dropout/` | `audit/REPORT_VOCABDROPOUT.md` | reviewed, but the final code has not run on a GPU: **start from `Vocab-Dropout/TODO.md`** |

The evaluation, shared by all four, was changed on 2026-11-13 and run on the base model on 2026-11-14 (`audit/REPORT_FINAL.md` section 10; 10.8 lists what waits for the user). **What is left is in `TODO.md` at the repo root: start there.**

## Environment (4x B200)

- Install root, by convention `/home/mlilab/rpalette_env`: `bash <baseline>/setup_env.sh <root>` builds `venv/` (Python 3.12, vLLM 0.11.0, torch 2.8.0) and `verl/` (commit `accb1a07` with `patches/verl-core-rzero-fixes.patch`, installed editable), and downloads that baseline's models. It needs `uv`. R-Quest's script covers R-Zero and Vocab-Dropout; R-Diverse's adds its code model and embedder.
- The script does not write the two files the launchers need: `<root>/env.sh`, a filled-in copy of `R-Zero/env.example.sh`, and `<root>/rzero.env`, holding `WANDB_MODE=offline` or a `WANDB_API_KEY`. `TODO.md` section 0 has the commands, including the two lines that pin `HF_HOME` and `RAY_TMPDIR`.
- The machine is a container on a shared account: no nested containers, and `$HOME` is not always `/home/mlilab`.
- Runs are offline (`HF_HUB_OFFLINE=1`): a model that was not downloaded fails at load.
- `/tmp` may be mounted noexec: a script placed there does not run, and a `PATH` entry there is skipped silently.
- `/home/mlilab/verl`, `/home/mlilab/venvs/*` and `/home/mlilab/J-Zero*` belong to another project. Do not use or modify them.

## Running

```bash
source /home/mlilab/rpalette_env/env.sh
export OUT_ROOT=/home/mlilab/rpalette_env/outputs/<run> CKPT_ROOT=/home/mlilab/rpalette_env/checkpoints/<run> WANDB_DIR=$OUT_ROOT
SMOKE=1 bash R-Zero/launchers/launch_rzero_4b.sh      # about 18 min per iteration
SMOKE=1 bash R-Quest/launchers/launch_rquest_4b.sh
SMOKE=1 RZERO_SMOKE_NITER=2 bash R-Diverse/launchers/launch_rdiverse_4b.sh   # memory and replay first act in iteration 2
SMOKE=1 RZERO_SMOKE_NITER=2 RZERO_SMOKE_CHAL_STEPS=2 RZERO_SMOKE_NUM_Q=2048 bash Vocab-Dropout/launchers/launch_vd_4b.sh
bash R-Zero/launchers/launch_rzero_4b.sh              # full run, 10 iterations, about 2 h 20 min each: ask the user first
bash R-Zero/evaluate/run_solver_eval.sh <hf checkpoint> <new out_dir>   # 12 benchmarks, 64,592 responses; about 104 min for the base model
cd R-Zero && python -m pytest -q tests -p no:cacheprovider   # every baseline has this; CPU only, about 90 s; one baseline at a time
```

- **`cleanup_between_phases.sh` runs between stages and kills every process of this account that holds a CUDA context on GPUs 0-3, whatever started it.** Never run a launcher, or that script, while another job uses those GPUs.
- Use a new `CKPT_ROOT` and `OUT_ROOT` per run: a rerun skips every stage whose export exists without comparing settings. A stage keeps only its bf16 HF export (7.6 GB) at `<CKPT_ROOT>/<stage>/global_step_<steps>/actor/huggingface`; 10 iterations need about 155 GB.
- Smoke knobs: `RZERO_SMOKE_{NITER,CHAL_STEPS,CHAL_BATCH,NUM_Q,SOLVER_STEPS,SOLVER_BATCH,SOLVER_MINI_BATCH}`. A full run reads no batch-size or step knob from the environment. `RZERO_EXTRA_HYDRA` appends Hydra overrides to both trainers and must not set the step count.
- Run GPU jobs from a snapshot of the code (`git archive`), not from the working tree: bash reads a script as it runs, so editing a running script breaks the run.
- R-Diverse keeps its memory bank in `<CKPT_ROOT>/rdiverse_memory_<tag>/iter<N>.npz`; iteration t needs the files of 1..t-1.

## Code layout

- In every baseline: `env_prelude.sh` (environment, GPU layout, helpers), `grpo_stage.sh` (the trainer call and the HF export, shared by `challenger_train.sh` and `solver_train.sh`), `reward/prompts.py` (the one definition of the prompts and of the solver's answer sampling).
- **Shared files must stay byte-identical: fix every copy.** `R-Zero/` and `R-Quest/` share what `diff -rq` shows as equal. `R-Diverse/` and `Vocab-Dropout/` are `R-Zero/` plus their own components, and each has a test that fails when a shared file drifts (`tests/test_sam_map.py`, `tests/test_vocab_mask.py`).
- Audit and measurement tools are in `audit/tools/`, their results in `audit/measurements/`.

## Settings fixed for the comparison

Decided by the user. They hold for every baseline and for R-Palette-Ours, so that the comparison is fair.

- `data.train_batch_size=128` and `ppo_mini_batch_size=32` in both stages; 5 Challenger and 15 Solver steps per iteration; 10 iterations.
- Loss aggregation is verl's default (`token-mean`); weight decay 0; the export between stages is bf16.
- The strict format check, which is stricter than the official one on purpose.
- Evaluation: the 12 benchmarks of `evaluate/benchmarks.py`, mean@16 or mean@64 as listed there, sampled at temperature 1.0 with no `top_p` or `top_k` set, up to 16384 new tokens, the instruction as the system prompt and the question alone as the user message. No greedy decoding.
- Answers are compared by CoSineVerifier in training. Benchmark grading takes the last `\boxed{}` of the whole response, gives it to verl's `math_verify`, and sends what that rejects to CoSineVerifier. The user rejected cutting a response where it runs on into a new subproblem, and a numeric tolerance: do not add either without asking.
- Each baseline's README has a table of where it departs from its paper and official code. Keep it in step with the scripts.
- R-Diverse and Vocab-Dropout: their own decisions are D1-D6 and N1-N6 in their reports. The one that departs from a paper's procedure: Vocab-Dropout trains the Solver on R-Zero's majority-vote label, not on the Challenger's `\boxed{}` answer.

## Worth knowing before designing a new stage or reading results

- A model served through `vllm serve` is capped at its `generation_config.json`'s `max_new_tokens`: 2048 for Qwen3-4B-Base and every export trained from it. Nothing here is affected, because every path passes explicit `SamplingParams`; a stage that serves a model over the OpenAI API would be.
- Minerva has 69 questions in a "Subproblem k" format. Decoded greedily with a 4096-token limit, the base model answered the one asked and then wrote further subproblems up to the limit, so its last box answered a question nobody asked. Trained solvers stop sooner, so part of any gain over the base model on Minerva is this. Under the sampled evaluation it is weaker but present: these questions score 16.9% against 21.8% for the rest, and a third of their responses write a further subproblem.
- Evaluation speed is bound by reading the KV cache, not by engine settings: `max_num_seqs` and `gpu_memory_utilization` changed throughput by under 3%. The 2.7% of base-model responses that run to 16384 tokens take about half the generation time. vLLM 0.11 preempts without a log line; judge a vLLM job by its KV cache usage, waiting requests and preemption counter (`audit/tools/measure_eval_throughput.py`), not by `nvidia-smi`.
- Under the sampled evaluation the base model scores about half its greedy score (GSM8K 81.4 to 40.3) and leaves 27% of its responses without a usable `\boxed{}`, which are graded wrong and counted. No question on any benchmark has all k responses right. Temperature 1.0 without `top_p` is the suspected cause; not measured yet (`TODO.md` section 1).
- The 8B launchers have never been run.

## Working rules

- The code's design is yours. What a baseline trains (hyperparameters, rewards, labels, prompts, grading) belongs to a published comparison and is the user's decision: bring it as options with a measurement, not as a change.
- Measure instead of concluding from reading. Claims that looked certain from the code have been wrong here more than once.
- Fix a confirmed error minimally and attach a test or a measurement.
- Keep reports and TODO files compact: the finding and its number, no narration.
- Ask before: committing to `main`, pushing, starting a full baseline run, deleting anything other than smoke outputs.
- A new baseline starts as a copy of `R-Zero/` with only the method's own parts added, and gets a report in `audit/` (Korean): the paper against its official code, measurements, the fair-comparison table, and the decisions for the user. Have a separate agent review the plan before implementing, then the code after (simplify, then code review).
