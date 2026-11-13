# R-Zero

R-Zero self-play (Challenger + Solver, trained with GRPO on verl), with answers
compared and graded by [CoSineVerifier-Tool-4B](https://huggingface.co/Nanbeige/CoSineVerifier-Tool-4B)
instead of a rule-based checker. Derived from the J-Zero repo's `baselines/r-zero`.

## Install

```bash
bash setup_env.sh /abs/path/to/install_root
cp env.example.sh my_env.sh                   # fill in the paths, then: source my_env.sh
```

`setup_env.sh` builds the training env, clones verl at the pinned revision, applies
`patches/verl-core-rzero-fixes.patch`, and downloads the models. One node with 4 GPUs is
assumed (tested on 4x B200).

## Run

```bash
bash launchers/launch_rzero_4b.sh              # also: launch_rzero_8b.sh (not run on this code yet)
SMOKE=1 bash launchers/launch_rzero_4b.sh      # tiny end-to-end check, about 18 minutes
```

`SMOKE=1` runs 1 iteration with 1 Challenger step on 32 prompts, 400 questions and 1 Solver step
on 8 prompts. `RZERO_SMOKE_{NITER,CHAL_STEPS,CHAL_BATCH,NUM_Q,SOLVER_STEPS,SOLVER_BATCH,SOLVER_MINI_BATCH}`
change those numbers; a full run takes no such knobs. The run stops if fewer rows than one Solver
batch survive the filter. `RZERO_EXTRA_HYDRA` appends Hydra overrides, one per line, to both
trainers; it must not change the step count, which names a stage's export.

Each stage keeps only its HF export, 7.6 GB on the 4B model, and deletes its model and optimizer
shards after exporting. 10 iterations need about 155 GB in `CKPT_ROOT`, plus about 53 GB while a stage
is saving and exporting. Use a new `CKPT_ROOT` after changing hyperparameters, since exports are reused without comparing
settings. Rerunning skips exported stages and restarts an unfinished stage from its
beginning.

Between stages `cleanup_between_phases.sh` kills every process of this account that holds one of
the 4 GPUs, so nothing else may run on them. The GPU layout is set in `env_prelude.sh`.

## Pipeline and GPU use

| Stage | GPU 0, 1 | GPU 2, 3 |
|---|---|---|
| Challenger training | trainer + rollout | per step: load solver, answer, unload; load verifier, cluster, unload |
| Question generation | challenger | challenger |
| Filter | load solver, answer, unload; load verifier, cluster, unload | same |
| Solver training | trainer + rollout | trainer + rollout, plus a small verifier on GPU 3 |

During solver training the verifier stays loaded but never competes for compute: the
reward manager waits for the last rollout of the step before grading, and the actor
update starts only after grading returns.

## Hyperparameters

| | Challenger | Solver |
|---|---|---|
| `data.train_batch_size` | 128 | 128 |
| `rollout.n` | 4 | 5 |
| `ppo_mini_batch_size` | 32 | 32 |
| Steps per iteration | 5 | 15 |
| Max prompt / response tokens | 2048 / 4096 | 4096 / 4096 |
| Reward | see below | CoSineVerifier match against the pseudo-label (0/1) |

Common: 10 iterations (`RZERO_NITER`), lr 1e-6, KL coefficient 0.01, clip [0.20, 0.28],
rollout temperature 1.0, top_p 0.99. Each iteration generates 8000 questions, takes m=10
solver answers per question (temperature 1.0, top_p 0.99), and keeps questions with
majority share in [0.25, 0.75].

### Challenger reward

Over one step's whole rollout batch of n = 128 x 4 = 512:

- Format OK: `max(0, 1 - 2|p_hat - 0.5| - r_rep)`.
- Format failure: `-1 - 1/n`.
- `r_rep` is the share of the batch in the question's BLEU cluster (threshold 0.5).

Format OK means exactly one `<question>` and one `</question>`, in order, around a non-empty
question, and exactly one balanced `\boxed{}` whose content is non-empty and not the prompt's
`final_answer` placeholder.

Question generation applies the same format check, so a rollout the challenger is penalized for
never becomes solver data. The official code accepts more at that point, taking the last of several
blocks.

A full run stops with an error if fewer than 128 rows survive the filter, rather than shrinking the batch. Above that the
dataset is reused as often as 128 x 15 = 1920 rows require, and rollouts are sampled afresh.

### Where this departs from the paper and the official code

| | Paper | Official code | Here |
|---|---|---|---|
| Prompts per step | not stated | 512 | 128 |
| Optimizer updates per stage, Challenger / Solver | not stated | about 128 / 56 | 20 / 60 |
| Loss averaging | per response, then over responses | the same in effect | over all tokens (verl default) |
| Weight decay | 1e-2 | 1e-2 | 0 |
| Learning rate in a stage's first step | not stated | 0 (a warmup side effect) | 1e-6 |
| Challenger reward, format OK | `max(0, 1 - 2\|p - 1/2\| - r_rep)` | `min(p, 1 - p) - r_rep` | the paper's |
| Challenger reward, format failure | 0 | `-1 - 1/n` | the official code's |
| Format check | `<question>` tags | last block; a missing `\boxed{}` passes | strict (above) |
| Answer comparison | majority vote | `grade_answer`, either direction | CoSineVerifier, both directions |
| Solver answers, sampling | top_p 0.99 | top_p 1.0, top_k 40 | the paper's |
| Question generation, top_p | not stated | 0.95 | 0.99 |
| Filter: answers m, band | 10, [0.25, 0.75] | 9, [0.3, 0.8] | the paper's |
| Solver reward | 0/1 | 0.9 x correct + 0.1 x `<think>` format | the paper's |
| Clip range, KL estimator | not stated | [0.2, 0.3], `low_var_kl` | [0.20, 0.28], `low_var_kl+` |
| Iterations | 3 to 4 reported | 5 | 10 |

The same as the official code: fp32 master weights with bf16 forward, a bf16 export between
stages, and a new optimizer for every stage. `audit/REPORT.md` at the repo root has the sources
and measurements.

## Verifier

`reward/verifier_client.py` is the one path to the verifier: majority voting, solver reward,
and the second stage of benchmark grading.

- Majority voting compares an answer only with existing cluster representatives, stopping at
  the first match. Both directions must agree; the first "no" ends the comparison, so this costs
  little more than one direction.
- Identical strings and pairs of plain integers are decided without the model, which skips about
  half of all comparisons.
- Unparseable answers (`"None"`) only match each other.
- A verifier outage stops training instead of producing zero rewards.

### Tool calls

The model may call a Python tool, in about 5% of verifications and almost always once. That
code is untrusted, because the prompt contains Challenger output. `reward/tool_sandbox.py` runs
it under rlimits, Landlock and seccomp, which need no namespaces and so work inside a container.
It needs Landlock ABI 4 (Linux 6.7+) on x86_64. If confinement cannot be installed, the code does
not run and the model receives a tool error.

## Evaluation

```bash
bash evaluate/run_solver_eval.sh <checkpoint> <out_dir>
```

Runs the 12 math benchmarks of `evaluate/benchmarks.py` and writes `<out_dir>/summary.json`.
Nothing is decoded greedily: every question gets k responses sampled at temperature 1.0, with
no `top_p`, `top_k` or other sampling parameter set, each up to 16384 new tokens. The prompt is
the Solver's: the instruction as the system prompt and the question alone as the user message.
A benchmark's score is the mean over all its responses, mean@k.

| k | Benchmarks (questions) |
|---|---|
| 16 | GSM8K (1,319), MATH-500 (500), Minerva (272), OlympiadBench (674), IMO-AnswerBench v2 (400), BeyondAIME (100) |
| 64 | AMC23 (40), AIME24 (30), AIME25 (30), AIME26 (30), HMMT Feb 2025 (30), HMMT Feb 2026 (33) |

That is 3,458 questions and 64,592 responses for one checkpoint. `audit/tools/build_benchmarks.py`
builds the parquets of AIME26, the two HMMT sets, IMO-AnswerBench and BeyondAIME from their
sources at pinned revisions, and names the sources and their licences.

The answer is the last `\boxed{}` of a response, graded in two stages:

1. verl's `math_verify` scorer, a rule-based comparison with the ground truth.
2. Answers it rejects go to CoSineVerifier-Tool-4B, which decides.

An answer the first stage accepts is final. It is rule-based, so it has its own leniencies: a
comma-separated answer matches in any order, for example. On the 5,965 responses of an earlier
evaluation of Qwen3-4B-Base it accepted 1 answer that CoSineVerifier and a 27B judge had both
rejected.

A response without a `\boxed{}` is wrong. `summary.json` gives, per benchmark, how many answers
each stage accepted, and `no_verdict`: verifications that ended without a verdict and so count
as wrong. Use a new `<out_dir>` for every checkpoint; one that holds another model's responses,
or responses sampled under other settings, is refused.

## wandb

Each stage's trainer logs to its own run as it trains. When an iteration ends,
`reward/merge_iteration_wandb.py` logs the whole iteration to one more run, `rzero_iter<N>_<tag>`
with job type `iteration`, in the background while the next iteration trains:

| Key | Against | Contents |
|---|---|---|
| `challenger_<metric>`, `solver_<metric>` | `challenger_step`, `solver_step` | The trainers' metrics, e.g. `challenger_actor/entropy`, `solver_timing_s/update_actor` |
| `challenger_time/<name>`, `solver_time/<name>` | `challenger_step`, `solver_step` | Seconds per training step |
| `timing/<stage>/<name>` | | Seconds over the iteration |

Parts run once per GPU in parallel count as the slowest GPU. Durations are also kept in
`logs/timing.jsonl` in the iteration's directory, with `logs/wandb_merge.log`. Neither recording nor
merging can stop training; a failed merge leaves a warning and the stage runs. A rerun merges the
iterations it goes through that are not merged yet, and `RZERO_START_ITER` skips earlier ones.

| Stage | Names |
|---|---|
| `challenger` | `total`, `trainer`, `export`, `rollouts`, `rollout_tail`, `reward_total`, `gpu_wait`, `solver_load`, `solver_generate`, `solver_unload`, `verifier_load`, `verifier_cluster`, `verifier_unload`, `bleu` |
| `filter` | `total`, `pool_generate`, `pool_model_load`, `pool_generation`, `answers_phase`, `solver_model_load`, `solver_answers`, `verifier_load`, `verifier_cluster`, `verifier_unload`, `build_dataset` |
| `solver` | `total`, `trainer`, `export`, `verifier_load`, `rollouts`, `rollout_tail`, `reward_total` |
| `iteration` | `total`, the sum of the three stages' totals |

`rollouts` is verl's `timing_s/gen` minus `reward_total`, and `rollout_tail` is the time from the first
finished rollout to the last. `challenger/reward_total` is the reward computation, and the names after
it are its parts.

## Tests

```bash
python -m pytest -q tests -p no:cacheprovider
```
