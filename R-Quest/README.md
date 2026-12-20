# R-Quest

R-Quest self-play (Challenger + Solver, trained with GRPO on verl), with answers compared and
graded by [CoSineVerifier-Tool-4B](https://huggingface.co/Nanbeige/CoSineVerifier-Tool-4B).

This directory starts from `../R-Zero`, so the two baselines can be compared directly: all
hyperparameters match, and only the components below differ. Ported from the official
[R-Quest](https://github.com/JinYuanLi0012/R-Quest) `methods/` code where a component is new.

## What differs from `../R-Zero`

| Component | R-Zero | R-Quest |
|---|---|---|
| Initial solver | Qwen3-4B-Base | `jinyuan222/R-Quest-Qwen3-4B-Validity-RL` (the challenger still starts from the base model) |
| Question evaluation | m=10 answers | 9 validity votes, then m=10 fresh answers for questions that pass |
| Diversity term | BLEU cluster share | Novelty, judged by the frozen base model against K=8 batch references |
| Challenger reward | `max(0, 1 - 2\|p - 1/2\| - r_rep)`; `-1 - 1/n` on format failure | below |
| Questions per iteration | 8000 | 10000 |
| Solver data | Band-filtered self-play | The same, among questions the gate passed, plus 10% Terra replay |
| Solver reward | CoSineVerifier 0/1 | The same on self-play rows; the validity table on replay rows |

### Challenger reward

- Format failure: `-0.5`, with the same strict format check as R-Zero.
- Rejected by the gate (`u >= 5/9`, where `u` is the INVALID share of the 9 votes): `1/2 - u`.
- Otherwise: `novelty * min(s, 1 - s)`, where `s` is the majority share of the 10 answers.

`min(s, 1 - s)` is exactly half of R-Zero's `1 - 2|s - 1/2|`, and -0.5 is half of R-Zero's format
penalty up to its `1/n` term (R-Zero's is `-1 - 1/n`, about -1.002 at n = 512). GRPO divides each
group's advantages by their standard deviation, so this common scale cancels out and the two
baselines stay comparable. The gate penalty and the novelty factor have no R-Zero counterpart.

Novelty is 0 if any of the K=8 comparisons says SAME_TYPE, and 1 otherwise. References are sampled
from all the batch's format-OK questions, gate-rejected ones included. An unparseable verdict
counts as neither same nor different. As in the official code it is retried once, but with the same
per-request seed, so a retry mostly repeats the same output.

### Solver reward

Self-play rows use the ordinary math prompt. Replay rows keep the validity-aware prompt and this
table:

| Response | Reward |
|---|---|
| Correct answer, or INVALID on an invalid item | +1 |
| Wrong answer, or an answer to an invalid item | 0 |
| INVALID on a valid item | -0.5 |
| No usable boxed answer | -0.1 |

INVALID is decided by rule, on the final box. Mathematical answers go to CoSineVerifier.

### Where this departs from the official R-Quest

Kept the same as `../R-Zero`, for the comparison:

| | Official | Here |
|---|---|---|
| Solver data band | [0.3, 0.8] | [0.25, 0.75] |
| Solver reward on self-play rows | 0.9 x correct + 0.1 x `<think>` format | 0/1 by correctness |
| Solver max prompt | 2048 | 4096 |
| Weight decay, clip, KL type | its EasyR1 fork's defaults | as in R-Zero |
| Math answers sampling | top_p 1.0, top_k 40 | top_p 0.99, no top_k |
| Rollout batch, Challenger and Solver | 512 | 128 |
| Mini-batch, Challenger / Solver | 4 / 128 | 32 / 32 |
| Answer comparison | `grade_answer` | CoSineVerifier |

The 9 validity votes have no R-Zero counterpart, so they follow the official sampling: temperature
1.0, top_p 1.0, top_k 40.

Other choices:

- Filter math votes: 10, as the paper says and R-Zero uses. The official code uses 9.
- Format failure: -0.5, as the official code does. The paper's text says -1.
- Format check: strict, as in R-Zero, in the reward and at question generation. The official code
  accepts more in both. Its reward keeps the last character of what the box parser returns, and
  that parser returns the string `"None"` when there is no box, so a rollout without any
  `\boxed{}` also passes there; only an empty question or an empty last box fails.
- Too few rows: a full run stops with an error if the mixed dataset, replay included, has fewer than
  128 rows, which takes 116 surviving questions, as the official code does. Above that
  the dataset is reused as often as 128 x 15 = 1920 rows require, and rollouts are sampled afresh.
- INVALID spelling: `\text{INVALID}` counts as INVALID in the gate and the replay reward. The official
  code counts only the bare word. It came up in 1 of 34 INVALID answers in a test run.
- Replay sample: a different seed each round. The official code uses seed 1 every round.

## Install

```bash
bash setup_env.sh /abs/path/to/install_root
cp env.example.sh my_env.sh                   # fill in the paths, then: source my_env.sh
```

`setup_env.sh` builds the training env, clones verl at the pinned revision, applies
`patches/verl-core-rzero-fixes.patch`, and downloads the models and the replay data. An env built
for `../R-Zero` also works, once the validity checkpoint and replay data are downloaded. One node
with 4 GPUs is assumed (tested on 4x B200).

## Run

```bash
bash launchers/launch_rquest_4b.sh
SMOKE=1 bash launchers/launch_rquest_4b.sh     # tiny end-to-end check, about 19 minutes
```

`SMOKE=1` runs 1 iteration with 1 Challenger step on 32 prompts, 400 questions and 1 Solver step
on 8 prompts. `RZERO_SMOKE_{NITER,CHAL_STEPS,CHAL_BATCH,NUM_Q,SOLVER_STEPS,SOLVER_BATCH,SOLVER_MINI_BATCH}`
change those numbers; a full run takes no such knobs. The run stops if fewer rows than one Solver
batch survive the filter. `RZERO_EXTRA_HYDRA` appends Hydra overrides, one per line, to both
trainers; it must not change the step count, which names a stage's export.

Each stage keeps only its HF export, 7.6 GB on the 4B model, and deletes its model and optimizer
shards after exporting. 10 iterations need about 155 GB in `CKPT_ROOT`, plus about 53 GB while a stage
is saving and exporting. Use a new `CKPT_ROOT` after changing hyperparameters, since exports are reused without comparing
settings. Rerunning skips exported stages and restarts an unfinished stage from its beginning.
Stage names start with `rquest_`, so a `CKPT_ROOT` can be shared with an R-Zero run.

Between stages `cleanup_between_phases.sh` kills every process of this account that holds one of
the 4 GPUs, so nothing else may run on them. The GPU layout is set in `env_prelude.sh`.

## Pipeline and GPU use

| Stage | GPU 0, 1 | GPU 2, 3 |
|---|---|---|
| Challenger training | trainer + rollout | per step: solver (votes, answers), then verifier, then novelty judge, each unloaded before the next |
| Question generation | challenger | challenger |
| Filter | load solver, vote and answer, unload; load verifier, cluster, unload | same |
| Solver training | trainer + rollout | trainer + rollout, plus a small verifier on GPU 3 |

During solver training the verifier stays loaded but never competes for compute: the reward
manager waits for the last rollout of the step before grading, and the actor update starts only
after grading returns.

## Hyperparameters

| | Challenger | Solver |
|---|---|---|
| `data.train_batch_size` | 128 | 128 |
| `rollout.n` | 4 | 5 |
| `ppo_mini_batch_size` | 32 | 32 |
| Steps per iteration | 5 | 15 |
| Max prompt / response tokens | 2048 / 4096 | 4096 / 4096 |

Common: 10 iterations (`RZERO_NITER`), lr 1e-6, KL coefficient 0.01, clip [0.20, 0.28], rollout
temperature 1.0, top_p 0.99. Each iteration generates 10000 questions, takes 9 validity votes
(temperature 1.0, top_p 1.0, top_k 40) and, on those that pass, m=10 math answers (temperature 1.0,
top_p 0.99), and keeps questions with majority share in [0.25, 0.75].

Novelty judge: temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5, 1024 tokens, raw prompt
without a chat template, seed 42. References: K=8, seed 43.

Replay: 10% of the mixed solver dataset, from the train split of
[R-Quest-Validity-RL](https://huggingface.co/datasets/jinyuan222/R-Quest-Validity-RL), at a pinned
revision.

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

Server evaluation for the completed 10-iteration run uses **temperature 0.7**, approved on
2026-11-20, via [`inki-server/eval.sh`](inki-server/eval.sh). It freezes a separate evaluation
snapshot and retains the 12 benchmarks, mean@16/mean@64, 16384-token limit, prompts and grading
described above. The shared evaluator's default remains 1.0. See the
[server evaluation instructions](inki-server/README.md) for submission and automatic Markdown reports.

## wandb

Each stage's trainer logs to its own run as it trains. When an iteration ends,
`reward/merge_iteration_wandb.py` logs the whole iteration to one more run, `rquest_iter<N>_<tag>`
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
| `challenger` | `total`, `trainer`, `export`, `rollouts`, `rollout_tail`, `reward_total`, `gpu_wait`, `solver_load`, `solver_generate`, `solver_unload`, `solver_votes`, `solver_answers`, `verifier_load`, `verifier_cluster`, `verifier_unload`, `judge_total`, `judge_load`, `judge_generate` |
| `filter` | `total`, `pool_generate`, `pool_model_load`, `pool_generation`, `answers_phase`, `solver_model_load`, `solver_votes`, `solver_answers`, `verifier_load`, `verifier_cluster`, `verifier_unload`, `build_dataset` |
| `solver` | `total`, `trainer`, `export`, `verifier_load`, `rollouts`, `rollout_tail`, `reward_total` |
| `iteration` | `total`, the sum of the three stages' totals |

`rollouts` is verl's `timing_s/gen` minus `reward_total`, and `rollout_tail` is the time from the first
finished rollout to the last. `challenger/reward_total` is the reward computation, and the names after
it are its parts. `solver_votes` and `solver_answers` are inside `solver_generate`, and `judge_load` and `judge_generate` are inside `judge_total`.

## Tests

```bash
python -m pytest -q tests -p no:cacheprovider
```

`RQUEST_OFFICIAL_DIR` points the port checks at an official R-Quest checkout; without one they are
skipped.
