# R-Diverse

R-Diverse self-play (Challenger + Solver, trained with GRPO on verl), with answers compared and
graded by [CoSineVerifier-Tool-4B](https://huggingface.co/Nanbeige/CoSineVerifier-Tool-4B).

This directory starts from `../R-Zero`, so the baselines can be compared directly: all shared
hyperparameters match, and only the components below differ. They are ported from the paper
([arXiv 2602.13103](https://arxiv.org/abs/2602.13103)) and from its supplementary code on
OpenReview, which is the official R-Zero code plus these components; the official GitHub repo was
empty when this was written.

## What differs from `../R-Zero`

| Component | R-Zero | R-Diverse |
|---|---|---|
| Repetition penalty | Share of the step's rollouts in the question's BLEU cluster | The same share, with clusters from Skill-Aware Measurement (SAM) |
| Memory penalty | none | Memory-Augmented Penalty (MAP) against the questions of all earlier iterations |
| Challenger reward | `max(0, 1 - 2\|p - 1/2\| - r_rep)`; `-1 - 1/n` on format failure | `min(s, 1 - s) - r_rep - p_map`; `-1 - 1/n` on format failure; `-10` without solver code |
| After the filter | nothing | The questions in the band, with pseudo-labels, codes and embeddings, go to the memory bank |
| Solver data | Band-filtered self-play | The same, plus 30% replay rows from the memory bank, from iteration 2 on |

Everything else is R-Zero's file, byte for byte: the trainer call and the Hydra overrides both
stages share (`grpo_stage.sh`), the format check, the prompts, the solver's answer sampling, the
filter's answers and majority vote, the solver reward, the verifier and the evaluation.
`tests/test_sam_map.py` fails if one of those files drifts. Outside it are the files that differ:
the two stage scripts, which change no Hydra override, only the memory-bank and replay steps; the
script that builds the solver's parquet; and `env_prelude.sh`, `cleanup_between_phases.sh` and
`setup_env.sh`, by a few lines each (the wandb project and SAM's memory share, the worker's name
among the processes to kill, the two models to download).

In iteration 1 the memory bank is empty, so `p_map` is 0 and there is no replay: the run differs
from R-Zero only in the repetition penalty and the form of the reward.

### Skill-Aware Measurement

A question is turned into a canonical Python `solver` function by a code model, and that code is
embedded. Two questions are similar when their embeddings' cosine is high.

| | |
|---|---|
| Code model | `Qwen/Qwen2.5-Coder-7B-Instruct`, the chat template with one user message, greedy, at most 1024 tokens, stop string `</CODE>` |
| Code | What follows `<CODE>`, or a markdown code block; valid if it contains `def solver`, also when the response was cut at 1024 tokens (0.7% of them) |
| Embedding | `jinaai/jina-code-embeddings-1.5b`, mean of the last hidden state over the attention mask, L2-normalized, at most 1024 tokens, fp32 |
| Clusters | Agglomerative, average linkage on `1 - cosine`, threshold 0.3 |

These are the supplementary code's settings. The pooling is not the embedding model card's
(last token, with an instruction): mean pooling gives random question pairs a cosine of 0.55 on
average, the value in the paper's Figure 4, and the model card's way gives 0.30, which the paper's
thresholds do not fit.

### Challenger reward

Over one step's whole rollout batch of n = 128 x 4 = 512:

- Format failure, by R-Zero's strict check: `-1 - 1/n`. It is not sent to the code model.
- Format OK, but the code model's response has no solver: `-10`.
- Otherwise: `min(s, 1 - s) - r_rep - p_map`, the paper's Eq. (11) with alpha = beta = 1 and no
  clamp. `s` is the majority share of the solver's 10 answers, logged as `p_hat`.
- `r_rep` is the share of the n rollouts in the question's SAM cluster.
- `p_map = 0.5 [max cos - 0.5]+ + 0.5 [mean cos - 0.25]+`, the cosines being those between the
  question and every row of the memory bank.

### Memory bank and replay

- After the filter of iteration t, the questions with majority share in [0.25, 0.75], the solver's
  new data, are encoded and written to `<CKPT_ROOT>/rdiverse_memory_<tag>/iter<t>.npz` with their
  pseudo-labels. A question without solver code stays in the solver's data but not in the memory.
- One file per iteration, written in one rename. A stage that is run again rewrites its own file.
  Rows are never deduplicated or dropped.
- Iteration t reads iterations 1..t-1, and stops if one of them is missing or was made with other
  SAM settings.
- Replay: `floor(n * 0.3 / 0.7)` rows for n new rows, a uniform sample over all earlier iterations
  seeded by t, with the pseudo-labels they were stored with. A memory that holds fewer gives
  all it has, and the log line `[replay]` then carries a warning and the share that resulted. That
  takes more than 2.33 times as many new rows as the memory has, so in practice only iteration 2
  can meet it.

## What follows from these choices

- **`p_map` is always on.** With these embeddings both thresholds are exceeded by practically
  every question (99.98% of 4,587 measured), so it is not a penalty that switches on for
  near-duplicates: it is 0.35 on average with a standard deviation of 0.065. GRPO's normalization
  removes its mean; its spread and that of `r_rep` (0.05) are each a third to a half of the
  uncertainty term's (0.15).
- **Replay displaces new questions.** A Solver stage draws 128 x 15 = 1,920 prompts either way, so
  about 1,344 of them are this iteration's questions, against 1,920 in R-Zero. The official run
  draws 7,680, more than its mixed dataset holds.
- **A format failure costs less here than in the supplementary code.** There the empty question
  also goes to the code model, which invents a problem for it; all failures then share one code,
  form the batch's largest cluster and carry both penalties (about -2.1 early in a stage). Here
  the gap between an average well-formed rollout and a failure is about 1.2 in iteration 1 and
  0.9 afterwards, when `p_map` applies.
- **A well-formed rollout with solver code can score below a failure** in principle (the minimum
  is -1.63). None of 253 measured did; the reward's log line counts them as `below_format_failure`.
- **`-10` flattens its group**: the other three rollouts of the prompt get nearly equal
  advantages. The code model failed on 1 of 10,532 questions. A failure's question and response
  are printed to the stage's log, and a SAM call in which more than half of the questions, and
  more than 10, get no code stops the run.
- **R-Zero here is not R-Diverse minus its components**: its reward keeps the R-Zero paper's
  form, with twice the uncertainty term and a clamp at 0.

## Where this departs from the official R-Diverse

Kept the same as `../R-Zero`, for the comparison:

| | Official | Here |
|---|---|---|
| Prompts per step | 512 | 128 |
| Prompts per optimizer update | 128 | 32 (4 updates per step in both) |
| Loss averaging | per micro-batch, then over micro-batches | over all tokens (verl default) |
| Weight decay | 1e-2 | 0 |
| Learning rate in a stage's first step | 0 (a warmup side effect) | 1e-6 |
| Clip range, KL estimator | [0.2, 0.3], `low_var_kl` | [0.20, 0.28], `low_var_kl+` |
| Format check | last block; a missing `\boxed{}` passes | strict |
| Answer comparison | `grade_answer`, either direction | CoSineVerifier, both directions |
| Solver answers | 10 in the reward, 9 in the filter; top_p 1.0, top_k 40 | 10 in both; top_p 0.99 |
| Question generation, top_p | 0.95 | 0.99 |
| Solver data band | [0.3, 0.8] | [0.25, 0.75] |
| Solver reward | 0.9 x correct + 0.1 x `<think>` format | 0/1 |
| Solver max prompt | 2048 | 4096 |
| Iterations | 5 | 10 |
| Evaluation | 10 benchmarks, GPT-4o recheck | 12 math benchmarks, mean@16/64; default temperature 1.0. The [Inki server evaluation](inki-server/README.md#벤치마크-평가) uses 0.7 by user decision (2026-11-20), matching its R-Zero run. |

Chosen for the R-Diverse components:

| | Paper | Supplementary code | Here |
|---|---|---|---|
| Reward, format failure | not stated | `-1 - r_rep - p_map` of an invented problem's code | `-1 - 1/n` |
| Reward, no solver code | not stated | -10 | -10 |
| `r_rep` denominator | the batch | rollouts with code, which includes the failures | the batch |
| Cluster threshold | not stated | 0.3 | 0.3 |
| Code model | Qwen2.5-Coder-7B | Qwen2.5-Coder-7B-Instruct | the Instruct model |
| Retries of the code model | not stated | 3, at temperature 0 | none: the one measured failure failed again on both retries |
| Embedding pooling | not stated | mean | mean |
| Memory bank rows | majority share in [0.3, 0.8] | the same, with code | the solver's data band, [0.25, 0.75], with code |
| Replay sample | 30% of the data | uniform, unseeded; fewer if the memory is short | uniform, seeded by the iteration; fewer if the memory is short, with a warning |
| Memory bank file | — | one file, appended to | one file per iteration |
| GPUs | 8 | trainer and reward models share all 8 through vLLM's sleep mode | below |

## Install

```bash
bash setup_env.sh /abs/path/to/install_root
cp env.example.sh my_env.sh                   # fill in the paths, then: source my_env.sh
```

`setup_env.sh` builds the training env, clones verl at the pinned revision, applies
`patches/verl-core-rzero-fixes.patch`, and downloads the models. An env built for `../R-Zero`
also works, once the code model and the embedder are downloaded (18 GB). One node with 4 GPUs is
assumed (tested on 4x B200).

## Run

```bash
bash launchers/launch_rdiverse_4b.sh
SMOKE=1 bash launchers/launch_rdiverse_4b.sh   # tiny end-to-end check
```

`SMOKE=1` runs 1 iteration with 1 Challenger step on 32 prompts, 400 questions and 1 Solver step
on 8 prompts. `RZERO_SMOKE_{NITER,CHAL_STEPS,CHAL_BATCH,NUM_Q,SOLVER_STEPS,SOLVER_BATCH,SOLVER_MINI_BATCH}`
change those numbers; a full run takes no such knobs. Memory and replay first act in iteration 2,
so check them with `RZERO_SMOKE_NITER=2` or more. As in R-Zero, the run stops if fewer rows than
one Solver batch survive the filter; replay rows do not count toward that. `RZERO_EXTRA_HYDRA`
appends Hydra overrides, one per line, to both trainers; it must not change the step count, which
names a stage's export.

Each stage keeps only its HF export, 7.6 GB on the 4B model, and deletes its model and optimizer
shards after exporting. 10 iterations need about 155 GB in `CKPT_ROOT`, plus about 53 GB while a
stage is saving and exporting; the memory bank adds about 0.2 GB. Use a new `CKPT_ROOT` after
changing hyperparameters, since exports and memory files are reused without comparing settings.
Rerunning skips exported stages and restarts an unfinished stage from its beginning. Stage names
start with `rdiverse_`, so a `CKPT_ROOT` can be shared with another baseline's run.

Between stages `cleanup_between_phases.sh` kills every process of this account that holds one of
the 4 GPUs, so nothing else may run on them. The GPU layout is set in `env_prelude.sh`.

## Pipeline and GPU use

| Stage | GPU 0, 1 | GPU 2, 3 |
|---|---|---|
| Challenger training | trainer + rollout | per step: load solver, answer, unload; load verifier, cluster, unload. SAM runs beside the solver |
| Question generation | challenger | challenger |
| Filter | load solver, answer, unload; load verifier, cluster, unload | same |
| Memory bank | SAM | SAM |
| Solver training | trainer + rollout | trainer + rollout, plus a small verifier on GPU 3 |

SAM is two phases of one process per GPU: the code model, which exits, then the embedder. Its two
models are never loaded together. A phase that lasts 30 minutes stops the run.

- In a Challenger reward step SAM needs only the questions, so it runs on the two reward GPUs while
  the solver's servers answer. The code model is given 0.15 of the GPU (`RDIVERSE_CODER_MEM_UTIL`)
  next to the solver's 0.7. Measured on one step's 435 questions: SAM takes 58 to 76 s and the
  solver's answers 5.6 minutes, about 9 s longer for it; 60 start-ups of the code model beside a
  generating server all succeeded, and the GPUs peaked at 156 of 179 GiB.
- After the filter the band's questions are split over all 4 GPUs.

The code model is greedy but not reproducible: vLLM's batches form differently from run to run,
and near-ties then fall the other way. Of 435 questions, 9 got another code when the same run was
repeated, 49 when it ran beside the solver, and 66 in a batch of 10,533. The other code is usually
close (cosine 0.96 on average), so the penalties move little: beside the solver against alone,
`r_rep` by 0.006 and `p_map` by 0.001 on average. A question in the memory bank may thus carry a
slightly different code than it had in a reward step.

## Hyperparameters

| | Challenger | Solver |
|---|---|---|
| `data.train_batch_size` | 128 | 128 |
| `rollout.n` | 4 | 5 |
| `ppo_mini_batch_size` | 32 | 32 |
| Steps per iteration | 5 | 15 |
| Max prompt / response tokens | 2048 / 4096 | 4096 / 4096 |
| Reward | above | CoSineVerifier match against the pseudo-label (0/1) |

Common: 10 iterations (`RZERO_NITER`), lr 1e-6, KL coefficient 0.01, clip [0.20, 0.28], rollout
temperature 1.0, top_p 0.99. Each iteration generates 8000 questions, takes m=10 solver answers per
question (temperature 1.0, top_p 0.99), and keeps questions with majority share in [0.25, 0.75].
SAM and MAP: alpha = beta = 1, gamma = 0.5, tau_max = 0.5, tau_mean = 0.25, replay ratio 0.3.

## Logs

- The trainer's rollout dump (`logs/rollouts_challenger/<step>.jsonl`) has, per rollout, `score`,
  `format`, `code_ok`, `p_hat`, `r_rep`, `p_map`, `max_sim` and `mean_sim`.
- `logs/sam_steps/step<k>.npz` keeps the codes and embeddings each step's penalties were computed
  from, so that they can be recomputed independently.
- `logs/timing.jsonl` gains `sam_code`, `sam_embed` and `sam_wait` in the `challenger` stage, which
  loses `bleu`, and `memory_update` with its own `sam_code` and `sam_embed` in the `filter` stage.
  `sam_wait` is the time the reward waited for SAM after the solver had finished: seconds in a
  smoke run, and none expected at full settings, where the solver answers for minutes.

The verifier, the evaluation and the wandb merge are R-Zero's; see `../R-Zero/README.md`.

## Measurements

`../audit/tools/measure_sam.py` applied SAM to the 10,532 distinct questions of a full-length
R-Quest iteration (`../audit/measurements/rdiverse_sam.json`), and
`../audit/tools/measure_sam_colocation.py` ran SAM beside the solver's servers
(`../audit/measurements/rdiverse_sam_colocation.json`). `../audit/tools/check_rdiverse_rewards.py`
recomputes a run's challenger rewards and solver datasets from its logs, with the first tool's own
clustering and penalty.

## Tests

```bash
python -m pytest -q tests -p no:cacheprovider
```
