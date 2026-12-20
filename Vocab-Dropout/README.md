# Vocab-Dropout

Vocabulary Dropout self-play (Challenger + Solver, trained with GRPO on verl), with answers
compared and graded by [CoSineVerifier-Tool-4B](https://huggingface.co/Nanbeige/CoSineVerifier-Tool-4B).

This directory starts from `../R-Zero`, so the baselines can be compared directly: all shared
hyperparameters match, and only the mask below is added. It is ported from the paper
([arXiv 2604.03472](https://arxiv.org/abs/2604.03472)) and its official code
([ARC-ASU/vocab_dropout](https://github.com/ARC-ASU/vocab_dropout) at `5d6b4cf`), which is the
official R-Zero code plus the mask. `audit/REPORT_VOCABDROPOUT.md` at the repo root has the
comparison with both, the measurements and the decisions.

## What differs from `../R-Zero`

| Where | R-Zero | Vocab-Dropout |
|---|---|---|
| Challenger training rollouts | sampled from the full vocabulary | sampled under a mask, a new one every training step: its 128 x 4 rollouts share it, 5 masks a stage |
| Question generation | sampled from the full vocabulary | sampled under a mask, a new one every 256 questions of a GPU's 2,000: 32 masks an iteration |

Everything else is R-Zero's file, byte for byte: the trainer call and the Hydra overrides both
stages share (`grpo_stage.sh`), both rewards, the format check, the prompts, the filter and its
majority-vote pseudo-labels, the whole Solver stage, the verifier and the evaluation.
`tests/test_vocab_mask.py` fails if one of those files drifts. The Challenger stage differs from
R-Zero's in two Hydra keys, `actor_rollout_ref.rollout.agent.default_agent_loop` and
`agent_loop_config_path`, and in `PYTHONPATH`, which gains `rollout/` so that verl's rollout
workers can import the agent loop. The Solver stage's resolved config is R-Zero's.

With `VD_ALPHA=1.0` no mask is sent and a run is R-Zero's.

### The mask

A mask is a set of token ids. The Challenger samples only from it: the other logits are set to
-inf (vLLM's `allowed_token_ids`) before temperature and top_p apply.

| | |
|---|---|
| Drawn ids | Each id below `tokenizer.vocab_size` (151,643 on Qwen3) is kept with probability alpha |
| Protected ids, in every mask | EOS/PAD and the additional special tokens (14 ids), and every token of 42 format strings (44 ids): the `<question>` tags, `\boxed{`, digits, `+ - * /`, brackets, `" : , _ $`, space, newline, `\frac`, `\sqrt`, `\left`, `\right`, `\cdot`, `\times`, `\div` |
| Never allowed | The other 279 ids from `tokenizer.vocab_size` up: `<think>`, the tool-call tokens and unused ids |
| alpha | 0.85 for Qwen3-4B-Base, 0.75 for Qwen3-8B-Base (`VD_ALPHA`, set by the launcher) |
| Seed of a mask | `<VD_SEED>/iter<N>/<phase>/<index>`, with `VD_SEED` 42 by default: no two masks of a run are the same |

The drawn and protected sets are the official code's. The mask is applied only where the
Challenger samples. The actor computes log-probabilities over the full vocabulary, as in the paper,
and the Solver's rollouts, the Solver's answers for the reward and the filter, and the evaluation
are not masked.

How a rollout gets its mask: `data/build_dummy.py` writes alpha and the mask's seed into each row
of the Challenger's prompt parquet, and the agent loop in `rollout/vd_agent_loop.py` adds the
mask of its row to the request. The trainer takes the rows in order, one batch a step, so a step
has one mask. `RZERO_EXTRA_HYDRA` may therefore not set any `data.*` or `rollout.agent.*` key
here. Both places that mask check every response and stop the run if it holds a token outside
its mask.

## What follows from these choices

- **Fewer well-formed questions early on.** On Qwen3-4B-Base, 1,024 responses per setting: 36.1%
  pass the format check without a mask, 30.2% at alpha 0.85 (four runs) and 26.3% at 0.75. The model's usual
  tokens for the format are merged ones such as `>\n\n`, which are not protected; when a mask
  blocks one, the model has to fall back on protected pieces. A mask that blocks `>\n\n` (15% of
  masks at alpha 0.85) passed 19.1% of 256 responses, and one that also blocks `\n\n` and `}}`
  16.4%. In training such a mask covers a whole step.
- **More responses run to the 4096-token limit**: 12.7% without a mask, 16.5 to 18.7% at alpha 0.85
  and 26.0% at 0.75. With the loss averaged over all tokens (verl's default, as in every baseline
  here) those responses carry 62%, 71% and 79% of the tokens. The official code limits training
  responses to 2048 tokens and averages inside micro-batches of 2.
- **Generation costs CPU.** vLLM writes each request's list of about 129,000 allowed ids into a
  mask table on the CPU, and engines started with torch's default thread count contend there:
  1,024 responses took 141 s without a mask, 177 s masked, and 148 s masked with
  `OMP_NUM_THREADS=8`, which question generation therefore sets. In training the cost is small:
  a smoke step's rollouts averaged 12.7 s against R-Zero's 9.9 s, with longer responses.
- **The Solver's label is R-Zero's majority vote, not the Challenger's answer.** The paper trains
  the Solver against the answer the Challenger wrote in `\boxed{}`. Measured on the 651 questions
  of earlier smoke runs that became Solver data, that answer equals none of the Solver's 10
  answers for 63% of them, which would leave their rollouts without a gradient
  (`audit/REPORT_VOCABDROPOUT.md`, section 4.3). The Challenger's answer stays in
  `generated/*.json`, and `audit/tools/measure_challenger_label.py` compares it with the votes.

## Where this departs from the paper and the official code

Kept the same as `../R-Zero`, for the comparison:

| | Paper | Official code | Here |
|---|---|---|---|
| Prompts per step, Challenger / Solver | 16 / 8 | 16 / 32 | 128 / 128 |
| Steps per stage | 6 / 20 | 6 / 20 | 5 / 15 |
| Optimizer updates per stage | not stated | 24 / 100 | 20 / 60 |
| Loss averaging | not stated | per micro-batch, then over micro-batches | over all tokens (verl default) |
| Weight decay | 1e-2 | 1e-2 | 0 |
| Learning rate in a stage's first step | warmup 0 | 0 (a warmup side effect) | 1e-6 |
| Clip range, KL estimator | not stated, `low_var_kl` | [0.2, 0.3], `low_var_kl` | [0.20, 0.28], `low_var_kl+` |
| Max response tokens | 2048 | 2048 in training, 4096 in question generation | 4096 |
| Challenger reward, format OK | `min(p, 1 - p)` inside [0.3, 0.7], else 0, with the BLEU penalty | `max(0, min(p, 1 - p) - r_rep)` | `max(0, 1 - 2\|p - 1/2\| - r_rep)` |
| Challenger reward, format failure | 0 | -1 | `-1 - 1/n` |
| Format check | `<question>` tags and `\boxed{}` | first block; `\boxed\{[^}]+\}`, which cuts a nested answer | strict (R-Zero's) |
| Answer comparison | majority vote | `grade_answer`, either direction | CoSineVerifier, both directions |
| Solver answers, sampling | not stated | top_p 1.0, top_k 40 | top_p 0.99 |
| Question generation prompt | R-Zero's | a word-problem prompt that asks for a worked solution | R-Zero's |
| Question generation, top_p | not stated | 0.95 | 0.99 |
| Solver data band | [0.3, 0.7] | [0.3, 0.7] | [0.25, 0.75] |
| Solver label | the Challenger's answer | the Challenger's answer | the Solver's majority answer |
| Solver reward | 0/1 | 0.9 x correct + 0.1 x `<think>` format | 0/1 |
| Iterations | 5 | 5 | 10 |
| Evaluation | 6 benchmarks, temperature 0.7, `math_verify` | | 12 math benchmarks; shared default temperature 1.0, server evaluation 0.7 (user decision, 2026-11-20) |

Chosen for the mask:

| | Paper | Official code | Here |
|---|---|---|---|
| Protected ids | the question tags and boxed-answer syntax | the 58 ids above | the official code's |
| Drawn ids | the vocabulary | below `tokenizer.vocab_size` | the official code's |
| A new mask | every batch | every batch, but the stream restarts from seed 42 at every stage: all iterations repeat the same 6 training masks | every batch, none repeated in a run |
| Mask unit in training | the batch: 16 prompts x 4 | the same | the step: 128 prompts x 4 |
| Mask unit in question generation | the batch | 256 questions | 256 questions |
| alpha at 4B / 8B | 0.85 best / 0.75 best | README: 0.85 / 0.75 | 0.85 / 0.75 |
| Not ported | train-only and gen-only ablations, annealing, KL-Cov, Clip-Cov, the diversity metrics | also an optional reward-model check in question generation | |

## Install

```bash
bash setup_env.sh /abs/path/to/install_root
cp env.example.sh my_env.sh                   # fill in the paths, then: source my_env.sh
```

An env built for `../R-Zero` works as it is: the mask needs no model and no change to verl.
One node with 4 GPUs is assumed (tested on 4x B200).

## Run

```bash
bash launchers/launch_vd_4b.sh                 # also: launch_vd_8b.sh (not run on this code yet)
SMOKE=1 bash launchers/launch_vd_4b.sh         # tiny end-to-end check
```

`SMOKE=1` runs 1 iteration with 1 Challenger step on 32 prompts, 400 questions and 1 Solver step
on 8 prompts. `RZERO_SMOKE_{NITER,CHAL_STEPS,CHAL_BATCH,NUM_Q,SOLVER_STEPS,SOLVER_BATCH,SOLVER_MINI_BATCH}`
change those numbers; a full run takes no such knobs. A smoke with 400 questions gives each GPU
one mask: `RZERO_SMOKE_NUM_Q=2048` or more makes the engine batch across masks, as a full run
does. The seed rule shows from iteration 2 on (`RZERO_SMOKE_NITER=2`). As in R-Zero, the run stops
if fewer rows than one Solver batch survive the filter.

`VD_ALPHA` and `VD_SEED` override the launcher's alpha and the run's mask seed. The run writes
its model, alpha and seed to `<CKPT_ROOT>/vd_settings` and refuses a `CKPT_ROOT` that holds
another combination, since a rerun skips every stage whose export exists. Everything else in
`../R-Zero/README.md` about exports, disk use, reruns and `cleanup_between_phases.sh` holds here.

## Pipeline and GPU use

R-Zero's layout (`../R-Zero/README.md`). The masked parts are the Challenger's rollout on GPU 0, 1
and question generation on all four. The mask loads no model and holds no GPU memory beyond vLLM's
mask table, 156 MB per engine.

## Hyperparameters

R-Zero's, all of them (`../R-Zero/README.md`): batch 128, mini-batch 32, 5 Challenger and 15
Solver steps per iteration, 10 iterations, lr 1e-6, 8000 questions per iteration, band
[0.25, 0.75].

## Logs

Server evaluation: [inki-server/eval.sh](inki-server/eval.sh) evaluates the base model and
Solver iterations 1–10 at temperature **0.7**, as requested on 2026-11-20. It freezes a separate
evaluation snapshot and writes validated tables to `runs/<run>/eval/benchmark_results.md`.
The shared `evaluate/` defaults remain temperature 1.0; see [server instructions](inki-server/README.md)
for submission and resume commands.

Besides R-Zero's:

- `[vocab-dropout] mask <seed>: alpha=…, N ids allowed`, once per mask and process, in the
  Challenger stage's log and in `generated/_logs/gen_gpu<k>.log`.
- `challenger_prompts.parquet` in the iteration's `logs/` holds each row's `vd_alpha` and
  `vd_mask_seed`.

## Tests

```bash
python -m pytest -q tests -p no:cacheprovider
```

CPU only. `tests/test_vocab_mask.py` covers the mask, the seed rule across processes, the rows'
masks, the agent loop, and the files shared with `../R-Zero`.
