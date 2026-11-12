# R-Palette

**You are the owner and long-term maintainer of this codebase, and its design is up to you.**

Research repo. `R-Zero/`, `R-Quest/`, `R-Diverse/` and `Vocab-Dropout/` are baselines for the paper's comparison; `R-Palette-Ours/` (our method) is not in the repo yet. Baseline numbers go into the paper, so a change that alters training behaviour is a research decision, not a cleanup.

Read `audit/REPORT.md` and `audit/REPORT_FINAL.md` (Korean) before changing R-Zero or R-Quest. The first lists every known difference from the papers and official code and what was measured; the second is the final audit, which also records the grader change and the script simplification made after the first. Where they disagree, the final one is current. `audit/REPORT_RDIVERSE.md` (Korean) is the same for R-Diverse: the paper against its supplementary code, the measurements, the decisions and the reviews; `R-Diverse/README.md` is its current state. `audit/REPORT_VOCABDROPOUT.md` (Korean) and `Vocab-Dropout/README.md` are the same pair for Vocab-Dropout.

**Vocab-Dropout is implemented and reviewed but not yet smoke-tested in its final form: `Vocab-Dropout/TODO.md` lists what is left before a full run. Start there when resuming it.**

## Environment (this server, 4x B200)

- Install root: `/home/mlilab/rpalette_env` (built with `R-Quest/setup_env.sh`; serves all three baselines once R-Diverse's two models are downloaded).
  - `venv/` training env (Python 3.12, vLLM 0.11.0, torch 2.8.0). It also runs the evaluation. `venv-eval/` (vLLM 0.23) is left over from the removed 27B judge and nothing uses it.
  - `verl/` at commit `accb1a07` with `patches/verl-core-rzero-fixes.patch` applied, installed editable.
  - `env.sh` exports `RZERO_VENV`, `RZERO_ENV_FILE`, `OUT_ROOT`, `CKPT_ROOT`. `rzero.env` holds `WANDB_MODE=offline`; put a real `WANDB_API_KEY` there to log online. The scripts no longer require `HF_TOKEN`.
- Models and data are in `~/.cache/huggingface`: `Qwen/Qwen3-4B-Base`, `Nanbeige/CoSineVerifier-Tool-4B`, `jinyuan222/R-Quest-Qwen3-4B-Validity-RL`, dataset `jinyuan222/R-Quest-Validity-RL`, and for R-Diverse `Qwen/Qwen2.5-Coder-7B-Instruct` and `jinaai/jina-code-embeddings-1.5b`. Runs are offline (`HF_HUB_OFFLINE=1`). `Qwen/Qwen3.8-27B` (56 GB) is still in the cache but unused.
- `/home/mlilab/verl`, `/home/mlilab/venvs/*` and `/home/mlilab/J-Zero-ablation-1108` belong to another project (J-Zero) and are not usable for this repo. They were absent on 2026-11-11, when this server's home directory was new and the install root had to be rebuilt; if they are there, do not modify them.
- `/tmp` is mounted noexec: a script placed there does not run, and a `PATH` entry there is skipped silently.

## Running

```bash
source /home/mlilab/rpalette_env/env.sh
export OUT_ROOT=/home/mlilab/rpalette_env/outputs/<run> CKPT_ROOT=/home/mlilab/rpalette_env/checkpoints/<run> WANDB_DIR=$OUT_ROOT
SMOKE=1 bash R-Zero/launchers/launch_rzero_4b.sh      # about 18 min per iteration on this server
SMOKE=1 bash R-Quest/launchers/launch_rquest_4b.sh
SMOKE=1 RZERO_SMOKE_NITER=2 bash R-Diverse/launchers/launch_rdiverse_4b.sh   # memory and replay first act in iteration 2
SMOKE=1 RZERO_SMOKE_NITER=2 RZERO_SMOKE_CHAL_STEPS=2 RZERO_SMOKE_NUM_Q=2048 bash Vocab-Dropout/launchers/launch_vd_4b.sh   # see Vocab-Dropout/TODO.md
bash R-Zero/launchers/launch_rzero_4b.sh              # full run, 10 iterations: ask the user first
bash R-Zero/evaluate/run_solver_eval.sh <hf checkpoint> <new out_dir>
cd R-Zero && python -m pytest -q tests -p no:cacheprovider   # same in R-Quest, R-Diverse and Vocab-Dropout; CPU only, about 90 s
```

- Use a new `CKPT_ROOT` and `OUT_ROOT` per run. A rerun skips every stage whose export exists and does not compare settings.
- A stage keeps only its bf16 HF export (7.6 GB), at `<CKPT_ROOT>/<stage>/global_step_<steps>/actor/huggingface`. Smoke knobs: `RZERO_SMOKE_{NITER,CHAL_STEPS,CHAL_BATCH,NUM_Q,SOLVER_STEPS,SOLVER_BATCH,SOLVER_MINI_BATCH}`. A full run reads no batch-size or step knob from the environment.
- `RZERO_EXTRA_HYDRA` appends Hydra overrides (one per line) to both trainers; a later duplicate key wins. It must not set the step count.
- Between stages `cleanup_between_phases.sh` kills every process of this account that holds a CUDA context on GPUs 0-3, whatever started it. Never run it, or anything that calls it, while another job uses those GPUs. Its test replaces `nvidia-smi` with a bash function and checks that before it runs.
- Layout: `env_prelude.sh` (environment, GPU layout, helpers), `grpo_stage.sh` (the trainer call and the HF export, shared by `challenger_train.sh` and `solver_train.sh`), `reward/prompts.py` (the one definition of the prompts and of the solver's answer sampling).
- Files that are identical in `R-Zero/` and `R-Quest/` (check with `diff -rq`) must stay identical: fix both. `R-Diverse/` shares every file with `R-Zero/` except the ones `R-Diverse/tests/test_sam_map.py` lists, and that test fails when a shared file drifts. `Vocab-Dropout/` does the same with `tests/test_vocab_mask.py`.
- R-Diverse keeps its memory bank in `<CKPT_ROOT>/rdiverse_memory_<tag>/iter<N>.npz`. Iteration t needs the files of 1..t-1, so they go with the exports when a run is moved or resumed.

## Facts established by the audits (2026-11-11 and 2026-11-12)

Each item was measured or re-read in code; details and evidence are in `audit/REPORT.md` and `audit/REPORT_FINAL.md`.

- No code bug that invalidates training was found. Stage hand-off, reward formulas, GRPO grouping, reward-to-sample pairing and question-to-label pairing are correct. R-Zero's BLEU cluster share and box extraction equal the official functions on 2,560 real rollouts.
- Updates per stage: Challenger 5 steps x 4 = 20 optimizer updates, Solver 15 x 4 = 60 (read from the optimizer state). Official R-Zero does about 128 Challenger updates per stage and official R-Quest 512, both on 4x the rollouts (512 prompts per step, here 128).
- Loss aggregation is verl's default `token-mean`. The papers and official code average per response. About 10% of early Challenger responses hit the 4096-token cap and carry more than half of the loss weight.
- Precision: fp32 master weights and optimizer state, bf16 forward, bf16 weights pushed to vLLM, and a bf16 HF export between stages (`verl/model_merger/fsdp_model_merger.py:169,181`). After a full-length stage the export differs from its start in 7.2% (Challenger) and 10.2% (Solver) of parameters; 81-87% of the fp32 update is dropped. R-Quest measures the same (7.2% and 9.9%). Behaviour learned inside a stage is kept, because forward and rollout use the same bf16 cast. The official code and the official R-Quest checkpoint show the same.
- A Challenger stage does train: format pass rate went 39% -> 88% in 5 steps, and its export generated 91.8% well-formed questions. R-Quest at full settings: 34% -> 85%, validity pass 19% -> 49%, and 92.0% well-formed questions.
- Generation stops only on `<|endoftext|>` (151643); `<|im_end|>` is not a stop token. Measured on 1,820 responses of the base model and the R-Quest initial solver: neither `<|im_end|>` nor `<|im_start|>` is ever generated, so nothing needs fixing there.
- The format check is stricter than the official one on purpose (README). On the base model it rejects 38% of what the official check accepts; after 5 training steps 6%.
- Official code details that differ from the papers: first training step of every stage runs at lr 0; Challenger reward is `min(p,1-p) - r_rep` without the clamp; format failure scores -1 (R-Zero paper says 0) or -0.5 (R-Quest paper says -1); solver reward is 0.9*correct + 0.1*format; filter uses m=9 and band [0.3, 0.8].
- The Hydra overrides with no effect on this code path (`data.truncation`, `reward.reward_manager.module.name`, `algorithm.kl_ctrl.kl_coef`, `rollout.val_kwargs.*`, `ref.fsdp_config.param_offload`) were removed in the final audit. The resolved config of both stages is the same before and after, apart from paths, the unused `module.name` and the Solver's unused `val_files`. `actor.grad_clip` is a dead key; `optim.clip_grad` is the live one.
- R-Quest replay data (1,943 rows) has no overlap with the 7 benchmarks.
- `evaluate/run_solver_eval.sh` now records the model and subsample in `<out_dir>/responses/.eval_source` and refuses a mismatch, because existing responses are reused.
- Benchmark grading (`evaluate/grade_responses.py`): the last `\boxed{}` goes to verl's rule-based `math_verify`; answers it rejects go to CoSineVerifier-Tool-4B, which decides. No box is wrong. `summary.json` gives per benchmark `rule_correct`, `verifier_correct`, `no_boxed` and `no_verdict`. The earlier pipeline (CoSineVerifier, then a Qwen3.8-27B judge) and its judge env were removed; the judge had been running with TRTLLM attention, the configuration its own patch was meant to switch off, because vLLM 0.23 ignores `VLLM_ATTENTION_BACKEND` and nothing set the patch's switch.
- Qwen3-4B-Base on the 7 benchmarks, old pipeline: MATH-500 72.40, Minerva 45.22, OlympiadBench 41.54, GSM8K 82.34, AMC23 43.36, AIME24 10.73, AIME25 7.50. The current pipeline differs by less than 1 point except on Minerva, which drops by about 6.6: see `audit/REPORT_FINAL.md` for its scores.
- Minerva has 69 questions in a "Subproblem k" format. The base model answers the one asked and then writes further subproblems of its own up to the 4096-token limit, so its last box answers a question nobody asked: 16 of its responses are wrong by the last box although an earlier box is right. Trained solvers stop sooner, so part of any gain over the base model on Minerva is this.
- A model served through `vllm serve` is capped at its `generation_config.json`'s `max_new_tokens`, which is 2048 for Qwen3-4B-Base and every export trained from it, and absent in the R-Quest validity checkpoint. No path here is affected: the trainers, the reward server, the filter and the evaluation pass explicit `SamplingParams` (measured: evaluation responses reach 4096 tokens). A new stage that serves a solver over the OpenAI API would be.
- The benchmark parquets match their public sources in every question and answer (AIME25: 12 questions differ in typesetting only; Minerva: one answer written `\arcsin` instead of `np.arcsin`).
- CoSineVerifier is called with the model repo's prompts byte for byte, but greedily and with 1024 new tokens per turn, where the repo's `demo.py` samples at temperature 0.6 with 2048. Every verification without a verdict seen so far ended at the 1024-token limit; they count as mismatches.
- Timing on this server: R-Zero iteration about 2 h 20 min at full settings (estimate from a full-length stage run with 2,000 questions); R-Quest iteration 2 h 16 min at full settings (measured: Challenger 41 min, question generation and filter 72 min, Solver 21 min); smoke about 18 min per iteration for R-Zero and 16 min for R-Quest; the 7-benchmark evaluation of one checkpoint about 6 min.

## R-Diverse (added 2026-11-12)

Details and evidence are in `audit/REPORT_RDIVERSE.md`; `R-Diverse/README.md` describes the code.

- The supplementary code (OpenReview; the official GitHub repo was empty) is the official R-Zero code plus SAM, MAP and memory replay, with the same training config. So `R-Diverse/` is `R-Zero/` plus those three, and every shared file is R-Zero's. The resolved Hydra config of both stages equals R-Zero's apart from paths, names and the wandb project.
- SAM: `Qwen/Qwen2.5-Coder-7B-Instruct` writes a `solver` function for each question (greedy, the supplementary prompt), `jinaai/jina-code-embeddings-1.5b` embeds it with mean pooling. Mean pooling is the supplementary code's and not the model card's; it gives random question pairs a cosine of 0.55, the paper's Figure 4 value, and the thresholds fit only that.
- With those embeddings 99.98% of questions exceed both MAP thresholds, so `p_map` is always on: about 0.35, standard deviation 0.065. SAM clusters hold 85-92% of well-formed rollouts in clusters of two or more, where BLEU holds 3-12%.
- The code model failed on 1 of 10,532 questions. Its greedy output is not reproducible: 9 of 435 codes changed on an identical rerun and 49 beside a generating solver server, which moved `r_rep` by 0.006 and `p_map` by 0.001 on average.
- In a Challenger reward step SAM runs on GPUs 2,3 beside the solver's answer servers (code model at 0.15 of the GPU, then the embedder, as separate processes); after the filter it runs on all 4 GPUs. Measured: 60 code-model start-ups beside a generating server succeeded, the solver's answers took about 9 s longer, memory peaked at 156 of 179 GiB.
- A 3-iteration smoke passed, and `audit/tools/check_rdiverse_rewards.py` recomputed every logged reward and solver dataset from the logs. No full-length iteration has been run: the distribution of `p_map` against other iterations' questions and the time per iteration (estimated 2 h 25 min) are not measured.
- Decisions made by the user on 2026-11-12 (D1-D6 in the report): reward `min(s, 1-s) - r_rep - p_map` without clamp (paper Eq. 11, not R-Zero's form); `-1 - 1/n` for a format failure, which is not sent to the code model; `-10` when the code model returns no solver; `r_rep` over all n rollouts; the memory bank holds the questions of the solver's data band [0.25, 0.75]; replay is 30% of the solver data, uniform over earlier iterations, seeded by the iteration, and a short memory gives what it has with a warning; 10 iterations; no general-reasoning benchmarks.

## Vocab-Dropout (added 2026-11-13)

Details and evidence are in `audit/REPORT_VOCABDROPOUT.md`; `Vocab-Dropout/README.md` describes the code and `Vocab-Dropout/TODO.md` what is left.

- The method (arXiv 2604.03472, official code `ARC-ASU/vocab_dropout` @ `5d6b4cf`) is the official R-Zero code plus a mask on the Challenger's sampling: each token id is kept with probability alpha, a new mask per batch, applied through vLLM's `allowed_token_ids` in training rollouts and in question generation. So `Vocab-Dropout/` is `R-Zero/` plus the mask in those two places, and every other file is R-Zero's. The Challenger stage's resolved config differs from R-Zero's in the two `rollout.agent` keys; the Solver stage's is the same.
- verl is not patched: `rollout/vd_agent_loop.py` is a custom agent loop registered through verl's own `agent_loop_config_path`, and a rollout's mask is named in its row of the Challenger's prompt parquet. The mask needs no model and no GPU memory.
- Decisions made by the user (2026-11-12 and 13; N1-N6 in the report): alpha 0.85 for 4B and 0.75 for 8B; only the main method; the Solver's label stays R-Zero's majority vote, not the Challenger's `\boxed{}` answer the paper uses (measured: that answer equals none of the Solver's 10 answers for 63% of the questions that become Solver data); one mask per training step and per 256 generated questions; mask seeds that never repeat within a run (the official code repeats the same 6 masks in every iteration); the official code's 58 protected ids; R-Zero's question-generation prompt (the official code generates Solver questions with a different, word-problem prompt than the paper states).
- Measured on Qwen3-4B-Base: the strict format check passes 36.1% of responses without a mask, 30.2% at alpha 0.85 and 26.3% at 0.75; a mask that blocks the token `>\n\n` (15% of masks) passes 19%. Responses reaching the 4096-token cap go from 12.7% to about 17% and 26%. vLLM 0.11.0 enforces the mask (0 tokens outside it in 4.3 million generated).
- Several masked vLLM engines started without a thread limit contend on the CPU (each request writes about 129,000 ids into a mask table), so question generation sets `OMP_NUM_THREADS=8`.
- The untrusted clone at `/home/mlilab/vocab_dropout` is read, never imported or run: the mask's construction is retyped in `rollout/vocab_mask.py` and in `audit/tools/measure_vocab_mask.py`.

## Decisions (made by the user on 2026-11-11, after reading the audit)

These settings are fixed for R-Zero and R-Quest, and R-Palette-Ours must use the same ones so the comparison is fair.

- Export between stages stays bf16, as in the official code.
- Batch sizes stay as they are: `data.train_batch_size=128`, `ppo_mini_batch_size=32` for both stages.
- Loss aggregation stays verl's default (`token-mean`).
- Weight decay stays off (0.0).
- The strict format check stays.
- `R-Zero/README.md` now lists the differences from the paper and the official code in one compact table; keep it in step with the scripts.
- Benchmark grading is math_verify first, then CoSineVerifier on what it rejects, on the last `\boxed{}` of the whole response. The user rejected two additions on 2026-11-11: cutting a response where it runs on into a new subproblem, and a numeric tolerance. Reason given: grading a response that did not end properly as correct by cutting it is unfair. Do not add either without asking.
- Launchers: Qwen3-4B-Base and Qwen3-8B-Base stay; the Llama launcher was deleted. The 8B launcher has not been run on this code.

## Working rules for this repo

- The user owns the design. Fix confirmed errors minimally and attach a test or a measurement; put design-level differences in the report as options instead of changing them. Reason: every hyperparameter here is part of a published comparison.
- Ask before: committing to `main`, pushing, starting a full baseline run, touching J-Zero files, deleting anything other than smoke outputs.
- Measure instead of concluding from reading. Two claims that looked certain from the code were wrong or needed numbers: generation running past `<|im_end|>` (measured: never happens with these models), and the size of the bf16 export loss.
- Audit tools are in `audit/tools/` (`measure_precision.py`, `inspect_rollouts.py`, `compare_official_rzero.py`, `measure_turn_overrun.py`, `export_fp32.py`, `compare_graders.py`; for R-Diverse `measure_sam.py`, `measure_sam_colocation.py`, `check_rdiverse_rewards.py`). `measure_precision.py` needs the fp32 FSDP shards, which `export_hf` in `grpo_stage.sh` deletes after export; the audits ran a scratch copy with its two `find ... -exec rm -rf` lines removed.
- Run GPU jobs for an audit from a snapshot of the code (`git archive`), not from the working tree: bash reads a script as it runs, so editing a running script breaks the run.
