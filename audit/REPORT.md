# R-Zero / R-Quest baseline 감사 보고서

- 대상: `R-Zero/`, `R-Quest/` (branch `audit/baselines`, 기준 commit `b16031d`)
- 감사일: 2026-11-11
- 환경: 4x B200, 새 install root `/home/mlilab/rpalette_env` (verl `accb1a07` + `patches/verl-core-rzero-fixes.patch`, vLLM 0.11.0, torch 2.8.0)
- 대조한 자료: R-Zero 논문(arXiv 2508.05004, ICLR 2026 판), 공식 R-Zero 코드(`Chengsong-Huang/R-Zero` @ `5699329`), R-Quest 논문(arXiv 2610.04299), 공식 R-Quest 코드(`JinYuanLi0012/R-Quest` @ `73e5d0e`)

> **최종 감사 안내 (2026-11-11).** 이 보고서 뒤에 최종 감사를 했고 코드가 바뀌었습니다. 결과는 `audit/REPORT_FINAL.md`에 있습니다. 이 보고서에서 더는 맞지 않는 부분:
> - 평가 생성(Z18): 2026-11-13에 benchmark 12개, temperature 1.0의 mean@16 또는 mean@64, 최대 16384 token으로 바뀌었고 greedy는 없어졌습니다(`audit/REPORT_FINAL.md` 10절).
> - 평가 채점(Z18, M1의 파일 이름, M6, L13, L15, 7.3절의 평가 안내): CoSineVerifier 후 27B judge 방식은 없어졌고, 지금은 math_verify 후 CoSineVerifier입니다. `llm_recheck.py`, `judge_failures`, judge env는 삭제됐습니다.
> - L3(더 큰 step 디렉터리를 export)와 L5(효과 없는 Hydra override)는 해결됐습니다.
> - 본문의 줄 번호(`challenger_train.sh:176` 등)는 `13e57e2` 기준입니다. 학습 호출과 export는 `grpo_stage.sh`로 옮겨졌습니다.
> - 머리말의 공식 R-Quest commit `73e5d0e`는 잘못 적은 것입니다(R-Zero repo의 commit). 공식 R-Quest의 HEAD는 `085c8ac`입니다.

이 보고서에서 쓰는 용어는 다음과 같습니다.

- **stage**: Challenger 학습 한 번 또는 Solver 학습 한 번. 한 iteration은 Challenger stage와 Solver stage로 이루어집니다.
- **training step**: rollout을 한 번 모으고 그 rollout으로 학습하는 단위. Challenger stage는 5 step, Solver stage는 15 step입니다.
- **optimizer update**: AdamW가 weight를 한 번 바꾸는 단위. 한 training step 안에 여러 번 일어납니다.
- **export**: stage가 끝난 뒤 다음 stage가 읽도록 저장하는 HF 형식 checkpoint.

## 1. 결론 요약

**지금 코드로 baseline을 돌릴 수 있습니다. 학습 결과를 무효로 만드는 코드 버그는 찾지 못했습니다.** 다만 공식 코드와 다른 설정 두 가지가 baseline 숫자를 바꾸므로, 본 실행 전에 6절의 결정(특히 D2, D3)을 먼저 내리시기를 권합니다.

- **확인된 오류와 수정**: 결과를 조용히 틀리게 만들 수 있는 오류 1건을 고쳤습니다(평가 디렉터리를 다시 쓰면 다른 모델의 응답을 채점하던 문제, M1). 문서 오류 1건도 고쳤습니다(R-Quest README와 주석의 틀린 설명, L1). 학습 코드는 바꾸지 않았습니다.
- **고치지 않고 결정으로 남긴 것 (심각도 높음 2건)**:
  - H1. Challenger의 optimizer update 수가 공식 코드의 1/6(R-Zero), 1/25(R-Quest)이고 step당 rollout 수는 1/4입니다. R-Zero README에는 이것이 차이라는 표시가 없습니다.
  - H2. loss를 token 평균으로 집계해서 4096 token에 잘린 응답 약 10%가 gradient의 절반 이상을 차지합니다. 논문 식과 공식 코드는 응답별 평균입니다.
- **bf16 rounding 실측 (요청하신 항목)**: 학습 효과는 사라지지 않습니다. 본 설정과 같은 step 수로 실측하니 Challenger stage(update 20회) 뒤 export에서 값이 바뀐 parameter는 7.2%, Solver stage(60회) 뒤에는 10.2%였고, fp32 변화량의 81~87%는 export에서 버려집니다. 그래도 stage 안에서 나타난 행동 변화(Challenger 형식 통과율 39% → 88%)는 export에 그대로 남습니다. 공식 코드도 같은 방식이고 공식 checkpoint도 같은 수준(8~12%)입니다. 권고는 현재 방식 유지입니다(5절).
- **정상으로 확인한 것**: stage 사이 checkpoint 인계, reward 식(README와 차이 0, 공식 함수와 차이 0), GRPO advantage, reward와 sample의 대응, 질문과 pseudo-label의 대응, tokenizer와 chat template, benchmark 누출 없음, verl patch가 결과를 바꾸지 않음(4.4절).
- **smoke test**: R-Zero와 R-Quest 학습 pipeline 모두 end-to-end로 통과했습니다(7절). 평가 smoke는 7개 dataset 중 6개를 정상 채점했고, 마지막 dataset에서 재검 judge가 멈췄습니다(M6).
- **차이표**: R-Zero 22개 항목, R-Quest 23개 항목을 논문·공식 코드와 대조했습니다(2절). R-Quest README는 2개 문장 외에는 코드와 일치했습니다. R-Zero README는 논문·공식과 다른 점 여러 개를 차이로 적지 않습니다(M5).

숫자로 본 요약:

| 구분 | 개수 |
|---|---|
| 결과를 무효로 만드는 코드 버그 | 0 |
| 고친 오류 | 2 (M1, L1) |
| 결정이 필요한 높은 심각도 설정 차이 | 2 (H1, H2) |
| 중간 심각도 항목 (M0~M6) | 7, 그중 1개 수정 |
| 낮은 심각도 항목 (L1~L15, L13은 M6으로 옮김) | 14, 그중 1개 수정 |
| 미확인 항목 | 6 |


## 2. 논문 / 공식 코드 대비 차이표

"README" 열은 해당 디렉터리의 `README.md`가 그 차이를 **차이로서** 적고 있는지를 뜻합니다. 값만 적혀 있고 논문·공식 코드와 다르다는 표시가 없으면 "값만"이라고 적었습니다. "영향" 열은 baseline 숫자에 미칠 영향의 크기에 대한 제 판단입니다(큼 / 중간 / 작음 / 없음).

### 2.1 R-Zero

| # | 항목 | 논문 | 공식 코드 | 현재 구현 | README | 영향 |
|---|---|---|---|---|---|---|
| Z1 | step당 rollout 수 (prompt 수 × n) | 명시 없음 ("Global Batch Size 128"만 있음) | Challenger 512×4 = 2048, Solver 512×5 = 2560 (`examples/config.yaml:8` `rollout_batch_size: 512`) | Challenger 128×4 = 512, Solver 128×5 = 640 (`challenger_train.sh:28`, `solver_train.sh:85`) | 값만 | 큼. 한 iteration에 쓰는 데이터가 1/4입니다. Solver가 한 iteration에 보는 질문 행은 1,920개(공식 7,680개)입니다. |
| Z2 | stage당 optimizer update 수 | 정해지지 않음(step당 rollout 수가 없음) | Challenger: `global_batch_size=16` → update당 64개, step당 32회, 첫 step은 lr 0(Z5)이라 실효 4×32 = 128회. Solver: update당 640개, step당 4회, 실효 14×4 = 56회 | Challenger: update당 128개, step당 4회, 5×4 = **20회**. Solver: update당 160개, step당 4회, 15×4 = **60회** (optimizer state의 `step`으로 확인) | 없음 | 큼. Challenger의 update 수가 공식의 약 1/6입니다(4절 H1). |
| Z3 | loss 집계 방식 | 응답별 token 평균을 낸 뒤 응답 평균 (식 `1/G Σ 1/|o_i| Σ_t`) | micro-batch(기기당 Challenger 2개, Solver 1개) 안에서 token 평균 후 평균. Solver는 논문 식과 같고 Challenger도 거의 같음 (`verl/workers/actor/dp_actor.py:230-274`) | mini-batch 전체의 **token 평균** (verl 기본 `loss_agg_mode: token-mean`, `core_algos.py:1168-1173`) | 없음 | 중간~큼. 긴 응답이 loss를 지배합니다. 4096 token에 잘린 응답 약 10%가 token의 절반 이상을 차지했습니다(4절 H2). |
| Z4 | weight decay | 1e-2 | 1e-2 (`examples/config.yaml:38`) | 0.0 (`challenger_train.sh:122`) | 없음 | 작음. lr 1e-6에서 decay는 update당 1e-8 비율입니다. |
| Z5 | 첫 training step의 lr | 명시 없음 | 0. warmup 비율 0에서 `lr_lambda(0)=min(1, 0/max(1,0))=0`이고 scheduler는 training step마다 한 번 진행 (`verl/utils/torch_functional.py:197-198`, `verl/workers/fsdp_workers.py:498`) | 1e-6 (smoke log `actor/lr:1e-06`, step 1) | 없음 | 작음. 공식 코드의 부작용으로 보이며, 현재 구현이 논문 의도에 더 가깝습니다. |
| Z6 | PPO clip 범위 | 명시 없음 | 0.2 / 0.3, dual clip 3.0 (`verl/workers/actor/config.py:82-84`) | 0.20 / 0.28, dual clip 3.0 | 값만 | 작음 |
| Z7 | KL 항 | 계수 1e-2 | `low_var_kl`, 계수 1e-2 | `low_var_kl+`, 계수 0.01. 값은 같고 gradient만 `0.5·(logp − logp_ref)²`의 것을 씁니다 (`core_algos.py:2139-2151`) | 값만 | 작음. smoke에서 KL loss는 1e-4 수준입니다. |
| Z8 | Challenger reward (형식 통과) | `max(0, (1 − 2|p̂ − ½|) − r_rep)` | `min(p̂, 1 − p̂) − r_rep`. clamp 없음. 불확실성 항이 논문의 절반이라 penalty 비중이 2배 (`caller_penalty.py:131`) | 논문 식 (`reward/challenger_reward.py:258`) | 식은 있음. 공식 코드와 다르다는 표시는 없음 | 작음~중간. 실제 rollout 2,560개에서 두 식의 reward 상관은 0.990~0.998입니다. |
| Z9 | Challenger reward (형식 실패) | 0 | `−1 − r_rep` (빈 문자열은 혼자 cluster가 되어 `−1 − 1/n`) | `−1 − 1/n` (공식 코드) | 값은 있음. 논문은 0이라는 표시는 없음 | 중간. 논문 식이면 형식 실패와 "너무 쉬운 문제"가 같은 0점이 됩니다. |
| Z10 | 형식 검사 | `<question>` tag 검사 | 마지막 `<question>` 블록만 있으면 통과. `\boxed{}`가 없어도 통과(parser가 문자열 `"None"`을 돌려줌) | tag 한 쌍, `\boxed{}` 정확히 1개, placeholder 거부 (`reward/answer_equiv.py:69-92`) | 있음 (엄격하다고 명시) | 중간. base model의 rollout 512개 중 공식 기준 321개, 현재 기준 199개 통과(공식이 받는 것의 38%를 거부). 5 step 학습 뒤에는 483개 대 452개(6%)로 줄어듭니다. |
| Z11 | 답 비교(다수결, Solver reward) | 다수결 / pseudo-label 일치 | `mathruler.grade_answer`, 어느 한 방향이라도 맞으면 같은 답 | CoSineVerifier. 다수결은 양방향 모두 맞아야 같은 답 | 있음 | 중간. 의도된 변경입니다. |
| Z12 | Solver 답 sampling (p̂ 계산, filter) | top-p 0.99 | top_p 1.0, top_k 40 (`start_vllm_server.py:51-58`) | top_p 0.99, top_k 없음 (논문) | 있음 (코드 주석) | 작음 |
| Z13 | 질문 생성 sampling | 명시 없음 | top_p 0.95 (`question_generate.py:94-100`) | top_p 0.99 | 값만 | 작음 |
| Z14 | filter의 답 개수 m | 10 | 9 (`question_evaluate/evaluate.py:36`) | 10 (논문) | 값만 | 작음 |
| Z15 | filter 구간 | 다수 답이 3~7개 (δ = 0.25) | [0.3, 0.8] (`scripts/solver_train.sh:14`) | [0.25, 0.75] (논문) | 값만 | 작음~중간 |
| Z16 | Solver reward | 0/1 | 0.9×정답 + 0.1×`<think>` 형식 (`examples/reward_function/math.py`) | 0/1 (논문) | 값만 | 작음 |
| Z17 | iteration 수 | 본문 표는 3회, 그림은 4회까지 | `main.sh`는 5회 | 10회 | 값만 | 설계 선택. R-Quest 논문이 R-Zero를 10 round까지 비교합니다. |
| Z18 | 평가 채점 | GPT-4o judge, AMC/AIME는 mean@32, 나머지 greedy | 생성 후 GPT-4o 재검 | CoSineVerifier 1차 채점 후 Qwen3.8-27B 재검. mean@32는 temperature 0.6 | 있음 | 방법 간 동일 채점이면 비교는 공정합니다. 논문 숫자와 직접 비교는 어렵습니다. |
| Z19 | precision | "BF16 mixed precision" | fp32 master weight, FSDP bf16, export는 bf16 (`scripts/model_merger.py:128`) | 같음 (5절) | 없음 | 공식과 같습니다(4절 M0, 5절). |
| Z20 | 생성 중단 token | 명시 없음 | `tokenizer.eos_token_id`만 | 같음 | 없음 | 공식과 같습니다. 실측상 문제 없음(4.4절). |
| Z21 | stage 사이 optimizer / lr 상태 | 명시 없음 | 매 stage 새로 시작 | 매 stage 새로 시작 (`trainer.resume_mode=disable`) | 있음 | 공식과 같습니다. |
| Z22 | 최대 길이 | 명시 없음 | prompt 2048 / 응답 4096 | Challenger 2048 / 4096, Solver 4096 / 4096 | 값만 | 없음 |

### 2.2 R-Quest

R-Quest README의 "Where this departs from the official R-Quest" 표에 이미 있는 항목은 "있음"으로 표시했습니다. README의 각 문장을 코드와 공식 코드로 대조했고, 틀린 문장 2개는 고쳤습니다(4절 L1).

| # | 항목 | 논문 | 공식 코드 | 현재 구현 | README | 영향 |
|---|---|---|---|---|---|---|
| Q1 | step당 rollout 수 | 512 prompt ("batch마다 2,048개 후보") | 512 prompt | 128 prompt | 있음 | 큼 (Z1과 같음) |
| Q2 | Questioner의 stage당 optimizer update 수 | 표 7: 입력 512, 응답 4, actor global batch 4 (공식 코드와 같은 값) | `QUESTIONER_GLOBAL_BATCH_SIZE=4` → update당 16개, step당 **128회**, 실효 4×128 = 512회 (`scripts/questioner_train_penalty.sh:138`, `verl/workers/fsdp_workers.py:131-136`) | step당 4회, 20회 | mini-batch 값(4 대 32)만 있고 update 수 차이는 없음 | 큼. 공식의 약 1/25입니다. |
| Q3 | Solver의 update | 명시 없음 | step당 4회, update당 640개 | step당 4회, update당 160개 | 있음 (mini-batch 값) | 중간 |
| Q4 | 첫 training step의 lr | 명시 없음 | 0 (Z5와 같은 코드) | 1e-6 | 없음 | 작음 |
| Q5 | loss 집계 | 명시 없음 | micro-batch별 token 평균 (Z3) | mini-batch token 평균 | 없음 | 중간~큼 (Z3) |
| Q6 | weight decay / clip / KL 종류 | 명시 없음 | 1e-2 / 0.2, 0.3 / `low_var_kl` | 0.0 / 0.20, 0.28 / `low_var_kl+` | 있음 (값은 없음) | 작음 |
| Q7 | Questioner reward | 형식 실패 −1, gate 기각 ½ − u, 통과 novelty × min(s, 1−s) | 형식 실패 **−0.5**, 나머지 같음 | 공식 코드와 같음 | 있음 | 없음 |
| Q8 | 형식 검사 | 명시 없음 | `\boxed{}`가 없어도 통과 (Z10) | 엄격 | 있음. 공식 코드 설명이 틀려서 고쳤습니다 | 중간 |
| Q9 | 질문 생성 sampling | 명시 없음 | top_p 0.95 | top_p 0.99 | 없음 | 작음 |
| Q10 | validity gate | 9표, 과반 INVALID면 기각 | 9표, 5표 이상 | 같음 (bare vote 0~9표에서 판정·penalty 동일 확인) | 있음 | 없음 |
| Q11 | INVALID 판정 | 마지막 box가 INVALID | `strip().casefold() == "invalid"` | `\text{...}` 계열 wrapper도 인정 | 있음 (`\text{INVALID}`만 언급. 실제로는 `\textbf{}` 등도 인정) | 작음 |
| Q12 | gate 뒤 수학 답 sampling | top-p 1.0, top-k 40 | 같음 | top_p 0.99 (R-Zero와 맞춤) | 있음 | 작음 |
| Q13 | filter의 답 개수 | 10 | 9 | 10 | 있음 | 작음 |
| Q14 | filter 구간 | [0.3, 0.8] | [0.3, 0.8] | [0.25, 0.75] | 있음 | 작음~중간 |
| Q15 | novelty | K = 8, base model이 판정 | prompt, sampling, seed, 참조 추출, 재시도, 집계 | 모두 동일 (같은 입력으로 실행해 비교: label 36건, 참조 추출 11건, 집계 차이 0) | 있음 | 없음 |
| Q16 | novelty를 판정하는 대상 | 전체 | 형식 통과 전체 | gate 통과분만 | 없음 | 없음(reward 동일). log의 novel 개수만 달라집니다. |
| Q17 | replay | 혼합 데이터의 10% | seed 1 고정 | seed = iteration 번호 | 있음 | 작음 |
| Q18 | replay 데이터 repo | — | `jinyuan222/rzero-validity-rl-terra-v1-clean-v1` | `jinyuan222/R-Quest-Validity-RL`, 같은 revision `c3b9307`, train 1,943행 | repo 이름만 있음 | 없음 |
| Q19 | Solver reward (self-play 행) | 0.9×정답 + 0.1×형식 | 같음 | 0/1 | 있음 | 작음 |
| Q20 | 초기 Solver | Validity-RL checkpoint | 같음 | `jinyuan222/R-Quest-Qwen3-4B-Validity-RL` | 있음 | 설계. R-Zero는 base에서 시작합니다. |
| Q21 | round 수 | 본 표 5회, 확장 10회 | 기본 5회 | 10회 | 값만 | 설계 선택 |
| Q22 | validity prompt | `Question:` 접두어 있음 (부록 A.5) | 접두어 없음 | 공식 코드와 byte 단위 동일 | 없음 | 없음(초기 Solver가 공식 코드로 학습됨) |
| Q23 | 채점 예외 처리 | — | 예외 시 score −1 → reward = novelty × (−1). filter는 해당 질문을 조용히 버림 | 예외 시 실행 중단 | 있음 (Verifier 절) | 없음 |


## 3. 점검 범위

방법 표기: **정독** = 파일 전체를 읽음, **실측** = 실행해서 실제 값을 확인함, **대조** = 같은 입력을 공식 코드와 현재 구현에 넣어 출력을 비교함, **위임** = 서브에이전트가 조사하고 제가 핵심 줄을 다시 읽어 확인함.

### 3.1 파일

| 파일 (R-Zero 기준. R-Quest에서 내용이 같으면 한 번만 읽음) | 방법 | 결과 |
|---|---|---|
| `run_rzero.sh`, `run_rquest.sh`, `launchers/*.sh`, `env_prelude.sh`, `env.example.sh`, `setup_env.sh` | 정독, 실측(smoke) | 문제 없음. stage 인계 경로를 log로 확인(6절). |
| `challenger_train.sh`, `solver_train.sh` (두 디렉터리) | 정독, 실측 | Hydra override 중 효과 없는 키 5개(L5). 나머지 값은 resolved config와 일치. |
| `reward/challenger_reward.py` (두 디렉터리) | 정독, 실측, 대조 | reward 식이 README와 일치. BLEU cluster 비율이 공식 함수와 일치(rollout 2,560개에서 차이 0). |
| `reward/rzero_batch_manager.py` | 정독, 위임(verl 쪽 입력 형태), 실측 | 응답 decode와 index 대응이 올바름. |
| `reward/solver_reward.py` (두 디렉터리), `reward/answer_equiv.py`, `reward/verifier_client.py`, `reward/cosine_prompts.py` | 정독, 실측, 대조(box 추출) | box 추출이 mathruler와 일치(2,560건 차이 0). verdict 없는 응답을 불일치로 처리(M4). |
| `reward/tool_sandbox.py` | 정독 | smoke에서 tool 호출 32회, sandbox 오류 0회. |
| `reward/rzero_timing.py`, `reward/merge_iteration_wandb.py` | 정독(후자는 제어 흐름만) | logging 전용. 학습에 영향 없음. |
| `vllm_service/*`, `verifier_service/*`, `wait_gpu_free.sh`, `cleanup_between_phases.sh` | 정독, 실측 | 문제 없음. |
| `question_gen/*`, `question_filter/*` (두 디렉터리), `data/build_dummy.py` | 정독, 실측 | 질문과 pseudo-label 대응 확인(59행 모두 일치). prompt가 공식 코드와 byte 단위 동일. |
| `evaluate/run_solver_eval.sh`, `gen_eval_responses.py`, `llm_recheck.py`, `serve_recheck_judge.sh` | 정독 | 정독, 실측(평가 smoke) | 6개 dataset 채점 정상. 결과 재사용 문제 수정(M1). judge 정지 시 처리 문제(M6). |
| `evaluate/qwen38_nothink.jinja` | 읽지 않음 | judge 모델의 chat template 파일입니다. 내용 검증 대상에서 제외했습니다. |
| `R-Quest/reward/novelty.py`, `judge_worker.py`, `validity.py`, `validity_solver.jinja` | 정독, 위임, 대조 | 공식 코드와 동작 일치(2.2절 Q10, Q15). |
| `patches/verl-core-rzero-fixes.patch` | 정독, 위임 | 7개 hunk 모두 이 경로의 학습 결과를 바꾸지 않음. |
| `patches/vllm023-disable-trtllm-attn.patch` | 읽지 않음 | 평가용 judge 환경(vLLM 0.23)에만 적용됩니다. |
| `tests/*.py` (두 디렉터리) | 실행 | R-Zero 59개 통과, R-Quest 93개 통과 / 4개 skip(공식 checkout 경로 미지정 시 skip). |
| `benchmarks/data/*.parquet` | 실측 | 행 수 확인. replay 데이터와의 중복 0건(4.4절). |
| `requirements/*.txt`, `LICENSE`, `.gitignore` | 읽지 않음 | 설치 결과만 확인(고정 버전 288개 설치됨). |

### 3.2 verl / vLLM 내부 경로 (pinned commit, patch 적용 상태)

| 경로 | 방법 | 결과 |
|---|---|---|
| worker·rollout·reward 경로 결정 (`engine_workers.py`, `agent_loop.py`, `reward_loop.py`) | 위임 | `FSDPEngineWithLMHead` + async vLLM replica + `SingleTurnAgentLoop`. reward는 sample별로 호출되고 결과가 같은 sample에 붙음. |
| dtype (`workers/engine/fsdp/transformer_impl.py:234-240, 351-358, 410-412, 841`) | 위임 + 직접 재확인 + 실측 | master fp32, forward는 bf16, vLLM sync는 bf16 cast. |
| export (`model_merger/fsdp_model_merger.py:169,181`) | 직접 정독 + 실측 | 항상 bf16으로 cast. |
| advantage, loss, KL (`trainer/ppo/core_algos.py`) | 위임 + 직접 재확인 | 2.1절 Z3, Z7. advantage 식은 표준 GRPO. |
| mini-batch 산수 (`ray_trainer.py:1312-1313`, `engine_workers.py:261,278`) | 위임 + 직접 재확인 + 실측(optimizer `step`) | 2.1절 Z2. |
| dataloader, epoch 상한 (`main_ppo.py:488-496`, `ray_trainer.py:1424`) | 위임 + 직접 재확인 | L7, L8. |
| 생성 중단·잘림 처리 (`vllm_async_server.py:502-588`, `single_turn_agent_loop.py:71-75`) | 위임 + 실측 | 4.4절 "생성 중단 token". |
| vLLM 자동 dtype (`vllm/config/model.py:1647-1670`) | 직접 정독 | fp32 checkpoint는 bf16으로 내려서 실행. |

### 3.3 확인하지 못한 것

- **평가의 전체 실행**: 7개 benchmark 전체 평가는 돌리지 않았습니다. 4% 표본으로만 돌렸고, 그중 aime25는 judge가 멈춰 6개 표본의 재검이 빠졌습니다(M6).
- **R-Quest의 본 설정 길이 실행**: R-Quest는 smoke(1 step)만 돌렸습니다. precision 측정과 step별 추이는 R-Zero에서만 실측했습니다. 두 baseline의 trainer 설정이 같으므로 결과도 같을 것으로 보지만 확인한 것은 아닙니다.
- **3회 이상의 iteration**: stage 인계는 iteration 2까지만 실행으로 확인했습니다. 3회 이후는 같은 코드 경로입니다.
- **8B, Llama launcher**: 실행하지 않았습니다(4.5절).
- **fp32 export를 vLLM이 읽는지**: 코드상으로는 bf16으로 내려 읽습니다. 시제품 export를 vLLM에 실제로 올려 보지는 못했습니다.
- **H1, H2를 바꿨을 때 최종 점수가 어떻게 달라지는지**: 측정하지 않았습니다. 본 실행 규모의 비교가 필요합니다.


## 4. 기술적 오류와 위험 목록

심각도 기준은 "baseline 숫자를 바꾸는가, 비교를 불공정하게 만드는가, 학습 효과를 없애는가"입니다. 각 항목의 "출처"는 요청서의 예시 항목에서 나온 것(예시)인지, 그 밖에서 새로 찾은 것(신규)인지를 뜻합니다. "독립 검토"는 제 결론을 받지 않은 서브에이전트가 코드만 보고 따로 찾은 항목이며, 제가 다시 확인한 것만 넣었습니다.

### 4.1 심각도 높음

코드가 틀린 것은 아니지만 baseline 숫자를 바꾸는, README에 차이로 적히지 않은 설정입니다. 본 실행 전에 결정이 필요합니다.

**H1. Challenger의 optimizer update 수가 공식 코드의 1/6(R-Zero), 1/25(R-Quest)이고, step당 rollout 수는 1/4입니다.** (신규, 미수정, 결정 D2)
- 근거: 2절 Z1, Z2, Q2. 현재 구현은 Challenger stage당 20회, Solver stage당 60회입니다(optimizer state의 `step` 값 20을 직접 확인). 공식 R-Zero의 Challenger는 lr이 0이 아닌 update가 128회, 공식 R-Quest는 512회입니다. Solver는 횟수는 비슷하지만(56회 대 60회) update당 표본이 640개 대 160개입니다.
- 영향: Challenger가 한 iteration에 움직이는 양이 공식보다 작습니다. 다만 "학습이 안 된다"는 뜻은 아닙니다. 본 설정 길이로 돌린 Challenger stage에서 형식 통과율이 38.9%에서 88.3%로 올랐습니다(5.4절). 영향의 방향(공식 숫자보다 좋아지는지 나빠지는지)은 측정하지 못했습니다.
- README: R-Zero README에는 값만 있고 공식과 다르다는 표시가 없습니다. R-Quest README에는 batch 값의 차이는 있으나 update 수의 차이는 없습니다.

**H2. loss가 token 평균이라 긴 응답이 gradient를 지배합니다.** (예시 "loss aggregation", 미수정, 결정 D3)
- 근거: resolved config `loss_agg_mode: token-mean`, `core_algos.py:1168-1173`. 논문 식과 공식 코드는 응답별 평균입니다(Z3).
- 측정: Challenger 첫 step에서 응답의 8.6~11.7%가 4096 token에 잘렸고, 이 응답들이 전체 token의 절반 이상을 차지했습니다(smoke: 15개 × 4096 token, 전체 97.7k token 중 약 63%). `pg_loss`가 token 가중 advantage 평균의 부호만 바꾼 값과 같았습니다(update가 1회뿐인 smoke에서 0.2804 대 −0.2804로 정확히 일치, 본 설정 길이의 step 1에서 0.2979 대 −0.2966). 응답 단위 평균이면 group 정규화 때문에 0에 가까워야 하는 값입니다. 본 설정 길이의 5 step 내내 −0.30 ~ −0.56이었습니다.
- 영향: 잘린 장문 응답 몇 개가 update 방향의 절반 이상을 정합니다. 실제로 5 step 동안 Challenger가 배운 것은 형식과 길이였고, 형식 통과 질문의 평균 p̂(0.43~0.44)와 평균 reward(0.62~0.66)는 변하지 않았습니다. 응답별 평균으로 바꾸면 난이도 신호의 비중이 커집니다(그 효과의 크기는 측정하지 않았습니다).
- 고치는 방법: Hydra override 한 줄(`actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean`)입니다. 코드 수정 없이 `RZERO_EXTRA_HYDRA`로도 줄 수 있습니다(뒤에 온 중복 키가 이기는 것을 확인했습니다).

### 4.2 심각도 중간

**M0. bf16 export가 stage에서 쌓인 변화 중 격자를 넘지 못한 부분을 버립니다.** (예시, 미수정, 결정 D1)
- 근거: `verl/model_merger/fsdp_model_merger.py:169,181`이 모든 tensor를 `bfloat16()`으로 바꿔 저장합니다. 다음 stage는 그 export를 fp32로 올려서 시작하고 optimizer도 새로 만듭니다.
- 측정(5절): 본 설정 길이의 Challenger stage(update 20회) 뒤에 fp32 weight는 99.99%가 바뀌었지만 export에서는 7.2%만 값이 바뀌었고, 변화량(L1)의 12.7%만 남았습니다.
- 영향: 학습이 사라지지는 않습니다. forward와 rollout도 같은 bf16 cast를 쓰므로 stage 안에서 실제로 나타난 행동 변화는 export에 그대로 들어 있습니다(export로 만든 질문의 형식 통과율 91.8%). 버려지는 것은 아직 격자를 넘지 못한 누적분이고, 그래서 크기가 큰 weight의 느린 변화는 iteration을 거듭해도 누적되지 않습니다.
- 공식 코드와의 관계: 공식 코드도 같은 방식입니다(`scripts/model_merger.py:128,139`). 공식이 배포한 R-Quest 초기 Solver도 base 대비 8~12%의 weight만 다릅니다. 재구현의 버그가 아니라 원 방법의 성질이므로 고치지 않았습니다.

**M1. 평가 디렉터리를 다시 쓰면 다른 모델의 응답을 채점해 새 모델 이름으로 보고했습니다.** (예시 "이전 run의 파일 재사용", 독립 검토에서도 발견, **수정함**: commit `a913889`)
- 근거: `evaluate/gen_eval_responses.py:189-192`가 응답 파일이 있으면 생성을 건너뛰고, `run_solver_eval.sh`는 그 파일을 채점해 `summary.json`에 새 모델 경로를 적었습니다. 같은 `<out_dir>`로 다른 checkpoint를 평가하거나, `SOLV_DP_TOTAL` 부분 평가 뒤에 전체 평가를 하면 발생합니다.
- 수정: `responses/.eval_source`에 모델과 subsample을 기록하고, 다르면 모델을 올리기 전에 중단합니다. 같은 모델의 중단된 평가를 이어 하는 기능은 그대로입니다.
- 검증: `tests/test_eval_reuse.py` 3개(두 디렉터리). 수정 전 스크립트에서는 실패함을 확인했습니다.

**M2. 형식 검사가 공식 코드보다 엄격해서 유효 질문이 줄어듭니다.** (신규 측정, README에 있음, 미수정, 결정 D5)
- 측정: base model의 같은 128개 rollout에서 공식 기준 82개 통과, 현재 기준 51개 통과(`audit/tools/compare_official_rzero.py`).
- 영향: 학습 초기에 Challenger가 받는 −1 penalty가 늘어납니다. 다만 Challenger가 5 step 안에 형식을 배우므로(통과율 88%) 데이터 부족으로 이어지지는 않았습니다. 본 설정 길이 실행에서 질문 2,000개 중 803개가 Solver 데이터가 됐습니다(8,000개면 약 3,200행. 128행 미만이면 실행이 멈춥니다). 의도된 선택이므로 고치지 않았습니다.

**M3. Solver가 답을 box에 넣지 못한 경우가 하나의 "답"으로 묶여 Challenger reward를 올립니다.** (독립 검토, 공식 코드와 동일, 미수정)
- 근거: `reward/answer_equiv.py:49-63`이 box가 없으면 문자열 `"None"`을 돌려주고, 다수결에서 `"None"`끼리 한 cluster가 됩니다. 10개 중 5개가 box 실패이고 나머지가 제각각이면 p̂ = 0.5로 reward가 최대입니다.
- 측정: smoke filter에서 121개 질문 중 35개의 다수 답이 `"None"`이었습니다. 이 질문들은 Solver 데이터에서는 빠집니다(`upload_to_parquet.py:37`). base Solver의 답 중 17~18%가 box가 없었습니다.
- 영향: Challenger가 "Solver가 길이 제한에 걸리는 문제"로 끌릴 수 있습니다. 공식 코드의 동작을 그대로 옮긴 것이고 코드 주석에 의도가 적혀 있습니다.

**M4. verifier가 verdict를 내지 못하면 "다른 답"으로 처리합니다.** (예시 "실패한 요청을 0점 처리", 미수정)
- 근거: `reward/verifier_client.py:223-226`(HTTP 400), `:268-274`(verdict 없음).
- 측정: 모델이 판정한 비교 중 verdict가 없는 것은 smoke에서 295건 중 5건(1.7%), 본 설정 길이 실행의 filter에서 12,695건 중 61건(0.48%)이었습니다. 대부분 token 제한 때문이며 stats log에만 남습니다.
- 영향: 다수결 cluster가 갈라져 p̂가 낮아지고, Solver reward가 0이 됩니다. 비율이 낮아 영향은 작지만 조용히 일어납니다. README의 "verifier 장애 시 학습 중단"은 연결 실패에만 해당합니다.

**M5. R-Zero README가 논문·공식 코드와 다른 점을 적지 않습니다.** (신규, 미수정)
- weight decay 0.0(Z4), rollout 수(Z1), update 수(Z2), loss 집계(Z3), 형식 실패 reward가 논문과 다름(Z9), iteration 10회(Z17)가 차이라는 표시 없이 값만 있거나 아예 없습니다. 이 보고서의 2.1절이 그 목록입니다.

**M6. 평가의 재검 judge가 멈추면 그 dataset은 1차 채점 점수로 남고, 멈춤 처리에 최대 약 27분이 걸립니다.** (예시 "조용히 실패하는 지점", 평가 smoke에서 실제로 발생, 미수정)
- 측정: 평가 smoke에서 6개 dataset은 정상 채점됐습니다(judge 판정 139건 모두 "No", upgrade 0건, box 없음 9건). 7번째 dataset(aime25)의 재검 중 judge(vLLM 0.23, Qwen3.8-27B)가 요청 1건을 잡은 채 생성 속도 0 token/s로 멈췄습니다(`judge_serve.log`, GPU 사용률 100%). 평가는 이 요청을 기다리느라 약 27분을 더 쓴 뒤 `JUDGE STALL`을 출력하고, 남은 6개 표본을 1차 채점 점수로 둔 채 exit 0으로 끝났습니다(전체 32분. 정상이라면 약 5분). `summary.json`에 `judge_failures: 6`과 경고 한 줄이 남았습니다.
- 근거: `evaluate/llm_recheck.py:292-320`은 150초 동안 verdict가 없으면 남은 표본을 1차 채점 점수로 두고 넘어가도록 되어 있습니다. 그러나 이미 실행 중인 요청은 취소되지 않고, `ThreadPoolExecutor`가 끝날 때 그 thread들을 기다립니다. 요청 하나는 timeout 180초 × OpenAI client 기본 재시도 3회 × `local_max_retries` 3회로 최대 약 27분입니다.
- 영향: 멈춘 dataset의 점수가 재검 없이 낮게 나옵니다. `summary.json`의 `judge_failures`에 개수가 남고 경고가 한 줄 출력되지만 실행은 성공으로 끝납니다. 멈춤 자체의 원인은 확인하지 못했습니다(코드 주석에 "vllm v1 EngineCore 0-tok/s stall"로 알려진 현상).
- 권고: 평가 뒤 `judge_failures`가 0이 아니면 그 dataset의 재검만 다시 돌리세요(`recheck/` 결과를 지우고 `llm_recheck.py` 재실행). 방법 간 비교에는 `judge_failures`가 0인 평가만 쓰는 것이 안전합니다.

### 4.3 심각도 낮음

| # | 내용 | 근거 | 출처 | 조치 |
|---|---|---|---|---|
| L1 | R-Quest README가 공식 형식 검사를 "box 존재만 확인"이라고 설명했으나 실제로는 box가 없어도 통과합니다. "−0.5는 R-Zero penalty의 정확히 절반"도 1/(2n)만큼 틀립니다. 코드 주석 2곳이 "논문을 따른다"고 했으나 R-Quest 논문이 아니라 R-Zero 논문입니다. | mathruler로 재현 | 신규 | **수정함** `145a15b` |
| L2 | filter 결과를 `*_results.json` glob으로 모읍니다. 같은 stage를 더 적은 GPU 수로 다시 돌리면 이전 시도의 shard가 섞입니다. | `question_filter/upload_to_parquet.py:27` | 예시 | 미수정. GPU 수가 같으면 발생하지 않습니다. |
| L3 | stage를 다시 돌릴 때 이전 시도가 남긴 더 큰 `global_step_*`가 있으면 그것을 export합니다. step 수를 바꿔 같은 `CKPT_ROOT`에서 다시 돌릴 때만 발생합니다. | `challenger_train.sh:176` | 독립 검토 | 미수정. README가 설정을 바꾸면 새 `CKPT_ROOT`를 쓰라고 안내합니다. |
| L4 | export 재사용 시 설정을 비교하지 않습니다. | `run_rzero.sh:124` | 예시 | 미수정. README에 명시되어 있습니다. |
| L5 | Hydra override 5개가 이 경로에서 아무 효과가 없습니다: `data.truncation`, `reward.reward_manager.module.name`, `algorithm.kl_ctrl.kl_coef`, `rollout.val_kwargs.*`, `ref.fsdp_config.param_offload`. | verl 추적 | 예시 | 미수정. 결과에 영향 없습니다. `kl_ctrl.kl_coef=0.001`은 실제 KL 계수(0.01)와 달라 혼동을 줍니다. |
| L6 | grad norm이 유한하지 않으면 그 update를 건너뛰고 한 줄만 출력합니다. | `transformer_impl.py:700-702` | 신규 | 미수정(verl 동작). smoke에서는 발생하지 않았습니다. log에서 `grad_norm is not finite`를 확인하세요. |
| L7 | verl의 epoch 상한(`total_epochs=30`)이 `total_training_steps`보다 먼저 걸리면 마지막 checkpoint 없이 끝납니다. | `ray_trainer.py:1424` | 신규 | 미수정. 128행 이상이면 걸리지 않습니다. |
| L8 | Solver 데이터 shuffle seed가 설정값이 아니라 `torch.Generator()`의 고정 초기값입니다. 실행 간 순서는 같습니다. | `main_ppo.py:488-493` | 예시 | 미수정 |
| L9 | filter가 "box"가 든 질문과 "text"가 든 다수 답을 버립니다(137개 → 121개). reward 쪽 p̂는 빈 box를 분모에 넣고 filter 쪽은 뺍니다. 둘 다 공식 코드와 같습니다. | `cluster_answers.py:32`, `evaluate.py:96` | 독립 검토 | 미수정. README에는 없습니다. |
| L10 | `"no "`가 든 두 답은 verifier 없이 같은 답으로 묶습니다. `final answer`라는 글자가 든 답은 형식 실패로 처리합니다. | `answer_equiv.py:90,97` | 독립 검토 | 미수정. 앞의 것은 공식 코드와 같습니다. |
| L11 | launcher가 `BASE_MODEL`, `INITIAL_SOLVER`, GPU 배치를 무조건 덮어써서 호출자가 준 값이 무시됩니다. | `launchers/launch_rquest_4b.sh:21-22` | 독립 검토 | 미수정 |
| L12 | `wait_gpu_free.sh`가 `nvidia-smi` 실패를 "비어 있음"으로 봅니다. | `wait_gpu_free.sh:14-15` | 독립 검토 | 미수정. 이후 모델 로드가 실패하면 드러납니다. |
| L13 | (M6으로 옮김) 평가 judge 정지 시 1차 채점 점수로 남는 문제 | `evaluate/llm_recheck.py:292-320` | 예시 | M6 참고 |
| L14 | R-Quest novelty judge의 verdict를 읽지 못하면 "같지 않음"으로 셉니다. 재시도는 같은 seed라 대부분 같은 출력입니다. 공식 코드와 같습니다. | `R-Quest/reward/novelty.py:140-146` | 독립 검토 | 미수정. README에 있습니다. |
| L15 | `evaluate/llm_recheck.py`의 docstring은 judge에게 마지막 `\boxed{}`를 보라고 지시한다고 하나 prompt에는 "final answer"만 있습니다. `R-Quest/reward/validity.py:3`의 "frozen solver"는 현재 Solver입니다. | 정독 | 독립 검토 | 미수정(주석) |

### 4.4 확인 결과 문제가 없었던 것

- **stage 인계**: iteration 2의 Challenger는 iteration 1 Challenger export에서, Solver는 iteration 1 Solver export에서 시작합니다. log의 인자와 weight 차이 양쪽으로 확인했습니다(iteration 2의 fp32 weight와 iteration 1 export의 차이가 최대 1.9e-6으로, 다른 checkpoint를 읽었다면 나올 수 없는 값입니다).
- **reward와 sample의 대응**: verl은 sample별로 reward를 받아 같은 sample에 붙입니다. `rzero_batch_manager.py`의 decode는 padding 없는 응답을 받습니다.
- **reward 식**: log에 남은 score가 README 식과 차이 0으로 일치합니다. BLEU cluster 비율은 공식 함수와 차이 0입니다.
- **GRPO advantage**: prompt별 group, `(R − 평균)/(표준편차 + 1e-6)`, 표준편차는 ddof=1입니다. reward가 모두 같은 group의 advantage는 정확히 0입니다(smoke에서 Challenger 32개 group 중 3개, Solver 8개 중 3개).
- **질문과 pseudo-label의 대응**: parquet 59행 모두 filter 결과와 일치합니다.
- **생성 중단 token**: 모든 생성이 `<|endoftext|>`에서만 멈추고 `<|im_end|>`는 중단 token이 아닙니다. 그러나 base model과 R-Quest 초기 Solver로 1,820개 응답을 만들어 보니 `<|im_end|>`나 `<|im_start|>` token이 든 응답은 0개였습니다(`audit/tools/measure_turn_overrun.py`). Challenger 출력에 보이는 "user", "system" 같은 글자는 특수 token이 아니라 일반 글자입니다. 따라서 "턴이 끝난 뒤의 box를 채점하는" 문제는 이 모델들에서 일어나지 않습니다.
- **tokenizer**: chat template으로 만든 token id와 vLLM이 문자열을 다시 tokenize한 id가 같습니다. R-Quest 초기 Solver의 chat template과 EOS는 base와 같습니다.
- **precision 구성**: master weight와 optimizer state는 fp32, forward와 backward는 bf16(FSDP2 `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)` + autocast), reference model도 같은 방식, vLLM rollout은 매 step fp32에서 bf16으로 cast한 weight를 받습니다.
- **benchmark 누출**: R-Quest replay 데이터 1,943행과 7개 benchmark 사이에 정규화 후 완전 일치 0건입니다. 앞 60자만 같은 2건은 서로 다른 문제입니다. R-Zero는 외부 데이터를 쓰지 않습니다. 학습 중 validation은 꺼져 있습니다.
- **verl patch**: 7개 hunk 모두 이 경로의 학습 결과를 바꾸지 않습니다.

### 4.5 미확인

- **Llama launcher (`launch_rzero_llama3b.sh`)**: 실행하지 않았습니다. 생성 스크립트들이 chat template으로 만든 문자열을 vLLM에 넘기는데, BOS가 있는 tokenizer에서는 BOS가 두 번 들어갈 수 있습니다. Qwen은 BOS가 없어 해당 없습니다(직접 확인). Llama 3.2의 chat template은 날짜를 넣으므로 실행 중 날짜가 바뀌면 prompt가 달라질 수 있습니다. 둘 다 Llama tokenizer로 확인하지 못했습니다.
- **8B launcher**: 실행하지 않았습니다.
- **verifier의 긴 입력**: 필드당 12,000자 제한이 CJK 위주 질문에서 16,384 token을 넘으면 HTTP 400이 되어 M4 경로로 갑니다. 발생 여부를 측정하지 못했습니다.
- **R-Quest에서 pseudo-label이 `INVALID`가 되는 경우**: validity 학습을 받은 Solver가 일반 prompt에서도 `\boxed{INVALID}`를 내고 그것이 다수가 되면 그 행의 정답이 `INVALID`가 됩니다. 공식 코드도 같습니다. R-Quest smoke iteration 1의 self-play 행 31개 중에서는 0건이었습니다.
- **bf16 logit에서 계산한 log-prob의 오차**: old log-prob, PPO ratio, KL이 모두 bf16 logit에서 나옵니다. verl 기본 동작이며 크기를 따로 측정하지 않았습니다.
- **평가 전체 실행과 judge 정지의 원인**: 7개 benchmark 전체 평가는 돌리지 않았습니다. 4% 표본 평가에서 judge가 멈춘 원인(M6)도 확인하지 못했습니다.


## 5. Precision 실측과 권고

### 5.1 dtype 경로 (코드와 실측으로 확인)

| 위치 | dtype | 근거 |
|---|---|---|
| base model 파일 | bf16 | safetensors 398개 tensor 모두 BF16 |
| 학습 중 master weight | fp32 | `transformer_impl.py:234-240` (`model_dtype: fp32`), shard 파일이 rank당 8.05 GB |
| optimizer state (AdamW) | fp32 | optimizer shard의 `exp_avg.dtype`, rank당 16.1 GB |
| forward / backward | bf16 | `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)` + autocast (`transformer_impl.py:351-358, 410-412`) |
| reference model (KL) | fp32로 읽고 bf16으로 forward | 같은 engine 설정, `forward_only` |
| vLLM rollout으로 보내는 weight | 매 step fp32 → bf16 cast | `transformer_impl.py:841` |
| stage 끝의 HF export | bf16 | `fsdp_model_merger.py:169,181`. export가 fp32 shard의 bf16 cast와 bit 단위로 같음을 확인 |
| 다음 stage의 로드 | export(bf16)를 fp32로 올림. optimizer, lr scheduler, step 수는 새로 시작 | `ray_trainer.py:1046-1047` (`resume_mode=disable`) |

공식 R-Zero / R-Quest 코드도 같은 구조입니다(fp32 master, FSDP bf16, `model_merger.py`의 bf16 export, stage마다 새 optimizer).

### 5.2 측정 방법

stage가 끝난 뒤 (a) fp32 shard와 시작 모델의 차이, (b) bf16 export와 시작 모델의 차이, (c) 둘 사이의 관계를 전체 40.2억 parameter에 대해 계산했습니다(`audit/tools/measure_precision.py`). stage script는 export 후 shard를 지우므로, 그 두 줄만 뺀 사본으로 실행했습니다. "본 설정 길이" 행은 추정이 아니라 실측입니다. 본 실행과 같은 batch(128 prompt), 같은 step 수(Challenger 5, Solver 15), 같은 lr로 한 iteration을 돌렸고, 질문 pool만 8,000개 대신 2,000개였습니다.

### 5.3 결과

| stage | optimizer update 수 | fp32에서 바뀐 parameter | fp32 평균 변화량 | export에서 값이 바뀐 parameter | export 변화와 fp32 변화의 cosine | 보존된 변화량 (L1) |
|---|---|---|---|---|---|---|
| Challenger, smoke | 1 | 99.99% | 9.4e-7 | 1.75% | 0.126 | 2.5% |
| Solver, smoke | 2 | 99.96% | 1.36e-6 | 1.99% | 0.148 | 2.9% |
| **Challenger, 본 설정 길이** | **20** | 99.99% | 4.85e-6 (최대 2.05e-5) | **7.2%** | **0.34** | **12.7%** |
| **Solver, 본 설정 길이** | **60** | 99.99% | 7.17e-6 (최대 5.03e-5) | **10.2%** | **0.42** | **19.0%** |

- base weight 크기의 중앙값은 0.014이고, 그 근처에서 bf16 격자 간격의 절반은 약 3e-5입니다. lr 1e-6의 update 20회는 평균 4.85e-6을 움직이므로 대부분의 weight는 반올림으로 원래 값에 돌아갑니다.
- 변화량이 √(update 수)에 가깝게 늘었습니다(1회 0.94e-6, 2회 1.36e-6, 20회 4.85e-6, 60회 7.17e-6). 일부 weight는 거의 매번 같은 방향으로 움직여 최대 2.05e-5(20회), 5.03e-5(60회)에 이르렀습니다.
- base weight 분포로 계산한 상한: 누적 변화량이 4e-6이면 최대 8.3%, 2e-5이면 29%, 6e-5이면 52%의 weight가 bf16에서 바뀔 수 있습니다.
- 정규화 층(norm) weight는 크기가 1 근처라 0.14%만 바뀌었습니다.
- 공식이 배포한 R-Quest 초기 Solver(`R-Quest-Qwen3-4B-Validity-RL`, 공식 코드로 15 step 학습)는 base 대비 8~12%의 weight만 다르고 norm weight는 0% 다릅니다. 현재 구현의 Solver stage(10.2%)와 같은 수준이므로, 공식 pipeline도 같은 조건에서 동작한다는 뜻입니다.

### 5.4 해석: 학습 효과가 사라지는가

**사라지지 않습니다. 다만 일부를 잃습니다.**

- forward, rollout, export가 모두 같은 "fp32 master를 bf16으로 cast한 값"을 씁니다. 따라서 stage 안에서 실제로 나타난 행동 변화는 export에 그대로 들어 있습니다.
- 실제로 본 설정 길이의 Challenger stage에서 행동이 크게 바뀌었습니다. 형식 통과율이 step 1의 38.9%에서 step 5의 88.3%로 올랐고, 평균 응답 길이는 723 token에서 222 token으로, 4096 token에 잘린 비율은 8.6%에서 1.4%로 줄었습니다. 그 export로 질문 2,000개를 만들었더니 91.8%가 형식을 통과했습니다(base는 약 39%).
- 잃는 것은 "아직 격자를 넘지 못한 누적분"입니다. fp32 master에는 남아 있지만 stage가 끝나면 버려지고, 다음 stage는 격자점에서 다시 시작합니다. 그래서 크기가 큰 weight의 느린 변화는 10 iteration이 지나도 실현되지 않습니다. export에 남은 변화는 fp32 변화와 방향이 cosine 0.34만큼만 같습니다.
- 본 설정 step 수에서의 결론: stage마다 약 7%(Challenger) / 약 10%(Solver)의 weight가 한 격자씩 움직이는 방식으로 학습이 진행됩니다. 이것은 공식 구현과 같은 조건입니다.

### 5.5 권고와 대안

**권고: bf16 export를 유지합니다(6절 D1-A).** 공식 구현과 같은 조건이고, stage 단위의 학습은 실측으로 확인됐기 때문입니다. 대신 논문에 "stage 사이 인계는 공식 코드와 같이 bf16"이라고 적는 것을 권합니다. iteration 사이 누적을 살리고 싶으면 아래의 fp32 export가 있습니다(6절 D1-B). 이 경우 R-Palette-Ours에도 같은 방식을 써야 합니다.

| 대안 | 방법 | 디스크 | 메모리 | vLLM 호환성 | 비고 |
|---|---|---|---|---|---|
| fp32 export | merger의 cast를 없앱니다. 시제품 `audit/tools/export_fp32.py`가 fp32 shard와 bit 단위로 같은 export를 29초에 만들었습니다. | export당 15 GB(현재 7.6 GB). 10 iteration이면 약 300 GB(현재 약 155 GB). 지난 iteration 것을 지우면 줄일 수 있습니다. | 학습은 지금도 fp32로 올리므로 변화 없음 | vLLM은 config가 float32이면 bf16으로 내려 실행합니다(`vllm/config/model.py:1665-1667`). 실제 로드는 시험하지 못했습니다. | 공식 구현과 달라집니다. optimizer는 여전히 stage마다 새로 시작합니다. |
| bf16 유지 (현재, 권고) | 변경 없음 | 7.6 GB | — | — | 공식과 동일 |
| shard에서 이어 학습 | export 대신 fp32 shard와 optimizer state를 다음 stage에 넘깁니다. | stage당 약 48 GB를 한 stage 동안 보관 | 변화 없음 | 해당 없음 | optimizer까지 이어지므로 공식과 가장 많이 달라집니다. verl의 resume 경로를 써야 해서 수정 범위가 큽니다. |


## 6. 결정이 필요한 항목

> **결정 결과 (2026-11-11, 보고서를 읽은 뒤 사용자가 결정).** D1: bf16 유지. D2: 현재 설정 유지(`data.train_batch_size=128`, `ppo_mini_batch_size=32`). D3: verl 기본값(`token-mean`) 유지. D4: weight decay 0.0 유지. D5: 엄격한 형식 검사 유지. D6: R-Zero README에 차이표 추가함. D7: `main`에 합치고 push함. 아래 표는 결정 당시의 선택지와 제 권고를 그대로 둔 기록입니다.

아래 결정은 baseline 숫자를 바꿉니다. 어느 쪽을 고르든 R-Zero, R-Quest, R-Palette-Ours 세 방법에 같은 선택을 적용해야 비교가 공정합니다. 각 항목의 첫 선택지가 제 권고입니다.

### D1. stage 사이의 export precision (M0, 5절)

| 선택지 | 내용 | 장점 | 단점 |
|---|---|---|---|
| A. bf16 유지 (권고, 현재, 공식과 동일) | 변경 없음 | 공식 코드와 같은 조건입니다. stage 단위 학습이 실제로 일어남을 확인했습니다. | stage마다 격자를 넘지 못한 누적분을 버립니다(Challenger에서 변화량의 87%, Solver에서 81%). |
| B. fp32로 export | merger의 `.bfloat16()` 두 줄을 dtype 인자로 바꾸는 patch hunk 하나, 또는 `audit/tools/export_fp32.py` 방식의 자체 export. | stage에서 쌓인 변화가 다음 stage로 전부 넘어가 iteration 사이에 누적됩니다. | 공식 구현과 달라집니다(공식 숫자는 이 손실을 포함한 숫자입니다). export당 15 GB로 2배입니다. 세 방법 모두에 적용해야 합니다. |

### D2. step당 rollout 수와 optimizer update 수 (H1, Z1, Z2, Q2)

| 선택지 | 내용 | 장점 | 단점 |
|---|---|---|---|
| A. 공식 설정 전체 (512 prompt, 공식 mini-batch) | Challenger는 `RZERO_CHAL_BATCH=512`와 `RZERO_CHAL_MINI_BATCH`(R-Zero 16, R-Quest 4)로 가능합니다. Solver는 `solver_train.sh`의 full 모드 batch(128 고정)를 바꾸는 코드 수정이 필요합니다. | 공식 코드와 같아 가장 방어하기 쉽습니다. | rollout과 reward 계산이 4배입니다. Challenger stage가 약 43분에서 2~3시간으로 늘어 baseline 하나의 10 iteration에 15~20시간이 추가됩니다(추정). Solver 데이터가 512행 이상 필요합니다. |
| B. rollout 수는 그대로, Challenger의 update 수만 공식에 맞춤 | `RZERO_CHAL_MINI_BATCH=4`(update당 16개, step당 32회. 공식 R-Zero와 같은 횟수). 환경 변수만으로 가능합니다. R-Quest는 같은 값 4를 쓰거나(32회), 1을 써서(128회) 공식 횟수에 맞출 수 있습니다. | 추가 계산이 거의 없습니다. | update당 표본 수가 공식(R-Zero 64개)의 1/4이라 gradient가 더 noisy합니다. 공식과 "같다"고는 할 수 없습니다. |
| C. 현재 유지 (128 prompt, step당 4회) | 변경 없음 | 가장 쌉니다. README 표에 이미 있는 값입니다. 이 설정에서 Challenger와 Solver가 학습됨을 확인했습니다. | Challenger update가 공식의 1/6(R-Zero), 1/25(R-Quest)입니다. 논문에 이 차이를 밝혀야 합니다. |

제 권고는 GPU 시간이 허락하면 A, 아니면 C를 유지하고 차이를 논문에 명시하는 것입니다. B는 공식과도 현재와도 다른 제3의 설정이 되므로 권하지 않습니다.

### D3. loss 집계 방식 (H2)

| 선택지 | 내용 | 장점 | 단점 |
|---|---|---|---|
| A. `seq-mean-token-mean` (권고) | 두 train script에 `actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean` 한 줄 추가. 당장은 `RZERO_EXTRA_HYDRA`로도 가능합니다. | 논문 식, 공식 코드와 같습니다. 잘린 장문 응답이 gradient를 지배하지 않습니다. | verl 기본값에서 벗어납니다. KL 항도 같은 방식으로 집계됩니다. |
| B. `token-mean` 유지 (현재) | 변경 없음 | verl 기본값입니다. | 4096 token에 잘린 응답 약 10%가 loss의 절반 이상을 차지합니다. |

### D4. weight decay (Z4)

- A. 1e-2로 변경 (권고, 논문·공식과 동일. `actor_rollout_ref.actor.optim.weight_decay=0.01`). lr 1e-6에서 효과는 매우 작지만 차이 항목이 하나 줄어듭니다.
- B. 0.0 유지. 이 경우 README에 차이로 적어야 합니다.

### D5. 형식 검사와 형식 실패 reward (Z9, Z10, M2)

- A. 현재 유지 (엄격한 검사, 실패 시 `−1 − 1/n`). README에 이미 있는 의도된 선택입니다. 본 실행 첫 iteration에서 filter 통과 행 수가 충분한지만 확인하면 됩니다.
- B. 공식 코드처럼 느슨한 검사. 유효 질문이 학습 초기에는 약 1.6배, 5 step 학습 뒤에는 약 1.07배가 됩니다. box 없는 출력도 통과합니다.
- 논문은 형식 실패 reward를 0이라고 적었고 공식 코드는 −1입니다. 현재 구현은 공식 코드를 따릅니다. 논문에 어느 쪽을 따랐는지 밝히면 됩니다.

### D6. 문서

- R-Zero README에 "논문·공식 코드와 다른 점" 표를 추가할지. 이 보고서 2.1절을 옮기면 됩니다. 승인하시면 제가 추가합니다.
- `algorithm.kl_ctrl.kl_coef=0.001` 등 효과 없는 override(L5)를 지울지. 결과에는 영향이 없습니다.

### D7. branch 처리

- `audit/baselines`의 commit을 `main`에 합치고 push할지. 지금은 로컬 branch에만 있습니다.


## 7. Smoke test 결과와 full run 명령

### 7.1 실행한 것

| 실행 | 코드 | 설정 | 결과 | 시간 |
|---|---|---|---|---|
| R-Zero smoke, 2 iteration | repo 사본(shard 삭제 두 줄만 제거) | `SMOKE=1 RZERO_SMOKE_NITER=2` | exit 0 | 44분 |
| R-Zero 본 설정 길이, 1 iteration | 같은 사본 | Challenger 5 step × 128 prompt, Solver 15 step × 128 prompt, 질문 2,000개 | exit 0 | 84분 |
| R-Quest smoke, 2 iteration | 실제 repo (`a913889`) | `SMOKE=1 RZERO_SMOKE_NITER=2` | exit 0 | 37분 |
| R-Zero smoke, 1 iteration | 실제 repo (`a913889`) | `SMOKE=1` | exit 0 | 18분 |
| 평가 smoke | 실제 repo | `SOLV_DP_TOTAL=100`(각 benchmark의 4%), 본 설정 길이 실행의 Solver export | exit 0. 6개 dataset 채점 정상. aime25 재검에서 judge 정지, 6개 표본은 1차 점수로 남음(M6) | 32분 |
| 단위 테스트 | 실제 repo | `pytest tests` | R-Zero 62개 통과, R-Quest 96개 통과 / 4개 skip | 각 약 90초 |

smoke에서 확인한 실제 값(자세한 값은 `audit/measurements/`와 4절, 5절):

- **R-Zero Challenger (본 설정 길이)**: step별 형식 통과율 0.39 → 0.45 → 0.65 → 0.82 → 0.88. grad norm 0.46 ~ 1.18, KL loss 0.0005 → 0.009, lr 1e-6. reward가 모두 같은 group의 비율 10.9% → 0%. BLEU penalty는 최대 4/512로 거의 작동하지 않았습니다.
- **R-Zero filter**: 질문 2,000개 → 형식 통과 1,836개 → heuristic 제외 후 1,690개 → 구간 통과 803행(47.5%).
- **R-Zero Solver (본 설정 길이)**: pseudo-label 일치율 0.41 → 약 0.58, box를 낸 비율 0.83 → 0.98, 4096 token에 잘린 비율 12.2% → 1.5%. reward가 모두 같은 group 17% → 30~36%(이 group들은 gradient가 0입니다). 매 step 128개 group 모두 한 prompt의 응답 5개로 이루어짐을 확인했습니다.
- **R-Quest Challenger (smoke)**: 128개 중 형식 실패 85, gate 기각 18, 통과 25. 128개 모두 score가 README 식과 일치했습니다. novelty 비교 200쌍 중 verdict를 읽지 못한 것 11건.
- **R-Quest filter / Solver (smoke)**: gate가 134개 중 68개를 통과시켰고, 혼합 데이터 34행 중 replay 3행(8.8%). replay 행은 validity prompt(user 메시지 하나), self-play 행은 system + user prompt였습니다. iteration 1에서 pseudo-label이 `INVALID`인 self-play 행은 0개였습니다.
- **stage 인계**: 두 baseline 모두 iteration 2가 iteration 1의 export를 읽었습니다(log의 인자로 확인. R-Zero는 weight 차이로도 확인).
- **디스크**: stage가 끝나면 export(7.6 GB)만 남습니다. R-Quest smoke 2 iteration 뒤 31 GB.

### 7.2 소요 시간 추정 (실측에서 계산한 추정치)

- R-Zero 1 iteration: Challenger stage 약 45~50분(step당 6.5~9.5분. reward 계산이 대부분), 질문 8,000개 생성 약 5분, filter 약 65분(질문 수에 비례. 2,000개에 19.5분), Solver stage 약 18분. 합계 약 2시간 20분, 10 iteration에 약 24시간.
- R-Quest는 validity 투표와 novelty 판정이 더해지고 질문이 10,000개라 더 깁니다. smoke에서 Challenger reward 한 번이 R-Zero의 1.35배였습니다. 10 iteration에 30~40시간으로 봅니다.

### 7.3 full run 명령

**실행 전에 6절의 결정(D2, D3, D4)을 먼저 정하는 것을 권합니다.** 정한 값은 아래 `RZERO_EXTRA_HYDRA`와 환경 변수로 줄 수 있습니다.

```bash
source /home/mlilab/rpalette_env/env.sh
# 온라인 wandb를 쓰려면 /home/mlilab/rpalette_env/rzero.env 의 WANDB_MODE=offline 을 WANDB_API_KEY=... 로 바꿉니다.

# --- R-Zero, 현재 설정 그대로 ---
export OUT_ROOT=/home/mlilab/rpalette_env/outputs/rzero_4b_full
export CKPT_ROOT=/home/mlilab/rpalette_env/checkpoints/rzero_4b_full
export WANDB_DIR=$OUT_ROOT
mkdir -p "$OUT_ROOT"
cd /home/mlilab/R-Palette
nohup bash R-Zero/launchers/launch_rzero_4b.sh > "$OUT_ROOT/launcher.log" 2>&1 &

# --- R-Quest, 현재 설정 그대로 (R-Zero가 끝난 뒤) ---
export OUT_ROOT=/home/mlilab/rpalette_env/outputs/rquest_4b_full
export CKPT_ROOT=/home/mlilab/rpalette_env/checkpoints/rquest_4b_full
export WANDB_DIR=$OUT_ROOT
mkdir -p "$OUT_ROOT"
nohup bash R-Quest/launchers/launch_rquest_4b.sh > "$OUT_ROOT/launcher.log" 2>&1 &
```

6절의 권고(D3-A, D4-A)를 적용하려면 launcher 앞에 다음을 둡니다. 줄바꿈으로 구분합니다.

```bash
export RZERO_EXTRA_HYDRA='actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean
actor_rollout_ref.actor.optim.weight_decay=0.01'
```

주의할 점:

- **디스크**: baseline 하나가 10 iteration에 약 152 GB(export 20개)와 stage 저장 중 약 53 GB를 씁니다. 지금 여유는 약 326 GB이고 감사용 checkpoint(약 70 GB, 7.4절)를 지우면 약 395 GB입니다. 두 baseline을 연달아 돌리면 304 GB + 53 GB가 필요하므로, 두 번째를 시작하기 전에 첫 번째의 Challenger export나 초반 iteration을 다른 곳으로 옮기거나 지워야 안전합니다.
- **새 디렉터리**: 설정을 바꾸면 `CKPT_ROOT`와 `OUT_ROOT`를 새로 지정하세요. 다시 실행하면 export가 있는 stage는 설정을 비교하지 않고 건너뜁니다.
- **실행 중 확인할 log**: `grad_norm is not finite`(L6), verifier stats의 `no_verdict`(M4), `[upload] ... kept=` 행 수(128행 미만이면 중단).
- **평가**: `bash R-Zero/evaluate/run_solver_eval.sh <CKPT_ROOT>/iter<N>_solver_full/global_step_15/actor/huggingface <새 out_dir>`. checkpoint마다 새 `<out_dir>`를 쓰세요(M1). 평가 뒤 `summary.json`의 `judge_failures`가 0인지 확인하세요(M6).

### 7.4 감사가 남긴 파일

- `/home/mlilab/rpalette_env/outputs/audit_*`: smoke와 측정 실행의 log, rollout dump, 생성 질문 (수십 MB).
- `/home/mlilab/rpalette_env/checkpoints/audit_fullstep_rzero`(16 GB, 본 설정 길이 실행의 export 2개), `audit_fp32_proto`(15 GB, fp32 export 시제품), `audit_smoke_rquest`(31 GB), `audit_smoke_rzero_final`(15 GB). 모두 smoke 결과물이라 지워도 됩니다. 보고서를 읽으신 뒤 확인하실 수 있도록 남겨 두었습니다.
- 공식 코드 사본, 논문 PDF, 서브에이전트의 비교 스크립트는 세션 scratch 디렉터리에 있으며 repo에는 넣지 않았습니다. repo에 넣은 것은 `audit/tools/`(측정 도구 5개)와 `audit/measurements/`(측정 결과 JSON)입니다.

