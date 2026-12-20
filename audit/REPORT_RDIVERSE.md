# R-Diverse baseline 구현 보고서

- 대상: `R-Diverse/` (신규), `audit/tools/`의 측정 도구 3개
- 작업일: 2026-11-12
- 환경: 4x B200, install root `/home/mlilab/rpalette_env` (verl `accb1a07` + patch, vLLM 0.11.0, torch 2.8.0)
- 원칙(2026-11-12 결정): **R-Zero 포팅(`R-Zero/`)에서 출발하고 R-Diverse 고유 부분(SAM, MAP, memory replay)만 더합니다.** R-Quest 포팅과 같은 방식입니다.
- 대조한 자료
  - 논문: arXiv 2602.13103v2 (본문과 부록 A~G 전체)
  - supplementary code: OpenReview에 올라온 zip. 학습에 관여하는 파일은 전부 정독했습니다. 공식 GitHub repo는 비어 있었습니다.
  - 공식 R-Zero 코드 `Chengsong-Huang/R-Zero` @ `5699329`: supplementary code와 `diff -r`로 대조했습니다.
  - 이 repo의 `R-Zero/`, `R-Quest/`, `audit/REPORT.md`, `audit/REPORT_FINAL.md`

이 보고서는 구현 전의 계획서로 시작해, 구현과 검토가 끝난 뒤 결과를 채운 것입니다. 2~5절은 구현 전에 쓴 분석이고, 6절부터는 결정과 구현 결과입니다. 현재 코드의 설명은 `R-Diverse/README.md`가 기준입니다. 용어는 앞의 두 보고서와 같습니다(stage, training step, optimizer update, export).

## 1. 결론 요약

**R-Diverse를 R-Zero, R-Quest와 같은 조건으로 돌릴 수 있는 상태입니다.** 3-iteration smoke가 끝까지 통과했고, log에 남은 reward와 Solver 데이터를 별도 도구로 다시 계산해 모두 일치했습니다. 이후 Inki 서버의 10-iteration full도 완료됐습니다(9.1절).

- **supplementary code는 공식 R-Zero 코드에 세 가지를 얹은 것입니다.** 학습 config(`examples/config.yaml`), actor와 rollout 코드, `core_algos.py`는 공식 R-Zero와 같습니다. 바뀐 것은 Challenger reward, code 생성 server, memory bank script, 그리고 Challenger의 mini-batch 크기(16 → 128)와 step 수입니다. 그래서 포팅은 "R-Zero 포팅 + 세 component"로 끝났습니다.
- **논문과 supplementary code가 다른 곳 22개를 찾았습니다(3절).** R-Diverse 고유 부분에서 결과에 영향이 큰 것은 세 가지입니다: embedding을 모델 카드 방식이 아니라 평균 pooling으로 계산하는 것, 형식 실패 rollout에도 두 penalty가 붙는 것(빈 질문에 coder가 문제를 지어냄), code 생성 실패가 −10을 받는 것.
- **측정(4절)**
  - 평균 pooling에서 무작위 두 질문의 cosine은 평균 0.55로, 논문 Figure 4(c)의 값과 같습니다. 이 값대에서는 τ_max와 τ_mean을 99.98%의 질문이 넘어, MAP penalty는 평균 0.35로 항상 작동합니다.
  - SAM 군집은 형식 통과 rollout의 85~92%를 2개 이상짜리 군집에 넣습니다(BLEU는 3~12%).
  - code 생성 실패는 10,532개 중 1개입니다.
  - coder의 greedy 출력은 실행마다 일부 달라집니다(435개 중 단독 재실행 9개, Solver 옆 49개). penalty 변화는 평균 0.006 이하입니다.
- **공정 비교(5절, 9절)**: R-Zero smoke와 resolved Hydra config를 비교하니 두 stage 모두 767개 key 중 경로, 실험 이름, wandb project만 다릅니다. trainer 호출, 형식 검사, prompt, filter, Solver reward, verifier, 평가는 R-Zero와 같은 파일이고, 달라지면 실패하는 테스트가 있습니다.
- **GPU 사용(7.2절)**: SAM은 reward step에서 Solver 서버가 답을 생성하는 동안 같은 GPU에서 돌고, coder와 embedder는 차례로 올라갑니다. SAM이 더하는 시간은 reward step에서 Solver 답변 약 9초, memory 갱신 약 1분입니다.
- **결정(6절)**: D1~D6 모두 첫 선택지로 결정됐습니다.
- **제3자 검토 3회(8절)**: 계획 검토, simplify, code-review. 최종 code-review의 판정은 "reward가 틀리거나 rollout에 다른 rollout의 penalty가 붙는 결함 없음"입니다.
- **남은 것(10절)**: full의 iteration별 P_MAP 분포 분석과 benchmark 평가 완료. full 총 소요 시간은 9.1절에 기록했습니다.

## 2. 논문 정리

### 2.1 방법

R-Zero의 Challenger reward에서 반복 penalty를 바꾸고 항을 하나 더합니다. Solver 쪽은 학습 데이터에 과거 질문을 섞는 것만 다릅니다.

| 구성 | 내용 | 논문 위치 |
|---|---|---|
| Challenger reward | `R = R_unc − α·P_rep − β·P_MAP`, `R_unc = min(s, 1 − s)`, s는 Solver 답 K개 중 다수 답의 비율 | 식 (1)~(3), (11) |
| SAM | 질문 → Python `solver` 함수(Qwen2.5-Coder-7B, temperature 0) → code embedding(Jina-Code-Embeddings-1.5B). 유사도는 cosine | 3.2절, 식 (10) |
| P_rep | R-Zero의 군집 비율 `\|C_i\| / \|B\|`를 BLEU 대신 SAM 유사도로 계산 | 식 (4), 3.2절 "Integration" |
| P_MAP | `γ·[max_e cos − τ_max]₊ + (1 − γ)·[mean_e cos − τ_mean]₊`, e는 memory bank의 embedding 전체 | 식 (7)~(9) |
| memory bank | iteration이 끝날 때 그 iteration의 유효 질문(`0.3 ≤ s ≤ 0.8`) embedding을 추가. 지우지 않음 | 식 (6) |
| memory replay | Solver 학습 데이터의 ρ를 memory bank의 과거 질문·답 쌍으로 채움 | 3.1.2절 끝 |
| Solver reward | pseudo-label과 일치하면 1, 아니면 0 | 식 (5) |

### 2.2 구현 세부 (부록 A)

| 항목 | 값 |
|---|---|
| base model | Qwen3-4B-Base, Qwen3-8B-Base |
| 코드 기반 | EasyR1 (R-Zero와 같음) |
| 장비 | H20 8장, bf16, FlashAttention 2 |
| iteration | 5회 (표 1의 R-Diverse\*는 3회) |
| Challenger | 5 step, global batch 128, rollout 4개, lr 1e-6, weight decay 1e-2, KL 계수 1e-2, temperature 1.0, top-p 0.99 |
| Solver | 15 step, global batch 128, rollout 5개, 나머지는 Challenger와 같음 |
| SAM / MAP | α = 1.0, β = 1.0, γ = 0.5, τ_max = 0.5, τ_mean = 0.25, ρ = 0.3 |
| prompt | Solver와 Challenger prompt는 R-Zero와 같음. code 생성 prompt는 부록 A.2 |
| 평가 | 수학 7개 + 일반 추론 3개(SuperGPQA, MMLU-Pro, BBEH). greedy, AMC와 AIME는 mean@32. GPT-4o로 답을 재검 |
| 소요 시간 | iteration당 약 6시간 (R-Zero는 7.5시간이라고 적음) |

논문에 없는 것: Solver 답 개수 K, step당 prompt 수, 군집 threshold, pooling 방식, 형식 실패와 code 생성 실패의 reward, 질문 생성 개수와 sampling, replay의 추출 방식.

## 3. 논문과 supplementary code의 차이

"출처" 열의 **R-Zero**는 공식 R-Zero 코드에 원래 있던 것(supplementary code가 바꾸지 않은 부분), **고유**는 R-Diverse가 새로 넣은 부분입니다. 줄 번호는 zip 안의 파일 기준입니다.

### 3.1 R-Diverse 고유 부분

| # | 항목 | 논문 | supplementary code | 근거 |
|---|---|---|---|---|
| S1 | code 생성 모델 | Qwen2.5-Coder-7B | `Qwen2.5-Coder-7B-Instruct`, chat template의 user 메시지 하나 | `scripts/main.sh:52-53`, `start_vllm_server_code.py:209-218` |
| S2 | code 생성 설정 | temperature 0 | temperature 0, top_p 1.0, 최대 1024 token, stop 문자열 `</CODE>`, 실패 시 3회까지 재시도 | `start_vllm_server_code.py:52-58, 293` |
| S3 | code 추출 | 명시 없음 | `<CODE>` 뒤의 내용(닫는 tag는 stop 문자열이라 출력에 없음), 없으면 markdown code block. `def solver`라는 글자가 있어야 유효 | `start_vllm_server_code.py:73-128` |
| S4 | embedding 계산 | "off-the-shelf code encoder" | `AutoModel`의 마지막 hidden state를 attention mask로 **평균**, L2 정규화, 최대 1024 token, instruction 없음, fp32 | `caller_penalty.py:415-456` |
| S5 | P_rep의 군집 | BLEU 대신 SAM 유사도 | 거리 `1 − cos`, average linkage, **threshold 0.3** (BLEU일 때는 0.5) | `caller_penalty.py:848-909, 1056` |
| S6 | P_rep의 분모 | batch 크기 `\|B\|` | code가 있는 rollout 수. 형식 실패도 code를 받으므로(S9) 실제로는 batch 전체에 가까움 | `caller_penalty.py:898-900` |
| S7 | reward (형식 통과, code 있음) | `min(s, 1 − s) − α·P_rep − β·P_MAP` | 같음. clamp 없음 | `caller_penalty.py:1161-1168` |
| S8 | reward (code 생성 실패) | 명시 없음 | **−10** | `caller_penalty.py:1144-1158` |
| S9 | reward (형식 실패) | 명시 없음 | `−1 − α·P_rep − β·P_MAP`. 빈 질문도 coder에 보내고, coder가 code를 돌려주기 때문 | `caller_penalty.py:1022, 1161-1168` |
| S10 | 주석 처리된 다른 reward 식 | — | "논문의 Reward"라는 주석 아래 `max(0, 2·min(s, 1 − s) − penalty)`, 형식 실패 0. R-Zero 논문의 식 | `caller_penalty.py:1171-1178` |
| S11 | threshold 기본값 | τ_max 0.5, τ_mean 0.25, γ 0.5 | `main.sh`가 같은 값을 export. `caller_penalty.py` 자체의 기본값(0.3, γ 1.0)은 쓰이지 않음 | `scripts/main.sh:63-67` |
| S12 | memory bank에 넣는 질문 | `0.3 ≤ s ≤ 0.8` | 같은 구간, 그리고 code 생성에 성공한 것만. 질문 pool 8,000개가 대상 | `memory_bank/update_memory.py:419-473, 686-702` |
| S13 | memory 크기 | 제한 언급 없음 | 제한 없음 (`--max_iterations -1`) | `scripts/solver_train.sh:113` |
| S14 | replay | 최종 학습 데이터의 ρ = 0.3. "optional" | `n_replay = int(n_current × ρ / (1 − ρ))`, 이전 iteration 전체에서 균등 추출, 모자라면 있는 만큼. pseudo-label은 저장된 과거 값. seed 없음. iteration 1은 replay 없음 | `memory_bank/mix_training_data.py:177-179, 307, 430` |
| S15 | replay 대상 | memory bank | memory bank 파일에 있는 것만. code 생성에 실패한 질문은 현재 iteration의 학습 데이터에는 들어가지만 replay 대상에서는 빠짐 | `mix_training_data.py:149-174` |
| S16 | GPU 사용 | H20 8장 | 8장 모두에서 trainer, Solver vLLM 8개, coder vLLM 8개가 vLLM sleep mode로 번갈아 씀 | `questioner_train_penalty.sh`, `ray_trainer.py:641-654` |

### 3.2 공식 R-Zero에서 물려받은 부분

R-Zero 포팅이 이미 다룬 항목입니다(`audit/REPORT.md` 2.1절의 Z 번호).

| # | 항목 | 논문 | supplementary code | 출처 |
|---|---|---|---|---|
| S17 | step당 prompt 수 | "Global Batch Size 128" | 512 (`rollout_batch_size`). 128은 update 하나의 크기 | R-Zero (Z1) |
| S18 | Challenger의 update 수 | 명시 없음 | step당 4회. 공식 R-Zero는 `global_batch_size=16`으로 32회였고, supplementary code가 128로 바꿈 | 고유 (`questioner_train_penalty.sh:132`) |
| S19 | 첫 step의 lr | 명시 없음 | 0. 실효 step은 Challenger 4, Solver 14 | R-Zero (Z5) |
| S20 | Solver 답 개수와 sampling | 명시 없음 | reward 10개, filter 9개. top_p 1.0, top_k 40 | R-Zero (Z12, Z14) |
| S21 | Solver reward | 0/1 | 0.9 × 정답 + 0.1 × `<think>` 형식 | R-Zero (Z16) |
| S22 | 형식 검사, 답 비교, 질문 생성(GPU당 1,000개 × 8, top_p 0.95), filter 구간 [0.3, 0.8], 평가의 GPT-4o 재검 | — | 공식 R-Zero와 같음 | R-Zero (Z10, Z11, Z13, Z15, Z18) |

S17~S19를 합치면 공식 R-Diverse의 optimizer update는 Challenger stage당 20회(lr이 0이 아닌 것 16회), Solver stage당 60회(56회)입니다. R-Zero 포팅의 20회 / 60회와 횟수가 같습니다. 다른 점은 update 하나에 들어가는 rollout 수입니다(공식 512개 / 640개, 포팅 128개 / 160개).

Step 수는 논문과 코드가 같습니다(Challenger `max_steps=5`, Solver `max_steps=15`).

## 4. 측정

기존 실행의 질문에 supplementary code의 SAM을 그대로 적용했습니다. coder의 prompt는 zip의 `utils/prompts.py`에서 글자 그대로 읽었고, 생성 설정, code 추출, pooling, 군집은 3.1절의 S2~S5를 따랐습니다.

- 대상: R-Quest 본 설정 1 iteration(`final_rquest_fullstep`)의 Challenger rollout 5 step × 512개와 질문 pool 10,000개(형식 통과 9,200개). 서로 다른 질문은 10,532개입니다.
- 한계: 본 설정 길이로 2 iteration 이상 돌린 실행이 없어서, memory bank는 같은 iteration의 pool 절반(구간 통과 1,335개)으로 만들었습니다. Challenger가 전혀 움직이지 않았을 때의 값이므로 P_MAP의 상한에 가깝습니다. 질문도 R-Zero가 아니라 R-Quest의 Challenger가 만든 것입니다.

### 4.1 code 생성

| 항목 | 값 |
|---|---|
| 성공 | 10,532개 중 10,531개 (99.99%) |
| 실패 1건 | 중국어로 된 프로그래밍 문제. coder가 `def optimizeTeam`을 썼음. 재시도 2회 모두 같은 출력 |
| 1024 token에 닿은 출력 | 75개 (0.7%). 잘린 code가 그대로 쓰임 |
| 출력 길이 | 평균 108 token, 중앙값 87 |
| 속도 (B200 1장) | 모델 로드 40초, 10,533개 생성 71초 |
| 빈 질문을 넣었을 때 | "A rectangle has a length of 15 units and a width of 10 units. Calculate its area."라는 문제를 지어내고 그 `solver`를 출력 |

### 4.2 embedding 유사도

| | supplementary code 방식 (평균 pooling) | 모델 카드 방식 (마지막 token + code2code instruction) |
|---|---|---|
| 무작위 두 질문의 cosine, 평균 (5% ~ 95%) | 0.550 (0.314 ~ 0.772) | 0.297 (0.114 ~ 0.519) |
| memory와의 최대 cosine, 평균 | 0.895 | 0.761 |
| memory와의 평균 cosine, 평균 | 0.547 | 0.294 |
| τ_max 0.5를 넘는 질문 | 99.98% | 99.0% |
| τ_mean 0.25를 넘는 질문 | 99.98% | 80.1% |
| P_MAP, 평균 (5% ~ 95%) | 0.346 (0.231 ~ 0.423) | 0.156 (0.040 ~ 0.262) |
| 2개 이상짜리 군집에 든 rollout (step 1 ~ 5) | 85 ~ 92% | 27 ~ 39% |

- 논문 Figure 4의 R-Zero 선은 Intra-Iteration Repetition이 iteration 1에서 0.55, Cross-Iteration Repetition(최대와 평균 cosine의 평균)이 iteration 2에서 0.73입니다. 평균 pooling으로 잰 값은 0.550과 (0.895 + 0.547) / 2 = 0.721입니다. 논문 실험은 supplementary code의 방식으로 계산된 것으로 보입니다.
- 논문의 R-Diverse 선은 iteration 5에서 Cross-Iteration Repetition 0.65입니다. 이 값에서도 두 threshold는 넘습니다. 즉 P_MAP은 실제로는 `0.5 × 최대 cosine + 0.5 × 평균 cosine − 0.375`에 가깝게 항상 작동합니다.
- memory 크기에 따른 변화는 작습니다. 100개일 때 P_MAP 평균 0.315, 1,335개일 때 0.346입니다.
- embedding 계산은 10,150개에 135초(batch 16, fp32), 최대 GPU 메모리 8.8 GiB였습니다. 1024 token에서 잘린 code는 없었습니다.

### 4.3 penalty와 reward의 크기

step별 SAM 군집(형식 통과 rollout 기준)과 R-Zero 포팅의 BLEU 군집:

| step | 형식 통과 | SAM: 가장 큰 군집 | SAM: 군집 비율 평균 (분모 512) | BLEU: 가장 큰 군집 | BLEU: 2개 이상짜리 군집에 든 비율 |
|---|---|---|---|---|---|
| 1 | 175 | 28개 | 0.023 | 2개 | 3.4% |
| 2 | 233 | 42개 | 0.029 | 2개 | 3.4% |
| 3 | 314 | 73개 | 0.051 | 4개 | 6.1% |
| 4 | 401 | 74개 | 0.062 | 6개 | 10.5% |
| 5 | 435 | 59개 | 0.049 | 7개 | 11.7% |

step 5의 rollout 중 p̂가 있는 253개에서 본 reward의 각 항:

| 항 | 평균 | 표준편차 | 범위 |
|---|---|---|---|
| `min(s, 1 − s)` | 0.270 | 0.148 | 0 ~ 0.5 |
| P_rep (분모는 형식 통과 435개) | 0.057 | 0.050 | 0.002 ~ 0.136 |
| P_MAP | 0.345 | 0.065 | 0.22 ~ 0.44 (5% ~ 최대) |
| 식 (11)의 reward | −0.133 | | −0.449 (5%) ~ 0.288. −1 아래는 0개 |
| `max(0, 2·min(s, 1 − s) − P_rep − P_MAP)` | 0.211 | | **33.6%가 0** (R-Zero 포팅의 reward는 같은 rollout에서 7.1%가 0) |

- GRPO는 group 안에서 reward를 정규화하므로 P_MAP의 평균 0.35는 상쇄되고 흩어짐만 남습니다. 위 표의 표준편차(batch 전체 기준이고 group 안에서 잰 값은 아닙니다)로 보면 두 penalty는 각각 불확실성 항의 1/3과 절반 사이입니다.
- clamp가 있는 식에서는 항상 붙는 0.35 때문에 `min(s, 1 − s)`가 0.2 아래인 질문이 모두 0이 되어 서로 구별되지 않습니다.

supplementary code가 형식 실패 rollout에 주는 값(S9)도 같은 데이터로 계산했습니다. 형식 실패 rollout은 모두 같은 code(지어낸 직사각형 문제)를 받아 한 군집이 됩니다. 그 군집 비율은 step 1에서 0.73, step 5에서 0.30이고 P_MAP은 0.38입니다. reward는 step 1에서 약 −1 − 0.73 − 0.38 = −2.1입니다. 형식 통과 수는 이 repo의 엄격한 검사로 센 것이라 공식 검사에서는 군집이 더 작습니다.

### 4.4 Solver 서버와 같은 GPU에서 돌릴 때 (구현 뒤 측정)

`audit/tools/measure_sam_colocation.py`, 결과는 `audit/measurements/rdiverse_sam_colocation.json`입니다. reward GPU 2장에 실제 Solver 서버(Qwen3-4B-Base, 0.7)를 띄워 한 step의 질문 435개에 답을 10개씩 생성시키고, 그동안 구현된 `run_sam`을 쉬지 않고 반복했습니다.

| 항목 | 값 |
|---|---|
| SAM 실행 | 30회 (coder 시작 60회), 실패 0 |
| SAM 1회 | 58 ~ 76초 |
| Solver 답변 시간 | SAM 없이 333초, 339초. SAM을 6회 연달아 돌리며 383 ~ 401초 |
| SAM 1회당 Solver 지연 | 약 9초 |
| GPU 메모리 최대 | 156 / 179 GiB |

coder는 greedy인데도 같은 질문에 다른 code를 낼 때가 있습니다. vLLM의 batch가 실행마다 다르게 묶이면서 값이 거의 같은 token 사이의 선택이 바뀌는 것으로 보입니다(원인은 확인하지 않았습니다). 같은 435개 질문으로 비교했습니다.

| 비교 | code가 달라진 질문 | 달라진 쌍의 cosine 평균 (최소) | `r_rep` 평균 차이 | `p_map` 평균 차이 |
|---|---|---|---|---|
| 단독 실행을 한 번 더 | 9 | 0.980 (0.906) | 0.0014 | 0.0003 |
| Solver 옆 대 단독 | 49 | 0.964 (0.411) | 0.0055 | 0.0014 |
| 단독 대 10,533개를 한 batch로 | 66 | 0.961 (0.411) | 0.0143 | 0.0026 |

- 비교 기준으로, 이 질문들에서 `r_rep`의 표준편차는 0.045, `p_map`은 0.069입니다.
- 같은 code의 embedding은 계산 순서와 batch가 달라도 cosine 1.0으로 같았습니다.
- memory bank에 들어간 질문의 code는 reward step에서의 code와 조금 다를 수 있습니다. supplementary code도 두 곳에서 서로 다른 vLLM 인스턴스를 쓰므로 같은 성질을 가집니다.

## 5. 공정 비교를 위한 설정

공식 R-Diverse(논문과 supplementary code)와 다르게 두는 값입니다. "여기" 열은 모두 R-Zero 포팅의 현재 값입니다. R-Quest 포팅도 질문 수(10,000개)와 replay 행의 Solver reward를 빼면 같습니다. 앞의 6개는 2026-11-11에 고정된 결정 사항입니다.

| 항목 | 공식 R-Diverse | 여기 (= R-Zero 포팅) |
|---|---|---|
| step당 prompt 수 (`data.train_batch_size`) | 512 | **128** (결정) |
| update 하나의 prompt 수 (`ppo_mini_batch_size`) | 128 | **32** (결정). step당 update 4회는 같음 |
| loss 집계 | micro-batch별 token 평균 | **verl 기본 `token-mean`** (결정) |
| weight decay | 1e-2 | **0** (결정) |
| stage 사이 export | bf16 | **bf16** (결정, 같음) |
| 형식 검사 | 마지막 `<question>` 블록, `\boxed{}` 없어도 통과 | **엄격한 검사** (결정) |
| 첫 step의 lr | 0 | 1e-6 |
| clip, KL | [0.2, 0.3], `low_var_kl`, 0.01 | [0.20, 0.28], `low_var_kl+`, 0.01 |
| 답 비교 (다수결, Solver reward) | `grade_answer` | CoSineVerifier |
| Solver 답 개수, sampling | reward 10개 / filter 9개, top_p 1.0, top_k 40 | 둘 다 10개, top_p 0.99 |
| 질문 생성 | 8,000개, top_p 0.95 | 8,000개, top_p 0.99 |
| Solver 데이터 구간 | [0.3, 0.8] | [0.25, 0.75] |
| Solver reward | 0.9 × 정답 + 0.1 × `<think>` 형식 | 0/1 |
| 최대 prompt 길이 (Solver) | 2048 | 4096 |
| iteration 수 | 5 | 10 |
| trainer GPU | 8장을 trainer와 reward가 번갈아 씀 | Challenger는 GPU 0, 1, reward는 GPU 2, 3. Solver는 4장 |
| 평가 | 10개 benchmark, GPT-4o 재검 | 수학 12개, mean@16 또는 mean@64, `math_verify` 후 CoSineVerifier. 공통 코드 기본 temperature 1.0; Inki 서버 평가는 사용자 결정으로 0.7(9.1절) |
| 학습 framework | EasyR1, vLLM 0.9.1 | verl `accb1a07` + patch, vLLM 0.11.0 |

논문 값을 그대로 두는 것(R-Diverse 고유): α = 1.0, β = 1.0, γ = 0.5, τ_max = 0.5, τ_mean = 0.25, ρ = 0.3, coder의 temperature 0, 군집 threshold 0.3, 평균 pooling.

R-Zero 포팅과의 차이는 다음 세 가지입니다. trainer 설정이 같다는 것은 두 smoke의 resolved Hydra config를 비교해 확인했습니다(9절).

1. Challenger reward: 반복 penalty가 BLEU 군집에서 SAM 군집으로 바뀌고 P_MAP이 더해짐
2. 매 iteration filter 뒤에 memory bank 갱신
3. iteration 2부터 Solver 데이터의 30%가 replay

iteration 1에서는 memory가 비어 있어 P_MAP이 0이고 replay도 없으므로, R-Zero 포팅과의 차이는 1번의 P_rep과 reward 식뿐입니다.

3번에서 따라오는 것 하나를 적어 둡니다. Solver stage는 어느 baseline에서나 128 × 15 = 1,920개 prompt를 뽑으므로, R-Diverse의 Solver가 iteration마다 보는 새 질문은 약 1,344개입니다(R-Zero는 1,920개). 공식 실행은 7,680개를 뽑아 섞인 데이터 전체를 한 번 이상 봅니다.

## 6. 결정

R-Diverse 고유 부분에서 논문, supplementary code, R-Zero 포팅이 서로 다르게 말하는 곳입니다. 2026-11-12에 모두 첫 선택지로 결정하셨습니다.

| # | 항목 | 결정 | 버린 선택지 |
|---|---|---|---|
| D1 | 형식 통과 rollout의 reward | `min(s, 1 − s) − P_rep − P_MAP`, clamp 없음 (논문 식 11, supplementary code) | R-Zero 포팅 식에 penalty만 교체: `max(0, 2·min(s, 1 − s) − P_rep − P_MAP)`. 실측에서 33.6%가 0이 됨 |
| D2 | 형식 실패 reward | `−1 − 1/n`, coder에 보내지 않음 (R-Zero 포팅) | supplementary code의 동작 재현 (step 1에서 약 −2.1) |
| D3 | code 생성 실패 | −10 (supplementary code) | 형식 실패와 같은 값 |
| D4 | P_rep의 분모 | step의 rollout 전체 n | code가 있는 rollout 수 |
| D5 | memory에 넣는 구간 | [0.25, 0.75]: Solver 학습 데이터가 된 질문 | [0.3, 0.8] |
| D6 | coder 모델 | `Qwen/Qwen2.5-Coder-7B-Instruct` | base 모델 |
| | 재시도 | 하지 않음 | 3회 |
| | embedding | 평균 pooling, instruction 없음, fp32 | 모델 카드 방식 |
| | replay 추출 | 이전 iteration 전체에서 균등, seed = iteration 번호, 과거 pseudo-label | seed 없음 |
| | replay가 모자랄 때 | 있는 만큼 쓰고 log에 경고와 실제 비율을 출력 | 오류로 중단 |
| | iteration 수 | 10 | 5 |
| | 일반 추론 benchmark 3개 | 넣지 않음 | 세 방법 모두에 추가 |

D5에 대해: 답이 10개라 다수 답의 비율은 0.1 단위입니다. [0.25, 0.75]는 {0.3, …, 0.7}, [0.3, 0.8]은 {0.3, …, 0.8}이므로 두 구간은 아래쪽이 같고 위쪽만 다릅니다(다수 답이 8개인 질문). 실측 2,665개 대 3,289개입니다.

"replay가 모자랄 때"는 두 검토가 반대로 지적한 항목입니다(8절). 계획 검토는 비율이 조용히 낮아지므로 멈춰야 한다고 했고, code-review는 그러면 full run이 iteration 2에서 다시 돌려도 계속 멈출 수 있다고 했습니다. 결정하신 대로 두었습니다. 발생하려면 새 질문이 memory의 2.33배를 넘어야 하므로 사실상 iteration 2에서만 가능합니다.

## 7. 구현

현재 상태의 설명은 `R-Diverse/README.md`에 있습니다. 여기에는 구성과, 계획에서 달라진 점만 적습니다.

### 7.1 파일

`R-Diverse/`는 `R-Zero/`의 사본에서 시작했습니다. `R-Zero/`와 `R-Quest/`는 건드리지 않았습니다.

| 구분 | 파일 | 내용 |
|---|---|---|
| R-Zero와 같은 파일 | `grpo_stage.sh`, `wait_gpu_free.sh`, `reward/`의 9개(`answer_equiv.py`, `verifier_client.py`, `prompts.py`, `rzero_batch_manager.py`, `solver_reward.py` 등), `question_gen/`, `question_filter/`의 `evaluate.py`, `cluster_answers.py`, `run_parallel.sh`, `vllm_service/`, `verifier_service/`, `evaluate/`, `benchmarks/`, `data/`, `patches/`, `requirements/`, 테스트 6개 | trainer 호출과 Hydra override, 형식 검사, prompt, Solver 답 sampling, filter의 답변과 다수결, Solver reward, verifier, 평가. `tests/test_sam_map.py`가 byte 단위로 비교합니다. |
| 새 파일 | `reward/sam.py` | code 생성 prompt(supplementary code와 같은 문자열), code 추출, 군집 크기, P_MAP, worker 실행 |
| | `reward/sam_worker.py` | GPU 1장의 한 단계. `code`(coder, vLLM)와 `embed`(embedder, HF)가 별도 프로세스 |
| | `reward/memory_bank.py` | iteration별 파일 쓰기와 읽기, 구간 통과 행, replay 추출. filter 뒤에 script로 실행 |
| | `run_rdiverse.sh`, `launchers/launch_rdiverse_4b.sh` | stage 이름 `rdiverse_iter<N>_...`, memory 경로, 모델 사전 확인, memory 파일 확인 |
| | `tests/test_sam_map.py` | 19개 |
| 수정 | `reward/challenger_reward.py` | BLEU 군집을 SAM으로 교체, P_MAP, reward 표, SAM을 Solver 답변과 함께 실행 |
| | `question_filter/upload_to_parquet.py` | replay 행 혼합, 새 질문이 한 batch 미만이면 중단 |
| | `challenger_train.sh`, `solver_train.sh` | iteration 번호와 memory 경로 전달, memory 갱신 단계, replay 인자. Hydra override는 그대로 |
| | `env_prelude.sh`, `cleanup_between_phases.sh`, `setup_env.sh` | 각각 몇 줄: wandb project와 coder의 메모리 비율, kill 대상에 `sam_worker.py`, 모델 2개 다운로드 |
| | `tests/test_format_and_penalty.py` | 형식 검사 테스트는 그대로, BLEU 테스트 대신 reward 표 테스트 |

### 7.2 GPU 사용

| 단계 | GPU 0, 1 | GPU 2, 3 |
|---|---|---|
| Challenger 학습 | trainer + rollout | step마다: Solver 답변(그 옆에서 SAM) → verifier 군집 |
| 질문 생성, filter | R-Zero와 같음 | R-Zero와 같음 |
| memory 갱신 | SAM | SAM |
| Solver 학습 | R-Zero와 같음 | R-Zero와 같음 |

- SAM은 질문만 있으면 되므로, reward step에서 Solver 서버가 답을 생성하는 동안 같은 GPU 2장에서 돕니다. coder가 끝나고 프로세스가 내려간 뒤 embedder가 올라갑니다. 두 모델이 동시에 올라가 있는 때가 없고, SAM 때문에 비는 GPU도 없습니다.
- coder에는 GPU의 0.15(`RDIVERSE_CODER_MEM_UTIL`, B200에서 27 GiB)를 줍니다. Solver 서버는 0.7입니다.
- memory 갱신은 구간 통과 질문을 4장에 나눠 같은 두 단계로 돕니다.
- trainer가 reward를 기다리는 동안 GPU 0, 1이 쉬는 것은 세 baseline 공통의 배치이고 바꾸지 않았습니다. 그 GPU에 SAM을 올리는 방법은 trainer의 여유 메모리가 측정되지 않았고 실패하면 trainer가 죽으므로 택하지 않았습니다.

### 7.3 계획에서 달라진 점

| 항목 | 계획 (이 보고서의 초판) | 구현 | 이유 |
|---|---|---|---|
| reward step의 SAM | verifier 뒤에 GPU 2 한 장 | Solver 답변과 동시에 GPU 2, 3 | 계획 검토의 차단 지적: GPU 3이 비고, coder가 embedder 동안 VRAM을 잡고 있음 |
| memory 갱신의 SAM | GPU 0 한 장 | 4장 | 같은 지적 |
| memory 파일 | `iter<N>.jsonl` + `iter<N>.npy` | `iter<N>.npz` 하나 | 두 파일을 따로 쓰면 사이에서 죽었을 때 짝이 어긋남 |
| memory 읽기 | N < t인 파일 | 1..t−1이 모두 있어야 하고, coder·embedder·pooling·prompt가 같아야 함 | 빠진 파일을 penalty 0으로 넘기지 않게 함 |
| parquet의 `extra_info.source` | 추가 | 추가하지 않음. replay 행은 `data_source`가 `rdiverse_replay` | `extra_info`의 key를 R-Zero와 같게 유지 |
| 128행 검사 | replay를 섞은 뒤의 행 수 | 이번 iteration의 질문 수 (R-Zero와 같음) | 섞은 뒤로 세면 R-Zero가 멈출 상황에서 계속 돌게 됨 |
| embedding batch | 16 | 64, 길이순 | 속도. 같은 code의 embedding은 cosine 1.0으로 같음 |
| coder가 실패한 질문 | −10만 부여 | −10을 주고 질문과 응답을 log에 출력. 한 번의 SAM에서 절반 초과이면서 10개 초과가 실패하면 중단 | coder가 고장 났을 때 전부 −10이 되는 것을 막음 |
| SAM 시간 제한 | reward의 7,200초 공용 | 단계당 1,800초 | 멈춘 worker가 step을 2시간 잡지 않게 함 |

## 8. 제3자 검토

요청에 따라 구현자와 별개의 subagent(Fable 5.2, high)가 세 번 검토했습니다. 지적과 조치입니다.

### 8.1 계획 검토 (구현 전)

판정: 논문과 supplementary code의 해석, 3절의 표, hyperparameter에 오류 없음. 차단 항목 1개.

| 지적 | 조치 |
|---|---|
| GPU 배치가 "빈 GPU 없음, 쓰지 않는 모델이 VRAM을 잡지 않음" 요구를 세 곳에서 어김 | 반영 (7.2절). 실측으로 확인 (4.4절) |
| replay가 모자랄 때 조용히 비율이 낮아짐 | 6절 참고. 결정대로 두고 경고를 출력 |
| memory 파일 두 개가 원자적으로 쓰이지 않음, 읽을 때 검사가 느슨함 | 반영 (7.3절) |
| "R-Zero의 기존 테스트가 그대로 통과" 등 지킬 수 없는 검증 항목 3개 | 반영: reward 테스트를 다시 썼고, 재실행 검증의 기준을 고침 |
| R-Zero와 같아야 하는 파일의 비교 테스트가 없음 | 반영: `test_shared_files_are_r_zeros` |
| coder는 `vllm serve`가 아니라 in-process 엔진이어야 함(`generation_config.json`의 repetition penalty), embedder dtype 명시 | 반영 |
| 결정에서 따라오는 결과 4가지가 문서에 없음 (replay가 새 질문을 밀어냄, 형식 실패의 상대적 크기 등) | 반영: README "What follows from these choices" |

### 8.2 simplify (1차 구현 뒤)

동작을 바꾸지 않고 정리했습니다. 구버전과 신버전의 `compute_score`를 무작위 60개 경우(형식 실패 221, code 실패 265, 정상 224)에서 비교해 byte 단위로 같음을 확인했다고 보고했습니다. 줄 수는 거의 그대로입니다(+5).

보고한 문제 후보 12개 중 반영한 것:

| 지적 | 조치 |
|---|---|
| 측정 도구가 기록된 JSON을 만들 수 없음(일부 분석을 따로 돌렸음) | 분석을 도구 안으로 옮기고 다시 실행 (4.4절) |
| 다른 SAM 설정으로 만든 memory가 첫 reward step의 끝에서야 발견됨 | reward 계산의 맨 앞에서 읽도록 옮김 |
| worker의 중간 파일이 `filtered/`에 쌓임 | `logs/_memory_tmp`로 옮김 |
| 시간 제한 검사가 완료 검사보다 먼저 있음 | 순서를 고침 |
| 구간이 비면 0으로 나눔, 단위 표기(GB/GiB) | 고침 |

반영하지 않은 것: 평가 디렉터리 이름에 `rdiverse_` 접두어가 없음(R-Quest와 같음), 1024 token에서 잘린 code가 유효로 처리됨(supplementary code와 같음. README에 적음).

### 8.3 code-review (최종)

판정: **rollout에 다른 rollout의 penalty가 붙거나, reward가 틀리거나, Solver 데이터가 잘못되는 결함 없음.** smoke의 실제 log로 4개 step의 `score`, `r_rep`, `p_map`, `max_sim`, `mean_sim`을 다시 계산해 불일치 0건, memory 파일과 parquet도 구간과 `random.Random(t).sample`의 결과와 일치함을 확인했다고 보고했습니다.

| 지적 | 심각도 | 조치 |
|---|---|---|
| replay 부족 시 full run이 영구히 멈출 수 있음 | 낮음~중간 | 결정대로 "있는 만큼"으로 되돌림 (6절) |
| SAM 단계의 시간 제한이 7,200초뿐 | 낮음~중간 | 단계당 1,800초 |
| "coder 고장" 검사가 질문 1~3개인 step에서도 걸림 | 낮음 | 절반 초과이면서 10개 초과일 때만 |
| 128행 검사가 replay 행을 셈 | 낮음 (공정성) | R-Zero와 같은 기준으로 고침 |
| −10의 원인이 남지 않음 | 낮음 | 질문과 응답을 log에 출력 |
| `_run_workers`(나눠 보내고 순서대로 합치는 부분)의 테스트가 없음 | 테스트 | 가짜 worker로 순서, 실패, 시간 초과를 검사하는 테스트 추가 |
| 파일 비교 테스트가 `git archive` 스냅샷에서 돌지 않음 | 테스트 | git 없이 디렉터리를 직접 비교 |
| replay 행이 Solver log에서 구별되지 않음 | 선택 | `data_source`를 `rdiverse_replay`로 |

반영하지 않은 것:

- trainer가 죽을 때 막 시작한 SAM worker가 약 1분 더 돌 수 있음: batch 작업이라 스스로 끝납니다. trainer를 죽이는 시험에서는 남은 프로세스가 없었습니다(9절).
- coder가 일찍 실패해도 Solver 답변이 끝난 뒤에야 오류가 보고됨(최대 약 6분): 실패하는 실행의 지연일 뿐이라 두었습니다.
- `cleanup_between_phases.sh` 등 세 파일이 몇 줄 때문에 통째로 복사돼 있음: R-Quest와 같은 구조입니다.

## 9. 실행 결과

GPU 실행은 작업 트리를 복사한 스냅샷(`/home/mlilab/rpalette_env/src/rdiverse_wip1`, `rdiverse_wip2`)에서 돌렸습니다. commit 전이라 `git archive` 대신 복사본을 썼습니다.

| # | 실행 | 코드 | 결과 | 소요 |
|---|---|---|---|---|
| 1 | SAM 측정 (`measure_sam.py`) | 구현 전 | 4.1~4.3절 | code 생성 71초, embedding 135초 |
| 2 | Solver 서버 옆 SAM 측정 (`measure_sam_colocation.py`) | 1차 구현 | 4.4절 | 약 40분 |
| 3 | smoke 3 iteration, Challenger 2 step | 1차 구현 | iteration 1, 2 통과. iteration 3 도중에 제가 중단(최종 코드로 다시 돌리기 위해) | 약 50분 |
| 4 | smoke 3 iteration, Challenger 2 step | 최종 | 통과 (exit 0). 세 iteration 모두 export와 memory 파일까지 완료 | 64분 |
| 5 | 4번의 log를 `check_rdiverse_rewards.py`로 재계산 | 최종 | 6개 step의 reward와 3개 iteration의 Solver 데이터가 모두 재계산과 일치 | 수 초 |
| 6 | resolved Hydra config 비교: 3번의 iteration 1 대 R-Zero 최종 smoke(`ceb0c46`) | — | 767개 key 중 Challenger 10개, Solver 8개가 다름. 모두 경로, 실험 이름, wandb project이고, Challenger의 step 수 2개는 smoke를 2 step으로 돌렸기 때문 | — |
| 7 | 단위 테스트 (CPU) | 최종 | 82개 통과 | 약 110초 |

**최종 smoke (4번)의 step별 값**

| iteration | step | rollout | 형식 통과 | code 있음 | memory 행 | `r_rep` 평균 | `p_map` 평균 | filter 구간 통과 | replay (비율) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 128 | 42 | 42 | 0 | 0.029 | 0 | 58 | 없음 |
| 1 | 2 | 128 | 53 | 53 | 0 | 0.030 | 0 | | |
| 2 | 1 | 128 | 49 | 49 | 58 | 0.030 | 0.287 | 73 | 31 (0.298) |
| 2 | 2 | 128 | 55 | 55 | 58 | 0.033 | 0.274 | | |
| 3 | 1 | 128 | 58 | 58 | 131 | 0.059 | 0.308 | 80 | 34 (0.298) |
| 3 | 2 | 128 | 50 | 50 | 131 | 0.039 | 0.295 | | |

- 모든 step에서 형식을 통과한 질문 전부가 code를 받았습니다. format 실패보다 낮은 점수를 받은 정상 rollout은 0개입니다.
- reward step의 SAM: code 단계 37~44초, embedding 단계 8~9초. Solver 답변이 끝난 뒤 SAM을 기다린 시간(`sam_wait`)은 매번 0초였습니다. smoke에서는 질문이 42~55개라 Solver 답변도 50~58초로 짧았는데도 그렇습니다.
- memory 갱신: 4장에서 57~62초(code 34~37초, embedding 23~25초. 대부분 모델 로드입니다).
- 5번의 재계산은 `measure_sam.py`의 군집과 penalty 함수(구현과 따로 쓴 것)로 `r_rep`과 `p_map`을 다시 구하고, reward 표와 parquet의 구성(구간 통과 질문 + 이전 iteration의 질문과 그때의 pseudo-label)을 확인합니다.
- 3번을 중단할 때 reward 계산 중인 trainer를 죽였고, 정리 뒤 GPU에 남은 프로세스는 없었습니다.

### 9.1 Inki 서버 full 및 평가 (2026-11-20 추가)

- Run: `R-Diverse/inki-server/runs/rdiverse4b_full_20261118T000102_277531`.
- Slurm `277531`: 2026-11-18, **COMPLETED / exit 0 / 19:03:44**. `r-self`, B200 4장, 32 CPU, 512 GiB. Solver 1~10의 step 15 HF export와 완료 표식 확인.
- 사용자 결정(2026-11-20): 기존 R-Zero 서버 평가와 비교하기 위해 **temperature 0.7**. 학습 사본과 공통 평가 코드는 보존하고 `eval/source/`만 변경. 12개 parquet는 현재 `R-Diverse/benchmarks/data`와 SHA-256 일치.
- 평가: Base + Solver 1~10, 모델당 **64,592응답**, 전체 710,512응답. Slurm array `287501`, `%1`로 GPU 4장씩 사용. 제출 당시 `core-extra` 계정 GPU 할당량 대기.
- [결과 보고서](../R-Diverse/inki-server/runs/rdiverse4b_full_20261118T000102_277531/eval/benchmark_results.md)는 각 모델의 전체 응답·채점 검증 뒤 자동 갱신한다. 미완료 모델은 점수에 포함하지 않는다. [실행 방법](../R-Diverse/inki-server/README.md#벤치마크-평가).

## 10. 확인하지 못한 것과 남은 일

- **본 설정 길이 실행**: 9.1절의 10-iteration full 완료. 별도 benchmark 평가는 제출했고 결과 보고서에서 완료 상태를 확인합니다.
- **여러 iteration에 걸친 P_MAP**: 4.2절의 P_MAP은 같은 iteration의 질문으로 만든 memory에 대한 값이라 상한에 가깝습니다. 본 설정으로 2 iteration을 돌려야 실제 분포가 나옵니다. smoke의 값은 Challenger가 1~2 step만 학습한 것이라 참고가 되지 않습니다.
- **coder 출력이 달라지는 원인**: vLLM의 batch 구성 차이로 추정했을 뿐 확인하지 않았습니다.
- **공식 R-Diverse의 실제 학습 곡선**: supplementary code는 실행하지 않았습니다(EasyR1 환경, 8 GPU, HF Hub 업로드가 필요). 2~3절은 정독과, 같은 설정으로 재현한 SAM 측정에 근거합니다.
- **vLLM 버전 차이**: coder의 출력이 vLLM 0.9.1(supplementary code)과 0.11.0(여기)에서 같은지는 비교하지 않았습니다.
- **embedder worker의 길이순 정렬과 되돌리기**: 단위 테스트가 없습니다(모델이 필요). 근거는 4.4절의 "같은 code는 cosine 1.0"과 smoke의 재계산 일치입니다.
- **Qwen3-8B-Base**: launcher를 만들지 않았고 실행하지 않았습니다. coder의 메모리 비율 0.15는 B200(179 GiB) 기준입니다.
- **supplementary code의 `evaluation/`, `memory_bank/sample_for_replay.py`, `filter_memory.py`**: 기본 설정에서 쓰이지 않거나 평가 전용이라 앞부분과 diff만 보았습니다.

## 11. 이 작업이 남긴 것

- repo: `R-Diverse/`, `audit/REPORT_RDIVERSE.md`, `audit/tools/`의 `measure_sam.py`, `measure_sam_colocation.py`, `check_rdiverse_rewards.py`, `audit/measurements/`의 `rdiverse_sam.json`, `rdiverse_sam_colocation.json`, 그리고 `CLAUDE.md` 갱신
- HF cache: `Qwen/Qwen2.5-Coder-7B-Instruct`(15 GB), `jinaai/jina-code-embeddings-1.5b`(2.9 GB)
- `/home/mlilab/rpalette_env/outputs/`: `rdiverse_plan/`(측정의 중간 결과), `rdiverse_smoke1/`, `rdiverse_smoke2/`(smoke의 log). 모두 지워도 됩니다.
- `/home/mlilab/rpalette_env/src/rdiverse_wip1`, `rdiverse_wip2`: GPU 실행에 쓴 코드 스냅샷
- smoke의 checkpoint는 확인 뒤 지웠습니다.
