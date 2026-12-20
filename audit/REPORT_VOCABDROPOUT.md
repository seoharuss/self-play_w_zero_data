# Vocabulary Dropout baseline 구현 보고서

- 대상: `Vocab-Dropout/` (신규), `audit/tools/`의 도구 3개
- 작업일: 2026-11-12~13. 구현 전의 계획서로 시작해, 결정, 구현, 검토의 결과를 채운 것입니다. 2~5절은 구현 전에 쓴 분석(계획 검토 뒤 측정 부분을 고침)이고, 6절부터는 결정과 구현 결과입니다. 현재 코드의 설명은 `Vocab-Dropout/README.md`, 남은 일은 `Vocab-Dropout/TODO.md`가 기준입니다.
- 환경: 4x B200, install root `/home/mlilab/rpalette_env` (verl `accb1a07` + patch, vLLM 0.11.0, torch 2.8.0)
- 원칙: R-Diverse 때와 같이 **R-Zero 포팅(`R-Zero/`)에서 출발하고 Vocabulary Dropout 고유 부분만 더합니다.**
- 대조한 자료
  - 논문: arXiv 2604.03472v4 (COLM 2026), 본문과 부록 A~F 전체
  - official code: `ARC-ASU/vocab_dropout` @ `5d6b4cf` (`/home/mlilab/vocab_dropout`). 학습에 관여하는 파일은 전부 읽었습니다.
  - 공식 R-Zero 코드 `Chengsong-Huang/R-Zero` @ `5699329`: official code와 `diff -r`로 대조했습니다.
  - 이 repo의 `R-Zero/`, `R-Diverse/`, 세 보고서, 설치된 verl과 vLLM 0.11.0의 rollout 경로
- 용어는 앞의 보고서들과 같습니다(stage, training step, optimizer update, export). 논문의 proposer는 여기서 Challenger라고 씁니다. 마스크는 "허용 토큰 집합"을 뜻합니다.

## 1. 결론 요약

**Vocabulary Dropout(이하 VD)을 R-Zero 포팅에 마스크 두 곳을 더하는 방식으로 구현했고, 제3자 검토 세 번을 거쳤습니다. verl은 고치지 않았습니다. 마지막 수정 뒤의 smoke와 full run은 아직입니다(`Vocab-Dropout/TODO.md`).**

- **방법 자체는 작습니다.** Challenger가 토큰을 뽑을 때, batch마다 새로 뽑은 무작위 토큰 집합(각 토큰이 확률 α로 살아남음)만 허용합니다. Challenger 학습 rollout과 Solver용 질문 생성 두 곳에 걸고, Solver 쪽과 loss 계산에는 걸지 않습니다. official code는 공식 R-Zero 코드에 이 마스크와 몇 가지 pipeline 변경을 얹은 것입니다.
- **R-Zero 포팅과 달라지는 것은 두 가지입니다(5절).** (1) Challenger 학습 rollout의 마스크, (2) 질문 생성의 마스크. smoke의 resolved Hydra config는 Challenger stage에서 agent loop key 2개, Solver stage에서는 경로와 이름만 R-Zero와 다릅니다(9절).
- **논문의 절차 중 따르지 않는 것은 Solver 정답 하나입니다.** 논문은 Challenger가 `\boxed{}`에 적은 답을 쓰고, 여기서는 측정을 보신 뒤 R-Zero와 같은 다수결 pseudo-label로 결정하셨습니다(6절 N1).
- **논문과 official code를 19개 항목에서 대조했고 17개가 다릅니다(3절).** 영향이 큰 것은 세 가지입니다.
  - official code는 Solver용 질문을 논문에 적힌 R-Zero prompt가 아니라 **"2~5단계 산수 word problem을 풀이와 함께 쓰라"는 별도 prompt**로 생성합니다. Challenger 학습은 R-Zero prompt로 합니다.
  - 마스크의 난수는 stage를 시작할 때마다 seed 42로 다시 시작합니다. 그래서 **모든 iteration이 같은 마스크 6개를 반복**합니다.
  - 보호 토큰 집합이 논문 설명("question 태그와 boxed 문법")보다 넓습니다: 숫자, 연산자, 괄호, 공백, 줄바꿈, 일부 LaTeX 명령까지 58개 id.
- **측정(4절)**
  - vLLM 0.11.0에서 마스크가 지켜집니다: 생성된 token 434만 개 중 허용 집합 밖의 것은 0개입니다.
  - base 모델의 엄격한 형식 통과율은 마스크 없이 36.1%, α=0.85에서 30.2%(4회 평균), α=0.75에서 26.3%입니다. `>\n\n` 토큰을 막는 마스크(전체의 15%)에서는 19%입니다. 4096 token 상한에 닿는 응답은 12.7%에서 α=0.85일 때 16.5~18.7%, α=0.75일 때 26.0%로 늘어납니다.
  - 마스크 자체의 속도 비용은 작습니다. 여러 engine을 thread 제한 없이 동시에 띄우면 CPU에서 서로 막혀 느려지므로 질문 생성에 `OMP_NUM_THREADS=8`을 줍니다.
  - **Challenger가 적은 답은 Solver의 답과 대부분 다릅니다.** 기존 smoke에서 Solver 데이터가 된 질문 651개 중, Challenger의 답이 다수결 답과 같은 것은 22.4%, 소수 답과만 같은 것은 14.3%, 어느 것과도 다른 것은 63.3%입니다(CoSineVerifier 기준).
- **결정(6절)**: α는 4B 0.85, 8B 0.75. 본 방법만 구현. N1~N6은 모두 추천대로: Solver 정답은 다수결 pseudo-label, 학습의 마스크는 step마다 하나, 마스크 seed는 run 안에서 반복 없음, 보호 토큰은 official code의 58개, 질문 생성은 R-Zero prompt에 256개마다 마스크 하나.
- **구현(7절)**: 새 파일 8개, 수정 8개. 새 모델 다운로드는 없고 GPU 배치는 R-Zero와 같습니다. CPU 테스트 75개 통과.
- **제3자 검토 3회(8절)**: 계획 검토, simplify, code-review. 최종 code-review의 판정은 "학습 결과를 틀리게 만드는 결함은 마스크 경로에서 나오지 않음"이고, 발견 7건(운영, 테스트, 문서)을 반영했습니다.
- **실행(9절)**: 2-iteration smoke에서 마스크가 step마다, iteration마다 새로 만들어지고 마스크 밖 token 없이 돌았습니다. 다만 이 smoke는 simplify와 code-review 반영 이전의 코드입니다.
- **남은 것(10절)**: 최종 코드의 smoke, full run.

## 2. 논문 정리

### 2.1 방법

- 문제의식: R-Zero식 self-play에서 Challenger가 reward를 만족하는 좁은 질문 틀로 수렴하고(논문 측정으로는 iteration 1~2 사이), BLEU 반복 penalty 같은 reward 쪽 장치로는 막지 못한다는 것입니다.
- Vocabulary Dropout: 어휘 V와 보호 토큰 집합 F가 있을 때, batch b마다 mask m^(b)를 뽑습니다. v ∉ F이면 Bernoulli(α), v ∈ F이면 1입니다(식 3). mask가 0인 토큰의 logit은 −∞가 됩니다(식 4). 확률을 낮추는 것이 아니라 0으로 만드는 hard mask이고, batch마다 다시 뽑으므로 non-stationary입니다.
- 거는 곳: 각 iteration의 두 단계 모두입니다. (a) Challenger GRPO 학습의 rollout sampling, (b) 학습이 끝난 Challenger로 Solver용 질문을 생성할 때.
- 걸지 않는 곳: policy gradient update는 전체 어휘에 대한 log-probability로 계산합니다(4.1절). Solver의 rollout, reward 계산용 Solver 답변, filter, 평가에도 걸지 않습니다.
- 학습 절차(4.2절, Algorithm 1): R-Zero와 같되 한 가지가 다릅니다. **Solver의 정답은 Challenger가 적은 답입니다.** 논문이 "R-Zero는 Solver의 다수결 pseudo-label을 쓰는데 우리는 다르다"고 명시합니다. Solver reward는 그 답과 맞으면 1, 아니면 0입니다. 질문은 다수 답 비율이 [0.3, 0.7]인 것만 남깁니다.
- Challenger reward(식 2, Algorithm 1): 비율 acc가 [0.3, 0.7] 안이면 min(acc, 1 − acc), 밖이면 0. 형식 실패는 0. 여기에 R-Zero의 BLEU 반복 penalty가 붙습니다.

### 2.2 구현 세부 (부록 B, E, F)

| 항목 | 논문 값 |
|---|---|
| 마스크 구현 | vLLM `SamplingParams.allowed_token_ids`. batch 시작에 Bernoulli mask를 뽑고 F를 더해 id 목록을 넘김(부록 B.2, Figure 4) |
| α | 0.75와 0.85를 실험. Table 15에는 0.75. 4B는 0.85가 가장 좋고(평균 39.3, baseline 38.3, 0.75는 36.5), 8B는 0.75가 가장 좋음(43.8, baseline 39.4) |
| 보호 집합 F | "question 태그와 boxed 답 문법 같은 format-critical token" |
| 모델 | Qwen3-4B-Base, Qwen3-8B-Base. Challenger와 Solver 모두 같은 checkpoint에서 시작 |
| iteration | 5 |
| Challenger | 전체 batch 16, G = 4, step 6, temperature 1.0, top_p 0.99, 최대 응답 2048 token |
| Solver | 전체 batch 8, step 20 |
| Solver 답 개수 M | 10 |
| optimizer | AdamW, lr 1e-6, weight decay 1e-2, warmup 0, grad norm 1.0, KL `low_var_kl` β = 1e-2, bf16 |
| GPU | 실행당 H200 2장. Challenger 단계는 1장이 학습, 1장이 Solver 서버 |
| prompt | R-Zero의 questioner prompt 그대로("6절의 모든 결과가 이 prompt") |
| 평가 | 6개 benchmark(annealing 실험에 Minerva 추가), temperature 0.7, `math_verify`, 3회 실행 평균 |

범위 밖으로 정하신 것: train-only/gen-only ablation, α annealing, KL-Cov/Clip-Cov, 다양성 지표(Vendi, epiplexity 등).

## 3. 논문과 official code의 차이

official code는 공식 R-Zero 코드(EasyR1 계열 verl fork, vLLM 0.9.1)에서 출발합니다. `diff -r`로 본 변경은 마스크(`verl/utils/vocab_constraint.py`, `vllm_rollout_spmd.py`), KL-Cov/Clip-Cov loss, 질문 생성 script, filter와 upload, reward 함수(`caller_no_rm.py`), 실행 script입니다. `fsdp_workers.py`와 GRPO의 기본 loss는 공식 R-Zero와 같습니다.

### 3.1 Vocabulary Dropout 고유 부분

| # | 항목 | 논문 | official code |
|---|---|---|---|
| 1 | 보호 집합 F | question 태그와 boxed 문법 | 두 묶음의 합집합. (a) eos, pad, `additional_special_tokens`를 합쳐 14개 id. (b) 문자열 42개 목록을 각각 tokenize해서 나온 id 전부: `<question>`, `\boxed{` 외에 숫자 0~9, `+ - * /`, 괄호류, `" : , _ $`, 공백, 줄바꿈, `\frac`, `\sqrt`, `\left`, `\right`, `\cdot`, `\times`, `\div`, 그리고 쓰이지 않는 DAG 형식용 `<structure>`, `vars`, `query`. Qwen3 tokenizer에서 (b)는 44개 id입니다. |
| 2 | 마스크가 덮는 범위 | 전체 어휘 V | `tokenizer.vocab_size`(151,643) 미만의 id만 추첨합니다. 그 위의 id는 1번의 14개만 허용되므로, 모델 어휘 151,936개 중 279개(`<think>`, `</think>`, `<tool_call>` 등 12개와 미사용 267개)는 **어느 마스크에서도 막힙니다.** 논문 Figure 4의 코드도 `tokenizer.vocab_size`를 쓰므로, 다른 것은 본문의 표현뿐입니다. |
| 3 | "batch마다 새 mask" | fresh mask per batch | 난수 생성기를 stage마다 `VOCAB_SEED`(기본 42)로 새로 만듭니다. 이 값을 iteration에 따라 바꾸는 코드가 없으므로 **Challenger 학습의 마스크 6개가 모든 iteration에서 같습니다.** 질문 생성은 shard i가 seed 42 + i를 쓰므로, shard 0의 앞 6개 마스크가 학습의 6개와 같습니다. |
| 4 | 마스크 하나의 단위 | batch | 학습: step 하나의 rollout 전체(16 prompt × 4 = 64개). 질문 생성: 256개씩(4,000개 shard마다 16개 마스크). |
| 5 | α | Table 15는 0.75 | 기본값은 `VOCAB_METHOD=none`, `VOCAB_RATIO=1.0`(마스크 없음). README가 "4B는 0.85, 8B는 0.75"라고 안내합니다. |
| 6 | 질문 생성 prompt | R-Zero questioner prompt | `solver_train.sh`가 `question_generate_freeform.py`를 부릅니다. prompt는 "math word problem을 만들고 단계별로 풀어라. 2~5단계의 + − × ÷, 값은 모두 양의 정수, 마지막에 `\boxed{}`"입니다. R-Zero prompt는 Challenger GRPO 학습에만 쓰입니다. **즉 학습한 prompt와 질문을 생성하는 prompt가 다릅니다.** 논문 부록 C의 예시 질문(쿠키 굽기, 농장 등)은 이 word problem 형식입니다. |
| 7 | 질문 생성 sampling | (rollout의 top_p 0.99만 기재) | temperature 1.0, top_p 0.95, 최대 4096 token |
| 8 | 외부 reward model | 쓰지 않음 | 질문 생성 script가 `Skywork-Reward-V2-Llama-3.2-3B` 폴더가 있으면 불러서 점수가 낮은 질문을 버립니다. README는 이 모델을 받으라고 하지 않으므로 기본 실행에서는 건너뜁니다. |
| 9 | Challenger reward | 구간 밖이면 0, 형식 실패 0 | `max(0, min(s, 1 − s) − 군집 크기/n)`. 구간 조건이 없고, 형식 실패는 −1입니다. |
| 10 | 형식 검사와 답 추출 | question 태그와 `\boxed{}` | 첫 `<question>…</question>`과 정규식 `\boxed\{([^}]+)\}`. 중괄호가 중첩되면 잘립니다: `\boxed{\frac{3}{4}}`의 답이 `\frac{3`이 되고, 이 문자열이 Solver의 정답이 됩니다. |
| 11 | Solver 정답 | Challenger가 적은 답 | 같음(`upload.py`가 `ground_truth`를 씀) |
| 12 | log-probability | 전체 어휘 | 같음(actor가 마스크 없이 다시 계산) |

### 3.2 pipeline과 학습 설정

| # | 항목 | 논문 | official code |
|---|---|---|---|
| 13 | Solver batch | 전체 batch 8, micro-batch 2 / 4 | `main.sh`가 32, 8 / 16을 export합니다. `solver_train.sh`만 따로 실행할 때의 기본값이 8입니다. |
| 14 | Solver reward | 0/1 | `0.9 × 정답 + 0.1 × 형식`. 형식은 `<think>…</think>` 뒤에 `\boxed{}`가 있는지입니다(공식 R-Zero와 같음). |
| 15 | filter의 비율 | 다수 답과 일치하는 비율 | 다수 답 개수 / 10. `none`, `n/a` 같은 답은 투표에서 빼지만 분모에는 남깁니다. 공식 R-Zero는 답 9개에 분모가 유효 답 수였습니다. 질문에 "box"가 들어 있거나 다수 답에 "text"가 들어 있으면 버립니다. |
| 16 | Solver 답 sampling | 기재 없음 | temperature 1.0, top_p 1.0, top_k 40 (reward와 filter 모두) |
| 17 | optimizer update 수 | 기재 없음 | Challenger는 rollout 64개를 16개씩 나눠 step당 4회, stage당 24회. Solver는 `main.sh` 기본값에서 step당 5회, stage당 100회. |
| 18 | 첫 step의 lr | warmup 0 | `fsdp_workers.py`가 공식 R-Zero와 같은 파일이므로, `REPORT.md`에서 확인한 대로 stage의 첫 step은 lr 0입니다. |
| 19 | clip | 기재 없음 | [0.2, 0.3] (config 기본값) |

논문과 같은 것: lr 1e-6, weight decay 1e-2, KL `low_var_kl` 0.01, grad norm 1.0, Challenger step 6, Solver step 20, G = 4, M = 10, 구간 [0.3, 0.7], iteration 5, Challenger 학습의 prompt.

## 4. 측정

도구는 `audit/tools/measure_vocab_mask.py`, `audit/tools/measure_challenger_label.py`이고, 결과는 `audit/measurements/vocab_dropout_*.json`입니다. official code는 import하지 않고 마스크 구성(seed 하나의 `random.Random`, id마다 한 번 추첨, 보호 집합)을 도구 안에 다시 적었습니다.

### 4.1 tokenizer에서 본 마스크 (CPU)

Qwen3-4B-Base 기준입니다.

| 항목 | 값 |
|---|---|
| `tokenizer.vocab_size` / `len(tokenizer)` / 모델 어휘 | 151,643 / 151,669 / 151,936 |
| eos = pad | 151643 `<|endoftext|>` (보호됨) |
| 보호 id | special 14개 + 형식 44개. 논문 설명대로 최소로 잡으면 형식 8개(`<`, `>`, `\`, `{`, `}`, `</`, `question`, `boxed`) |
| 어느 마스크에서도 막히는 id | 279개 |
| 허용 id 수 | α=0.85에서 약 129,000개, α=0.75에서 약 113,700개 |
| 같은 seed | 같은 마스크 순서(3.1절 3번 확인) |

형식에 맞는 출력을 tokenize하면 `>\n`, `>\n\n`, `}}`, `{\` 같은 합쳐진 토큰이 나옵니다. 이들은 보호 집합에 없으므로 마스크마다 1 − α의 확률로 막히고, 그때 모델은 `>` 다음 `\n`처럼 보호된 토큰으로 돌아가야 형식을 지킬 수 있습니다. 줄바꿈은 official 집합에서만 보호됩니다.

### 4.2 마스크 아래의 Challenger 출력 (GPU 1장씩)

Qwen3-4B-Base, 이 repo의 Challenger prompt와 질문 생성 sampling(temperature 1.0, top_p 0.99, 최대 4096 token), 조건마다 1,024개, 256개마다 새 마스크(seed 42의 official 구성)입니다.

| α | 보호 집합 | 엄격한 형식 통과 | official 형식 통과 | 4096 token 상한 | 평균 token | 통과 질문의 평균 단어 수 | 생성 시간 |
|---|---|---|---|---|---|---|---|
| 1.0 | (마스크 없음) | 36.1% | 59.8% | 12.7% | 841 | 48.1 | 141초 |
| 0.85 | official | 30.8% | 51.3% | 18.7% | 1,075 | 63.9 | 302초 |
| 0.75 | official | 26.3% | 45.0% | 26.0% | 1,343 | 61.4 | 346초 |
| 0.85 | 최소 | 27.6% | 45.8% | 18.1% | 1,024 | 59.7 | 298초 |

- 응답을 독립으로 보면 통과율의 표준오차는 약 1.5%p이고, 마스크 4개를 단위로 보면 약 2%p입니다. α=0.85(official)는 같은 조건을 세 번 더 돌려 31.6%, 27.9%, 30.5%가 나왔고, 네 번의 평균은 30.2%입니다(4,096개). α=0.75의 하락은 뚜렷합니다. official 집합과 최소 집합의 차이는 이 표본으로는 확정하지 못합니다.
- 마스크별 통과율은 α=0.85에서 27.0~35.9%이고, 마스크가 없을 때 256개 묶음별 값도 31.6~41.8%로 비슷하게 흔들립니다. 다만 이 4개 마스크는 `</question>`에서 `\boxed`로 넘어가는 자리의 토큰(`>\n\n`, `\n\n`, `}}`)을 하나도 막지 않았습니다(계획 검토의 지적). 그런 마스크는 아래에서 따로 쟀습니다.
- 통과한 질문은 마스크가 있을 때 더 깁니다(48 → 60~64 단어). 논문의 관찰과 같은 방향입니다. 통과한 질문 중 중복은 어느 조건에서도 없었습니다.
- 생성 시간은 이 표에서 α=0.85가 2.1배이지만, 대부분은 네 실행이 CPU를 다툰 결과였습니다. vLLM은 요청마다 약 13만 개의 id를 CPU에서 마스크 표에 쓰는데, torch가 thread를 core 수만큼 쓰면 여러 engine이 서로 막습니다. 같은 조건을 세 개씩 동시에 돌리면 기본 thread에서 177초, `OMP_NUM_THREADS=8`에서 148초, 1에서 148초입니다(마스크 없는 실행은 141초). 그래서 질문 생성 프로세스에 `OMP_NUM_THREADS=8`을 줍니다. 계산 결과는 바꾸지 않는 설정입니다.
- 마스크 준수: 별도 실행(α=0.85, 256개, 64개마다 새 마스크)에서 생성된 token 250,721개가 모두 자기 마스크의 허용 집합 안에 있었습니다. 이 표의 네 실행은 token id를 저장하지 않아 이 확인에서 빠졌습니다. 그 뒤의 실행 7개(아래 표와 thread 비교)에서도 밖의 token은 0개였습니다.

형식 전환 토큰을 막는 마스크를 골라 256개씩 생성한 결과입니다(α=0.85, official 보호 집합). α=0.85에서 각 토큰은 마스크의 15%에서 막힙니다.

| 마스크가 막는 토큰 | 엄격한 형식 통과 | official 형식 통과 | 4096 token 상한 |
|---|---|---|---|
| `\n\n` | 35.2% | 54.7% | 11.7% |
| `}}` | 37.1% | 50.4% | 18.0% |
| `>\n\n` | 19.1% | 37.9% | 20.3% |
| 세 개 모두 | 16.4% | 37.5% | 19.5% |

`>\n\n`이 막히면 base 모델의 통과율이 평균 30%에서 19%로 내려갑니다(표준오차 약 3%p). 무너지지는 않지만, 학습에서는 마스크 하나가 step 전체를 덮으므로 그런 step은 형식 실패(−1 − 1/n)가 더 많은 batch가 됩니다.

### 4.3 Challenger가 적은 답과 Solver의 답 (GPU 1장, verifier)

Solver 정답을 Challenger의 답으로 바꾸면 무엇이 달라지는지를 기존 산출물로 쟀습니다. R-Zero smoke 5 iteration과 R-Diverse smoke 5 iteration(6개 폴더 중 하나는 생성 파일이 없음)의 생성 질문과 filter 결과를 질문 단위로 묶었습니다. 구간 [0.25, 0.75]에 든 것은 902개이고, 그중 다수결 답이 파싱되지 않은 `"None"`인 251개는 parquet을 만들 때 버려지므로 **실제로 Solver 데이터가 되는 651개**에서 Challenger의 답과 Solver의 답 10개를 비교했습니다. 처음 보고는 902개 기준이었고, 계획 검토의 지적으로 고쳤습니다.

| 비교 방법 | Challenger 답 = 다수결 답 | 소수 답과만 같음 | 어느 것과도 다름 | Solver 답 중 같은 것의 평균 비율 |
|---|---|---|---|---|
| CoSineVerifier (Solver reward와 같은 비교) | 22.4% | 14.3% | 63.3% | 14.4% |
| `math_verify` (더 엄격) | 18.9% | 14.4% | 66.7% | 12.3% |

- Solver stage의 rollout은 이 답들을 낸 것과 같은 Solver가 다시 뽑는 것입니다. 그러므로 stage를 시작할 때 Solver reward의 기대값은 약 0.14이고(다수결 정답이면 구간 정의상 0.3~0.7), 질문의 약 63%에서는 rollout 5개가 거의 모두 0점입니다. GRPO는 group 안의 reward가 모두 같으면 advantage가 0이므로 그 질문들은 gradient를 만들지 않습니다.
- 나머지 37% 중 22%p는 Challenger의 답이 다수결 답과 같아 어느 방식이든 같은 정답이고, 14%p는 Solver의 소수 답 쪽이 정답이 됩니다.
- 논문은 Challenger 답의 정확도를 iteration 1에서 56~81%, 이후 30~40%로 보고합니다(Table 6). 이는 전체 생성 문제에서 GPT-4.1-mini가 본 정답률이고 위 표는 구간 통과 문제에서 Solver 답과의 일치율이라 같은 양이 아닙니다. official code의 질문 생성 prompt(풀이를 먼저 쓰는 산수 word problem, 3.1절 6번)에서는 일치율이 더 높을 것으로 추정하지만 재지 않았습니다.
- 한계: smoke의 Challenger는 32 prompt로 1 step만 학습한 것이라 base 모델에 가깝고, 마스크가 없습니다. 본 설정에서 학습된 Challenger의 값은 실행해야 알 수 있습니다. 논문은 마스크가 답 정확도를 약 7%p 낮춘다고 보고합니다.

## 5. 공정 비교를 위한 설정

official VD와 다르게 두는 값입니다. "여기" 열은 모두 R-Zero 포팅의 현재 값이고, 앞의 6개는 2026-11-11에 고정된 결정 사항입니다.

| 항목 | 논문 / official code | 여기 (= R-Zero 포팅) |
|---|---|---|
| step당 prompt 수 (`data.train_batch_size`) | Challenger 16, Solver 8(논문) 또는 32(code) | **128** (결정) |
| update 하나의 크기 (`ppo_mini_batch_size`) | Challenger rollout 16개 | **32 prompt** (결정). step당 update 4회는 같음 |
| loss 집계 | micro-batch별 token 평균 | **verl 기본 `token-mean`** (결정) |
| weight decay | 1e-2 | **0** (결정) |
| stage 사이 export | bf16 | **bf16** (결정, 같음) |
| 형식 검사 | 첫 question 블록과 `\boxed\{[^}]+\}` | **엄격한 검사** (결정) |
| stage당 step | Challenger 6, Solver 20 | 5, 15 |
| stage당 optimizer update | 24, 100 | 20, 60 |
| 첫 step의 lr | 0 (code) | 1e-6 |
| clip, KL | [0.2, 0.3], `low_var_kl`, 0.01 | [0.20, 0.28], `low_var_kl+`, 0.01 |
| 최대 응답 길이 | 학습 2048, 질문 생성 4096 | 4096 |
| Challenger reward | `max(0, min(s, 1 − s) − r_rep)`, 형식 실패 −1 (code) | `max(0, 1 − 2|p − 1/2| − r_rep)`, 형식 실패 `−1 − 1/n` |
| 답 비교 (다수결, Solver reward) | `grade_answer` | CoSineVerifier |
| Solver 답 sampling | 10개, top_p 1.0, top_k 40 | 10개, top_p 0.99 |
| 질문 생성 | 8,000개, top_p 0.95, word problem prompt (code) | 8,000개, top_p 0.99, R-Zero prompt |
| Solver 데이터 구간 | [0.3, 0.7], 분모 10 | [0.25, 0.75]. 빈 box만 분모에서 빠지고, box가 없는 답은 `"None"`으로 분모에 남음 |
| Solver reward | 0.9 × 정답 + 0.1 × `<think>` 형식 (code), 0/1 (논문) | 0/1 |
| Solver 정답 | Challenger가 적은 답 | **다수결 pseudo-label** (결정, 2026-11-13) |
| Solver의 group 크기 | 5 | 5 |
| iteration 수 | 5 | 10 |
| GPU | H200 2장 | Challenger는 GPU 0, 1, reward는 GPU 2, 3. Solver는 4장 |
| 평가 | 6개 benchmark, temperature 0.7, `math_verify` | 수학 12개, temperature 1.0의 mean@16 또는 mean@64, `math_verify` 후 CoSineVerifier (2026-11-13에 변경, `REPORT_FINAL.md` 10절) |
| 학습 framework | EasyR1 계열 fork, vLLM 0.9.1 | verl `accb1a07` + patch, vLLM 0.11.0 |

VD 고유 부분으로 논문이나 official code의 값을 그대로 두는 것: `allowed_token_ids`로 거는 hard mask, α(4B 0.85, 8B 0.75, 결정), Challenger 학습 rollout과 질문 생성 양쪽에 적용, log-probability는 전체 어휘, 보호 토큰 집합, 질문 생성의 마스크 단위 256개.

R-Zero 포팅과의 차이는 다음 두 가지입니다.

1. Challenger 학습 rollout에 마스크. Hydra key로는 `actor_rollout_ref.rollout.agent.default_agent_loop`와 `agent_loop_config_path` 두 개가 Challenger stage에서만 달라집니다.
2. 질문 생성에 마스크.

Challenger reward, filter, Solver 정답, Solver reward는 R-Zero 포팅과 같은 파일입니다. 논문의 절차 중 따르지 않는 것은 Solver 정답 하나이고(논문: Challenger가 적은 답), 이유는 6절 N1에 있습니다. Challenger가 적은 답은 `generated/`의 json에 남으므로 `audit/tools/measure_challenger_label.py`로 사후에 다수결 답과 비교할 수 있습니다.

## 6. 결정

### 6.1 이미 결정된 것 (2026-11-12)

| 항목 | 결정 | 버린 선택지 |
|---|---|---|
| α | 4B 0.85, 8B 0.75 | 둘 다 0.75, 4B에서 두 값 모두 실행 |
| Solver 정답 | Challenger가 적은 답. **2026-11-13에 다수결 pseudo-label로 변경(N1)** | 측정 후 결정 |
| 구현 범위 | 본 방법만 | ablation 스위치와 annealing, KL-Cov/Clip-Cov |

그 밖은 R-Diverse 때의 결정을 따른다고 보고 계획했습니다: iteration 10, R-Zero 포팅과 같은 파일은 byte 단위로 같게 유지, 일반 추론 benchmark는 넣지 않음.

### 6.2 2026-11-13의 결정

4절의 측정을 보신 뒤 모두 첫 선택지로 결정하셨습니다. N1은 두 지시가 엇갈려 따로 확인받았습니다.

| # | 항목 | 결정 | 버린 선택지 |
|---|---|---|---|
| N1 | Solver 정답 | **다수결 pseudo-label** | Challenger가 적은 답 (논문, 11-12의 결정) |
| N2 | 학습에서 마스크 하나의 단위 | **step 하나의 rollout 전체(512개)**. stage당 마스크 5개 | 16 prompt(rollout 64개)마다. stage당 40개 |
| N3 | 마스크 seed | **run의 seed, iteration, 단계, 순번으로 정해 한 run 안에서 반복 없음** | official code처럼 stage마다 같은 seed |
| N4 | 보호 집합과 추첨 범위 | **official code 그대로**: 58개 보호, 279개는 항상 막힘 | 최소 집합 22개(special 14 + 형식 8) |
| N5 | 질문 생성 prompt | **R-Zero prompt** (논문, 다른 baseline과 같음) | official code의 word problem prompt |
| N6 | 질문 생성에서 마스크 하나의 단위 | **256개** (official code). 8,000개에 마스크 32개 | GPU shard 하나(2,000개)에 하나 |

- **N1**: 4.3절의 측정이 근거입니다. Challenger의 답을 쓰면 Solver 질문의 약 63%가 gradient를 만들지 않습니다. 22%는 다수결과 같은 정답이고, 14%는 Solver의 소수 답 쪽으로 당기는데 그 답이 맞는지는 알 수 없습니다. 논문의 실험 조건(official code 기준으로는 풀이를 쓰는 word problem prompt)에서 이 비율이 어땠는지는 재지 않았으므로, "논문 조건과 다르다"는 것은 추정입니다. 다수결로 두면 R-Zero 포팅과의 차이가 마스크 두 곳뿐이라 논문 Table 1의 "baseline 대 VD"와 같은 비교가 됩니다. 논문이 명시한 절차 하나를 따르지 않는 것이므로 README의 차이 표에 적습니다.
- **N2**: official code에서는 마스크 하나, BLEU penalty를 계산하는 묶음, update에 들어가는 묶음이 모두 step 하나입니다. 여기서도 step 단위로 두면 그 구조가 유지되고(step이 8배 큰 것은 다른 baseline과 같은 차이), stage당 마스크 수도 5개로 논문의 6개와 비슷합니다. 64개 단위로 나누면 마스크당 rollout 수는 논문과 같아지지만 한 step 안에 마스크 8개가 섞입니다.
- **N3**: stage마다 같은 seed를 쓰면 10 iteration 동안 Challenger가 같은 마스크 5개만 봅니다. 논문이 설명하는 작동 원리("마스크가 매번 바뀌어 고정된 우회 전략을 만들 수 없다")와 맞지 않으므로 의도한 동작으로 보이지 않습니다. 다만 논문의 수치는 그 코드에서 나왔을 것입니다.
- **N4**: 측정에서 official 집합의 통과율이 조금 높았지만(30.8% 대 27.6%) 표본으로 확정되는 차이는 아닙니다. 논문 수치를 낸 구성이고 줄바꿈과 숫자를 보호하므로 official 쪽을 추천합니다.
- **N5**: 공정 비교 원칙으로는 R-Zero prompt가 맞습니다. N1과 묶여 있어서 적었습니다: word problem prompt를 쓰면 Challenger의 답이 더 믿을 만해지지만 R-Zero, R-Quest, R-Diverse와 질문의 종류가 달라집니다.

## 7. 구현

현재 상태의 설명은 `Vocab-Dropout/README.md`에 있습니다. 여기에는 구성과, 계획에서 달라진 점만 적습니다.

### 7.1 마스크를 넣는 자리

**Challenger 학습 rollout.** 설치된 verl에서 rollout은 sample마다 하나의 요청입니다. `AgentLoopWorker`가 config에서 sampling 값을 dict로 만들고, `SingleTurnAgentLoop.run(sampling_params, **kwargs)`이 이를 vLLM 서버로 넘기며, 서버는 `SamplingParams(max_tokens=…, **sampling_params)`로 만듭니다. 그래서 dict에 `allowed_token_ids`를 넣으면 verl을 고치지 않고 마스크가 걸립니다.

- `SingleTurnAgentLoop`를 상속한 agent loop(`rollout/vd_agent_loop.py`)를 verl의 기존 설정 `rollout.agent.agent_loop_config_path`와 `rollout.agent.default_agent_loop`로 등록합니다. 다른 baseline이 쓰는 verl 설치와 `grpo_stage.sh`는 그대로입니다. rollout worker(Ray actor)가 모듈을 import할 수 있게 `challenger_train.sh`가 `PYTHONPATH`에 `rollout/`을 더합니다.
- 어느 rollout이 어느 마스크를 쓰는지는 **데이터 행에 적습니다.** Challenger의 prompt parquet은 이 repo가 만들고(`data/build_dummy.py`) `data.shuffle=False`이므로, 행마다 `extra_info`에 α(`vd_alpha`)와 마스크 seed(`vd_mask_seed`)를 넣으면 `run()`이 `kwargs["extra_info"]`로 받습니다. 한 prompt의 rollout 4개는 같은 행에서 나오므로 같은 마스크를 씁니다. verl 내부의 step 번호나 worker 분할에 기대지 않고, 무엇이 적용됐는지가 parquet에 남습니다.
- 이 대응은 trainer가 행을 순서대로 batch 크기만큼 가져갈 때만 성립하므로, `RZERO_EXTRA_HYDRA`가 Challenger의 batch 크기, `data.shuffle`, 데이터 파일, `rollout.agent.*`를 바꾸면 stage가 시작하지 않습니다.
- agent loop는 응답의 token이 모두 허용 집합 안인지 확인하고, 아니면 오류로 멈춥니다.
- actor는 `old_log_probs`를 전체 어휘로 다시 계산합니다(`calculate_log_probs: false`, verl 기본값). 논문과 같습니다.
- vLLM 0.11.0은 `allowed_token_ids`를 raw logit에 먼저 적용하고(`−∞`) 그 뒤에 temperature와 top_p를 적용합니다.

**질문 생성.** `question_gen/question_generate.py`가 prompt 256개마다 `SamplingParams`를 하나씩 만들어 `generate()`에 목록으로 넘깁니다. 호출은 한 번이라 engine은 마스크가 다른 요청을 한 batch에 섞습니다. 응답마다 같은 token 검사를 합니다.

**마스크 정의는 한 파일**(`rollout/vocab_mask.py`)에 두고 두 곳이 같이 씁니다. seed는 문자열 `<VD_SEED>/iter<N>/<단계>/<순번>`이고(단계는 `train` 또는 `gen<shard>`), `random.Random`에 그대로 줍니다. `hash()`를 거치지 않으므로 프로세스가 달라도 같은 마스크가 나옵니다. `VD_SEED`의 기본값은 42입니다.

### 7.2 파일

`Vocab-Dropout/`은 `R-Zero/`의 사본에서 시작했습니다. `R-Zero/`, `R-Quest/`, `R-Diverse/`는 건드리지 않았습니다.

| 구분 | 파일 | 내용 |
|---|---|---|
| 새 파일 | `rollout/vocab_mask.py` | 보호 id, Bernoulli 추첨, seed 규칙, 허용 id 목록(프로세스 안에서 cache), token 검사 |
| | `rollout/vd_agent_loop.py`, `rollout/agent_loops.yaml` | 행의 `extra_info`에서 α와 seed를 읽어 `allowed_token_ids`를 넣는 agent loop와 그 등록 |
| | `run_vocab_dropout.sh`, `launchers/launch_vd_4b.sh`, `launch_vd_8b.sh` | stage 이름 `vd_iter<N>_…`, α(4B 0.85, 8B 0.75)와 범위 검사, iteration 번호(`VD_ITER`) export |
| | `tests/test_vocab_mask.py` | 마스크의 구성, seed 규칙(다른 프로세스 포함), 행과 마스크의 대응, agent loop, R-Zero와 같은 파일 비교 |
| | `TODO.md` | 남은 일과 새 환경에서 재개하는 방법 |
| 수정 | `data/build_dummy.py` | 행마다 `extra_info`에 α와 마스크 seed |
| | `challenger_train.sh` | parquet 인자, agent loop의 Hydra key 2개, `PYTHONPATH`, `RZERO_EXTRA_HYDRA` guard |
| | `question_gen/question_generate.py`, `run_parallel.sh` | 256개마다 마스크, token 검사, `OMP_NUM_THREADS=8` |
| | `env_prelude.sh`, `launchers/common.sh`, `README.md` | wandb project와 `VD_SEED`, 실행 script 이름, 설명 |
| R-Zero와 같은 파일 | `grpo_stage.sh`, `solver_train.sh`, `reward/` 전부, `question_filter/` 전부, `vllm_service/`, `verifier_service/`, `evaluate/`, `benchmarks/`, `patches/`, `requirements/`, `setup_env.sh`, `cleanup_between_phases.sh`, `wait_gpu_free.sh`, 기존 테스트 | `tests/test_vocab_mask.py`가 byte 단위로 비교합니다. |

새 모델은 필요 없습니다. `setup_env.sh`와 verl patch도 그대로입니다.

### 7.3 GPU 사용과 시간

GPU 배치는 R-Zero와 같습니다. 마스크는 Challenger rollout(GPU 0, 1)과 질문 생성(4장)에서 계산되고 추가 모델이 없습니다. vLLM의 마스크 표가 engine당 CPU와 GPU에 각 156 MB를 씁니다.

늘어나는 시간은 마스크 때문에 응답이 길어지는 만큼(4.2절: token 수 +28%)과 요청당 CPU 비용입니다. 질문 생성은 thread 수를 제한하면 마스크 없는 실행과 비슷한 속도가 나옵니다(4.2절). Challenger rollout의 verl 경로는 요청마다 약 13만 개의 id 목록(0.5 MB)을 Ray로 넘기는데, smoke에서 잰 값으로는 R-Zero와 큰 차이가 없습니다(9절).

토큰 평균 loss와의 상호작용 하나를 적어 둡니다. 4096 token 상한에 닿은 응답이 차지하는 token 비중은 base 모델에서 마스크 없이 62%, α=0.85에서 71%, α=0.75에서 79%입니다(4.2절 수치로 계산). loss가 `token-mean`이므로 iteration 1 초반 Challenger loss의 그만큼이 잘린 응답에 실립니다. official code는 학습 응답 상한이 2048이고 micro-batch 2개 안에서 평균을 내므로 이 증폭은 이 포팅(과 같은 설정을 쓰는 다른 baseline)에서만 생기고, 마스크가 그것을 키웁니다. `token-mean`과 4096은 고정된 결정이라 그대로 둡니다.

### 7.4 계획에서 달라진 점

| 항목 | 계획 (이 보고서의 초판) | 구현 | 이유 |
|---|---|---|---|
| Solver 정답 | Challenger가 적은 답 | 다수결 pseudo-label | 결정 N1. `question_filter/`는 R-Zero와 같은 파일로 남음 |
| `solver_train.sh` | iteration과 α를 인자로 전달 | 수정하지 않음 | 값은 환경 변수(`VD_ALPHA`, `VD_SEED`, `VD_ITER`)로 전달 |
| 마스크 seed | "run의 seed, iteration, 단계, 순번" | 문자열 seed, `VD_SEED` 기본 42 | 계획 검토: `hash()`는 프로세스마다 다르고 run seed의 출처가 없었음 |
| 질문 생성의 token 검사 | agent loop에만 | 두 곳 모두 | 계획 검토: 마스크가 섞이는 경로는 질문 생성 쪽임 |
| 요청마다 log | seed와 token 수 | 프로세스와 마스크마다 한 줄 | 512개 요청마다 찍을 필요가 없고, 행의 seed는 parquet에 있음 |
| 질문 생성의 thread | — | `OMP_NUM_THREADS=8` | 4.2절의 측정 |
| `VD_ALPHA` 검사 | — | (0, 1] 밖이면 시작하지 않음 | simplify의 지적: 85 같은 값이 조용히 R-Zero를 돌림 |
| 느릴 때의 대비책 | `custom_async_server` | 없음 | 계획 검토: 그 방법은 가장 작은 비용만 없앰. 측정상 필요하지 않음 |

## 8. 제3자 검토

세 번 모두 별도의 Fable 5.2 (effort high) subagent가 했습니다.

### 8.1 계획 검토 (구현 전)

판정: 뼈대는 성립하고 차단 사항 없음. 3절의 19개 항목, 마스크 전달 경로, `extra_info`와 step의 대응, GPU 배치는 코드를 읽어 확인됨. 고칠 것 6가지:

| # | 지적 | 조치 |
|---|---|---|
| 1 | N1의 근거 측정이 902개 기준인데, 그중 251개는 다수결 답이 `"None"`이라 Solver 데이터가 아님. "소수 쪽으로 당긴다(평균 12%)"는 문장이 틀림. 논문 Table 6과는 같은 양의 비교가 아님 | 651개로 다시 재고(4.3절) 문장을 고침. 결론의 방향은 같음. "논문 조건과 다르다"는 추정으로 표시 |
| 2 | 질문 생성에서 마스크를 섞는 방식은 vLLM의 행 교환 코드 때문에 attention backend에 의존함(FLASH_ATTN에서는 해당 없음). 기본 smoke는 shard당 마스크가 하나라 그 경로를 지나지 않음 | 질문 생성에도 token 검사를 넣음. smoke는 `NUM_Q=2048`로 실행 |
| 3 | 마스크가 4096 상한 도달을 늘리고 `token-mean`과 겹치는 효과가 계획서에 없음 | 7.3절과 README에 적음 |
| 4 | "특정 마스크가 형식을 무너뜨리지 않았다"는 형식 전환 토큰이 막힌 경우를 보지 않은 결론. 표준오차도 낮게 잡음 | 그 토큰을 막는 마스크 4개를 따로 잼(4.2절). 문장을 고침 |
| 5 | 2배 느려지는 원인은 token당이 아니라 요청당 CPU 비용과 thread 경합. `custom_async_server`는 가장 작은 부분만 없앰 | thread 수를 바꿔 다시 잼: 경합이 원인. 질문 생성에 `OMP_NUM_THREADS=8` |
| 6 | run seed의 출처가 없음. `hash()`는 프로세스마다 다름. `RZERO_EXTRA_HYDRA`로 batch 크기나 shuffle을 바꾸면 step과 마스크의 대응이 조용히 깨짐 | 문자열 seed와 `VD_SEED`, guard 추가, 다른 프로세스에서 같은 마스크가 나오는지 테스트 |

반영하지 않은 것: official의 word problem prompt로 일치율을 재는 측정(N1이 이미 결정됨. 추정으로 남김), `VLLM_ATTENTION_BACKEND` 검사(token 검사가 결과를 직접 잡음), smoke에서 special token 개수 세기.

### 8.2 simplify (1차 구현 뒤)

1차 구현이 작아 고친 것도 작습니다. 정리 전후에 마스크 36개의 sha256과 `build_dummy.py`의 parquet이 byte 단위로 같고, 테스트는 74개 통과입니다.

- 고친 것: `build_dummy.py`와 `question_generate.py`의 import를 R-Zero의 줄을 그대로 둔 채 `from rollout import vocab_mask`로 바꿈(R-Zero와의 diff 축소). 틀린 주석 2곳(`VD_SEED`의 출처). 테스트의 파일 비교를 `filecmp`로, tokenizer 로드를 R-Diverse와 같은 형태로. README의 중복 표 2개. 측정 도구 2개의 중복 목록.
- 발견하고 손대지 않은 결함 의심 5개와 조치: `VD_ALPHA` 범위 검사 없음(추가함). guard가 `data.gen_batch_size` 등을 놓침(추가함). 이 보고서 7절이 구현과 두 군데 다름(7절을 구현 기준으로 다시 씀). seed 문자열의 표기를 고정하는 테스트 없음(추가함). `vocab_size` 이상 id의 단언이 실패할 수 없음(가짜 tokenizer에 `__len__`을 줘서 실패할 수 있게 함).

### 8.3 code-review (최종)

판정: **학습 결과를 틀리게 만드는 결함은 마스크 경로에서 나오지 않음.** 발견 7건은 운영, 테스트 견고성, 문서 문제. export된 Challenger의 tokenizer가 base와 같은 보호 id 58개와 byte 단위로 같은 마스크를 주는 것, `extra_info`가 agent loop까지 도달하는 것, `check()`의 예외를 삼키는 곳이 없는 것, 고정된 FLASH_ATTN backend에서 vLLM의 마스크 행 추가·제거·condense가 올바른 것이 확인됨.

| # | 발견 | 조치 |
|---|---|---|
| 1 | stage 이름과 skip 판정에 α와 seed가 없어, 같은 `CKPT_ROOT`로 α나 seed를 바꿔 다시 돌리면 이전 export가 새 run의 것으로 쓰임 | run이 `<CKPT_ROOT>/vd_settings`에 모델, α, seed를 적고, 다른 조합이 적혀 있으면 시작하지 않음. README의 "`CKPT_ROOT`를 공유할 수 있다"는 문장 삭제 |
| 2 | `VD_ALPHA=0.85.1`이 검사를 통과해 stage의 cleanup trap이 걸린 뒤에 죽음. `VD_SEED`는 검사가 없음 | 정규식을 좁히고 `VD_SEED`가 정수인지도 검사. stage가 시작하기 전(`run_vocab_dropout.sh`)에 함 |
| 3 | `RZERO_EXTRA_HYDRA` guard가 denylist라 `+data.sampler…`가 통과하고, cleanup trap 뒤에 있음 | 같은 자리로 옮기고 `data.*`와 `rollout.agent.*` 전부를 거부 |
| 4 | `TODO.md`가 "GitHub에 올라가 있다"고 하지만 untracked | commit과 push로 해소 |
| 5 | 같은 파일 비교 테스트가 R-Zero의 작업 트리를 걸어, 거기에 실행 산출물이 생기면 실패함 | git이 있으면 `git ls-files`를 쓰고, 없으면(snapshot) 전체를 걷도록 고침 |
| 6 | 다른 프로세스 테스트가 `sys.path[:2]`에 의존 | 두 디렉터리를 명시 |
| 7 | "α ≥ 1이면 마스크 없음" 규칙이 agent loop와 질문 생성 두 곳에 있음 | `vocab_mask.allowed_ids`가 α ≥ 1에서 `None`을 돌려주게 해 한 곳에 둠 |

덧붙인 것: 7번으로 질문 생성의 loop가 바뀌었고 그 뒤로 GPU에서 돌리지 못하므로, vLLM을 가짜로 바꿔 `question_generate.py`의 `main()`을 CPU에서 돌리는 테스트를 넣었습니다(600개: 마스크 3개가 256, 256, 88개에 걸리는지, seed 이름, 밖의 token에서 멈추는지, α=1.0에서 마스크가 없는지).

검토가 명시적으로 확인하지 못했다고 적은 것: R-Zero와의 Hydra override 전수 비교와 smoke 산출물로 본 마스크 짝(둘 다 9절에서 확인), `PYTHONPATH`와 `OMP_NUM_THREADS`가 Solver stage에 주는 영향(`PYTHONPATH`는 `challenger_train.sh` 안에서만, `OMP_NUM_THREADS`는 질문 생성 프로세스에만 설정됨).

## 9. 실행 결과

GPU 실행은 smoke 하나입니다(`outputs/vd_smoke1`). **simplify와 code-review 반영 이전의 코드**(snapshot `src/vd_wip1`)로 돌렸고, 설정은 2 iteration, Challenger 2 step × 32 prompt, 질문 2,048개, Solver 1 step × 8 prompt입니다. 그 뒤의 변경은 CPU 테스트(75개 통과)로만 확인됐습니다.

| 확인 | 결과 |
|---|---|
| 끝까지 돌았는가 | 2 iteration 모두 완료, 종료 코드 0. iteration 2의 stage 시간은 Challenger 544초, 질문 생성과 filter 629초, Solver 261초 |
| agent loop가 Ray actor에서 import되는가 | 됨. `AgentLoopWorker` 8개가 step마다 같은 마스크를 만듦 |
| 학습의 마스크 | iteration 1: `42/iter1/train/0`, `/1`. iteration 2: `42/iter2/train/0`, `/1`. step마다 하나, iteration마다 다름 |
| 행과 마스크 | `challenger_prompts.parquet` 96행(32 × 3)이 32행마다 seed 하나 |
| 질문 생성의 마스크 | shard마다 2개(`42/iter1/gen<0-3>/0`, `/1`, iteration 2는 `42/iter2/…`), 한 engine batch에 섞여 쓰임 |
| 마스크 밖 token | 없음(있으면 run이 멈춤) |
| resolved config, Challenger | R-Zero smoke와 736개 key 중 14개가 다름: agent loop 2개, 경로와 이름 10개, smoke의 step 수 2개 |
| resolved config, Solver | 10개가 다름: 모두 경로와 이름 |
| Solver의 정답 | parquet 181행의 `ground_truth`가 모두 filter의 다수결 답 |

iteration 1의 수치입니다. R-Zero 쪽은 `final_head_smoke_rzero`(Challenger 1 step)입니다.

| | R-Zero smoke | VD smoke |
|---|---|---|
| Challenger step 1: rollout 평균 생성 시간 | 9.9초 | 12.7초 |
| Challenger step 1: 평균 응답 길이, 상한 도달 | 1,064 token, 16.4% | 1,230 token, 25.0% |
| Challenger step 2 (VD만) | — | 5.2초, 723 token, 10.2% |
| 질문 생성 | 400개 | 2,048개: GPU당 512개에 83~98초 |
| 형식 통과 | 143 / 400 (35.8%) | 576 / 2,048 (28.1%) |
| filter 뒤의 질문 수 | 130개 | 503개, 그중 구간 통과 181개 (36.0%) |
| stage 시간 | — | Challenger 603초, 질문 생성과 filter 622초, Solver 265초 |

- iteration 2에서는 filter 뒤 582개 중 254개(43.6%)가 구간을 통과했습니다.
- 128개짜리 step 하나씩의 비교라 상한 도달률의 차이(16.4% 대 25.0%)는 표본 오차 안일 수 있습니다. iteration 2의 두 step은 14.8%와 18.0%였습니다.
- verl 경로에서 요청마다 id 목록을 넘기는 비용은 step 시간에서 드러나지 않습니다.
- log의 `Traceback` 두 종류(종료 시 wandb `finish`, `resource_tracker`의 `KeyError`)는 R-Zero smoke에도 있는 종료 시 메시지입니다.

## 10. 확인하지 못한 것과 남은 일

`Vocab-Dropout/TODO.md`에 재개 방법과 함께 있습니다.

- **code-review 반영 뒤의 코드로 smoke를 돌리지 않았습니다.** 9절의 smoke는 simplify 이전의 snapshot입니다.
- full run과, 거기서만 잴 수 있는 것: 학습된 Challenger의 마스크 아래 형식 통과율과 상한 도달률, 형식 전환 토큰이 막힌 step의 reward, iteration당 시간, 구간 통과 질문 수.
- 본 설정에서 Challenger 답과 Solver 답의 일치율(4.3절은 smoke 산출물 기준).
- 논문의 3회 실행이 `VOCAB_SEED`를 바꿨는지. 공개된 script에는 바꾸는 곳이 없습니다.
- official code의 질문 생성 prompt가 논문 실험에 실제로 쓰였는지는 코드와 부록 C의 예시로 추정한 것입니다. 저자에게 확인한 것은 아닙니다.
- 8B launcher는 R-Zero 포팅에서도 실행된 적이 없습니다.

## 11. 서버 full 완료와 평가 준비 (2026-11-20)

- `vd4b_full_20261118T190532_283859`: 10 iteration 완료, Slurm `283859` = `COMPLETED`, `0:0`, 17시간 19분 29초. Solver export 10개 확인.
- 사용자 결정: base와 Solver iter 1~10을 temperature **0.7**로 평가. 12종 mean@16/mean@64, 최대 16,384 tokens, top_p·top_k 미지정, 기존 채점 규칙. 기존 R-Zero 서버 평가와 같은 설정.
- `Vocab-Dropout/inki-server/eval.sh`: 모델별 4 GPU array task, 동시 1개, `own`, 6시간. 별도 평가 사본의 temperature만 변경하며 공통 `evaluate/`와 학습 사본은 보존.
- 결과: `<run>/eval/{base,iter1..iter10}/`, 검증 후 `eval/benchmark_results.md` 자동 갱신. 사용자 요청으로 **평가 미제출**, 측정 점수 없음.
