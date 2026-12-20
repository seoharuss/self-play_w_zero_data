# R-Zero 최종 Challenger 후보와 Solver 학습 질문의 의미적 다양성

기본 대상은 `rzero4b_full_20261115T030507_274105`의 **iter1–10 전체**다. 최종 Challenger가 생성한 후보(`challenger_final`)와 실제 Solver 학습 batch에 들어간 질문(`solver_train`)을 구분하여, 총 20개 집합의 여섯 지표를 계산한다. Qwen3-Embedding-4B를 고정하며 학습 코드·보상·필터는 수정하지 않는다.

## 먼저 확인한 사항

2026-11-22 원본 생성 파일·학습 rollout 전수 확인 결과. Challenger는 매 iteration 8,000개를 생성했고, 아래 형식 통과 질문 전부를 분석한다.

| Iteration | Challenger 형식 통과 | 형식 실패 | Solver 실제 입력 | Solver 고유 문자열 | Solver 한자 포함 입력 |
|---|---:|---:|---:|---:|---:|
| 1 | 7,365 | 635 | 1,920 | 1,915 | 74 |
| 2 | 7,763 | 237 | 1,920 | 1,919 | 65 |
| 3 | 7,869 | 131 | 1,920 | 1,920 | 177 |
| 4 | 7,851 | 149 | 1,920 | 1,920 | 825 |
| 5 | 7,854 | 146 | 1,920 | 1,920 | 1,409 |
| 6 | 7,867 | 133 | 1,920 | 1,920 | 1,748 |
| 7 | 7,899 | 101 | 1,920 | 1,920 | 1,838 |
| 8 | 7,892 | 108 | 1,920 | 1,920 | 1,832 |
| 9 | 7,913 | 87 | 1,920 | 1,920 | 1,854 |
| 10 | 7,872 | 128 | 1,920 | 1,920 | 1,767 |
| 합계 | **78,145** | **1,855** | **19,200** | — | — |

- 최종 후보는 `generated/iterN_solver_full_{0,1,2,3}.json`에서 읽는다. `score=0`은 형식 통과, `score=-1`은 형식 실패다. 실패 행에는 질문 본문 대신 raw 생성 응답 전체가 들어 있어 지표에서 제외하고 실패 수·비율을 별도로 저장한다. 형식 통과는 수학적 validity를 뜻하지 않는다. 난이도나 Solver 정답률로 후보를 추가 선별하지 않는다.
- Solver는 매 iteration의 `logs/rollouts_solver/1.jsonl`–`15.jsonl`을 읽는다. 각 step은 640개 응답 = 128개 질문 입력 × 응답 5개다. 실제 학습 입력은 총 19,200회다.
- `(decoded input, ground truth)`별 응답 수를 5로 나눠 질문 입력 횟수를 복원한다. 같은 질문을 실제로 여러 번 학습한 횟수는 유지한다. 응답 순서가 섞여도 동작한다.
- 전체 input 문자열과 label을 원본 parquet에 대조한다. 질문 안의 `user`, `assistant` 문자열을 잘라내는 방식은 쓰지 않는다. 위 실행의 불일치는 0이다.
- 동일 질문·정답의 parquet 행이 여러 개면 원본 행 중 어느 것을 샘플링했는지 로그만으로는 구별할 수 없다. 질문별 입력 횟수는 구별 가능하며, 가능한 parquet 행 번호를 모두 기록한다.
- 모든 batch 질문을 포함한다. reward=0, GRPO advantage=0, invalid로 의심되는 질문도 별도로 제외하지 않는다. 따라서 "유효 gradient를 만든 질문만"의 분석은 아니다.
- 한자 포함 비율은 언어 구성의 보조 진단이며, 정확한 언어 판별이나 다양성 점수가 아니다. 영어·중국어 전환이 임베딩에 미치는 영향은 최근접 질문 쌍에서 확인해야 한다.
- 질문 본문만 임베딩한다. system instruction, Solver 풀이, pseudo-label은 넣지 않는다. 숫자·수식·언어는 변환하지 않는다.
- 두 집합을 합쳐 저장하는 분석 레코드는 97,345개다. 이는 고유 질문 수가 아니며, 같은 질문이 후보와 Solver 집합에 모두 속할 수 있다. 각 iteration의 모든 Solver 질문이 최종 후보에 존재하는지도 확인한다.
- 임베딩 계산만 동일 문자열을 재사용한다. 지표에서는 생성·학습 입력의 실제 중복 횟수를 유지한다.

## 전체 분석과 같은 크기의 비교

`run_question_diversity.sh`는 iter1–10 및 두 집합을 명시적으로 지정한다. 다음 두 결과를 모두 생성한다.

1. **전체 질문 결과:** 20개 집합 각각의 모든 질문으로 여섯 지표를 계산한다. 후보를 1,920개로 줄여 이것을 대신하지 않는다.
2. **동일 크기 비교:** 집합 크기에 따른 최근접 거리 등의 차이를 확인하기 위해 각 집합에서 1,920개 입력을 무복원 추출하여 5회 측정한다. 실제 동일 질문의 반복은 유지한다. Solver 집합은 원래 1,920개이므로 매회 전체를 사용하며 표본 추출에 따른 표준편차는 0이다. 오차 막대는 표본 간 표준편차이며 신뢰구간이 아니다.

전체 결과와 동일 크기 결과는 별도 CSV·그림에 저장한다. 각 그림은 iter1–10을 x축으로 두 집합의 추이를 함께 표시한다. 지표의 질문 간 거리는 **동일 집합·동일 iteration 내부**에서 계산한다. iter1–10을 하나로 합친 점수나 서로 다른 iteration 사이의 모든 질문 쌍을 나열하는 분석은 아니다. 군집과 NovelSum 밀도 기준은 두 집합·모든 iteration에 공통이다.

## 실행

기존 R-Zero 실험의 **`r-self` conda 환경**을 사용한다. 기본 Python은 `/home/nas_main/youngwoo/.miniconda3/envs/r-self/bin/python`이며, 터미널에서 어떤 환경을 활성화했는지와 관계없이 이 경로로 실행한다.

로그인 노드에서 `setup.sh`를 실행하면 현재 설치된 모든 패키지 버전을 constraint로 고정하고, 분석에 부족한 패키지만 추가한다. 별도 가상환경을 만들지 않는다. 설치 내역·전후 package freeze는 `cache/setup/<시각>_<pid>/`에 기록한다. 기존 버전과 양립하지 않는 의존성은 자동 업그레이드 대신 설치 오류로 보고한다. Qwen3-Embedding-4B의 HF revision은 commit SHA로 고정하고 `model.lock.json`에 NAS snapshot 경로를 기록한다.

HF 인증은 `/home/nas_main/youngwoo/home/inki/.hf-inki/token`에서 읽는다. 모델 정보 조회와 다운로드 양쪽에 이 토큰을 명시적으로 전달하므로 공유 로그인 환경의 다른 계정·만료된 토큰을 사용하지 않는다. 토큰 원문은 로그·모델 lock에 저장하지 않는다. 인증 파일을 옮기면 `QD_HF_TOKEN_PATH` 또는 `prepare-model --token-file`로 지정한다. 모델 cache는 인증 폴더와 별개로 이 분석 폴더의 `cache/huggingface/`에 둔다.

```bash
cd /home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/question_diversity
bash setup.sh
```

그다음 `run_question_diversity.sh`를 작업 스크립트로 제출한다. 이 작업은 코드를 새 분석 디렉터리에 복사하고, 두 집합을 추출한 뒤 할당받은 GPU에서 임베딩을 계산한다. 성공하면 자신의 완료를 기다리는 CPU 지표 계산 작업을 제출하고 GPU를 반환한다.

```bash
sbatch run_question_diversity.sh
```

경로를 명시하려면:

```bash
sbatch run_question_diversity.sh \
  /home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/runs/rzero4b_full_20261115T030507_274105 \
  /home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/question_diversity/results/rzero_qwen4b_01
```

- GPU job: B200 1장, CPU 8, RAM 48G. 질문 임베딩만 수행한다.
- CPU job: GPU 없이 CPU 16, RAM 32G. embedding job의 `afterok` dependency로 여섯 지표와 그림을 계산한다. 실패한 dependency는 취소한다.
- 각 job의 2시간은 초기 wall-time 상한이다. 전체 작업 시간·메모리는 아직 실측하지 않았다.
- `own` QoS, `python:3.12-bookworm` worker image. `--export=NONE`으로 부모의 분산학습 환경을 넘기지 않는다.
- 실제 추론·전체 지표 계산은 로그인 노드에서 실행하지 않는다. CLI도 해당 단계를 sbatch 밖에서 거부한다.
- `bash run_question_diversity.sh`도 지원한다. 이 경우 로그인 노드에서는 질문 추출과 제출만 수행하고, GPU/CPU 작업을 순서대로 제출한다. 기존 `bash submit.sh`는 같은 제출 helper로 유지한다.
- GPU와 CPU job 모두 제출 단계에서 확인한 `r-self` Python 경로를 `python.path`로 전달받는다. 별도의 `conda activate`는 필요 없다. 환경 위치가 옮겨지면 `QD_PYTHON=/absolute/path/to/r-self/bin/python`으로 지정할 수 있다. 직접 sbatch 제출에서는 `sbatch --export=QD_PYTHON=...,QD_MODEL_LOCK=...`로 환경·모델 경로를 명시한다.
- source snapshot에는 실행 코드와 requirements가 남는다. 원래 코드가 바뀌어도 제출한 작업은 영향을 받지 않는다.
- 직접 sbatch 제출의 진입 로그는 이 폴더의 `question-diversity-<job_id>.log`이며, 그 안의 `Analysis:` 경로 아래에서 embedding 로그와 `jobs.txt`를 확인한다. 실제 제출 전에는 GPU 추론을 수행하지 않는다.

모델 다운로드 없이 패키지만 준비하려면 `bash setup.sh --packages-only`를 사용한다. 패키지 설치는 로그인 노드에서만 수행하며 worker는 준비된 환경을 사용한다.

2026-11-22 `r-self` 준비 결과: 기존 패키지 291개의 버전 변경·삭제 0개. `matplotlib==3.11.2`와 종속 패키지 5개(contourpy, cycler, fonttools, kiwisolver, pyparsing)를 추가했고 `pip check`가 통과했다. 기존 NumPy 1.26.4, torch 2.8.0, Transformers 4.56.1을 사용한다. 기록은 `cache/setup/20261122T135620_1242796/verification.json`에 있다.

같은 날 `.hf-inki/token`으로 전체 `setup.sh` 완료. Qwen3-Embedding-4B revision `5cf2132abc99cad020ac570b19d031efec650f2b`를 다운로드했으며 가중치 2개 shard·398 tensors·8,043,548,672 payload bytes가 index와 일치한다. 설정·토크나이저의 오프라인 로딩을 확인했다. 이 재실행에서 패키지 변경은 0개다. 기록: `cache/setup/20261122T140707_1386789/model_verification.json`, 로그: `cache/setup/setup_inki_20261122.log`. GPU 추론·전체 지표 계산은 아직 실행하지 않았다.

## 집합의 해석

최종 후보는 Challenger의 생성 분포를, 실제 Solver 입력은 선별·샘플링 후 학습한 분포를 측정한다. 생성 후보가 다양하지만 Solver 입력이 좁아지면 선별·샘플링 과정의 집중 가능성을 조사하고, 두 집합 모두 좁아지면 생성 분포의 collapse 가능성을 조사한다. 여섯 점수만으로 원인을 확정하지 않는다.

| 집합 | 저장 위치 | 현재 분석 |
|---|---|---|
| 최종 Challenger 후보 | `generated/iterN_solver_full_*.json` | 형식 통과 전부 포함 |
| Solver 실제 입력 | `logs/rollouts_solver/*.jsonl` | 전부 포함; 응답 5개는 입력 1회로 복원 |
| 전체 학습 parquet | `parquet/iterN_solver_full.parquet` | 원본 질문 대조에 사용; 별도 세 번째 집합으로 계산하지 않음 |
| Challenger 학습 중 rollout | `logs/rollouts_challenger/{step}.jsonl` | 제외; 업데이트 도중 모델의 질문들이므로 최종 후보와 구별 |

실제 iter1의 흐름은 생성 8,000개 → 형식 통과 7,365개 → 학습 parquet 3,255행 → Solver 입력 1,920회이다. iter10은 각각 8,000 / 7,872 / 3,969 / 1,920이다. 형식 실패 행의 `question` 필드에는 문제 본문 대신 **raw 생성 응답 전체**가 저장되므로, 의미적 질문 다양성 계산에서는 `score=0`인 형식 통과 질문을 사용하고 형식 실패율은 별도 보고해야 한다. 형식 통과는 수학적 validity를 보장하지 않는다.

질문 추출만 CPU에서 확인:

```bash
python analyze.py extract --out /tmp/rzero_question_exposures_check
```

이 폴더의 `preflight/both_cohorts/`에는 실제 run의 20개 집합·97,345개 레코드를 검증한 추출 결과가 있다. 기존 `preflight/` 루트의 Solver 전용 결과는 보존했다. 새 추출·분석에는 새 디렉터리를 사용한다. 완성된 embedding cache는 입력·설정·파일 hash가 모두 일치할 때만 `embed` 단계에서 재사용한다. 부분 계산 결과에는 완료 manifest가 없으며 최종 결과로 취급하면 안 된다.

## 지표와 기본 설정

모든 질문에 같은 모델과 표현을 적용한다. 기본 입력은 bare question이며 query/document의 비대칭 instruction을 사용하지 않는다. 선택적인 `embed --instruction`은 모든 질문에 동일하게 적용되며 manifest에 남는다. 공식 Qwen 예제의 last-token pooling을 사용하고, float32에서 L2 정규화한다. bf16 inference, SDPA, batch 16, 최대 8,192 tokens이다. 길이가 넘으면 자르지 않고 실패하므로, 필요한 경우 상한을 명시적으로 늘린다.

정규화한 벡터를 `e_i`, `K_ij = e_i · e_j`, `D_ij = 1 - K_ij`로 정의한다. 아래 여섯 점수는 높을수록 해당 정의의 다양성이 크다.

| 지표 | 구현 정의 | 기본값·주의점 |
|---|---|---|
| Mean pairwise cosine distance | 대각선 제외한 `D_ij`의 평균 | 서로 멀리 떨어진 소수 유형의 반복에도 높을 수 있음 |
| Nearest-neighbor distance | 질문마다 자기 자신을 제외한 최소 `D_ij`, 이후 평균 | cosine 0.8/0.9/0.95 이상 이웃을 가진 비율·분위수도 저장. 임계값은 진단용이며 검증된 의미 중복 기준이 아님 |
| Semantic clustering + entropy | 공통 군집의 비율 `p_c`에 대한 `-sum(p_c log p_c)` | 전체 97,345개로 MiniBatchKMeans를 fit하되 각 집합·iteration의 총 fitting weight를 같게 설정. 점수는 집합 내 실제 빈도로 계산. 주 결과 k=50, 민감도 k=25/100, seed=20261122 |
| Vendi Score | `exp(-sum(lambda log lambda))`, lambda는 `K/N`의 고유값 | raw cosine Gram kernel, centering/음수 cosine 절삭 없음. N이 임베딩 차원보다 크면 같은 비영 고유값을 갖는 `E.T @ E / N`으로 정확 계산. 상한은 `min(N, embedding dimension)` |
| DCScore | `sum_i softmax(K_i / tau)_i` | 공식 예제의 tau=1을 주 결과로 사용; tau=0.1/0.05도 저장. 유한 tau에서는 서로 다른 질문이어도 점수가 N이 되는 것은 아님 |
| NovelSum | 공식 코드의 density × rank-weighted cosine distance 평균 | 아래의 공식 코드 관례와 참조 분포를 명시적으로 적용 |

주 지표의 순서·설정은 결과를 보기 전에 고정한다. 민감도 결과 중 유리한 설정만 골라 보고하지 않는다.

### NovelSum 구현 관례

공식 논문 설명의 비정규화 합과 공식 `novelsum.py` 출력은 동일한 수치가 아니다. 여기서는 **공식 코드가 반환하는 정규화된 형태**를 구현한다.

1. density reference는 두 집합의 iter1–10 전체 임베딩이다. 공식 `FaissIndex`와 같이 정확히 같은 embedding row는 reference에서만 하나로 합친다. 근사 최근접 검색은 사용하지 않는다.
2. 자기 자신의 reference index를 제외한 10개 최근접 벡터의 **squared L2 distance 평균**을 구한다. `rho_i = (mean_squared_L2 + 1e-9)^(-0.5)`.
3. 동일 집합·iteration 내부의 cosine distance를 행별로 오름차순 정렬한다. 동일 크기 비교에서는 해당 표본 내부의 거리를 사용한다. 공식 기본값대로 자기 자신과의 0 거리도 포함한다. rank r의 가중치는 `1/r`이며 행별 가중 평균을 구한다.
4. 각 행에 그 질문의 `rho_i`를 곱한 뒤 전체 행 평균을 반환한다. density는 이웃 열이 아니라 **query 행**에 곱해진다.
5. density가 없는 변형(`rho=1`)도 보조 지표로 저장한다. 이는 별도 일곱 번째 방법이 아니라 NovelSum의 density ablation이다.

모든 iteration에 같은 reference를 사용하므로 밀도 기준이 매번 바뀌지 않는다. 다만 이 reference는 self-play 전체 분포이며 이상적인 수학 문제 분포가 아니다. 특정 문제 영역이 과도하게 모이면 density 보정의 해석이 달라질 수 있다. 나중에 baseline을 추가해서 비교하려면 동일한 cluster/reference 정의로 함께 재계산해야 한다. 현재 점수를 서로 다른 reference로 계산한 다른 실험 점수와 직접 비교하지 않는다.

## 출력

`results/<analysis>/`:

| 파일 | 내용 |
|---|---|
| `data/questions.jsonl` | 총 97,345개 레코드, cohort·iteration·원본 생성 행 또는 Solver 입력 추적 정보 |
| `data/manifest.json` | 원본 생성 JSON 40개·parquet 10개·rollout 150개의 SHA256, 추출 조건, 20개 집합의 수 |
| `embeddings/embeddings.npy` | 발생 횟수를 유지한 97,345 × 2,560 임베딩 |
| `embeddings/manifest.json` | 모델 SHA, pooling·길이·dtype·질문 hash·임베딩 hash·package versions |
| `metrics/summary.csv` | 전체 질문 기준 20행: cohort·iteration별 여섯 지표, 언어·중복 정보, k/tau 민감도 |
| `metrics/cohort_counts.csv` | 집합별 원본 개수, 형식 실패 수·비율, 실제 분석 개수 |
| `metrics/matched_summary.csv` | 동일 크기 비교 20행: 1,920개 × 5회 측정의 평균·표준편차 |
| `metrics/matched_repeats.csv`, `matched_indices.npz` | 반복별 점수 100행, 추출된 원본 레코드 index |
| `metrics/results.json` | 전체 점수·동일 크기 요약·공통 군집 분포·계산 설정 |
| `metrics/diversity_full.png`, `.pdf` | 전체 질문 기준 두 집합의 iter1–10 추이 |
| `metrics/diversity_matched.png`, `.pdf` | 동일 크기 비교 추이와 표본 간 표준편차 |
| `metrics/nearest_neighbors.jsonl` | 모든 질문과 동일 집합·iteration 내 가장 가까운 질문·cosine |
| `metrics/cluster_examples.json` | 집합·iteration·공통 군집별 질문 예시와 입력 수 |
| `metrics/clusters_*.npz` | 공통 군집 중심과 97,345개 assignment |
| `metrics/novelsum_density.npz` | 질문별 density와 reference 최근접 squared L2 평균 |
| `metrics/manifest.json` | 입력 manifest·실행 코드 hash, 설정과 package versions. 이 파일이 최종 완료 표시 |
| `jobs.txt`, `embed-*.log`, `metrics-*.log` | 작업 ID와 로그 |

다양성과 validity는 다른 속성이다. 잘못된 문제도 임베딩 공간에서는 새로울 수 있다. 또 일반 문장 임베딩의 거리가 수학적 동등성·풀이 구조를 보장하지 않는다. 점수 해석 시 `nearest_neighbors.jsonl`과 군집 예시를 같이 검토한다.

## 검증

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /home/nas_main/youngwoo/.miniconda3/envs/r-self/bin/python \
  -m pytest -q test_diversity.py -p no:cacheprovider
```

분석 코드만 CPU에서 검사한다. baseline의 테스트·launcher·GPU cleanup은 호출하지 않는다. `r-self`에서 17개 테스트가 통과했다. 지정한 인증 파일의 우선 사용·토큰 원문 미기록, 후보 형식 실패 제외·중복 보존, Solver 미사용 질문 제외, 원본 불일치 거부, Vendi dual 계산 일치, 동일 크기 표본의 재현성과 집합 구분, 작은 합성 embedding의 여섯 지표·CSV/JSON/그림 출력을 검사한다. 실제 run의 20개 집합 추출도 완료했다. Qwen3-Embedding-4B의 실제 GPU 추론 및 전체 metric job은 별도 실행 전까지 미검증이다.

## 근거와 구현 대조

- [Qwen3-Embedding-4B 공식 모델 카드](https://huggingface.co/Qwen/Qwen3-Embedding-4B): last-token pooling, 정규화, 모델 사용법.
- [Vendi Score 공식 구현](https://github.com/vertaix/Vendi-Score), [논문](https://arxiv.org/abs/2210.02410): PSD kernel의 고유값 entropy.
- [DCScore](https://github.com/BlueWhaleLab/DCScore/blob/main/dcscore_function.py), [논문](https://arxiv.org/abs/2502.08512): softmax trace. 확인한 source blob SHA `b550ef2d43b654c4c065d4cb8e7697209f46fb24`.
- [NovelSum novelsum.py](https://github.com/UmeanNever/NovelSum/blob/main/novelsum.py), [utils.py](https://github.com/UmeanNever/NovelSum/blob/main/utils.py), [논문](https://arxiv.org/abs/2502.17184): 평균 거리·KNN·partition entropy 비교와 NovelSum. 확인한 source blob SHA는 각각 `d605ce8e3096243dc57ed7727cf4fe22efce828a`, `77408a1a3f90932b8d3a986b6b5269191d39c393`.
- [MathNet](https://arxiv.org/html/2604.18584v2): 문장 유사성과 수학적 동등성·풀이 아이디어 유사성의 구분.

외부 구현 전체를 실행하거나 설치하지 않고 필요한 수식을 구현했다. 임베더는 모든 방법에 Qwen3-Embedding-4B를 사용하므로 각 원 논문의 수치를 재현하는 실험은 아니다.
