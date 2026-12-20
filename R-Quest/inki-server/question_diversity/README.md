# R-Quest question diversity

완료된 `rquest4b_full_20261117T121730_284010`의 iteration 1–10을 R-Zero와 같은
Qwen3-Embedding-4B 및 여섯 지표로 분석한다. 기존 학습의 prompt·reward·checkpoint는 변경하지 않는다.

## 실행

```bash
cd /home/nas_main/youngwoo/home/inki/r-palette/R-Quest/inki-server/question_diversity
sbatch run_question_diversity.sh
```

기존 `r-self` 환경과 이미 다운로드한 임베더를 사용한다. 기본 Python은
`/home/nas_main/youngwoo/.miniconda3/envs/r-self/bin/python`이다.
`model.lock.json`은 R-Zero 분석에서 사용한 **동일한 NAS 모델 snapshot**을 가리킨다.
이 파일에 인증 토큰은 없고, 임베딩 worker는 offline으로 모델을 읽는다.
환경과 모델이 준비된 현재 서버에서는 `bash setup.sh`를 다시 실행할 필요가 없다.
새 환경에서만 로그인 노드에서 `bash setup.sh`를 실행한다. HF 인증은
`/home/nas_main/youngwoo/home/inki/.hf-inki/token`을 명시적으로 사용한다.

다른 run이나 출력 경로는 인자로 지정할 수 있다. 기존 결과가 있는 출력 경로는 거부한다.

```bash
sbatch run_question_diversity.sh /absolute/training_run /absolute/new_analysis_dir
# 로그인 노드에서 두 작업을 제출하는 helper도 지원한다.
bash run_question_diversity.sh
```

1. 새 `results/<UTC timestamp>_<pid>/source/`에 분석 코드를 복사한다.
2. 실제 질문과 Solver 입력을 추출하고, 원본 파일 SHA256 및 출처를 기록한다.
3. GPU 1장·CPU 8·RAM 48G에서 질문을 임베딩한다.
4. 성공하면 `afterok` dependency를 가진 CPU 16·RAM 32G 작업을 제출하고 GPU를 반환한다.
5. CPU 작업에서 모든 집합의 full/matched 지표와 PNG/PDF를 만든다.

두 단계는 각각 30분 상한, `own` QoS, `python:3.12-bookworm` image를 사용한다.
R-Zero 실측을 참고한 여유 상한이며 R-Quest 전체 실행 시간은 아직 측정하지 않았다.
부모 작업의 분산학습 환경이 전파되지 않도록 자식 제출은 `--export=NONE`을 사용한다.
패키지 설치·모델 다운로드는 worker에서 실행하지 않는다. 전체 추론·지표 계산은 sbatch 전용이다.
외부 모델 호출, 새 질문 생성, baseline 학습은 수행하지 않는다.

## 분석 대상: 세 집합 × 10 iteration

| cohort | 포함하는 질문 | 용도 |
|---|---|---|
| `challenger_final` | 마지막 Challenger checkpoint가 생성한 후보 중 형식 통과 전부 | 출제 분포; validity gate·난이도 필터 **이전** |
| `solver_train` | 15 step × 128개의 실제 Solver 입력 전부 | self-play + Terra validity replay를 합친 학습 분포 |
| `solver_selfplay` | `solver_train`에서 `extra_info.source=self_play`인 실제 입력만 | 외부 replay의 영향을 분리한 self-play 학습 분포 |

`solver_selfplay`는 `solver_train`의 부분집합이며 추가 학습량이 아니다.
따라서 `questions.jsonl` 전체 행 수를 실제 학습 질문 수로 합산하면 안 된다.
부분집합 행에는 `parent_exposure_id`가 있어 원래 입력으로 연결된다.
replay 비율은 10%라고 가정하지 않고 실제 학습 입력에서 측정하여 보고한다.

- 원본은 `outputs/rquest_iterN_full/` 아래의 생성 JSON 4개, 학습 parquet,
  `logs/rollouts_solver/{1..15}.jsonl`이다.
- parquet 전체를 학습했다고 간주하지 않는다. 로그의 전체 prompt·정답을 parquet에 대조하여
  **실제로 사용된 질문**만 복원한다. 입력당 응답 5개는 입력 1회이며 실제 재노출은 유지한다.
- replay는 `extra_info.source=terra`와 rollout의 `terra=1.0`을 함께 검증한다.
  `data_source`는 두 출처 모두 같은 값이므로 출처 판별에 사용하지 않는다.
- replay user message에는 validity instruction이 붙어 있다. 임베딩에는
  **`extra_info.question`의 원래 질문만** 넣고, instruction과 답·풀이를 제외한다.
- self-play 입력은 해당 iteration의 최종 생성 후보 안에 실제로 존재해야 한다.
  외부 replay에는 이 조건을 적용하지 않는다.
- 생성 JSON의 `score=-1`은 raw 생성 응답 전체이므로 제외하고 형식 실패율을 별도 보고한다.
  `score=0`은 형식 통과이지 수학적 validity 판정이 아니다.
- Challenger **학습 도중**의 rollout과 Solver가 사용하지 않은 parquet 행은 분석 집합에 넣지 않는다.

## 고정한 임베딩과 여섯 지표

Qwen3-Embedding-4B revision `5cf2132abc99cad020ac570b19d031efec650f2b`, 2560차원,
bare question, last-token pooling, L2 정규화, bf16 inference, SDPA, batch 16을 사용한다.
8192 tokens를 넘는 질문은 자르지 않고 실패한다. 중복 문자열은 한 번만 임베딩한 뒤
원래 발생 빈도로 펼쳐서 측정한다.

| 지표 | 정의·기본 설정 |
|---|---|
| Mean pairwise cosine distance | 자기 자신을 제외한 모든 질문 쌍의 평균 cosine distance |
| Nearest-neighbor cosine distance | 각 질문에서 가장 가까운 다른 질문까지의 거리 평균 |
| Common cluster entropy | 공통 MiniBatchKMeans의 군집 비율 entropy, 자연로그; k=50, 보조 k=25/100 |
| Vendi Score | raw cosine Gram kernel 고유값 분포의 exp(entropy), exact 계산 |
| DCScore | cosine similarity 행렬의 row-softmax 대각합; tau=1, 보조 0.1/0.05 |
| NovelSum | 고정 reference의 density × rank-weighted cosine distance 평균, 공식 코드의 정규화 형태 |

여섯 지표의 `metrics.py`, 임베딩 `embedding.py`, 집계 `reporting.py`는 R-Zero와 byte-identical이다.
수식·density 처리·정규화의 상세 설명과 원 논문 링크는
[R-Zero 분석 README](../../../R-Zero/inki-server/question_diversity/README.md)를 참고한다.

공통 군집은 선택한 모든 cohort·iteration에 같은 총 fitting weight를 부여한다.
기본 세 집합에는 서로 겹치는 Solver 전체/부분집합이 있으므로 self-play 질문이 두 집합에
기여한다는 점을 reference 정의에 포함한다. NovelSum reference는 전체 질문의 고유 embedding이며,
겹치는 행은 reference에서 한 번만 센다. density는 자기 자신을 제외한 10-NN의 squared L2
평균으로부터 `(mean + 1e-9)^(-0.5)`로 계산하고, rank weight는 `1/r`이다.

- **full:** 각 cohort·iteration의 포함 질문 전부로 측정한다.
- **matched:** 30개 집합 중 최소 크기에 맞춰 비복원 추출 5회, seed=20261122.
  중복 질문도 실제 노출 빈도를 유지한다. 오차 막대는 subsampling SD이며 독립 학습 run의 CI가 아니다.
- 한자 포함 비율·정확한 문자열 중복·NN similarity 임계값 비율도 보조 지표로 저장한다.

이번 작업은 **R-Quest 내부의 iteration 추이 분석**이다. 기존 R-Zero 결과와는 임베더와 수식이
같지만 cluster centers 및 NovelSum density reference를 별도로 fit한다.
따라서 특히 entropy·NovelSum의 절대값을 기존 R-Zero와 직접 대조하면 안 된다.
baseline 간 직접 비교에는 두 baseline을 합친 공통 reference와 동일 sample size로 재계산해야 한다.
언어 구성 차이도 함께 통제해야 한다. 질문 다양성 점수는 validity나 풀이 구조의 정확한 동등성을
보장하지 않는다.

## 출력

`results/<analysis>/`에 다음 파일을 저장한다.

| 파일 | 내용 |
|---|---|
| `data/questions.jsonl`, `manifest.json` | 세 집합의 bare question, 출처·입력 추적 정보, 원본 hash·집합별 수 |
| `embeddings/embeddings.npy`, `manifest.json` | 발생 빈도를 유지한 임베딩과 모델/입력/출력 hash |
| `metrics/summary.csv` | full 여섯 지표, 기본 30행 |
| `metrics/cohort_counts.csv` | 형식 실패 수, 실제 Solver self-play/replay 노출 수·비율 |
| `metrics/matched_summary.csv` | 같은 크기 비교의 평균·SD, 기본 30행 |
| `metrics/matched_repeats.csv`, `matched_indices.npz` | 5회 반복의 점수·원본 index, 기본 150개 표본 집합 |
| `metrics/diversity_full.png/pdf`, `diversity_matched.png/pdf` | 세 cohort의 iteration 1–10 추이 |
| `metrics/nearest_neighbors.jsonl`, `cluster_examples.json` | 가장 유사한 질문 쌍과 군집별 원문 예시 |
| `metrics/results.json`, `clusters_*.npz`, `novelsum_density.npz` | 상세 지표, 공통 군집, density |
| `metrics/manifest.json` | 지표 계산 최종 완료 표시, 설정·코드 hash·패키지 버전 |
| `source/`, `model.lock.json`, `python.path`, `jobs.txt`, `*.log` | 실행 snapshot·환경·작업 이력 |

sbatch 진입 로그는 이 폴더의 `question-diversity-<job_id>.log`이며 결과 경로와 후속 작업 ID를 출력한다.
작업 재제출은 새 결과 디렉터리를 사용한다.

## CPU 검증

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /home/nas_main/youngwoo/.miniconda3/envs/r-self/bin/python \
  -m pytest -q test_diversity.py -p no:cacheprovider

# 실제 run의 질문 추출만 확인; GPU 추론과 전체 지표 계산을 수행하지 않는다.
/home/nas_main/youngwoo/.miniconda3/envs/r-self/bin/python \
  analyze.py extract --out /tmp/rquest_question_exposures_check
```

수식 불변량·여섯 지표의 작은 합성 데이터 통합 검사·job 진입 경로·replay 구분과 bare-question 추출·
원본 불일치 거부·실제 중복 보존·공통 코드 일치를 검사한다. baseline launcher와 GPU cleanup은 호출하지 않는다.

2026-11-23 검증: `r-self`에서 **21 tests passed**, shell 구문 검사 통과.
실제 run의 원본 200개 파일에서 30개 집합을 추출하고 prompt/label·replay 표식·후보 소속을 대조했다.

| 집합 | iter1–10 전체 | iteration별 |
|---|---:|---:|
| `challenger_final` | 98,563개 | 8,986–10,000개 |
| `solver_train` | 19,200회 | 1,920회 |
| `solver_selfplay` | 17,277회 | 1,713–1,736회 |

실제 replay 입력은 1,923회다. 분석 레코드는 겹치는 부분집합을 포함해 135,040행이며,
임베딩을 계산할 고유 문자열은 43,957개다. 기본 matched 크기는 **1,713개 × 5회**이다.
R-Zero 완료 분석의 모델 lock과 완전히 같고 cached weight shard 2개가 존재함을 확인했다.
기록은 `preflight/20261123/verification.json`과 `manifest.json`에 있다.
R-Quest 전체 GPU 임베딩·CPU 지표 작업은 아직 제출하지 않았다.
