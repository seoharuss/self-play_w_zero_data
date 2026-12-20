# Inki 서버: R-Diverse full 실행

`r-self` Conda 환경과 B200 4장으로 Qwen3-4B-Base의 R-Diverse self-play를 실행한다.
R-Zero의 서버 스크립트를 바탕으로 구성했고, 기존 baseline 학습 코드는 변경하지 않는다.

## 제출

```bash
cd /home/nas_main/youngwoo/home/inki/r-palette/R-Diverse/inki-server
sbatch run.sh
```

이 명령은 **10 iteration full 학습**을 제출한다. worker에서 환경·GPU를 검사하고,
빠진 모델을 다운로드한 뒤 오프라인 모델 로딩으로 학습한다. WandB는 R-Zero와 같은
[seoharuss-kaist/R-palette](https://forge.coreweave.com/wandb/seoharuss-kaist/R-palette)에 online으로 기록한다.

실행 이름을 정하고 제출 시점의 소스를 보존하려면 다음 명령을 쓴다.

```bash
bash run.sh full rdiverse4b_full_01
bash run.sh --resume full rdiverse4b_full_01
```

`bash run.sh`도 기본값은 full 제출이며 로그인 노드에서 학습하지 않는다.
`--resume`은 기존 driver·setup·소스 사본으로 완료된 HF export를 건너뛰고
미완료 stage를 처음부터 다시 실행한다. optimizer 상태를 복구하지 않는다.
같은 이름은 `--resume` 없이 재사용할 수 없고, 같은 run의 중복 worker는 lock으로 중단한다.

직접 `sbatch`는 worker 시작 시 baseline 소스를 복사한다. wrapper(`bash run.sh`)는
제출 전에 복사한다. Git 추적 파일의 현재 내용을 복사하므로 미커밋 수정도 포함하며,
추적되지 않은 baseline 파일은 포함하지 않는다. `inki-server`는 제외하고
`run.sh`와 `setup.sh`를 별도로 보존한다. 원본 commit과 파일별 SHA-256도 남긴다.

## 실험 흐름

매 iteration의 입력은 이전 Challenger와 Solver의 bf16 HF export다.
첫 iteration은 둘 다 Qwen3-4B-Base에서 시작한다.

1. **Challenger 5 step**: 현재 Solver 답 10개의 다수 비율로 난이도를 계산한다.
   질문을 Python 코드와 embedding으로 변환하는 SAM으로 반복 penalty를 구하고,
   이전 iteration의 memory bank와 비교한 MAP penalty를 더한다.
2. **질문 8,000개 생성·필터**: 새 Challenger가 생성한 질문에 현재 Solver가 각각
   10번 답한다. 다수 비율 [0.25, 0.75]의 질문과 majority-vote pseudo-label을 남긴다.
3. **memory bank 저장**: 필터를 통과하고 solver 코드가 나온 질문의 코드·embedding·label을
   `checkpoints/rdiverse_memory_full/iter<N>.npz`에 저장한다.
4. **Solver 15 step**: 새 질문에 이전 memory의 질문·label을 섞어 학습한다.
   replay 목표는 혼합 데이터의 30%이며 부족하면 있는 만큼 쓰고 경고한다.
5. **HF export와 지표 병합**: 다음 iteration으로 넘긴다. benchmark 평가는 별도 job이다.

iteration 1은 memory가 비어 MAP=0이고 replay가 없다. iteration 2부터 둘 다 적용된다.
전체 hyperparameter와 D1–D6 결정은 [baseline README](../README.md)와
[감사 보고서](../../audit/REPORT_RDIVERSE.md)를 따른다.

| 항목 | 설정 |
|---|---|
| GPU / CPU / RAM | B200 4장 / 32 CPU(GPU당 8) / 512 GiB |
| QoS / worker | `own` / 단일 worker, 노드 지정 없음 |
| full 제한 시간 | 32시간, 모델 준비·점검 포함 |
| worker 이미지 | `docker.io/library/python:3.12-bookworm`, gcc/g++ 및 runtime JIT용 |
| full 학습 | 10 iteration, Challenger 5 / Solver 15 step |
| batch / minibatch | 두 stage 모두 128 / 32 |
| 질문 수 / 답 sampling | iteration당 8,000개 / 질문당 10개 |
| SAM 모델 메모리 | coder 0.15, 같은 reward GPU의 Solver 0.7 |
| benchmark 평가 | 자동 실행하지 않음 (`RZERO_SKIP_PER_ITER_EVAL=1`) |

GPU 0·1은 Challenger trainer, GPU 2·3은 Solver 답변과 SAM, 이후 verifier에 쓴다.
질문 생성·필터·memory 갱신·Solver 학습은 4장 모두 사용한다. SAM의 coder와 embedder는
차례로 로딩한다. Slurm이 배정한 job 내부 GPU 번호 `0,1,2,3`을 사용한다.

네 baseline의 smoke/full CPU 요청과 최소 검사는 GPU당 8개(총 32개)로 통일한다.
32 CPU full은 아래 run에서 완주했다. 48 CPU 대비 속도 차이는 실측하지 않았다. 기존 job과 resume의 driver 사본에는 소급 적용되지 않는다.

감사 보고서의 full 예상은 iteration당 약 2시간 25분, 10회 약 24시간 10분이다.
32시간은 여유를 포함한 제한이다. `rdiverse4b_full_20261118T000102_277531`은
2026-11-18에 **19시간 3분 44초**, exit code 0으로 완료되었고 Solver export 10개가 존재한다.
`own` quota가 차 있으면 대기하며 `extra`로 자동 전환하지 않는다.

## 환경과 모델

Conda hook: `/home/nas_main/youngwoo/.miniconda3/etc/profile.d/conda.sh`, 환경 이름: `r-self`.
`setup.sh`는 패키지를 설치하지 않고 기존 환경을 검증한다. editable verl의 설치 경로도
바꾸지 않고 `R-Zero/inki-server/verl`의 `accb1a07` + 공통 patch를 재사용한다.
패키지 보수가 필요하면 실행 중인 job이 없을 때 `R-Zero/inki-server/setup.sh`를 사용한다.

모델 cache는 `R-Zero/inki-server/cache/huggingface`를 함께 사용한다.

- `Qwen/Qwen3-4B-Base`
- `Nanbeige/CoSineVerifier-Tool-4B`
- `Qwen/Qwen2.5-Coder-7B-Instruct` — SAM coder
- `jinaai/jina-code-embeddings-1.5b` — SAM embedder

공개 모델이며 HF 토큰을 사용하지 않는다. config·tokenizer·weight shard를 확인하고,
모델 revision을 로그에 남긴다. coder chat template와 embedding 차원(1536)도 검사한다.
첫 실행 전에 모델을 미리 준비하면 worker가 다운로드 동안 GPU를 잡는 시간을 줄일 수 있다.

```bash
bash setup.sh --check-packages   # r-self 패키지·verl commit·patch, 모델 다운로드 없음
bash setup.sh --prepare-models   # cache 재사용, 누락된 모델 다운로드
bash setup.sh --check            # 모델 cache까지 오프라인 검증
bash run.sh --dry-run full       # 파일 생성·다운로드·제출 없이 명령 확인
```

WandB 인증은 R-Zero와 동일하게 `/home/nas_main/youngwoo/home/inki/cache/wandb/netrc`에서
읽는다. key를 소스 사본·설정 파일·로그에 기록하지 않는다. 모델의 `HF_HUB_OFFLINE=1`과
WandB online은 별개다. run별 WandB/JIT/Ray/vLLM 임시 파일은 R-Diverse 실행 폴더에 둔다.
긴 Unix socket 경로는 runtime 디렉터리를 가리키는 `/tmp/rd.<고유값>/r` 심볼릭 링크로 줄인다.
`/proc/<pid>/fd` 방식의 verifier sandbox `PermissionError`를 피하며 실제 파일은 실행 폴더에 남는다.

worker는 학습 전 GPU 4장·B200, 도구·패키지, 4-rank NCCL, FlashAttention forward/backward,
vLLM 바이너리·Triton JIT, verifier 도구와 저장 공간을 확인한다. 점검 실패 시 학습을 중단한다.
full은 NAS free space 280 GiB, smoke는 128 GiB 이상을 요구한다.
full export 약 155 GB + 저장·export 중 약 53 GB + 모델 약 34 GB와 로그가 필요하다.
공간 검사는 파일시스템 여유 기준이며 개인 quota를 확인하지 않는다.

## Smoke와 로그

R-Diverse의 memory penalty와 replay까지 확인하도록 smoke는 **2 iteration**이다.
각 iteration은 Challenger 2 step/32 prompts, 질문 400개, Solver 1 step/8 prompts로 실행한다.
full과 별도 job이며 제한 시간은 90분이다.

```bash
bash run.sh smoke rdiverse4b_smoke_01
# 직접 제출하는 경우 시간 제한도 지정한다.
sbatch --time=01:30:00 --job-name=rdiverse-4b-smoke run.sh smoke
```

```bash
sjob -l JOB_ID
tail -f slurm_log/slurm-JOB_ID.log    # 직접 sbatch 제출
# wrapper 제출은 runs/<실행 이름>/slurm-JOB_ID.log
```

직접 제출 로그 첫 부분의 `RUN=...`이 실행 폴더다. 주요 파일은 아래와 같다.

| 위치 (`runs/<실행 이름>/` 아래) | 내용 |
|---|---|
| `source/`, `driver.sh`, `setup.sh`, `mode`, `source-commit.txt`, `source-sha256.txt` | 실행 코드·설정·출처 |
| `outputs/rdiverse_iter<N>_full/logs/` | 학습·filter·SAM·memory·replay 로그, `timing.jsonl` |
| `outputs/rdiverse_iter<N>_full/logs/rollouts_challenger/` | rollout별 reward, `r_rep`, `p_map` |
| `checkpoints/rdiverse_iter<N>_challenger_full/global_step_5/actor/huggingface/` | Challenger export |
| `checkpoints/rdiverse_iter<N>_solver_full/global_step_15/actor/huggingface/` | Solver export |
| `checkpoints/rdiverse_memory_full/iter<N>.npz` | 누적 memory의 iteration별 파일 |
| `runtime/` | 실행별 임시 파일, cache, Conda 연결 파일 |

smoke는 경로의 `full` 대신 `smoke`, export step은 Challenger 2·Solver 1이다.
**resume에는 이전 iteration의 memory 파일 전부가 필요하다.** export만 옮기면 재개할 수 없다.
원본 cleanup이 GPU 프로세스를 종료하므로 launcher를 로그인 노드에서 직접 실행하지 않는다.
실행 중 `r-self`, 공유 verl 및 해당 run 사본은 수정하지 않는다.

## 벤치마크 평가

기본 대상은 `rdiverse4b_full_20261118T000102_277531`의 **Base + Solver Iter 1~10**이다.
사용자 결정(2026-11-20)에 따라 temperature는 **0.7**로, 기존 R-Zero 평가와 맞춘다.
학습 사본을 `eval/source/`로 복사한 뒤 그 사본의 temperature만 바꾼다.
현재 `R-Diverse/benchmarks/data`와 데이터가 같은지 확인하며, 원래 학습 사본은 보존한다.

```bash
cd /home/nas_main/youngwoo/home/inki/r-palette/R-Diverse/inki-server
bash eval.sh --dry-run all
bash eval.sh all                  # 제출 시 소스·driver·검증/보고서 코드를 고정
bash eval.sh 10                   # Iter 10만 제출 / 중단된 생성 결과에서 재개
# 직접 제출도 지원한다. array 0은 Base다.
sbatch --array=0-10%1 eval.sh
```

한 모델당 독립 Slurm 작업이며 `%1`로 한 번에 GPU 4장만 사용한다.
`r-self`, GPU당 8 CPU(총 32), 512 GiB, `extra`, 작업당 6시간이다.
`extra`는 선점될 수 있다. 재제출하면 저장된 응답을 재사용하고 검증 완료 모델은 건너뛴다.
다른 sampling 설정에는 새 평가 디렉터리가 필요하다.

12개 benchmark, 모델당 3,458문항·64,592응답(11개 모델 총 710,512응답)이다.
mean@16/64, 16,384 token 상한, prompt와 채점 방식은 기존 R-Zero와 같다.
학습용 coder·embedder를 포함한 기존 환경을 점검하며 새 패키지를 설치하지 않는다.

| 위치 (`runs/<run>/eval/` 아래) | 내용 |
|---|---|
| `base/`, `iter1/`~`iter10/` | 모델별 `responses/`, `grades/`, `summary.json`, `validation.json`, `runtime/` |
| `benchmark_results.md` | 완료 모델의 벤치마크 점수, 평균, Base 대비 변화, 판정 통계 |
| `status.json` | 검증 완료/미완료 모델 목록 |
| `source/`, `driver.sh`, `eval_artifacts.py`, `provenance.json` | 평가 소스, 설정·데이터 SHA-256, 사용자 결정 |
| `job-ids.txt` | wrapper가 제출한 array job ID |

각 작업은 응답·채점 파일의 누락/중복과 집계 일치를 검사한 뒤 Markdown 보고서를
자동 갱신한다. 11개 모델 완료 시 최종 평균·최고 iteration을 기록한다.
아직 끝나지 않은 모델은 보고서에 미완료로 표시한다.
로그는 `slurm_log/eval-<job ID>.log`, 생성·채점 상세 로그는 모델별 `responses/logs/`다.

평가 wrapper의 CPU 회귀 테스트 6개, Bash 문법, dry-run과 Slurm `--test-only`를 통과했다.

## 작성 시 검증 (2026-11-14)

- `r-self` 핵심 패키지 13개·Python 3.12, 기존 verl commit·patch·editable 경로 확인.
- `python -m pip check` 통과. shell/내장 Python 문법, full·smoke dry-run, Slurm `--test-only` 통과.
- 가짜 sbatch·GPU 명령으로 제출·직접 worker 실행·resume·소스 보존·중복 lock·실패 중단 확인.
- Git 소스 사본에서 기존 CPU 테스트 81개 통과, coder cache가 필요한 1개 skip.
  `venv/bin/activate`를 가정한 평가 테스트 4개는 Conda에서 실패했고, worker와 같은
  Conda 연결 파일을 적용해 4개 모두 통과했다. 학습 코드나 환경 설치 파일은 바꾸지 않았다.
- 모델 cache가 없어 오프라인 `setup.sh --check`는 준비 필요 메시지로 중단함을 확인.
  모델 가중치 다운로드, GPU smoke/full, job 제출은 아직 하지 않았다.

추가 점검:

- requirements 288개 버전 대조·주요 모듈 30개 import·`pip check` 통과.
  torch CUDA 12.8, FlashAttention CXX11 ABI TRUE. 패키지 추가 설치는 필요하지 않았다.
- WandB API 읽기 전용 조회: 인증 성공(HTTP 200), `seoharuss-kaist/R-palette` 조회 성공.
  이 검사는 run 생성·쓰기 권한이나 worker에서의 연결까지 검증하지 않는다.
- Jina embedder는 `tokenizer.json`·`tokenizer_config.json` 없이 `vocab.json`·`merges.txt`로
  로딩된다. 모든 모델에 앞의 두 파일을 요구하던 setup 검사 오류를 수정했다.
  config·weight 파일 검사 후 실제 오프라인 `AutoTokenizer` 로딩으로 검증한다.
- 모델별 metadata 검사와 회귀검증은 `.verify/model-metadata-check.json`에 기록한다.
  가중치 준비와 worker GPU 점검·2-iteration smoke는 별도로 남아 있다.
