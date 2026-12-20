# Inki 서버: R-Quest full 실행

`r-self` Conda 환경과 B200 4장으로 R-Quest self-play를 10 iteration 실행한다.
R-Zero와 같은 제출 방식이며, 기존 baseline의 학습 설정·reward·prompt는 그대로 쓴다.

## 제출

```bash
cd /home/nas_main/youngwoo/home/inki/r-palette/R-Quest/inki-server
sbatch run.sh
```

worker가 환경·GPU를 검사하고, 빠진 모델과 replay 데이터를 준비한 뒤 full 학습을 시작한다.
학습 중 모델 로딩은 offline, WandB는 R-Zero와 같은
[seoharuss-kaist/R-palette](https://forge.coreweave.com/wandb/seoharuss-kaist/R-palette)에 online으로 기록한다.
benchmark 평가는 별도 job으로 실행한다.

## 벤치마크 평가 (2026-11-20)

완료된 `rquest4b_full_20261117T121730_284010`의 **Base + Solver iter1~10**을
`benchmarks/data`의 12종으로 평가한다. 사용자 지정 temperature **0.7**, 최대 16,384 tokens,
mean@16/mean@64, 기존 prompt·채점 방식을 적용한다. Base는 `Qwen/Qwen3-4B-Base`이며,
R-Quest의 실제 초기 Solver인 validity-RL 모델과 구분한다.

```bash
cd /home/nas_main/youngwoo/home/inki/r-palette/R-Quest/inki-server
bash eval.sh --dry-run all
bash eval.sh all                       # 평가 코드를 먼저 보존한 뒤 array 제출
# 직접 제출도 가능하다.
sbatch eval.sh                         # base + iter1~10
sbatch --array=10 eval.sh              # iter10만, 중단된 응답도 재사용
```

한 모델당 별도 array task이며 동시에 하나만 실행한다(`0-10%1`). task마다 B200 4장,
32 CPU, 512 GiB, `extra`, 6시간 제한이다. `r-self`와 R-Zero의 공용 모델 cache를 사용한다.
`extra` 작업이 선점되면 해당 index만 다시 제출한다. 이미 검증된 결과는 건너뛴다.

`runs/<run>/eval/source/`에 학습 당시 코드와 benchmark를 복사하고 temperature 한 줄만
0.7로 고정한다. 현재 `R-Quest/benchmarks`와 데이터 일치를 검사하고 SHA-256을
`eval/provenance.json`에 기록한다. 원래 학습 snapshot과 공통 평가 코드는 수정하지 않는다.

| `eval/` 아래 위치 | 내용 |
|---|---|
| `base/`, `iter1/` ~ `iter10/` | 각 모델의 `responses/`, `grades/`, `summary.json`, `validation.json`, `runtime/` |
| `benchmark_results.md` | 평가가 끝날 때마다 자동 갱신하는 한국어 결과 표 |
| `status.json` | 완료·미완료 모델 목록, 전체 완료 여부 |
| `source/`, `driver.sh`, `eval_artifacts.py`, `provenance.json` | 고정된 코드·데이터·sampling 설정 |
| `job-ids.txt` | `bash eval.sh`로 제출한 array ID |

모델마다 3,458문항·64,592응답을 생성한다. 응답과 채점 파일 전체에서 질문·정답·sample index의
누락/중복, token 상한, 두 파일의 일치, 집계 점수와 sampling 기록을 검증한 결과만 표에 넣는다.
11개 결과가 모두 검증되면 보고서가 전체 완료와 최고 iteration, Base 대비 차이를 표시한다.
완료 전에는 미완료 목록을 표시하며 점수를 추정하지 않는다. 수동 갱신은 다음과 같다.

```bash
source /home/nas_main/youngwoo/.miniconda3/etc/profile.d/conda.sh
conda activate r-self
python eval_artifacts.py report runs/rquest4b_full_20261117T121730_284010
```

보고서의 전체 평균은 12개 benchmark 정답률의 단순 평균이며, mean@k는 pass@k가 아니다.
로그는 `slurm_log/eval-<jobid>.log`, 응답 생성 로그는 각 결과의 `responses/logs/`에 남긴다.

## 학습 제출 옵션

실행 이름을 지정하고 **제출 시점**의 코드를 보존하려면 다음 명령을 쓴다.

```bash
bash run.sh full rquest4b_full_01
bash run.sh --resume full rquest4b_full_01
```

`bash run.sh`도 기본값은 full 제출이다. 로그인 노드에서 학습하지 않는다.
직접 `sbatch`는 worker 시작 시 소스를 복사하고, wrapper는 제출 전에 복사한다.
Git 추적 파일의 현재 내용을 복사하므로 미커밋 수정도 포함한다. 추적되지 않은 baseline
파일과 `inki-server`는 제외하며, driver·setup은 별도로 보존한다. commit과 파일별 SHA-256을 남긴다.

같은 실행 이름은 `--resume` 없이 재사용할 수 없다. resume은 기존 코드·driver·setup 사본과
checkpoint를 사용한다. 완료된 HF export가 있는 stage를 건너뛰고, 미완료 stage는 처음부터
재실행한다. optimizer 상태를 복원하지 않는다. 같은 run의 중복 worker는 lock으로 중단한다.

## 실험 흐름

첫 Challenger는 `Qwen/Qwen3-4B-Base`, 첫 Solver는
`jinyuan222/R-Quest-Qwen3-4B-Validity-RL`에서 시작한다. 이후 각 모델은 자신의 이전
iteration bf16 HF export에서 이어 간다. novelty judge는 항상 고정된 base 모델이다.

1. **Challenger 5 step**: 질문 형식을 검사하고 현재 Solver의 유효성 투표 9회를 받는다.
   INVALID가 5표 이상이면 기각한다. 통과 질문은 새 수학 답 10개의 다수 비율과
   base 모델의 novelty 판정(K=8 참조)을 이용해 reward를 계산한다.
2. **질문 10,000개 생성·필터**: 새 Challenger의 질문에 현재 Solver가 유효성 투표와
   수학 답 sampling을 수행한다. CoSineVerifier로 답을 군집화하고 다수 비율
   [0.25, 0.75]의 질문과 majority-vote pseudo-label을 남긴다.
3. **Terra replay 혼합**: 고정 revision의 train 데이터에서 혼합 데이터의 약 10%를
   뽑는다. seed는 iteration 번호다. self-play에는 수학 prompt, replay에는 validity prompt를 쓴다.
4. **Solver 15 step**: self-play는 정답 여부 0/1, replay는 validity reward 표로 학습한다.
   혼합 데이터가 128행 미만이면 batch를 줄이지 않고 실패로 중단한다.
5. **HF export·지표 병합**: 다음 iteration으로 넘기고 stage별 WandB 지표를 병합한다.

상세 reward와 공식 코드 대비 차이는 [baseline README](../README.md), 실측과 결정은
[최종 감사 보고서](../../audit/REPORT_FINAL.md)의 7.2절을 따른다.

| 항목 | 설정 |
|---|---|
| GPU / CPU / RAM | B200 4장 / 32 CPU(GPU당 8) / 512 GiB |
| QoS / worker | `own` / 단일 worker, 노드 지정 없음 |
| full 제한 시간 | 30시간, 모델 준비·사전 점검 포함 |
| worker 이미지 | `docker.io/library/python:3.12-bookworm`, gcc/g++ 및 Triton JIT용 |
| 학습 | 10 iteration, 매번 Challenger 5 / Solver 15 step |
| batch / minibatch | 두 stage 모두 128 / 32 |
| rollout.n | Challenger 4 / Solver 5 |
| 질문 수 / replay | iteration당 10,000개 / 혼합 데이터의 약 10% |
| export / 평가 | bf16 / 자동 benchmark 평가 없음 |

Challenger 학습은 GPU 0·1을 쓰고, reward 계산은 GPU 2·3에서 Solver → verifier →
novelty judge를 차례로 올린다. 질문 생성·필터와 Solver 학습은 4장을 쓰며, Solver 학습
중에는 GPU 3에 작은 verifier를 함께 둔다. Slurm이 배정한 job 내부 번호 `0,1,2,3`을 사용한다.

감사 환경의 본 설정 1 iteration 실측은 **2시간 16분**이다. 이를 10회로 단순 환산하면
22시간 40분이며, 이 서버의 전체 실행 시간은 아직 측정하지 않았다. `own` quota가 차 있으면
대기한다. 시간 제한 30시간은 예상 소요 시간과 구분한다.

네 baseline의 smoke/full CPU 요청과 최소 검사는 GPU당 8개(총 32개)로 통일한다.
32 CPU의 full 완주와 48 CPU 대비 속도 차이는 아직 실측하지 않았다. 기존 job과 resume의 driver 사본에는 소급 적용되지 않는다.

## 환경과 사전 준비

Conda hook: `/home/nas_main/youngwoo/.miniconda3/etc/profile.d/conda.sh`, 환경: `r-self`.
`setup.sh`는 패키지를 설치하거나 editable 경로를 바꾸지 않는다. 기존
`R-Zero/inki-server/verl`의 commit `accb1a07` + 공통 patch와
`R-Zero/inki-server/cache/huggingface`를 재사용한다.

- `Qwen/Qwen3-4B-Base` — Challenger 초기값, 고정 novelty judge
- `jinyuan222/R-Quest-Qwen3-4B-Validity-RL` — 초기 Solver
- `Nanbeige/CoSineVerifier-Tool-4B` — 답 비교
- `jinyuan222/R-Quest-Validity-RL`의 `train.jsonl` — revision
  `c3b930792b51d60a208a6db7d4e60051ae5b24aa`, 1,943행

공개 파일만 사용하고 HF 토큰을 보내지 않는다. config·tokenizer·weight shard를 확인하고,
replay의 split·target 일관성을 모든 행에서 검사한다. 학습 직전 offline 검사에서 실제
baseline의 replay loader도 확인한다. 모델 revision은 작업 로그에 남긴다.

```bash
bash setup.sh --check-packages  # 패키지·verl commit·patch, 다운로드 없음
bash setup.sh --prepare-models  # 누락된 모델·replay만 준비, 패키지 변경 없음
bash setup.sh --check           # 모델·replay까지 offline 검증
bash run.sh --dry-run full      # 파일 생성·다운로드·제출 없이 명령 확인
```

미리 `--prepare-models`를 실행하면 worker가 다운로드 동안 GPU를 잡는 시간을 줄일 수 있다.
worker는 패키지 의존성, GPU 4장·B200, compiler, 4-rank NCCL, FlashAttention
forward/backward, vLLM 바이너리·Triton JIT와 verifier 도구를 검사한다. 실패하면 학습을 시작하지 않는다.

WandB 인증 파일은 `/home/nas_main/youngwoo/home/inki/cache/wandb/netrc`다.
API key는 환경변수로만 전달하고 소스 사본·설정 파일·로그에 기록하지 않는다.
실행 중 공유 `r-self`·verl과 해당 run 사본을 수정하지 않는다.

## Smoke와 결과 위치

smoke는 별도 job으로 1 iteration, Challenger 1 step/32 prompts, 질문 400개,
Solver 1 step/8 prompts를 실행한다. 시간 제한은 1시간이다.

```bash
bash run.sh smoke rquest4b_smoke_01
# 직접 제출 시 smoke 시간 제한도 지정한다.
sbatch --time=01:00:00 --job-name=rquest-4b-smoke run.sh smoke
```

```bash
sjob -l JOB_ID
tail -f slurm_log/slurm-JOB_ID.log    # 직접 sbatch 제출
# wrapper 제출: runs/<실행 이름>/slurm-JOB_ID.log
```

직접 제출 로그 첫 부분의 `RUN=...`이 실행 폴더다.

| 위치 (`runs/<실행 이름>/` 아래) | 내용 |
|---|---|
| `source/`, `driver.sh`, `setup.sh`, `mode`, `source-commit.txt`, `source-sha256.txt` | 실행 코드·설정·출처 |
| `outputs/rquest_iter<N>_full/logs/` | trainer·filter·replay 로그, `timing.jsonl` |
| `outputs/rquest_iter<N>_full/parquet/` | Solver 혼합 학습 데이터 |
| `checkpoints/rquest_iter<N>_challenger_full/global_step_5/actor/huggingface/` | Challenger export |
| `checkpoints/rquest_iter<N>_solver_full/global_step_15/actor/huggingface/` | Solver export |
| `runtime/` | Conda 연결 파일, Ray/vLLM/JIT cache·임시 파일 |

마지막 Solver는 위 경로의 `<N>`이 `10`인 checkpoint다. smoke 경로는 `full` 대신 `smoke`,
두 stage의 export step은 모두 `1`이다. full은 NAS 여유 공간 280 GiB, smoke는 96 GiB 이상을
요구한다. full export 약 155 GB와 stage 저장·export 중 약 53 GB에 모델·로그 공간을 더한다.
검사는 파일시스템 free space 기준이며 개인 quota를 확인하지 않는다.

긴 Unix socket 경로는 NAS runtime 디렉터리를 가리키는 `/tmp/rq.<임의 문자열>/r` symlink로
줄인다. `/tmp`에는 링크만 두고 실제 파일은 실행 폴더에 남는다. 원본 cleanup이 GPU 프로세스를 종료하므로 launcher를
로그인 노드에서 직접 실행하지 않는다.

## 작성 시 검증 (2026-11-14)

- `r-self` Python 3.12·핵심 패키지 11개, 기존 verl commit·patch·editable 경로 및 `pip check` 통과.
- shell·내장 Python 문법, full·smoke dry-run, Slurm `--test-only` 통과(실제 제출 없음).
- 가짜 scheduler·GPU 명령으로 full·smoke·직접 제출 경로·resume·중복 lock·실패 중단 확인.
  실제 Git 소스 사본 66개도 원본과 byte 단위 일치.
- 가짜 Hub로 모델 cache 누락·빈 shard 복구, replay revision·행 수·split·target 검사 확인.
- 기존 CPU 테스트 **104개 통과, 4개 skip**(공식 checkout 없음).
  venv activation을 가정한 평가 테스트에는 worker와 같은 Conda 연결 파일을 적용했다.
  처음 사용한 테스트 실행 보조 스크립트의 multiprocessing 진입점을 고친 뒤 전체를 다시 검증했다.
- 실제 cache의 기본 모델이 미준비 상태여서 `setup.sh --check`는 준비 필요 메시지로 중단했다.
  모델 다운로드, worker GPU 사전 점검, smoke/full 실행은 아직 하지 않았다.

## 추가 검증 (2026-11-14)

- **시작을 막는 경로 오류 수정:** `/proc/<shell_pid>/fd/9`를 TMPDIR로 쓰면 verifier sandbox의
  `os.chdir`가 `PermissionError`로 실패했다. 일반 symlink로 바꾼 뒤 Python·단위 변환,
  AF_UNIX bind, Ray CPU 작업·종료 통과. sandbox 권한과 baseline 학습 코드는 그대로다.
  측정: `.verify/runtime-path-check.json`. 수정 뒤 제출·resume 모의 검사와 `sbatch --test-only`도 통과.
- requirements **288개** 버전 일치, native/runtime 모듈 8개 import 통과.
  torch CUDA 12.8, FlashAttention CXX11 ABI TRUE.
- 실제 모델 3개의 config·tokenizer·prompt를 offline으로 확인했다. 가중치는 받지 않았으며
  세 모델의 safetensors 합계는 Hub metadata 기준 **23.93 GiB**다.
- 실제 Terra **1,943행**(INVALID 1,141 / VALID 802)의 split·target·ID 검사 통과.
  baseline loader와 혼합 함수로 self-play 116 + replay 12 = 128행 확인.
  측정: `.verify/real-assets-check.json`.
- WandB 읽기 전용 API: HTTP 200, 인증·프로젝트 조회 성공. run 생성·쓰기와 worker 연결은 미검증.
- 남은 검증: 가중치 준비 후 `setup.sh --check`, 실제 worker의 4-GPU smoke.
  smoke에서는 모델 교체·NCCL·JIT·reward·HF export·WandB 기록을 확인한다.
  기본 smoke는 batch가 작으므로 full batch의 메모리 peak까지 보증하지 않는다.
