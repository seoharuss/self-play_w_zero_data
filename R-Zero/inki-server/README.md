# Inki 서버: R-Zero full 실행

`r-self` Conda 환경으로 Qwen3-4B-Base의 R-Zero self-play를 10 iteration 실행한다.
원본 baseline 코드는 수정하지 않는다. 이 폴더의 `run.sh`와 `setup.sh`를 사용한다.

## 제출

```bash
cd /home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server
sbatch run.sh
```

이 명령만으로 full 학습을 제출한다. 모델이 없으면 worker가 Hugging Face에서 준비한다.
공개 모델이므로 Hugging Face 로그인이나 토큰은 필요하지 않다.

- `Qwen/Qwen3-4B-Base`
- `Nanbeige/CoSineVerifier-Tool-4B`

가중치는 합계 약 15.7 GiB(2026-11-14 조회)다. 완전한 cache는 재사용하고,
누락된 파일이 있으면 다운로드한 뒤 확인한다. 실제 모델 revision은 작업 로그에 남긴다.
학습 중에는 `HF_HUB_OFFLINE=1`로 전환하여 준비된 cache를 사용한다.

로그와 작업 상태:

```bash
sjob -l JOB_ID
tail -f slurm_log/slurm-JOB_ID.log
```

직접 `sbatch`로 제출하면 작업 시작 시 코드 사본을 만들며, 로그 첫 부분에 `RUN=...`이 나온다.
실행 이름을 정하거나 제출 시점의 코드를 보존하려면 로그인 노드에서 아래 방식을 쓴다.
`bash run.sh`도 기본값은 full 제출이다.

```bash
bash run.sh full rzero4b_full_01
bash run.sh --resume full rzero4b_full_01
```

같은 실행 이름은 `--resume` 없이 재사용할 수 없다. resume은 기존 코드·driver 사본을
유지하고 완료된 HF export를 건너뛴다. 미완료 stage는 처음부터 재실행하며 optimizer
상태를 복구하는 기능은 아니다. 중복 worker는 lock으로 중단한다.

## 자원과 full 설정

| 항목 | 설정 |
|---|---|
| GPU / CPU / RAM | B200 4장 / 32 CPU(GPU당 8) / 512 GiB |
| QoS / 노드 | `own` / 단일 worker, 노드 번호 지정 없음 |
| full 제한 시간 | 30시간(첫 모델 준비와 사전 점검 포함) |
| worker 이미지 | `docker.io/library/python:3.12-bookworm` — gcc/g++, runtime JIT용 |
| 학습 | 10 iteration, 매번 Challenger 5 / Solver 15 step |
| batch / minibatch | 두 stage 모두 128 / 32 |
| 최대 생성 token — Challenger | 8,192 (학습 rollout·질문 생성) |
| 최대 생성 token — Solver | 12,288 (학습 rollout·Challenger reward용 답 생성·band 필터용 답 생성) |
| 질문 생성 / 답 sampling | iteration당 8,000개 질문 / 질문당 답 10개 |
| 평가 / WandB | benchmark 평가는 별도 작업 / WandB online (`seoharuss-kaist/r-zero`) |

2026-11-25 사용자 결정으로 **새 실행**의 응답 길이 상한을 위와 같이 변경했다.
`run.sh`가 `runs/<새 이름>/source/`를 만들 때 해당 설정과 사본의 README를 반영한다.
기존 `runs/`와 `--resume`은 당시 설정을 유지하므로, 새 설정의 실험에는 새 실행 이름을 사용한다.
원본 `R-Zero/`의 공통 코드와 완료된 실험의 checkpoint·평가 결과에는 소급 적용하지 않는다.

위 값은 입력을 제외한 최대 **생성** 길이다. 학습 prompt 상한은 Challenger 2,048 / Solver 4,096으로,
prompt+response는 각각 최대 10,240 / 16,384이며 기존 학습 token budget 범위 안이다.
긴 Challenger 질문은 Solver 학습의 4,096-token prompt 필터에서 제외될 수 있다.
benchmark 응답 상한은 별도로 설정된 16,384를 유지한다.
CPU 검증(2026-11-25): 실제 snapshot 생성, Hydra 최종 응답 길이 8,192/12,288,
세 추론 경로의 상한, 기존·새 실행 resume 보존, 원본 변경 시 적용 실패 처리를 확인했다.
응답 상한 확대 후의 VRAM 사용량과 실행 시간은 아직 GPU에서 검증하지 않았다.
기존 30시간 제한 내 full 완주 여부도 새 설정으로 확인해야 한다.

GPU는 원본의 stage 구성대로 4장을 사용한다. job 전체의 Slurm GPU 목록은 변경하지 않는다.
원본 subprocess가 배정된 0..3 안에서 학습·reward용 GPU를 나눈다.
네 baseline의 smoke/full CPU 요청과 최소 검사는 GPU당 8개(총 32개)로 통일한다.
32 CPU의 full 완주와 48 CPU 대비 속도 차이는 아직 실측하지 않았다. 기존 job과 resume의 driver 사본에는 소급 적용되지 않는다.
`full`은 위 학습 전체를 의미하며, quota의 CPU·RAM을 전부 예약한다는 뜻은 아니다.

2026-11-14 준비 시점에는 `youngwoo`의 own GPU 8/8장이 사용 중이었다.
따라서 own 4장 요청은 quota가 비면 시작한다. 실제 대기 시간은 제출 시점에 달라진다.
`extra`로 제출하면 선점 취소될 수 있으므로 기본값은 보호되는 `own`으로 유지한다.

## WandB

학습 지표는 [seoharuss-kaist/r-zero](https://forge.coreweave.com/wandb/seoharuss-kaist/r-zero)에
실시간으로 기록한다. 인증은 `/home/nas_main/youngwoo/home/inki/cache/wandb/netrc`를
`NETRC`로 지정해 읽고 원본 trainer가 요구하는 `WANDB_API_KEY` 환경변수에 전달한다.
API key를 스크립트·실행 사본·로그에 기록하지 않는다.
worker에서 파일을 읽거나 해당 API의 인증을 찾을 수 없으면 학습 전에 중단한다. API 주소는 인증 파일과 맞는
`https://api.wandb.ai`이며, 브라우저에서 보는 Forge 프로젝트 주소와 구분한다.

Challenger/Solver stage별 run과 iteration 종료 후 통합 run이 같은 프로젝트에 생긴다.
NAS의 `runs/<이름>/outputs/wandb/` 및 학습 로그도 계속 저장한다.
Hugging Face 모델 로딩의 `HF_HUB_OFFLINE=1`은 WandB online 설정과 별개다.
새 작업은 `run.sh`, 기존 실행의 `--resume`은 보존된 `driver.sh` 설정을 쓴다.
`rzero4b_full_20261115T030507_274105/driver.sh`도 프로젝트명을 `r-zero`로 맞췄다.

## 작업 시작 시 자동 점검

1. `r-self` 패키지 버전·의존성, verl commit `accb1a07` 및 원본 patch.
2. GPU 4장과 B200 모델명, gcc/g++ 등 worker 도구.
3. 4-rank NCCL all-reduce, 각 GPU의 작은 FlashAttention forward/backward,
   vLLM 바이너리 로딩 및 Triton JIT. 이 검사는 5분 제한으로 끝나야 한다.
4. verifier의 제한된 Python 실행과 단위 변환 도구.
5. NAS 여유 공간 및 Hugging Face 모델의 config/tokenizer/weight 파일.

점검이 실패하면 학습을 시작하지 않고 작업이 실패로 끝난다. sandbox를 해제하지 않는다.
모델·패키지 준비 실패를 무시하고 학습을 이어가지 않는다.

full은 파일시스템 여유 공간 250 GiB 이상을 요구한다. checkpoint 약 155 GB와
저장·export 중 약 53 GB, 모델·생성 데이터·로그가 필요하므로 약 300 GiB를 권장한다.
이 검사는 NAS 전체 free space 기준이며 개인 저장 quota를 보증하지 않는다.

## 선택적인 사전 준비와 smoke

첫 모델 다운로드 중 GPU를 잡고 있는 시간을 줄이려면 로그인 노드에서 모델만 미리 받는다.
이미 설치된 패키지는 변경하지 않는다. 미리 실행하지 않아도 full job이 자동으로 처리한다.

```bash
bash setup.sh --prepare-models
```

작은 end-to-end 확인을 먼저 하려면 별도 smoke job을 제출한다.
Challenger 학습 → 질문 생성·필터 → Solver 학습 → HF export가 연결되는지 확인하는 용도다.
full job 안에 별도 smoke 실험을 끼워 넣지는 않는다.

```bash
bash run.sh smoke rzero4b_smoke_01
# 직접 제출할 때는 smoke의 시간 제한도 함께 지정한다.
sbatch --time=01:00:00 --job-name=rzero-4b-smoke run.sh smoke
```

smoke는 1 iteration, Challenger 1 step/32 prompts, 질문 400개, Solver 1 step/8 prompts다.
이 서버에서 실제 모델을 이용한 GPU smoke와 full 완주는 아직 실행하지 않았다.
사전 점검은 작은 kernel·도구 검사이므로 전체 모델 학습의 VRAM peak까지 검증하지는 않는다.

## 저장 위치와 설치 점검

### 벤치마크 평가

`eval.sh`는 기본적으로 `rzero4b_full_20261115T030507_274105` 실행의 **base + iteration 1~10 Solver**,
총 11개 모델을 평가한다. Slurm array의 task 0은 base, task 1~10은 각 Solver이며 한 번에 한 task만 실행한다.
각 task가 GPU 4장 / CPU 32개 / RAM 512 GiB / `extra` / 6시간을 따로 받는다.
해당 학습 실행의 `source/` 사본과 `r-self`, 기존 모델 cache를 사용하며 원본 평가 코드는 변경하지 않는다.
2026-11-16 사용자 결정으로 기본 학습 실행 사본의 `source/evaluate/benchmarks.py`만 temperature를
0.7로 변경했다. `inki-server` 밖의 평가 코드와 학습 sampling 설정은 그대로다.

```bash
cd /home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server
sbatch eval.sh                           # base + Solver 1~10, 총 11개 평가
sbatch --array=5 eval.sh                 # iteration 5 Solver만
sbatch --array=0 eval.sh                 # 학습 전 Qwen3-4B-Base만
sbatch --array=1-10%1 eval.sh             # Solver 1~10, 각자 별도 job, 동시 실행 1개
# 다른 학습 실행: sbatch eval.sh all TRAIN_RUN_NAME
bash eval.sh --dry-run                   # 전체 11개 대상 확인, 파일 생성·GPU 실행·제출 없음
bash eval.sh 5                           # 단일 대상 제출의 간편 표기 (base도 가능)
```

`bash eval.sh`도 기본적으로 전체 11개를 `sbatch`로 제출한다. 직접 `sbatch`를 쓸 때는 대상 선택을
`--array`로 한다(기존 `sbatch eval.sh 5` 대신 `sbatch --array=5 eval.sh`). 같은 명령을 다시 제출하면 동일 결과 폴더에서
생성 완료된 응답을 재사용하고 채점은 다시 수행한다. 동일 대상의 동시 실행은 lock으로 막는다.
한 번에 평가할 대상을 골라 제출하며, 위 예시 명령을 모두 실행할 필요는 없다.
array는 동시에 한 개만 실행하지만 task 번호 순서의 실행을 보장하지 않는다. 실패한 task가 있어도
다른 모델의 평가는 계속되며, 실패한 번호만 `--array`로 다시 제출할 수 있다.

- 전체 로그: `slurm_log/eval-<job_id>.log` (array도 각 task의 job ID).
- 결과: `runs/<학습 실행>/eval/iter<N>/` 또는 `eval/base/` 아래 `summary.json`, `responses/`, `grades/`.
- GPU별 생성·verifier·채점 로그: 결과 폴더의 `responses/logs/`.
- 12개 benchmark, temperature 0.7, mean@16/64, 최대 16384 token을 사용하며 기존 채점은 그대로다.
  다른 학습 실행을 지정하면 해당 사본의 설정을 사용하므로 `--dry-run`의 `Evaluation settings`를 확인한다.
- 평가 결과를 WandB에 올리는 코드는 추가하지 않았다. 최종 `summary.json`의 12개 benchmark와
  응답 수가 모두 맞아야 작업이 성공으로 끝난다.

결과는 `eval/base/summary.json`, `eval/iter1/summary.json`, …, `eval/iter10/summary.json`으로 분리된다.
각 파일의 `datasets.<benchmark>.final_pct`를 같은 benchmark끼리 비교하면 iteration별 성능 변화를 볼 수 있다.
6시간은 모델 하나의 최대 실행 시간이며, 평가가 먼저 끝나면 즉시 자원을 반환한다.
기존 감사의 base 모델 약 104분은 temperature 1.0에서의 측정이다.
temperature 0.7에서 base와 학습된 Solver의 평가 시간은 아직 미측정이며, 대기 시간은 별도다.
첫 평가에서는 timeout 여유를 두고, 실제 소요 시간을 확인한 뒤 후속 평가의 제한을 조정한다.

### 실행 파일 및 cache

- `cache/`: 공유 모델 cache, 이 프로젝트의 설치 cache·검증 로그.
- `verl/`: 고정 revision + 원본 patch, editable 설치 소스.
- `runs/<이름>/source/`: 실행할 R-Zero 코드 사본. `inki-server` 자체는 제외한다.
- `runs/<이름>/driver.sh`, `setup.sh`, `mode`, `source-commit.txt`: 실행 설정 사본.
- `runs/<이름>/outputs/`, `checkpoints/`: 생성 데이터·학습 로그·HF export.
- `runs/<이름>/runtime/`: GPU 점검 코드, Conda 연결 파일, Ray/vLLM/JIT 임시 파일.
- 직접 제출 로그는 `slurm_log/slurm-<job_id>.log`, 이름을 정한 wrapper 제출 로그는 실행 폴더 안에 남는다.

Ray/vLLM Unix socket 경로 길이 제한을 피하려고 `/tmp/rz.<고유값>/r` 심볼릭 링크로
runtime 폴더를 참조한다. `/proc/<pid>/fd` 방식에서 발생하는 verifier sandbox의
`PermissionError`를 피하며, 실제 파일은 실행 폴더에 남는다. OS/Slurm 자체의 shared memory 등은 프로젝트 파일 배치 대상이 아니다.
원본 cleanup은 GPU 프로세스를 종료하므로 launcher를 로그인 노드에서 직접 실행하지 않는다.
실행 중 `r-self`, editable verl, 모델 cache와 해당 run 사본은 변경하지 않는다.

```bash
bash setup.sh --check-packages  # 패키지·verl만 확인
bash setup.sh --check           # 모델 cache까지 확인
bash run.sh --dry-run full      # 파일 생성·다운로드·제출 없이 명령만 확인
```

설치 버전: Python 3.12.16, torch 2.8.0+cu128, vLLM 0.11.0, transformers 4.56.1,
flash-attn 2.8.1(CXX11 ABI TRUE), Ray 2.55.1, verl 0.9.0.dev0(`accb1a07` + patch).
`decord==0.6.0`의 [wheel 내부 태그 오류](https://github.com/dmlc/decord/issues/356)로
`uv pip check`는 플랫폼 경고를 낸다. 실제 import와 `python -m pip check`는 통과했다.

검증 기록(2026-11-14): 각 baseline requirements 288개 일치, 핵심 모듈 25개 import 통과.
이전 선별 CPU 테스트는 234개 통과/6개 skip(외부 비교 소스·모델 cache 필요)했다.
R-Diverse의 공통 파일 비교는 설치 cache를 순회하지 않도록 Git 추적 소스 사본에서 확인했다.
새 제출 흐름은 shell/Python 문법, dry-run, Slurm 자원 요청의 `--test-only`, 가짜 sbatch/GPU/HF를
사용한 full·smoke·resume·중복 실행·실패 중단·모델 cache 처리 검증을 통과했다.
실제 sbatch 제출, GPU 연산 또는 모델 가중치 다운로드는 이번 스크립트 작성에서 실행하지 않았다.
