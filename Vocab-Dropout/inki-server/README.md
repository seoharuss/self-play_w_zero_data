# Inki 서버: Vocab-Dropout 실행

`r-self` Conda 환경과 B200 4장으로 Qwen3-4B-Base의 Vocab-Dropout을 실행한다.
기존 R-Zero 서버 제출 방식을 사용하며, baseline 학습 코드는 변경하지 않는다.

## 제출

```bash
cd /home/nas_main/youngwoo/home/inki/r-palette/Vocab-Dropout/inki-server
bash setup.sh --prepare-models   # 최초 실행 전 누락된 모델 준비
bash setup.sh --check
bash run.sh smoke vd4b_smoke_01
# smoke 결과를 확인한 뒤 full을 별도 제출한다.
bash run.sh full vd4b_full_01
```

`sbatch run.sh`도 가능하며 기본값은 **10 iteration full**이다.
`bash run.sh`는 로그인 노드에서 소스를 복사한 뒤 sbatch로 제출한다. 로그인 노드에서
학습하지 않는다. 직접 `sbatch`로 제출하면 worker가 시작할 때 소스를 복사한다.

```bash
sbatch run.sh
sbatch --time=02:00:00 --job-name=vd-4b-smoke run.sh smoke
bash run.sh --dry-run full             # 파일 생성·다운로드·제출 없이 명령만 확인
bash run.sh --resume full vd4b_full_01
```

같은 실행 이름은 `--resume` 없이 재사용할 수 없다. 재개는 기존 driver·setup·소스 사본을
유지하고 `.export_complete`가 있는 stage를 건너뛴다. 미완료 stage는 처음부터 다시 돌며
optimizer 상태를 복구하지 않는다. 같은 run의 중복 worker는 lock으로 중단한다.

## 실험 흐름

첫 iteration의 Challenger와 Solver는 모두 Qwen3-4B-Base에서 시작한다.
이후에는 각자의 이전 iteration bf16 HF export를 이어서 학습한다.

1. **Challenger 학습 5 step**: step마다 다른 어휘 마스크를 만들고 128 prompts × 4
   rollouts가 공유한다. 현재 Solver의 답 10개를 CoSineVerifier로 비교해 난이도를 구하며,
   R-Zero와 같은 형식 검사·BLEU 반복 penalty를 적용한다.
2. **질문 8,000개 생성**: 새 Challenger가 GPU당 2,000개를 만든다. GPU별로 256개마다
   새 마스크를 써 iteration당 총 32개 마스크를 사용한다.
3. **필터와 정답 생성**: 현재 Solver가 질문당 10번 답하고 다수 비율 [0.25, 0.75]의
   질문을 남긴다. Solver 정답은 다수결 답이다(감사 보고서 N1).
4. **Solver 학습 15 step과 export**: 마스크 없이 학습하고 다음 iteration으로 넘긴다.
   두 stage 모두 batch 128, minibatch 32다. benchmark 평가는 별도 job이다.

마스크의 유지 확률은 `VD_ALPHA=0.85`, seed는 `VD_SEED=42`로 고정한다.
마스크 seed에는 iteration·단계·순번이 포함된다. 보호 토큰은 58개이며, 마스크는
Challenger sampling에만 적용한다. actor의 log-probability 계산과 Solver에는 적용하지 않는다.
전체 비교 설정은 [baseline README](../README.md)와
[감사 보고서 N1–N6](../../audit/REPORT_VOCABDROPOUT.md)을 따른다.

## 자원과 환경

| 항목 | 설정 |
|---|---|
| GPU / CPU / RAM | B200 4장 / 32 CPU(GPU당 8) / 512 GiB |
| QoS / worker | `own` / 단일 worker, 노드 지정 없음 |
| 제한 시간 | full 36시간 / smoke 2시간, 모델 준비·점검 포함 |
| worker 이미지 | `docker.io/library/python:3.12-bookworm`, gcc/g++ 및 runtime JIT용 |
| Conda | `/home/nas_main/youngwoo/.miniconda3/etc/profile.d/conda.sh`의 `r-self` |
| verl | `R-Zero/inki-server/verl`, `accb1a07` + 공통 patch, 기존 editable 설치 재사용 |
| 모델 cache | `R-Zero/inki-server/cache/huggingface` |
| WandB | online, `seoharuss-kaist/Vocab-Dropout` |

GPU 0·1은 Challenger 학습, GPU 2·3은 reward 계산에 쓴다. 질문 생성·필터·Solver
학습에는 4장을 사용하며 Solver verifier는 GPU 3에 함께 올라간다. Slurm의 job 내부
번호 `0,1,2,3`을 사용한다.
OMP/MKL thread는 기존 서버 스크립트처럼 1로 제한한다(마스크 측정에서 1과 8은 유사).

네 baseline의 smoke/full CPU 요청과 최소 검사는 GPU당 8개(총 32개)로 통일한다.
32 CPU의 full 완주와 48 CPU 대비 속도 차이는 아직 실측하지 않았다. 기존 job과 resume의 driver 사본에는 소급 적용되지 않는다.

full 시간은 이 서버에서 아직 측정하지 않았다. 36시간은 R-Zero의 약 23시간 20분에
VD의 긴 응답과 여유를 고려한 초기 제한이다. smoke 측정 후 필요하면 조정한다.
`own` quota가 차 있으면 대기하며 `extra`로 자동 전환하지 않는다.

필요한 모델은 `Qwen/Qwen3-4B-Base`, `Nanbeige/CoSineVerifier-Tool-4B` 두 개다.
완전한 cache는 재사용하고 누락 파일만 공개 Hub에서 준비한다. worker의 학습은
`HF_HUB_OFFLINE=1`로 실행한다. 사전에 다운로드하면 worker의 준비 시간을 줄일 수 있다.

```bash
bash setup.sh --check-packages   # 패키지·verl commit·patch 확인
bash setup.sh --prepare-models   # 누락 모델 다운로드, 패키지 설치는 하지 않음
bash setup.sh --check            # 모델·tokenizer·마스크까지 오프라인 검사
```

`setup.sh`는 패키지를 설치하거나 editable verl 경로를 바꾸지 않는다.
실행 중인 job이 없을 때만 `R-Zero/inki-server/setup.sh`로 공유 환경을 보수한다.
WandB 인증은 기존 `/home/nas_main/youngwoo/home/inki/cache/wandb/netrc`를 읽으며,
API key를 실행 사본·설정 파일·로그에 기록하지 않는다.

worker는 학습 전 패키지·의존성, verifier 도구, GPU 4장과 B200 모델명, 4-rank NCCL,
FlashAttention forward/backward, vLLM 바이너리·Triton JIT, 저장 공간을 확인한다.
full은 파일시스템 여유 250 GiB, smoke는 96 GiB 이상을 요구한다. full의 HF export는
약 155 GB이며 저장·export 중 임시 checkpoint도 필요하다. 공간 검사는 개인 quota와 별개다.

## Smoke 확인과 저장 위치

[baseline TODO](../TODO.md)의 최종 코드 GPU 확인을 위해 smoke는 **2 iteration**,
매회 Challenger 2 step/32 prompts, 질문 2,048개, Solver 1 step/8 prompts다.
각 shard의 마스크 2개가 한 engine에서 섞이고 iteration마다 seed가 달라지는 경로를 지난다.

완료 로그는 `[run_vd] all training iters done.`이다. Challenger 로그에는
`42/iter1/train/0`, `/1`과 iteration 2의 대응 seed가, 생성 로그에는 각 iteration의
`gen0`~`gen3`별 `/0`, `/1`이 있어야 한다. `outside mask` 오류가 없어야 한다.
R-Zero smoke와 resolved config 비교, Solver parquet의 다수결 정답 확인은 baseline TODO를 따른다.

- `runs/<이름>/source/`: Git 추적 baseline 파일의 현재 내용. 미커밋 수정은 포함하고
  untracked 파일과 `inki-server`는 제외한다.
- `driver.sh`, `setup.sh`, `mode`, `source-commit.txt`, `source-sha256.txt`: 실행 사본과 이력.
- `outputs/vd_iter<N>_{full,smoke}/`: 생성·필터·parquet·학습 로그.
- `checkpoints/vd_iter<N>_{challenger,solver}_{full,smoke}/global_step_<steps>/actor/huggingface/`: HF export.
- `checkpoints/vd_settings`: 모델·alpha·seed. 다른 설정의 export 재사용을 거부한다.
- `runtime/`: Conda 연결 파일과 Ray/vLLM/JIT 임시 파일. 긴 Unix socket 경로는 worker의
  `/tmp/vd.*/r` symlink로 줄인다. 실제 파일은 run 폴더에 남는다.

wrapper 제출 로그는 `runs/<이름>/slurm-<job_id>.log`, 직접 제출 로그는
`slurm_log/slurm-<job_id>.log`다. 직접 제출 시 실행 이름은 로그의 `RUN=...`에서 확인한다.

```bash
sjob -l JOB_ID
tail -f runs/vd4b_full_01/slurm-JOB_ID.log
```

원본 cleanup은 GPU 프로세스를 종료하므로 launcher를 로그인 노드에서 직접 실행하지 않는다.
`vd4b_full_20261118T190532_283859`는 2026-11-19에 10 iteration을 완료했다
(Slurm `283859`, `COMPLETED`, `0:0`, 17시간 19분 29초).

## 벤치마크 평가 (2026-11-20)

`eval.sh`의 기본 대상은 위 run의 **Qwen3-4B-Base와 Solver iter 1~10**이다.
사용자 지정 temperature **0.7**, 최대 16,384 tokens, top_p·top_k 별도 지정 없이
12개 benchmark를 mean@16/mean@64로 평가한다(3,458문항, 모델마다 64,592응답).
마지막 `\boxed{}`에 math_verify → CoSineVerifier를 적용하는 기존 채점 규칙을 쓴다.

```bash
cd /home/nas_main/youngwoo/home/inki/r-palette/Vocab-Dropout/inki-server
bash eval.sh --dry-run       # 제출·파일 생성 없이 설정 확인
bash eval.sh                 # base + iter 1~10 제출
bash eval.sh 10              # iter 10만 제출 또는 중단된 평가 재개
sbatch eval.sh              # 직접 제출도 지원
sbatch --array=3,4%1 eval.sh # iter 3, 4만 재개
```

모델마다 독립된 array task를 쓰고 동시에 하나만 실행한다(`0-10%1`).
각 task는 r-self, GPU 4장, CPU 32개, RAM 512 GiB, `own` QoS, 제한 시간 6시간이다.
`own` quota가 사용 중이면 대기한다. 평가는 로그인 노드에서 실행되지 않는다.

제출 시 `runs/<run>/eval/source/`에 학습 당시 코드·데이터를 복사하고
`evaluate/benchmarks.py`의 temperature만 0.7로 고정한다. 현재 `benchmarks/data/`와
사본의 parquet 해시가 다르면 제출을 거부한다. 기존 학습 사본은 보존하며,
출처·설정·파일 해시는 `eval/provenance.json`에 기록한다.

- `eval/base/`, `eval/iter1/` … `eval/iter10/`: `responses/`, `grades/`, `summary.json`, `validation.json`, `runtime/`.
- `eval/benchmark_results.md`: 검증 완료한 모델만 반영하는 결과 표. 각 모델이 끝나면 자동 갱신한다.
- `eval/status.json`: 완료·미완료 모델 목록과 전체 완료 여부.
- `eval/driver.sh`, `eval/eval_artifacts.py`, `eval/job-ids.txt`: 실행 사본과 wrapper 제출 이력.
- `slurm_log/eval-<job_id>.log`: Slurm 로그.

중단되면 같은 인자로 다시 제출한다. 완성된 응답 shard는 재사용하고 미완성 shard는
다시 생성한다. 채점 중 중단되면 저장된 응답을 다시 채점한다. 검증까지 완료된 모델은
건너뛴다. 다른 모델이나 sampling 설정의 응답을 재사용하지 않는다.
검증은 응답 64,592개의 질문·정답·sample index, 누락·중복, 응답/채점 파일의 일치,
정답률, token 상한, 모델 경로와 sampling 기록을 확인한다.

현재는 스크립트 작성과 CPU·dry-run 검증만 마쳤으며, 사용자 요청에 따라 평가 작업은 제출하지 않았다.

## 작성 시 검증 (2026-11-14)

- shell·내장 Python 문법, dry-run, full/smoke Slurm `--test-only` 통과. 실제 job 제출 없음.
- 가짜 sbatch/GPU를 사용한 snapshot, full/smoke 설정, resume, 중복 lock, 실패 전파 검사 통과.
- `r-self` 패키지·verl commit/patch 검사와 `python -m pip check` 통과.
- 기존 CPU suite: 74 통과, 4 실패, 1 skip. 실패 4개는 평가 테스트가 Conda에도
  `sys.prefix/bin/activate`가 있다고 가정한 데서 발생했다. `run.sh`의 실제 Conda 연결
  파일로 같은 4개 검사를 재실행해 모두 통과했다. baseline 테스트 파일은 변경하지 않았다.
- skip 1개는 Qwen tokenizer cache 부재다. 지정 공용 cache에 두 모델이 없어 오프라인
  모델 검사는 미완료이며 다운로드·GPU smoke·full은 실행하지 않았다.
- CPU 요청·worker 최소 검사·dry-run 출력은 네 baseline 공통값인 GPU당 8개(총 32개)로 맞췄다.
