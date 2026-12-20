# R-Zero Challenger의 v1 주제별 출제 실험

동일한 `Qwen/Qwen3-4B-Instruct-2507`에서 각각 시작해 첫 iteration의 Challenger만 5 step 학습한다.
고정 Solver도 같은 초기 가중치를 쓰며, 질문당 답 10개의 동치 판정은 기존 `Nanbeige/CoSineVerifier-Tool-4B`가 맡는다.
수집 시점은 각 step에서 GRPO 업데이트에 사용한 rollout이다.

| 조건 | 고정 주제 | step당 입력 | 주제당 rollout/step | 5 step 전체 |
|---|---:|---:|---:|---:|
| `area` | 대분류 49개 중 32개 | 주제당 4행 | 16 | 2,560 |
| `section` | 중분류 422개 중 128개 | 주제당 1행 | 4 | 2,560 |

조건별로 한 번 균등·비복원 추출한 뒤 매 step 안에서만 행 순서를 섞는다. 기본 주제 시드는 42다.
대분류 지시문에는 분야명 자체를, 중분류에는 `level=section` 행의 `topic` 원문을 넣는다.
두 조건 모두 v1, 배치 128, PPO 미니배치 32, 입력 행당 rollout 4회다.
최대 생성 길이는 Inki 서버 설정대로 Challenger 8,192토큰, reward용 Solver 12,288토큰이다.

## 제출

로그인 노드에서 이 디렉터리로 이동해 실행한다. 같은 스크립트의 Slurm array가 두 조건을 독립적으로, 한 번에 하나씩 실행한다.

```bash
cd /home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/instruction_diverse_exp
sbatch --qos=own experiment.sbatch full 42
```

축소 smoke는 아래 명령으로 제출한다. 대분류 2개를 4행씩 넣어 1 step, 32 rollout으로 실제 학습·reward·HF export·질문 수집 경로를 검사한다.

```bash
sbatch --qos=own --array=0 --cpus-per-gpu=8 --time=01:00:00 experiment.sbatch smoke 42
```

worker GPU 0은 Challenger 학습·생성용, GPU 1은 Solver와 CoSineVerifier 교대 실행용이다.
단일 학습 GPU에 맞춰 시퀀스 병렬 크기를 1로 설정하고 학습 중 rollout KV 캐시를 해제한다.
두 조건은 첫 array task가 보존한 같은 원본 코드와 실험 파일 사본을 사용한다. 모델은 로컬 캐시에서 읽는다.

## 결과

실험 디렉터리 아래에 Slurm 로그 `slurm-<array ID>_<task>.log`와 `runs/<full 또는 smoke>-<array ID>/`가 생긴다.
각 조건의 하위 디렉터리 `area/` 또는 `section/`에서 다음 파일을 확인할 수 있다.

| 파일 | 내용 |
|---|---|
| `manifest.json` | 시드, 선택한 주제와 코드, 실제 지시문, 모델 리비전, 배치 설정 |
| `logs/challenger_prompts.parquet` | step별 실제 학습 입력과 주제 배치 |
| `logs/rollouts_challenger/<step>.jsonl` | trainer가 저장한 지시문·원문·reward |
| `questions.jsonl` | rollout 한 건당 한 행. 조건, step, 주제, 지시문, 원문, 질문 본문, 추출 여부, 원본 형식 검사 결과, reward |
| `summary.json` | step별 rollout 수, 주제별 빈도, 추출 성공·실패 수 |
| `checkpoints/v1_<조건>/global_step_5/actor/huggingface/` | 본 실험의 최종 Challenger |

질문 본문은 최종 응답에 유일한 비어 있지 않은 `<question>…</question>` 블록이 있으면 추출한다.
답 형식이 틀려도 본문이 식별되면 포함한다. 추출 실패는 `question: null`로 남기고 중복 질문도 모두 보존한다.
수집기는 trainer가 기록한 전체 입력을 해당 모델 토크나이저로 복원한 지시문과 대조하고 매 step의 주제별 횟수를 검증한다.
성공한 smoke는 검증 후 해당 smoke의 체크포인트와 임시 런타임 캐시를 정리하고 질문·집계·로그를 보존한다.
