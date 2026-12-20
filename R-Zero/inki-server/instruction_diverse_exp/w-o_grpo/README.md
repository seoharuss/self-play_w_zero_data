# 중분류 instruction과 고정 Challenger 실험

초기 Qwen3-4B-Instruct-2507을 Challenger로 고정하고 Solver만 GRPO 학습한다. 모델 revision은 models.qwen3-4b-instruct-2507.lock.json에 기록돼 있다.

| 항목 | 설정 |
|---|---|
| 반복 횟수 | 10 iteration |
| 중분류 | 모든 iteration에서 전체 422개 사용 |
| 난수 seed | 42 |
| Instruction | change_r-zero_instruction.py |
| Challenger | 모든 iteration에서 동일한 초기 모델 |
| 후보 문제 | iteration당 8,000개 |
| 중분류별 후보 배정 | 404개 중분류에 19개씩, 나머지 18개에 18개씩 |
| 후보 평가 | 현재 Solver가 질문당 10회 풀이 |
| 필터 | 기존 형식·휴리스틱 검사, 다수결 비율 [0.25, 0.75], 유효 pseudo-label |
| 판정기 | 기존 Nanbeige/CoSineVerifier-Tool-4B |
| Solver | 초기 모델에서 시작해 직전 iteration의 Solver export로 이어 학습 |
| Solver GRPO | batch 128, rollout 5, mini-batch 32, 15 step |
| Challenger 생성 상한 | 4,096 token |
| Solver 풀이 상한 | 필터링과 GRPO 모두 16,384 token |
| Solver 입력 상한 | 4,096 token |
| vLLM 문맥 상한 | 32,768 token |
| 학습·로그확률 계산 토큰 배치 한도 | 20,480 token |
| 자원 | GPU 4개, CPU 32개, RAM 512 GiB, own QoS |
| 최대 실행 시간 | 4일 |
| 환경 | r-self |
| WandB | offline, iteration별 Solver 학습 run |

iteration마다 전체 422개 topic의 instruction 구성 → 고정 Challenger로 후보 생성 → 현재 Solver로 필터링 → Solver GRPO → bf16 HF export 순서로 실행한다. iteration별 난수 흐름으로 추가 후보를 배정할 404개 중분류와 8,000개 생성 요청의 순서를 정한다.

## 실행

이 디렉토리에서 제출한다.

~~~bash
bash run_r-zero.sh --dry-run
sbatch run_r-zero.sh
~~~

중단된 작업은 완료된 Solver export부터 이어갈 수 있다.

~~~bash
sbatch run_r-zero.sh --resume ORIGINAL_JOB_ID
~~~

--dry-run은 모델 파일·환경·중분류 일정과 입력 토큰 수를 CPU에서 검사한다.

## 저장 경로

- Slurm 로그는 slrum_log/slurm-JOB_ID.log에 저장된다.
- 새 실행은 runs/section-frozen-JOB_ID를 사용한다.
- source/에는 baseline commit의 코드와 이번 실험 코드의 실행 사본을 저장한다.
- outputs/iterN_full/manifest.json에 중분류 422개, 실제 instruction, 모델 경로 및 설정을 기록한다.
- generated/에는 후보 질문과 Challenger 답을 저장한다.
- filtered/의 answers.json에는 Solver가 생성한 답과 토큰 수·종료 사유를 저장한다.
- filtered/의 majority.json에는 휴리스틱 검사 전 모든 형식 통과 후보의 다수결 답과 p_hat을 저장한다.
- filtered/의 results.json과 parquet/에는 기존 필터를 통과한 결과를 저장한다.
- questions.jsonl, summary.json, section_counts.json으로 후보별·중분류별 결과를 집계한다.
- logs/rollouts_solver/에는 15 step의 Solver 풀이와 보상을 저장한다.
- checkpoints/iterN_solver_full/global_step_15/actor/huggingface에 최종 Solver를 저장한다.

필터를 통과한 학습 데이터가 128행 미만이면 해당 iteration에서 종료된다. 같은 실행의 미완료 Solver 단계는 재개 시 처음부터 다시 생성·학습한다.

## 비교 범위

기존 section-rzero-322425는 iteration마다 중분류 128개를 선택했고 Solver 생성 상한은 4,096 token이었다. 이번 실행과의 차이에는 Challenger 업데이트 유무, topic 범위, Solver 토큰 예산이 함께 반영된다.
