# UGMathBench — w/o GRPO Solver 평가

원논문(ICLR 2025)의 zero-shot / greedy / 공식 규칙 기반 채점을 별도로 실행한다.
기존 12개 벤치마크의 eval.sh, 학습 코드, r-self에 설치된 패키지는 수정하지 않는다.

## 실행

기본 대상은 Qwen3-4B-Instruct-2507 학습 전 모델(iter0) 및 완료된 Solver iter1~4.
체크포인트마다 독립된 Slurm array task이며 기본 동시 실행 수는 1이다.

~~~bash
cd /home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/instruction_diverse_exp/w-o_grpo/eval
bash eval_ugmathbench.sh --dry-run             # CPU: 자료·체크포인트·파서·전체 입력 길이 확인
sbatch --qos=own eval_ugmathbench.sh            # iter0~4 순차 평가
sbatch --qos=own --array=4 eval_ugmathbench.sh  # iter4만 평가
sbatch --qos=own --array=0,4%1 eval_ugmathbench.sh
~~~

GPU 2개(각각 모델 복제본 1개, TP=1), CPU 16개, RAM 256G, 제한 12시간, r-self 사용.
응답 생성 후 모델 프로세스가 종료되면 CPU 12개 채점 프로세스로 공식 정답을 비교한다.
실제 소요 시간은 아직 GPU에서 측정하지 않았다. 이 스크립트 작성 과정에서는 제출하지 않는다.

## 평가 기준

- 공식 공개 데이터 16과목, 3개 변형 각각 1회 생성. 전체 **5,061문제 / 15,183응답**.
- 논문 Table 8의 5,062문제와 달리 공개 Arithmetic 파일은 321개(논문 322개).
  원본 공개 파일 16개를 모두 해시 검증했으며 문항을 임의 추가·제외·수정하지 않았다.
- temperature=0, top_p=1, n=1, 최대 **생성** 길이 2,048토큰.
- 공식 make_prompt_with_template 및 원본 stop 목록 사용. 시스템 메시지는 공식 기본값인 빈 문자열.
  Qwen 모델 자체 chat template를 사용하며 R-Zero의 Solver 프롬프트를 추가하지 않는다.
- 공식 eval_rule.py의 eval_for_single_item 함수를 그대로 로드하고 Judger(strict_extract=True) 사용.
  precision=1e-3은 공식 CLI 기본값이다. 기존 CoSineVerifier, math_verify, 외부 LLM judge는 사용하지 않는다.
- AAcc: 전체 변형 문항의 평균 정답률. EAcc: 세 변형을 모두 맞힌 원문제의 비율.
  Delta=AAcc-EAcc(%p), RE=100*Delta/EAcc(%); EAcc=0일 때 RE는 null.
- 전체 점수는 원문제 수로 가중된 공식 집계이며 16과목 단순 평균이 아니다.
  과목별·난이도별 점수와 버전별 Acc도 저장한다.

## 실행 어댑터와 원본 코드의 구분

공식 소스는 upstream/에 고정 commit 그대로 보관한다(Git blob 해시 일치).
원본의 프롬프트·문항 판정·답안형 처리·지표 정의는 재사용하고 실행만 다음과 같이 감싼다.

- 원본 generate_open.py는 max_model_len도 2048로 설정한다. 여기서는 논문에서 명시한
  출력 상한 2048을 보장하도록 전체 입력의 실제 토큰 길이+2048을 담을 수 있는 엔진 문맥을 별도로 설정한다.
- 원본 timeout 루프는 지연 응답을 다음 문항에 연결할 수 있다. 여기서는 똑같이 5초를 기다린 뒤,
  시간 초과 문항을 오답 처리하고 해당 채점 자식 프로세스를 재시작한다. 예외·timeout 개수도 기록한다.
- 공식 식 비교에 쓰이는 random seed 123을 각 문항에서 재설정해 병렬 순서·재개에 따른 차이를 줄인다.
- 공식 README의 추후 권고인 MARJ/외부 모델 혼합 판정은 적용하지 않는다. 이번 기준은 원논문 규칙 채점이다.
- 입력 데이터의 오탈자·불완전한 정답 메타데이터도 수정하거나 제외하지 않는다.
  원본 Judger가 받는 answer/answer_type/options를 그대로 전달한다.
- GPU 작업은 제출 시점에 별도로 복사한 코드·원본·데이터·파서 의존성 snapshot에서 실행한다.

## 저장·재개

- Slurm 로그: ../slrum_log/ugmathbench-<array job>_<iteration>.log
- 응답·채점·결과: results/section-frozen-328607/iter<N>/
  - manifest.json: 모델, 가중치 파일 크기/시각, 소스·자료 해시, 실행 설정
  - responses/shard{0,1}/batch*.json: 원문·정답·전체 응답·입력/생성 토큰 수·종료 이유
  - grades/worker*/batch*.json: 각 변형의 정오·추출 답·정규화 정답·채점 상태
  - summary.json: 전체·과목·난이도별 AAcc/EAcc/Delta/RE 및 완료 검증
  - logs/generation_gpu{0,1}.log: 생성 엔진 로그
  - runtime/<job id>/: 실행 소스 snapshot과 cache
- results/section-frozen-328607/ugmathbench_results.csv: 완료된 iteration의 전체 점수
- results/section-frozen-328607/ugmathbench_subject_results.csv: 완료된 iteration의 과목별 점수
- 원자적으로 저장된 생성·채점 배치를 재사용한다. 모델·데이터·설정·코드가 다르면 기존 결과 재사용을 거부한다.
  세 변형 중 하나라도 빠지면 EAcc/최종 summary를 만들지 않는다.

## 자료·환경 재현

sources.json에 고정된 원본:
- 코드: https://github.com/YangLabHKUST/UGMathBench/commit/df47bfa639bfb89bdb0220036a7b2f216e72b0b3
- 데이터: https://huggingface.co/datasets/UGMathBench/ugmathbench/tree/8ab16f0c131a9b3b52195e64175cb5a8f3881bbf
- 논문: https://arxiv.org/abs/2501.13766
- 코드·데이터 라이선스: GPL-3.0(upstream/LICENSE).

데이터와 채점기 추가 의존성은 준비되어 있다. 필요 시 로그인 노드에서만 다음을 실행한다.
r-self의 기존 ANTLR 4.9.3은 교체하지 않고 평가 전용 디렉토리에 4.11.1을 둔다.

~~~bash
python prepare_assets.py
/home/nas_main/youngwoo/.miniconda3/envs/r-self/bin/python -m pip install \
  --no-deps --no-compile --target runtime/grader_deps -r requirements-grading.txt
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/nas_main/youngwoo/.miniconda3/envs/r-self/bin/python -m unittest -v test_protocol.py
~~~
