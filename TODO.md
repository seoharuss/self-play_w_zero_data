# 남은 일

2026-11-13 기준입니다. GPU가 필요한 일이 두 가지 남아 있고, 순서는 다음과 같습니다.

1. **평가: 바뀐 코드의 GPU 확인과 Qwen3-4B-Base 점수** (이 문서). 네 baseline이 함께 쓰는 평가가 2026-11-13에 바뀌었고, GPU에서 돈 적이 없습니다.
2. **Vocab-Dropout smoke** (`Vocab-Dropout/TODO.md`).

둘 다 GPU 0~3을 전부 씁니다. 동시에 돌리지 않습니다.

## 평가

배경은 `audit/REPORT_FINAL.md` 10절에 있습니다. 요약하면 benchmark가 7개에서 12개가 됐고, greedy가 없어졌고, 모든 문항을 temperature 1.0으로 16개 또는 64개씩 sampling하며, 최대 16384 token입니다. checkpoint 하나에 응답 64,592개입니다. 이 변경은 GPU가 없는 컨테이너에서 했으므로 CPU 테스트까지만 확인됐습니다.

이전 방식으로 잰 Qwen3-4B-Base의 점수는 보고서에서 지웠습니다. **아래 3번에서 다시 재서 보고서 10.6절에 적어야 합니다.**

### 0. 환경

`Vocab-Dropout/TODO.md`의 1번과 같습니다(`bash R-Quest/setup_env.sh /home/mlilab/rpalette_env`, `env.sh`, `rzero.env`). 평가에 필요한 모델은 `Qwen/Qwen3-4B-Base`와 `Nanbeige/CoSineVerifier-Tool-4B`입니다. 스크립트는 이미 있는 것을 건너뜁니다.

### 1. CPU 테스트

```bash
for b in R-Zero R-Quest R-Diverse Vocab-Dropout; do (cd $b && python -m pytest -q tests -p no:cacheprovider); done
```

2026-11-13에 CPU 컨테이너에서 통과한 수는 보고서 10.3절에 있습니다.

### 2. 평가 smoke (각 benchmark의 4%)

다른 GPU 작업이 없을 때만 돌립니다. code snapshot에서 실행합니다. `git archive HEAD`는 commit된 내용만 담으므로, 평가 변경이 commit돼 있는지 먼저 확인합니다.

```bash
source /home/mlilab/rpalette_env/env.sh
SNAP=/home/mlilab/rpalette_env/src/eval_$(git rev-parse --short HEAD)
mkdir -p $SNAP && git archive HEAD R-Zero audit | tar -x -C $SNAP
OUT=/home/mlilab/rpalette_env/outputs/eval_smoke_base
mkdir -p /home/mlilab/rpalette_env/outputs
SOLV_DP_TOTAL=100 bash $SNAP/R-Zero/evaluate/run_solver_eval.sh Qwen/Qwen3-4B-Base $OUT 2>&1 | tee $OUT.log
```

확인할 것:

- [ ] 끝까지 돌았는가: 마지막 줄이 `[run_solver_eval] done: .../summary.json`이고, `summary.json`에 dataset이 12개.
- [ ] sampling이 계획대로인가: `grep -h "questions of" $OUT/responses/logs/gpu*.log` → dataset마다 `n=16` 또는 `n=64`, `temperature=1.0 max_tokens=16384`.
- [ ] 응답 수가 맞는가: `responses/<ds>.jsonl`의 줄 수 = 그 표본의 문항 수 × k.
- [ ] 응답 길이: tokenizer로 `raw`의 token 수를 세어 16384를 넘는 것이 없는지, 상한에 닿은 응답이 benchmark마다 몇 %인지. Minerva의 "Subproblem" 문항은 따로 봅니다(보고서 F2).
- [ ] 메모리: `gpu*.log`에 OOM이나 preemption 경고가 없는지.
- [ ] `no_verdict`가 benchmark마다 몇 건인지.
- [ ] IMO-AnswerBench의 2단계 판정: `grades/imoanswerbench.jsonl`에서 정답이 정수가 아닌 문항의 `verifier`, `wrong` 판정을 30건쯤 직접 읽어 맞는지 봅니다. 서술형 정답("all … for which …")이 특히 대상입니다.

smoke 산출물(`outputs/eval_smoke_*`)은 확인 뒤 지워도 됩니다.

### 3. Qwen3-4B-Base 전체 평가

```bash
OUT=/home/mlilab/rpalette_env/outputs/eval_base_qwen3_4b
bash $SNAP/R-Zero/evaluate/run_solver_eval.sh Qwen/Qwen3-4B-Base $OUT 2>&1 | tee $OUT.log
```

생성 시간은 재지 않았습니다. 이전 평가(응답 5,965개, 254초)에 비례하면 약 46분이고, token 상한이 4배라 더 걸릴 수 있습니다.

끝난 뒤 할 것:

- [ ] 생성 시간(`generation done in …s`)과 채점 시간을 기록.
- [ ] 2번의 확인 항목을 전체 응답으로 다시 확인.
- [ ] 결과를 보고서 `audit/REPORT_FINAL.md` 10.6절에 표로 추가: benchmark, 응답 수, mean@k, `math_verify` 통과 / CoSineVerifier 통과, box 없음, verdict 없음, 16384 token에 닿은 비율.
- [ ] `summary.json`을 `audit/measurements/eval_summary_qwen3_4b_base.json`으로 복사.
- [ ] 보고서 10.4절의 미확인 항목을 확인된 내용으로 고치고, `CLAUDE.md`의 평가 줄("not timed yet")과 Minerva 항목을 측정값으로 갱신.
- [ ] 이 문서를 갱신.

### 4. 결과에 따라 사용자에게 물을 것

평가 설정(benchmark, k, temperature, token 상한, 채점)은 사용자가 정한 값입니다. 아래는 바꾸지 말고 측정값과 함께 선택지로 가져갑니다.

- checkpoint당 평가 시간이 길어 10 iteration × 여러 baseline을 모두 평가하기 어려운 경우.
- 16384 token에 닿는 응답이 많아 시간의 대부분을 차지하는 경우.
- IMO-AnswerBench의 서술형 정답에서 CoSineVerifier의 판정이 믿기 어려운 경우.
- IMO-AnswerBench의 정답 3개(`imo-bench-algebra-038`, `imo-bench-number_theory-006`, `imo-bench-number_theory-014`)는 `math_verify`가 답의 일부만으로 통과시킵니다(보고서 10.4절). 응답이 실제로 그런 답을 내는지 `grades/imoanswerbench.jsonl`에서 이 세 문항의 `rule` 판정을 읽어 확인하고, 있으면 선택지로 가져갑니다.
