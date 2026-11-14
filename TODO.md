# 남은 일

2026-11-14 기준입니다. 끝난 것: 평가 smoke와 Qwen3-4B-Base 전체 평가(`audit/REPORT_FINAL.md` 10.4~10.6절). 남은 것은 아래 순서입니다.

GPU 작업은 GPU 0~3을 전부 씁니다. 하나씩, 다른 GPU 작업이 없을 때만(`nvidia-smi`), code snapshot에서 돌립니다.

## 0. 환경 (새 컨테이너일 때만)

```bash
ROOT=/home/mlilab/rpalette_env
HF_HOME=$ROOT/hf_cache bash R-Quest/setup_env.sh $ROOT
sed "s#/abs/path/to/install_root#$ROOT#" R-Zero/env.example.sh > $ROOT/env.sh
# 설치 때와 실행 때 $HOME이 달라도 같은 모델 cache를 쓰고, 같은 계정의 다른 ray와 겹치지 않게 합니다.
printf 'export HF_HOME=$RZERO_HOME/hf_cache\nexport RAY_TMPDIR=${RAY_TMPDIR:-/tmp/ray_rpalette}\n' >> $ROOT/env.sh
echo WANDB_MODE=offline > $ROOT/rzero.env
source $ROOT/env.sh && source $ROOT/venv/bin/activate
hf download Qwen/Qwen3-4B-Instruct-2507        # setup_env.sh가 받지 않는 모델
for b in R-Zero R-Quest R-Diverse Vocab-Dropout; do (cd $b && python -m pytest -q tests -p no:cacheprovider); done
```

CPU 테스트는 하나씩 돌립니다(동시에 돌리면 sandbox 테스트가 같은 파일을 써서 실패합니다). 2026-11-14의 통과 수: R-Zero 70, R-Quest 104(skip 4), R-Diverse 85(skip 1), Vocab-Dropout 79.

## 1. sampling 설정 비교 (GPU, 약 10분) — 먼저 합니다

기본 모델의 점수가 greedy의 절반 수준입니다(GSM8K 81.43 → 40.31, 보고서 10.8절). 원인으로 보는 `top_p` 없는 temperature 1.0을 확인합니다. GSM8K의 4%를 네 설정(greedy, 0.6, 1.0+`top_p` 0.99, 지금 설정)으로 GPU 한 장씩에서 생성해 `math_verify`만으로 채점합니다. 평가 코드는 바꾸지 않습니다.

```bash
SNAP=$ROOT/src/eval_$(git rev-parse --short HEAD)
mkdir -p $SNAP $ROOT/outputs && git archive HEAD R-Zero audit | tar -x -C $SNAP
bash $SNAP/audit/tools/run_eval_sampling.sh Qwen/Qwen3-4B-Base $ROOT/outputs/eval_sampling_base
```

- [ ] 네 `*.json`의 `rule_correct_pct`, `no_boxed_pct`, `questions_all_correct_pct`를 보고서 10.8절에 표로 추가. 도구는 GPU에서 처음 돕니다.
- [ ] greedy가 81% 근처로 나오는지(생성 코드가 이전과 같은지의 확인). 아니면 원인을 먼저 찾습니다.
- [ ] **결과를 사용자에게 보고하고 sampling 설정의 결정을 받습니다.** 설정은 결정 전에 바꾸지 않습니다. 바뀌면 기본 모델도 다시 평가합니다.

## 2. Vocab-Dropout smoke (GPU, 약 1시간 20분)

`Vocab-Dropout/TODO.md`의 3번입니다. 비교 대상인 R-Zero smoke(약 18분)가 이 환경에 없으므로 먼저 돌립니다. 평가 설정과 무관하므로 1번의 결정을 기다리는 동안 합니다.

## 3. Qwen3-4B-Instruct-2507 평가 (GPU, smoke 약 20분 + 전체 약 2시간) — 1번의 결정 뒤

```bash
M=Qwen/Qwen3-4B-Instruct-2507
OUT=$ROOT/outputs/eval_smoke_instruct
SOLV_DP_TOTAL=100 bash $SNAP/R-Zero/evaluate/run_solver_eval.sh $M $OUT > $OUT.log 2>&1     # 각 benchmark의 4%
OUT=$ROOT/outputs/eval_instruct_qwen3_4b
bash $SNAP/R-Zero/evaluate/run_solver_eval.sh $M $OUT > $OUT.log 2>&1
python audit/tools/measure_eval_responses.py --out_dir $OUT --model $M --json audit/measurements/eval_responses_qwen3_4b_instruct.json
```

`git archive HEAD`는 commit된 내용만 담습니다. commit하지 않은 변경이 있으면 `git ls-files -z R-Zero audit | tar -c --null -T - | tar -x -C $SNAP`로 working tree를 복사합니다.

- [ ] smoke: 마지막 줄 `[run_solver_eval] done: …/summary.json`, dataset 12개, `grep -h "questions of" $OUT/responses/logs/gpu*.log`가 전부 `n=16` 또는 `64`, `temperature=1.0 max_tokens=16384`.
- [ ] smoke: `gpu*.log`에 `GPU KV cache usage`와 `preemptions so far`가 찍히는지. 통계를 켠 생성 코드는 이 smoke가 첫 GPU 실행입니다.
- [ ] 전체: `generation done in …s`와 채점 시간, 위 도구의 출력(16384 초과 0, 상한 도달, box 없음).
- [ ] 보고서 10.6절에 Instruct 표를 추가하고 10.8절을 갱신. `summary.json`을 `audit/measurements/eval_summary_qwen3_4b_instruct.json`으로 복사.

prompt는 기본 모델과 같은 문자열로 렌더링되고, 이 모델의 `generation_config.json`(temperature 0.7, top_k 20, top_p 0.8)은 `SamplingParams`를 넘기므로 적용되지 않습니다.

## 4. 사용자 결정을 기다리는 것

- 보고서 10.8절의 다섯 항목(평가 시간, 상한에 닿는 응답, IMO-AnswerBench의 CoSineVerifier, 깨진 마지막 box, sampling 설정). 평가 설정과 채점은 결정 전에는 바꾸지 않습니다.
- commit과 push, 각 baseline의 full run.

## 하지 않아도 되는 것

- vLLM engine 설정 조정: `max_num_seqs` 256~1024, `gpu_memory_utilization` 0.9와 0.97의 차이가 3% 안입니다(보고서 10.5절).
- 후보로만 남긴 것: 12개 benchmark를 한 번의 `generate`로 합치기(최대 7%, 재지 않음), engine의 CPU 프로파일.
