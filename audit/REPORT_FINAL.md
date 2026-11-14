# R-Zero / R-Quest baseline 최종 감사 보고서

- 대상: `R-Zero/`, `R-Quest/` (branch `audit/final`, 1차 감사가 끝난 `main`의 `13e57e2`에서 시작)
- 감사일: 2026-11-11 ~ 2026-11-12
- 환경: 4x B200. 이 서버의 홈 디렉터리가 새로 만들어져 있어서 install root `/home/mlilab/rpalette_env`를 `R-Quest/setup_env.sh`로 다시 구축했습니다(verl `accb1a07` + patch, vLLM 0.11.0, torch 2.8.0).
- 대조한 자료: 1차 보고서(`audit/REPORT.md`), 공식 R-Zero 코드(`Chengsong-Huang/R-Zero` @ `5699329`), 공식 R-Quest 코드(`JinYuanLi0012/R-Quest` @ `085c8ac`), CoSineVerifier 모델 repo의 `demo.py`, 고정한 verl과 설치된 vLLM 소스, benchmark의 공개 원본 7종.

이 보고서는 1차 보고서를 대체하지 않고 이어 씁니다. 용어(stage, training step, optimizer update, export)는 1차 보고서와 같습니다. 두 보고서가 다르게 말하는 부분은 이 보고서가 현재 상태입니다.

> **평가 방식 변경 안내 (2026-11-13).** 이 보고서 뒤에 평가의 생성 방식과 benchmark 목록이 바뀌었습니다(10절). greedy는 없어졌고, 12개 benchmark를 temperature 1.0의 mean@16 또는 mean@64로 평가합니다. 채점 방식(4.1절)은 그대로입니다.
> - 이 보고서에 있던 Qwen3-4B-Base의 benchmark 점수는 이전 방식의 값이라 지웠습니다. 새 방식으로 2026-11-14에 GPU에서 평가했고, 점수는 10.6절, 확인한 내용은 10.4절, 비용은 10.5절, 결정이 필요한 것은 10.8절에 있습니다.
> - 3절 F2, 4.2~4.4절의 측정은 이전 방식의 응답(greedy, AMC·AIME는 temperature 0.6의 32개, 최대 4096 token)에서 잰 것입니다. 채점기의 성질에 대한 근거로 남겨 두었습니다.

## 1. 결론 요약

**baseline을 돌릴 수 있는 상태입니다. 학습 결과를 무효로 만드는 코드 버그는 이번에도 찾지 못했습니다.** 1차 감사 뒤에 코드가 세 번 바뀌었고(평가 채점 교체, script 단순화, 리뷰 반영), 바뀐 코드로 두 baseline의 3-iteration smoke와 평가를 다시 돌렸고, 최종 코드로 R-Quest를 본 설정 그대로 1 iteration 돌려 확인했습니다(7절).

- **1차에서 못 본 부분 13개를 점검했습니다(2절).** 문제가 없던 것 8개, 새로 알게 된 것 5개(3절)입니다.
- **평가 채점을 요청대로 바꿨습니다(4절).** 마지막 `\boxed{}`를 verl의 `math_verify`로 먼저 채점하고, 거기서 틀린 답만 CoSineVerifier-Tool-4B가 판정합니다. Qwen3.8-27B judge와 그 환경은 제거했고, 1차의 미해결 항목이던 judge 멈춤(M6)도 함께 없어졌습니다.
- **이 변경으로 점수가 달라지는 benchmark는 사실상 Minerva 하나입니다.** Qwen3-4B-Base의 같은 응답을 두 방식으로 채점했을 때 Minerva만 뚜렷이 내려갔고, 나머지 6개는 1점 이내였습니다. 원인과 내역은 4.3절에 있습니다(점수 값은 평가 방식이 바뀌어 지웠습니다, 10절). 응답을 잘라 채점하거나 숫자 허용 오차를 두는 방안은 검토 후 넣지 않기로 결정하셨습니다.
- **script를 단순화했습니다(5절).** 학습에 쓰이는 Hydra 값, prompt, sampling, reward는 그대로입니다. 수정 전후의 resolved config를 실제 실행에서 비교해 확인했습니다.
- **code-review 결과(6절)**: 학습 내용을 바꾸는 버그는 없었고, 지적 9건 중 6건을 고쳤습니다.
- **작업 중 사고 1건(8절)**: 제가 만든 테스트가 실행 중이던 smoke 하나를 죽였습니다. 원인과 재발 방지를 적었습니다.

숫자로 본 요약:

| 구분 | 값 |
|---|---|
| 결과를 무효로 만드는 코드 버그 | 0 |
| 1차에서 미확인이었다가 이번에 확인한 항목 | 13 |
| 새로 알게 된 사항 (F1~F5) | 5 |
| 이번에 없어진 1차 항목 | M6(judge 멈춤), L3(잘못된 step export), L5(효과 없는 override), L15(틀린 주석) |
| commit | 평가 채점 `2ae0fcc`, 단순화 `9b8ebd2`, 리뷰 반영 `ceb0c46`, 문서 (이 보고서) |
| 코드 줄 수 (`R-Zero` + `R-Quest`, parquet·requirements·LICENSE 제외) | 9,140줄 → 7,411줄 (테스트 제외). R-Zero 4,889 → 3,455, R-Quest 5,251 → 3,956. 테스트는 1,824 → 2,075줄 |
| 단위 테스트 | R-Zero 66개, R-Quest 104개 통과 (공식 checkout 연결 시 skip 0개) |


## 2. 1차 감사에서 못 본 부분과 이번 점검

1차 보고서 3.1절의 "읽지 않음", 3.3절과 4.5절의 "확인하지 못한 것"을 기준으로 했고, 거기에 없던 영역 몇 개를 더했습니다. 방법 표기는 1차와 같습니다(정독 / 실측 / 대조).

| # | 항목 | 1차 상태 | 이번 방법 | 결과 |
|---|---|---|---|---|
| 1 | benchmark parquet의 내용 | 행 수만 확인 | 대조: 공개 원본 7종과 질문·정답 전체 비교 | 문제 없음. MATH-500, GSM8K, AMC23, OlympiadBench, AIME24는 전부 일치. AIME25는 정답 30개 일치, 12문항은 조판만 다름. Minerva는 정답 1개의 표기만 다름(`np.arcsin` → `\arcsin`). 7개 모두 user 메시지 하나짜리 prompt. |
| 2 | `cosine_prompts.py`가 모델 repo와 같은지 | 정독만 | 대조: `demo.py`의 상수와 비교 | prompt는 byte 단위로 같음. 호출 방식은 다름(F4). |
| 3 | `evaluate/qwen38_nothink.jinja` | 읽지 않음 | 대조: 모델의 공식 template과 diff | 공식 template에 `enable_thinking=false`를 고정한 것. judge가 받는 prompt는 같음. 이후 judge와 함께 삭제됨. |
| 4 | `patches/vllm023-disable-trtllm-attn.patch` | 읽지 않음 | 정독 + 실측(judge log) | patch의 스위치를 어디서도 켜지 않아 효과가 없었음(F1). 이후 삭제됨. |
| 5 | 평가의 전체 실행 | 4% 표본만, 1개 dataset에서 judge 멈춤 | 실측: Qwen3-4B-Base로 7개 전체 평가 2회(기존 채점, 새 채점) | 4절. 기존 채점에서도 이번에는 멈춤이 없었음. |
| 6 | judge 멈춤(M6)의 원인 | 미확인 | 실측(judge log) | 원인 후보 확인(F1). 재현되지 않아 인과는 미확정. judge 제거로 종결. |
| 7 | 3회 이상의 iteration 인계 | iteration 2까지 | 실측: 두 baseline 3-iteration smoke | 문제 없음. 두 baseline 모두 iteration 3의 Challenger가 iteration 2의 Solver·Challenger export에서, Solver가 iteration 2 Solver와 iteration 3 Challenger export에서 시작(log의 인자로 확인). R-Quest의 replay seed는 1, 2, 3. |
| 8 | R-Quest 본 설정 길이 실행 | smoke(1 step)만 | 실측: 본 설정 1 iteration | 문제 없음. 최종 코드로 2시간 16분에 끝남. Challenger의 형식 통과율이 5 step 동안 34% → 85%로 올랐고, 질문 10,000개에서 Solver 학습 데이터 2,921행이 만들어졌으며, Solver 15 step이 끝나고 export됨. bf16 export의 손실은 R-Zero에서 잰 값과 같은 수준(7.2절). |
| 9 | 생성 seed와 재현성 | L8(Solver shuffle)만 | 정독(verl, vLLM) | 문제 없음. 7.3절에 표로 정리. |
| 10 | `generation_config.json`의 `max_new_tokens` | 다루지 않음 | 정독(vLLM) + 실측(평가 응답 길이) | 현재 경로에는 영향 없음. 함정은 있음(F3). |
| 11 | vLLM이 실제로 읽는 환경 변수 | 다루지 않음 | 정독(vLLM 0.11, 0.23) + 실측(실행 중 port) | 읽히지 않는 변수 7개를 지움(5절). |
| 12 | `cleanup_between_phases.sh`가 죽이는 범위 | 정독 | 실측: 가짜 `nvidia-smi`로 만든 테스트 | script는 설계대로 동작. 설계 자체의 위험은 F5. |
| 13 | R-Quest의 공식 코드 대조 테스트 4개 | skip | 실행: 공식 checkout 연결 | 4개 모두 통과. |

이번에도 확인하지 못한 것:

- **8B launcher**: 모델을 내려받지 않았고 실행하지 않았습니다. launcher는 남겼고, 새 구조에서 인자가 맞게 전달되는지만 리뷰의 dry-run으로 확인했습니다.
- **10 iteration 본 실행**: 하지 않았습니다.
- **H1(update 수), H2(loss 집계)를 바꿨을 때의 점수 차이**: 결정대로 현재 설정을 유지하므로 측정하지 않았습니다.
- **bf16 logit에서 계산한 log-prob의 오차**: 측정하지 않았습니다(verl 기본 동작).


## 3. 새로 알게 된 사항

### F1. 평가 judge는 멈춤 원인으로 지목된 구성 그대로 돌고 있었습니다 (M6의 원인 후보, judge 제거로 종결)

- `env_prelude.sh`는 B200에서 vLLM이 FlashInfer의 TRTLLM attention을 쓰면 engine이 멈출 수 있다고 적고 `VLLM_ATTENTION_BACKEND=FLASH_ATTN`으로 고정합니다. 이 변수는 학습용 vLLM 0.11에서는 읽히지만 judge용 vLLM 0.23에서는 읽히지 않습니다. judge 쪽 대책인 vLLM 0.23 patch는 `VLLM_DISABLE_TRTLLM_ATTN=1`일 때만 동작하는데, repo 어디에서도 이 변수를 설정하지 않았습니다.
- 실측: 기존 채점으로 돌린 전체 평가의 `judge_serve.log`에 `Unknown vLLM environment variable detected: VLLM_ATTENTION_BACKEND`, `Using FLASHINFER attention backend`, `Using TRTLLM prefill attention (auto-detected)`가 찍혔습니다.
- 이 실행에서는 멈춤이 없었으므로(judge 판정 실패 0건) 이것이 1차 smoke의 멈춤 원인이라고 확정할 수는 없습니다. judge를 제거했으므로 더 추적하지 않았습니다.

### F2. Minerva의 "Subproblem" 문항에서 기본 모델은 답을 낸 뒤에도 멈추지 않습니다

- Minerva 272문항 중 69개는 질문이 "Preamble … Subproblem 0 … Solution … Subproblem k:" 형식입니다. Qwen3-4B-Base는 물어본 Subproblem k를 풀고 나서 Subproblem k+1, k+2…를 스스로 지어내며 4096 token까지 계속 씁니다. 이때 마지막 `\boxed{}`는 지어낸 문제의 답입니다.
- 실측: 마지막 box로는 오답이지만 응답의 앞쪽 box가 정답과 일치하는 경우가 Minerva에서 16건이고, 16건 모두 이 형식의 문항입니다. 69문항 중 마지막 box로 정답인 것은 10건입니다. 다른 benchmark에서는 GSM8K 6건, AMC23 4건, 나머지 0건입니다.
- 영향: 채점 규약이 "응답 전체의 마지막 box"이므로 이 16건은 오답입니다. 세 방법(R-Zero, R-Quest, R-Palette-Ours)은 같은 조건이라 서로의 비교는 공정합니다. 다만 학습한 Solver는 답을 내고 멈추는 것을 배우므로(1차 보고서 7.1절: Solver 학습 중 4096 token에 잘린 비율 12.2% → 1.5%), 기본 모델 대비 Minerva 향상폭에는 "멈추게 된 효과"가 섞입니다. 논문에서 기본 모델과 비교할 때 이 점을 적어 두는 것이 안전합니다.
- 결정(2026-11-11): 응답을 임의로 잘라 정답으로 만드는 것은 공정하지 않으므로 채점 절차는 그대로 둡니다.

### F3. `vllm serve` 경로에서는 `generation_config.json`의 `max_new_tokens`가 출력 상한이 됩니다

- `Qwen/Qwen3-4B-Base`의 `generation_config.json`에 `max_new_tokens: 2048`이 있고, verl의 merger가 만드는 export도 이 값을 물려받습니다(R-Zero smoke의 Solver export에서 확인). R-Quest의 초기 Solver(`R-Quest-Qwen3-4B-Validity-RL`)에는 이 값이 없습니다.
- vLLM 0.11은 OpenAI 호환 server 경로에서 요청의 `max_tokens`와 이 값 중 작은 쪽을 씁니다(`vllm/entrypoints/utils.py:194-206`, `vllm/config/model.py:242`). `vllm.LLM`에 `SamplingParams`를 직접 주는 경로와 verl의 rollout(`vllm_async_server.py:514`)에는 적용되지 않습니다.
- 현재 코드에서 Solver나 Challenger를 `vllm serve`로 띄우는 곳은 없습니다. 실측으로도 평가 응답의 최대 길이는 4096 token이고, 2048 token을 넘는 응답이 benchmark마다 22~150개 있습니다.
- 주의: R-Palette-Ours에서 Solver를 OpenAI API로 띄우는 단계를 만들면, base에서 시작한 계열은 2048 token에서 잘리고 R-Quest 계열은 잘리지 않아 비교가 어긋납니다.

### F4. CoSineVerifier 호출 방식이 모델 repo의 예시와 다릅니다 (설계 선택, 미수정)

- prompt 두 개는 `demo.py`와 byte 단위로 같고, tool 응답을 user 메시지의 `<tool_response>`로 돌려주는 방식과 tool 호출 5회 제한도 같습니다.
- 다른 점: 여기서는 temperature 0(greedy), 턴당 1024 token입니다. `demo.py`는 temperature 0.6, top_p 0.85, 턴당 2048 token입니다. greedy는 채점을 결정적으로 만들기 위한 선택으로 보이며 코드 주석에 token 상한의 근거("0.6%가 512에 닿음")가 있습니다.
- 실측: 이번 실행들에서 verdict 없이 끝난 검증은 모두 1024 token 상한에 닿은 것이었습니다(R-Zero smoke: filter 330건 중 9건, Challenger reward 266건 중 3건, 모두 `no_verdict_length`). 1차 보고서 M4의 "대부분 token 제한 때문"과 일치합니다. 이 경우는 "다른 답"으로 처리됩니다.
- 새 평가의 `summary.json`에는 benchmark별 `no_verdict` 개수가 남습니다(4.2절).
- 선택지: 상한을 2048로 올리면 이 경우가 줄지만, 학습 reward에 쓰이는 verifier의 동작이 바뀌므로 결정 사항입니다. 바꾸지 않았습니다.

### F5. `cleanup_between_phases.sh`는 이 계정의 GPU 0~3 프로세스를 소유자 구분 없이 죽입니다

- 설계: `nvidia-smi`가 GPU 0~3에서 CUDA context를 가졌다고 보고하는 모든 PID와 그 자손을 죽입니다. 이 run이 띄운 프로세스인지는 확인하지 않습니다. stage마다 2~4번 실행됩니다.
- 영향: 같은 계정으로 같은 GPU에서 다른 작업을 돌리면 그 작업이 죽습니다. 이번 감사 중에 실제로 일어났습니다(8절). 4장을 모두 쓰는 baseline 실행 중에는 다른 GPU 작업을 함께 돌릴 일이 없지만, 디버깅이나 테스트를 할 때 위험합니다.
- 조치: script 주석과 두 README, `CLAUDE.md`에 명시했습니다. `RZERO_KILL_EXCLUDE_RX`로 특정 프로세스를 제외할 수 있습니다. 죽이는 범위와 살리는 범위를 확인하는 테스트(`tests/test_cleanup_scope.py`)를 추가했고, 이 테스트는 실제 `nvidia-smi`에 닿지 않습니다.
- 더 근본적인 방법(trainer를 자기 session으로 띄우고 그 process group만 죽이기)은 신호 전달 방식이 바뀌어 검증이 더 필요하므로 선택지로만 남깁니다.

### 그 밖의 작은 사항

- 1차 보고서 머리말의 공식 R-Quest commit `73e5d0e`는 R-Zero repo의 commit입니다. 공식 R-Quest의 HEAD는 `085c8ac`입니다. 1차 보고서에 정정 표시를 넣었습니다.
- `evaluate/gen_eval_responses.py`의 "Qwen3 chat_template이 BOS를 넣는다"는 주석은 틀렸습니다(Qwen3 tokenizer에는 BOS가 없고, 해당 인자는 `tokenize=False`에서 효과가 없습니다). 단순화 때 지웠습니다.
- 생성은 모두 chat template을 거치고, template이 없으면 `"system: … user: …"` 문자열로 대체하는 분기가 4곳에 있었습니다. verl의 rollout은 항상 template을 쓰므로 그 분기가 실행되면 학습과 다른 prompt로 생성하게 됩니다. 지원 모델(Qwen3-4B/8B-Base)에는 template이 있어 실행된 적은 없고, 단순화 때 지웠습니다(template이 없으면 오류로 멈춥니다).


## 4. 평가 채점 변경

### 4.1 무엇이 바뀌었나

| | 이전 | 지금 |
|---|---|---|
| 1단계 | CoSineVerifier가 마지막 box를 채점 | verl의 `math_verify.compute_score`가 마지막 box를 채점 (rule 기반) |
| 2단계 | 1단계에서 틀린 응답 전체를 Qwen3.8-27B judge가 재판정 | 1단계에서 틀린 답을 CoSineVerifier-Tool-4B가 판정 |
| box 없는 응답 | 오답 | 오답 (두 단계 모두 호출하지 않음) |
| 필요한 환경 | 학습 env + judge env(vLLM 0.23) + 27B 모델 56 GB | 학습 env만 |

- `math_verify`는 설치된 verl의 함수를 그대로 가져다 씁니다. 고정한 commit의 파일이 verl `main`의 파일과 같은 것을 확인했습니다.
- 1단계에 응답 전체가 아니라 마지막 box만 넘깁니다. verl은 응답 전체를 넘기는데, 그렇게 하면 box가 없는 응답도 본문 끝의 숫자로 정답 처리됩니다. 실측: 응답 전체를 주면 GSM8K에서 72건이 더 정답이 되고 그중 57건은 box가 아예 없는 응답입니다. 이 repo의 다른 채점(Solver reward, 다수결)이 모두 "마지막 box가 답"이므로 그 규약을 유지했습니다.
- `math_verify`가 실패하면 "틀림"으로 돌아오고, 그 프로세스 풀은 한 번 깨지면 계속 깨진 채로 남습니다. 그러면 채점기가 조용히 CoSineVerifier 단독이 되므로, 배치마다 `1 = 1`을 확인해 깨졌으면 멈추게 했습니다(리뷰 지적, 6절).
- 삭제한 것: `evaluate/llm_recheck.py`, `serve_recheck_judge.sh`, `qwen38_nothink.jinja`, `patches/vllm023-disable-trtllm-attn.patch`, `requirements/requirements-eval.txt`, `setup_env.sh`의 judge env 부분. 이미 설치된 `venv-eval`과 내려받은 27B 모델은 지우지 않았습니다(7.4절).

### 4.2 두 채점 방식의 비교 (같은 응답을 두 방식으로 채점)

Qwen3-4B-Base의 응답을 한 번 생성하고(greedy, AMC·AIME는 temperature 0.6으로 32개씩, 모두 5,965개) 같은 응답을 두 방식으로 채점했습니다. 측정 도구는 `audit/tools/compare_graders.py`입니다. benchmark별 점수 표와 결과 파일(`audit/measurements/graders_qwen3_4b_base.json`)은 이전 평가 방식의 점수라 지웠고(10.6절), 채점기에 대해 알게 된 것만 남깁니다.

- 이전 방식에서 27B judge가 올려 준 답은 Minerva 19건, GSM8K 12건, AMC23 5건, OlympiadBench 3건, 나머지 0건입니다. 지금 방식에는 이 단계가 없으므로 그만큼 내려갑니다. Minerva를 뺀 6개 benchmark의 차이는 1점 이내였습니다.
- `math_verify`만으로는 Minerva의 단위가 붙은 답이나 다른 표기를 거의 인정하지 못하고, 그런 답은 CoSineVerifier가 판정합니다. 다른 benchmark에서는 2단계의 몫이 작습니다.
- CoSineVerifier의 판정은 실행마다 조금 달라집니다. 같은 (질문, 답, 정답)을 이전 실행에서는 1단계로, 이번에는 2단계로 판정했는데, 두 번 모두 CoSineVerifier가 본 2,901건 중 3건의 판정이 바뀌었습니다(MATH-500 1건, Minerva 1건, OlympiadBench 1건). 지금 방식으로 두 번 채점했을 때도 MATH-500과 Minerva에서 1건씩 달랐습니다. greedy여도 vLLM의 batch 구성에 따라 수치가 달라지기 때문으로 보입니다(원인은 확인하지 않았습니다). 점수로는 benchmark당 0.2~0.4점이므로, 방법 간 차이가 이 크기일 때는 채점 잡음과 구분되지 않습니다.
- 이 평가(7개 benchmark, 응답 5,965개)는 한 checkpoint에 생성 약 4분(254초), 채점 약 1분이었습니다. 지금 평가는 응답이 64,592개라 이 시간이 아닙니다(10.5절). 이전 방식은 judge를 올리고 재판정하는 데 약 7분이 걸렸고, judge가 멈추면 27분이 더 걸렸습니다.
- 학습된 export(R-Zero smoke iteration 3의 Solver)도 `R-Quest/evaluate/`의 사본으로 4% 표본 평가를 끝까지 돌렸습니다(생성 153초, 채점 포함 209초, exit 0).

### 4.3 Minerva가 내려가는 이유

기존 방식에서 27B judge가 올려 준 Minerva 19건을 하나씩 보았습니다.

| 내역 | 건수 | 설명 |
|---|---|---|
| 답은 맞혔으나 응답이 멈추지 않음 (F2) | 12 | 앞쪽 box가 정답. judge는 응답 전체를 보고 정답 처리 |
| 반올림 차이 | 3 | 예: 정답 `560`에 `557 nm`, 정답 `5.47e5`에 `0.55×10^6` |
| 관대한 판정 | 4 | 그중 3건은 식의 일부가 빠진 답(적분 상수 항, 계수 `c`)을 인정 |

반올림 수준으로 가까운 답(상대오차 2% 이내이고 정확히 같지는 않은 것)은 Minerva에 25건이 있고, CoSineVerifier가 11건을 정답으로, 27B judge가 3건을 더 정답으로 했으며, 11건은 둘 다 기각했습니다(예: `188`과 `187`, `1.22`와 `1.23`). 두 모델 모두 허용 오차를 일관되게 적용하지 않습니다. 예로 드신 VLA 문항(정답 `2.7778e-6`)은 기본 모델이 `\frac{1}{360,000}`으로 답했고 CoSineVerifier가 정답 처리했습니다.

검토한 두 가지 추가 규칙은 다음과 같고, **둘 다 넣지 않기로 결정하셨습니다.** 효과는 같은 응답 기준으로 CoSineVerifier를 다시 돌리지 않고 센 하한값입니다(Minerva 점수 값은 지웠습니다, 10절).

| 규칙 | Minerva에서의 효과 |
|---|---|
| 다음 Subproblem이 시작되는 곳에서 응답을 자름 | 정답 16건 추가, 새 오답 0건 |
| 자르기 + 숫자 상대오차 1% 허용 | 위보다 더 늘어남 |

### 4.4 1단계가 틀리게 통과시키는 경우

`math_verify`가 통과시킨 답은 재검 없이 확정됩니다. rule 기반이라 관대한 면이 있습니다(리뷰에서 재현: 쉼표로 나열한 답은 순서와 무관하게 같다고 봄, box 안의 마지막 숫자를 답으로 읽는 경우가 있음). 실측으로는 기본 모델의 응답 5,965건에서 `math_verify`가 통과시켰는데 기존 방식(CoSineVerifier와 27B judge)이 모두 기각한 답이 1건(OlympiadBench)이었습니다.


## 5. Script 단순화

원칙은 "학습 동작을 바꾸지 않는 것만"이었고, 허용해 주신 범위(효과 없는 Hydra override 삭제, Llama launcher 삭제, 4B와 8B launcher 유지)를 따랐습니다. simplify skill의 검토 에이전트 4개(재사용, 단순화, 효율, 구조)의 지적을 제가 다시 확인한 뒤 반영했습니다.

### 5.1 바꾼 것

| 내용 | 근거 |
|---|---|
| 두 학습 script에 각각 있던 trainer 호출(Hydra 77줄 중 62줄이 동일)과 export를 `grpo_stage.sh` 하나로 모음 | 중복 제거. 두 stage의 설정이 따로 어긋날 수 없게 됨 |
| 효과 없는 Hydra override 8줄 삭제 (`data.truncation`, `reward_manager.module.name`, `kl_ctrl.kl_coef`, `rollout.val_kwargs.*` 4줄, `ref.fsdp_config.param_offload`) | 1차 L5. verl 코드에서 다시 확인: 4종은 기본값과 같고, `module.name`은 읽히지 않으며, fsdp2의 ref는 설정과 무관하게 CPU offload를 씀 |
| export 경로를 `global_step_<step 수>`로 고정하고, "가장 큰 step 디렉터리 찾기"를 삭제 | step 수는 호출자가 아는 값. 이전 시도가 남긴 더 큰 step을 export하던 1차 L3가 없어짐 |
| batch 크기를 환경 변수가 아니라 인자로 전달 | 본 실행에서 환경에 남아 있던 `RZERO_CHAL_BATCH` 같은 값이 조용히 hyperparameter를 바꿀 수 없게 됨 |
| Solver trainer의 (쓰이지 않는) val 파일을 benchmark가 아니라 학습 parquet으로 | 학습 과정이 benchmark 파일을 열지 않게 됨. 40줄짜리 경로 탐색 삭제 |
| prompt 3종과 Solver 답 sampling을 `reward/prompts.py` 한 곳에 정의 | Challenger prompt 2곳, Solver system prompt 5곳에 복사돼 있었음 |
| vLLM 0.11이 읽지 않는 변수 삭제 (`VLLM_USE_FLASHINFER`, `VLLM_DISABLE_FLASHINFER_PREFILL`, `VLLM_SKIP_DEEP_GEMM_WARMUP`, `MASTER_PORT`, `MASTER_ADDR`, `VLLM_DP_MASTER_PORT`) | vLLM 소스에서 확인. `MASTER_PORT`는 실행 중인 smoke에서 해당 port에 아무도 listen하지 않는 것도 확인 |
| `HF_TOKEN` 필수 검사 삭제 | offline 실행에서 쓰이지 않아 placeholder를 넣어야 했음 |
| GPU 배치 기본값을 `env_prelude.sh` 한 곳에 | launcher, 학습 script 2개, 서비스 script에 흩어져 있었음. `RZERO_NUM_SERVERS`는 reward GPU 수에서 계산 |
| `cleanup_between_phases.sh` 293줄 → 125줄 | kill 대상을 바꿀 수 없는 부분(자식 shell에서 하는 `unset`, 자손 확장과 중복인 pattern 검색, 두 번 계산하던 조상 목록) 삭제 |
| Llama launcher와 Llama 전용 분기 삭제, R-Zero launcher 2개는 `launchers/common.sh` 공유 | 요청 |
| 아무도 넘기지 않는 CLI 인자와 환경 knob 삭제 | grep으로 호출처 확인 |

### 5.2 동작이 같다는 근거

- **Hydra override 집합**: 수정 전후 script에서 override를 추출해 비교했습니다. 네 trainer 호출 모두, 사라진 것은 위의 8줄뿐이고 값이 달라진 것은 Solver의 `data.val_files`뿐입니다.
- **resolved config (실제 실행)**: 수정 전 smoke와 수정 후 smoke의 `.hydra/config.yaml`을 비교했습니다. 네 stage(R-Zero와 R-Quest의 Challenger, Solver) 모두 757개 키 중 7개만 다릅니다: 경로 5개(run 디렉터리, 코드 위치), 읽히지 않는 `reward.reward_manager.module.name`, 그리고 `data.val_files`(Challenger는 parquet 위치만, Solver는 benchmark에서 학습 parquet으로).
- **prompt**: 수정 전 코드의 호출 방식을 그대로 재현한 결과와 새 `prompts.render()`의 결과를 실제 tokenizer 3개(Qwen3-4B-Base, R-Quest 초기 Solver, CoSineVerifier)로 렌더링해 비교했고 모두 같았습니다.
- **cleanup**: 같은 테스트(범위 안 GPU 프로세스와 그 자식, 범위 밖 GPU 프로세스, GPU 없는 프로세스, 이 run의 ray, 다른 run의 ray)를 수정 전 script와 수정 후 script가 모두 통과합니다. 실제 smoke에서도 수정 전후 모두 정상 종료 시 kill 대상이 0개였습니다.
- **end-to-end**: 7절.

### 5.3 동작이 달라진 곳 (의도한 것)

- 설정을 바꿔 같은 `CKPT_ROOT`에서 다시 돌릴 때: step 수가 다르면 이전 export를 재사용하지 않고 그 stage를 다시 학습합니다(이전에는 step 수와 무관하게 재사용).
- smoke에서 filter를 통과한 행이 Solver batch보다 적으면 batch를 절반씩 줄이던 기능을 없앴습니다. 기본 smoke 설정(batch 8)에서는 차이가 없고, `RZERO_SMOKE_SOLVER_BATCH`를 키웠는데 행이 모자라면 오류로 멈춥니다.
- `RZERO_EXTRA_HYDRA`로 step 수를 바꾸면 시작 전에 거부합니다.
- Challenger의 prompt parquet을 repo 디렉터리가 아니라 run의 log 디렉터리에 씁니다.

### 5.4 반영하지 않은 지적

- **Flask reward server를 R-Quest의 judge worker 방식으로 통합** (디렉터리당 약 250줄 감소): reward sampling의 seed와 engine 인자가 달라질 수 있어 baseline 숫자에 닿습니다. 하지 않았습니다.
- **시간 절약 항목들** (BLEU를 solver 생성과 동시에, verifier self-test 병렬화, optimizer shard 저장 생략 등): 합쳐도 iteration당 1~2분 수준이고 코드가 줄지 않아 넣지 않았습니다. stage마다 있는 고정 sleep(약 3분/iteration)은 port와 GPU 메모리 해제를 기다리는 안전장치라 그대로 두었습니다.
- **기본값과 같은 나머지 Hydra override 24줄**: lr, clip, temperature처럼 논문에 적히는 값이 명시돼 있는 편이 낫다고 보아 남겼습니다.


## 6. code-review 결과

`main...audit/final` 전체 diff를 대상으로 돌렸습니다. 결론은 "baseline이 학습하는 내용을 바꾸는 버그 없음"이고 지적은 9건이었습니다.

| # | 지적 | 조치 |
|---|---|---|
| 1 | `RZERO_EXTRA_HYDRA`로 step 수를 바꾸면 학습을 다 한 뒤 export에서 실패 | 수정: 시작 전에 거부 |
| 2 | `math_verify`의 프로세스 풀이 깨지면 모든 답이 "틀림"이 되어 채점기가 조용히 verifier 단독이 됨 | 수정: 배치마다 `1 = 1` 확인, 실패하면 중단. 테스트 추가 |
| 3 | 1단계 통과는 재검이 없고, `math_verify`가 같지 않은 답을 통과시키는 경우가 있음 | 설계의 성질. README와 4.4절에 실측과 함께 기록 |
| 4 | `CLAUDE.md`와 1차 보고서가 없어진 평가 방식과 파일을 설명 | 수정: `CLAUDE.md` 갱신, 1차 보고서에 안내 추가 |
| 5 | 평가 질문을 role과 무관하게 첫 메시지에서 읽음 | 수정: user 메시지에서 읽음 |
| 6 | 호출자가 준 `DATA_DIR`이 조용히 무시됨 | 수정: 다시 존중 |
| 7 | smoke의 batch 절반 줄이기 기능이 없어짐 | 의도한 단순화. README에 조건을 적음 |
| 8 | `grade_responses.py`가 `verify_batch`를 복제 | 수정: `verify_batch`가 통계를 돌려줄 수 있게 하고 복제 삭제 |
| 9 | reward 모듈의 환경 변수 누락이 첫 reward 단계에서야 드러남 | 미수정. 정상 경로에서는 학습 script가 항상 설정하고, 누락 시 오류 메시지가 변수 이름을 그대로 알려 줌 |


## 7. 실행 결과

### 7.1 실행한 것

GPU 실행은 모두 작업 트리가 아니라 commit의 스냅샷(`git archive`)에서 돌렸습니다. "수정 전"은 `13e57e2`, "단순화 후"는 `9b8ebd2`, "최종"은 `ceb0c46`입니다.

| # | 실행 | 코드 | 결과 | 소요 |
|---|---|---|---|---|
| 1 | R-Zero smoke 1 iteration | 수정 전 | 통과 | 17분 31초 |
| 2 | R-Quest smoke 1 iteration | 수정 전 | Challenger stage와 filter까지 통과. Solver stage는 8절의 사고로 중단됨 | 16분 |
| 3 | Qwen3-4B-Base 7개 benchmark 전체 평가, 기존 채점(CoSineVerifier → 27B judge) | 수정 전 | 통과, 멈춤 없음 | 11분 (생성 254초) |
| 4 | R-Zero smoke 3 iteration | 단순화 후 | 통과 | 48분 51초 |
| 5 | R-Quest smoke 3 iteration | 단순화 후 | 통과 | 53분 16초 |
| 6 | 3번의 응답을 새 채점(math_verify → CoSineVerifier)으로 채점 | 단순화 후 | 통과 | 2분 5초 |
| 7 | 학습된 export 하나의 평가 smoke (4% 표본, 생성부터 채점까지) | 단순화 후 | 통과 | 3분 29초 |
| 8 | R-Zero smoke 1 iteration | 최종 | 통과 | 15분 38초 |
| 9 | 3번의 응답을 한 번 더 채점 | 최종 | 통과 | 2분 4초 |
| 10 | R-Quest 본 설정 1 iteration (fp32 shard를 지우지 않는 사본) | 최종 | 통과 | 2시간 16분 |
| 11 | 단위 테스트 전체 (CPU) | 최종 | R-Zero 66개, R-Quest 104개 통과, skip 0개 | 각 약 100초 |

10번은 2026-11-11 밤에 한 번 시작했다가 GPU를 비워 달라는 요청으로 첫 step이 끝나기 전에 멈췄고, 11-12에 처음부터 다시 돌린 것입니다. 실행 기록은 `/home/mlilab/rpalette_env/outputs/queue{1,2,4}.status`에 있습니다. 1번 대기열의 종료 코드 표기는 믿을 수 없어서(8절) 1~3번은 log로 확인했습니다.

### 7.2 세부

**R-Quest 본 설정 1 iteration (10번).** 측정값은 `audit/measurements/rquest_full_iteration.json`에 있습니다.

| stage | 소요 | 내역 |
|---|---|---|
| Challenger (5 step × 128 prompt × 4 rollout) | 41분 27초 | trainer 2,454초, export 32초. reward 계산이 step당 333~493초로 대부분을 차지 |
| 질문 생성 + filter | 72분 2초 | 생성 91초, Solver 답변(validity 투표 포함) 3,927초, verifier 군집 257초 |
| Solver (15 step × 128 prompt × 5 rollout) | 20분 38초 | trainer 1,098초(step당 58초), export 73초 |
| 합계 | 2시간 16분 | stage 사이 정리 포함 |

Challenger stage의 step별 값(rollout 512개의 평균):

| step | 형식 통과 | validity 통과 | novelty | reward 평균 | 응답 길이 평균 | 4096 token에서 잘린 비율 |
|---|---|---|---|---|---|---|
| 1 | 34.2% | 19.1% | 11.1% | -0.343 | 819 | 11.5% |
| 2 | 45.5% | 25.2% | 17.2% | -0.283 | 612 | 7.0% |
| 3 | 61.3% | 35.0% | 22.3% | -0.210 | 480 | 5.3% |
| 4 | 78.3% | 44.1% | 29.1% | -0.127 | 243 | 2.0% |
| 5 | 85.0% | 49.4% | 33.2% | -0.087 | 250 | 2.1% |

- 1차 감사가 R-Zero에서 본 것(형식 통과율 39% → 88%)과 같은 양상입니다. 학습률은 첫 step부터 1e-6입니다.
- reward가 모두 같은 GRPO group의 비율은 17% → 0%로 줄었습니다.
- 질문 흐름: 생성 10,000개 → 형식 통과 9,200개(92.0%) → validity gate 통과 5,598개 → 다수 답이 없거나 휴리스틱에 걸린 것을 뺀 5,157개 → band [0.25, 0.75] 안 2,629개 → replay 292행(10%, seed 1)을 섞어 2,921행.
- Solver는 15 step에 1,920행을 쓰므로 2,921행 중 약 66%만 한 번씩 봅니다(script가 시작할 때 이 비율을 출력합니다).
- Solver stage: 정답률은 step마다 47~58% 사이에서 움직였고(첫 5 step 평균 51.3%, 마지막 5 step 평균 54.0%), 형식 통과 96~99%, 잘린 응답 5.3% → 1.4%, 응답 길이 평균 1,017 → 879 token입니다. reward가 모두 같은 group은 step당 17~36%입니다. batch 안의 replay 비율은 6~13%였습니다.
- verifier가 판정을 내지 못한 경우: filter 군집 32,775건 중 158건(0.48%, 그중 141건이 1024 token 상한), Solver reward 1,812건 중 10건(모두 상한). F4와 같은 현상입니다.
- log의 traceback 2건은 Challenger trainer가 끝날 때 Python `resource_tracker`가 내는 종료 메시지이고, 학습과 export는 그 전에 끝나 있었습니다.

**R-Quest의 precision (10번의 fp32 shard로 측정).** 1차 감사는 R-Zero에서만 쟀습니다. `measure_precision.py`로 시작 모델, fp32 shard, bf16 export를 비교했습니다.

| stage | 시작 모델 | export에서 값이 바뀐 parameter | bf16 반올림 뒤 남은 update (L1) | 1차의 R-Zero 값 |
|---|---|---|---|---|
| Challenger, 20 update | Qwen3-4B-Base | 7.24% | 12.8% | 7.22%, 12.7% |
| Solver, 60 update | R-Quest validity checkpoint | 9.90% | 18.6% | 10.23%, 19.0% |

- 두 stage 모두 export는 fp32 weight를 bf16으로 cast한 것과 정확히 같습니다. fp32에서는 parameter의 99.99%가 바뀌었습니다.
- 결론은 1차와 같습니다. fp32 update의 81~87%가 stage 사이 export에서 사라지고, 이는 공식 코드와 같은 동작이며, bf16 유지가 결정 사항입니다.

**3-iteration smoke (4, 5번).** 두 baseline 모두 iteration 2, 3이 앞 iteration의 export에서 시작했고(2절 7번), 모든 stage가 export까지 끝났습니다. R-Quest의 replay seed는 iteration 번호대로 1, 2, 3이었습니다.

**수정 전후 비교 (1, 2번과 4, 5번).** 네 stage의 resolved config 757개 key 중 7개만 다르고, 모두 경로이거나 쓰이지 않는 key입니다(5.2절).

**평가 (3, 6, 7, 9번).** 4절에 있습니다. 7번은 R-Quest 쪽 사본으로 돌렸습니다(두 디렉터리의 평가 script는 같은 파일입니다).

### 7.3 생성 seed (재현성)

| 단계 | seed | 비고 |
|---|---|---|
| Challenger / Solver rollout (verl) | engine seed = replica 번호 (0, 1, …) | 매 stage 같은 seed로 시작. 요청별 seed는 없음 |
| 질문 생성 | GPU 순번 (0~3) | 매 iteration 같은 seed, 모델은 다름 |
| filter의 Solver 답 | GPU 순번 (0~3) | 위와 같음 |
| Challenger reward의 Solver 답 (Flask server) | 지정 없음 → vLLM 기본값 0 | 두 server 모두 0, 받는 질문은 서로 다름 |
| R-Quest novelty judge | engine 42, 요청별 42 | 공식 코드와 같음. 재시도해도 같은 출력 |
| R-Quest novelty 참조 추출 | 43 | 공식 코드와 같음 |
| R-Quest replay 추출 | iteration 번호 | 공식 코드는 1 고정 |
| 평가 생성 | 지정 없음 → vLLM 기본값 0 | mean@k도 seed 0에서 시작 |
| Solver 데이터 shuffle | `torch.Generator()` 초기값 | 1차 L8 |

seed가 고정돼 있어도 vLLM의 batch 구성이 실행마다 달라질 수 있어 bit 단위 재현은 보장되지 않습니다.

### 7.4 이 작업이 남긴 파일

- `/home/mlilab/rpalette_env/outputs/final_*`, `checkpoints/final_*`: 이번 실행들의 log와 export. 모두 smoke와 측정용이라 지워도 됩니다. 지금 checkpoint가 121 GB이고, 그중 105 GB가 R-Quest 본 설정 실행(`checkpoints/final_rquest_fullstep`)의 fp32 shard, optimizer state, export입니다. precision을 다시 잴 일이 없으면 지워도 됩니다. 앞선 smoke의 checkpoint(약 115 GB)는 확인이 끝난 뒤 지웠습니다.
- `/home/mlilab/rpalette_env/src/`: GPU 실행에 쓴 코드 스냅샷(`base_13e57e2`, `new_9b8ebd2`, `new_ceb0c46`과 shard를 지우지 않게 한 사본).
- `/home/mlilab/rpalette_env/venv-eval`(8.5 GB)과 `~/.cache/huggingface`의 `Qwen/Qwen3.8-27B`(56 GB): 제거한 judge용입니다. 더 쓰이지 않지만 지우지 않았습니다. 지워도 되는지 알려 주시면 지우겠습니다.
- repo에 추가한 것: `audit/tools/compare_graders.py`, `audit/measurements/`의 측정 결과.


## 8. 작업 중 사고

- **무슨 일이 있었나**: `cleanup_between_phases.sh`의 kill 범위를 확인하는 테스트를 만들면서 가짜 `nvidia-smi`를 임시 디렉터리에 두고 `PATH` 앞에 넣었습니다. 이 서버의 `/tmp`가 noexec라 가짜가 건너뛰어지고 실제 `nvidia-smi`가 쓰였습니다. 그 테스트를 수정 전 script에 돌린 시점에 GPU 0, 1에서는 R-Quest 기준 smoke(수정 전 코드)의 Solver trainer가 돌고 있었고, script가 설계대로 그 프로세스들을 죽였습니다.
- **피해**: R-Quest 기준 smoke의 Solver 학습 step이 끝나지 못했습니다. Challenger stage와 filter까지는 정상 완료됐고 두 stage의 resolved config는 남아 있어, 수정 전후 설정 비교에는 지장이 없었습니다. 다른 실행에는 영향이 없었습니다. 수정 전 R-Quest 코드의 Solver stage를 끝까지 돌린 기록은 이번 감사에는 없고, 1차 감사의 기록(R-Quest smoke 2 iteration)이 그 역할을 합니다.
- **같이 드러난 것**: 1차 대기열 script가 종료 코드를 잘못 기록해(`$(date)`가 `$?`를 덮어씀) 이 실패가 `rc=0`으로 찍혔습니다. log를 직접 보고 알았고, 2차 대기열에서는 고쳤습니다.
- **재발 방지**: 테스트가 `nvidia-smi`를 bash 함수로 대체하고(noexec와 무관), script를 실행하기 전에 가짜가 적용됐는지 확인하며, 가짜 GPU 번호를 실제로 없는 값(9997)으로 씁니다. `CLAUDE.md`에 `/tmp`가 noexec라는 것과 이 script의 kill 범위를 적었습니다.


## 9. 결정이 필요한 것과 권고

1차 보고서 6절의 결정(D1~D7)은 그대로입니다. 이번에 내려진 결정과 남은 것은 다음과 같습니다.

| 항목 | 상태 |
|---|---|
| 평가 채점: math_verify → CoSineVerifier, 응답 전체의 마지막 box | 결정됨 (2026-11-11) |
| 응답 자르기 규칙, 숫자 허용 오차 | 넣지 않기로 결정됨 (2026-11-11) |
| 평가 생성: 12개 benchmark, temperature 1.0, mean@16 또는 mean@64, 최대 16384 token, greedy 없음 (10절) | 결정됨 (2026-11-13) |
| 새 평가의 GPU 실행과 Qwen3-4B-Base 점수 | 끝남 (2026-11-14, 10.4~10.6절) |
| 평가 시간, 상한 도달 응답, IMO-AnswerBench의 CoSineVerifier 판정 등 | 결정 필요 (10.8절) |
| CoSineVerifier의 턴당 token 상한 1024 (F4) | 현재 값 유지. 2048로 올릴지는 결정 사항 |
| `venv-eval`과 27B 모델 삭제 | 확인 필요 (7.4절) |
| `audit/final`을 `main`에 합치고 push | 확인 필요. 지금은 로컬 branch에만 있음 |

논문에 적어 둘 것(권고):

- 채점 방식(rule 기반 후 CoSineVerifier, 마지막 box 기준)과, 이 방식에서 Minerva의 기본 모델 점수가 응답이 멈추지 않는 문제로 낮게 나온다는 점(F2). 지금의 평가 방식에서는 약해졌지만 남아 있습니다(10.4절).
- 1차 보고서의 권고(stage 사이 인계가 bf16이라는 점, update 수와 loss 집계가 공식 코드와 다르다는 점)는 그대로 유효합니다.


## 10. 평가 방식 변경 (2026-11-13)

요청에 따라 평가의 생성 방식과 benchmark 목록을 바꿨습니다. 네 baseline(`R-Zero`, `R-Quest`, `R-Diverse`, `Vocab-Dropout`)의 `evaluate/`, `benchmarks/`는 같은 파일이므로 네 곳이 함께 바뀌었습니다. 10.1~10.3절과 10.7절은 GPU가 없는 컨테이너에서 한 작업이고, 10.4~10.6절과 10.8절은 2026-11-14에 4x B200에서 잰 것입니다.

### 10.1 무엇이 바뀌었나

| | 이전 | 지금 |
|---|---|---|
| benchmark | 7개 | 12개 (5개 추가) |
| 생성 | MATH-500, Minerva, OlympiadBench, GSM8K는 greedy. AMC23, AIME24, AIME25는 temperature 0.6으로 32개 | 전부 sampling. greedy였던 4개와 IMO-AnswerBench, BeyondAIME는 mean@16, 나머지는 mean@64 |
| temperature | 0 또는 0.6 | 1.0 |
| `top_p`, `top_k` | `top_p=1.0`을 명시 | 지정하지 않음 (vLLM 기본값) |
| 최대 생성 token | 4096 | 16384 |
| vLLM `max_model_len` | 8192 | 20480 (prompt 4096 + 응답 16384) |
| prompt | system에 지시문, user에 문제만 | 같음 |
| 채점 | 마지막 `\boxed{}` → `math_verify` → CoSineVerifier | 같음 (4.1절) |
| checkpoint당 응답 수 | 5,965 | 64,592 |

- benchmark 목록, benchmark별 k, temperature, token 상한은 `evaluate/benchmarks.py` 한 곳에 있습니다. `run_solver_eval.sh`는 목록을 여기서 읽고, `gen_eval_responses.py`는 sampling을 여기서 읽습니다.
- 학습 쪽은 건드리지 않았습니다. Solver rollout과 다수결 답의 4096 token 상한, `SOLVER_SAMPLING`(temperature 1.0, top_p 0.99)은 그대로입니다. 즉 평가는 학습 때보다 4배 긴 응답을 허용하고 `top_p`가 다릅니다.
- prompt는 `reward/prompts.py`의 `solver_chat` 그대로입니다. Qwen3-4B-Base tokenizer로 렌더링하면 `<|im_start|>system\nPlease reason step by step, and put your final answer within \boxed{}.<|im_end|>\n<|im_start|>user\n{문제}<|im_end|>\n<|im_start|>assistant\n`입니다.

### 10.2 benchmark

| benchmark | 문항 | k | 응답 수 | 출처 |
|---|---|---|---|---|
| GSM8K | 1,319 | 16 | 21,104 | 기존 |
| MATH-500 | 500 | 16 | 8,000 | 기존 |
| Minerva | 272 | 16 | 4,352 | 기존 |
| OlympiadBench | 674 | 16 | 10,784 | 기존 |
| IMO-AnswerBench v2 | 400 | 16 | 6,400 | `google-deepmind/superhuman`의 `imobench/answerbench_v2.csv` @ `955558a`, CC BY 4.0 |
| BeyondAIME | 100 | 16 | 1,600 | `ByteDance-Seed/BeyondAIME` @ `c705198`, CC0 1.0 |
| AMC23 | 40 | 64 | 2,560 | 기존 |
| AIME24 | 30 | 64 | 1,920 | 기존 |
| AIME25 | 30 | 64 | 1,920 | 기존 |
| AIME26 | 30 | 64 | 1,920 | `math-ai/aime26` @ `79037ae`, Apache-2.0 |
| HMMT Feb 2025 | 30 | 64 | 1,920 | `MathArena/hmmt_feb_2025` @ `6fdc427`, CC BY-NC-SA 4.0 |
| HMMT Feb 2026 | 33 | 64 | 2,112 | `MathArena/hmmt_feb_2026` @ `589a53f`, CC BY-NC-SA 4.0 |
| 합계 | 3,458 | | 64,592 | |

- 추가한 5개의 parquet은 `audit/tools/build_benchmarks.py`가 위 revision에서 만듭니다. 형식은 기존 7개와 같습니다(user 메시지 하나에 문제, `reward_model.ground_truth`에 정답). 문제와 정답은 원본 문자열에서 앞뒤 공백만 뗀 것입니다. 예외는 아래의 한 행입니다.
- **IMO-AnswerBench 원본 CSV의 한 행이 깨져 있어 고쳐서 넣었습니다.** `imo-bench-algebra-036`은 문제 칸을 닫는 따옴표가 빠져 있습니다. CSV로 읽으면 정답(`$Y(x)=A+\frac{B}{x}-x$`)이 문제 끝에 붙고, 분류 이름 `Algebra`가 정답 자리에 들어갑니다. 고정한 revision과 upstream `main` 모두 그렇습니다. 변환 도구가 빠진 따옴표를 넣어 읽고, 모든 행의 칸 수와 ID의 분류가 분류 칸과 같은지를 검사합니다. 원문에서 따옴표 수가 맞지 않는 행은 이 하나입니다. 처음 만든 parquet에는 깨진 행이 그대로 들어갔고, 제 대조가 같은 CSV 파서를 써서 놓쳤습니다. code review가 찾았습니다(10.7절).
- IMO-AnswerBench의 `imo-bench-number_theory-055`는 원본의 문제가 따옴표 문자 하나로 끝납니다(오타로 보입니다). 정답 칸은 정상이라 그대로 두었습니다.
- HMMT Feb 2026은 30문항이 아니라 33문항이고 전부 넣었습니다.
- HMMT Feb 2026의 32번은 문제 끝에 MathArena가 붙인 답 형식 안내("Output your answer as a comma-separated list … format you reply as \\boxed{0,1,2}")가 있습니다. user 메시지에 답 형식을 지시하는 문장이 들어가는 것은 제가 찾은 한 이 한 건이고, **원본 그대로 두기로 결정하셨습니다.**
- AIME26의 17번은 문제에 `[asy]` 그림 코드가 있습니다. 기존 AIME24(2문항), AIME25(5문항)와 같은 경우라 그대로 두었습니다.
- HMMT 두 개는 비상업·동일조건 라이선스입니다. repo는 지금 비공개입니다. 공개하게 되면 출처와 라이선스 표기가 필요합니다.
- 정답의 형태: AIME26과 BeyondAIME는 전부 정수입니다. HMMT는 절반쯤이 LaTeX 식입니다(2025는 30개 중 16개, 2026은 33개 중 17개). IMO-AnswerBench는 400개 중 173개가 정수가 아니고, 식, 함수, 집합, 그리고 "all $(c,v)$ for which …" 같은 서술이 있습니다.

### 10.3 CPU에서 확인한 것

| 확인한 것 | 방법 | 결과 |
|---|---|---|
| 추가한 parquet이 원본과 같은가 | 대조: 원본 파일을 따로 읽어 문제와 정답 전체 비교. IMO-AnswerBench는 CSV 파서 없이 원문에서 ID 400개와 행별 따옴표 수도 확인 | 593행 중 592행이 앞뒤 공백을 뗀 원본과 일치. 1행은 원본이 깨져 있어 고침(10.2절) |
| 변환이 재현되는가 | 실측: 도구를 두 번 실행 | 5개 파일의 sha256이 같음 |
| 가장 긴 prompt | 실측: Qwen3-4B-Base tokenizer로 12개 benchmark 전체 렌더링 | 1,281 token (OlympiadBench). 추가한 5개 중에서는 653 token (HMMT Feb 2025). `max_model_len`의 prompt 몫 4096 안에 듦 |
| `top_p`, `top_k`를 넘기지 않으면 무엇이 적용되는가 | 정독(설치된 vLLM 0.11.0) + 실측(`SamplingParams` 생성) | `top_p=1.0`, `top_k=0`, `min_p=0`, 각종 penalty 없음. 분포를 그대로 sampling |
| 모델의 `generation_config.json`이 끼어드는가 | 정독(`vllm/entrypoints/llm.py`) | `SamplingParams`를 넘기면 쓰이지 않음. Qwen3-4B-Base의 파일에는 `top_p`, `top_k`도 없음 |
| prompt와 응답이 `max_model_len`에 닿으면 | 정독(`vllm/v1/core/sched/utils.py`) | 그 자리에서 응답이 끝남. prompt가 4096 token을 넘는 benchmark가 추가되면 응답이 조용히 짧아지므로, 생성 전에 prompt 길이를 재서 넘으면 멈추게 함 |
| 모델의 context 한계 | 대조: `config.json` | `max_position_embeddings` 32768. 20480은 그 안 |
| 1단계가 새 benchmark의 정답 표기를 읽는가 | 실측: `audit/tools/measure_gold_rule_stage.py`, 결과 `audit/measurements/gold_rule_stage.json` | 아래 |
| 이전 방식의 응답을 새 방식으로 채점하는 일이 없는가 | 테스트 | `.eval_source`에 sampling 설정을 함께 적고, 다르면 생성 전에 멈춤 |

- **정답 표기.** IMO-AnswerBench의 정답 120개는 `$...$`로 싸여 있거나 마침표로 끝납니다(예: `$\left\lfloor \log_{2}a\right\rfloor +1$.`). 응답은 이런 포장 없이 box에 식만 넣을 것이므로, 포장을 벗긴 식을 답으로 넣어 `math_verify`가 받아들이는지 쟀습니다. 120개 중 119개를 받아들였고, 나머지 하나는 서술형 답(`All prime numbers, 1, 4, and 6.`)입니다. 기존 OlympiadBench의 정답도 같은 형태가 246개이고 246개 모두 받아들여집니다. 그래서 정답은 원본 그대로 두었습니다. (정답을 자기 자신과 비교하는 측정은 문자열이 같으면 항상 통과하므로 의미가 없어 쓰지 않았습니다.)
- **테스트.** `tests/test_benchmarks.py`(새 파일): benchmark 목록이 `benchmarks/data`의 parquet과 일치하는지, 문항 수, 모든 문항이 user 메시지 하나이고 지시문이 들어 있지 않은지, `SamplingParams`가 k, temperature 1.0, 16384 token이고 나머지가 vLLM 기본값인지 봅니다. `tests/test_eval_reuse.py`에 이전 방식의 응답 디렉터리를 거부하는 테스트를 더했습니다. 코드를 일부러 틀리게 고쳤을 때(sampling에 `top_p` 추가, stamp에서 설정 제거) 두 테스트가 실패하는 것을 확인했습니다. 네 baseline의 테스트 전체는 CPU에서 R-Zero 70개, R-Quest 104개(공식 checkout이 없어 skip 4개), R-Diverse 85개(skip 1개), Vocab-Dropout 78개(skip 1개)가 통과했습니다.

### 10.4 GPU에서 확인한 것 (2026-11-14)

4% smoke 두 번과 Qwen3-4B-Base 전체 평가를 code snapshot에서 돌렸습니다. 도구는 `audit/tools/measure_eval_responses.py`, 결과는 `audit/measurements/eval_responses_qwen3_4b_base.json`입니다.

| 항목 | 결과 |
|---|---|
| 실행 | 끝까지 돌았음. dataset 12개, sampling log 48줄이 모두 계획대로(`n=16` 또는 `64`, `temperature=1.0 max_tokens=16384`), 응답 수 = 문항 × k |
| 응답 길이 | 16384를 넘는 응답 0. 상한에 닿은 응답 1,731개(2.68%)이고 그중 정답 169개 |
| 메모리 | OOM 없음. KV cache는 100%까지 차고 preemption이 일어남(10.5절). vLLM 0.11은 preemption을 log에 남기지 않으므로 log로는 볼 수 없음 |
| `no_verdict` | 38건(0.06%) |
| box 없는 응답 | 17,510개(27.1%). 64,592개 전수 확인: 전부 `no_boxed`, 0점, 채점기 호출 없음, 분모에 포함. 내역은 `\boxed` 자체가 없음 14,384, 마지막 box가 빔 2,842, 닫히지 않음 176, `{`가 없음 106, `None` 2. 1,275개는 상한에 닿은 응답 |
| IMO-AnswerBench의 CoSineVerifier | 2단계가 통과시킨 응답 49개를 전부 읽음. **34개는 틀린 답을 통과시킨 것**(예: 정답 `$[-6,5]$`에 `3`, 정답 "m is prime or 1"에 `1, 2, 3`, 해 집합의 일부만 쓴 답). 이를 빼면 5.44% → 4.91%. 정답이 정수인 문항에서는 2단계 통과가 없음. 판단은 제가 읽은 것임 |
| 1단계의 부분 통과 3문항 | `algebra-038`, `number_theory-006`, `number_theory-014`의 응답 48개 중 1단계 통과 0. 이번에는 일어나지 않음 |
| Minerva "Subproblem" (F2) | 69문항 1,104개 응답: mean@16 16.85%(나머지 문항 21.77%), 상한 도달 4.08%(3.11%), 자기 subproblem을 이어 쓴 응답 363개(32.9%), 상한에 닿은 45개 중 정답 0. 현상은 남아 있으나 greedy 때처럼 대부분이 상한까지 가지는 않음 |
| 그 밖의 CoSineVerifier 통과 | Minerva 표본 45쌍 중 3쌍이 분명히 틀림(부호, sinh→sin, 항 추가), 대부분은 반올림·단위. GSM8K 표본 35쌍은 단위·표현 차이로 문제없음 |

이 과정에서 고친 것(학습과 평가 설정은 그대로):

- `gen_eval_responses.py`가 응답마다 engine의 `tokens`와 `finish_reason`을 기록합니다. `raw`를 다시 tokenize하면 길이가 달라집니다(3,712개 중 747개, 최대 +10,526 token).
- 같은 파일이 engine 통계를 켜고(`disable_log_stats=False`) dataset마다 누적 preemption 수를 찍습니다.
- `tests/test_tool_sandbox.py`가 `~/.bashrc`가 있다고 가정하던 것을 고쳤습니다.

### 10.5 비용 (측정)

Qwen3-4B-Base 한 checkpoint: **생성 5,974초, 채점 255초(verifier 기동 포함), 합쳐 약 104분.** 생성 token은 1.194억 개(응답당 평균 1,849)입니다. GSM8K가 42분, OlympiadBench 11.5분, MATH-500 9분, IMO-AnswerBench 8분, Minerva 7분, 나머지 7개가 각 2.5~3.5분입니다.

GPU 한 장에서 GSM8K의 1/8(요청 2,640개)을 engine 설정만 바꿔 쟀습니다(`audit/tools/measure_eval_throughput.py`, `audit/measurements/eval_throughput_qwen3_4b_base.json`).

| `max_num_seqs` | `gpu_memory_utilization` | KV cache (token) | token/s | preemption | 포화 구간 KV 평균 | KV 읽기 (token/s) |
|---|---|---|---|---|---|---|
| 1024 (기본값, 지금 설정) | 0.90 | 1,072,048 | 4,510 | 864 | 92.5% | 23.9M |
| 1024 | 0.97 | 1,162,960 | 4,536 | 782 | 92.4% | 23.8M |
| 512 | 0.90 | 1,092,144 | 4,443 | 1,509 | 89.7% | 23.5M |
| 256 | 0.90 | 1,102,176 | 4,394 | 567 | 80.1% | 23.4M |

- **병목은 KV cache를 읽는 속도입니다.** decoding은 step마다 실행 중인 응답의 context 전체를 읽습니다. cache가 찬 구간에서 처리량 × cache token 수 ÷ 실행 중 요청 수는 네 설정 모두 초당 2,340만~2,390만 token으로 같습니다. 그래서 처리량은 동시 실행 수와 무관하게 이 값을 평균 context 길이로 나눈 값이 됩니다.
- **engine 설정으로 줄일 수 있는 시간은 거의 없습니다.** 전체 평가가 읽어야 하는 양(4.61×10¹¹ token)을 이 속도로 나누면 4,887초이고, 실제 생성은 5,821초(1.19배)였습니다. 위 네 설정의 차이는 3% 안이고, `gpu_memory_utilization` 0.97은 OOM 없이 돌지만 +0.6%입니다. preemption이 3배가 돼도 처리량은 같았습니다. 설정은 그대로 두었습니다.
- **상한에 닿은 응답 2.68%가 token의 23.7%, KV 읽기의 51.1%입니다.** 읽는 양이 길이의 제곱에 비례하기 때문이고, 생성 시간의 절반가량이 여기에 쓰입니다.
- 채점 중 verifier의 KV cache 사용은 1.9% 이하라 병목이 아닙니다.
- CPU: engine 프로세스가 한 코어를 100% 쓰지만 GPU를 기다리는 시간이 포함되므로 병목의 근거가 아닙니다. 프로파일은 하지 않았습니다.
- 넣지 않은 것: 작은 dataset 7개는 가장 긴 응답 하나를 기다리느라 위 하한의 1.3~1.7배가 걸립니다. 12개를 한 번에 생성하면 최대 약 400초(7%)가 줄 수 있으나 재지 않았습니다.

### 10.6 Qwen3-4B-Base의 점수

2026-11-14, snapshot `eval_3dba5f7_wt1`. 원본은 `audit/measurements/eval_summary_qwen3_4b_base.json`입니다. 이전 방식의 점수와 그 파일들은 지웠고 git 기록(commit `40937ad`)에 남아 있습니다.

| benchmark | 응답 | mean@k (%) | `math_verify` 통과 | CoSineVerifier 통과 | box 없음 | verdict 없음 | 상한 도달 |
|---|---|---|---|---|---|---|---|
| GSM8K | 21,104 | 40.31 | 8,307 | 199 | 7,780 (36.9%) | 0 | 863 (4.09%) |
| MATH-500 | 8,000 | 40.98 | 3,231 | 47 | 1,722 (21.5%) | 7 | 175 (2.19%) |
| Minerva | 4,352 | 20.52 | 628 | 265 | 1,470 (33.8%) | 6 | 146 (3.35%) |
| OlympiadBench | 10,784 | 22.13 | 2,282 | 105 | 2,069 (19.2%) | 8 | 183 (1.70%) |
| IMO-AnswerBench | 6,400 | 5.44 | 299 | 49 | 1,427 (22.3%) | 12 | 133 (2.08%) |
| BeyondAIME | 1,600 | 2.12 | 33 | 1 | 322 (20.1%) | 0 | 28 (1.75%) |
| AMC23 | 2,560 | 24.65 | 626 | 5 | 489 (19.1%) | 0 | 42 (1.64%) |
| AIME24 | 1,920 | 4.95 | 95 | 0 | 446 (23.2%) | 2 | 32 (1.67%) |
| AIME25 | 1,920 | 2.71 | 52 | 0 | 470 (24.5%) | 0 | 31 (1.61%) |
| AIME26 | 1,920 | 3.33 | 64 | 0 | 449 (23.4%) | 0 | 32 (1.67%) |
| HMMT Feb 2025 | 1,920 | 0.52 | 9 | 1 | 419 (21.8%) | 3 | 32 (1.67%) |
| HMMT Feb 2026 | 2,112 | 1.42 | 26 | 4 | 447 (21.2%) | 0 | 34 (1.61%) |
| 합계 | 64,592 | | 15,652 | 676 | 17,510 (27.1%) | 38 | 1,731 (2.68%) |

box 없는 응답이 많은 것은 pretrained 모델을 `top_p` 없이 temperature 1.0으로 sampling한 결과이고(응답이 중간에 다른 글로 흘러감), 채점은 이를 오답으로 처리합니다(10.4절). `Qwen/Qwen3-4B-Instruct-2507`의 평가는 아직 돌리지 않았습니다(`TODO.md`).

### 10.7 code review

구현 뒤 별도 agent가 변경 전체를 읽고 CPU에서 검증했습니다.

| 지적 | 조치 |
|---|---|
| IMO-AnswerBench의 한 행이 깨진 원본 그대로 들어가, 정답이 문제에 노출되고 정답 칸에 `Algebra`가 들어감 | 고침. 변환 도구가 그 행을 고쳐 읽고 모든 행의 구조를 검사함(10.2절). parquet을 다시 만들어 네 baseline에 넣음. 바뀐 것은 그 한 행뿐임을 확인 |
| 1단계가 여러 부분으로 된 정답의 일부만으로 통과시키는 경우가 IMO-AnswerBench에 있음 | 재현함. 채점은 결정 사항이라 그대로 두고 10.4절에 적음 |
| 7.3절 seed 표의 "mean@32", `Vocab-Dropout/TODO.md`의 테스트 수, `TODO.md`의 log 경로(없는 디렉터리) | 고침 |

리뷰가 문제없다고 확인한 것: 네 사본의 일치, sampling(`generation_config`가 끼어들지 않음, `top_p`와 `top_k`가 기본값), prompt 길이와 context 한계, prompt 형태, `set -euo pipefail`에서의 shell 동작, 응답 재사용 검사, 옛 benchmark 목록이나 greedy가 남은 곳이 없음, parquet의 schema와 재현성, 응답 수가 늘어난 채점. 리뷰가 덧붙인 것: `.eval_source`는 모델, 표본, sampling 설정만 기록하므로 parquet 내용이나 prompt가 바뀐 뒤에 예전 `<out_dir>`를 다시 쓰면 걸러지지 않습니다. checkpoint마다 새 `<out_dir>`를 쓰는 규칙이 그대로 필요합니다.

### 10.8 결정이 필요한 것

평가 설정과 채점은 바꾸지 않았습니다. 아래는 측정값과 선택지입니다.

| 항목 | 측정 | 선택지 |
|---|---|---|
| 평가 시간 | checkpoint당 약 104분(기본 모델). 10 iteration × 4 baseline이면 약 69시간. 학습된 solver는 재지 않음 | 그대로 / 일부 iteration만 평가 / token 상한을 낮춤 |
| 상한에 닿는 응답 | 2.68%가 생성 시간의 약 절반. 그중 정답은 169개(전체 정답의 1.0%) | 그대로 / 상한을 낮춤(예: 8192) |
| IMO-AnswerBench의 2단계 | CoSineVerifier 통과 49개 중 34개가 틀린 통과(5.44% → 4.91%) | 그대로 / 이 benchmark는 1단계만 / 논문에 한계로 적음 |
| 마지막 box가 비었거나 깨진 응답 | 그중 329개(0.51%)는 앞쪽 box가 `math_verify`를 통과하는 답 | 그대로(마지막 box 규칙) / 마지막으로 온전한 box를 채점 |
| **sampling 설정** | 기본 모델 점수가 greedy의 절반 수준(아래) | 그대로 / `top_p`를 넣음(학습 rollout과 같은 0.99, 또는 0.95) / temperature를 낮춤 |

**이전 방식과의 차이.** prompt, stop token, 채점이 같고 생성 설정만 다릅니다. 이전 값은 git 기록(`40937ad` 이전)의 것이고 token 상한이 4096이었습니다.

| benchmark | 이전 방식 | 지금 (temperature 1.0, `top_p` 없음) | box 없는 응답 |
|---|---|---|---|
| GSM8K | 81.43 (greedy) | 40.31 | 10.2% → 36.9% |
| MATH-500 | 72.20 (greedy) | 40.98 | 6.2% → 21.5% |
| AMC23 | 42.97 (temperature 0.6) | 24.65 | 5.9% → 19.1% |
| AIME24 | 10.73 (temperature 0.6) | 4.95 | 15.5% → 23.2% |
| AIME25 | 7.50 (temperature 0.6) | 2.71 | 13.1% → 24.5% |

- 집계는 맞습니다. mean@k는 문항별 (정답 수)/k의 평균과 같습니다.
- 모델이 답을 모르는 것이 아니라 sample마다 무너집니다. 가장 많이 나온 답이 정답인 문항은 GSM8K 92.5%, MATH-500 78.8%이고 하나라도 정답인 문항은 97.7%, 89.8%인데, **k개가 전부 정답인 문항은 12개 benchmark 어디에도 없습니다.** 틀린 응답은 풀이 도중이나 직후에 무관한 글(여러 언어, 코드, 새로 지어낸 문제)로 흘러갑니다.
- 원인은 `top_p` 없는 temperature 1.0으로 봅니다(학습 rollout은 `top_p=0.99`). **설정별 값은 아직 재지 않았습니다**: `audit/tools/run_eval_sampling.sh`가 greedy, 0.6, 1.0+`top_p` 0.99, 지금 설정을 GPU 한 장씩에서 잽니다(`TODO.md` 1번).
