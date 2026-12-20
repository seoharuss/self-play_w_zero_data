# Valid 질문 500개: R-Zero majority vote

`Qwen/Qwen3-4B-Instruct-2507`으로 질문마다 10개 답을 생성하고, 기존 R-Zero의 CoSineVerifier 투표 결과를 저장한다. 입력은 `question_data/qwen35_27b_valid_questions.jsonl`이다. 문제 내용만 Solver에 전달하며 validity 근거나 생성기의 답은 prompt에 넣지 않는다.

```bash
cd /home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/majority_vote
bash run_majority_vote.sh
```

진입 작업스크립트는 하나다. 로그인에서 `r-self2`의 누락된 Pint와 모델을 준비하고 코드·입력을 고정한 뒤 **Slurm job 하나**를 제출한다. GPU 1장 / CPU 8 / RAM 128G / own / 4시간, compiler가 있는 NGC 이미지에서 같은 NAS Conda 환경을 사용한다. 실행 시간은 아직 측정하지 않았고 4시간은 초기 상한이다. worker는 패키지를 설치하거나 모델을 다운로드하지 않는다.

`296627`은 준비 전 직접 제출되어 Pint 누락으로 중단됐다. **2026-11-26 복구:** `r-self2`에 Pint 0.24.4, flexcache 0.3, flexparser 0.4, platformdirs 4.14.8 설치 완료, 기존 패키지 버전 변경 0개. 실제 sandbox Python·단위 변환과 `pip check`를 통과했다. 로그인 준비는 누락 시에만 Pint를 설치하며 기존 패키지는 constraints로 고정한다. CoSineVerifier는 기존 R-Zero 모델 cache를 우선 재사용하며, 없는 모델은 이 폴더의 `cache/huggingface/hub`에 준비한다. 두 모델의 실제 HF revision·경로를 실행별 `plan.json`에 고정한다. SHA로 받은 snapshot에 `refs/main`이 없어도 완료된 가중치를 offline에서 재사용한다. 공개 모델을 익명으로 다운로드할 수 있어야 한다.

두 모델과 Pint가 이미 준비되어 있으면 `sbatch run_majority_vote.sh`도 가능하다. 이 경로의 준비는 offline이며, 미준비 모델·의존성은 오류로 중단한다. 두 모델은 4B bf16이므로 GPU 1장에 각각 올리고, Solver 프로세스를 종료한 뒤 같은 GPU에 verifier를 올린다.

```bash
bash run_majority_vote.sh --dry-run             # 파일 생성·설치·다운로드·제출 없음
bash run_majority_vote.sh --out results/vote01  # 실행마다 새 폴더
bash run_majority_vote.sh --limit 2 --out results/smoke01  # 답은 여전히 질문당 10개
bash run_majority_vote.sh --resume /absolute/path/to/results/vote01
```

`--batch-size` 기본값은 질문 16개, `--seed`는 engine seed 0이다. 재개는 저장된 입력·모델·코드·패키지와 완료된 배치를 사용하고 설정 변경을 거부한다. 미완료 배치는 다시 생성한다. 원본처럼 SamplingParams의 개별 seed는 지정하지 않으므로 재개 및 배치 구성에 따른 bit 단위 동일성은 보장하지 않는다. 선점 시 완료된 원자적 배치는 보존하며 자동 재제출은 하지 않는다.

## 원본과 동일한 투표 설정

응답 상한은 `../run.sh`가 새 R-Zero 실행 snapshot에 적용하는 Solver 설정(2026-11-25, **12288 tokens**)과 맞춘다. Challenger의 상한은 8192이며 이 Solver 전용 실험에서는 사용하지 않는다. 기존 실행의 `--resume`은 저장 당시 코드·설정을 유지한다.

| 항목 | 설정 / 원본 |
|---|---|
| 메시지 | `reward/prompts.py:solver_chat()`와 `render()`, system instruction + question only |
| 답 sampling | 10개, temperature 1.0, top_p 0.99, top_k 비활성, 최대 12288 tokens, tokenizer EOS |
| 답 추출 | `answer_equiv.extract_boxed_content()`: 응답 전체의 마지막 `\boxed{}` |
| 군집 | `answer_equiv._cluster_one()` 직접 호출, 기존 대표와 순서대로 비교, 첫 최다 군집 선택 |
| 동치 비교 | 원본 `Verifier.equivalent()`, 양방향 모두 일치해야 같은 답 |
| verifier | CoSineVerifier-Tool-4B, greedy, 턴당 1024 tokens, 최대 5회 tool 호출 |
| verifier 도구 | 원본 Python·단위 변환 sandbox 및 시작 self-test |
| 파싱 실패 | 문자열 `"None"`으로 군집에 남음. 실제 빈 box 문자열과 구분 |

원본 `_same_answer()`의 동일 문자열·두 답에 `no `가 들어가는 shortcut과 정수 fast path도 그대로다. 동률은 먼저 등장한 대표가 이긴다. 이는 절반 초과 표를 얻는 strict majority가 아니라 최다 군집(plurality)이다.

질문 필터는 실제 빈 `\boxed{}` 문자열을 버린 뒤 비율을 계산한다. `majority_vote.share`와 `denominator`는 이 경로를 그대로 따른다. Challenger reward는 빈 문자열도 분모에 포함하므로 `challenger_share=count/10`도 함께 저장한다. box가 없어서 추출된 문자열 `"None"`은 두 경로 모두 투표 수에 포함된다. `rzero_filter_keep`는 원본 질문·답 heuristic과 [0.25,0.75] band를 통과하는지 표시하는 진단값이며, **500개 결과를 삭제하거나 선별하지 않는다.**

모델과 추론 환경은 baseline의 학습 중 Solver가 아닌 요청한 Instruct checkpoint와 `r-self2`(vLLM 0.34.0)다. bf16·TP1, prompt 4096 + response 12288의 context 16384를 명시하고, 긴 prompt는 자르지 않고 중단한다. 모델의 권장 sampling 대신 위 R-Zero 설정을 사용하고 `generation_config="vllm"`로 모델의 생성 기본값 간섭을 차단한다. 참고: [모델 카드](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), [vLLM SamplingParams](https://docs.vllm.ai/en/latest/api/vllm/sampling_params/).

## 출력

`results/<실행>/majority_vote.jsonl`은 질문마다 한 행, 전체 500행이다.

- 원본 `id`, `question`, validity·출처 정보.
- 실제 렌더링한 `prompt`, prompt token 수, solver 모델명.
- `samples`: 10개 원문 응답, `boxed_answer`, token 수, 종료 사유.
- `majority_vote`: `answer`, `count`, `share`, `denominator`, `challenger_share`, 누락·빈 box 수, 필터 진단값.

`responses.jsonl`과 `responses/`는 생성 결과, `votes/`는 완료된 투표 배치다. `plan.json`은 입력·소스 hash, HF revision, 패키지·sampling 설정을 보존한다. 모델별 로그는 `generation.log`, `verifier.log`, 제출 로그는 `majority-vote-<jobid>.log`다. `summary.json`은 최종 행 수·응답 수·필터 진단·출력 hash와 완료 표시다.

**정답 ground truth와 비교하지 않는다.** majority vote가 수학적으로 맞는지는 이후 별도 판정이 필요하다. 원래 질문 validity도 LLM 판정이며, 이 실행의 정답 인증으로 사용하지 않는다.

## CPU 검증

```bash
/home/nas_main/youngwoo/.miniconda3/envs/r-self2/bin/python -m pytest -q \
  R-Zero/inki-server/majority_vote/test_majority_vote.py -p no:cacheprovider
```

저장소 root에서 실행한다. R-Zero 투표와의 일치, 빈 box·파싱 실패·동률, 응답 10개 보존, snapshot 일치, 원문·설정 변경 거부, 완료된 배치 재사용, login GPU 거부, dry-run의 무변경을 검사한다. CPU 회귀 테스트 17개를 통과했다. 실제 GPU 실행 상태는 실행별 로그·summary.json에서 확인한다.

## 고유 답 후보를 보여주고 선택시키는 실험

```bash
cd /home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/majority_vote
bash run_candidate_choice.sh
# 준비만 미리 확인: bash run_candidate_choice.sh --dry-run
# 재개: bash run_candidate_choice.sh --resume /absolute/path/to/results/candidate_choice_...
```

기본 입력은 완료된 `results/qwen3_4b_instruct_20261126_fixed/majority_vote.jsonl`이다. 질문별 10개 응답의 `boxed_answer`를 **동일 문자열 기준**으로 중복 제거하며 수식 표기가 다른 문자열은 별도 후보로 남긴다. 추출 실패 `"None"`과 빈 문자열은 제외한다. 후보 순서는 질문 ID와 seed 20261126으로 섞고 A~J를 부여한다. 모델은 질문과 후보만 받으며, 출현 횟수·기존 majority 답·기존 풀이를 보지 않는다.

실행 모델은 이전과 같은 HF revision의 `Qwen/Qwen3-4B-Instruct-2507`, Conda는 `r-self2`다. 선택은 질문당 1회이며 기존 sampling(temperature 1.0, top_p 0.99, top_k 비활성, max_tokens 12288)을 유지한다. 바뀌는 것은 후보 선택 prompt와 응답 수다. 모델은 풀이 뒤 `<choice>A</choice>`처럼 후보 label을 출력한다. 누락·복수 tag·범위 밖 label은 선택 실패로 기록하며, 비교 가능한 문제의 분모에 남긴다. 후보가 1개여도 실제로 모델에 질의한다.

500개 중 후보 1개 215문제, 복수 후보 285문제다. 이전 majority가 추출 실패인 7문제는 선택 결과를 보존하되 일치율 비교에서 제외하므로 전체 비교 분모는 493이다. `summary.json`은 전체·단일 후보·복수 후보별 분모와 일치율을 따로 제공한다. `exact_agreement`는 문자열 일치, `rzero_equivalent_agreement`는 이전 실행의 frozen R-Zero `_same_answer`·양방향 CoSineVerifier 판정이다. 이 수치는 정답률이 아니다.

한 작업스크립트가 코드·입력·모델 revision을 고정하고 GPU 1장 / CPU 8 / RAM 128G / own / 2시간 상한의 job 하나를 제출한다. Solver 종료 후 동일 GPU에 verifier를 올린다. 패키지 설치와 다운로드는 없으며 준비된 cache를 사용한다. `--source <완료된 majority 실행 폴더>`, `--out <새 폴더>`, `--limit`, `--batch-size`, `--order-seed`를 지원한다. 완료 배치는 원자적으로 저장하고 재개 시 재사용한다. 미완료 stochastic 배치의 동일 응답 재현은 보장하지 않는다.

출력은 `results/candidate_choice_<UTC>/`에 저장한다.

- `unique_answers.jsonl`: 질문과 중복 제거·순서 섞기 후 후보 목록. 투표 정보 없음.
- `references.jsonl`: 기존 majority와 비교 가능 여부. 선택 모델에는 전달하지 않음.
- `selection_responses.jsonl`: 선택 prompt, 원문 응답, 선택 label·답, token 수·종료 사유.
- `candidate_choice.jsonl`: 위 선택 결과와 기존 majority, 문자열·동치 일치 여부를 합친 질문별 결과.
- `summary.json`: 전체·단일 후보·복수 후보의 일치 수/분모/비율, 선택 실패와 verifier 통계.
- `plan.json`, `source/`: 입력·소스 hash, prompt, 모델·패키지·sampling 설정과 실행 코드.

CPU 검증: `python -m pytest -q R-Zero/inki-server/majority_vote/test_candidate_choice.py -p no:cacheprovider`. 제출 로그는 `candidate-choice-<jobid>.log`, 모델 로그는 실행 폴더의 `generation.log`, `verifier.log`다.

2026-11-26 제출: job **298080**, `results/candidate_choice_qwen3_4b_instruct_20261126T045714Z/`. 기존·신규 CPU 검증 합계 29개 통과, 실제 tokenizer 입력 최대 1166 tokens, 모델 cache·원본 hash·verifier sandbox 점검 통과(`preflight.json`).

### HTML 분석 보고서

`results/candidate_choice_qwen3_4b_instruct_20261126T045714Z/report.html`을 브라우저에서 연다. **기본 화면은 전체 500문제의 `R-Zero majority vote / Model answer / GPT answer` 세 답 비교**다. Model answer는 Qwen이 후보 중 1회 선택한 답이며 GPT는 질문만 보고 1회 풀었다. 답별 출현 횟수는 질문 상세의 접힌 ‘투표 상세 보기’에 따로 두고, 분석과 검증도 선택적으로 펼친다. 검색·차이 필터·페이지 이동·CSV 저장을 지원하는 오프라인 단일 파일이다. 로컬에는 갱신된 `report.html` 하나만 다시 복사하면 된다.

전체 500문제 기준: majority↔Model 같은 답 356 / 다른 답 130 / 비교 어려움 14, majority↔GPT 293 / 198 / 9, Model↔GPT 288 / 203 / 9. 각 합계는 500이다. **130은 실험 문제 수가 아니라 majority와 Model의 답이 다른 하위 집단 크기**다. 답 선택/추출 실패와 판정문 누락은 비교 어려움으로 남겨 행을 삭제하지 않는다. 이전 상세 화면은 `report_detailed_analysis.html`, GPT 추가 전 화면은 `report_before_gpt.html`에 보존했고 검증 기록은 `report_validation.json`이다.

**보고서 핵심 조건은 `majority ≠ Model answer = GPT answer`**다. 전체 **15/500=3.00%**, majority↔Model 불일치 집단에서는 15/130=11.54%다. 이 중 학습 필터 통과는 11개(학습 후보 전체 159개 중 6.92%). `analyze_target_cases.py`로 이 15개를 모두 직접 확인해 **14개에서 Qwen/GPT 정답·majority 오답**을 확인했다. 나머지 1개(s1-q00029)는 초안과 수정 정의가 섞여 있어 최종 수정 정의 기준으로만 확인했으며 valid 문제의 확정 반례 수에서는 보류한다. 명확한 valid 반례 중 학습 필터 통과는 10개다. 이는 조건의 관찰 빈도이며 전체 majority 오답률이나 실제 재학습 성능 저하율은 아니다. 핵심 수치·전용 필터는 맨 위에, 기본 문제 목록은 500개 전체로 유지했다.

결과는 `results/gpt_reference_analysis_20261126T094523Z/target_condition_analysis.json`, 검증은 `target_validation.json`에 저장했다. 15개 사례의 검증 코드를 별도로 재실행했고 추가 GPT 호출은 없다. 보고서 재생성 전 목표 사례 분석 갱신이 필요하면 `python R-Zero/inki-server/majority_vote/analyze_target_cases.py`를 실행한다.

```bash
/home/nas_main/youngwoo/.miniconda3/envs/r-self2/bin/python \
  R-Zero/inki-server/majority_vote/build_candidate_choice_report.py
```

`--run <후보 선택 실행 폴더>`, `--gpt-analysis <동치 비교 실행 폴더>`, `--out <HTML 파일>`을 지원한다. 기본 HTML 서식은 `simple_answer_report.html`이다. 보고서 생성 자체는 GPU/API 추론을 수행하지 않고 검증된 결과를 읽는다.

GPT 비교는 `gpt_comparison.py` / `run_gpt_comparison.sh`로 기존 frozen R-Zero `_same_answer`와 양방향 CoSineVerifier를 사용했다. job **298533** 완료, `results/gpt_reference_analysis_20261126T094523Z/`에 입력/소스 hash·전체 비교·verifier 통계를 저장했다. 추가 OpenAI 호출은 0회다. 판정문 누락은 확정 불일치와 분리했다. 비교 로직 CPU 테스트 5개 통과.

분석 결과: 학습 필터 통과 159문제 중 GPT와 비교 판정이 완료된 158개에서 **121개 불일치**(GPT 기준이며 실제 오답률 아님). 기존 Qwen 두 방식 불일치 130개는 GPT가 선택 답만 지지 15 / majority만 지지 19 / 둘 다 다름 95 / 불완전 1이다. 전체 동일 483문제의 GPT 일치 수는 majority 293 / 후보 선택 288로, 후보 선택 방식의 우월성은 확인되지 않았다.

`audit_gpt_disagreements.py`는 학습 필터 통과·majority/GPT 정수 불일치 31개 중 원본 순서의 처음 10개를 전수 계산한다. **majority 오답 10개, 그중 정답이 기존 10개 응답에 있던 경우 5개**, 6표 이상 오답 4개를 확인했다. 학습 후보 159개 중 최소 10개(6.29%)의 오답 학습 답 존재를 확인한 하한이며, 비무작위 표본의 전체 오답률 추정이 아니다. GPT도 회문 문제에서 24를 냈지만 실제 답은 25였다. `manual_audit.json`에 각 검증 코드·증거를, `report_analysis.json`에 한국어 해석·한계를 저장했다.

이 자료는 valid 문제에서도 오답 보상 신호가 만들어질 수 있음을 보인다. 실제 학습 성능 저하의 인과 효과는 GRPO 학습 대조 실험으로 측정하지 않았다. baseline 학습 코드·규칙은 변경하지 않았다.

## OpenAI API로 500문제 풀기

`api_solver.py`와 `run_api_solver.sh`는 동일한 `question_data/qwen35_27b_valid_questions.jsonl` 500문제를 OpenAI **Responses API**에 독립적으로 보내 문제당 응답 하나를 저장한다. `instructions`는 기존 Solver의 step-by-step + 최종 `\boxed{}` 지시이고, `input`에는 질문 원문만 들어간다. 기존 답·후보·majority·validity 근거는 보내지 않으며 정답 비교나 투표도 수행하지 않는다.

작업스크립트 상단의 `API_MODEL`을 바꾸면 모델을 바꿀 수 있다. 현재 스크립트 설정은 `gpt-6.1-terra`, `API_REASONING_EFFORT=medium`, `API_MAX_OUTPUT_TOKENS=12288`, 동시 요청 8개다. Responses API의 출력 상한은 reasoning token도 포함한다. temperature와 top_p는 기본적으로 보내지 않으며 `service_tier=default`(Standard)를 명시한다. reasoning 인자를 받지 않는 모델로 바꾸면 `API_REASONING_EFFORT=""`로 설정한다. 모델별 미지원 인자는 조용히 제거하지 않고 API 오류로 기록한다.

기본 자격 증명은 **`/home/nas_main/youngwoo/home/inki/openai_api/api_key` 파일**이다. 파일에는 key 값만 한 줄로 저장하며 스크립트 상단의 `API_KEY_FILE`에서 경로를 바꾼다. 파일은 shell로 source하지 않고 Python이 평문 key로 읽는다. 코드·snapshot·로그에는 key 값을 저장하지 않으며 Slurm에도 파일 경로만 전달한다. key 파일 권한은 600이다. 기존 `r-self2`의 OpenAI SDK 3.57.0을 사용하므로 추가 패키지 설치는 필요하지 않았다.

```bash
cd /home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/majority_vote
bash run_api_solver.sh --dry-run    # key 없이 가능; API 호출·파일 생성·제출 없음
```

아래 명령은 사용자가 실제 실행하기로 했을 때만 사용한다. 첫 번째 실행 경로는 코드·질문·설정을 고정한 후 **CPU job 하나**를 제출한다. GPU를 요청하지 않으며 CPU 2 / RAM 4G / own / 초기 8시간 상한이다. 패키지 설치와 모델 다운로드는 없다.

```bash
bash run_api_solver.sh --smoke  # 첫 질문 1개, 동시 요청 1개, 재시도 0회, 20분 제한
API_MODEL=gpt-6.1-terra bash run_api_solver.sh --out results/api_solver_openai01  # 전체 500문제
# 중단·HTTP 오류 후 동일 입력/설정으로 재개:
bash run_api_solver.sh --resume /absolute/path/to/results/api_solver_openai01
```

파일 방식은 `--export=API_KEY_FILE`로 경로만 전달하며, 기본 경로를 사용할 때 직접 `sbatch run_api_solver.sh`도 가능하다. 환경변수 방식을 원하면 `OPENAI_API_KEY`를 export하고 `API_KEY_FILE="" bash run_api_solver.sh`로 실행한다. 이 경우에는 해당 환경변수만 선택적으로 작업에 전달한다. worker가 OpenAI API에 HTTPS로 연결할 수 있어야 한다. 전체 500문제는 사용자가 별도로 실행할 때만 호출한다.

출력은 `results/api_solver_<모델>_<UTC>/` 또는 지정한 `--out`에 저장한다.

- `api_answers.jsonl`: 입력 순서대로 질문별 한 행. `response` 풀이 원문, 마지막 box의 `boxed_answer`, 요청/응답 모델명, API status·ID, usage, 시도 수. HTTP 오류·미시도 문제도 상태를 표시해 남긴다.
- `responses/000000.json`: 받은 API 응답의 즉시 저장 checkpoint. 실제 요청과 API 원본 JSON을 포함한다.
- `errors/`: 인증/HTTP/통신 오류. key 값은 제거한다.
- `summary.json`: 수신된 응답 수, completed/incomplete·box 추출 상태, input/output/cached/reasoning token 사용량. 정답률이 아니다.
- `plan.json`, `questions.jsonl`, `source/`: 모델·요청 설정, 입력·코드 hash, SDK 버전, 실행 코드. key 값은 저장하지 않는다.

429·5xx·일시적 통신 오류는 기본 최대 4회 재시도한다. 인증·모델/요청 설정 오류는 후속 요청을 중단한다. 재개 시 받은 응답은 incomplete·box 누락인 경우에도 다시 호출하지 않고, 응답이 저장되지 않은 문제만 호출한다. 응답 저장 전에 연결이 끊긴 요청은 서버에서 처리됐더라도 재요청될 수 있다. SIGTERM은 새 요청을 멈추며, 완료된 checkpoint를 보존한다.

CPU 검증: `python -m pytest -q R-Zero/inki-server/majority_vote/test_api_solver.py -p no:cacheprovider`. 실제 OpenAI 요청 없이 로컬 mock HTTP 서버와 설치된 SDK로 key 파일·snapshot 비노출·1문제 smoke 제한을 포함한 17개 검증을 통과했다.

2026-11-26 실제 smoke: job **298438**, **COMPLETED / 0:0 / 55초**, `results/api_solver_smoke_gpt61_20261126T0825Z/`. `gpt-6.1-terra` Standard로 첫 질문 1회 호출·답 추출 성공. 입력 136 / 출력 1537 tokens(그중 reasoning 1022), cached/cache-write 0. [공식 모델 단가](https://developers.openai.com/api/docs/models/gpt-6.1-terra)의 입력 $1 / 출력 $5 per 1M tokens로 **$0.007821 추정**(`cost_estimate.json`). 계정 credit 차감액은 직접 조회하지 않았다. 동일 사용량을 500배 하면 $3.9105이며, 실제 전체 비용은 문제별 응답 길이에 따라 달라진다. 500문제 실행은 별도로 승인받은 뒤 진행한다.

2026-11-26 사용자 승인 후 전체 500문제 제출: job **298472**, `results/api_solver_gpt-6.1-terra_20261126T085919Z/`. smoke와 동일한 모델·요청 설정, 동시 요청 8개, 일시 오류 재시도 최대 4회. `submission.json`과 `preflight.json`에 제출·입력/코드 검증을 기록했다. 실행 중 응답은 `responses/`, 최종 결과는 `api_answers.jsonl`과 `summary.json`에서 확인한다.
