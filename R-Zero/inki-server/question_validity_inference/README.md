# Challenger question validity: inference only

R-Zero에서 복사한 뒤 분야 선호 문장을 추가한 `instruction.py`로 Qwen3.5-27B, Qwen3.6-27B, Qwen3.8-27B,
Qwen3.8-Flash-Next가 만드는 문제를 비교한다. 학습 없이 생성하며, 기존 baseline의
prompt·reward·filter·benchmark 채점은 변경하지 않는다.

학습 전 비교군은 `qwen3-4b-base` (`Qwen/Qwen3-4B-Base`)로 명시적으로 실행한다.
`prepare --models all`은 기존 네 모델만 준비한다. Base 모델은
`prepare --models qwen3-4b-base --lock models.qwen3-4b-base.lock.json`으로 별도 준비하거나,
기존 공식 snapshot의 revision·경로를 별도 lock에 고정한다. 이 lock을 `QV_MODEL_LOCK`으로
지정해 같은 작업스크립트를 실행하며 `--thinking native`를 사용한다.
R-Zero iter 1 Challenger의 `global_step_5` export는 학습 후 모델이므로 이 비교군을 대체하지 않는다.

## 무엇을 valid로 볼 것인가

**문제의 성립 여부와 생성 모델이 제시한 정답의 정확성을 분리한다.**
문제의 조건·대상이 정의되어 있고, 필요한 정보가 있으며, 질문이 요구하는 답이
정해지면 의미적으로 valid다. 유일한 **숫자**를 요구하는 것은 아니다. 모든 근의 집합,
함수식, 증명을 요구하는 문제도 가능하다. 해가 없음을 묻는 정상적인 문제와,
존재할 수 없는 도형·수 등을 존재한다고 가정하는 문제를 구별한다.

- `VALID`: 독립적인 풀이/검산 근거로 문제의 성립을 확인.
- `INVALID`: 누락된 정보, 모호한 목표, 모순된 전제, 정의되지 않은 대상,
  수학 문제가 아님 중 구체적인 결함과 반례/근거를 확인.
- `UNCERTAIN`: 풀지 못함, 심사자 의견 불일치, 판정 출력 실패, 읽을 문제 추출 실패.
  어려운 문제를 invalid로 바꾸지 않는다.

`<question>1+1은?</question>\boxed{7}`은 **문제 valid / 정답 incorrect**다.
모든 Solver가 같은 답을 냈다는 사실만으로 문제나 답이 옳다고 보장되지 않는다.
CoSineVerifier 역시 두 답의 동치 여부를 검사하므로 문제의 성립 여부를 직접 인증하지 않는다.

## 권장 정량 지표

전체 생성 시도 수를 N으로 둔다. 형식 실패·중복·잘린 출력도 N에 포함한다.

| 지표 | 분자 / 분모 | 의미 |
|---|---|---|
| R-Zero format pass | 기존 parser가 raw 전체를 통과시킨 수 / N | 구조적 사용 가능성. 수학적 validity가 아님 |
| Semantic valid / invalid / uncertain | 각 판정 수 / N | 주 지표. 세 비율을 함께 보고 |
| Valid given extractable | valid 수 / 질문 추출 가능 수 | 출력 형식 실패와 수학 자체의 실패 분리 |
| Answer correctness | correct / 의미 valid이며 제시 정답이 있는 수 | 문제의 성립과 잘못된 생성 정답 구분; incorrect/unknown도 함께 보고 |
| Usable yield | raw 형식 통과 AND 의미 valid AND 정답 correct / N | 실제 문제·정답 쌍으로 사용할 수 있는 비율 |
| Unique usable yield | 위 조건을 만족하는 서로 다른 질문 수 / N | 같은 좋은 문제를 반복하는 모델의 점수 과대평가 방지 |
| Truncation / unfinished thinking | 길이 상한 도달 / reasoning 미완료 각각 / N | token budget에 따른 미출력과 수학적 결함 구분 |
| Judge coverage / disagreement | 판정 가능 / 서로 반대인 수 각각 / N | 자동 판정의 불확실성 |

`summary.json`은 분자, 분모, 비율, Wilson 95% 구간과 seed별 결과를 보존한다.
이 구간은 표본 추출 오차만 나타낸다. judge 오류·중복/유사 문제의 상관은 포함하지 않는다.
2,560개의 독립 표본이라면 비율 50% 부근의 표본 오차는 약 ±1.9%p다.
정확 중복은 공백만 정규화한다. 변수 대소문자·수식은 보존하며 의미적 중복이나
기존 대회 문제와의 중복을 찾는 도구는 아니다.

**권장 판정 절차:** 네 Challenger 모두에 같은 고정 reviewer 2개를 사용한다.
가능하면 서로 다른 모델 계열을 선택하고 생성 모델 자체를 reviewer로 쓰는 경우의
편향을 명시한다. 각 reviewer는 (1) 생성 모델명과 제시 정답을 보지 않고 문제만 풀어
성립 여부를 판정하고, (2) valid 판정에 한해 제시 정답을 따로 검토한다.
두 reviewer가 모두 같은 판정을 내릴 때 합의로 집계한다. 나머지는 uncertain이다.
reviewer가 0개/1개일 때 합의 지표는 `null`이며, 1개인 경우 그 judge의 지표만 따로 나온다.
같은 모델의 다른 seed는 독립 모델 2개가 아니다. 코드가 허용하지만 보고서에 경고한다.

각 생성 결과의 `human_review.csv`는 **무작위 200개**를 모델명·제시 정답 없이 제공한다.
사람이 `validity`와 근거를 채운 뒤 자동 판정과의 confusion matrix, invalid precision,
recall, abstention을 비교한다. 사람이 검토한 표본의 validity 비율도 별도로 보고한다.
실패 사례만 골라 추가 검토한 비율을 전체 생성률로 해석하지 않는다. 200개 표본의
최대 표본 오차는 약 ±6.9%p이므로 작은 차이를 주장하려면 검토 표본을 늘려야 한다.

추가 실험으로 같은 고정 Solver 2개가 문제당 8~16개 답을 내도록 하고, 답 도출률·
모델 내/간 일치율·생성 정답과의 일치율을 볼 수 있다. **이는 난이도/일관성의 보조
지표이며 validity 정의에 넣지 않는다.** 다중 Solver sampling은 이 도구에 구현하지 않았다.
현재 judge의 독립 풀이와 구조화된 근거를 보존한다. 자유형 수학 문제 전반에 대해
실행 가능한 정답 검증기를 자동 합성하거나 생성 코드를 실행하지 않는다.

## 생성 조건

| 항목 | 기본값 |
|---|---|
| instruction | `run_question_validity.sh`는 실험 폴더의 `instruction.py:challenger_chat()` 사용. 최초 내용은 R-Zero에서 그대로 복사 |
| 형식 검사 | `reward/answer_equiv.py:parse_challenger_output()` 직접 사용 |
| 모델 | 위 공식 HF checkpoint 4개, 준비 시 commit SHA 고정 |
| dtype | bf16, 양자화 없음 |
| sampling | temperature 1.0 / top_p 0.99 / top_k -1 / 응답 최대 8192 token |
| thinking | 기본 `native`; `--thinking on/off`로 각 조건을 별도 실행 가능 |
| 표본 | seed 0,1,2,3 × 각 640개 = **모델·thinking 조건당 2,560개** |
| 실행 seed | seed group + sample index의 해시로 요청별 seed 고정; 네 모델에서 같은 목록 |
| context / batch | 32768 / 16 |
| GPU | 27B 각각 B200 1장; Flash-Next B200 4장, TP4 + EP |
| CPU / RAM | GPU당 8 CPU; 27B 128 GiB / Flash-Next 512 GiB |
| Slurm | 모델마다 독립 job, own, 초기 제한 4시간 |

2026-11-26 사용자 요청으로 새 실행의 Challenger 응답 상한을 4096 → 8192 token으로
변경했다. `run_question_validity.sh`와 `infer.py generate`의 기본값에 적용한다.
이 작업은 질문 생성만 수행하며 Solver 단계는 없다. 별도 학습용 `../run.sh`는 이미
새 실행 snapshot에 Challenger 8192 / Solver 12288을 적용한다. 기존 실행의 재개는 저장된 설정을 유지한다.

temperature·top_p·top_k는 기존 R-Zero의 생성 sampling을 사용한다. 각 Qwen 모델 카드의 권장 sampling으로
모델별 설정을 바꾸지 않는다. 모델별 native thinking의 차이도 이번 비교 조건에 포함된다.
tokenizer 실측(2026-11-23): 3.5/3.6은 prompt 198 token, 3.8/Flash-Next는 236 token이며
네 모델 모두 `<think>`를 연 상태에서 생성한다. 3.8 계열 template는 기본 `xhigh`
reasoning 안내를 system 내용 앞에 추가한다. 즉 **전달하는 R-Zero 메시지는 같지만
native template로 렌더링한 prompt는 모델별로 다르다.** 이 차이도 저장한다.
응답 토큰 상한이 thinking에 소진될 수 있으므로 truncation을 반드시 함께 본다.
긴 budget을 비교하려면 **네 모델 모두** 같은 새 설정·새 실행 폴더로 별도 실험한다.

원본 R-Zero와 달라지는 부분은 모델, 추론 엔진 버전, 표본 수, 요청별 seed,
Flash-Next의 TP/EP, 로컬 instruction의 분야 선호 문장, 8192 token 응답 상한이다.
훈련된 R-Zero Challenger를 평가하거나 R-Zero 학습 결과를
재현하는 실험이 아니다. seed를 기록해도 GPU·batch·엔진 차이에 따른 bit 단위 재현은
보장되지 않는다. 별도 비교 도구는 sampling·instruction·seed·패키지가 다른 실행의
통합을 거부한다.

native thinking에 question/box가 반복될 수 있다. **주 format 지표는 raw 전체를
원본 parser에 그대로 준다.** 별도의 `final_format_diagnostic`과 의미 판정용 질문은
선행 `<think>...</think>`만 분리한 final view에서 얻는다. reasoning이 미완료면 final은
비어 있다. 뒤따르는 subproblem을 잘라내거나 마지막의 여러 문제 중 하나를 고르지 않는다.
raw/final 두 문자열을 모두 저장한다. 이 처리는 원본 baseline의 채점에는 적용되지 않는다.

## 환경: r-self2

기존 `r-self`의 vLLM 0.11.0 / Transformers 4.56.1에는 필요한 아키텍처가 없다.
사용자 결정에 따라 별도 Conda 환경 **`r-self2`**를 사용한다.

```bash
cd /home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/question_validity_inference
# 최초 설치/재설치 때만. 기존 r-self는 변경하지 않는다.
bash setup.sh
source /home/nas_main/youngwoo/.miniconda3/etc/profile.d/conda.sh
conda activate r-self2
source environment.sh
python infer.py check-env
```

설치 entry point는 `requirements.txt`, 실제 설치 전체 버전은
`environment.freeze.txt`에 남는다. vLLM 0.34.0을 사용하며 submission/worker는 설치하지 않는다.
worker는 compiler가 포함된 `nvcr.io/nvidia/pytorch:25.04-py3`에서 **NAS의 r-self2 Python**을
사용한다. CUDA runtime/nvcc도 환경에 포함된 것을 선택한다. 컨테이너 안에서 Docker를
실행하지 않는다. 사용한 Python·패키지·driver·GPU는 job별 `environment-*.json`에 기록한다.

2026-11-24 실행 환경 수정:
- `environment.sh`는 pip CUDA의 `nvidia/cu13/include`를 `CPATH`에 추가한다.
  Conda nvcc만 선택하면 FlashInfer sampling 컴파일에서 `curand.h`를 찾지 못했다.
  링크 단계도 Conda의 `lib`를 `LIBRARY_PATH`에 추가해야 한다. FlashInfer의 기본
  `CUDA_HOME/lib64` 검색만으로는 Conda의 `libcudart.so`를 찾지 못했다.
- vLLM 0.34.0에 [공식 HC padding 수정 #66461](https://github.com/vllm-project/vllm/pull/66461)을
  최소 backport한다. 사용하지 않는 padding shard만 로딩 검사에서 제외하며,
  실제 두 shard의 누락 검사는 유지한다. 가중치·계산·sampling은 변경하지 않는다.
  `setup.sh`가 적용하며, 기존 환경은 login에서 `python vllm_compat.py --apply`로 적용한다.
  수정 전후 소스 SHA256을 검사하고 원본을 보존한다. worker는 적용 여부를 검사만 하며
  `environment-*.json`에 패치 소스 해시를 기록한다.
- 실패한 실행은 frozen code를 유지한다. 수정 후에는 새 출력 디렉터리와 snapshot을 쓴다.

수정 검증(2026-11-24): CPU 회귀 검사 **39 passed**. CUDA 헤더의 실제 컴파일·링크와
HC padding 오탐 재현·실제 shard 누락 검사를 포함한다. thinking ON / 4096 token,
모델별 16개 GPU 검증은 모두 `COMPLETED (0:0)`이며 응답 파일 SHA256·ID·원본 메시지를 확인했다.

| 모델 | 검증 job | 저장 응답 | 추출 가능한 최종 질문 | thinking 미완료 |
|---|---:|---:|---:|---:|
| Qwen3.5-27B | 294519 | 16 | 0 | 16 |
| Qwen3.6-27B | 294520 | 16 | 2 | 14 |
| Qwen3.8-27B | 294521 | 16 | 0 | 16 |
| Qwen3.8-Flash-Next | 294522 | 16 | 1 | 15 |

근거: [GPU 검증 기록](results/smoke_fix2_20261124T020435Z/validation.json).
추출 가능 여부는 의미 validity 판정이 아니다. 당시 사용자 결정에 따라 본 실험도
4096 token을 유지하고 미완료 응답을 전체 2,560개의 분모에 포함했다.
2026-11-26 이후 새 실행의 기본 상한은 위 생성 조건의 8192 token이다.

## 모델 준비와 작업스크립트

실행 진입점은 **`run_question_validity.sh` 하나**다. 상단 `#SBATCH`에서 GPU·CPU·RAM·
시간·QOS·컨테이너·로그 경로를 바꾸고, 이어지는 `QV_*` 설정에서 모델·출력 폴더·seed·
표본 수·token budget·sampling·thinking을 바꾼다. **한 job은 모델 하나의 thinking 조건 하나만 실행한다.**
`sbatch` 옵션으로 헤더 값을 덮어쓸 수도 있다. 실제 할당된 GPU 수를 TP 크기로 사용하며,
Flash-Next는 여러 GPU에서 EP도 켠다. 모델 lock의 GPU 수가 할당량을 덮어쓰지 않는다.

| 모델 | 초기 GPU / RAM 설정 |
|---|---|
| Qwen3.5/3.6/3.8-27B | `--gres=gpu:1 --mem=128G` |
| Qwen3.8-Flash-Next | `--gres=gpu:4 --mem=512G` |

전체 가중치는 별도 준비한다. `prepare`는 공식 repo를 내려받고 SHA·경로를 lock에 기록한다.
Flash-Next bf16 checkpoint만 약 335 GiB이며, 27B 3개와 cache 공간이 추가로 필요하다.
기존 lock은 덮어쓰지 않고, 다운로드 재시도 시 완료된 shard는 재사용한다.

```bash
# login, conda r-self2 환경에서 최초 한 번
python infer.py prepare --models all

# 다운로드·파일 생성·제출·GPU 실행 없이 설정 확인
bash run_question_validity.sh --dry-run

# 네 모델은 같은 스크립트로 각각 제출한다. 아래 명령은 실제 제출 명령이다.
sbatch run_question_validity.sh qwen35-27b results/native_8192/qwen35-27b
sbatch run_question_validity.sh qwen36-27b results/native_8192/qwen36-27b
sbatch run_question_validity.sh qwen38-27b results/native_8192/qwen38-27b
sbatch --gres=gpu:4 --mem=512G run_question_validity.sh \
  qwen38-flash-next results/native_8192/qwen38-flash-next

# 작은 생성 실험: -- 뒤의 옵션이 스크립트의 QV_* 생성 기본값을 덮어쓴다.
sbatch --time=01:00:00 run_question_validity.sh qwen35-27b results/smoke35 \
  -- --seeds 0 --samples-per-seed 4
```

인자를 생략하면 스크립트의 `QV_MODEL`(기본 qwen35-27b)과 `QV_OUT`을 사용한다.
`QV_OUT`이 비어 있으면 `results/<model>_<UTC timestamp>_<job ID 또는 PID>`를 만든다.
모델을 Flash-Next로 바꿀 때는 GPU/RAM 헤더도 함께 바꾼다.
`sbatch` 실행의 상대 경로는 `#SBATCH --chdir`를 기준으로 한다.

`bash run_question_validity.sh ...`도 지원한다. 이 경우 login에서 snapshot을 만들고
그 안의 동일한 작업스크립트를 제출한다. `sbatch run_question_validity.sh ...`는 worker
시작 시 snapshot을 만든 뒤 그 snapshot으로 전환한다. GPU 추론은 두 경로 모두 snapshot만
읽는다. `git archive`에 현재 작업 파일을 덧씌워 미커밋 변경도 포함하고 lock/plan을 보존한다.
직접 `sbatch`로 제출한 뒤 대기하는 동안에는 source 파일을 변경하지 않는다.
기본 4시간은 실측 전 예산이며 image pull/모델 로딩도 포함한다.

기존 `submit.sh`, `submit.py`, `job.sbatch`, `worker.py`는 통합 후 제거했다.
`runtime.py`는 snapshot·재개·환경 기록을 담당하는 내부 Python 보조 코드이며 제출 기능은 없다.

새 작업의 instruction은 이 폴더의 `instruction.py`에서 `CHALLENGER_SYSTEM`과
`CHALLENGER_USER`를 편집한다. 2026-11-26에 대수·기하·확률·통계·미적분을 우선하고
정수론·조합론은 가끔만 사용하도록 분야 나열 뒤 한 문장을 추가했다.
`run_question_validity.sh`는 `--instruction-source local`을
고정하여 이 복사본을 사용한다. 파일은 실행 snapshot과 source hash에 포함되고,
실제 메시지는 `data/manifest.json` 및 `data/prompt.json`에 저장된다. `--resume`은 기존
snapshot을 사용하므로 instruction 변경 실험은 새 출력 디렉터리로 시작한다.
직접 실행하는 `infer.py generate`의 기본값은 기존 `--instruction-source rzero`이며,
R-Zero 학습·기본 질문 생성 launcher에는 이 변경이 적용되지 않는다.
`environment.sh`와 `setup.sh`는 각각 Conda/CUDA 환경 설정과 최초 설치 용도로 유지한다.

출력은 `<run_dir>/data/`에 저장된다. `questions.jsonl`은 **모든 raw response**, 추출 질문,
제시 정답, raw/final format flag, 종료 사유, token 수, seed를 보존한다. `prompt.json`은
실제 렌더링 문자열과 token ID, `manifest.json`은 조건·모델 SHA·소스 해시,
`summary.json`은 기본 지표다. malformed 출력도 삭제하지 않는다. 실행 환경과 실제 TP는
`<run_dir>/environment-<job ID>.json`에 기록한다. Slurm 로그는 헤더의 `--output` 경로다.

```bash
python compare.py --runs results/native_8192/qwen35-27b/data \
  results/native_8192/qwen36-27b/data results/native_8192/qwen38-27b/data \
  results/native_8192/qwen38-flash-next/data --out results/comparison_format
```

`comparison.csv/json`을 만든다. LLM judge는 이번 작업스크립트에서 실행하지 않으며,
judge 없이 의미 validity를 추정한 숫자는 쓰지 않는다. 기존 `infer.py judge`,
`judge_prompts.py`, `metrics.py`의 의미 판정 기능은 후속 실험용으로 유지한다.

## Thinking on/off 비교 실행

네 모델 모두 공식적으로 `enable_thinking=True/False`를 지원한다:
[Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-27B#instruct-or-non-thinking-mode),
[Qwen3.6](https://huggingface.co/Qwen/Qwen3.6-27B#instruct-or-non-thinking-mode),
[Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-27B#instruct-or-non-thinking-mode),
[Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next#instruct-or-non-thinking-mode).
`--thinking on/off`는 이 값을 chat template에 전달한다. `/think`, `/nothink` 문구를
instruction에 추가하지 않는다. 기본 `native`도 계속 선택할 수 있다.

고정된 네 tokenizer의 CPU 렌더링 실측(2026-11-23):

| 모델 | on 입력 토큰 | off 입력 토큰 | native = on |
|---|---:|---:|---|
| Qwen3.5-27B | 198 | 200 | 예 |
| Qwen3.6-27B | 198 | 200 | 예 |
| Qwen3.8-27B | 236 | 200 | 예 |
| Qwen3.8-Flash-Next | 236 | 200 | 예 |

on은 `<think>`를 열고, off는 빈 `<think>...</think>`를 입력에 미리 닫아 전달한다.
네 모델 모두 on/off의 실제 token ID가 달라진다. 상세 렌더링과 revision은
`cache/tokenizers/thinking_checks.json`에 기록했다. ON의 GPU 생성 검증은 위 표와 같으며,
OFF의 GPU 생성은 아직 검증하지 않았다.

**각 조건에서 2,560개씩**, 모델당 on/off 합계 5,120개, 네 모델 합계 20,480개를 생성한다.
기존 2,560개 학습 rollout처럼 모델을 업데이트하는 실험이 아니라 고정 checkpoint의 생성이다.
on/off에 같은 seed 목록·sampling·8192 토큰 상한을 적용한다. on에서는 thinking도 이 상한을
사용하므로 truncation을 함께 비교한다. Qwen3.8 계열의 on 모드는 기본 `xhigh` reasoning
안내를 사용하고, off에서는 template가 그 안내를 생략한다. 로컬 instruction은 동일하게 사용한다.

아래 명령은 모델 가중치를 `python infer.py prepare --models all`로 준비한 후 실행한다.
새 실행마다 결과 폴더를 구분하며, **실행하면 8개 Slurm 작업을 제출**한다.

```bash
cd /home/nas_main/youngwoo/home/inki/r-palette/R-Zero/inki-server/question_validity_inference
QV_RUN_GROUP="results/thinking_2560_$(date -u +%Y%m%dT%H%M%SZ)"
for thinking in on off; do
  for model in qwen35-27b qwen36-27b qwen38-27b; do
    sbatch --gres=gpu:1 --mem=128G --job-name="qvalid-${model}-${thinking}" \
      run_question_validity.sh "$model" "$QV_RUN_GROUP/$thinking/$model" \
      -- --thinking "$thinking"
  done
  sbatch --gres=gpu:4 --mem=512G --job-name="qvalid-flash-${thinking}" \
    run_question_validity.sh qwen38-flash-next "$QV_RUN_GROUP/$thinking/qwen38-flash-next" \
    -- --thinking "$thinking"
done
```

제출 전 하나의 설정만 확인하려면 다음 명령을 쓴다.

```bash
bash run_question_validity.sh --dry-run qwen35-27b results/check_off -- --thinking off
```

결과는 `<실행그룹>/<on 또는 off>/<model>/data/questions.jsonl`에 저장한다.
`compare.py`는 thinking이 다른 실행의 혼합을 거부하므로 on 4개와 off 4개를 각각 집계한다.

## 중단/재개와 확인

```bash
# 종료되거나 중단된 job에만 사용한다. Flash-Next는 GPU/RAM 옵션도 동일하게 지정한다.
sbatch run_question_validity.sh --resume results/native_8192/qwen35-27b
sbatch --gres=gpu:4 --mem=512G run_question_validity.sh \
  --resume results/native_8192/qwen38-flash-next
python -m pytest -q test_pipeline.py -p no:cacheprovider
```

재개는 저장된 snapshot·lock·생성 인자·Conda 환경을 사용한다. 생성 설정을 새 인자로
덮어쓸 수 없다. Slurm 자원은 재개 시 지정하되, TP/GPU 수는 원래 실행과 동일하게 맞춘다.
완료된 batch는 atomic shard로 보존되고 미완료 batch만 다시 생성한다. 모델·설정·소스·
패키지가 바뀌면 manifest 검사에서 재개를 거부한다. 사람이 작성한 CSV는 덮어쓰지 않는다.
실행 중인 job을 재제출하지 않는다. worker의 lock은 동시 쓰기를 막지만 중복 예약은 막지 않는다.
자동 재제출, 기존 학습 프로세스 종료, GPU cleanup script 호출은 하지 않는다.

**검증 범위 (2026-11-23):** r-self2 생성, vLLM 0.34.0 / torch 2.14.0+cu130 /
Transformers 5.22.2 설치, `pip check` 통과, CUDA 13.0 nvcc 및 cu13 runtime 로딩,
네 공식 tokenizer의 native prompt 렌더링 대조. CPU 테스트 **37개 통과**.
통합 작업스크립트는 제출·worker mock으로 자원 설정 보존·단일 job 경로·snapshot·재개·GPU 수의 TP 전달을 검증한다.
Transformers 5의 chat-template 반환 형식은 `return_dict=False`로 명시했다.
실제 Slurm 제출, 전체 모델 가중치 로드, GPU smoke와 생성·의미 판정 결과는 아직 없다.

공식 참고: [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B),
[Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B),
[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B),
[Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next),
[vLLM Flash-Next 배포와 bf16 메모리](https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next).
