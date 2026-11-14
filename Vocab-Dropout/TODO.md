# Vocab-Dropout: 남은 일

2026-11-13 기준입니다(2026-11-14: 환경과 CPU 테스트만 다시 확인, smoke는 아직입니다. 전체 순서는 `../TODO.md`). 구현, 계획 검토, simplify, code-review와 그 반영까지 끝났고 GitHub에 올라가 있습니다. **code-review 반영 뒤의 코드로는 smoke를 돌리지 않았습니다.** full run 전에 아래 1~3을 새 환경에서 해야 합니다. 네 baseline이 함께 쓰는 평가도 같은 날 바뀌어 GPU 확인이 남아 있고, 그 일은 repo 루트의 `../TODO.md`에 있습니다(환경 구축은 아래 1번과 같습니다). 배경은 `README.md`와 `../audit/REPORT_VOCABDROPOUT.md`(8~10절)에 있습니다.

## 지금까지 확인된 것

- CPU 테스트 전체 통과(`tests/`, 약 110초). 2026-11-14 기준 79개 통과입니다.
- simplify 이전 코드(snapshot `vd_wip1`)의 2-iteration smoke: 마스크 밖 token 없이 돌았고, step마다, iteration마다 새 마스크가 만들어졌으며, 질문 생성에서 shard마다 마스크 2개가 섞여 쓰임. resolved Hydra config는 R-Zero smoke와 Challenger stage에서 736개 key 중 14개(agent loop 2개, 경로와 이름, smoke step 수), Solver stage에서 10개(경로와 이름)만 다름. 자세한 값은 보고서 9절.
- 그 뒤에 바뀐 코드(보고서 8.2, 8.3절): import 방식(`from rollout import vocab_mask`), 실행 script 앞단의 설정 검사(`VD_ALPHA`, `VD_SEED`, `RZERO_EXTRA_HYDRA`, `<CKPT_ROOT>/vd_settings`), α=1 규칙을 `vocab_mask.allowed_ids`로 모으면서 바뀐 agent loop와 질문 생성 loop. 이 변경들은 CPU 테스트로만 확인됐고 GPU에서 돌려 보지 않았습니다. smoke에서 먼저 볼 곳은 이 세 군데입니다.

## 1. 환경 (새 4x B200 컨테이너)

install root를 새로 만듭니다. `uv`가 필요하고, 경로가 `/home/mlilab`이 아니면 아래와 `CLAUDE.md`의 경로를 바꿔 읽습니다. `HF_HOME`과 `RAY_TMPDIR`를 고정하는 두 줄을 더한 전체 명령은 `../TODO.md`의 0번에 있고, 그쪽을 씁니다.

```bash
ROOT=/home/mlilab/rpalette_env
bash R-Quest/setup_env.sh $ROOT          # venv, verl accb1a07 + patch, 모델 다운로드. R-Zero와 Vocab-Dropout도 이것으로 충분
sed "s#/abs/path/to/install_root#$ROOT#" R-Zero/env.example.sh > $ROOT/env.sh
echo WANDB_MODE=offline > $ROOT/rzero.env   # online으로 남기려면 WANDB_API_KEY=...
source $ROOT/env.sh
```

Vocab-Dropout에 필요한 모델은 `Qwen/Qwen3-4B-Base`와 `Nanbeige/CoSineVerifier-Tool-4B`뿐입니다. repo 루트의 `.env`(GitHub key 등)는 git에 없으므로 필요하면 따로 가져옵니다.

## 2. CPU 테스트

```bash
cd Vocab-Dropout && python -m pytest -q tests -p no:cacheprovider
```

`test_shared_files_are_r_zeros`가 실패하면 `R-Zero/`와 같은 파일이 달라진 것입니다.

## 3. smoke (약 1시간, GPU 4장 전부 사용)

다른 GPU 작업이 없을 때만 돌립니다(`cleanup_between_phases.sh`가 이 계정의 GPU 프로세스를 모두 죽입니다). code snapshot에서 실행합니다.

```bash
SNAP=/home/mlilab/rpalette_env/src/vd_$(git rev-parse --short HEAD)
mkdir -p $SNAP && git archive HEAD R-Zero Vocab-Dropout audit | tar -x -C $SNAP
export OUT_ROOT=/home/mlilab/rpalette_env/outputs/vd_smoke2 CKPT_ROOT=/home/mlilab/rpalette_env/checkpoints/vd_smoke2 WANDB_DIR=$OUT_ROOT
cd $SNAP/Vocab-Dropout
SMOKE=1 RZERO_SMOKE_NITER=2 RZERO_SMOKE_CHAL_STEPS=2 RZERO_SMOKE_NUM_Q=2048 bash launchers/launch_vd_4b.sh > $OUT_ROOT/launcher.log 2>&1
```

`NUM_Q=2048`은 GPU당 512개라 마스크 2개가 한 engine batch에 섞이게 하고, `NITER=2`는 iteration이 seed에 들어가는 것을 보이게 하며, `CHAL_STEPS=2`는 step마다 새 마스크인지 보이게 합니다.

끝난 뒤 확인할 것:

- [ ] 두 iteration이 끝까지 돌았는가: `$OUT_ROOT/launcher.log`의 마지막 줄이 `[run_vd] all training iters done.`
- [ ] 마스크가 계획대로 만들어졌는가:
      `grep -ho "vocab-dropout\] mask [^:]*" $OUT_ROOT/vd_iter*_smoke/logs/vd_iter*_challenger_smoke.log $OUT_ROOT/vd_iter*_smoke/generated/_logs/*.log | sort | uniq -c`
      → `42/iter1/train/0`, `/1`, `42/iter1/gen0/0` … `gen3/1`, 그리고 `iter2`의 같은 것. 다른 이름이 없어야 합니다.
- [ ] `outside mask`가 어느 log에도 없는가(있으면 run이 그 자리에서 멈춥니다).
- [ ] Challenger의 resolved config가 R-Zero smoke와 agent loop key 2개, 경로, 이름, step 수만 다른가. Solver stage는 경로와 이름만 달라야 합니다:
      `python audit/tools/compare_resolved_config.py <R-Zero smoke의 stage log> <VD smoke의 stage log>`
      (R-Zero smoke가 없으면 `SMOKE=1 bash R-Zero/launchers/launch_rzero_4b.sh`로 먼저 만듭니다. 약 18분.)
- [ ] Solver stage의 parquet 정답이 다수결 답인가: `filtered/*_results.json`의 `answer`와 `parquet/*.parquet`의 `reward_model.ground_truth`가 같음.
- [ ] step당 시간과 4096 token 상한 도달률을 R-Zero smoke와 비교(`timing_s/gen`, `response_length/clip_ratio`, `timing_s/update_actor`). 2026-11-13의 값은 보고서 9절에 있습니다.
- [ ] 결과를 보고서 9절에 추가하고 이 파일을 갱신.

smoke 산출물(`outputs/vd_smoke*`, `checkpoints/vd_smoke*`)은 확인 뒤 지워도 됩니다(checkpoint는 stage당 7.6 GB).

## 4. full run (사용자에게 먼저 묻기)

```bash
export OUT_ROOT=/home/mlilab/rpalette_env/outputs/<run> CKPT_ROOT=/home/mlilab/rpalette_env/checkpoints/<run> WANDB_DIR=$OUT_ROOT
bash launchers/launch_vd_4b.sh        # 10 iteration, alpha 0.85, VD_SEED 42
```

- 예상 시간은 iteration당 R-Zero의 2시간 20분에 응답이 길어지는 만큼이 더해집니다. 본 설정에서는 재지 않았습니다.
- 디스크: `CKPT_ROOT`에 약 155 GB.
- 평가: `bash evaluate/run_solver_eval.sh <checkpoint> <새 out_dir>` (R-Zero와 같은 평가. 12개 benchmark, 응답 64,592개, 기본 모델 기준 약 104분).

## 5. full run에서만 잴 수 있는 것

- 학습된 Challenger의 마스크 아래 형식 통과율과 4096 token 상한 도달률, 그리고 형식 전환 토큰(`>\n\n`)이 막힌 step의 reward 분포.
- iteration별 구간 통과 질문 수(R-Zero와 비교).
- `audit/tools/measure_challenger_label.py`로 본 Challenger 답과 다수결 답의 일치율(N1 결정의 근거를 본 설정에서 확인).
- 8B launcher(`launch_vd_8b.sh`)는 R-Zero와 마찬가지로 실행된 적이 없습니다.
