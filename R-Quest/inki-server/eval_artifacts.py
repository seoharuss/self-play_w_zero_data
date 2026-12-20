#!/usr/bin/env python3
"""Freeze evaluation inputs, validate completed outputs, and write the Korean report."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import shutil
import statistics
import tempfile

TEMPERATURE = 0.7  # User decision, 2026-11-20: match the completed R-Zero evaluation.
TARGETS = ['base', *(str(i) for i in range(1, 11))]
NAMES = {'gsm8k':'GSM8K', 'math500':'MATH-500', 'minervamath':'Minerva',
         'olympiadbench':'OlympiadBench', 'imoanswerbench':'IMO-AnswerBench v2',
         'beyondaime':'BeyondAIME', 'amc23':'AMC23', 'aime24':'AIME24',
         'aime25':'AIME25', 'aime26':'AIME26', 'hmmt_feb_2025':'HMMT Feb 2025',
         'hmmt_feb_2026':'HMMT Feb 2026'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def paths(run, target):
    if target == 'base':
        return 'Qwen/Qwen3-4B-Base', run / 'eval/base'
    return str(run / f'checkpoints/rquest_iter{target}_solver_full/global_step_15/actor/huggingface'), run / f'eval/iter{target}'


def settings(run):
    return runpy.run_path(str(run / 'eval/source/evaluate/benchmarks.py'))


def verify_snapshot(run):
    root = run / 'eval'
    manifest = json.loads((root / 'provenance.json').read_text())
    assert manifest['training_run'] == str(run) and manifest['temperature'] == TEMPERATURE
    for relative, expected in manifest['source_sha256'].items():
        assert digest(root / 'source' / relative) == expected, f'Evaluation source changed: {relative}'
    assert settings(run)['TEMPERATURE'] == TEMPERATURE
    return manifest


def prepare(run, server):
    import pyarrow.parquet as pq
    root = run / 'eval'
    root.mkdir(exist_ok=True)
    with (root / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (root / 'provenance.json').exists():
            verify_snapshot(run)
            return
        assert not (root / 'source').exists(), 'Incomplete preparation; inspect eval/source before continuing'
        assert not any((paths(run, t)[1] / 'responses').exists() for t in TARGETS), 'Existing results have no provenance'
        training = run / 'source'
        # Freeze the completed run, retaining its exact data/prompts/grader.
        temp = Path(tempfile.mkdtemp(prefix='.source-', dir=root))
        source = temp / 'source'
        shutil.copytree(training, source, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        config = source / 'evaluate/benchmarks.py'
        text, n = re.subn(r'^TEMPERATURE = [0-9.]+$', f'TEMPERATURE = {TEMPERATURE}', config.read_text(), flags=re.M)
        assert n == 1, 'Expected one temperature definition'
        config.write_text(text)
        protocol = runpy.run_path(str(config))
        rows = {ds:pq.ParquetFile(source / 'benchmarks/data' / f'{ds}.parquet').metadata.num_rows
                for ds in protocol['SAMPLES']}
        assert len(rows) == 12 and sum(rows[ds] * k for ds,k in protocol['SAMPLES'].items()) == 64592
        # Check the requested working benchmark folder matches this frozen dataset.
        for ds in rows:
            rel = Path('benchmarks/data') / f'{ds}.parquet'
            assert digest(source / rel) == digest(server.parent / rel), f'Benchmark drift: {ds}'
        hashes = {str(p.relative_to(source)):digest(p) for p in sorted(source.rglob('*')) if p.is_file()}
        source.rename(root / 'source')
        temp.rmdir()
        shutil.copy2(server / 'eval.sh', root / 'driver.sh')
        shutil.copy2(server / 'eval_artifacts.py', root / 'eval_artifacts.py')
        write_json(root / 'provenance.json', {
            'training_run':str(run), 'training_source':str(training), 'temperature':TEMPERATURE,
            'decision':'2026-11-20 user approved temperature 0.7 to match R-Zero',
            'settings':protocol['SETTINGS'], 'samples':protocol['SAMPLES'], 'questions':rows,
            'expected_responses':64592, 'source_sha256':hashes,
            'prepared_utc':datetime.now(timezone.utc).isoformat(),
        })
    print(f'Evaluation snapshot ready: {root / "source"}')


def validate_summary(run, target):
    model, out = paths(run, target)
    protocol = settings(run)
    manifest = json.loads((run / 'eval/provenance.json').read_text())
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['model'] == model, f'{target}: wrong model'
    assert set(summary['datasets']) == set(protocol['SAMPLES']), f'{target}: missing benchmarks'
    stamp = f"model={model} dp_total=4 {protocol['SETTINGS']}"
    assert (out / 'responses/.eval_source').read_text().strip() == stamp, f'{target}: wrong sampling'
    for ds, k in protocol['SAMPLES'].items():
        score = summary['datasets'][ds]
        assert score['n'] == manifest['questions'][ds] * k, f'{target}/{ds}: wrong response count'
        assert score['final_correct'] == score['rule_correct'] + score['verifier_correct']
        assert 0 <= score['final_correct'] <= score['n']
        assert math.isclose(score['final_pct'], 100 * score['final_correct']/score['n'], abs_tol=1e-10)
    return summary


def complete(run, target):
    summary = validate_summary(run, target)
    _, out = paths(run, target)
    validation = json.loads((out / 'validation.json').read_text())
    assert validation['summary_sha256'] == digest(out / 'summary.json')
    assert validation['provenance_sha256'] == digest(run / 'eval/provenance.json')
    return summary


def validate(run, target):
    import pyarrow.parquet as pq
    verify_snapshot(run)
    summary = validate_summary(run, target)
    _, out = paths(run, target)
    protocol = settings(run)
    checked = {}
    for ds, k in protocol['SAMPLES'].items():
        rows = pq.read_table(run / 'eval/source/benchmarks/data' / f'{ds}.parquet').to_pylist()
        expected = Counter((next(m['content'] for m in row['prompt'] if m['role']=='user'),
                            str(row['reward_model']['ground_truth']), i)
                           for row in rows for i in range(k))
        fingerprints = []
        stats = Counter()
        for kind in ('responses', 'grades'):
            actual = Counter()
            fingerprint = hashlib.sha256()
            with (out / kind / f'{ds}.jsonl').open() as fh:
                for line in fh:
                    rec = json.loads(line)
                    actual[(rec['question'], str(rec['ground_truth']), rec['sample_idx'])] += 1
                    assert 0 <= rec['tokens'] <= protocol['MAX_TOKENS'], f'{target}/{ds}: token limit'
                    common = {key:rec[key] for key in ('question','ground_truth','sample_idx','raw','tokens','finish_reason')}
                    fingerprint.update(json.dumps(common, sort_keys=True).encode())
                    if kind == 'grades':
                        grade = rec['grade']
                        assert grade in ('rule','verifier','no_boxed','wrong')
                        assert rec['final_score'] == float(grade in ('rule','verifier'))
                        stats[grade] += 1
                        stats['at_token_limit'] += rec['tokens'] == protocol['MAX_TOKENS']
            assert actual == expected, f'{target}/{ds}/{kind}: missing/duplicate/question mismatch'
            fingerprints.append(fingerprint.digest())
        assert fingerprints[0] == fingerprints[1], f'{target}/{ds}: responses and grades disagree'
        score = summary['datasets'][ds]
        assert (stats['rule'],stats['verifier'],stats['no_boxed']) == (score['rule_correct'],score['verifier_correct'],score['no_boxed'])
        checked[ds] = {'responses':sum(expected.values()), 'at_token_limit':stats['at_token_limit']}
    write_json(out / 'validation.json', {'summary_sha256':digest(out/'summary.json'),
        'provenance_sha256':digest(run/'eval/provenance.json'), 'datasets':checked,
        'job_id':os.getenv('SLURM_JOB_ID'), 'validated_utc':datetime.now(timezone.utc).isoformat()})
    print(f'Validated all 64,592 responses and grades: {out}')


def report(run):
    root = run / 'eval'
    with (root / '.report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        protocol = settings(run)
        available, pending = {}, []
        for target in TARGETS:
            try:
                available[target] = complete(run, target)
            except (OSError, ValueError, KeyError, AssertionError) as exc:
                pending.append(target)
        label = lambda t: 'Base' if t=='base' else f'Iter {t}'
        means = {t:statistics.mean(s['final_pct'] for s in d['datasets'].values()) for t,d in available.items()}
        lines = ['# R-Quest 벤치마크 결과 — Base~Iteration 10', '',
                 f'실험: `{run.name}` · 갱신: {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}', '',
                 f'**검증 완료: {len(available)}/11 모델.**']
        if pending:
            lines += ['미완료: ' + ', '.join(label(t) for t in pending) + '. 미완료 결과는 점수 표에 포함하지 않는다.']
        elif means:
            best = max(means, key=means.get)
            lines += [f"전체 평균 최고는 {label(best)} {means[best]:.2f}%. Iter 10은 {means['10']:.2f}%로 Base 대비 {means['10']-means['base']:+.2f} pp다."]
        lines += ['', '## 평가 기준', '',
            '- 12개 benchmark, 3,458문항, 모델마다 64,592응답. Qwen3-4B-Base와 각 iteration의 Solver를 평가한다.',
            '- 사용자 결정(2026-11-20): temperature **0.7**. 최대 16,384 tokens, top_p·top_k 별도 지정 없음. R-Zero 기존 평가와 같다.',
            '- system에 Solver instruction, user에 질문만 전달한다. 응답 전체의 마지막 `\\boxed{}`를 math_verify로 비교하고, 거부된 답은 CoSineVerifier-Tool-4B로 판정한다.',
            '- mean@k는 모든 응답의 정답률(%)이다. pass@k가 아니다. 전체 평균은 12개 정답률의 단순 평균이며 반올림 전 값으로 계산한다.',
            '- Base도 이 평가에서 새로 측정한다. 코드·설정·benchmark는 [평가 사본](source/evaluate/benchmarks.py)과 [출처 기록](provenance.json)에 고정했다.',
            '- Base는 Qwen3-4B-Base 비교 기준이다. R-Quest의 실제 초기 Solver는 jinyuan222/R-Quest-Qwen3-4B-Validity-RL이므로 Δ vs. Base는 초기 Solver 대비 향상량을 뜻하지 않는다.',
            '', '## 전체 평균', '', '| 모델 | mean@16 6종 평균 | mean@64 6종 평균 | 전체 평균 | Δ vs. Base (pp) |', '|---|---:|---:|---:|---:|']
        for t, data in available.items():
            values = data['datasets']
            avgs = [statistics.mean(values[ds]['final_pct'] for ds,k in protocol['SAMPLES'].items() if k==n) for n in (16,64)]
            delta = f"{means[t]-means['base']:+.2f}" if 'base' in means else '—'
            out = 'base' if t=='base' else f'iter{t}'
            lines.append(f'| [{label(t)}]({out}/summary.json) | {avgs[0]:.2f} | {avgs[1]:.2f} | {means[t]:.2f} | {delta} |')
        for k in (16,64):
            datasets = [ds for ds,n in protocol['SAMPLES'].items() if n==k]
            lines += ['', f'## 벤치마크별 점수 — mean@{k}', '',
                      '| 모델 | ' + ' | '.join(NAMES[ds] for ds in datasets) + ' |',
                      '|---|' + '---:|'*len(datasets)]
            for t,data in available.items():
                lines.append('| '+label(t)+' | '+' | '.join(f"{data['datasets'][ds]['final_pct']:.2f}" for ds in datasets)+' |')
        lines += ['', '## 검증 및 판정 통계', '', '| 모델 | 응답 수 | box 없음 | verdict 없음 | token 상한 도달 | 검증 job |', '|---|---:|---:|---:|---:|---|']
        for t,data in available.items():
            _, out = paths(run,t)
            check = json.loads((out/'validation.json').read_text())
            sums = lambda field:sum(s[field] for s in data['datasets'].values())
            limited = sum(s['at_token_limit'] for s in check['datasets'].values())
            lines.append(f"| {label(t)} | {sums('n'):,} | {sums('no_boxed'):,} | {sums('no_verdict'):,} | {limited:,} | {check['job_id']} |")
        lines += ['', '질문·정답·sample index의 누락/중복, 응답과 채점 파일의 일치, 응답 수, 정답 수·정답률, token 상한, 모델 경로와 sampling 기록을 검증한 결과만 포함한다.',
                  'box가 없거나 판정이 없는 응답은 기존 규칙대로 오답에 포함한다. 재채점이나 점수 보정은 하지 않는다.', '']
        tmp = root / f'benchmark_results.md.{os.getpid()}.tmp'
        tmp.write_text('\n'.join(lines))
        tmp.replace(root/'benchmark_results.md')
        write_json(root/'status.json', {'complete':list(available), 'pending':pending, 'all_complete':not pending})
    print(f'Report updated: {len(available)}/11 complete: {root / "benchmark_results.md"}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('prepare','check','validate','report','verify-source'))
    p.add_argument('run', type=Path)
    p.add_argument('--server', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--target', choices=TARGETS)
    args = p.parse_args()
    run = args.run.resolve()
    if args.action == 'prepare':
        prepare(run, args.server.resolve())
        report(run)
    elif args.action == 'report':
        report(run)
    elif args.action == 'verify-source':
        verify_snapshot(run)
    elif args.action == 'validate':
        assert args.target is not None
        validate(run,args.target)
        report(run)
    else:
        try:
            assert args.target is not None
            complete(run,args.target)
        except (OSError,ValueError,KeyError,AssertionError):
            raise SystemExit(1)


if __name__ == '__main__':
    main()
