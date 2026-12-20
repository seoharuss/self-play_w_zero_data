"""Small CPU fixtures exercise the checks that gate published evaluation scores."""
import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

spec = importlib.util.spec_from_file_location('eval_artifacts', Path(__file__).parents[1] / 'eval_artifacts.py')
eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval)


@pytest.fixture
def run(tmp_path):
    run = tmp_path / 'run'
    source = run / 'eval/source'
    (source / 'evaluate').mkdir(parents=True)
    (source / 'benchmarks/data').mkdir(parents=True)
    (source / 'evaluate/benchmarks.py').write_text("SAMPLES={'gsm8k':16,'math500':64}\nTEMPERATURE=0.7\nMAX_TOKENS=16384\nSETTINGS='temperature=0.7 max_tokens=16384 n=gsm8k:16,math500:64'\n")
    for ds in ('gsm8k','math500'):
        pq.write_table(pa.Table.from_pylist([{'prompt':[{'role':'user','content':'2+2?'}],
                                            'reward_model':{'ground_truth':'4'}}]), source / f'benchmarks/data/{ds}.parquet')
    manifest = {'training_run':str(run), 'temperature':0.7, 'questions':{'gsm8k':1,'math500':1},
                'source_sha256':{str(p.relative_to(source)):eval.digest(p) for p in source.rglob('*') if p.is_file()}}
    eval.write_json(run/'eval/provenance.json', manifest)
    return run


def fill(run, target='base', fraction=0.5):
    model, out = eval.paths(run,target)
    (out/'responses').mkdir(parents=True)
    (out/'grades').mkdir()
    (out/'responses/.eval_source').write_text(f"model={model} dp_total=4 {eval.settings(run)['SETTINGS']}\n")
    scores = {}
    for ds,k in eval.settings(run)['SAMPLES'].items():
        records = [{'question':'2+2?', 'ground_truth':'4', 'sample_idx':i, 'raw':'\\boxed{4}',
                    'tokens':4, 'finish_reason':'stop'} for i in range(k)]
        (out/f'responses/{ds}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        correct=int(k*fraction)
        graded=[{**r, 'grade':'rule' if i<correct else 'wrong', 'final_score':float(i<correct)} for i,r in enumerate(records)]
        (out/f'grades/{ds}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in graded))
        scores[ds]={'n':k,'rule_correct':correct,'verifier_correct':0,'final_correct':correct,
                    'final_pct':100*correct/k,'no_boxed':0,'no_verdict':0}
    eval.write_json(out/'summary.json',{'model':model,'datasets':scores})
    return out


def test_report_includes_only_validated_results(run):
    fill(run)
    fill(run,'1',1.0)
    eval.validate(run,'base')
    eval.report(run)
    status=json.loads((run/'eval/status.json').read_text())
    assert status['complete']==['base'] and not status['all_complete']
    assert '[Iter 1]' not in (run/'eval/benchmark_results.md').read_text()
    eval.validate(run,'1')
    eval.report(run)
    assert '| 100.00 | +50.00 |' in (run/'eval/benchmark_results.md').read_text()


def test_duplicate_sample_rejected(run):
    out=fill(run)
    p=out/'responses/gsm8k.jsonl'
    lines=p.read_text().splitlines()
    lines[-1]=lines[0]
    p.write_text('\n'.join(lines)+'\n')
    with pytest.raises(AssertionError,match='missing/duplicate'):
        eval.validate(run,'base')


def test_modified_grade_response_rejected(run):
    out=fill(run)
    p=out/'grades/gsm8k.jsonl'
    lines=p.read_text().splitlines()
    row=json.loads(lines[0]); row['raw']='different response'; lines[0]=json.dumps(row)
    p.write_text('\n'.join(lines)+'\n')
    with pytest.raises(AssertionError,match='responses and grades disagree'):
        eval.validate(run,'base')


def test_protocol_mismatch_and_changed_summary_rejected(run):
    out=fill(run)
    stamp=out/'responses/.eval_source'
    text=stamp.read_text(); stamp.write_text(text.replace('temperature=0.7','temperature=1.0'))
    with pytest.raises(AssertionError,match='wrong sampling'):
        eval.validate(run,'base')
    stamp.write_text(text)
    eval.validate(run,'base')
    eval.complete(run,'base')
    summary=json.loads((out/'summary.json').read_text())
    summary['datasets']['gsm8k']['no_verdict']=1
    eval.write_json(out/'summary.json',summary)
    with pytest.raises(AssertionError):
        eval.complete(run,'base')


def test_source_drift_rejected(run):
    path=run/'eval/source/evaluate/benchmarks.py'
    path.write_text(path.read_text().replace('TEMPERATURE=0.7','TEMPERATURE=1.0'))
    with pytest.raises(AssertionError,match='Evaluation source changed'):
        eval.verify_snapshot(run)


def test_all_models_finish_final_report(run):
    for target in eval.TARGETS:
        fill(run,target,1.0 if target=='1' else 0.5)
        eval.validate(run,target)
    eval.report(run)
    status=json.loads((run/'eval/status.json').read_text())
    assert status['all_complete'] and len(status['complete'])==11
    report=(run/'eval/benchmark_results.md').read_text()
    assert '검증 완료: 11/11' in report and '최고는 Iter 1 100.00%' in report
