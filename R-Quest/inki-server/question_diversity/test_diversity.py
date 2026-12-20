"""Numerical metric invariants and actual-exposure extraction regression tests."""
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dataset import COHORTS, digest, extract, final_candidates, read_records, recover_iteration, write_json
from metrics import (cluster_statistics, cosine_matrix, dcscore, mean_cosine_distance,
                     nearest_neighbors, novelsum, normalized, reference_density, vendi, vendi_embeddings)


def test_prepare_model_uses_requested_token_file_over_ambient_credentials(tmp_path, monkeypatch, capsys):
    import huggingface_hub
    from embedding import MODEL_ID, prepare_model

    revision = 'a' * 40
    snapshot = tmp_path / 'snapshot'
    snapshot.mkdir()
    token_file = tmp_path / 'token'
    token_file.write_text('requested-test-credential\n')
    calls = []

    def model_info(self, repo_id, **kwargs):
        assert repo_id == MODEL_ID and kwargs['token'] == 'requested-test-credential'
        assert kwargs['revision'] == 'main'
        calls.append('metadata')
        return SimpleNamespace(sha=revision)

    def download(repo_id, **kwargs):
        assert repo_id == MODEL_ID and kwargs['token'] == 'requested-test-credential'
        assert kwargs['revision'] == revision
        calls.append('download')
        return str(snapshot)

    monkeypatch.setenv('HF_TOKEN', 'expired-test-token')
    monkeypatch.setenv('HF_TOKEN_PATH', str(tmp_path / 'wrong-account-token'))
    monkeypatch.setenv('QD_HF_TOKEN_PATH', str(token_file))
    monkeypatch.setattr(huggingface_hub.HfApi, 'model_info', model_info)
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', download)
    lock = tmp_path / 'model.lock.json'
    prepare_model(tmp_path / 'cache', lock)
    assert calls == ['metadata', 'download']
    assert json.loads(lock.read_text()) == {
        'model_id': MODEL_ID, 'revision': revision, 'snapshot': str(snapshot.resolve())}
    assert 'requested-test-credential' not in capsys.readouterr().out
    assert 'requested-test-credential' not in lock.read_text()


def test_pairwise_and_nn_do_not_count_self_similarity():
    k = cosine_matrix(np.eye(3))
    assert mean_cosine_distance(k) == pytest.approx(1)
    ids, sim = nearest_neighbors(k)
    assert np.all(ids != np.arange(3))
    np.testing.assert_allclose(sim, 0)
    duplicates = cosine_matrix([[1, 0], [1, 0], [0, 1]])
    np.testing.assert_allclose(nearest_neighbors(duplicates)[1], [1, 1, 0])


def test_vendi_effective_number_and_frequency():
    assert vendi(cosine_matrix(np.ones((5, 2)))) == pytest.approx(1)
    assert vendi(cosine_matrix(np.eye(4))) == pytest.approx(4)
    balanced = np.repeat(np.eye(2), 3, axis=0)
    skewed = np.array([[1, 0]] * 5 + [[0, 1]])
    assert vendi(cosine_matrix(balanced)) == pytest.approx(2)
    expected = np.exp(-5/6 * np.log(5/6) - 1/6 * np.log(1/6))
    assert vendi(cosine_matrix(skewed)) == pytest.approx(expected)


def test_vendi_preserves_negative_cosines_and_rejects_non_psd():
    assert vendi(cosine_matrix([[1, 0], [-1, 0]])) == pytest.approx(1)
    with pytest.raises(ValueError, match='positive-semidefinite'):
        vendi(np.array([[1., 2.], [2., 1.]]))


def test_dual_vendi_matches_full_kernel_with_duplicates():
    x = normalized(np.random.default_rng(1).normal(size=(18, 4)))
    x = np.concatenate([x, x[:3]])
    assert vendi_embeddings(x) == pytest.approx(vendi(cosine_matrix(x)), rel=1e-10)


def test_dcscore_closed_form_and_duplicate_invariance():
    for tau in [1., .1, .05]:
        expected = 4 / (1 + 3 * np.exp(-1 / tau))
        assert dcscore(np.eye(4), tau) == pytest.approx(expected)
        assert dcscore(np.ones((4, 4)), tau) == pytest.approx(1)
        assert dcscore(cosine_matrix(np.repeat(np.eye(4), 2, axis=0)), tau) == pytest.approx(expected)
    with pytest.raises(ValueError):
        dcscore(np.eye(2), 0)


def test_cluster_entropy_measures_frequency_not_only_occupied_clusters():
    balanced = cluster_statistics(np.array([0, 0, 1, 1]), 2)
    skewed = cluster_statistics(np.array([0, 0, 0, 1]), 2)
    assert balanced['effective_clusters'] == pytest.approx(2)
    assert balanced['entropy'] > skewed['entropy']
    assert balanced['occupied_clusters'] == skewed['occupied_clusters'] == 2


def test_novelsum_matches_upstream_normalized_convention():
    # Independent explicit calculation: include self at rank 1; source-row density.
    k = cosine_matrix([[1, 0], [0, 1], [-1, 0]])
    density = np.array([1., 2., 3.])
    denominator = 1 + 1/2 + 1/3
    expected = ((1/2 + 2/3) * 1 + (1/2 + 1/3) * 2 + (1/2 + 2/3) * 3) / denominator / 3
    assert novelsum(k, density) == pytest.approx(expected)
    assert novelsum(np.ones((3, 3)), density) == 0


def test_density_deduplicates_reference_and_excludes_only_self():
    x = normalized([[1, 0], [1, 0], [0, 1], [-1, 0]])
    density, means, count = reference_density(x, neighbors=1, power=.5, block_size=2)
    assert count == 3
    np.testing.assert_allclose(means, 2)
    np.testing.assert_allclose(density, (2 + 1e-9) ** -.5)


def fixture_run(tmp_path):
    root = tmp_path / 'run' / 'outputs' / 'rquest_iter1_full'
    (root / 'parquet').mkdir(parents=True)
    (root / 'logs/rollouts_solver').mkdir(parents=True)
    rows = []
    for q in ['A\nassistant\ninside', 'B', 'never used']:
        rows.append({'prompt': [{'role': 'system', 'content': 'Solve.'}, {'role': 'user', 'content': q}],
                     'extra_info': {'question': q, 'source': 'self_play'}, 'reward_model': {'ground_truth': '1'}})
    pq.write_table(pa.Table.from_pylist(rows), root / 'parquet/rquest_iter1_solver_full.parquet')
    (root / 'generated').mkdir()
    generated = [[{'question': q, 'score': 0} for q in ['A\nassistant\ninside', 'A\nassistant\ninside', 'B']],
                 [{'question': 'never used', 'score': 0}],
                 [{'question': 'raw malformed response', 'score': -1}],
                 [{'question': 'extra candidate', 'score': 0}]]
    for shard, items in enumerate(generated):
        (root / f'generated/rquest_iter1_solver_full_{shard}.json').write_text(json.dumps(items))
    path = root / 'logs/rollouts_solver/1.jsonl'
    # Two genuine A exposures and one B exposure; each has five responses, shuffled.
    samples = [0, 1, 0] * 5
    with path.open('w') as f:
        for i in samples:
            prompt = ''.join(m['role'] + '\n' + m['content'] + '\n' for m in rows[i]['prompt']) + 'assistant\n'
            f.write(json.dumps({'input': prompt, 'gts': '1', 'step': 1, 'output': 'irrelevant', 'score': 0, 'terra': 0.0}) + '\n')
    return tmp_path / 'run', path


def test_extract_keeps_real_duplicates_but_not_five_response_copies(tmp_path):
    run, _ = fixture_run(tmp_path)
    records, summary, _ = recover_iteration(run, 1, steps=1, batch_size=3, rollout_n=5)
    assert len(records) == 3 and summary['unique_questions'] == 2
    assert [r['question'] for r in records].count('A\nassistant\ninside') == 2
    assert all(r['question'] != 'never used' for r in records)
    extract(run, tmp_path / 'data', [1], steps=1, batch_size=3, rollout_n=5)
    records, manifest = read_records(tmp_path / 'data')
    assert len(records) == 11  # Five candidates + three mixed inputs + three self-play subset rows.
    assert manifest['cohorts'] == list(COHORTS)
    solver = [r for r in records if r['cohort'] == 'solver_train']
    assert len(solver) == 3 and all(r['question'] != 'never used' for r in solver)


def test_candidates_exclude_only_format_failures_and_keep_duplicates(tmp_path):
    run, _ = fixture_run(tmp_path)
    records, counts, _ = final_candidates(run, 1)
    assert counts['generated_count'] == 6 and counts['format_failure_count'] == 1
    assert len(records) == 5 and counts['duplicate_excess'] == 1
    assert any(r['question'] == 'never used' for r in records)
    assert all(r['question'] != 'raw malformed response' for r in records)
    (run / 'outputs/rquest_iter1_full/generated/rquest_iter1_solver_full_3.json').unlink()
    with pytest.raises(ValueError, match='missing'):
        final_candidates(run, 1)


def test_extract_fails_on_missing_log_or_unknown_training_input(tmp_path):
    run, path = fixture_run(tmp_path)
    with pytest.raises(ValueError, match='missing'):
        recover_iteration(run, 1, steps=2, batch_size=3)
    records = [json.loads(s) for s in path.read_text().splitlines()]
    records[0]['gts'] = 'not a training label'
    path.write_text(''.join(json.dumps(r) + '\n' for r in records))
    with pytest.raises(ValueError, match='absent from training parquet'):
        recover_iteration(run, 1, steps=1, batch_size=3)


def test_manifest_detects_changed_questions(tmp_path):
    run, _ = fixture_run(tmp_path)
    out = tmp_path / 'data'
    extract(run, out, [1], steps=1, batch_size=3)
    with (out / 'questions.jsonl').open('a') as f:
        f.write('{}\n')
    with pytest.raises(ValueError, match='manifest'):
        read_records(out)


def test_jsonl_preserves_unicode_line_separators_inside_questions(tmp_path):
    question = 'A\u2028B\u0085C'
    path = tmp_path / 'questions.jsonl'
    path.write_text(json.dumps({'question': question}, ensure_ascii=False) + '\n')
    write_json(tmp_path / 'manifest.json', {'questions_sha256': digest(path), 'exposures': 1})
    records, _ = read_records(tmp_path)
    assert records == [{'question': question}]


def test_named_job_entrypoint_routes_without_submitting_jobs(tmp_path):
    # Replace the adjacent helper with a harmless argument printer. No scheduler
    # binary or model is called, even when exercising the allocated-worker branch.
    script = tmp_path / 'run_question_diversity.sh'
    shutil.copyfile(Path(__file__).parent / script.name, script)
    (tmp_path / 'submit.sh').write_text("#!/bin/bash\nprintf '%s\\n' \"$@\"\n")
    env = os.environ.copy()
    env.pop('SLURM_JOB_ID', None)
    local = subprocess.run(['bash', str(script), 'training run', 'analysis out'],
                           env=env, check=True, text=True, capture_output=True)
    assert local.stdout.splitlines() == ['training run', 'analysis out']
    env['SLURM_JOB_ID'] = 'unit-test-only'
    worker = subprocess.run(['bash', str(script), 'training run', 'analysis out'],
                            env=env, check=True, text=True, capture_output=True)
    assert worker.stdout.splitlines() == ['--allocated-worker', 'training run', 'analysis out']
    help_result = subprocess.run(['bash', str(script), '--help'], env=env,
                                 check=True, text=True, capture_output=True)
    assert 'sbatch run_question_diversity.sh' in help_result.stdout


def test_all_six_metrics_output_pipeline(tmp_path):
    from reporting import run_metrics
    data, embeddings, out = (tmp_path / name for name in ['data', 'embeddings', 'metrics'])
    data.mkdir(); embeddings.mkdir()
    records = [{'cohort': c, 'iteration': it, 'question': f'problem-{it}-{i}',
                'exposure_id': f'{c}:{it}:{i}', 'contains_han': False}
               for c in COHORTS for it in [1, 2] for i in range((10-it) if c == 'challenger_final' else 6)]
    q = data / 'questions.jsonl'
    q.write_text(''.join(json.dumps(r) + '\n' for r in records))
    write_json(data / 'manifest.json', {'questions_sha256': digest(q), 'exposures': len(records),
                                       'cohorts': list(COHORTS), 'iterations': [1, 2]})
    x = normalized(np.random.default_rng(7).normal(size=(len(records), 5)))
    np.save(embeddings / 'embeddings.npy', x)
    write_json(embeddings / 'manifest.json', {'config': {'questions_sha256': digest(q)},
               'shape': list(x.shape), 'embeddings_sha256': digest(embeddings / 'embeddings.npy')})
    run_metrics(data, embeddings, out, clusters=[2, 3], temperatures=[1., .1], density_k=2, matched_repeats=3)
    result = json.loads((out / 'results.json').read_text())
    assert len(result['groups']) == 6
    assert sorted(g['n_questions'] for g in result['groups']) == [6, 6, 6, 6, 8, 9]
    for it in result['groups']:
        assert all(key in it for key in ['mean_pairwise_cosine_distance', 'nearest_neighbor_distance',
                                         'clusters', 'vendi_score', 'dcscore', 'novelsum'])
    assert (out / 'diversity_full.pdf').stat().st_size > 0
    assert (out / 'diversity_matched.pdf').stat().st_size > 0
    assert len((out / 'nearest_neighbors.jsonl').read_text().splitlines()) == len(records)
    assert len(result['matched_groups']) == 6
    for group in result['matched_groups']:
        assert group['n_questions'] == 6 and group['repeats'] == 3
        if group['cohort'] == 'solver_train':
            assert group['vendi_score_std'] == pytest.approx(0, abs=1e-12)
    samples = np.load(out / 'matched_indices.npz')
    assert len(samples.files) == 18
    for name in samples.files:
        indices = samples[name]
        assert len(indices) == 6 and len(set(indices.tolist())) == 6
        assert len({(records[i]['cohort'], records[i]['iteration']) for i in indices}) == 1


def test_matched_plan_reproducible_and_no_replacement():
    from reporting import matched_plan
    groups = {('challenger_final', 1): np.arange(30), ('solver_train', 1): np.arange(6)}
    size, plan = matched_plan(groups, repeats=3)
    assert size == 6
    _, again = matched_plan(groups, repeats=3)
    for key in plan:
        for a, b in zip(plan[key], again[key]):
            np.testing.assert_array_equal(a, b)
            assert len(set(a.tolist())) == 6
    assert not np.array_equal(plan[('challenger_final', 1)][0], plan[('challenger_final', 1)][1])
    with pytest.raises(ValueError):
        matched_plan(groups, size=7)


def add_replay_to_fixture(run, log):
    parquet = run / 'outputs/rquest_iter1_full/parquet/rquest_iter1_solver_full.parquet'
    rows = pq.read_table(parquet).to_pylist()
    question = 'External validity question, not a Challenger candidate.'
    content = question + '\n\nCheck validity and output INVALID when appropriate.'
    rows.append({'prompt': [{'role': 'user', 'content': content}],
                 'extra_info': {'question': question, 'source': 'terra'},
                 'reward_model': {'ground_truth': 'INVALID'}})
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    with log.open('a') as f:
        for _ in range(5):
            f.write(json.dumps({'input': 'user\n' + content + '\nassistant\n',
                                'gts': 'INVALID', 'step': 1, 'terra': 1.0}) + '\n')
    return question


def test_replay_is_bare_question_and_selfplay_is_exact_subset(tmp_path):
    run, log = fixture_run(tmp_path)
    replay = add_replay_to_fixture(run, log)
    out = tmp_path / 'data'
    extract(run, out, [1], steps=1, batch_size=4)
    records, manifest = read_records(out)
    solver = [r for r in records if r['cohort'] == 'solver_train']
    selfplay = [r for r in records if r['cohort'] == 'solver_selfplay']
    assert len(solver) == 4 and len(selfplay) == 3
    assert [r['question'] for r in solver if r['source'] == 'terra'] == [replay]
    assert all(r['question'] != replay and r['source'] == 'self_play' for r in selfplay)
    parents = {r['exposure_id'] for r in solver if r['source'] == 'self_play'}
    assert parents == {r['parent_exposure_id'] for r in selfplay}
    stats = next(g for g in manifest['groups'] if g['cohort'] == 'solver_train')
    assert stats['replay_exposures'] == 1 and stats['replay_fraction'] == .25
    assert len(manifest['sources']) == 6  # Four shards + parquet + one rollout; no doubled sources.
    assert len({r['exposure_id'] for r in records}) == len(records)


def test_replay_flag_mismatch_is_rejected(tmp_path):
    run, log = fixture_run(tmp_path)
    add_replay_to_fixture(run, log)
    rows = [json.loads(l) for l in log.open()]
    rows[-1]['terra'] = 0.0
    log.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with pytest.raises(ValueError, match='terra flag'):
        recover_iteration(run, 1, steps=1, batch_size=4)


def test_unknown_parquet_source_and_missing_candidate_are_rejected(tmp_path):
    run, _ = fixture_run(tmp_path)
    parquet = run / 'outputs/rquest_iter1_full/parquet/rquest_iter1_solver_full.parquet'
    rows = pq.read_table(parquet).to_pylist()
    rows[0]['extra_info']['source'] = 'unknown'
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    with pytest.raises(ValueError, match='Unknown Solver source'):
        recover_iteration(run, 1, steps=1, batch_size=3)
    rows[0]['extra_info']['source'] = 'self_play'
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    candidates = run / 'outputs/rquest_iter1_full/generated/rquest_iter1_solver_full_0.json'
    candidates.write_text(json.dumps([{'question': 'B', 'score': 0}]))
    with pytest.raises(ValueError, match='self-play Solver question absent'):
        extract(run, tmp_path / 'bad', [1], steps=1, batch_size=3,
                cohorts=['challenger_final', 'solver_selfplay'])


def test_shared_analysis_implementation_matches_rzero():
    here = Path(__file__).resolve().parent
    rzero = here.parents[2] / 'R-Zero/inki-server/question_diversity'
    for name in ['embedding.py', 'metrics.py', 'reporting.py', 'environment.sh',
                 'setup.sh', 'requirements.txt']:
        assert (here / name).read_bytes() == (rzero / name).read_bytes(), name
