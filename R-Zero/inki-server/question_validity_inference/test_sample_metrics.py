"""Tiny CPU invariants; optional parity checks use already-installed references."""
import ast
from collections import Counter
import importlib.util
from pathlib import Path
import random
import time

import numpy as np
import pytest

import sample_metrics as m


def test_exact_scalar_coverage_and_no_prose_list_extraction():
    examples = [('0', True), ('1.000', True), (r'\boxed{\frac{0}{17}}', True),
                ('$1/1$', True), ('1e-100', False), ('0,1', None),
                ('The answer is 0.', None), ('proof: hence 1', None),
                ('1/0', None), (None, None), ('2-1', None), (True, None),
                ('0e100000', None)]
    for answer, expected in examples:
        assert m.normalize_answer(answer)['answer_is_zero_or_one'] == expected
    result = m.lexical_metrics(['a b c d', 'a b c d', 'w x y z', ''],
                               answers=['0', '1', '0,1', None], ids=['a','b','c','d'])
    assert result['summary']['answer_scalar_coverage'] == .5
    assert result['summary']['rzero_bleu_cluster_count'] == 3
    assert [r['rzero_bleu_cluster_share'] for r in result['per_question']] == [.5,.5,.25,.25]
    assert result['per_question'][0]['rzero_bleu_nn_id'] == 'b'
    assert result['per_question'][0]['word_distinct_1'] == 1


def test_embedding_closed_forms_and_empty_singleton_subsets():
    reference = m.fit_embedding_reference(np.eye(4), cluster_ks=(2,), density_neighbors=1, kmeans_n_init=2)
    summary = m.embedding_metrics(reference)['summary']
    assert summary['vendi_score'] == pytest.approx(4)
    assert summary['vendi_percent_of_upper_bound'] == pytest.approx(100)
    assert summary['mean_pairwise_cosine_distance'] == 1
    assert summary['nearest_neighbor_cosine_similarity_mean'] == 0
    assert summary['dcscore_tau_1'] == pytest.approx(4/(1+3*np.exp(-1)))
    assert summary['novelsum_without_density'] == pytest.approx((1/2+1/3+1/4)/(1+1/2+1/3+1/4))
    for indices in [[], [0]]:
        result = m.embedding_metrics(reference, indices)
        assert result['summary']['mean_pairwise_cosine_distance'] is None
        assert result['summary']['vendi_score'] == (1 if indices else None)
    joined = m.analyze_group(['q'], reference, [0], answers=['1'], ids=['unique'])
    assert joined['per_question'][0]['item_id'] == 'unique'
    assert joined['per_question'][0]['answer_is_one']
    with pytest.raises(ValueError, match='unique valid'):
        m.embedding_metrics(reference, [0,0])
    ref2 = m.fit_embedding_reference(np.eye(4), cluster_ks=(2,), density_neighbors=1, kmeans_n_init=2)
    np.testing.assert_array_equal(reference['labels_by_k'][2], ref2['labels_by_k'][2])


def test_avg_linkage_multiplicity_and_duplicate_short_questions():
    distance = np.array([[0,.1,.45],[.1,0,.95],[.45,.95,0]])
    ids = [0]*10+[1,2]
    labels = m._average_linkage(distance[np.ix_(ids,ids)])
    assert len(set(labels)) == 1
    # Actual reward deduplication gives repeated short strings distance zero,
    # unlike their smoothed BLEU4 score when calculated separately.
    labels, shares, _ = m.rzero_reward_clusters(['a','a',''])
    np.testing.assert_allclose(shares, [2/3,2/3,1/3])
    assert m.rzero_bleu_similarity(['a','a'])[0,1] < 1


def test_reference_nltk_and_actual_reward_function_parity():
    nltk = pytest.importorskip('nltk.translate.bleu_score')
    cluster = pytest.importorskip('sklearn.cluster')
    joblib = pytest.importorskip('joblib')
    rng = random.Random(7)
    texts = ['', 'a', 'a b', 'a b c', 'a b c d', 'a b c d', 'A b c d', 'a b c d e f g']
    texts += [' '.join(rng.choices(list('abcdef'), k=rng.randint(2,18))) for _ in range(12)]
    for hypothesis in texts:
        for ref in texts:
            expected = nltk.sentence_bleu([ref.split()], hypothesis.split(), smoothing_function=nltk.SmoothingFunction().method1)
            assert m._bleu(hypothesis.split(), [ref.split()]) == pytest.approx(expected, abs=1e-14)
    reward = Path(__file__).parents[2]/'reward/challenger_reward.py'
    source = ast.parse(reward.read_text())
    functions = [node for node in source.body if isinstance(node, ast.FunctionDef) and
                 node.name in {'_bleu_row','_bleu_distance_matrix','cluster_share'}]
    namespace = dict(np=np, sentence_bleu=nltk.sentence_bleu, SmoothingFunction=nltk.SmoothingFunction,
                     Counter=Counter, AgglomerativeClustering=cluster.AgglomerativeClustering,
                     Parallel=joblib.Parallel, delayed=joblib.delayed, time=time, BLEU_TAU=.5,
                     List=list, Tuple=tuple, Dict=dict)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(reward), 'exec'), namespace)
    np.testing.assert_array_equal(1-m.rzero_bleu_similarity(texts), namespace['_bleu_distance_matrix'](texts))
    np.testing.assert_allclose(m.rzero_reward_clusters(texts)[1], namespace['cluster_share'](texts))
    result = m.lexical_metrics(texts)
    for i, row in enumerate(result['per_question']):
        refs = [q.split() for j,q in enumerate(texts) if i != j]
        expected = nltk.sentence_bleu(refs, texts[i].split(), smoothing_function=nltk.SmoothingFunction().method1)
        assert row['standard_self_bleu4'] == pytest.approx(expected, abs=1e-14)


def test_reference_scipy_diversity_formula_parity():
    pytest.importorskip('scipy')
    pytest.importorskip('sklearn')
    path = Path(__file__).parents[1]/'question_diversity/metrics.py'
    spec = importlib.util.spec_from_file_location('original_diversity_metrics', path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    x = old.normalized(np.random.default_rng(17).normal(size=(15,5)))
    x = np.vstack([x,x[0]])
    reference = m.fit_embedding_reference(x, cluster_ks=(3,), density_neighbors=2, kmeans_n_init=2)
    density, _, _ = old.reference_density(reference['embeddings'], neighbors=2)
    np.testing.assert_allclose(reference['density'], density, rtol=1e-12)
    for indices in [list(range(len(x))), [1,3,6,9,15]]:
        result = m.embedding_metrics(reference, indices)['summary']
        y = reference['embeddings'][indices]
        kernel = old.cosine_matrix(y)
        assert result['mean_pairwise_cosine_distance'] == pytest.approx(old.mean_cosine_distance(kernel), abs=1e-12)
        assert result['vendi_score'] == pytest.approx(old.vendi_embeddings(y), abs=1e-10)
        for tau in [1., .1, .05]:
            assert result[f'dcscore_tau_{tau:g}'] == pytest.approx(old.dcscore(kernel,tau), abs=1e-12)
        assert result['novelsum'] == pytest.approx(old.novelsum(kernel,density[indices]), abs=1e-12)


def test_negative_cosines_and_pooled_density_subset_reuse():
    reference = m.fit_embedding_reference([[1,0], [1,0], [-1,0], [0,1]], cluster_ks=(2,), density_neighbors=1, kmeans_n_init=2)
    assert reference['metadata']['density_unique_reference_rows'] == 3
    assert reference['density'][0] == reference['density'][1]
    result = m.embedding_metrics(reference, [0,2])
    assert result['summary']['vendi_score'] == pytest.approx(1)
    assert result['summary']['mean_pairwise_cosine_distance'] == 2
    assert result['summary']['nearest_neighbor_cosine_similarity_mean'] == -1
    assert result['per_question'][0]['novelsum_density'] == reference['density'][0]


def test_worker_guard_and_panel_row_identity(tmp_path, monkeypatch):
    import json
    import sys
    import sample_metrics_compute as cli
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    monkeypatch.setattr(sys, 'argv', ['sample_metrics_compute.py', '--out', str(tmp_path)])
    with pytest.raises(RuntimeError, match='allocated sbatch worker'):
        cli.main()
    records = [dict(model_key=f'model{i//100}', source_index=i%100, item_id=f'id{i}',
                    question='Synthetic fixture only', challenger_answer='1') for i in range(500)]
    path = tmp_path/'sample.jsonl'
    path.write_text(''.join(json.dumps(r)+'\n' for r in records))
    loaded, _ = cli.read_sample(tmp_path)
    assert [r['item_id'] for r in loaded] == [r['item_id'] for r in records]
    records[-1]['item_id'] = records[0]['item_id']
    path.write_text(''.join(json.dumps(r)+'\n' for r in records))
    with pytest.raises(ValueError, match='globally unique'):
        cli.read_sample(tmp_path)
