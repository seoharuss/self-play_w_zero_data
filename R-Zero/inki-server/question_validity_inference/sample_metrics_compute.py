"""Allocated-worker CLI for the fixed 5-model, 100-question-per-model panel.

Examples:
  python sample_metrics_compute.py --out ANALYSIS --model-lock MODEL_LOCK
  python sample_metrics_compute.py --out ANALYSIS --model-lock MODEL_LOCK --stage embed
  python sample_metrics_compute.py --out ANALYSIS --stage metrics

The optional split stages let the caller release its GPU before a dependent CPU
job. This script never submits jobs, installs packages, or reads validity labels.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import numpy as np

from sample_metrics import DEFAULT_SEED, analyze_group, fit_embedding_reference

MODEL_ID = 'Qwen/Qwen3-Embedding-4B'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def read_sample(out):
    path = out/'sample.jsonl'
    with path.open() as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    required = {'model_key', 'source_index', 'item_id', 'question', 'challenger_answer'}
    if any(not required <= r.keys() for r in records):
        raise ValueError('Sample records are missing required fields')
    counts = Counter(r['model_key'] for r in records)
    if len(records) != 500 or len(counts) != 5 or any(n != 100 for n in counts.values()):
        raise ValueError(f'Expected five groups of 100; received {dict(counts)}')
    if len({r['item_id'] for r in records}) != len(records):
        raise ValueError('item_id must be globally unique for unambiguous row joins')
    if len({(r['model_key'], r['source_index']) for r in records}) != len(records):
        raise ValueError('Duplicate source index within a model')
    if any(not isinstance(r['question'], str) or not r['question'].strip() or
           not isinstance(r['source_index'], int) or isinstance(r['source_index'], bool)
           for r in records):
        raise ValueError('Questions must be nonempty strings; source_index must be an integer')
    return records, digest(path)


def encode(out, records, sample_hash, lock_path):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    if lock_path is None:
        raise ValueError('--model-lock is required for embedding')
    lock = json.loads(Path(lock_path).read_text())
    if lock.get('model_id') != MODEL_ID or not lock.get('revision'):
        raise ValueError('Expected a pinned Qwen3-Embedding-4B model lock')
    snapshot = Path(lock['snapshot'])
    if not snapshot.is_dir():
        raise FileNotFoundError(snapshot)
    config = {'sample_sha256': sample_hash, 'model': lock,
              'model_lock_sha256': digest(lock_path), 'batch_size': 16, 'max_tokens': 8192,
              'input': 'bare question, no instruction', 'pooling': 'last_nonpadding_token',
              'padding_side': 'left', 'normalization': 'L2_float32', 'dtype': 'bfloat16',
              'attention': 'sdpa', 'truncation': False}
    manifest_path = out/'embeddings.manifest.json'
    embeddings_path = out/'embeddings.npy'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old['config'] != config or not embeddings_path.exists() or old['embeddings_sha256'] != digest(embeddings_path):
            raise ValueError('Existing embedding cache differs from requested inputs or settings')
        print('Reusing verified embedding cache', flush=True)
        return old
    if embeddings_path.exists():
        raise FileExistsError('Embedding array exists without a completion manifest')
    if not torch.cuda.is_available():
        raise RuntimeError('Embedding stage requires its allocated GPU')
    unique = list(dict.fromkeys(r['question'] for r in records))
    lookup = {q: i for i, q in enumerate(unique)}
    tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side='left', local_files_only=True)
    lengths = np.array([len(t) for t in tokenizer(unique, truncation=False, padding=False)['input_ids']])
    if lengths.max() > 8192:
        raise ValueError(f'{int(np.sum(lengths>8192))} unique questions exceed 8192 tokens; maximum={int(lengths.max())}; truncation forbidden')
    model = AutoModel.from_pretrained(snapshot, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    model = model.eval().to('cuda:0')
    torch.backends.cuda.matmul.allow_tf32 = False
    order = np.argsort(lengths, kind='stable')
    vectors = None
    started = time.monotonic()
    with torch.inference_mode():
        for start in range(0, len(order), 16):
            ids = order[start:start+16]
            batch = tokenizer([unique[i] for i in ids], padding=True, truncation=False, return_tensors='pt').to('cuda:0')
            hidden = model(**batch).last_hidden_state
            encoded = F.normalize(hidden[:, -1, :].float(), p=2, dim=-1).cpu().numpy()
            if vectors is None:
                vectors = np.empty((len(unique), encoded.shape[1]), dtype=np.float32)
            vectors[ids] = encoded
            print(f'Embedded {min(start+16,len(unique))}/{len(unique)} unique questions', flush=True)
    if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError('Invalid embedding vectors')
    expanded = vectors[[lookup[r['question']] for r in records]]
    temp = out/'embeddings.npy.tmp'
    with temp.open('wb') as stream:
        np.save(stream, expanded, allow_pickle=False)
    temp.replace(embeddings_path)
    manifest = {'config': config, 'shape': list(expanded.shape), 'unique_encoded_questions': len(unique),
                'truncated_questions': 0, 'token_lengths': dict(zip(['min','p50','p95','max'], np.quantile(lengths,[0,.5,.95,1]).tolist())),
                'elapsed_seconds': time.monotonic()-started, 'embeddings_sha256': digest(embeddings_path),
                'item_ids': [r['item_id'] for r in records],
                'versions': {p: version(p) for p in ('numpy','torch','transformers')},
                'script_sha256': digest(__file__)}
    write_json(manifest_path, manifest)
    del model, hidden, batch, encoded
    torch.cuda.empty_cache()
    return manifest


def compute(out, records, sample_hash):
    manifest = json.loads((out/'embeddings.manifest.json').read_text())
    if manifest['config']['sample_sha256'] != sample_hash or manifest['embeddings_sha256'] != digest(out/'embeddings.npy'):
        raise ValueError('Embedding data do not match the current panel')
    if manifest['item_ids'] != [r['item_id'] for r in records]:
        raise ValueError('Embedding row IDs do not match sample order')
    embeddings = np.load(out/'embeddings.npy', allow_pickle=False)
    if list(embeddings.shape) != manifest['shape'] or len(embeddings) != len(records):
        raise ValueError('Embedding shape mismatch')
    started = time.monotonic()
    reference = fit_embedding_reference(embeddings, cluster_ks=(10,20,50), seed=DEFAULT_SEED)
    results = {}
    for model_key in sorted({r['model_key'] for r in records}):
        indices = sorted((i for i,r in enumerate(records) if r['model_key']==model_key),
                         key=lambda i: (records[i]['source_index'], records[i]['item_id']))
        group = [records[i] for i in indices]
        results[model_key] = analyze_group([r['question'] for r in group], reference, indices,
                                          answers=[r['challenger_answer'] for r in group],
                                          ids=[r['item_id'] for r in group])
        for row, record in zip(results[model_key]['per_question'], group):
            assert row['item_id'] == record['item_id']
            row.update(model_key=model_key, source_index=record['source_index'])
        print(f'Metrics completed: {model_key}, n={len(group)}', flush=True)
    # Retain fitted labels/density so later validity subsets use the same reference.
    cache = {'normalized_embeddings': reference['embeddings'],
             **{f'labels_k{k}': a for k,a in reference['labels_by_k'].items()},
             **{f'centers_k{k}': a for k,a in reference['centers_by_k'].items()}}
    if reference['density'] is not None:
        cache.update(density=reference['density'], density_mean_squared_l2=reference['density_mean_squared_l2'])
    temp = out/'metric_reference.npz.tmp'
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **cache)
    temp.replace(out/'metric_reference.npz')
    module_path = Path(__file__).with_name('sample_metrics.py')
    output = {'models': results, 'reference_metadata': reference['metadata'],
              'sample_sha256': sample_hash, 'embeddings_sha256': manifest['embeddings_sha256'],
              'reference_cache_sha256': digest(out/'metric_reference.npz'),
              'reference_item_ids': [r['item_id'] for r in records],
              'source_order': 'model-wise ascending source_index; pooled reference follows sample.jsonl',
              'elapsed_seconds': time.monotonic()-started, 'numpy_version': np.__version__,
              'code_sha256': {'sample_metrics.py': digest(module_path), 'sample_metrics_compute.py': digest(__file__)},
              'definitions': {'rzero_bleu': 'case-sensitive whitespace BLEU4, method1 epsilon=.1; hypothesis earlier source_index, reference later; symmetrized; float32 distances',
                              'rzero_reward_cluster': 'deduplicate nonempty strings, expand occurrences; average linkage distance<.5; empty singleton; lexicographic tie breaks',
                              'standard_self_bleu4': 'leave-one-out multi-reference sentence BLEU4, same tokenizer and smoothing',
                              'lexical_nn': 'maximum R-Zero BLEU; separately NFKC+casefold word3gram Jaccard (no grams => similarity 0)',
                              'scalar_answers': 'whole explicit exact rational literals/fractions only; no answer correctness grading',
                              'vendi': 'raw cosine Gram kernel; percent=100*Vendi/min(subset_n,embedding_dimension)',
                              'dcscore': 'sum of row-softmax diagonal, tau=1,.1,.05',
                              'novelsum': 'existing normalized NovelSum; pooled500 deduplicated exact-vector 10NN squaredL2 density; self included at rank1',
                              'kmeans': 'pooled equal weights; NumPy Lloyd k-means++ n_init10; k10/20/50; seed202611250101; differs from older MiniBatchKMeans'}}
    write_json(out/'metrics.json', output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model-lock', type=Path)
    parser.add_argument('--stage', choices=('all','embed','metrics'), default='all')
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Actual embedding and panel metrics require an allocated sbatch worker')
    out = args.out.resolve()
    records, sample_hash = read_sample(out)
    if args.stage in ('all','embed'):
        encode(out, records, sample_hash, args.model_lock.resolve() if args.model_lock else None)
    if args.stage in ('all','metrics'):
        compute(out, records, sample_hash)


if __name__ == '__main__':
    main()
