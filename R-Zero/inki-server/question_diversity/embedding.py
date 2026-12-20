"""Pinned Qwen3 embedding snapshot and symmetric, question-only encoding."""
from __future__ import annotations

from importlib.metadata import version
import json
import os
from pathlib import Path

import numpy as np

from dataset import digest, read_records, write_json

MODEL_ID = 'Qwen/Qwen3-Embedding-4B'


def versions():
    return {p: version(p) for p in ['numpy', 'scipy', 'scikit-learn', 'torch',
                                  'transformers', 'huggingface-hub', 'pyarrow', 'matplotlib']}


def prepare_model(cache: Path, lock: Path, revision='main', token_file=None):
    from huggingface_hub import HfApi, snapshot_download
    if lock.exists():
        raise FileExistsError(f'Model already pinned at {lock}; use a different lock to change it')
    token_file = Path(token_file or os.environ.get(
        'QD_HF_TOKEN_PATH', '/home/nas_main/youngwoo/home/inki/.hf-inki/token'))
    token = token_file.read_text().strip()
    if not token:
        raise ValueError(f'Empty HF token file: {token_file}')
    print(f'Authentication token file: {token_file}', flush=True)
    # Pass the requested credential explicitly to both calls. Ambient HF_TOKEN
    # or HF_TOKEN_PATH may belong to another account on this shared login node.
    commit = HfApi().model_info(MODEL_ID, revision=revision, token=token).sha
    path = snapshot_download(MODEL_ID, revision=commit, cache_dir=str(cache),
                             token=token,
                             allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja'])
    write_json(lock, {'model_id': MODEL_ID, 'revision': commit, 'snapshot': str(Path(path).resolve())})
    print(f'Model pinned: {MODEL_ID}@{commit}', flush=True)


def encode(data: Path, out: Path, lock: Path, batch_size=16, max_tokens=8192, instruction=''):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    records, data_manifest = read_records(data)
    model_lock = json.loads(lock.read_text())
    if model_lock['model_id'] != MODEL_ID:
        raise ValueError(f'This analysis is configured for {MODEL_ID}')
    config = {'questions_sha256': data_manifest['questions_sha256'], 'model': model_lock,
              'batch_size': batch_size, 'max_tokens': max_tokens, 'instruction': instruction,
              'pooling': 'last_nonpadding_token', 'normalization': 'L2_float32',
              'dtype': 'bfloat16', 'attention': 'sdpa', 'truncation': False}
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old['config'] != config or digest(out / 'embeddings.npy') != old['embeddings_sha256']:
            raise ValueError('Existing embedding cache does not match inputs/settings')
        print(f'Reusing verified embeddings: {out}', flush=True)
        return old
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run embedding inference through sbatch; use submit.sh')
    if batch_size <= 0 or not 1 <= max_tokens <= 32768:
        raise ValueError('Positive batch size and max_tokens <= 32768 required')
    snapshot = Path(model_lock['snapshot'])
    if not snapshot.is_dir():
        raise FileNotFoundError(f'Prepare pinned model on NAS first: {snapshot}')
    if not torch.cuda.is_available():
        raise RuntimeError('This embedding stage requires its allocated GPU')
    out.mkdir(parents=True, exist_ok=True)
    unique_questions = list(dict.fromkeys(r['question'] for r in records))
    lookup = {q: i for i, q in enumerate(unique_questions)}
    texts = [f'Instruct: {instruction}\nQuery:{q}' if instruction else q for q in unique_questions]
    tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side='left', local_files_only=True)
    lengths = np.array([len(x) for x in tokenizer(texts, truncation=False, padding=False)['input_ids']])
    if lengths.max() > max_tokens:
        raise ValueError(f'{sum(lengths > max_tokens)} questions exceed {max_tokens} tokens; '
                         f'maximum={lengths.max()}. Increase --max-tokens; truncation is forbidden.')
    model = AutoModel.from_pretrained(snapshot, local_files_only=True,
                                     torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    model = model.eval().to('cuda:0')
    torch.backends.cuda.matmul.allow_tf32 = False
    order = np.argsort(lengths, kind='stable')
    encoded = None
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch = tokenizer([texts[i] for i in indices], padding=True,
                              truncation=False, return_tensors='pt').to('cuda:0')
            hidden = model(**batch).last_hidden_state
            # All rows have left padding, so the last token is always nonpadding.
            vectors = F.normalize(hidden[:, -1, :].float(), dim=-1).cpu().numpy()
            if encoded is None:
                encoded = np.empty((len(texts), vectors.shape[1]), dtype=np.float32)
            encoded[indices] = vectors
            if start % (batch_size * 50) == 0:
                print(f'Embedded {min(start + batch_size, len(order))}/{len(order)} unique questions', flush=True)
    if not np.isfinite(encoded).all():
        raise ValueError('Non-finite embedding')
    # Encoding deduplicates work only; expanding this index restores every exposure.
    expanded = encoded[[lookup[r['question']] for r in records]]
    temp = out / 'embeddings.npy.tmp'
    with temp.open('wb') as f:
        np.save(f, expanded, allow_pickle=False)
    temp.replace(out / 'embeddings.npy')
    manifest = {'config': config, 'shape': list(expanded.shape),
                'unique_encoded_questions': len(texts), 'truncated_questions': 0,
                'token_lengths': dict(zip(['min', 'p50', 'p95', 'max'],
                                         np.quantile(lengths, [0, .5, .95, 1]).tolist())),
                'versions': versions(), 'embeddings_sha256': digest(out / 'embeddings.npy')}
    write_json(manifest_path, manifest)
    return manifest
