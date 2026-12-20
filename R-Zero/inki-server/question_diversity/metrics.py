"""Six embedding-based metrics. All computations use one fixed representation."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigvalsh
from scipy.special import logsumexp
from sklearn.cluster import MiniBatchKMeans


def normalized(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError('Expected at least two finite embedding vectors')
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError('Zero embedding vector')
    return x / norms


def cosine_matrix(x):
    x = normalized(x)
    k = x @ x.T
    # Only correct roundoff. Do not zero negative cosines: that can break PSD.
    k = np.clip((k + k.T) / 2, -1, 1)
    np.fill_diagonal(k, 1)
    return k


def mean_cosine_distance(k):
    n = len(k)
    return float((n * n - k.sum()) / (n * (n - 1)))


def nearest_neighbors(k):
    others = k.copy()
    np.fill_diagonal(others, -np.inf)
    indices = np.argmax(others, axis=1)
    similarity = others[np.arange(len(k)), indices]
    return indices, similarity


def vendi(k):
    return _spectral_diversity(k / len(k))


def _spectral_diversity(matrix):
    values = eigvalsh(matrix, check_finite=True)
    if values.min() < -1e-8:
        raise ValueError('Vendi requires a positive-semidefinite kernel')
    values = np.maximum(values, 0)
    values /= values.sum()
    positive = values[values > 0]
    return float(np.exp(-np.dot(positive, np.log(positive))))


def vendi_embeddings(x):
    """Exact dual computation when embedding dimension is smaller than sample count."""
    x = normalized(x)
    matrix = x.T @ x if x.shape[1] < len(x) else x @ x.T
    return _spectral_diversity(matrix / len(x))


def dcscore(k, tau=1.0):
    if tau <= 0:
        raise ValueError('DCScore temperature must be positive')
    logits = k / tau
    return float(np.exp(np.diag(logits) - logsumexp(logits, axis=1)).sum())


def cluster_statistics(labels, n_clusters):
    counts = np.bincount(labels, minlength=n_clusters)
    p = counts / counts.sum()
    positive = p[p > 0]
    entropy = float(-np.dot(positive, np.log(positive)))
    return {
        'entropy': entropy, 'effective_clusters': float(np.exp(entropy)),
        'normalized_entropy': entropy / np.log(n_clusters),
        'occupied_clusters': int(np.count_nonzero(counts)),
        'largest_cluster_share': float(p.max()), 'counts': counts.tolist(),
    }


def common_clusters(x, k, seed=20261122, sample_weight=None):
    if k < 2 or k > len(x):
        raise ValueError('Cluster count must be in [2, sample count]')
    # Fit once on pooled iterations; never fit separate coordinate systems.
    model = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3,
                           batch_size=2048, max_iter=100, reassignment_ratio=0.01)
    labels = model.fit_predict(np.asarray(x, dtype=np.float32), sample_weight=sample_weight)
    return labels, model.cluster_centers_


def reference_density(x, neighbors=10, power=0.5, block_size=256, epsilon=1e-9):
    """NovelSum official density: inverse mean squared L2 distance, raised to beta.

    Reference = pooled analyzed cohorts, with exactly duplicate embedding rows
    removed, as in upstream FaissIndex. Every query is in that reference; remove
    its own reference index explicitly. No approximate nearest-neighbor search.
    """
    x = np.asarray(x, dtype=np.float64)
    reference, inverse = np.unique(x, axis=0, return_inverse=True)
    if neighbors < 1 or len(reference) <= neighbors or power < 0:
        raise ValueError('Density needs more unique reference vectors than neighbors')
    norms = np.einsum('ij,ij->i', reference, reference)
    mean_squared = np.empty(len(reference))
    for start in range(0, len(reference), block_size):
        stop = min(start + block_size, len(reference))
        q = reference[start:stop]
        distance = np.maximum(norms[start:stop, None] + norms[None, :] - 2 * q @ reference.T, 0)
        distance[np.arange(stop - start), np.arange(start, stop)] = np.inf
        closest = np.partition(distance, neighbors - 1, axis=1)[:, :neighbors]
        mean_squared[start:stop] = closest.mean(axis=1)
    density = (mean_squared + epsilon) ** (-power)
    return density[inverse], mean_squared[inverse], len(reference)


def novelsum(k, density, proximity_power=1.0):
    """Official normalized NovelSum aggregation, including zero self-distance.

    Upstream novelsum.py returns the mean of rank-weighted row averages, not an
    unnormalized sum. Density multiplies the source row, not the neighbor column.
    """
    if proximity_power < 0 or len(density) != len(k):
        raise ValueError('Invalid NovelSum parameters')
    distance = np.maximum(1 - k, 0)
    np.fill_diagonal(distance, 0)
    ordered = np.sort(distance, axis=1)
    weights = np.arange(1, len(k) + 1, dtype=np.float64) ** (-proximity_power)
    per_question = (ordered @ weights) / weights.sum() * np.asarray(density)
    return float(per_question.mean())


def measure(x, labels_by_k, density, temperatures=(1.0, 0.1, 0.05), thresholds=(0.8, 0.9, 0.95)):
    x = np.asarray(x)
    k = cosine_matrix(x)
    override = vendi_embeddings(x) if len(x) > x.shape[1] else None
    return measure_kernel(k, labels_by_k, density, temperatures, thresholds, override)


def measure_kernel(k, labels_by_k, density, temperatures=(1.0, 0.1, 0.05),
                   thresholds=(0.8, 0.9, 0.95), vendi_override=None):
    """Reuse a full kernel and exact submatrices for matched-size comparisons."""
    neighbor, similarity = nearest_neighbors(k)
    result = {
        'mean_pairwise_cosine_distance': mean_cosine_distance(k),
        'nearest_neighbor_distance': float(np.mean(1 - similarity)),
        'nearest_neighbor_similarity_quantiles': dict(zip(
            ['p10', 'p50', 'p90', 'p99'], np.quantile(similarity, [0.1, 0.5, 0.9, 0.99]).tolist())),
        'near_duplicate_fraction': {str(t): float(np.mean(similarity >= t)) for t in thresholds},
        'clusters': {str(c): cluster_statistics(labels, c) for c, labels in labels_by_k.items()},
        'vendi_score': vendi(k) if vendi_override is None else vendi_override,
        'dcscore': {str(t): dcscore(k, t) for t in temperatures},
        'novelsum': novelsum(k, density),
        'novelsum_without_density': novelsum(k, np.ones(len(k))),
    }
    return result, neighbor, similarity
