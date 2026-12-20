"""CPU-only metrics for a fixed, equally sampled question panel.

No model loading, validity inference, file I/O, or package installation occurs here.
Call fit_embedding_reference ONCE on the pooled panel; pass indices into that
reference to analyze_group for model/validity subsets. Preserve source order.

Embedding formulas follow ../question_diversity/metrics.py (raw cosine kernel,
uncentered Vendi, DCScore, and normalized NovelSum with pooled reference density).
The dependency-free common clustering is Lloyd K-means++ (10 restarts), NOT the
older pipeline's sklearn MiniBatchKMeans. Neither is spherical K-means: inputs
are L2 normalized but the arithmetic-mean centers are not renormalized.

R-Zero BLEU follows reward/challenger_reward.py: whitespace split, case-sensitive
BLEU-4, uniform weights, NLTK method1 smoothing epsilon=.1, no auto-reweight.
Only hypothesis i/reference j for i<j is computed and copied symmetrically.
Consequently this score depends on input order. The reward clustering additionally
deduplicates nonempty strings before computing distances, expands occurrences,
then uses average linkage at distance<.5; empty strings are singleton clusters.
This is distinct from conventional leave-one-out, multi-reference Self-BLEU.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import math
import re
import unicodedata

import numpy as np

DEFAULT_SEED = 202611250101
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def _text(value):
    if not isinstance(value, str):
        raise TypeError('Questions must be strings; missing questions must be handled upstream')
    return value


def _normalized_text(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def _words(text):
    return _WORD.findall(_normalized_text(text))


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i+n]) for i in range(max(0, len(tokens)-n+1)))


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def normalize_answer(answer):
    """Conservative whole-answer parsing, never extraction from prose or a list.

    Accept signed integer/decimal/scientific literals, a/b, and LaTeX fractions
    of such literals, optionally enclosed by whole math/boxed wrappers. Fraction
    arithmetic is exact. Expressions, units, equations, tuples, proof text and
    named constants are not guessed to be zero/one. Booleans are not integers.
    """
    result = {'answer_parse_status': 'missing', 'answer_kind': 'missing',
              'answer_normalized_rational': None, 'answer_is_zero': None,
              'answer_is_one': None, 'answer_is_zero_or_one': None}
    if answer is None or (isinstance(answer, str) and not answer.strip()):
        return result
    if isinstance(answer, bool) or not isinstance(answer, (str, int, float)):
        result.update(answer_parse_status='non_scalar', answer_kind='structured')
        return result
    s = str(answer).strip().replace('\u2212', '-')
    # Only unwrap a delimiter when it encloses the entire answer.
    for _ in range(8):
        old = s
        for left, right in ((r'\(', r'\)'), (r'\[', r'\]'), ('$$', '$$'), ('$', '$')):
            if s.startswith(left) and s.endswith(right) and len(s) >= len(left)+len(right):
                s = s[len(left):-len(right)].strip()
                break
        else:
            match = re.fullmatch(r'\\(?:boxed|fbox)\{(.*)\}', s, re.DOTALL)
            if match:
                inner = match.group(1)
                depth = 0
                balanced = True
                for char in inner:
                    depth += (char == '{') - (char == '}')
                    if depth < 0:
                        balanced = False
                if balanced and depth == 0:
                    s = inner.strip()
        if s == old:
            break
    compact = re.sub(r'\s+', '', s)
    literal = re.fullmatch(_NUMBER, compact)
    ratio = re.fullmatch(rf'({_NUMBER})/({_NUMBER})', compact)
    latex = re.fullmatch(rf'([+-]?)\\(?:frac|dfrac|tfrac)\{{({_NUMBER})\}}\{{({_NUMBER})\}}', compact)
    try:
        # Bound parser work on arbitrary outputs; oversized scalars remain unparsed.
        if len(compact) > 1000 or any(abs(int(e)) > 1000 for e in re.findall(r'[eE]([+-]?\d+)', compact)):
            raise ValueError('Oversized numeric literal')
        if literal:
            value = Fraction(compact)
        elif ratio:
            value = Fraction(ratio[1]) / Fraction(ratio[2])
        elif latex:
            value = Fraction(latex[2]) / Fraction(latex[3])
            if latex[1] == '-':
                value = -value
        else:
            value = None
    except (ValueError, ZeroDivisionError, OverflowError):
        value = None
    if value is not None:
        result.update(answer_parse_status='scalar', answer_kind='rational',
                      answer_normalized_rational=str(value), answer_is_zero=value == 0,
                      answer_is_one=value == 1, answer_is_zero_or_one=value in (0, 1))
    elif re.search(r'\b(?:proof|qed|therefore|hence|because|prove|shown)\b', s, re.I):
        result.update(answer_parse_status='non_scalar', answer_kind='proof_or_explanation')
    elif any(char in s for char in ',;=') or re.search(r'\b(?:or|and)\b', s, re.I) or s.startswith(('[', '{', r'\{')):
        result.update(answer_parse_status='non_scalar', answer_kind='list_set_or_equation')
    elif re.search(r'[A-Za-z]{2,}\s+[A-Za-z]{2,}', s) or s.casefold() in {'yes', 'no', 'none', 'true', 'false', 'impossible'}:
        result.update(answer_parse_status='non_scalar', answer_kind='text')
    else:
        result.update(answer_parse_status='unparseable', answer_kind='unsupported_scalar_or_text')
    return result


def question_metrics(question, answer=None):
    """Unicode codepoint/whitespace-word counts and normalized word n-grams.

    Lexical words are NFKC+casefold Unicode alphanumeric runs (internal apostrophes
    retained). Numbers remain tokens; punctuation/LaTeX control characters are
    delimiters. Distinct-n=unique n-grams/total windows; repetition=1-distinct-n.
    These ratios are null if a question has fewer than n tokens. Character
    3/5-grams use NFKC+casefold text with whitespace collapsed; raw character
    counts/distinctness retain original codepoints and whitespace.
    """
    question = _text(question)
    words = _words(question)
    chars = Counter(question)
    out = {'character_count': len(question), 'nonspace_character_count': sum(not c.isspace() for c in question),
           'whitespace_word_count': len(question.split()), 'lexical_word_count': len(words),
           'unique_character_count': len(chars),
           'character_distinct_fraction': len(chars)/len(question) if question else None,
           'character_repeat_excess_fraction': 1-len(chars)/len(question) if question else None}
    normalized_chars = _normalized_text(question)
    for order in (3, 5):
        counts = _ngrams(normalized_chars, order)
        total = sum(counts.values())
        out.update({f'character_{order}gram_count': total, f'character_{order}gram_unique_count': len(counts),
                    f'character_distinct_{order}': len(counts)/total if total else None,
                    f'character_repeat_excess_{order}': 1-len(counts)/total if total else None})
    for n in (1, 2, 3, 4):
        counts = _ngrams(words, n)
        total = sum(counts.values())
        out.update({f'word_{n}gram_count': total, f'word_{n}gram_unique_count': len(counts),
                    f'word_distinct_{n}': len(counts)/total if total else None,
                    f'word_repeat_excess_{n}': 1-len(counts)/total if total else None})
    out.update(normalize_answer(answer))
    return out


def _bleu(hypothesis, references, hyp_counts=None, ref_counts=None):
    """NLTK sentence_bleu defaults, including zero-unigram early return."""
    if not hypothesis or not references:
        return 0.0
    hc = hyp_counts or [_ngrams(hypothesis, n) for n in (1, 2, 3, 4)]
    rc = ref_counts
    if rc is None:
        rc = []
        for n in (1, 2, 3, 4):
            maximum = Counter()
            for ref in references:
                maximum |= _ngrams(ref, n)
            rc.append(maximum)
    precisions = []
    for n, (counts, maximum) in enumerate(zip(hc, rc), 1):
        numerator = sum(min(count, maximum.get(gram, 0)) for gram, count in counts.items())
        if n == 1 and numerator == 0:
            return 0.0
        precisions.append((numerator if numerator else .1) / max(1, sum(counts.values())))
    length = len(hypothesis)
    closest = min((len(ref) for ref in references), key=lambda x: (abs(x-length), x))
    bp = 1.0 if length > closest else math.exp(1-closest/length)
    return float(bp * math.exp(math.fsum(.25*math.log(p) for p in precisions)))


def rzero_bleu_similarity(questions):
    """Literal reward _bleu_distance_matrix convention, float32 roundoff included."""
    tokens = [_text(q).split() for q in questions]
    counts = [[_ngrams(t, n) for n in (1, 2, 3, 4)] for t in tokens]
    distance = np.zeros((len(tokens), len(tokens)), dtype=np.float32)
    for i in range(len(tokens)):
        for j in range(i+1, len(tokens)):
            distance[i, j] = distance[j, i] = 1-_bleu(tokens[i], [tokens[j]], counts[i], counts[j])
    return 1-distance.astype(np.float64)


def _average_linkage(distance, threshold=.5):
    """Exact average linkage; deterministic lexicographic tie-breaking.

    sklearn's tied-distance merge order is not a public contract. Untied merges
    and resulting partitions match; tie handling is explicitly fixed here.
    """
    n = len(distance)
    if not n:
        return np.empty(0, dtype=np.int64)
    d = np.array(distance, dtype=float, copy=True)
    np.fill_diagonal(d, np.inf)
    members = {i: [i] for i in range(n)}
    while len(members) > 1:
        i, j = np.unravel_index(np.argmin(d), d.shape)
        if d[i, j] >= threshold:
            break
        wi, wj = len(members[i]), len(members[j])
        for other in members:
            if other not in (i, j):
                d[i, other] = d[other, i] = (wi*d[i, other]+wj*d[j, other])/(wi+wj)
        members[i].extend(members.pop(j))
        d[j, :] = d[:, j] = np.inf
        d[i, i] = np.inf
    labels = np.empty(n, dtype=np.int64)
    for label, group in enumerate(members.values()):
        labels[group] = label
    return labels


def cluster_statistics(labels, n_clusters):
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=n_clusters)
    n = int(counts.sum())
    p = counts/n if n else np.zeros(n_clusters)
    positive = p[p > 0]
    entropy = float(-np.dot(positive, np.log(positive)))
    return {'entropy': entropy, 'effective_clusters': float(np.exp(entropy)) if n else 0.,
            'normalized_entropy': entropy/math.log(n_clusters) if n_clusters > 1 else 0.,
            'occupied_clusters': int(np.count_nonzero(counts)),
            'largest_cluster_share': float(p.max()) if n else None, 'counts': counts.tolist()}


def rzero_reward_clusters(questions, threshold=.5):
    """Mirror reward dedup/expand/empty handling, not a training reward call."""
    unique = list(dict.fromkeys(q for q in questions if q))
    lookup = {q: i for i, q in enumerate(unique)}
    present = [i for i, q in enumerate(questions) if q]
    labels = np.empty(len(questions), dtype=np.int64)
    if present:
        ids = [lookup[questions[i]] for i in present]
        kernel = rzero_bleu_similarity(unique)
        sub = _average_linkage((1-kernel)[np.ix_(ids, ids)], threshold)
        labels[present] = sub
        next_label = int(sub.max())+1
    else:
        next_label = 0
    for i, q in enumerate(questions):
        if not q:
            labels[i] = next_label
            next_label += 1
    stats = cluster_statistics(labels, next_label)
    counts = np.asarray(stats['counts'])
    shares = counts[labels]/len(labels) if len(labels) else np.empty(0)
    return labels, shares, stats


def lexical_metrics(questions, answers=None, ids=None):
    questions = list(questions)
    n = len(questions)
    ids = list(range(n)) if ids is None else list(ids)
    answers = [None]*n if answers is None else list(answers)
    if len(ids) != n or len(answers) != n:
        raise ValueError('Questions, answers and ids must have equal lengths')
    rows = [dict(item_id=uid, **question_metrics(q, a)) for uid, q, a in zip(ids, questions, answers)]
    tokens = [q.split() for q in questions]
    token_counts = [[_ngrams(t, order) for order in (1, 2, 3, 4)] for t in tokens]
    bleu = rzero_bleu_similarity(questions)
    normalized_words = [_words(q) for q in questions]
    grams = [set(_ngrams(t, 3)) for t in normalized_words]
    jaccard = np.eye(n)
    for i in range(n):
        for j in range(i+1, n):
            union = grams[i] | grams[j]
            jaccard[i, j] = jaccard[j, i] = len(grams[i] & grams[j])/len(union) if union else 0.
    cluster_labels, cluster_shares, cluster_stats = rzero_reward_clusters(questions)
    for i, row in enumerate(rows):
        row.update(rzero_bleu_cluster=int(cluster_labels[i]), rzero_bleu_cluster_share=float(cluster_shares[i]))
        for name, matrix in (('rzero_bleu', bleu), ('word3gram_jaccard', jaccard)):
            candidate = matrix[i].copy()
            candidate[i] = -np.inf
            j = int(candidate.argmax()) if n > 1 else None
            row.update({f'{name}_nn_id': ids[j] if j is not None else None,
                        f'{name}_nn_similarity': float(candidate[j]) if j is not None else None,
                        f'{name}_mean_similarity': float((matrix[i].sum()-matrix[i, i])/(n-1)) if n > 1 else None})
        refs = [t for j, t in enumerate(tokens) if j != i]
        if n > 1:
            maximum = [Counter() for _ in range(4)]
            for j in range(n):
                if i != j:
                    for order in range(4):
                        maximum[order] |= token_counts[j][order]
            row['standard_self_bleu4'] = _bleu(tokens[i], refs, token_counts[i], maximum)
        else:
            row['standard_self_bleu4'] = None
    summary = {'n': n, 'exact_unique_questions': len(set(questions)),
               'normalized_unique_questions': len({_normalized_text(q) for q in questions}),
               'exact_duplicate_excess_fraction': 1-len(set(questions))/n if n else None,
               'normalized_duplicate_excess_fraction': 1-len({_normalized_text(q) for q in questions})/n if n else None,
               'rzero_pairwise_bleu_mean': _mean([r['rzero_bleu_mean_similarity'] for r in rows]) if n > 1 else None,
               'rzero_bleu_nn_mean': _mean([r['rzero_bleu_nn_similarity'] for r in rows]) if n > 1 else None,
               'word3gram_jaccard_nn_mean': _mean([r['word3gram_jaccard_nn_similarity'] for r in rows]) if n > 1 else None,
               'standard_self_bleu4_mean': _mean([r['standard_self_bleu4'] for r in rows]) if n > 1 else None,
               'rzero_bleu_cluster_count': cluster_stats['occupied_clusters'],
               'rzero_bleu_cluster_entropy': cluster_stats['entropy'],
               'rzero_bleu_cluster_effective_count': cluster_stats['effective_clusters'],
               'rzero_bleu_cluster_max_share': cluster_stats['largest_cluster_share'],
               'rzero_bleu_cluster_share_mean': _mean(cluster_shares)}
    scalar = [r for r in rows if r['answer_parse_status'] == 'scalar']
    summary['answer_scalar_count'] = len(scalar)
    summary['answer_scalar_coverage'] = len(scalar)/n if n else None
    for status in ('missing', 'non_scalar', 'unparseable'):
        summary[f'answer_{status}_count'] = sum(r['answer_parse_status'] == status for r in rows)
    for name in ('zero', 'one', 'zero_or_one'):
        count = sum(bool(r[f'answer_is_{name}']) for r in scalar)
        summary.update({f'answer_{name}_count': count,
                        f'answer_{name}_fraction_all': count/n if n else None,
                        f'answer_{name}_fraction_scalar': count/len(scalar) if scalar else None})
    for order in (1, 2, 3, 4):
        counts = Counter()
        for words in normalized_words:
            counts.update(_ngrams(words, order))
        total = sum(counts.values())
        summary[f'corpus_word_distinct_{order}'] = len(counts)/total if total else None
        summary[f'corpus_word_repeat_excess_{order}'] = 1-len(counts)/total if total else None
    for key in ('character_count', 'nonspace_character_count', 'whitespace_word_count', 'lexical_word_count',
                'character_distinct_fraction', 'character_repeat_excess_fraction',
                *(f'character_distinct_{i}' for i in (3, 5)),
                *(f'character_repeat_excess_{i}' for i in (3, 5)), *(f'word_distinct_{i}' for i in range(1, 5)),
                *(f'word_repeat_excess_{i}' for i in range(1, 5))):
        summary[key+'_mean'] = _mean([r[key] for r in rows if r[key] is not None])
    return {'summary': summary, 'per_question': rows}


def _normalize(embeddings):
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError('Expected a finite N-by-d embedding matrix, d>0')
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError('Zero embedding vector')
    return x/norms


def _kmeans(x, k, seed, n_init=10, max_iter=300, tolerance=1e-6):
    """Lloyd with vanilla D-squared k-means++ seeding; lowest-index tie wins."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centers = [x[int(rng.integers(len(x)))].copy()]
        closest = np.sum((x-centers[0])**2, axis=1)
        for _ in range(1, k):
            total = closest.sum()
            index = int(rng.choice(len(x), p=closest/total)) if total > 0 else int(rng.integers(len(x)))
            centers.append(x[index].copy())
            closest = np.minimum(closest, np.sum((x-centers[-1])**2, axis=1))
        centers = np.asarray(centers)
        for iteration in range(max_iter):
            distance = np.maximum(np.sum(x*x, axis=1)[:, None]+np.sum(centers*centers, axis=1)[None, :]-2*x@centers.T, 0)
            labels = distance.argmin(axis=1)
            updated = centers.copy()
            for cluster in range(k):
                if np.any(labels == cluster):
                    updated[cluster] = x[labels == cluster].mean(axis=0)
            shift = float(np.linalg.norm(updated-centers))
            centers = updated
            if shift <= tolerance:
                break
        distance = np.maximum(np.sum(x*x, axis=1)[:, None]+np.sum(centers*centers, axis=1)[None, :]-2*x@centers.T, 0)
        labels = distance.argmin(axis=1)
        inertia = float(distance[np.arange(len(x)), labels].sum())
        if best is None or inertia < best[0]:
            best = inertia, labels.copy(), centers.copy(), iteration+1
    return best


def fit_embedding_reference(embeddings, cluster_ks=(10, 20, 50), seed=DEFAULT_SEED,
                            density_neighbors=10, kmeans_n_init=10):
    """Fit on the pooled panel once; all observations receive equal weight.

    Exact duplicate normalized rows are deduplicated ONLY for NovelSum density.
    Insufficient unique reference rows produces unavailable density, not a changed
    neighbor count. Cluster empty bins remain in distributions and denominators.
    """
    x = _normalize(embeddings)
    if not len(x):
        raise ValueError('Reference panel must be nonempty')
    if density_neighbors < 1 or kmeans_n_init < 1:
        raise ValueError('Positive density neighbor count and restart count required')
    labels, centers, diagnostics = {}, {}, {}
    for k in cluster_ks:
        if not isinstance(k, (int, np.integer)) or not 2 <= k <= len(x):
            raise ValueError('Cluster counts must be integers in [2,N]')
        inertia, lab, center, iterations = _kmeans(x, int(k), seed, kmeans_n_init)
        labels[int(k)], centers[int(k)] = lab, center
        diagnostics[int(k)] = {'inertia': inertia, 'iterations': iterations, 'occupied': len(np.unique(lab))}
    unique, inverse = np.unique(x, axis=0, return_inverse=True)
    density = mean_squared = None
    if len(unique) > density_neighbors:
        norms = np.einsum('ij,ij->i', unique, unique)
        distance = np.maximum(norms[:, None]+norms[None, :]-2*unique@unique.T, 0)
        np.fill_diagonal(distance, np.inf)
        means = np.partition(distance, density_neighbors-1, axis=1)[:, :density_neighbors].mean(axis=1)
        mean_squared = means[inverse]
        density = (mean_squared+1e-9)**-.5
    return {'embeddings': x, 'labels_by_k': labels, 'centers_by_k': centers,
            'density': density, 'density_mean_squared_l2': mean_squared,
            'metadata': {'seed': int(seed), 'n': len(x), 'dimension': x.shape[1],
                         'kmeans': 'NumPy Lloyd; vanilla k-means++; equal observation weights',
                         'kmeans_n_init': kmeans_n_init, 'kmeans_max_iter': 300, 'kmeans_tolerance': 1e-6,
                         'kmeans_empty_cluster_policy': 'retain previous center',
                         'cluster_diagnostics': diagnostics, 'density_neighbors': density_neighbors,
                         'density_power': .5, 'density_epsilon': 1e-9,
                         'density_unique_reference_rows': len(unique),
                         'density_status': 'available' if density is not None else 'insufficient_unique_reference_rows'}}


def embedding_metrics(reference, indices=None, ids=None, temperatures=(1., .1, .05), thresholds=(.8, .9, .95)):
    """Subset scores reuse pooled cluster labels and density, never refit them."""
    full = reference['embeddings']
    indices = np.arange(len(full)) if indices is None else np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(full)) or len(set(indices.tolist())) != len(indices):
        raise ValueError('Indices must be unique valid panel positions')
    x = full[indices]
    n, dimension = x.shape
    ids = indices.tolist() if ids is None else list(ids)
    if len(ids) != n:
        raise ValueError('IDs must match selected embeddings')
    kernel = np.clip((x@x.T), -1., 1.)
    np.fill_diagonal(kernel, 1.)
    summary = {'n': n, 'embedding_dimension': dimension, 'vendi_upper_bound': min(n, dimension)}
    pairwise = (n*n-kernel.sum())/(n*(n-1)) if n > 1 else None
    summary.update(mean_pairwise_cosine_distance=float(pairwise) if pairwise is not None else None,
                   mean_pairwise_cosine_similarity=float(1-pairwise) if pairwise is not None else None)
    rows = [{'item_id': uid} for uid in ids]
    if n:
        values = np.linalg.eigvalsh((x.T@x if dimension < n else kernel)/n)
        if values.min() < -1e-8:
            raise ValueError('Vendi kernel is not positive semidefinite')
        values = np.maximum(values, 0)
        values /= values.sum()
        positive = values[values > 0]
        vendi = float(np.exp(-np.dot(positive, np.log(positive))))
    else:
        vendi = None
    summary.update(vendi_score=vendi, vendi_percent_of_upper_bound=100*vendi/min(n, dimension) if n else None)
    others = kernel.copy()
    np.fill_diagonal(others, -np.inf)
    neighbors = others.argmax(axis=1) if n > 1 else np.zeros(n, dtype=int)
    nn = others[np.arange(n), neighbors] if n > 1 else np.empty(0)
    summary.update(nearest_neighbor_cosine_similarity_mean=_mean(nn),
                   nearest_neighbor_cosine_distance_mean=_mean(1-nn))
    for quantile, probability in (('p10', .1), ('p50', .5), ('p90', .9), ('p99', .99)):
        summary[f'nearest_neighbor_similarity_{quantile}'] = float(np.quantile(nn, probability)) if n > 1 else None
    for threshold in thresholds:
        summary[f'nearest_neighbor_similarity_ge_{threshold:g}_fraction'] = float(np.mean(nn >= threshold)) if n > 1 else None
    weights = 1/np.arange(1, n+1, dtype=float)
    base_novel = np.sort(np.maximum(1-kernel, 0), axis=1)@weights/weights.sum() if n else np.empty(0)
    density = reference['density'][indices] if reference['density'] is not None else None
    summary['novelsum_without_density'] = _mean(base_novel)
    summary['novelsum'] = _mean(base_novel*density) if density is not None else None
    for i, row in enumerate(rows):
        row.update(embedding_nn_id=ids[int(neighbors[i])] if n > 1 else None,
                   embedding_nn_cosine_similarity=float(nn[i]) if n > 1 else None,
                   embedding_nn_cosine_distance=float(1-nn[i]) if n > 1 else None,
                   embedding_mean_other_cosine_similarity=float((kernel[i].sum()-1)/(n-1)) if n > 1 else None,
                   novelsum_without_density=float(base_novel[i]),
                   novelsum_density=float(density[i]) if density is not None else None,
                   novelsum_contribution=float(base_novel[i]*density[i]) if density is not None else None)
    for tau in temperatures:
        if tau <= 0:
            raise ValueError('Positive DCScore temperature required')
        diagonal = 1/np.exp((kernel-1)/tau).sum(axis=1) if n else np.empty(0)
        summary[f'dcscore_tau_{tau:g}'] = float(diagonal.sum()) if n else None
        for row, value in zip(rows, diagonal):
            row[f'dcscore_contribution_tau_{tau:g}'] = float(value)
    distribution = []
    for k, pooled_labels in reference['labels_by_k'].items():
        subset_labels = np.asarray(pooled_labels)[indices]
        stats = cluster_statistics(subset_labels, k)
        summary.update({f'kmeans_{k}_{key}': value for key, value in stats.items() if key != 'counts'})
        for cluster, count in enumerate(stats['counts']):
            distribution.append({'k': k, 'cluster': cluster, 'count': count, 'fraction': count/n if n else 0.})
        for row, label in zip(rows, subset_labels):
            row[f'kmeans_{k}_cluster'] = int(label)
    return {'summary': summary, 'per_question': rows, 'cluster_distribution': distribution}


def analyze_group(questions, reference, indices, answers=None, ids=None):
    """Convenience API; questions/answers/ids must already follow indices order."""
    questions, indices = list(questions), list(indices)
    if len(questions) != len(indices):
        raise ValueError('Questions and selected panel positions must align')
    ids = indices if ids is None else list(ids)
    lexical = lexical_metrics(questions, answers=answers, ids=ids)
    semantic = embedding_metrics(reference, indices=indices, ids=ids)
    rows = [dict(a, **{k: v for k, v in b.items() if k != 'item_id'})
            for a, b in zip(lexical['per_question'], semantic['per_question'])]
    return {'summary': dict(lexical['summary'], **semantic['summary']), 'per_question': rows,
            'cluster_distribution': semantic['cluster_distribution']}
