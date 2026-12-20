"""Full-cohort and matched-size reports using a shared embedding coordinate system."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from dataset import COHORTS, digest, read_records, write_json
from metrics import common_clusters, cosine_matrix, measure_kernel, normalized, reference_density, vendi_embeddings

HERE = Path(__file__).resolve().parent
PLOTS = [
    ('mean_pairwise_cosine_distance', 'Mean pairwise cosine distance'),
    ('nearest_neighbor_distance', 'Nearest-neighbor cosine distance'),
    ('cluster_entropy', 'Common cluster entropy'), ('vendi_score', 'Vendi Score'),
    ('dcscore', 'DCScore'), ('novelsum', 'NovelSum (official normalized form)'),
]


def save_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def group_indices(records, manifest):
    groups = defaultdict(list)
    for i, row in enumerate(records):
        if row['cohort'] not in COHORTS:
            raise ValueError(f'Unknown cohort: {row["cohort"]}')
        groups[(row['cohort'], row['iteration'])].append(i)
    expected = {(c, it) for c in manifest['cohorts'] for it in manifest['iterations']}
    if set(groups) != expected or any(len(v) < 2 for v in groups.values()):
        raise ValueError('Missing cohort/iteration or fewer than two questions in a group')
    return {key: np.array(groups[key], dtype=np.int64) for key in sorted(groups)}


def matched_plan(groups, size=0, repeats=5, seed=20261122):
    minimum = min(map(len, groups.values()))
    if size < 0 or repeats < 0 or size > minimum:
        raise ValueError(f'Matched size must be 0..{minimum}; repeats must be nonnegative')
    size = size or minimum
    if size < 2:
        raise ValueError('At least two matched questions required')
    plan = {}
    for (cohort, iteration), indices in groups.items():
        samples = []
        for repeat in range(repeats):
            if len(indices) == size:
                local = np.arange(size)
            else:
                rng = np.random.default_rng(np.random.SeedSequence([seed, COHORTS.index(cohort), iteration, repeat]))
                local = np.sort(rng.choice(len(indices), size=size, replace=False))
            samples.append(local)
        plan[(cohort, iteration)] = samples
    return size, plan


def flatten(info, main_k, main_tau):
    row = {key: info[key] for key in ['cohort', 'iteration', 'n_questions', 'n_unique_questions',
                                     'contains_han_fraction', 'mean_pairwise_cosine_distance',
                                     'nearest_neighbor_distance', 'vendi_score', 'novelsum',
                                     'novelsum_without_density']}
    row.update(cluster_entropy=info['clusters'][str(main_k)]['entropy'], cluster_k=main_k,
               dcscore=info['dcscore'][str(main_tau)], dcscore_tau=main_tau)
    for k, stats in info['clusters'].items():
        for field in ['entropy', 'effective_clusters', 'largest_cluster_share', 'occupied_clusters']:
            row[f'cluster_k{k}_{field}'] = stats[field]
    for t, value in info['dcscore'].items():
        row[f'dcscore_tau{t}'] = value
    for t, value in info['near_duplicate_fraction'].items():
        row[f'nn_similarity_ge_{t}'] = value
    return row


def aggregate_matched(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['cohort'], row['iteration'])].append(row)
    output = []
    fixed = {'cohort', 'iteration', 'n_questions', 'cluster_k', 'dcscore_tau'}
    for key in sorted(groups):
        samples = groups[key]
        summary = {k: samples[0][k] for k in samples[0] if k in fixed}
        summary['repeats'] = len(samples)
        for metric in samples[0]:
            if metric in fixed or metric == 'repeat':
                continue
            values = np.array([row[metric] for row in samples], dtype=float)
            summary[metric + '_mean'] = float(values.mean())
            summary[metric + '_std'] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        output.append(summary)
    return output


def plot_results(rows, out, matched=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout='constrained')
    iterations = sorted({r['iteration'] for r in rows})
    for ax, (key, title) in zip(axes.flat, PLOTS):
        for cohort in COHORTS:
            series = sorted((r for r in rows if r['cohort'] == cohort), key=lambda r: r['iteration'])
            if not series:
                continue
            y = [r[key + '_mean'] if matched else r[key] for r in series]
            err = [r[key + '_std'] for r in series] if matched else None
            ax.errorbar([r['iteration'] for r in series], y, yerr=err, fmt='o-', capsize=3, label=cohort)
        ax.set(title=title, xlabel='Iteration', xticks=iterations)
        ax.grid(alpha=.25)
    axes.flat[0].legend(fontsize=8)
    if matched:
        title = f'Matched size n={rows[0]["n_questions"]}; {rows[0]["repeats"]} repeats; bars = sampling SD'
    else:
        title = 'All included questions; group sizes differ (see matched-size comparison)'
    fig.suptitle(title)
    stem = 'diversity_matched' if matched else 'diversity_full'
    for suffix in ['png', 'pdf']:
        fig.savefig(out / f'{stem}.{suffix}', dpi=180)
    plt.close(fig)


def run_metrics(data, embeddings, out, clusters=(25, 50, 100), temperatures=(1.0, .1, .05),
                density_k=10, density_power=.5, seed=20261122, matched_size=0, matched_repeats=5):
    from embedding import versions

    records, data_manifest = read_records(data)
    meta = json.loads((embeddings / 'manifest.json').read_text())
    if meta['config']['questions_sha256'] != data_manifest['questions_sha256']:
        raise ValueError('Embedding rows do not belong to this question dataset')
    if digest(embeddings / 'embeddings.npy') != meta['embeddings_sha256']:
        raise ValueError('Embedding checksum mismatch')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Use a new metrics directory: {out}')
    x = normalized(np.load(embeddings / 'embeddings.npy', allow_pickle=False))
    if len(x) != len(records) or list(x.shape) != meta['shape']:
        raise ValueError('Embedding shape does not match question rows')
    groups = group_indices(records, data_manifest)
    sample_size, plan = matched_plan(groups, matched_size, matched_repeats, seed)
    if not clusters or len(set(clusters)) != len(clusters) or not temperatures or any(t <= 0 for t in temperatures):
        raise ValueError('Distinct cluster counts and positive temperatures required')
    out.mkdir(parents=True, exist_ok=True)
    # Equal total fitting weight per cohort/iteration; within-group metric
    # calculations still preserve every actual occurrence and its frequency.
    weights = np.empty(len(records), dtype=np.float32)
    for indices in groups.values():
        weights[indices] = len(records) / (len(groups) * len(indices))
    shared_labels = {}
    for k in clusters:
        print(f'Fitting shared clusters: k={k}, all {len(x)} question records', flush=True)
        labels, centers = common_clusters(x, k, seed, sample_weight=weights)
        shared_labels[k] = labels
        np.savez(out / f'clusters_{k}.npz', labels=labels, centers=centers)
    print('Exact NovelSum density: unique embeddings from both cohorts/all iterations', flush=True)
    density, mean_l2, ref_count = reference_density(x, density_k, density_power)
    np.savez(out / 'novelsum_density.npz', density=density, mean_squared_l2=mean_l2)
    results, flat, matched_rows, examples, sample_indices = [], [], [], [], {}
    main_k = 50 if 50 in clusters else clusters[0]
    main_tau = 1.0 if 1.0 in temperatures else temperatures[0]

    def info_for(key, indices, score):
        subset = [records[i] for i in indices]
        return {'cohort': key[0], 'iteration': key[1], 'n_questions': len(indices),
                'n_unique_questions': len({r['question'] for r in subset}),
                'contains_han_fraction': sum(r['contains_han'] for r in subset) / len(subset), **score}

    with (out / 'nearest_neighbors.jsonl').open('w') as neighbor_file:
        for key, indices in groups.items():
            cohort, iteration = key
            print(f'Full metrics: {cohort} iteration {iteration}, n={len(indices)}', flush=True)
            subset = [records[i] for i in indices]
            labels = {k: v[indices] for k, v in shared_labels.items()}
            kernel = cosine_matrix(x[indices])
            vs = vendi_embeddings(x[indices]) if len(indices) > x.shape[1] else None
            score, neighbor, similarity = measure_kernel(kernel, labels, density[indices], temperatures,
                                                         vendi_override=vs)
            info = info_for(key, indices, score)
            results.append(info)
            flat.append(flatten(info, main_k, main_tau))
            for i, j in enumerate(neighbor):
                record = {'cohort': cohort, 'iteration': iteration, 'exposure_id': subset[i]['exposure_id'],
                          'neighbor_exposure_id': subset[j]['exposure_id'], 'cosine_similarity': float(similarity[i]),
                          'question': subset[i]['question'], 'neighbor': subset[j]['question']}
                neighbor_file.write(json.dumps(record, ensure_ascii=False) + '\n')
            for cluster in range(main_k):
                members = [r for r, c in zip(subset, labels[main_k]) if c == cluster]
                if members:
                    unique = list(dict.fromkeys(r['question'] for r in members))
                    examples.append({'cohort': cohort, 'iteration': iteration, 'cluster': cluster,
                                     'n_questions': len(members), 'examples': unique[:5]})
            for repeat, local in enumerate(plan[key]):
                selected = indices[local]
                sample_indices[f'{cohort}_iter{iteration}_repeat{repeat}'] = selected
                if len(local) == len(indices):
                    selected_score = score  # Entire Solver group; no resampling uncertainty.
                else:
                    sublabels = {k: v[local] for k, v in labels.items()}
                    vs = vendi_embeddings(x[selected]) if len(local) > x.shape[1] else None
                    selected_score, _, _ = measure_kernel(kernel[np.ix_(local, local)], sublabels,
                                                          density[selected], temperatures, vendi_override=vs)
                row = flatten(info_for(key, selected, selected_score), main_k, main_tau)
                row['repeat'] = repeat
                matched_rows.append(row)
            write_json(out / 'groups' / f'{cohort}_iter{iteration}.json', info)
            save_csv(out / 'summary.csv', flat)

    matched = aggregate_matched(matched_rows)
    config = {
        'clusters': list(clusters), 'main_cluster_k': main_k, 'temperatures': list(temperatures),
        'main_dcscore_tau': main_tau, 'seed': seed, 'density_neighbors': density_k,
        'density_power': density_power, 'density_reference_unique_vectors': ref_count,
        'density_reference': 'union of all included cohort embeddings; exact embedding deduplication',
        'cluster_reference': 'all included rows; equal total fitting weight per cohort/iteration',
        'novelsum_proximity_power': 1, 'novelsum_self_distance_included': True,
        'novelsum_aggregation': 'official normalized mean of rank-weighted row averages',
        'representation': 'uncentered L2-normalized full embeddings; cosine Gram kernel',
        'full_analysis': True, 'matched_size': sample_size, 'matched_repeats': matched_repeats,
        'matched_sampling': 'without replacement over occurrence rows; repeated texts retained',
        'matched_error_bars': 'standard deviation across subsamples, not a confidence interval',
    }
    write_json(out / 'results.json', {'config': config, 'groups': results, 'matched_groups': matched})
    save_csv(out / 'cohort_counts.csv', data_manifest.get('groups', []))
    write_json(out / 'cluster_examples.json', examples)
    plot_results(flat, out)
    if matched:
        save_csv(out / 'matched_summary.csv', matched)
        save_csv(out / 'matched_repeats.csv', matched_rows)
        np.savez_compressed(out / 'matched_indices.npz', **sample_indices)
        plot_results(matched, out, matched=True)
    write_json(out / 'manifest.json', {
        'schema': 2, 'n_records': len(records), 'n_groups': len(groups),
        'data_manifest_sha256': digest(data / 'manifest.json'),
        'embedding_manifest_sha256': digest(embeddings / 'manifest.json'),
        'settings': config, 'versions': versions(),
        'code_sha256': {p.name: digest(p) for p in HERE.glob('*.py')},
    })
