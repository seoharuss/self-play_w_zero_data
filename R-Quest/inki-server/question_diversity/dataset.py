"""R-Quest candidates, actual mixed Solver exposures, and their self-play subset."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

COHORTS = ('challenger_final', 'solver_train', 'solver_selfplay')


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def read_records(directory: Path):
    manifest = json.loads((directory / 'manifest.json').read_text())
    path = directory / 'questions.jsonl'
    if digest(path) != manifest['questions_sha256']:
        raise ValueError('Question file does not match its extraction manifest')
    # str.splitlines() also splits valid JSON string contents at U+2028/U+0085.
    # JSONL records are delimited by physical file lines, not Unicode separators.
    with path.open() as f:
        records = [json.loads(s) for s in f if s.strip()]
    if len(records) != manifest['exposures']:
        raise ValueError('Unexpected question count')
    return records, manifest


def recover_iteration(run: Path, iteration: int, steps=15, batch_size=128, rollout_n=5):
    import pyarrow.parquet as pq

    root = run / 'outputs' / f'rquest_iter{iteration}_full'
    parquet = root / 'parquet' / f'rquest_iter{iteration}_solver_full.parquet'
    pool = pq.read_table(parquet).to_pylist()
    # Dumped inputs are decoded with skip_special_tokens=True. Match the full
    # known rendering against parquet, so embedded "user"/"assistant" text is safe.
    candidates = defaultdict(list)
    for index, row in enumerate(pool):
        messages = row['prompt']
        users = [m['content'] for m in messages if m['role'] == 'user']
        question = row['extra_info']['question']
        source = row['extra_info'].get('source')
        if source not in ('self_play', 'terra'):
            raise ValueError(f'Unknown Solver source: {parquet}, row {index}: {source}')
        if len(users) != 1 or not isinstance(question, str) or not question.strip():
            raise ValueError(f'Unexpected prompt schema: {parquet}, row {index}')
        if source == 'self_play' and users[0] != question:
            raise ValueError(f'Self-play question differs from prompt: {parquet}, row {index}')
        # Replay user messages append validity instructions. Embed only the bare
        # extra_info.question; match the ENTIRE original prompt to the rollout.
        if source == 'terra' and not users[0].startswith(question + '\n\n'):
            raise ValueError(f'Replay question is not the prompt prefix: {parquet}, row {index}')
        label = row['reward_model']['ground_truth']
        if not question.strip() or label in ('', 'None', None):
            raise ValueError(f'Empty question/label in training parquet row {index}')
        rendered = ''.join(m['role'] + '\n' + m['content'] + '\n' for m in messages)
        rendered += 'assistant\n'
        candidates[(rendered, str(label))].append((index, question, source))
    for matched in candidates.values():
        if len({(q, source) for _, q, source in matched}) != 1:
            raise ValueError(f'Ambiguous question/source for the same Solver input in {parquet}')

    log_dir = root / 'logs' / 'rollouts_solver'
    expected = {f'{s}.jsonl' for s in range(1, steps + 1)}
    actual = {p.name for p in log_dir.glob('*.jsonl')}
    if actual != expected:
        raise ValueError(f'{log_dir}: missing={expected-actual}, unexpected={actual-expected}')
    records, sources = [], [{'path': str(parquet), 'sha256': digest(parquet)}]
    for step in range(1, steps + 1):
        path = log_dir / f'{step}.jsonl'
        groups = defaultdict(list)
        h = hashlib.sha256()
        with path.open('rb') as f:
            for line_number, line in enumerate(f, 1):
                h.update(line)
                row = json.loads(line)
                if row.get('step') != step:
                    raise ValueError(f'Wrong step in {path}:{line_number}')
                key = (row['input'], str(row['gts']))
                if key not in candidates:
                    raise ValueError(f'Rollout absent from training parquet: {path}:{line_number}')
                source = candidates[key][0][2]
                if row.get('terra') != float(source == 'terra'):
                    raise ValueError(f'Rollout terra flag disagrees with parquet: {path}:{line_number}')
                groups[key].append(line_number)
        n = sum(map(len, groups.values()))
        if n != batch_size * rollout_n:
            raise ValueError(f'{path}: {n} responses; expected {batch_size * rollout_n}')
        for key, lines in groups.items():
            if len(lines) % rollout_n:
                raise ValueError(f'{path}: response multiplicity {len(lines)} is not divisible by {rollout_n}')
            matched = candidates[key]
            # Same-text, same-label parquet rows cannot be distinguished from
            # these logs. Their combined question exposure count is identifiable.
            for occurrence in range(len(lines) // rollout_n):
                question = matched[0][1]
                records.append({
                    'cohort': 'solver_train', 'iteration': iteration, 'step': step,
                    'exposure_id': f'solver_train:{iteration}:{step}:{len(records)}',
                    'question': question,
                    'source': matched[0][2],
                    'question_sha256': hashlib.sha256(question.encode()).hexdigest(),
                    'contains_han': bool(re.search(r'[\u3400-\u9fff]', question)),
                    'parquet_rows': [x[0] for x in matched],
                    'rollout_file': str(path), 'matching_response_lines': lines,
                    'matching_group_exposures': len(lines) // rollout_n,
                    'occurrence_in_group': occurrence,
                })
        sources.append({'path': str(path), 'sha256': h.hexdigest()})
    counts = Counter(r['question'] for r in records)
    summary = {
        'cohort': 'solver_train', 'iteration': iteration, 'parquet_rows': len(pool), 'exposures': len(records),
        'unique_questions': len(counts), 'duplicate_excess': len(records) - len(counts),
        'contains_han_fraction': sum(r['contains_han'] for r in records) / len(records),
        'response_rows': len(records) * rollout_n,
        'self_play_exposures': sum(r['source'] == 'self_play' for r in records),
        'replay_exposures': sum(r['source'] == 'terra' for r in records),
        'replay_fraction': sum(r['source'] == 'terra' for r in records) / len(records),
        'parquet_source_counts': dict(Counter(r['extra_info']['source'] for r in pool)),
    }
    return records, summary, sources


def final_candidates(run: Path, iteration: int):
    root = run / 'outputs' / f'rquest_iter{iteration}_full' / 'generated'
    expected = {f'rquest_iter{iteration}_solver_full_{s}.json' for s in range(4)}
    actual = {p.name for p in root.glob(f'rquest_iter{iteration}_solver_full_*.json')}
    if actual != expected:
        raise ValueError(f'{root}: missing={expected-actual}, unexpected={actual-expected}')
    records, sources, total, failures = [], [], 0, 0
    for name in sorted(expected):
        path = root / name
        raw = path.read_bytes()
        rows = json.loads(raw)
        sources.append({'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()})
        for index, row in enumerate(rows):
            total += 1
            if row['score'] == -1:
                failures += 1  # This field contains the full raw response, not a question.
                continue
            if row['score'] != 0 or not isinstance(row['question'], str) or not row['question'].strip():
                raise ValueError(f'Unexpected candidate format: {path}, row {index}')
            question = row['question']
            records.append({
                'cohort': 'challenger_final', 'iteration': iteration,
                'exposure_id': f'challenger_final:{iteration}:{name}:{index}',
                'question': question, 'question_sha256': hashlib.sha256(question.encode()).hexdigest(),
                'source': 'challenger_generated',
                'contains_han': bool(re.search(r'[\u3400-\u9fff]', question)),
                'generated_file': str(path), 'generated_row': index,
            })
    if not records:
        raise ValueError(f'No format-passing final questions in iteration {iteration}')
    counts = Counter(r['question'] for r in records)
    summary = {
        'cohort': 'challenger_final', 'iteration': iteration, 'exposures': len(records),
        'generated_count': total, 'format_failure_count': failures,
        'format_failure_fraction': failures / total, 'unique_questions': len(counts),
        'duplicate_excess': len(records) - len(counts),
        'contains_han_fraction': sum(r['contains_han'] for r in records) / len(records),
    }
    return records, summary, sources


def extract(run: Path, out: Path, iterations, steps=15, batch_size=128, rollout_n=5, cohorts=COHORTS):
    if min(steps, batch_size, rollout_n) <= 0 or not iterations:
        raise ValueError('Positive steps, batch size, rollout count and nonempty iterations required')
    if len(set(iterations)) != len(iterations):
        raise ValueError('Duplicate iteration requested')
    if not cohorts or len(set(cohorts)) != len(cohorts) or set(cohorts) - set(COHORTS):
        raise ValueError(f'Choose distinct cohorts from {COHORTS}')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Use a new extraction directory: {out}')
    all_records, summaries, sources = [], [], []
    for iteration in iterations:
        per_iteration = {}
        solver_records = solver_summary = solver_files = None
        if any(c.startswith('solver_') for c in cohorts):
            solver_records, solver_summary, solver_files = recover_iteration(
                run.resolve(), iteration, steps, batch_size, rollout_n)
            sources.extend(solver_files)
        for cohort in cohorts:
            if cohort == 'challenger_final':
                records, summary, files = final_candidates(run.resolve(), iteration)
                sources.extend(files)
            elif cohort == 'solver_train':
                records, summary = solver_records, solver_summary
            else:
                records = [{**r, 'cohort': 'solver_selfplay',
                            'parent_exposure_id': r['exposure_id'],
                            'exposure_id': r['exposure_id'].replace('solver_train:', 'solver_selfplay:', 1)}
                           for r in solver_records if r['source'] == 'self_play']
                if not records:
                    raise ValueError(f'Iteration {iteration}: no actual self-play Solver exposures')
                unique = len({r['question'] for r in records})
                summary = {
                    'cohort': cohort, 'iteration': iteration, 'exposures': len(records),
                    'unique_questions': unique, 'duplicate_excess': len(records) - unique,
                    'contains_han_fraction': sum(r['contains_han'] for r in records) / len(records),
                    'response_rows': len(records) * rollout_n,
                    'self_play_exposures': len(records), 'replay_exposures': 0, 'replay_fraction': 0.0,
                    'parent_solver_exposures': len(solver_records),
                }
            per_iteration[cohort] = records
            all_records.extend(records)
            summaries.append(summary)
            print(json.dumps(summary), flush=True)
        if 'challenger_final' in per_iteration and solver_records is not None:
            candidates = {r['question'] for r in per_iteration['challenger_final']}
            if any(r['source'] == 'self_play' and r['question'] not in candidates for r in solver_records):
                raise ValueError(f'Iteration {iteration}: self-play Solver question absent from final candidate pool')
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'questions.jsonl'
    with path.open('w') as f:
        for record in all_records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    manifest = {
        'schema': 3, 'baseline': 'R-Quest', 'run': str(run.resolve()), 'cohorts': list(cohorts),
        'steps': steps, 'batch_size': batch_size, 'rollout_n': rollout_n,
        'iterations': list(iterations), 'groups': summaries, 'exposures': len(all_records),
        'questions_sha256': digest(path), 'sources': sources,
        'cohort_definitions': {
            'challenger_final': 'All format-passing final candidates, before validity/difficulty filtering.',
            'solver_train': 'All actual Solver exposures, including external Terra validity replay.',
            'solver_selfplay': 'Self-play subset of solver_train; the same exposures, not extra training.',
        },
        'note': 'Five Solver responses count as one input exposure. Genuine repeats retained. Replay source is verified against the rollout terra flag; validity instructions are excluded from embeddings. solver_selfplay overlaps solver_train. No extra mathematical-validity or reward-based post-filter.',
    }
    write_json(out / 'manifest.json', manifest)
    return manifest
