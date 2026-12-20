"""Load final Challenger candidates and actual Solver training exposures separately."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

COHORTS = ('challenger_final', 'solver_train')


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

    root = run / 'outputs' / f'iter{iteration}_full'
    parquet = root / 'parquet' / f'iter{iteration}_solver_full.parquet'
    pool = pq.read_table(parquet).to_pylist()
    # Dumped inputs are decoded with skip_special_tokens=True. Match the full
    # known rendering against parquet, so embedded "user"/"assistant" text is safe.
    candidates = defaultdict(list)
    for index, row in enumerate(pool):
        messages = row['prompt']
        users = [m['content'] for m in messages if m['role'] == 'user']
        if len(users) != 1 or row['extra_info']['question'] != users[0]:
            raise ValueError(f'Unexpected prompt schema: {parquet}, row {index}')
        question = users[0]
        label = row['reward_model']['ground_truth']
        if not question.strip() or label in ('', 'None', None):
            raise ValueError(f'Empty question/label in training parquet row {index}')
        rendered = ''.join(m['role'] + '\n' + m['content'] + '\n' for m in messages)
        rendered += 'assistant\n'
        candidates[(rendered, str(label))].append((index, question))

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
    }
    return records, summary, sources


def final_candidates(run: Path, iteration: int):
    root = run / 'outputs' / f'iter{iteration}_full' / 'generated'
    expected = {f'iter{iteration}_solver_full_{s}.json' for s in range(4)}
    actual = {p.name for p in root.glob(f'iter{iteration}_solver_full_*.json')}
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
        for cohort in cohorts:
            if cohort == 'challenger_final':
                records, summary, files = final_candidates(run.resolve(), iteration)
            else:
                records, summary, files = recover_iteration(run.resolve(), iteration, steps, batch_size, rollout_n)
            per_iteration[cohort] = records
            all_records.extend(records)
            summaries.append(summary)
            sources.extend(files)
            print(json.dumps(summary), flush=True)
        if set(per_iteration) == set(COHORTS):
            candidates = {r['question'] for r in per_iteration['challenger_final']}
            if any(r['question'] not in candidates for r in per_iteration['solver_train']):
                raise ValueError(f'Iteration {iteration}: Solver question absent from final candidate pool')
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'questions.jsonl'
    with path.open('w') as f:
        for record in all_records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    manifest = {
        'schema': 2, 'run': str(run.resolve()), 'cohorts': list(cohorts),
        'steps': steps, 'batch_size': batch_size, 'rollout_n': rollout_n,
        'iterations': list(iterations), 'groups': summaries, 'exposures': len(all_records),
        'questions_sha256': digest(path), 'sources': sources,
        'note': 'All format-passing final candidates and all actual Solver question exposures, labeled separately. Five Solver response samples count as one exposure. Genuine repeats retained. No mathematical validity or reward-based post-filter.',
    }
    write_json(out / 'manifest.json', manifest)
    return manifest
