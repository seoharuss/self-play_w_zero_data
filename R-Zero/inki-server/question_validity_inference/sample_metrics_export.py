"""Strict, stdlib-only export of the fixed 500-question annotation/metric panel.

Does not run inference or recompute diversity metrics. Existing generation/review
files are opened only at paths recorded in sample_manifest.json. Exports require
complete one-to-one sample/annotation/metric joins and verified input hashes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

VALIDITIES = ('VALID', 'INVALID', 'UNCERTAIN')
AXES = ('clarity', 'information_sufficiency', 'premise_coherence', 'target_well_defined')
CATEGORIES = ('math_domain', 'task_type', 'primary_issue')
ANNOTATION_FIELDS = ('validity', *AXES, *CATEGORIES, 'evidence')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, obj):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def cell(value):
    if value is None:
        return ''
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    if isinstance(value, float) and not math.isfinite(value):
        return ''
    return value


def write_csv(path, rows, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = columns or list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='raise')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: cell(row.get(key)) for key in columns})
    temporary.replace(path)
    return columns


def unique_index(rows, key='item_id', context='records'):
    result = {}
    for row in rows:
        uid = row.get(key)
        if uid is None or uid in result:
            raise ValueError(f'{context}: missing or duplicate {key}: {uid}')
        result[uid] = row
    return result


def percentage(numerator, denominator):
    return 100*numerator/denominator if denominator else None


def wilson(success, total, z=1.959963984540054):
    if not total:
        return None, None
    p = success/total
    denominator = 1+z*z/total
    center = (p+z*z/(2*total))/denominator
    radius = z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
    return 100*max(0., center-radius), 100*min(1., center+radius)


def flag_statistics(rows, field, prefix):
    values = [r.get(field) for r in rows]
    if any(value is not None and not isinstance(value, bool) for value in values):
        raise ValueError(f'{field} must be bool or null')
    known = sum(value is not None for value in values)
    yes = sum(value is True for value in values)
    return {prefix+'_true_count': yes, prefix+'_known_count': known,
            prefix+'_missing_count': len(rows)-known,
            prefix+'_pct': percentage(yes, len(rows)) if known == len(rows) else None,
            prefix+'_observed_pct': percentage(yes, known)}


def quality(value):
    if value is None or value == '':
        return None
    if value in ('U', 'UNCERTAIN'):
        return 'U'
    if value not in ('PASS', 'FAIL'):
        raise ValueError(f'Unexpected quality-axis label: {value}')
    return value


def load_annotations(out, ids):
    merged, input_hashes = {}, {}
    for reviewer in ('root', 'b', 'c'):
        path = out/f'annotations_{reviewer}.jsonl'
        input_hashes[path.name] = digest(path)
        for row in read_jsonl(path):
            uid = row.get('item_id')
            if uid not in ids or uid in merged:
                raise ValueError(f'{path.name}: unexpected/duplicate annotation {uid}')
            if row.get('validity') not in VALIDITIES:
                raise ValueError(f'Invalid validity label for {uid}')
            annotated = dict(row, annotation_source=path.name,
                             initial_validity=row['validity'], initial_evidence=row.get('evidence'),
                             adjudication_applied=False, adjudication_reason=None)
            for axis in AXES:
                annotated[axis] = quality(annotated.get(axis))
            merged[uid] = annotated
    if set(merged) != ids:
        raise ValueError(f'Annotations incomplete: {len(ids-set(merged))} missing IDs')
    path = out/'adjudications.jsonl'
    if path.exists():
        input_hashes[path.name] = digest(path)
        seen = set()
        for correction in read_jsonl(path):
            uid = correction.get('item_id')
            if uid not in ids or uid in seen:
                raise ValueError(f'Unexpected/duplicate adjudication: {uid}')
            seen.add(uid)
            after = correction.get('after', correction)
            if not isinstance(after, dict):
                raise ValueError(f'Adjudication after must be an object: {uid}')
            for field in ANNOTATION_FIELDS:
                if field in after:
                    merged[uid][field] = after[field]
            if merged[uid].get('validity') not in VALIDITIES:
                raise ValueError(f'Invalid adjudicated validity: {uid}')
            for axis in AXES:
                merged[uid][axis] = quality(merged[uid].get(axis))
            merged[uid]['adjudication_applied'] = True
            merged[uid]['adjudication_reason'] = correction.get('adjudication_reason', correction.get('reason'))
    return merged, input_hashes


def verify_sources(sample, manifest):
    """Verify hashes and exact sampled source rows, and count full populations."""
    by_model = defaultdict(list)
    for row in sample:
        by_model[row['model_key']].append(row)
    sources = unique_index(manifest['sources'], key='model_key', context='source manifest')
    if set(sources) != set(by_model):
        raise ValueError('Manifest model set differs from sample')
    checked, populations = {}, {}
    for model, source in sources.items():
        for kind in ('generation', 'review'):
            path = Path(source[kind+'_source'])
            expected = source[kind+'_sha256']
            actual = checked.setdefault(str(path), digest(path)) if str(path) not in checked else checked[str(path)]
            if actual != expected:
                raise ValueError(f'{kind} source hash mismatch: {path}')
        generation = read_jsonl(source['generation_source'])
        for row in by_model[model]:
            index = row['source_index']
            if not isinstance(index, int) or not 0 <= index < len(generation):
                raise ValueError(f'Invalid source index for {row["item_id"]}')
            original = generation[index]
            for key, value in original.items():
                if key not in row or row[key] != value:
                    raise ValueError(f'Sampled source copy differs: {row["item_id"]}, field={key}')
        population = {'source_generation_count': len(generation),
                      'source_extractable_count': sum(r.get('question_hash') is not None for r in generation),
                      'review_cohort_n': source['cohort_n'], 'sampling_seed': source['sampling_seed'],
                      'source_generation_sha256': source['generation_sha256'],
                      'source_review_sha256': source['review_sha256']}
        population['source_extractable_pct'] = percentage(population['source_extractable_count'], len(generation))
        for field, name in [('raw_format_ok','raw_format'), ('final_format_ok','final_format'), ('truncated','truncated')]:
            population.update(flag_statistics(generation, field, 'source_'+name))
        populations[model] = population
    return populations, checked


def distribution_statistics(rows, field, universe):
    values = [r.get(field) for r in rows]
    if any(value is not None and not isinstance(value, str) for value in values):
        raise ValueError(f'{field} must be a categorical string or null')
    counts = Counter(v for v in values if v not in (None, ''))
    known = sum(counts.values())
    probabilities = [count/known for count in counts.values()] if known else []
    entropy = -sum(p*math.log(p) for p in probabilities)
    stats = {field+'_known_count': known, field+'_missing_count': len(rows)-known,
             field+'_entropy': entropy if known else None,
             field+'_effective_count': math.exp(entropy) if known else None,
             field+'_normalized_entropy': entropy/math.log(len(universe)) if known and len(universe)>1 else (0. if known else None),
             field+'_category_universe_count': len(universe)}
    return counts, stats


def describe_column(scope, column):
    """Definitions for every exported column; units are not inferred from values."""
    unit, denominator, direction = 'metadata', '해당 없음', 'none'
    fixed = {
        'item_id':'이번 500개 표본의 전역 고유 ID. 모든 CSV 연결 키.',
        'id':'원본 생성 레코드 ID.', 'source_id':'원본 생성 레코드 id의 별칭.',
        'source_index':'모델별 원본 generation JSONL의 0부터 시작하는 행 위치.',
        'model_key':'모델별 집합 식별자.', 'model':'원본 모델 이름.', 'model_repo':'원본 모델 저장소 식별자.',
        'question':'추출한 질문 전문. 임베딩 입력은 이 문자열만 사용.',
        'raw_response':'모델의 원본 생성 응답 전문. 형식 실패도 원문 보존.',
        'final_response':'원본 파이프라인에서 reasoning envelope 처리 후의 응답.',
        'challenger_answer':'원본 생성기가 제시한 답. 이 분석은 정답 정확도를 채점하지 않음.',
        'validity':'모델명/기존 판정을 가린 초기 LLM review 이후 교차검토한 최종 VALID/INVALID/UNCERTAIN; adjudication 반영.',
        'prior_validity':'기존 1000개 검토에서 저장된 판정. 현재 판정과 별개.',
        'prior_item_id':'기존 1000개 검토 레코드 ID.', 'prior_evidence':'기존 1000개 검토의 근거.',
        'validity_changed':'prior_validity와 현재 validity가 모두 있을 때 서로 다른지; 누락이면 빈칸.',
        'initial_validity':'이번 fresh review의 adjudication 전 판정.',
        'initial_evidence':'이번 fresh review의 adjudication 전 근거.',
        'evidence':'현재 validity/세부 평가의 수학적 근거.',
        'adjudication_applied':'이 표본에 명시적 adjudication 레코드가 적용되었는지.',
        'adjudication_reason':'adjudication 레코드에 기록한 변경 이유; 없으면 빈칸.',
        'annotation_source':'fresh annotation JSONL 파일 이름.', 'reviewer':'표본에 배정된 익명 검토 담당자.',
        'math_domain':'질문의 주 수학 분야 분류; 정확성 또는 난도 점수가 아님.',
        'task_type':'주 수학적 요청 유형.', 'primary_issue':'주 validity 결함 유형; none은 주 결함 없음.',
        'clarity':'요청/표현 명료성 PASS/FAIL/U. U는 불확실; 미기록은 빈칸.',
        'information_sufficiency':'필요한 정보 충분성 PASS/FAIL/U.',
        'premise_coherence':'가정의 수학적 양립 가능성 PASS/FAIL/U.',
        'target_well_defined':'요구 대상/값의 정의 및 결정 가능성 PASS/FAIL/U.',
        'answer_parse_status':'scalar/missing/non_scalar/unparseable. scalar만 exact rational로 파싱됨.',
        'answer_kind':'rational, proof_or_explanation, list_set_or_equation, text, unsupported_scalar_or_text 등 보수적 구분.',
        'answer_normalized_rational':'단일 명시적 scalar를 정확한 Fraction으로 정규화한 문자열. 표현식/풀이에서 추출하지 않음.',
        'answer_is_zero':'정확한 scalar 값이 0인지; 비scalar/파싱 실패/누락은 빈칸. 정답 여부가 아님.',
        'answer_is_one':'정확한 scalar 값이 1인지; 비scalar/파싱 실패/누락은 빈칸. 정답 여부가 아님.',
        'answer_is_zero_or_one':'정확한 scalar가 0 또는 1인지; 파싱 실패는 False로 대체하지 않음.',
        'raw_format_ok':'원본 응답이 원본 strict format 검사를 통과했는지. 수학적 validity와 다름.',
        'final_format_ok':'원본 final response에 적용한 format 진단. raw format과 별개.',
        'truncated':'원본 생성에서 기록한 길이 제한 도달 여부.',
        'output_tokens':'원본 기록의 생성 토큰 수. 임베딩 토큰 수가 아님.',
        'prompt_tokens':'원본 기록의 입력 프롬프트 토큰 수.',
        'prompt_sha256':'원본 실제 입력 프롬프트의 SHA256.', 'prompt_opens_think':'원본 프롬프트의 think 시작 여부.',
        'unique_character_count':'원본 질문의 고유 Unicode codepoint 수; 공백도 문자로 포함.',
        'question_hash':'원본 추출 질문의 공백 정규화 SHA256. null이면 추출 불가.',
        'seed':'원본 생성 seed.', 'seed_group':'원본 생성 seed 그룹.', 'sampling_seed':'1000개 검토집합에서 100개 무복원 추출한 seed.',
        'finish_reason':'원본 생성 종료 이유.', 'stop_reason':'원본 생성 stop 이유.',
        'reasoning_envelope':'원본 reasoning envelope 상태.',
        'n':'지표를 계산한 모델별 표본 수; 이번 전체 모델 비교에서는 100.',
        'sample_n':'모델별 현재 표본 수.', 'review_cohort_n':'무복원 표집의 조건부 모집단인 기존 검토집합 크기.',
        'source_generation_count':'해당 모델의 원본 생성 JSONL 전체 행 수.',
        'source_extractable_count':'원본 전체 중 question_hash가 null이 아닌 행 수; 기존 metrics.py와 같은 정의.',
        'source_extractable_pct':'100 × 원본 추출 가능 수 / 원본 생성 전체 수.',
        'source_generation_sha256':'검증한 원본 생성 파일 SHA256.', 'source_review_sha256':'검증한 기존 검토 파일 SHA256.',
        'embedding_dimension':'고정 임베더 출력 벡터 차원.',
        'vendi_score':'집합 단위 exp(-sum lambda log lambda), lambda는 raw cosine Gram/N 고유값. 질문별 점수가 아님.',
        'vendi_upper_bound':'Vendi 상한 min(집합 표본 수, 임베딩 차원).',
        'vendi_percent_of_upper_bound':'100 × Vendi / min(N,d). 집합 단위이며 0–100 단위.',
        'novelsum':'기존 normalized NovelSum: 각 행의 rank-weighted cosine distance 평균 × pooled density, 이후 행 평균.',
        'novelsum_without_density':'NovelSum에서 rho=1로 둔 보조값. rank1에 자기 거리0 포함, 가중치1/r로 정규화.',
        'novelsum_density':'공동500의 정확히 중복된 벡터를 합친 reference에서 자기 제외10NN squared-L2 평균에 (d+1e-9)^(-.5) 적용.',
        'novelsum_contribution':'해당 질문의 rank-weighted 거리 평균 × 공통 NovelSum density; 집합 점수는 이 값의 평균.',
        'rzero_pairwise_bleu_mean':'R-Zero 방식 BLEU-4 pair matrix의 대각선 제외 평균. str.split, 대소문자 유지, method1 epsilon=.1; 앞 source_index를 hypothesis로 계산 후 대칭복사.',
        'standard_self_bleu4':'자신을 제외한 나머지 질문 전부를 references로 쓰는 표준 multi-reference BLEU4. R-Zero reward와 다름.',
        'standard_self_bleu4_mean':'질문별 standard_self_bleu4 평균.',
        'rzero_bleu_cluster':'모델 내부 average-linkage BLEU 군집의 로컬 label. 모델 사이 label 비교 불가.',
        'rzero_bleu_cluster_share':'해당 R-Zero BLEU 군집의 질문 수 / 모델 표본 수. 중복 발생횟수 유지, 빈 문자열 singleton.',
        'k':'공동500으로 fit한 K-means 군집 수(10/20/50).',
        'cluster':'해당 k의 공동 군집 label. 모든 모델에서 같은 좌표계.',
        'count':'이 행의 범주/군집에 속하는 해당 모델 질문 수.',
        'fraction':'이 행의 범주/군집 수 / 모델 표본 수(100).',
        'category_field':'math_domain/task_type/primary_issue 중 분포의 축.',
        'category':'범주 label. <MISSING>은 미기록으로 entropy에서 제외.',
        'valid_fraction_within_cluster':'VALID 수 / 해당 군집의 모델별 질문 수. 빈 군집이면 빈칸.',
    }
    definition = fixed.get(column)
    if column in AXES or column in {'validity','prior_validity','initial_validity',*CATEGORIES}:
        unit = 'category'
    if column.startswith('validity_') and column.endswith(('_count','_pct')):
        definition = '현재 validity '+column.removeprefix('validity_').removesuffix('_count').removesuffix('_pct')+'의 수 또는 전체 표본 대비 비율. UNCERTAIN도 전체 분모에 포함.'
    if column in {'valid_count','invalid_count','uncertain_count','validity_missing_count'}:
        definition = '해당 범주/군집 내부의 '+column+'; 현재 최종 validity 기준.'
    if column.startswith('validity_valid_wilson95_'):
        definition = 'VALID/N 비율의 Wilson 95% 구간 경계(z=1.95996398454), UNCERTAIN 포함 N. LLM 검토 오차는 반영하지 않음.'
    if column == 'validity_valid_among_decided_pct':
        definition = '100 × VALID/(VALID+INVALID). UNCERTAIN 제외한 별도 비율.'
        denominator = 'VALID+INVALID'
    if column == 'validity_decided_n':
        definition = 'VALID+INVALID 수; UNCERTAIN 제외.'
    if column == 'validity_changed_count' or column == 'validity_changed_pct':
        definition = '기존 1000개 판정과 fresh 최종 판정이 다른 표본의 수/비율. 판정 개선율이나 정확도 차이가 아님.'
    if any(column.startswith(axis+'_') for axis in AXES):
        definition = '해당 세부 품질 축의 PASS/FAIL/U/미기록 수 또는 전체 모델 표본 대비 백분율. U와 missing을 FAIL로 치환하지 않음.'
    if column.startswith(('source_raw_format_','source_final_format_','source_truncated_',
                          'sample_raw_format_','sample_final_format_','sample_truncated_')):
        definition = '원본 boolean flag 집계. true/known/missing 수를 분리. pct는 모든 flag가 알려진 경우에만 전체 수를 분모로 계산; observed_pct는 알려진 flag만 분모.'
        denominator = 'source: 원본 생성 전체 수; sample: 모델 표본 수; observed_pct만 known_count'
    if column.startswith('answer_') and column not in fixed:
        definition = '명시적 exact-rational scalar 판정 집계. *_fraction_all은 전체 표본, *_fraction_scalar/pct_scalar는 파싱 성공 scalar만 분모; pct는 fraction의 100배. scalar_coverage는 파싱 성공 수/전체. 0/1 정답 정확도가 아님.'
        denominator = '전체 모델 표본; fraction_scalar/pct_scalar만 answer_scalar_count'
    if column.startswith('character_') and column not in fixed:
        definition = '문자 지표. count는 Unicode codepoint 수, raw distinct_fraction은 원문 고유문자/전체문자. character 3/5gram은 NFKC+casefold+공백축약 텍스트의 겹치는 window; distinct=고유/window, repeat_excess=1-distinct. *_mean은 정의된 질문만 평균.'
    if column in {'nonspace_character_count','nonspace_character_count_mean'}:
        definition = '원본 질문에서 공백을 제외한 Unicode codepoint 수; mean은 질문별 평균.'
    if column.startswith('whitespace_word_count'):
        definition = '원본 질문에 str.split() 적용한 token 수. 모델 tokenizer 토큰 수와 다름.'
    if column.startswith('lexical_word_count') or column.startswith('word_') or column.startswith('corpus_word_'):
        definition = 'NFKC+casefold Unicode 영숫자 token(내부 apostrophe 유지, 숫자 보존)의 ngram. count=겹치는 window, unique_count=고유window, distinct_n=고유/window, repeat_excess=1-distinct. corpus는 질문 경계를 넘지 않고 합산; mean은 정의된 질문만 평균.'
    if column.startswith('word3gram_jaccard'):
        definition = '정규화 word3gram 집합의 교집합/합집합 Jaccard. 두 집합 모두 비어도0. 동일 모델 내 자기 제외 최근접; 동률은 입력순서 우선.'
    if column.startswith('rzero_bleu') and column not in fixed:
        definition = 'R-Zero 방식 방향 고정 BLEU4. NN은 동일 모델 내 자기 제외 최대값, mean은 타 질문 평균. 군집은 nonempty 문자열 dedup→발생횟수확장→average linkage distance<.5; tie는 입력순서. cluster entropy는 자연로그, effective=exp(H), share는 군집크기/N.'
    if column.startswith(('exact_unique','normalized_unique','exact_duplicate','normalized_duplicate')):
        definition = '원문 exact 또는 NFKC+casefold+공백축약 문자열의 고유 수. duplicate_excess_fraction=1-고유문자열수/N; 생성 중복횟수는 다른 지표에서 보존.'
    if column.startswith(('embedding_nn_','nearest_neighbor_','embedding_mean_other_','mean_pairwise_cosine_')):
        definition = 'bare question 임베딩을 L2 정규화한 raw cosine. 동일 모델 표본 내부 자기 제외; distance=1-similarity. NN은 최대 cosine, pairwise는 모든 서로 다른 쌍 평균. ge_t_fraction은 NN cosine>=t 비율; quantile은 질문별 NN의 분위수.'
    if column.startswith('dcscore_'):
        definition = 'DCScore tau별 sum_i softmax(K_i/tau)_i. contribution은 해당 질문의 대각 softmax 값; 집합 점수는 합. raw cosine 사용.'
    if column.startswith('kmeans_'):
        definition = '공동500 L2 정규화 벡터의 NumPy Lloyd K-means++(n_init10, seed202611250101) 고정 labels. entropy=-sum p log p, effective=exp(H), normalized=H/log(k), occupied=비어있지 않은 군집 수, largest_share=최대 p. 기존 MiniBatchKMeans와 다른 구현.'
    if any(column.startswith(field+'_') for field in CATEGORIES):
        definition = '수학분야/작업유형/주결함 범주의 알려진 label 빈도. H=-sum p log p, effective=exp(H), normalized=H/log(공동500 관측 범주 수); 미기록은 entropy에서 제외하고 수 별도.'
        denominator = '해당 모델에서 해당 범주가 기록된 표본 수; 정규화 entropy의 log 분모는 공동 범주 수'
    if column.endswith('_pct') or '_pct_' in column or '_wilson95_' in column or column == 'vendi_percent_of_upper_bound':
        unit = 'percent (0–100)'
        if denominator == '해당 없음':
            denominator = '전체 모델 표본 N; source_extractable은 source_generation_count; Vendi는 min(N,d)'
    elif 'fraction' in column or column.endswith('_share') or column.endswith('_coverage') or column in {'rzero_bleu_cluster_share','standard_self_bleu4','standard_self_bleu4_mean'}:
        unit = 'ratio (0–1)'
    elif 'cosine_distance' in column:
        unit = 'cosine distance (0–2)'
    elif 'cosine_similarity' in column or 'neighbor_similarity_' in column:
        unit = 'cosine similarity (−1–1)'
    elif column.endswith('_entropy') or column.endswith('_cluster_entropy'):
        unit = 'nats' if 'normalized' not in column else 'ratio (0–1)'
    elif ('bleu' in column and any(token in column for token in ('similarity','mean','share'))) or ('jaccard' in column and not column.endswith('_id')) or any(token in column for token in ('word_distinct_','character_distinct_','repeat_excess_')):
        unit = 'ratio (0–1)'
    elif column.endswith(('_count','_n','_tokens')) or column in {'n','k','count','embedding_dimension','vendi_upper_bound','source_index'}:
        unit = 'count/index'
    elif column in {'vendi_score','novelsum','novelsum_without_density','novelsum_contribution','novelsum_density'} or column.startswith('dcscore_') or 'effective' in column:
        unit = 'score'
    elif column.endswith('_id') or column.endswith('_sha256') or column in {'model_key','category','category_field'}:
        unit = 'identifier'
    elif column in {'raw_format_ok','final_format_ok','truncated','prompt_opens_think','validity_changed','adjudication_applied','answer_is_zero','answer_is_one','answer_is_zero_or_one'}:
        unit = 'boolean; missing stays blank'
    if any(token in column for token in ('vendi_score','vendi_percent','cosine_distance','entropy','effective_clusters','effective_count','corpus_word_distinct','word_distinct','character_distinct')) or column.startswith('dcscore_') or column in {'novelsum','novelsum_without_density'}:
        direction = 'higher = more dispersion/diversity under this definition; not validity'
    if any(token in column for token in ('bleu_mean','bleu_nn','self_bleu','jaccard','cosine_similarity','repeat_excess','duplicate_excess','cluster_share')):
        direction = 'higher = more lexical/embedding similarity or repetition; not semantic equivalence'
    if column.endswith('_id') or column.endswith('_cluster') or (column.endswith('_count') and 'effective' not in column):
        direction = 'none'
    if column.endswith('_id'):
        unit = 'identifier'
    if column.endswith('_count_mean'):
        unit = 'count (per-question mean)'
    if column.endswith('_tokens_mean'):
        unit = 'tokens (per-question mean)'
    if column.endswith('_occupied_clusters') or column in {'exact_unique_questions','normalized_unique_questions'}:
        unit = 'count'
    if column.endswith('_cluster') or column == 'cluster':
        unit = 'cluster label'
    if column in {'question','raw_response','final_response','challenger_answer','evidence','prior_evidence','initial_evidence','adjudication_reason'}:
        unit = 'text'
    if column == 'vendi_percent_of_upper_bound':
        denominator = 'min(모델 표본 수 N, 임베딩 차원 d)'
    elif column == 'source_extractable_pct':
        denominator = '원본 생성 전체 수 source_generation_count'
    elif column.startswith('validity_') and ('pct' in column or 'wilson95' in column) and column != 'validity_valid_among_decided_pct':
        denominator = '모델 표본 수 N (UNCERTAIN 포함); changed_pct는 prior_validity가 기록된 수'
    elif 'normalized_entropy' in column and column.startswith('kmeans_'):
        denominator = 'log(k); p는 모델 표본 N에 대한 해당 군집 비율'
    elif 'distinct_' in column or 'repeat_excess_' in column:
        if column.startswith('corpus_word_'):
            denominator = '모델 전체 질문의 n-gram window 수 합 (질문 경계를 넘지 않음)'
        elif column.endswith('_mean'):
            denominator = '각 질문의 n-gram window 수로 정규화 후, 정의된 질문 수로 평균'
        else:
            denominator = '해당 질문의 n-gram window 수; raw character fraction은 전체 문자 수'
    elif 'duplicate_excess_fraction' in column or column.endswith('_cluster_share') or column.endswith('_largest_cluster_share') or column == 'fraction':
        denominator = '모델 표본 수 N'
    elif column == 'valid_fraction_within_cluster':
        denominator = '해당 모델·군집의 질문 수 (빈 군집은 빈칸)'
    elif column == 'rzero_pairwise_bleu_mean' or column.startswith('mean_pairwise_cosine_'):
        denominator = '자기 쌍 제외 N(N-1)개 행렬 원소; 대칭 행렬의 고유 쌍 평균과 같음'
    elif column.startswith('nearest_neighbor_similarity_ge_'):
        denominator = '모델 표본 수 N'
    if definition is None:
        definition = '원본/계산 결과에서 보존한 '+column+' 필드. 값 누락은 빈칸이며 추정하거나 False로 채우지 않음.'
    return {'scope': scope, 'column': column, 'unit': unit, 'denominator': denominator,
            'definition': definition, 'direction': direction}


def export(out, job_id='295870'):
    out = Path(out).resolve()
    sample_path, manifest_path, metric_path = out/'sample.jsonl', out/'sample_manifest.json', out/'metrics.json'
    sample = read_jsonl(sample_path)
    indexed = unique_index(sample, context='sample')
    counts = Counter(r['model_key'] for r in sample)
    if any(Path(model).name != model or model in ('.','..') for model in counts):
        raise ValueError('Unsafe model key for filename')
    if len(sample) != 500 or len(counts) != 5 or set(counts.values()) != {100}:
        raise ValueError('Expected five models with exactly 100 sampled records each')
    manifest = json.loads(manifest_path.read_text())
    metrics = json.loads(metric_path.read_text())
    sample_hash = digest(sample_path)
    if manifest['sample_sha256'] != sample_hash or metrics['sample_sha256'] != sample_hash:
        raise ValueError('Sample hash mismatch in sample/metric manifest')
    if set(metrics['models']) != set(counts):
        raise ValueError('Metric model set differs from panel')
    annotations, annotation_hashes = load_annotations(out, set(indexed))
    populations, source_hashes = verify_sources(sample, manifest)
    metric_rows = {}
    for model, group in metrics['models'].items():
        for row in group['per_question']:
            uid = row.get('item_id')
            if uid not in indexed or uid in metric_rows or indexed[uid]['model_key'] != model:
                raise ValueError(f'Invalid metric row identity: {model}/{uid}')
            if row.get('model_key', model) != model or row.get('source_index', indexed[uid]['source_index']) != indexed[uid]['source_index']:
                raise ValueError(f'Metric source identity mismatch: {uid}')
            metric_rows[uid] = row
    if set(metric_rows) != set(indexed):
        raise ValueError('Per-question metrics are incomplete')
    rows = []
    for model in sorted(counts):
        for source in sorted((r for r in sample if r['model_key']==model), key=lambda r:(r['source_index'],r['item_id'])):
            uid = source['item_id']
            row = dict(source, source_id=source['id'])
            for key, value in annotations[uid].items():
                if key in row and key != 'item_id' and row[key] != value:
                    raise ValueError(f'Unexpected source/annotation collision: {uid}/{key}')
                row[key] = value
            for key, value in metric_rows[uid].items():
                if key in row and row[key] != value:
                    raise ValueError(f'Unexpected joined metric collision: {uid}/{key}')
                row[key] = value
            prior = row.get('prior_validity')
            row['validity_changed'] = prior != row['validity'] if prior in VALIDITIES else None
            rows.append(row)
    by_model = {model:[r for r in rows if r['model_key']==model] for model in sorted(counts)}
    universes = {field:sorted({r[field] for r in rows if r.get(field) not in (None,'')}) for field in CATEGORIES}
    summary_rows, categorical, cluster_rows = [], [], []
    for model, group in by_model.items():
        summary = dict(model_key=model, **metrics['models'][model]['summary'], **populations[model], sample_n=len(group))
        if summary.get('n') != len(group):
            raise ValueError(f'Metric summary denominator mismatch: {model}')
        validity = Counter(r['validity'] for r in group)
        for label in VALIDITIES:
            summary[f'validity_{label.lower()}_count'] = validity[label]
            summary[f'validity_{label.lower()}_pct'] = percentage(validity[label],len(group))
        low, high = wilson(validity['VALID'],len(group))
        summary.update(validity_valid_wilson95_low_pct=low, validity_valid_wilson95_high_pct=high,
                       validity_decided_n=validity['VALID']+validity['INVALID'],
                       validity_valid_among_decided_pct=percentage(validity['VALID'],validity['VALID']+validity['INVALID']),
                       validity_changed_count=sum(r['validity_changed'] is True for r in group),
                       validity_changed_pct=percentage(sum(r['validity_changed'] is True for r in group),sum(r['validity_changed'] is not None for r in group)))
        for target in ('zero','one','zero_or_one'):
            for denominator in ('all','scalar'):
                fraction = summary.get(f'answer_{target}_fraction_{denominator}')
                summary[f'answer_{target}_pct_{denominator}'] = 100*fraction if fraction is not None else None
        coverage = summary.get('answer_scalar_coverage')
        summary['answer_scalar_coverage_pct'] = 100*coverage if coverage is not None else None
        for axis in AXES:
            frequency = Counter(r.get(axis) for r in group)
            for label in ('PASS','FAIL','U'):
                summary[f'{axis}_{label}_count'] = frequency[label]
                summary[f'{axis}_{label}_pct'] = percentage(frequency[label],len(group))
            summary[f'{axis}_missing_count'] = frequency[None]
        for field,name in [('raw_format_ok','raw_format'),('final_format_ok','final_format'),('truncated','truncated')]:
            summary.update(flag_statistics(group,field,'sample_'+name))
        for field in ('prompt_tokens','output_tokens'):
            known = [r[field] for r in group if isinstance(r.get(field),(int,float)) and not isinstance(r[field],bool)]
            summary[field+'_mean'] = sum(known)/len(known) if known else None
            summary[field+'_known_count'] = len(known)
        for field in CATEGORIES:
            category_counts, stats = distribution_statistics(group,field,universes[field])
            summary.update(stats)
            categories = universes[field]+(['<MISSING>'] if stats[field+'_missing_count'] else [])
            for category in categories:
                selected = [r for r in group if (r.get(field) or '<MISSING>') == category]
                freq = Counter(r['validity'] for r in selected)
                categorical.append(dict(model_key=model,category_field=field,category=category,count=len(selected),
                                        fraction=len(selected)/len(group),valid_count=freq['VALID'],
                                        invalid_count=freq['INVALID'],uncertain_count=freq['UNCERTAIN']))
        supplied = {(int(r['k']),int(r['cluster'])):r for r in metrics['models'][model]['cluster_distribution']}
        if set(supplied) != {(k,c) for k in (10,20,50) for c in range(k)}:
            raise ValueError(f'Incomplete/invalid common-cluster distribution: {model}')
        for k in (10,20,50):
            label_key = f'kmeans_{k}_cluster'
            if any(not isinstance(r.get(label_key),int) or not 0 <= r[label_key] < k for r in group):
                raise ValueError(f'Missing/invalid common cluster labels for {model}, k={k}')
            for cluster in range(k):
                selected = [r for r in group if r[label_key]==cluster]
                original = supplied[k,cluster]
                if original['count'] != len(selected) or abs(original['fraction']-len(selected)/len(group)) > 1e-12:
                    raise ValueError(f'Common-cluster count differs from per-question labels: {model}/{k}/{cluster}')
                freq = Counter(r['validity'] for r in selected)
                cluster_rows.append(dict(model_key=model,k=k,cluster=cluster,count=len(selected),fraction=len(selected)/len(group),
                                         valid_count=freq['VALID'],invalid_count=freq['INVALID'],uncertain_count=freq['UNCERTAIN'],
                                         valid_fraction_within_cluster=freq['VALID']/len(selected) if selected else None))
        summary_rows.append(summary)
    # Validate all joins/provenance before writing any final table.
    input_hashes = {'sample.jsonl':sample_hash,'sample_manifest.json':digest(manifest_path),
                    'metrics.json':digest(metric_path),**annotation_hashes}
    for name, expected in [('embeddings.npy',metrics.get('embeddings_sha256')),
                           ('metric_reference.npz',metrics.get('reference_cache_sha256'))]:
        if expected is not None:
            actual = digest(out/name)
            if actual != expected:
                raise ValueError(f'Cached metric input hash mismatch: {name}')
            input_hashes[name] = actual
    for name in ('embeddings.manifest.json',):
        if (out/name).exists():
            input_hashes[name] = digest(out/name)
    code_checks = {}
    for name, expected in metrics.get('code_sha256',{}).items():
        path = out/'code'/name
        if not path.exists() or digest(path) != expected:
            raise ValueError(f'Computation snapshot hash mismatch: {path}')
        code_checks[name] = expected
    schemas = {}
    schemas['question'] = write_csv(out/'questions_metrics.csv',rows)
    for model, group in by_model.items():
        if Path(model).name != model or model in ('.','..'):
            raise ValueError('Unsafe model key for filename')
        write_csv(out/'by_model'/f'{model}.csv',group,schemas['question'])
    schemas['model_summary'] = write_csv(out/'model_summary.csv',summary_rows)
    core_columns = ['model_key','n','validity_valid_pct','validity_invalid_pct','validity_uncertain_pct',
                    'validity_valid_wilson95_low_pct','validity_valid_wilson95_high_pct',
                    'source_generation_count','source_extractable_pct',
                    'source_raw_format_pct','source_final_format_pct','sample_raw_format_pct','sample_final_format_pct',
                    'answer_zero_or_one_pct_all','answer_zero_or_one_pct_scalar','answer_scalar_coverage_pct',
                    'rzero_pairwise_bleu_mean','standard_self_bleu4_mean','vendi_percent_of_upper_bound',
                    'nearest_neighbor_cosine_distance_mean','kmeans_20_entropy','kmeans_20_occupied_clusters',
                    'dcscore_tau_1','novelsum','exact_duplicate_excess_fraction']
    schemas['model_summary_core'] = write_csv(out/'model_summary_core.csv',
        [{key:row.get(key) for key in core_columns} for row in summary_rows],core_columns)
    schemas['common_cluster_distribution'] = write_csv(out/'cluster_distribution.csv',cluster_rows)
    schemas['categorical_distribution'] = write_csv(out/'categorical_distribution.csv',categorical)
    dictionary = [describe_column(scope,column) for scope,columns in schemas.items() for column in columns]
    write_csv(out/'metric_dictionary.csv',dictionary)
    source_line = ', '.join(f'{r["model_key"]}: {r["source_generation_count"]}/{r["source_extractable_count"]}' for r in summary_rows)
    seed = metrics.get('reference_metadata',{}).get('seed',manifest.get('cluster_seed'))
    model_info = {}
    if (out/'embeddings.manifest.json').exists():
        model_info = json.loads((out/'embeddings.manifest.json').read_text()).get('config',{}).get('model',{})
    readme = f'''# OFF 질문 표본 100개 × 5모델

기존 모델별 1,000개 검토집합에서 seed를 고정하여 100개씩 균등 무복원 추출했다. validity/format을 추가 조건으로 걸지 않았다. 원본 생성 전체에서 직접 뽑은 100개가 아니므로 validity 비율은 **기존 추출·검토집합에 조건부**이며 원본 생성 전체의 유효 비율로 해석하면 안 된다. 원본 생성 수/추출 가능 수: {source_line}. 추출 가능은 기존 코드와 동일하게 `question_hash != null`이다.

Qwen3.5/3.6/3.8-27B와 Flash-Next는 thinking OFF이며, 추가 비교군 Qwen3-4B-Base는 학습 전 가중치와 native 설정이다. 다섯 원본 생성 모두 temperature=1.0, top_p=0.99, top_k=-1, max_tokens=4096이다.

- `questions_metrics.csv`: 질문·원본 응답·제시 답·원본 flags/tokens/hash·기존/현재 판정·세부 주석·질문별 지표 500행. `item_id`가 연결 키다.
- `by_model/*.csv`: 각 모델 100행, `source_index` 오름차순.
- `model_summary_core.csv`: 핵심 지표 25열, 모델별 5행. `model_summary.csv`: 전체 지표 5행. 집합 단위 lexical/embedding 지표, validity 및 세부 축 비율, 원본/표본 format 비율을 분리했다.
- `cluster_distribution.csv`: 공동 k=10/20/50 군집의 모델별 분포 및 VALID/INVALID/UNCERTAIN 수, 총 400행.
- `categorical_distribution.csv`: 분야/요청 유형/주 결함 분포와 validity 수. 분야·유형 entropy는 summary에 있다.
- `metric_dictionary.csv`: 모든 데이터 열의 scope·단위·분모·정의·방향. CSV는 UTF-8 BOM이며 null/미파싱/정의 불가는 빈칸이다. False로 대체하지 않는다.
- `export_manifest.json`: 모든 입력·원본 source·계산 snapshot 및 출력 SHA256 검증 기록.

추가 연관분석·군집 비교는 [SUPPLEMENTARY_METRICS.md](SUPPLEMENTARY_METRICS.md)를 참고한다.

초기 판정은 모델명과 기존 판정을 가린 **새 LLM 검토**로 수행했고, 마지막 교차검토에서는 기존 판정과 근거도 확인했다. 인간 ground truth가 아니다. 세부 축은 PASS/FAIL/U, 최종 validity는 VALID/INVALID/UNCERTAIN이다. 이전 1,000개 판정과 다를 수 있으며 `prior_validity`, `initial_validity`, `validity`, 변경 여부와 근거를 보존했다. `adjudications.jsonl`이 있으면 명시한 필드만 최종값으로 덮어쓴다. 생성기의 제시 답 정답률·난도·참신성은 채점하지 않았다.

`validity_valid_pct`와 Wilson 95% 구간은 VALID/N이며 UNCERTAIN도 N에 포함한다. `validity_valid_among_decided_pct`는 별도 VALID/(VALID+INVALID)이다. Wilson은 조건부 1,000개 집합에서 뽑은 100개 표본의 sampling 참고 구간이다. LLM 판정 오차와 유한모집단 보정(finite population correction)은 반영하지 않는다. N=100이므로 작은 비율 차이는 표본 변동과 함께 읽어야 한다. 모든 세부 축 비율은 전체 표본이 분모이며 U와 미기록을 분리한다. 원본 format 비율의 분모는 원본 생성 전체, 표본 format은 100개다. flag가 누락되면 전체 비율은 빈칸, known 분모의 observed 비율은 별도 저장한다.

0/1은 답 전체가 단일 명시적 exact-rational scalar일 때만 판정한다. 단순 수·소수·과학 표기·분수와 전체 math/boxed wrapper만 처리하며 풀이/목록/일반 식에서 숫자를 추출하지 않는다. 전체 100개 분모의 비율, 파싱 성공 scalar 분모의 비율, parsing coverage를 따로 제공한다. 이는 **정답 정확도나 문제의 정답이 0/1인지 검증한 값이 아니다**.

R-Zero BLEU는 `str.split`, 대소문자 유지, BLEU4 균등가중치, method1 epsilon=.1이다. 앞 `source_index` 질문을 hypothesis, 뒤 질문을 reference로 한 방향 계산 후 대칭 복사하므로 원본 순서에 의존한다. reward 군집은 중복 문자열 계산을 재사용하되 발생횟수를 복원하고 average linkage distance<.5를 적용한다. 표준 leave-one-out multi-reference Self-BLEU는 별도 열이다. BLEU 군집 label은 모델 사이에 비교하지 않는다. Lexical word 지표는 NFKC+casefold Unicode 영숫자 run을 사용하므로 언어별 공백·구두점·단어 경계 차이의 영향을 받는다.

질문 본문만 같은 Qwen3-Embedding-4B에 넣었다(bare question, instruction 없음, BF16 SDPA, left padding/last-token pooling, float32 L2, batch16, 최대8192 tokens, truncation 금지). 공통500 벡터에서 k=10/20/50 K-means++를 한번 fit하고 seed={seed}, 모델별 동일 100개 가중치를 사용했다. 구현은 NumPy Lloyd n_init10이며 기존 분석의 sklearn MiniBatchKMeans와 다르다. 공통 군집 label은 모델 간 공유하지만 숫자 cluster ID의 의미는 별도 수학분야 annotation label과 다르다. Vendi는 **모델 집합 단위** raw cosine Gram 고유값 entropy이며 `%`는 `100*Vendi/min(N,d)`다. DCScore tau=1/.1/.05, NovelSum은 기존 정규화 정의와 공동500 exact-vector-deduplicated 10NN density를 따른다. cosine 유사도는 수학적 동치 판정이 아니다.

계산 job `{job_id}`, 환경 `r-self2`, 설치 변경·별도 외부 추론 API 호출 없음. 모델 revision: `{model_info.get('revision','metrics embedding manifest 참조')}`; cache: `{model_info.get('snapshot','metrics embedding manifest 참조')}`. 원본 generation/review 파일 SHA256와 표본 원본행 복사, metrics의 입력/cache/snapshot hash를 검증했다. 실제 validity별 집합 재계산에는 `metric_reference.npz`의 공통 labels/density를 재사용해야 하며 집합 크기 차이를 같이 표시해야 한다.
'''
    (out/'README.md').write_text(readme)
    outputs = [out/name for name in ('questions_metrics.csv','model_summary.csv','model_summary_core.csv','cluster_distribution.csv',
                                      'categorical_distribution.csv','metric_dictionary.csv','README.md')]
    outputs += [out/'by_model'/f'{model}.csv' for model in by_model]
    result = {'rows':len(rows),'models':dict(counts),'common_cluster_rows':len(cluster_rows),
              'job_id':str(job_id),'sample_selection':manifest.get('selection'),
              'sample_sources':manifest['sources'],'input_sha256':input_hashes,
              'verified_source_sha256':source_hashes,'verified_computation_code_sha256':code_checks,
              'export_code_sha256':digest(__file__),
              'output_sha256':{str(path.relative_to(out)):digest(path) for path in outputs}}
    write_json(out/'export_manifest.json',result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--job-id',default='295870')
    args = parser.parse_args()
    result = export(args.out,args.job_id)
    print(f'Exported {result["rows"]} rows, {len(result["models"])} models, {result["common_cluster_rows"]} cluster rows')


if __name__ == '__main__':
    main()
