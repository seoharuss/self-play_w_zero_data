"""Small CSV aggregations of already computed panel metrics and reviewed labels."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    counts = Counter(r['validity'] for r in rows)
    n = len(rows)
    return dict(n=n, valid_count=counts['VALID'], invalid_count=counts['INVALID'],
                uncertain_count=counts['UNCERTAIN'],
                valid_percent=100*counts['VALID']/n if n else None,
                invalid_percent=100*counts['INVALID']/n if n else None,
                uncertain_percent=100*counts['UNCERTAIN']/n if n else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out.resolve()
    sample = read_jsonl(out/'sample.jsonl')
    annotations = [r for who in ('root', 'b', 'c')
                   for r in read_jsonl(out/f'annotations_{who}.jsonl')]
    assert len(annotations) == len(sample) == 500
    reviewed = {r['item_id']: r for r in annotations}
    assert len(reviewed) == 500
    if (out/'adjudications.jsonl').exists():
        for r in read_jsonl(out/'adjudications.jsonl'):
            reviewed[r['item_id']].update(r)
    metrics = json.loads((out/'metrics.json').read_text())
    automatic = {r['item_id']: r for model in metrics['models'].values()
                 for r in model['per_question']}
    rows = [dict(r, **{k: v for k, v in automatic[r['item_id']].items()
                      if k not in r}, **{k: v for k, v in reviewed[r['item_id']].items()
                                        if k != 'item_id'}) for r in sample]
    models = sorted({r['model_key'] for r in rows})
    groups = {model: [r for r in rows if r['model_key'] == model] for model in models}
    answers = []
    for model, group in groups.items():
        selectors = {
            'zero': lambda r: r['answer_is_zero'] is True,
            'one': lambda r: r['answer_is_one'] is True,
            'other_rational': lambda r: r['answer_parse_status'] == 'scalar' and not r['answer_is_zero_or_one'],
            'non_scalar': lambda r: r['answer_parse_status'] == 'non_scalar',
            'unparseable': lambda r: r['answer_parse_status'] == 'unparseable',
            'missing': lambda r: r['answer_parse_status'] == 'missing',
            'zero_or_one_combined': lambda r: r['answer_is_zero_or_one'] is True,
        }
        for category, select in selectors.items():
            subset = [r for r in group if select(r)]
            answers.append(dict(model_key=model, answer_category=category,
                                overlaps_other_categories=category == 'zero_or_one_combined',
                                percent_of_model_sample=100*len(subset)/len(group), **summarize(subset)))
    write_csv(out/'answer_validity.csv', answers)

    profiles, distances = [], []
    for k in (10, 20, 50):
        field = f'kmeans_{k}_cluster'
        for cluster in range(k):
            subset = sorted((r for r in rows if r[field] == cluster), key=lambda r: r['item_id'])
            profiles.append(dict(k=k, cluster=cluster, **summarize(subset),
                                 model_counts=json.dumps(Counter(r['model_key'] for r in subset), sort_keys=True),
                                 math_domain_counts=json.dumps(Counter(r['math_domain'] for r in subset), sort_keys=True),
                                 example_item_ids=';'.join(r['item_id'] for r in subset[:3])))
        vectors = {m: [sum(r[field] == j for r in groups[m])/len(groups[m]) for j in range(k)]
                   for m in models}
        for i, first in enumerate(models):
            for second in models[i+1:]:
                p, q = vectors[first], vectors[second]
                js = 0.0
                for a, b in zip(p, q):
                    middle = (a+b)/2
                    if a:
                        js += .5*a*math.log2(a/middle)
                    if b:
                        js += .5*b*math.log2(b/middle)
                distances.append(dict(k=k, first_model=first, second_model=second,
                                      jensen_shannon_divergence_bits=max(0, js),
                                      jensen_shannon_distance=math.sqrt(max(0, js))))
    write_csv(out/'cluster_profiles.csv', profiles)
    write_csv(out/'model_cluster_distance.csv', distances)

    associations = []
    fields = ('character_count', 'output_tokens', 'standard_self_bleu4',
              'rzero_bleu_nn_similarity', 'embedding_nn_cosine_similarity',
              'novelsum_contribution', 'raw_format_ok', 'final_format_ok',
              'answer_is_zero_or_one')
    for model, group in groups.items():
        for field in fields:
            values = [(float(r[field]), float(r['validity'] == 'VALID')) for r in group
                      if r['validity'] in ('VALID', 'INVALID') and
                      isinstance(r.get(field), (int, float)) and math.isfinite(float(r[field]))]
            n = len(values)
            yes = [x for x, y in values if y == 1]
            no = [x for x, y in values if y == 0]
            mean_yes = sum(yes)/len(yes) if yes else None
            mean_no = sum(no)/len(no) if no else None
            correlation = None
            if n and yes and no:
                mx, my = sum(x for x, _ in values)/n, len(yes)/n
                sx = sum((x-mx)**2 for x, _ in values)
                sy = sum((y-my)**2 for _, y in values)
                if sx and sy:
                    correlation = sum((x-mx)*(y-my) for x, y in values)/math.sqrt(sx*sy)
            associations.append(dict(model_key=model, feature=field, n=n,
                                     valid_count=len(yes), invalid_count=len(no),
                                     mean_valid=mean_yes, mean_invalid=mean_no,
                                     valid_minus_invalid=mean_yes-mean_no if yes and no else None,
                                     point_biserial_correlation=correlation))
    write_csv(out/'feature_validity_associations.csv', associations)
    (out/'SUPPLEMENTARY_METRICS.md').write_text(
        '# 추가 비교표\n\n'
        '- `answer_validity.csv`: 답의 0·1·기타 유리수·비수치·미파싱·누락별 V/I/U. '
        '`zero_or_one_combined`는 앞의 zero/one과 겹치는 보조 행이다. '
        '비율의 분모는 해당 행 n이며, `percent_of_model_sample`만 모델별 100개가 분모다. 답의 정오 평가는 아니다.\n'
        '- `cluster_profiles.csv`: 공통 500개에서 얻은 k=10/20/50 군집별 V/I/U, 모델·수학분야 분포. '
        '예시 ID는 해당 군집에서 ID순 처음 3개로, 중심에 가장 가까운 문항이라는 뜻은 아니다.\n'
        '- `model_cluster_distance.csv`: 같은 공통 군집에 대한 모델별 빈도분포 사이 Jensen–Shannon divergence '
        '(log2, 0–1 bit)와 그 제곱근 거리(0–1). 클수록 주제 분포가 다르며 품질 우열은 뜻하지 않는다.\n'
        '- `feature_validity_associations.csv`: 모델별 VALID/INVALID만 사용하며 UNCERTAIN과 해당 지표의 누락을 제외한다. '
        '평균 차이와 점이연상관(Pearson correlation of feature and 1[VALID])을 기록한다. '
        '표본이 없거나 분산이 0인 상관은 빈칸이다. 0·1 여부의 경우 파싱 가능한 유리수 답만 포함한다. '
        '형식 bool은 0/1, 그 외 평균 단위는 원본 지표와 같다. 인과관계·유의성 검정 결과가 아니다.\n', encoding='utf-8')


if __name__ == '__main__':
    main()
