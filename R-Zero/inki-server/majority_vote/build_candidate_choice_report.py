#!/usr/bin/env python3
"""Build a self-contained, offline HTML report from a completed choice experiment."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

HERE = Path(__file__).resolve().parent
DEFAULT_RUN = HERE / "results/candidate_choice_qwen3_4b_instruct_20261126T045714Z"
DEFAULT_GPT_ANALYSIS = HERE / "results/gpt_reference_analysis_20261126T094523Z"


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def cohort(rows):
    eligible = [r for r in rows if r["comparison_eligible"]]
    exact = sum(r["exact_match"] is True for r in eligible)
    equiv = sum(r["rzero_equivalent_match"] is True for r in eligible)
    return {"questions": len(rows), "comparable_questions": len(eligible),
            "valid_selections": sum(r["selection"]["status"] == "ok" for r in rows),
            "exact_matches": exact, "exact_agreement": exact / len(eligible) if eligible else None,
            "rzero_equivalent_matches": equiv,
            "rzero_equivalent_agreement": equiv / len(eligible) if eligible else None}


def failure_reason(row):
    s = row["selection"]
    if s["status"] == "ok":
        return None
    if s["status"] == "no_candidates":
        return "답 후보 없음"
    if s["finish_reason"] == "length":
        return "응답 token 상한 도달"
    if len(re.findall(r"<choice>\s*([A-Z])\s*</choice>", s["response"], re.I)) > 1:
        return "선택 태그 복수 출력"
    return "선택 형식 불충족"


def gpt_group(rows):
    majority = [r for r in rows if r["gpt_comparison"]["gpt_vs_majority"]["match"] is not None]
    decisive = [r for r in majority if r["gpt_comparison"]["gpt_vs_majority"]["decisive"]]
    selection = [r for r in rows if r["gpt_comparison"]["gpt_vs_selection"]["decisive"]]
    paired = [r for r in rows if r["gpt_comparison"]["gpt_vs_majority"]["decisive"] and r["gpt_comparison"]["gpt_vs_selection"]["decisive"]]
    different = [r for r in decisive if r["gpt_comparison"]["gpt_vs_majority"]["match"] is False]
    return {"questions": len(rows), "majority_comparable": len(majority), "majority_decisive": len(decisive),
            "majority_unknown": len(majority)-len(decisive),
            "majority_matches": sum(r["gpt_comparison"]["gpt_vs_majority"]["match"] is True for r in decisive),
            "majority_mismatches": len(different), "selection_decisive": len(selection),
            "selection_matches": sum(r["gpt_comparison"]["gpt_vs_selection"]["match"] is True for r in selection),
            "paired_questions":len(paired),
            "paired_majority_matches":sum(r["gpt_comparison"]["gpt_vs_majority"]["match"] is True for r in paired),
            "paired_selection_matches":sum(r["gpt_comparison"]["gpt_vs_selection"]["match"] is True for r in paired),
            "supports": dict(Counter(r["gpt_comparison"]["support"] for r in rows)),
            "mismatch_coverage": dict(Counter(str(r["gpt_comparison"]["gpt_in_candidates"]) for r in different))}


def simple_comparisons(rows):
    """Keep all 500 rows; unavailable answers are not called disagreements."""
    for row in rows:
        qwen_available = row["comparison_eligible"] and row["selection"]["status"] == "ok"
        relation = {"majority_model": ("same" if row["rzero_equivalent_match"] else "different")
                    if qwen_available else "unavailable"}
        for key, pair in (("majority_gpt", row["gpt_comparison"]["gpt_vs_majority"]),
                          ("model_gpt", row["gpt_comparison"]["gpt_vs_selection"])):
            relation[key] = ("same" if pair["match"] else "different") if pair["decisive"] else "unavailable"
        row["comparison"] = relation
    pairs=[]
    for key, left, right in (("majority_model","R-Zero majority vote","Model answer"),
            ("majority_gpt","R-Zero majority vote","GPT answer"),
            ("model_gpt","Model answer","GPT answer")):
        counts=Counter(row["comparison"][key] for row in rows)
        if sum(counts.values()) != len(rows): raise ValueError("Comparison counts do not sum to all questions")
        pairs.append({"key":key,"left":left,"right":right,"total":len(rows),
                      **{k:counts[k] for k in ("same","different","unavailable")}})
    return pairs


def integrate_target(rows, directory):
    analysis=read_json(directory/'target_condition_analysis.json')
    for filename,sha in analysis['source_sha256'].items():
        if sha256(Path(filename))!=sha:raise ValueError('Target-case audit source changed')
    lookup={r['id']:r for r in analysis['cases']}
    observed=[]
    for row in rows:
        c=row['comparison']
        row['target_condition']=c['majority_model']=='different' and c['majority_gpt']=='different' and c['model_gpt']=='same'
        row['target_audit']=lookup.get(row['id'])
        if row['target_condition']:observed.append(row['id'])
    if set(observed)!=set(lookup) or len(observed)!=analysis['target_count']:
        raise ValueError('Target condition and audited cases differ')
    return analysis


def integrate_gpt(rows, directory):
    from api_solver import extract_boxed
    from gpt_comparison import summarize
    plan = read_json(directory / "plan.json")
    summary = read_json(directory / "summary.json")
    path = directory / "gpt_comparison.jsonl"
    comparisons = read_jsonl(path)
    if sha256(path) != summary["output_sha256"] or any(summary[k] != v for k,v in summarize(comparisons).items()):
        raise ValueError("GPT comparison checksum/summary differs")
    for source in plan["sources"].values():
        if sha256(Path(source["path"])) != source["sha256"]:
            raise ValueError("Comparison source changed")
    gpt_run = Path(plan["gpt_run"])
    answers = read_jsonl(gpt_run / "api_answers.jsonl")
    if sha256(gpt_run / "api_answers.jsonl") != read_json(gpt_run / "summary.json")["output_sha256"]:
        raise ValueError("GPT response checksum differs")
    lookup = {r["id"]: r for r in answers}
    comp = {r["id"]: r for r in comparisons}
    if len(lookup) != 500 or set(lookup) != {r["id"] for r in rows} or set(comp) != set(lookup):
        raise ValueError("Missing/duplicate IDs in three-way comparison")
    audit = read_json(directory / "manual_audit.json")
    for filename, sha in audit["source_sha256"].items():
        if sha256(Path(filename)) != sha: raise ValueError("Direct-audit source changed")
    audited = {r["id"]: r for r in audit["cases"]}
    for row in rows:
        g,c = lookup[row["id"]],comp[row["id"]]
        if row["question"] != g["question"] or row["question"] != c["question"] or g["boxed_answer"] != c["gpt_answer"]:
            raise ValueError("GPT join question/answer mismatch")
        if extract_boxed(g["response"]) != g["boxed_answer"]:
            raise ValueError("GPT extraction differs")
        if row["majority_vote"] != c["majority_vote"] or row["selection"]["answer"] != c["selection_answer"]:
            raise ValueError("Qwen answer mismatch")
        row.update(gpt=g,gpt_comparison=c,audit=audited.get(row["id"]))
    groups=[]
    for key,title,items in (("all","전체",rows),
        ("kept","학습 필터 통과",[r for r in rows if r["majority_vote"]["rzero_filter_keep"]]),
        ("disagreement","Qwen 두 방식 불일치",[r for r in rows if r["gpt_comparison"]["old_valid_disagreement"]]),
        ("kept_disagreement","학습 필터 통과 + Qwen 불일치",[r for r in rows if r["majority_vote"]["rzero_filter_keep"] and r["gpt_comparison"]["old_valid_disagreement"]]),
        ("unanimous","기존 10/10표",[r for r in rows if r["majority_vote"]["count"]==10])):
        groups.append({"key":key,"title":title,**gpt_group(items)})
    by_vote=[{"votes":n,**gpt_group([r for r in rows if r["majority_vote"]["count"]==n])} for n in range(1,11)]
    kept=next(g for g in groups if g["key"]=="kept")
    disagreement=next(g for g in groups if g["key"]=="disagreement")
    all_group=next(g for g in groups if g["key"]=="all")
    wrong=[r for r in audit["cases"] if r["majority_correct"] is False]
    strict=sum(r["majority_votes"]>5 for r in wrong)
    audit["confirmed_wrong_strict_majority"]=strict
    audit["confirmed_wrong_lower_bound_of_kept"]=len(wrong)/kept["questions"]
    findings=[
        {"title":"Valid 문제에서도 잘못된 학습 답이 만들어지는 사례를 확인했다",
         "body":f"학습 필터를 통과한 정수 불일치 {audit['selection_frame_size']}문제 중 원본 순서의 처음 {audit['reviewed']}문제를 직접 전수 계산했다. {len(wrong)}문제 모두 majority 답이 틀렸으며, 이 중 {strict}문제는 6표 이상을 얻은 오답이다. 이 데이터의 학습 후보 {kept['questions']}개 중 최소 {len(wrong)}개({100*len(wrong)/kept['questions']:.2f}%)에서 오답 학습 답의 존재를 확인했다. 이 수치는 표본으로 추정한 전체 오답률이 아니라, 직접 확인한 사례 수에 따른 하한이다."},
        {"title":"투표 선택의 실패와 Solver 자체의 답 생성 실패를 분리해야 한다",
         "body":f"직접 확인한 오답 {len(wrong)}개 중 {audit['correct_candidate_present_but_majority_wrong']}개는 실제 정답이 기존 10개 응답 안에 있었는데도 다른 답이 대표로 선택됐다. 나머지 {len(wrong)-audit['correct_candidate_present_but_majority_wrong']}개는 기존 후보 어디에도 실제 정답이 없었다. 전자는 집계/선택 과정의 오답 학습 답 생성이고, 후자는 후보 생성 능력의 한계이므로 투표 규칙만 바꾸어 해결된다고 볼 수 없다. GPT를 참조한 학습 후보의 불일치 {kept['majority_mismatches']}개에서도 GPT 답이 후보에 있는 경우 {kept['mismatch_coverage'].get('True',0)}개, 없는 경우 {kept['mismatch_coverage'].get('False',0)}개, 판정 불완전 {kept['mismatch_coverage'].get('None',0)}개다. 이 전체 수치는 GPT를 참조한 결과이며, 직접 확인한 오답 수와 구분한다."},
        {"title":"GPT 비교는 전체 위험 신호이며, GPT 자체도 틀릴 수 있다",
         "body":f"학습 필터 통과 집단에서 판정 가능한 {kept['majority_decisive']}문제 중 {kept['majority_mismatches']}문제가 GPT 답과 동치 불일치다. 이를 곧바로 실제 오답률로 해석하지 않는다. 직접 검증 {audit['reviewed']}개 중 GPT도 {audit['confirmed_wrong_gpt']}개 틀렸고, 6자리 회문 문제의 실제 답은 25인데 GPT는 24를 냈다. 후보 선택 답과 GPT가 모두 majority와 다른 사례도, 독립 검증 전에는 정답 인증이 아니다."},
        {"title":"후보 선택과 majority의 불일치만으로 어느 쪽이 우수한지 결론내리지 않는다",
         "body":f"Qwen의 두 답이 실제로 달랐던 {disagreement['questions']}문제에서 GPT는 후보 선택 답만 지지 {disagreement['supports'].get('selection_only',0)}개, majority만 지지 {disagreement['supports'].get('majority_only',0)}개, 둘 다 불일치 {disagreement['supports'].get('neither',0)}개다. 두 답 모두 일치 판정은 {disagreement['supports'].get('both',0)}개이며, 생길 경우 기존 불일치 판정과의 비일관성으로 분리한다. 판정 실패도 별도 표시한다. 동일한 {all_group['paired_questions']}문제에서 비교한 GPT 일치 수는 majority {all_group['paired_majority_matches']}개, 후보 선택 {all_group['paired_selection_matches']}개다. 현재 자료는 후보 선택 방식이 더 낫다는 증거를 제공하지 않는다. 단일 후보 215문제의 강제 일치가 이 분석을 부풀리지 않도록 집단을 분리했다."},
        {"title":"학습에 잘못된 유인이 생기는 경로는 있지만, 학습 성능 저하의 인과 효과는 아직 측정하지 않았다",
         "body":"R-Zero Solver 보상은 majority 학습 답과 응답의 동치를 비교한다. 직접 검증한 정수 오답을 학습 답으로 쓰면, 실제 정답은 정수 fast path에서 불일치(0), 오답 학습 답을 그대로 출력하면 일치(1)가 된다. 다만 이 실험은 Qwen3-4B-Instruct-2507의 고정 추론과 학습 필터 진단이며 GRPO 재학습을 수행하지 않았다. 따라서 ‘오답 보상 신호가 존재한다’는 증거이며, ‘majority 방식 때문에 실제 학습 성능이 얼마나 떨어졌다’는 인과 추정은 아니다."}
    ]
    result={"directory":str(directory),"plan":plan,"summary":summary,"groups":groups,"by_vote":by_vote,
            "gpt_summary":read_json(gpt_run/'summary.json'),"audit":audit,"findings":findings,
            "limitations":["500문제의 VALID 판정은 이전 LLM 검토다. 직접 확인한 10개 외의 문제 전체에 수학적 validity 증명을 제공하지 않았다.",
            "직접 검증 표본은 학습 필터 통과·정수 답 불일치 집단의 앞 10개이며 무작위 표본이 아니다. 검증 10개 중 10개 오답이라는 비율을 전체에 외삽하지 않는다.",
            "GPT는 질문만 받아 독립적으로 1회 풀었으며, 사람의 확정 정답 집합이 아니다. CoSineVerifier도 모델 판정이므로 오판 가능성이 있다. 판정문 누락은 불일치 증거와 구분했다.",
            "GPT 1개와 기존 majority 7개는 최종 답을 추출하지 못했다. 후보 선택 실패 7개와도 구분하여 분모를 표시했다.",
            "다음 인과 실험은 동일 문제·동일 학습 예산에서 majority 학습 답과 검증 답만 교체해 학습·평가하는 것이다. 이번에는 실행하지 않았다."]}
    write_path=directory/'report_analysis.json'
    write_path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


def build(run, output, gpt_analysis=DEFAULT_GPT_ANALYSIS):
    plan = read_json(run / "plan.json")
    summary = read_json(run / "summary.json")
    rows = read_jsonl(run / "candidate_choice.jsonl")
    if sha256(run / "candidate_choice.jsonl") != summary["output_sha256"]:
        raise ValueError("Result checksum differs from the completed summary")
    for key, group in (("all", rows), ("single_candidate", [r for r in rows if len(r["candidates"]) == 1]),
                       ("multiple_candidates", [r for r in rows if len(r["candidates"]) > 1])):
        if cohort(group) != summary[key]:
            raise ValueError(f"Summary differs from result rows: {key}")
    original = Path(plan["source_run"]) / "majority_vote.jsonl"
    if sha256(original) != plan["source_sha256"]:
        raise ValueError("Original ten-answer results changed")
    old = read_jsonl(original)
    if len(rows) != plan["questions"] or [r["id"] for r in rows] != [r["id"] for r in old]:
        raise ValueError("Question IDs differ or duplicate/missing rows")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate question ID")
    for i, (row, source) in enumerate(zip(rows, old, strict=True), 1):
        if row["question"] != source["question"] or row["majority_vote"] != source["majority_vote"]:
            raise ValueError(f"Original question/vote differs: {row['id']}")
        answers = [s["boxed_answer"] for s in source["samples"]]
        candidates = [c["answer"] for c in row["candidates"]]
        if len(answers) != 10 or len(candidates) != len(set(candidates)) or set(candidates) != set(answers) - {"", "None"}:
            raise ValueError(f"Candidate deduplication differs: {row['id']}")
        row.update(number=i, sample_answers=answers, answer_counts=dict(Counter(answers)),
                   failure_reason=failure_reason(row))
    groups = []
    for key, title, subset in (("all", "전체", rows),
            ("single", "후보 1개", [r for r in rows if len(r["candidates"]) == 1]),
            ("multi", "후보 여러 개", [r for r in rows if len(r["candidates"]) > 1])):
        eligible = [r for r in subset if r["comparison_eligible"]]
        parts = {"exact": sum(r["exact_match"] is True for r in eligible),
                 "equiv_only": sum(r["exact_match"] is False and r["rzero_equivalent_match"] is True for r in eligible),
                 "different": sum(r["selection"]["status"] == "ok" and r["rzero_equivalent_match"] is False for r in eligible),
                 "invalid": sum(r["selection"]["status"] != "ok" for r in eligible)}
        if sum(parts.values()) != len(eligible):
            raise ValueError("Agreement categories do not partition the denominator")
        groups.append({"key": key, "title": title, **cohort(subset), "parts": parts})
    validation = read_json(run / "validation.json") if (run / "validation.json").exists() else None
    submission = read_json(run / "submission.json") if (run / "submission.json").exists() else {}
    payload = {"rows": rows, "groups": groups, "summary": summary, "plan": plan,
               "validation": validation, "job_id": submission.get("job_id"),
               "run_directory": str(run), "generated_at": datetime.now(timezone.utc).isoformat(),
               "candidate_histogram": dict(sorted(Counter(len(r["candidates"]) for r in rows).items())),
               "failures": dict(Counter(r["failure_reason"] for r in rows if r["failure_reason"]))}
    payload["gpt_analysis"] = integrate_gpt(rows,gpt_analysis)
    payload["simple_pairs"] = simple_comparisons(rows)
    payload["target_analysis"] = integrate_target(rows,gpt_analysis)
    # Embedded model text must never terminate the JSON script element.
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    for char, escaped in (("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e"),
                          ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        encoded = encoded.replace(char, escaped)
    template = (HERE / "simple_answer_report.html").read_text()
    if template.count("__REPORT_DATA__") != 1:
        raise ValueError("Expected exactly one data placeholder")
    output.parent.mkdir(parents=True, exist_ok=True)
    backup=output.with_name("report_before_gpt.html")
    if output.exists() and not backup.exists(): shutil.copy2(output,backup)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(template.replace("__REPORT_DATA__", encoded))
    temporary.replace(output)
    print(json.dumps({"report": str(output), "bytes": output.stat().st_size,
                      "questions": len(rows), "sha256": sha256(output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--out", type=Path, help="Default: <run>/report.html")
    parser.add_argument("--gpt-analysis",type=Path,default=DEFAULT_GPT_ANALYSIS)
    args = parser.parse_args()
    run = args.run.resolve()
    build(run, args.out.resolve() if args.out else run / "report.html",args.gpt_analysis.resolve())
