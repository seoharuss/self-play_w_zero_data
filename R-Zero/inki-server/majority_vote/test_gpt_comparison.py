import asyncio
import collections
import pytest
import gpt_comparison as gc


class FakeVerifier:
    def __init__(self, urls): self.stats=collections.Counter()
    async def __aenter__(self): return self
    async def __aexit__(self,*args): pass
    async def equivalent(self,q,a,b):
        self.stats['verifications']+=1
        if 'unknown' in (a,b):
            self.stats['no_verdict']+=1
            return False
        return {a,b}<={'0.5',r'\frac{1}{2}'}


def row(g='2',m='1',s='2'):
    return {'id':'q1','question':'What is 1+1?','gpt_answer':g,'majority_vote':{'answer':m,'rzero_filter_keep':True,'count':4},
            'selection_answer':s,'selection_status':'ok','old_equivalent_match':False,
            'candidates':[{'label':'A','answer':m},{'label':'B','answer':s}]}


@pytest.mark.parametrize('g,m,s,expected',[('2','1','2','selection_only'),('1','1','2','majority_only'),('3','1','2','neither')])
def test_three_way_support_and_candidate_coverage(monkeypatch,g,m,s,expected):
    import answer_equiv
    monkeypatch.setattr(answer_equiv,'Verifier',FakeVerifier)
    r=asyncio.run(gc.compare_question(row(g,m,s),['unused']))
    assert r['support']==expected and r['old_valid_disagreement']
    assert r['gpt_in_candidates']==(g in (m,s))
    summary=gc.summarize([r])
    assert summary['training_filter_kept']['questions']==1
    assert summary['old_valid_disagreements']['supports']=={expected:1}


def test_no_verdict_is_not_conclusive_disagreement(monkeypatch):
    import answer_equiv
    monkeypatch.setattr(answer_equiv,'Verifier',FakeVerifier)
    r=asyncio.run(gc.compare_question(row('unknown'),['unused']))
    assert not r['gpt_vs_majority']['decisive'] and r['support']=='unresolved'
    assert r['gpt_in_candidates'] is None
    s=gc.summarize([r])['all']
    assert s['gpt_majority_mismatches']==0 and s['unknown_majority_comparisons']==1


def test_missing_answers_and_equivalent_not_exact(monkeypatch):
    import answer_equiv
    monkeypatch.setattr(answer_equiv,'Verifier',FakeVerifier)
    missing=asyncio.run(gc.compare_question(row('None'),['unused']))
    assert missing['gpt_vs_majority']['match'] is None
    assert gc.summarize([missing])['all']['gpt_majority_comparable']==0
    equivalent=asyncio.run(gc.compare_question(row('0.5',r'\frac{1}{2}','2'),['unused']))
    assert equivalent['gpt_vs_majority']['match'] is True
    assert equivalent['gpt_vs_majority']['exact'] is False
