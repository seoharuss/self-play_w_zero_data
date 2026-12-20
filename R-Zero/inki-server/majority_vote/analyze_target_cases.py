#!/usr/bin/env python3
"""Audit the precise condition: majority differs, Qwen selected answer equals GPT."""
from collections import Counter
from itertools import permutations
from math import comb, gcd, isqrt
from pathlib import Path
import hashlib
import inspect
import json
import re

HERE=Path(__file__).resolve().parent
OUT=HERE/'results/gpt_reference_analysis_20261126T094523Z'


def load(path):return json.loads(path.read_text())


def inversion_limit():
    return r'+\infty',{'lower_bound':'Q_n >= 1, hence n*Q_n >= n'},'항은 모두 비음수다. 순열 (2,1,3,…,n) 하나만 보아도 홀수 inversion과 s1=1로 합에 1을 더한다. 따라서 nQn≥n이고 극한은 +∞다. majority의 1은 극한값이 될 수 없다.'


def alternating_extrema():
    counts={}
    for n in range(3,9):
        strings=set()
        for p in permutations(range(n)):
            b=[]
            for i in range(n):
                prev,value,nxt=p[i-1],p[i],p[(i+1)%n]
                if prev<value>nxt:b.append(1)
                elif prev>value<nxt:b.append(0)
                else:break
            if len(b)==n:strings.add(tuple(b))
        counts[n]=len(strings)
        assert len(strings)==(2 if n%2==0 else 0)
    return r'\begin{cases}2/\binom{n}{n/2},&n\text{ even}\\0,&n\text{ odd}\end{cases}',{'strings_by_n':counts},'모든 자리가 극대 또는 극소이려면 1과 0이 번갈아 나와야 한다. 홀수 n에서는 불가능하고 짝수 n에서는 정확히 두 문자열이며 각 1의 수는 n/2다. majority는 홀수 n의 0인 경우를 빠뜨린 식이다. n=3..8의 모든 순열로도 확인했다.'


def stabilized_permutations():
    fib=[0,1]
    for _ in range(10):fib.append(fib[-1]+fib[-2])
    counts={}
    for n in range(3,9):
        value=sum(all((p[i]-i)%n in (0,1,n-1) for i in range(n)) for p in permutations(range(n)))
        assert value==fib[n-1]+fib[n+1]+2
        counts[n]=value
    return r'(\sqrt5-1)/2',{'S_n':counts,'formula':'S_n = F_(n-1) + F_(n+1) + 2'},'허용 순열은 인접한 두 자리를 교환하는 서로 겹치지 않는 교환들의 집합과, 원을 한 칸 통째로 돌리는 두 순열이다. 원 위 matching 수는 F(n−1)+F(n+1)이므로 S(n+1)/S(n)→φ, 물은 극한은 φ−1=(√5−1)/2다. n=3..8 전수 열거로 수열식을 확인했다.'


def integer_lines():
    constants=(1+1999,1-1999)
    assert all(t*t-2*t==1999**2-1 for t in constants)
    return r'\aleph_0',{'possible_x_plus_y':constants,'infinite_family':'(x,y)=(k,2000-k), k any integer'},'(x+y−1)²=1999²이므로 x+y는 2000 또는 −1998이다. 각 경우에 정수 x를 임의로 고를 수 있어 서로 다른 정수쌍이 무한히 많다. 두 개는 합 x+y의 종류 수이지 순서쌍의 수가 아니다.'


def residue_permutations():
    n=12;dp={0:1}
    for i in range(1,n+1):
        nxt=Counter()
        for mask,count in dp.items():
            for j in range(1,n+1):
                bit=1<<(j-1)
                if not mask&bit and j%3 in (i%3,(i+1)%3):nxt[mask|bit]+=count
        dp=nxt
    value=dp[(1<<n)-1]
    formula=sum(comb(4,k)**3 for k in range(5))*24**3
    assert value==formula
    return str(value),{'bitmask_DP':value,'independent_formula':formula},'열 12개의 사용 여부를 bitmask로 두고 각 행의 허용 나머지 조건을 만족하는 bijection을 전부 센다. 별도로 각 나머지 반에서 다음 반으로 이동하는 사람 수 k가 같음을 이용하면 (4!)³ Σ(k=0..4) C(4,k)³이며 같은 값을 얻는다.'


def rational_square_pairs():
    pairs=set()
    for u in range(2,11):
        for v in range(1,u):
            if gcd(u,v)!=1:continue
            a,b=u*u-v*v,u*u+v*v;d=gcd(a,b);a//=d;b//=d
            if a+b<=100:pairs.add((a,b))
    independent=set()
    for a in range(1,100):
        for b in range(a+1,101-a):
            if gcd(a,b)!=1:continue
            top,bottom=b+a,b-a;d=gcd(top,bottom);top//=d;bottom//=d
            if isqrt(top)**2==top and isqrt(bottom)**2==bottom:independent.add((a,b))
    assert pairs==independent
    return str(sum(a+b for a,b in pairs)),{'pairs':sorted(pairs)},'x/y를 기약분수 u/v로 쓰면 a=(u²−v²)/d, b=(u²+v²)/d이며 d는 1 또는 2다. a+b≤100에서 u≤10으로 유한화된다. 독립적으로 1≤a<b, a+b≤100에서 (b+a)/(b−a)가 유리수 제곱인지 검사해 같은 쌍 집합을 얻었다.'


def squarefree_image():
    N=2024
    values=[n for n in range(1,N+1) if all(n%(k*k)!=0 for k in range(2,isqrt(n)+1))]
    image=set()
    for n in range(1,N+1):
        value=n;core=1;p=2
        while p*p<=value:
            e=0
            while value%p==0:value//=p;e+=1
            if e%2:core*=p
            p+=1
        image.add(core*value)
    assert set(values)==image
    return str(len(values)),{'image_size':len(image),'max_n':N},'xy가 제곱이라는 조건은 x,y의 squarefree 부분이 같다는 뜻이다. y의 squarefree 부분을 d라 하면 가능한 최소 z는 d이고 f(y)=d다. 따라서 상의 크기는 2024 이하 squarefree 정수의 수다. 제곱수 나눗셈 검사와 소인수분해로 각각 1230개를 확인했다.'


def gf2_polynomials():
    powers=[1]
    for _ in range(100):
        x=powers[-1]<<1
        if x&8:x^=0b1011
        powers.append(x)
    value=sum(powers[a]^powers[b]^powers[c]==0 for a in range(101) for b in range(101-a) for c in range(101-a-b))
    other=sum(comb((100-a-b-c)//7+3,3) for a in range(7) for b in range(7) for c in range(7) if powers[a]^powers[b]^powers[c]==0)
    assert value==other
    return str(value),{'bounded_triples_enumerated':comb(103,3),'independent_residue_count':other},'x³+x+1의 이진 표현 1011로 나머지를 계산하고 a+b+c≤100인 모든 비음수 순서삼중쌍을 검사했다. x의 나머지는 주기 7이므로 각 지수의 mod 7 조합과 남는 7배수의 조합 수로도 같은 값을 확인했다.'


def quadratic_limit():
    return r'+\infty',{'feasible_vector':'x_i = sqrt(2/n)*cos(2*pi*i/n), n>=3','bound':'P_n >= cos(2*pi/n); n^2(1/2+P_n) >= n^2/2 for n>=4'},'제시한 cosine 벡터는 합 0, 제곱합 1이고 인접 곱의 합은 cos(2π/n)이다. n≥4이면 Pn≥0이므로 n²(1/2+Pn)≥n²/2→+∞다. majority의 2π²는 이 극한의 값이 아니다.'


def valuation_sequence_limit():
    return r'+\infty',{'x_1':'2^n','x_0':0,'bound':'S_n / 2^n >= (2^n)^2/2^n = 2^n'},'k=1에서 v=0이므로 x1=2^n이다. 첫 항 하나만으로 S(n)≥(x1−x0)²=4^n이므로 S(n)/2^n≥2^n→+∞다. 나머지 항은 모두 비음수다.'


def revised_gap_sum():
    modulus=10**9+7
    value=sum(comb(98+3*j,98) for j in range(34))%modulus
    dp=[1]+[0]*100
    for _ in range(99):
        running=0;nxt=[]
        for count in dp:running=(running+count)%modulus;nxt.append(running)
        dp=nxt
    independent=sum(dp[::3])%modulus
    wrong=333333336*comb(199,99)%modulus
    assert value==independent and value!=wrong
    return str(value),{'answer_under_revised_definition':value,'majority_formula_evaluated':wrong},'최종 Revised Definition을 따르면 G=a100−100이고 G=3j, j=0..33이다. 각 고정 G에서 99개 비음수 gap의 합을 세면 C(98+3j,98)이다. 조합식 합과 gap 동적계획법이 일치한다. 다만 원문에 잘못된 초안 정의도 남아 있으므로 명확히 valid한 문제의 증거에서는 보류한다.'


def gcd_triples():
    N=2024;direct=0
    for a in range(1,N-1):
        for b in range(1,N-a):
            c=N-a-b;p=gcd(gcd(a,b),c)*gcd(gcd(a+b,b+c),c+a)
            direct+=isqrt(p)**2==p
    value=comb(2023,2)-comb(127,2)
    assert direct==value
    return str(value),{'all_triples':comb(2023,2),'excluded_triples':comb(127,2),'direct_gcd_enumeration':direct},'g=gcd(a,b,c)로 나누면 두 gcd의 곱은 g² 또는 2g²이고, 후자는 축약한 세 수가 모두 홀수일 때다. N=8×253이므로 제외될 삼중쌍은 a=8x,b=8y,c=8z에서 x,y,z가 홀수이고 합이 253인 경우다. 그 수는 C(127,2)=8001이고 전체 C(2023,2)에서 빼면 된다. 모든 양의 삼중쌍의 gcd를 직접 검사해도 일치한다.'


NEW_CHECKS={'s0-q00624':inversion_limit,'s1-q00303':alternating_extrema,'s0-q00607':stabilized_permutations,
            's0-q00414':integer_lines,'s0-q00589':residue_permutations,'s2-q00372':rational_square_pairs,
            's3-q00112':squarefree_image,'s3-q00168':gf2_polynomials,'s1-q00033':quadratic_limit,
            's2-q00106':valuation_sequence_limit,'s1-q00029':revised_gap_sum,'s3-q00005':gcd_triples}


def main():
    rows=[json.loads(s) for s in (OUT/'gpt_comparison.jsonl').read_text().splitlines()]
    previous=load(OUT/'manual_audit.json');lookup={r['id']:r for r in previous['cases']}
    target=[r for r in rows if r['old_valid_disagreement'] and r['gpt_vs_majority']['decisive'] and r['gpt_vs_majority']['match'] is False and r['gpt_vs_selection']['decisive'] and r['gpt_vs_selection']['match'] is True]
    cases=[]
    for r in target:
        short=r['id'].split('/')[-1]
        if r['id'] in lookup:
            case=dict(lookup[r['id']])
        else:
            check=NEW_CHECKS[short];answer,evidence,method=check()
            # Numeric answers of the selected model are direct integers in these cases.
            if re.fullmatch(r'\d+',answer) and short!='s1-q00029':assert int(r['selection_answer'])==int(answer)
            case={'id':r['id'],'question':r['question'],'reference_answer':answer,'majority_answer':r['majority_vote']['answer'],
                  'majority_votes':r['majority_vote']['count'],'selection_answer':r['selection_answer'],'gpt_answer':r['gpt_answer'],
                  'majority_correct':False,'selection_correct':True,'gpt_correct':True,'validity_confirmed':short!='s1-q00029',
                  'correct_answer_in_ten':True,'training_filter_keep':r['majority_vote']['rzero_filter_keep'],
                  'method':method,'evidence':evidence,'code':inspect.getsource(check)+'\nprint('+check.__name__+'())\n'}
        case['target_condition']=True
        case['verification_status']='verified' if case['validity_confirmed'] else 'definition_caveat'
        case['interpretation_note']='' if case['validity_confirmed'] else '문제 원문에 초안과 수정 정의가 섞여 있어, 최종 수정 정의 기준으로만 두 답이 맞다고 확인했다. valid 문제의 확정 반례 수에는 포함하지 않는다.'
        cases.append(case)
    assert len(cases)==15 and all(not c['majority_correct'] and c['selection_correct'] and c['gpt_correct'] for c in cases)
    kept=[r for r in rows if r['majority_vote']['rzero_filter_keep']]
    valid=[c for c in cases if c['validity_confirmed']]
    result={'condition':'R-Zero majority vote != Model answer = GPT answer; all three pairwise comparisons checked',
            'questions':500,'target_count':len(cases),'rate_all_questions':len(cases)/500,
            'majority_model_disagreements':130,'rate_among_disagreements':len(cases)/130,
            'three_answers_comparable':483,'rate_among_comparable':len(cases)/483,
            'training_filter_kept':len(kept),'target_training_filter_kept':sum(c['training_filter_keep'] for c in cases),
            'rate_within_training_filter':sum(c['training_filter_keep'] for c in cases)/len(kept),
            'verified_valid_target_cases':len(valid),'definition_caveat_cases':len(cases)-len(valid),
            'verified_valid_target_training_kept':sum(c['training_filter_keep'] for c in valid),
            'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUT/'gpt_comparison.jsonl',OUT/'manual_audit.json',Path(__file__).resolve())},
            'cases':cases,'gpt_calls_in_analysis':0}
    (OUT/'target_condition_analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('cases','source_sha256')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
