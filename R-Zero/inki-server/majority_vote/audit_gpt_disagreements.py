#!/usr/bin/env python3
"""Exact finite checks of the first ten retained, plain-integer GPT/majority disagreements."""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import isqrt
from pathlib import Path
import hashlib
import json
import re

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'
CHOICE=RESULTS/'candidate_choice_qwen3_4b_instruct_20261126T045714Z'
GPT=RESULTS/'api_solver_gpt-6.1-terra_20261126T085919Z'
ANALYSIS=RESULTS/'gpt_reference_analysis_20261126T094523Z'


def read(path):return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
def integer(s):return int(s) if isinstance(s,str) and re.fullmatch(r'[+-]?\d+',s) else None


def triples_2024():
    hits=[(x,y,2024-x-y) for x in range(2024//3+1)
          for y in range(x,(2024-x)//2+1) if (x*x+y*y+(2024-x-y)**2)%2024==0]
    return len(hits),{'solutions':hits},'x를 0..⌊2024/3⌋, y를 x..⌊(2024-x)/2⌋로 전수 열거하고 z=2024−x−y를 대입했다. 정렬·합·합동 조건을 모두 정수 연산으로 검사했다.'


def balanced_polynomials():
    total=sum(sum(a)==sum(abs(a[i+1]-a[i]) for i in range(15))
              for tail in product((0,1),repeat=15) for a in [tail+(1,)] )
    dp=Counter({(0,0,0):1,(1,1,0):1})
    for position in range(1,16):
        nxt=Counter()
        for (last,ones,changes),n in dp.items():
            for bit in ((1,) if position==15 else (0,1)):
                nxt[(bit,ones+bit,changes+(last!=bit))]+=n
        dp=nxt
    assert total==sum(n for (_,ones,changes),n in dp.items() if ones==changes)
    return total,{'enumerated':2**15,'independent_dynamic_programming':True},'a15=1을 고정한 2^15개 계수열 전체를 검사했다. 1의 개수와 인접 계수 변화 횟수를 비교했으며 (마지막 bit, 1의 수, 변화 수) 동적계획법으로 독립 재확인했다.'


def ternary_count():
    hits=[];other=[]
    for k in range(1,2025):
        value=k;digits=[]
        while value:digits.append(value%3);value//=3
        if digits.count(1)==2:
            if (k-sum(digits))%8==0:hits.append(k)
            if sum(digits[1::2])%4==0:other.append(k)
    assert hits==other
    return len(hits),{'first_examples':hits[:12],'last_examples':hits[-8:]},'1..2024를 모두 3진수로 변환해 1인 자리의 수와 (k−자리합) mod 8을 직접 검사했다. 3^(짝수)≡1, 3^(홀수)≡3 (mod 8)을 이용한 홀수 위치 자리합 조건으로도 재확인했다.'


def cubic_residues():
    gt=[n for n in range(1,2025) if pow(n,3,2024)>n%2024]
    fixed=[n for n in range(2024) if pow(n,3,2024)==n]
    zero_cubes=[n for n in range(1,2024) if pow(n,3,2024)==0]
    assert len(gt)*2+len(fixed)+len(zero_cubes)==2024
    return len(gt),{'fixed_residues':len(fixed),'nonzero_residues_with_zero_cube':zero_cubes,'symmetry_check':True},'n=1..2024의 두 나머지를 정확히 비교했다. 고정점 45개와 0이 아닌데 세제곱 나머지가 0인 3개(506,1012,1518)를 별도로 제외하면 n↔−n 대칭으로 증가/감소가 반씩 나뉘어 (2024−45−3)/2=988이다.'


def weighted_pairs():
    pairs=[(x,y) for x in range(1,101) for y in range(1,101) if (x*x+x*y+y*y)%(x+y+3)==0]
    total=sum(x+y for x,y in pairs)
    alternate=sum(s*sum((x*x-s*x+s*s)%(s+3)==0 for x in range(max(1,s-100),min(100,s-1)+1)) for s in range(2,201))
    assert total==alternate
    return total%1000,{'qualifying_pairs':len(pairs),'sum_before_modulo':total},'100×100개의 순서쌍을 모두 검사하고 x+y를 합했다. 별도로 s=x+y별로 묶어 x²−sx+s²의 나눗셈 조건으로 같은 합을 얻었다.'


def power_two_triangles():
    def count(v):return max(0,(v-1)//2-(v+2)//3+1)
    assert all(count(v)>=3 for v in range(18,24))
    assert all(count(v+6)==count(v)+1 for v in range(3,60))
    possible=[v for v in range(3,18) if count(v)>0 and count(v)==v%3]
    brute=Counter()
    for a in range(1,18):
        for b in range(a,18):
            for c in range(b,18):
                if a+b+c<=17 and 2**a+2**b>2**c:brute[a+b+c]+=1
    assert all(brute[v]==count(v) for v in range(3,18))
    return sum(possible),{'admissible_sums':possible,'counts':{str(v):count(v) for v in possible}},'비퇴화 조건은 b=c와 동치다. V=a+2b에서 삼각형 수는 max(0,⌊(V−1)/2⌋−⌈V/3⌉+1). V≥18에서는 수가 3 이상이라 V mod 3과 같을 수 없다. V=3..17을 전수 검사하고 실제 세 변 열거로 재확인했다.'


def eisenstein_primes():
    upper=10**6;sieve=bytearray(b'\x01')*upper;sieve[:2]=b'\x00\x00'
    for p in range(2,isqrt(upper-1)+1):
        if sieve[p]:sieve[p*p:upper:p]=b'\x00'*(((upper-1-p*p)//p)+1)
    total=0
    for m in range(2,1000):
        for n in range(1,m):
            f=m*m+m*n+n*n
            if f>=upper:break
            if sieve[f]:
                assert (pow(m,9,f)-pow(n,9,f))%f==0
                total+=1
    return total,{'sieve_upper_exclusive':upper,'m_upper_exclusive':1000},'f=m²+mn+n²는 m³−n³의 인수이므로 m⁹−n⁹도 항상 나눈다. f<10^6이면 m<1000이다. 1≤n<m<1000의 해당 f를 에라토스테네스 체로 정확히 검사했다.'


def product_parity():
    pairs=[(a,b) for a in range(1,101) for b in range(a+1,101) if (a+b)%2==0]
    negatives=sum((a+b)%4==2 for a,b in pairs)
    hits=[k for k in range(len(pairs)+1) if k%3==0 and k%2==negatives%2]
    assert negatives==1225 and len(pairs)==2450
    assert len(hits)==(2450-3)//6+1
    return len(hits),{'T_size':len(pairs),'negative_factors':negatives,'first_k':hits[:4],'last_k':hits[-4:]},'v≠0인 2450쌍 중 음수 인수는 1225개이므로 P=−1이다. 따라서 0≤k≤2450에서 k≡3 (mod 6)을 세어야 하며 408개다.'


def integer_quotient():
    hits=[(a,b) for a in range(1,1012) for b in range(a+1,2025-a) if (a*a+b*b)%(a*b+1)==0]
    return len(hits),{'solutions':hits},'a<b와 a+b≤2024에서 1≤a≤1011, a+1≤b≤2024−a가 완전한 범위다. 모든 순서쌍에 대해 (a²+b²) mod (ab+1)=0을 정수 연산으로 검사했다.'


def palindromic_squares():
    hits=[];prime_check=[]
    for prefix in range(100,1000):
        n=int(str(prefix)+str(prefix)[::-1]);witness=None
        for a in range(isqrt(n//2)+1):
            b=isqrt(n-a*a)
            if a*a+b*b==n:witness=(a,b);break
        if witness is not None:hits.append((n,*witness))
        value=n;valid=True;p=2
        while p*p<=value:
            exponent=0
            while value%p==0:value//=p;exponent+=1
            if p%4==3 and exponent%2:valid=False
            p+=1
        if value%4==3:valid=False
        if valid:prime_check.append(n)
    assert [n for n,a,b in hits]==prime_check
    return len(hits),{'all_N_a_b_witnesses':hits,'palindromes_checked':900,'independent_prime_factor_test':True},'900개 6자리 회문을 모두 만들고 0≤a≤√(N/2)에서 N−a²가 제곱인지 검사했다. 3 mod 4인 소인수의 지수가 짝수여야 한다는 두 제곱수 정리로도 재확인했다.'


CHECKS=[triples_2024,balanced_polynomials,ternary_count,cubic_residues,weighted_pairs,power_two_triangles,eisenstein_primes,product_parity,integer_quotient,palindromic_squares]
EXPECTED_IDS=['s2-q00446','s3-q00073','s3-q00574','s3-q00622','s0-q00224','s0-q00518','s0-q00314','s0-q00046','s2-q00600','s3-q00292']


def main():
    choices=read(CHOICE/'candidate_choice.jsonl');gpt={r['id']:r for r in read(GPT/'api_answers.jsonl')}
    original=read(RESULTS/'qwen3_4b_instruct_20261126_fixed/majority_vote.jsonl');old={r['id']:r for r in original}
    eligible=[r for r in choices if r['majority_vote']['rzero_filter_keep'] and integer(r['majority_vote']['answer']) is not None and integer(gpt[r['id']]['boxed_answer']) is not None and integer(r['majority_vote']['answer'])!=integer(gpt[r['id']]['boxed_answer'])]
    selected=eligible[:10]
    assert [r['id'].split('/')[-1] for r in selected]==EXPECTED_IDS
    audits=[]
    import inspect
    for row,check in zip(selected,CHECKS,strict=True):
        result,evidence,explanation=check()
        raw=[s['boxed_answer'] for s in old[row['id']]['samples']]
        count=sum(integer(a)==result for a in raw)
        audits.append({'id':row['id'],'question':row['question'],'validity_confirmed':True,
            'reference_answer':str(result),'majority_answer':row['majority_vote']['answer'],'majority_votes':row['majority_vote']['count'],
            'majority_correct':integer(row['majority_vote']['answer'])==result,
            'gpt_answer':gpt[row['id']]['boxed_answer'],'gpt_correct':integer(gpt[row['id']]['boxed_answer'])==result,
            'selection_answer':row['selection']['answer'],'selection_correct':integer(row['selection']['answer'])==result,
            'correct_answer_in_ten':count>0,'correct_answer_plain_integer_occurrences':count,
            'reward_under_majority_label':{'correct_integer_answer':0,'copy_incorrect_majority_answer':1,
                'basis':'원본 verifier_client.trivially_decided의 서로 다른 정수=False, 동일 답=True 규칙에 따른 보상 경로. 실제 GRPO 학습 측정은 아님.'},
            'training_filter_keep':True,'method':explanation,'evidence':evidence,'code':inspect.getsource(check)+'\nprint('+check.__name__+'())\n',
            'selection_rule':'원본 순서상 처음 10개: 학습 필터 통과 + majority/GPT 모두 정수 문자열 + 정수 값 불일치. 무작위 표본이 아니며 전체 오답률 추정에 사용하지 않음.'})
    output={'selection_frame_size':len(eligible),'reviewed':len(audits),'confirmed_wrong_majority':sum(not r['majority_correct'] for r in audits),
            'confirmed_wrong_gpt':sum(not r['gpt_correct'] for r in audits),'correct_candidate_present_but_majority_wrong':sum(not r['majority_correct'] and r['correct_answer_in_ten'] for r in audits),
            'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (CHOICE/'candidate_choice.jsonl',GPT/'api_answers.jsonl',Path(__file__).resolve())},'cases':audits}
    ANALYSIS.mkdir(parents=True,exist_ok=True)
    (ANALYSIS/'manual_audit.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k not in ('cases','source_sha256')},ensure_ascii=False))
    for a in audits:print(a['id'],a['reference_answer'],'majority',a['majority_answer'],'GPT',a['gpt_answer'],'correct candidate?',a['correct_answer_in_ten'])


if __name__=='__main__':main()
