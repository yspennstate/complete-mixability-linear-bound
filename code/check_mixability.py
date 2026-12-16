"""Exact arithmetic tests of finite versions of the overlap and vector rounding lemmas.

The discrete examples test only the matching and rounding identities. The
continuous entropy and geometric inputs are analytic and have no discrete
hypotheses here. The direct enumeration uses both conditional kernels.
"""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product, combinations
from math import floor, ceil, isqrt
from pathlib import Path
from random import Random
import json
import sys
from time import monotonic
BASE=Path(__file__).resolve().parents[1]
def tuples(p,j):
    a=defaultdict(list)
    for xs in product(p,repeat=j):
        w=F(1)
        for x in xs:w*=p[x]
        a[sum(xs)].append((xs,w))
    return a
def sums(p,j):
    a={0:F(1)}
    for _ in range(j):
        b=defaultdict(F)
        for x,w in p.items():
            for y,z in a.items():b[x+y]+=w*z
        a=b
    return a
def tv(p,q):
    return sum(abs(p.get(x,0)-q.get(x,0)) for x in p.keys()|q.keys())/2
def deficit(p,m,k):
    pm,pk=sums(p,m),sums(p,k)
    opp={-x:w for x,w in pk.items()}
    loss=tv(pm,opp)
    sigma={s:min(w,opp.get(s,F(0))) for s,w in pm.items()}
    assert sum(sigma.values())==1-loss
    ds={}
    for j,pj,p0 in ((m,pm,sigma),(k,pk,{-x:w for x,w in sigma.items()})):
        pj1=sums(p,j-1)
        a={s:p0.get(s,0)/w for s,w in pj.items()}
        assert all(0<=u<=1 for u in a.values())
        assert sum((1-a[s])*w for s,w in pj.items())==loss
        for x in p:
            t={v+x:y for v,y in pj1.items()}
            e=sum((1-a[u])*w for u,w in t.items())
            assert 0<=e<=1
            assert abs(e-loss)<=tv(t,pj)
            ds[j,x]=e
        assert sum(ds[j,x]*w for x,w in p.items())==loss
    return loss,ds
def direct(p,m,k):
    loss,ds=deficit(p,m,k)
    A,B=tuples(p,m),tuples(p,k)
    r=defaultdict(F);c=defaultdict(F)
    marginal=defaultdict(F);total=F(0); count=0
    for s,ll in A.items():
        rr=B.get(-s,[])
        if not rr:continue
        alpha=sum(w for _,w in ll)
        beta=sum(w for _,w in rr)
        for lhs,l in ll:
            for rhs,b in rr:
                w=min(alpha,beta)*(l/alpha)*(b/beta)
                assert sum(lhs+rhs)==0
                r[lhs]+=w;c[rhs]+=w
                total+=w;count+=1
                for i,x in enumerate(lhs+rhs):marginal[i,x]+=w
    assert total==1-loss
    for E,sample in [(A,r),(B,c)]:
        for a in E.values():
            for x,w in a:assert 0<=sample[x]<=w
    for i in range(m+k):
        j=m if i<m else k
        for x,v in p.items():assert marginal[i,x]==v*(1-ds[j,x])
    return count
def probs(values):
    s=sum(values)
    return [F(x,s) for x in values]
def grid(M,p):
    stops=[F(0)]
    for b in p:stops.append(stops[-1]+M*b)
    assert stops[-1]==M
    cuts=sorted({F(0),F(1)}|{(-a)%1 for a in stops})
    marg=[F(0)]*len(p)
    for u,v in zip(cuts,cuts[1:]):
        t=(u+v)/2
        N=[floor(t+b)-floor(t+a) for a,b in zip(stops,stops[1:])]
        assert sum(N)==M and min(N)>=0
        err=[x-M*w for x,w in zip(N,p)]
        assert max(abs(x) for x in err)<1
        assert sum(max(x,0) for x in err)<=len(p)//2
        for i,x in enumerate(N):marg[i]+=x*(v-u)
        yield N,v-u
    assert marg==[w*M for w in p]
def box(rng,d):
    h=[rng.randint(1,6) for _ in range(d)]
    H=[x+rng.randint(0,9) for x in h]
    D=[2*x for x in H]
    c=[rng.randint(-6,6) for _ in h]
    pts=[[c[i]+rng.randint(-H[i],H[i]) for i in range(d)] for _ in range(rng.randint(1,d+1))]
    eta=probs([rng.randint(1,40) for _ in pts])
    other=[[rng.randint(-18,18) for _ in h] for _ in range(2)]
    otherw=probs([rng.randint(1,7) for _ in other])
    m=[sum(w*x for w,x in zip(eta,xx)) for xx in zip(*pts)]
    mw=[sum(w*x for w,x in zip(otherw,xx)) for xx in zip(*other)]
    L=[abs(x-y) for x,y in zip(*other)]
    q=F(rng.randint(1,19),19)
    Fmean=[(1-q)*x+q*y for x,y in zip(m,c)]
    bounds=[((d+1)//2+1)*a+b for a,b in zip(D,L)]
    mi=[max(3,ceil(F(3*a,b))) for a,b in zip(bounds,h)]
    N=ceil(sum(mi)/q)+rng.randint(0,5)
    target=N*q
    ks=defaultdict(F);a=floor(target)
    ks[a]=a+1-target;ks[a+1]=target-a
    linear=[F(0)]*d
    total=F(0);boxcount=F(0);pcount=[F(0)]*len(pts)
    cases=0
    for k,pk in ks.items():
        if not pk:continue
        assert k>=sum(mi)
        ms=mi[:];ms[0]+=k-sum(ms)
        for counts,pgrid in grid(N-k,eta):
            for i,xx in enumerate(zip(*pts)):
                err=sum(x*t for x,t in zip(xx,counts))-(N-k)*m[i]
                assert abs(err)<=((d+1)//2)*D[i]
            for W,pw in zip(other,otherw):
                wt=pk*pgrid*pw;cases+=1;total+=wt;boxcount+=wt*k
                for j,b in enumerate(counts):pcount[j]+=wt*b
                for i in range(d):
                    S=sum(a*t[i] for a,t in zip(counts,pts))
                    C=N*Fmean[i]+mw[i]-S-W[i]-k*c[i]
                    assert abs(C)<=bounds[i]
                    beta=3*C/(ms[i]*h[i])
                    assert abs(beta)<=1
                    shift=beta*h[i]/3
                    assert abs(shift)<=h[i]-F(2*h[i],ms[i])
                    assert S+W[i]+k*c[i]+ms[i]*shift==N*Fmean[i]+mw[i]
                    linear[i]+=wt*ms[i]*beta/h[i]
    assert total==1 and boxcount==N*q
    assert pcount==[N*(1-q)*x for x in eta]
    assert all(x==0 for x in linear)
    return cases
def constants():
    A=2**30
    assert F(16*32**4,A)==F(1,64)
    assert F(8*5+8,isqrt(A))+F(1,16)<=F(1,12)
    assert F(-1,2)+F(3,2)*(F(2,12)+F(6,64))==F(-7,64)
    assert 12**2>=16*5
    # Bounds used in (3) for N=n-1, using m >= n/4.
    assert F(4*5+4,isqrt(A))<F(1,2)
    # Worst-case uniform estimate, with n>=12, m=floor(n/2), even or odd.
    for n in range(12,50000):
        assert n//2-1>=F(n,4)
        assert (n-1)//2>=F(n,4)
def main():
    start=monotonic()
    constants()
    rng=Random(16122026)
    splits=0;direct_count=0;direct_tests=0
    for i in range(38):
        raw=[rng.randint(1,12) for _ in range(3)]
        z=probs(raw)
        xx=sorted(rng.sample(range(-8,10),len(raw)))
        avg=sum(a*b for a,b in zip(xx,z))
        p={x-avg:w for x,w in zip(xx,z)}
        assert sum(x*v for x,v in p.items())==0
        for m,k in [(2,2),(2,3),(3,3),(3,4),(4,4),(5,6),(6,6),(6,7)]:
            deficit(p,m,k);splits+=1
            if m+k<=8:direct_count+=direct(p,m,k);direct_tests+=1
    for a,b in [(1,1),(1,2),(1,3),(2,3),(2,5),(3,4)]:
        p={-a:F(b,a+b),b:F(a,a+b)}
        for m,k in [(2,2),(2,3),(3,3),(3,4),(4,4),(5,6),(6,6),(6,7)]:
            direct_count+=direct(p,m,k);direct_tests+=1
    # A small total loss can coexist with total loss at a rare atom.
    # Center the distribution by balancing unequal, extremely rare displacements.
    p={0:F(9999,10000),101:F(103,2040000),-103:F(101,2040000)}
    assert sum(x*v for x,v in p.items())==0 and sum(p.values())==1
    loss,ds=deficit(p,7,8)
    assert loss<F(1,1000) and ds[8,101]==1
    total=0
    for _ in range(500):
        total+=box(rng,rng.randint(1,8))
    out=dict(small_block_pairs=direct_tests,exact_zero_tuples=direct_count,
             further_conditional_comparisons=splits,rare_atom_loss=float(loss),
             rare_atom_conditional_loss=int(ds[8,101]),rounding_laws=500,
             rounding_scenarios=total,seed=16122026)
    print(json.dumps(out,indent=2),flush=True)
    print('Elapsed',round(monotonic()-start,1))
    (BASE/'evidence').mkdir(exist_ok=True)
    (BASE/'evidence'/'mixability_checks.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
