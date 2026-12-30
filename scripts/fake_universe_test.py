"""Fake-universe test: apply BPR's fitting recipe to invented constants (a few seconds).
See doc/CASE_STUDY.md. BPR uses the integer-l^2 option only for the muon; the
"l2,int" rows allow it for any ratio, so the fair figure lies between the rows."""
import numpy as np
from math import log,pi,exp,sqrt
from sympy import nextprime,prevprime
rng=np.random.default_rng(1)
# integers reachable from the framework's own symbols {6,3,1,2}, + - *, by symbol count
lv={1:{6,3,1,2}}
for k in range(2,8):
    s=set()
    for i in range(1,k//2+1):
        for a in lv[i]:
            for b in lv[k-i]: s|={a+b,a*b,abs(a-b)}
    lv[k]={x for x in s if 0<x<=2000}
reach={k:np.array(sorted(set().union(*[lv[j] for j in range(1,k+1)]))) for k in (4,5,6,7)}
W=sqrt(3)
def best(r,I,laws):
    out=1e9
    if 'l2' in laws: out=min(out,np.abs(I.astype(float)**2/r-1).min())
    if 'int' in laws: out=min(out,np.abs(I/r-1).min())
    if 'shift' in laws: out=min(out,np.abs(I*(I+W)/(1+W)/r-1).min())
    return out
real=dict(cu=1270/2.16,tu=172760/2.16,mue=105.658/.511,taue=1776.86/.511)
bpr=dict(cu=abs(576/real['cu']-1),tu=abs(80089/real['tu']-1),mue=abs(210/real['mue']-1),taue=abs(3481/real['taue']-1))
print('BPR errors',{k:f'{v:.2%}' for k,v in bpr.items()},'rms',f"{sqrt(np.mean([v*v for v in bpr.values()])):.2%}")
rb=sqrt(np.mean([v*v for v in bpr.values()]))
N=5000
F=[[10**rng.uniform(1.5,3.5),10**rng.uniform(3,5),10**rng.uniform(1.5,3),10**rng.uniform(3,4)] for _ in range(N)]
for laws in (('l2',),('l2','int'),('l2','int','shift')):
  for k in (5,6,7):
    e=np.array([[best(r,reach[k],laws) for r in f] for f in F]); rms=np.sqrt((e**2).mean(1))
    print(laws,'symbols<=',k,f'median rms {np.median(rms):.2%}  fake universes fitted at least as well as BPR: {(rms<=rb).mean():.0%}')
# fake fine-structure constants
g=.5772156649; c=3+g-1/(2*pi); err=[]
for t in rng.uniform(100,180,2000):
    x=int(exp(sqrt(t-c))); ps=[]; 
    q=x+1
    for _ in range(12):
        q=prevprime(q)
        if q%4==1: ps.append(q);break
    q=x
    for _ in range(12):
        q=nextprime(q)
        if q%4==1: ps.append(q);break
    err.append(min(abs(log(p)**2+c-t)/t for p in ps))
print('fake 1/alpha in 100-180: median error',f'{np.median(err):.1e}','BPR',f'{.00264/137.036:.1e}','fake at least as good',f'{(np.array(err)<=.00264/137.036).mean():.0%}')
