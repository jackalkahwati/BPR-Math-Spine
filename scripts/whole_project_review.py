"""Whole-project review checks, 2026-12-30.

Reproduces every number in doc/derivations/whole_project_review_2026-12-30.md.
Run: python3 scripts/whole_project_review.py

Quark masses are MSbar at M_Z in the full SM: Huang & Zhou, PRD 103, 016010
(arXiv:2009.04851), taken from a search extract of the table, not the PDF.
Lepton masses at M_Z in the search section are approximate (ratios barely run).
"""
import itertools, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
MZ=dict(u=(1.23,.21),d=(2.67,.19),s=(53.16,4.61),c=(620.,17.),b=(2839.,26.),t=(168260.,750.))
W=3**.5; sh=-W*(1-1/24)
lab=dict(u=1,c=24,t=283); dn={'d':1*(1+W)+sh,'s':4*(4+W)+sh,'b':30*(30+W)+sh}
up={k:v*v for k,v in lab.items()}
f=2+1/(3*np.log(104761)); Eb=30*(30+W)
print("A common scale M_Z")
def row(n,pred,a,b):
    x=MZ[a][0]/MZ[b][0]; e=x*np.hypot(MZ[a][1]/MZ[a][0],MZ[b][1]/MZ[b][0])
    print(f" {n:8s} BPR {pred:9.2f} data {x:9.2f} +- {e:7.2f}  {pred/x-1:+.1%} {(pred-x)/e:+.1f}s")
row('t/c',up['t']/up['c'],'t','c');row('c/u',up['c'],'c','u');row('t/u',up['t'],'t','u')
row('b/s',dn['b']/dn['s'],'b','s');row('s/d',dn['s']/dn['d'],'s','d');row('t/b',up['t']/(Eb*f),'t','b')
print("B rounding: law m~l^2 with free integer l; worst-case error")
for n,r in [('c/u mixed',1270/2.16),('t/u mixed',172760/2.16),('tau/e',1776.86/.510999),('mu/e',105.658/.510999)]:
    l=round(r**.5); print(f" {n}: sqrt={r**.5:.2f} l={l} err={l*l/r-1:+.2%} guaranteed<{1/r**.5:.1%}")
print("B2 formula reach: ints from {6,3,1,2} with + - * , by number of leaves")
lv={1:{6,3,1,2}}
for k in range(2,7):
    s=set()
    for i in range(1,k//2+1):
        for a in lv[i]:
            for b in lv[k-i]:
                s|={a+b,a*b,abs(a-b)}
    lv[k]={x for x in s if x<=4000}
    cum=set().union(*lv.values()); print(f"  leaves<={k}: fraction of 1..300 reachable {len([x for x in cum if 1<=x<=300])/300:.0%}; 283:{283 in cum} 59:{59 in cum} 210:{210 in cum}")
print("C CKM vs exact D_n charge (neutral W)")
def rep(l,n):
    r=l%n; return 'A' if r==0 else ('B' if n%2==0 and r==n//2 else f'E{min(r,n-r)}')
V={'ud':.9737,'us':.2243,'ub':.0038,'cd':.221,'cs':.975,'cb':.041,'td':.0086,'ts':.041,'tb':1.01}
L=dict(d=1,s=4,b=30,u=1,c=24,t=283)
for n in (5,8,9,12): print(' n',n,'forbidden:',[f"V_{k}={v}" for k,v in V.items() if rep(L[k[0]],n)!=rep(L[k[1]],n)])
print("E wave condensation: seeds")
from bpr.condensate_mechanism import evolve_condensate,_seed
for p in (151,):
    r=[(evolve_condensate(_seed(p,.04,s),.5,6000)) for s in range(16)]
    print(' final n0',np.round([x[-1] for x in r],3)); print(' late mean',np.round([x[3000:].mean() for x in r],3),'avg',np.mean([x[3000:].mean() for x in r]).round(3), 'equal share of 13 seeded modes',round(1/13,3))

print("F search for new flavour relations against a null")
names=['e','mu','tau','u','d','s','c','b','t','Vus','Vcb','Vub']
val=np.array([.4831,101.77,1728.6,1.23,2.67,53.16,620,2839,168260,.2243,.0411,.00382])
rel=np.array([.002,.002,.002,.21/1.23,.19/2.67,4.61/53.16,17/620,26/2839,750/168260,.0008/.2243,.0012/.0411,.0002/.00382])
mass=np.array([1]*9+[0]*3)
ex=[-1,-.5,0,.5,1]
R=[]
for k in (2,3,4):
  for idx in itertools.combinations(range(12),k):
    for e in itertools.product([-1,-.5,.5,1],repeat=k):
      if e[0]<0: continue
      if abs(sum(e[i]*mass[idx[i]] for i in range(k)))>1e-9: continue
      v=np.zeros(12); v[list(idx)]=e; R.append(v)
R=np.array(R); con=np.log([1,2,3,1/2,1/3,2/3,3/2])
S=np.sqrt((R**2)@(rel**2)); keep=S<.03; R=R[keep]; S=S[keep]
print('relations tested',len(R)*len(con),'(precision better than 3%)')
def count(x):
    d=(R@x)[:,None]-con[None]; z=np.abs(d)/S[:,None]; return (z<1).sum(),(z<.1).sum(),z
a=count(np.log(val)); rng=np.random.default_rng(0)
nul=np.array([count(np.log(val)+rng.uniform(-.7,.7,12))[:2] for _ in range(400)])
print('hits <1s',a[0],'null',nul[:,0].mean().round(1),'+-',nul[:,0].std().round(1),'p=',(nul[:,0]>=a[0]).mean())
print('hits <.1s',a[1],'null',nul[:,1].mean().round(1),'+-',nul[:,1].std().round(1),'p=',(nul[:,1]>=a[1]).mean())
print('GST sqrt(d/s)=',(2.67/53.16)**.5,'+-',.5*np.hypot(.19/2.67,4.61/53.16)*(2.67/53.16)**.5,'Vus .2243')
m=np.array([.51099895,105.6583755,1776.93]); print('Koide',m.sum()/np.sqrt(m).sum()**2)
