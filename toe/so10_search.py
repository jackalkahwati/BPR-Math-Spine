"""Population search. Usage: so10_search.py SECONDS (two walks continue from so10_best.json, two start fresh; use 45+ seconds)."""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,time,pickle,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from so10_fit import *; import json
load=lambda:[(d['chi2'],np.array(d['x'])) for d in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'so10_best.json')))]
from multiprocessing import Pool
LIM=float(sys.argv[1]) if len(sys.argv)>1 else 55.; T0=time.time(); np.set_printoptions(precision=3,suppress=True)
def walk(X,T,g,lim):
    X=list(X); t=time.time(); log=[]
    while time.time()-t<lim:
        i=g.integers(len(X)); c,x=X[i]; u=g.random()
        if u<.45:                                   # differential evolution step
            a,b=[X[k][1] for k in g.integers(len(X),size=2)]; y=x+g.uniform(.3,1)*(a-b)+g.normal(0,1e-3,18)
        elif u<.9: y=x+g.normal(0,10**g.uniform(-2.5,-.2),18)*(g.random(18)<g.uniform(.1,1))
        else: y=x.copy(); y[g.choice([6,7,8,12,13,14])]+=g.uniform(-3.1,3.1)
        T2=dict(T); T2['snu']=T['snu']*np.array([1,g.choice([.2,.5,1]),1,1])
        r=least_squares(resid,y,args=(T2,),x_scale='jac',max_nfev=40)
        if 2*r.cost>40*c+400: continue
        r=least_squares(resid,r.x,args=(T,),x_scale='jac',max_nfev=80); d=2*r.cost
        if d<c and (d<c-1e-4): X[i]=(d,r.x)
        b=min(z[0] for z in X); 
        if not log or b<log[-1][1]-.3: log.append((round(time.time()-t),round(b,2)))
        if b<.3: break
    return sorted(X,key=lambda z:z[0]),log
def work(k):
    T=targets(); g=np.random.default_rng(100+k)
    if k<2: X=load()[k::2][:16]
    else: X=sorted([one((10000*k+i,T)) for i in range(120)],key=lambda z:z[0])[:16]
    return walk(X,T,g,LIM-(time.time()-T0))
if __name__=='__main__':
    with Pool(4) as p: O=p.map(work,range(4),chunksize=1)
    T=targets()
    for k,(X,l) in enumerate(O):
        print(k,'fresh' if k>1 else 'cont',l[::max(1,len(l)//8)],l[-1:]); 
        for c,x in X[:2]:
            q=predictions(x,T); print('  ',round(c,2),'delta',round(q['delta']),'s23^2',round(q['s23sq'],3),'m',np.round(q['m'],2),'MR',['%.1e'%v for v in q['MR']],'s',np.round(x[16:],2))
    A=sorted(sum([o[0] for o in O],[]),key=lambda z:z[0]); print('pulls',resid(A[0][1],T))
