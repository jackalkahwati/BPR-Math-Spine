"""chi2 against the leptonic CP phase (upper bounds: local search)."""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,time,pickle,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from so10_fit import *; import json
load=lambda:[(d['chi2'],np.array(d['x'])) for d in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'so10_best.json')))]
 from multiprocessing import Pool
T=targets(); A=load()[:24]
def pr(x):
    q=predictions(x,T); return q
def work(d0):
    g=np.random.default_rng(int(d0)); t=time.time()
    def f(x):
        q=pr(x)['delta']; return np.append(resid(x,T),((q-d0+180)%360-180)/4)
    # continuation from the best fit toward d0
    X=[]
    for c,x in A[:3]:
        dd=pr(x)['delta']; step=(d0-dd+180)%360-180
        for s in np.linspace(0,1,9)[1:]:
            tgt=dd+s*step
            x=least_squares(lambda y:np.append(resid(y,T),((pr(y)['delta']-tgt+180)%360-180)/4),x,x_scale='jac',max_nfev=25).x
        r=least_squares(f,x,x_scale='jac',max_nfev=40); X.append((2*r.cost,r.x))
    while time.time()-t<26:
        i=g.integers(len(X)); c,x=X[i]; y=x+g.normal(0,10**g.uniform(-2.5,-.4),18)*(g.random(18)<g.uniform(.1,1))
        r=least_squares(f,y,x_scale='jac',max_nfev=30)
        if 2*r.cost<c: X[i]=(2*r.cost,r.x)
    c,x=min(X,key=lambda z:z[0]); q=pr(x); return d0,c,q
if __name__=='__main__':
    with Pool(4) as p:
        for d0,c,q in p.imap(work,[0,30,90,180,240,270,300,330],chunksize=1):
            print(f"delta~{d0}: chi2 {c:.1f}  got {q['delta']:.0f}  s23^2 {q['s23sq']:.3f} m1 {q['m'][0]:.1f} meV  MR3 {q['MR'][2]:.1e}")
