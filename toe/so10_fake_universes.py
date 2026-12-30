"""Equal-effort fits to real and invented data."""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,time,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from so10_search import *
def job(a):
    k,fake=a; T=targets(); g=np.random.default_rng(500+k)
    if fake:
        for q in 'ude': T[q]=T[q]*np.exp(np.r_[g.uniform(-1.2,1.2,2),g.uniform(-.7,.7)])
        ck=mix(*(np.array(CKM[:3])*np.exp(g.uniform(-1.2,1.2,3))).clip(0,.7),g.uniform(-3,3)); T['ck']=np.array(angles(ck))
        T['nu']=np.r_[g.uniform(.1,.9,2),g.uniform(.005,.1),.0298*np.exp(g.uniform(-1.2,1.2))]
        T['snu']=np.r_[.009,.05,.032*T['nu'][2],.027*T['nu'][3]]
    t=time.time(); X=sorted([one((77000+300*k+i,T)) for i in range(60)],key=lambda z:z[0])[:12]
    X,l=walk(X,T,g,34-(time.time()-t)); return fake,round(X[0][0],1)
if __name__=='__main__':
    with Pool(4) as p: r=p.map(job,[(i,i%3!=0) for i in range(12)],chunksize=1)
    print('real',sorted(c for f,c in r if not f)); print('fake',sorted(c for f,c in r if f))
