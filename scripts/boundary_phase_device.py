"""Three-gap test of the boundary-phase resonance (simulated; assumed film values)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from bpr.boundary_phase_sheet import *
lam, Tc, eps, L = 300e-9, 14., 3.9, .01      # NbN-like illustration, silica-like gap
rng = np.random.default_rng(0)
for t in (50e-9, 200e-9):
    print(f"film {t*1e9:.0f} nm, Lam0={film_length(lam,t)*1e9:.0f} nm")
    for T in (2, 6, 10, 12, 13):
        print("  T=%2d K " % T, "  ".join(f"gap {d*1e9:.0f}nm: {device_frequency(d,t,two_fluid(lam,T,Tc),eps,L)/1e9:.3f} GHz" for d in (1e-7,4e-7,1e-6)))
def run(t, gaps, sd, sf=1e-4, T=12., extra=0., n=20000):
    d = np.array(gaps); l0, l1 = film_length(lam, t), film_length(two_fluid(lam, T, Tc), t)
    y = 2*(l1-l0)/(d+2*l0); y[2] *= 1+extra
    y = y + rng.normal(0, 2*sf*2**.5, (n,3)); dm = d*(1+rng.normal(0, sd, (n,3)))
    p, l = predict_third(dm[:,0], dm[:,1], dm[:,2], y[:,0], y[:,1])
    return y[:,2]/p-1, l/l0
print("Middle-gap prediction error (1 sd) and Lam0 error, 12 K, 1e-4 frequency error")
for t in (50e-9, 200e-9):
    for gaps in ((1e-7,1e-6,4e-7),(1e-7,3e-6,8e-7)):
        for sd in (.01,.03):
            e,l = run(t,gaps,sd); s=np.percentile(np.abs(e),68); q=np.percentile(np.abs(l-1),68)
            print(f"  t={t*1e9:.0f}nm gaps={[round(g*1e9) for g in gaps]} gap err {sd:.0%}: {s:.2%}, Lam0 {q:.1%}; smallest 3-sigma anomaly {3*s:.1%}")
