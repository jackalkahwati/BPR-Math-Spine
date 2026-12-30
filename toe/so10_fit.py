"""Clue 2: can minimal SO(10) (Higgs 10 + 126bar) fit all fermion data at once?

At the unification scale (all Yukawas symmetric):
    Yd = H+F   Ye = H-3F   Yu = r(H+sF)   Ynu = r(H-3sF)   MR = cR F
so  Yu = r[(3+s)Yd + (1-s)Ye]/4,  Ynu = r[3(1-s)Yd + (1+3s)Ye]/4,  F = (Yd-Ye)/4.
Babu & Mohapatra 1993; full fits: Joshipura & Patel 2011, Dueck & Rodejohann 2013.
Simplified: one-loop SM running, no heavy-neutrino or intermediate thresholds,
type-I seesaw, normal ordering. 18 parameters, 17 data; delta_CP and m1 not fitted.
"""
import numpy as np
from scipy.optimize import least_squares

MZ, MU, V = 91.19, 1e16, 174.1
# MSbar at MZ, GeV: Huang & Zhou 2021 (search extract); leptons approximate
MASS = dict(u=(1.23e-3, .21e-3), c=(.620, .017), t=(168.26, .75), d=(2.67e-3, .19e-3), s=(.0532, .0046),
            b=(2.839, .026), e=(.4831e-3, 0), mu=(.1018, 0), tau=(1.7286, 0))
CKM = (.2250, .0418, .00373, 1.144)             # s12, s23, s13, delta
NU = dict(s12=(.309, .009), s23=(.50, .05), s13=(.0220, .0007), rat=(.0298, .0008))
ATM = np.sqrt(2.51e-3) * 1e-9                   # GeV


def mix(s12, s23, s13, d):
    c12, c23, c13 = np.sqrt(1 - np.array([s12, s23, s13])**2); p = np.exp(1j*d)
    return np.array([[c12*c13, s12*c13, s13/p],
                     [-s12*c23-c12*s23*s13*p, c12*c23-s12*s23*s13*p, s23*c13],
                     [s12*s23-c12*c23*s13*p, -c12*s23-s12*c23*s13*p, c23*c13]])


def angles(U):
    a = np.abs(U)
    s13 = a[0, 2]; s12 = a[0, 1]/np.hypot(a[0, 0], a[0, 1]); s23 = a[1, 2]/np.hypot(a[1, 2], a[2, 2])
    J = np.imag(U[0, 0]*U[1, 1]*np.conj(U[0, 1]*U[1, 0]))
    return s12, s23, s13, J


def left(Y):
    w, U = np.linalg.eigh((Y @ Y.conj().T).conj()); return np.sqrt(np.abs(w)), U


def run_up(n=4000):
    """One-loop SM Yukawa running MZ -> MU. Yu = V^T diag, Yd, Ye diagonal."""
    m = {k: v[0]/V for k, v in MASS.items()}
    Vk = mix(*CKM)
    Yu = np.diag([m['u'], m['c'], m['t']]).astype(complex) @ Vk     # acts on Q in the d basis
    Yd = np.diag([m['d'], m['s'], m['b']]).astype(complex); Ye = np.array([m['e'], m['mu'], m['tau']])
    ai = np.array([59.01, 29.59, 8.47]); b = np.array([4.1, -19/6, -7]); h = np.log(MU/MZ)/n
    def f(Yu, Yd, Ye, t):
        g2 = 4*np.pi/(ai - b*t/(2*np.pi)); Hu, Hd = Yu.conj().T@Yu, Yd.conj().T@Yd
        T = np.trace(3*Hu+3*Hd).real + (Ye**2).sum(); k = 1/(16*np.pi**2); I = np.eye(3)
        return (k*Yu@(1.5*(Hu-Hd)+(T-17/20*g2[0]-9/4*g2[1]-8*g2[2])*I),
                k*Yd@(1.5*(Hd-Hu)+(T-1/4*g2[0]-9/4*g2[1]-8*g2[2])*I),
                k*Ye*(1.5*Ye**2+T-9/4*g2[0]-9/4*g2[1]))
    y = (Yu, Yd, Ye); t = 0
    for _ in range(n):                                              # midpoint rule
        k1 = f(*y, t); k2 = f(*[a+h/2*b_ for a, b_ in zip(y, k1)], t+h/2)
        y = tuple(a+h*b_ for a, b_ in zip(y, k2)); t += h
    wu, Uu = np.linalg.eigh(y[0].conj().T@y[0]); wd, Ud = np.linalg.eigh(y[1].conj().T@y[1])
    return np.sqrt(wu), np.sqrt(wd), y[2], angles(Uu.conj().T@Ud)


def targets():
    u, d, e, ck = run_up()
    rel = lambda ks: np.array([max(MASS[k][1]/MASS[k][0], .03) for k in ks])
    return dict(u=u, d=d, e=e, ck=np.array(ck), su=rel('uct'), sd=rel('dsb'), se=np.full(3, .02),
                sck=np.array([.01, .03, .05, .07]), nu=np.array([NU[k][0] for k in ('s12', 's23', 's13', 'rat')]),
                snu=np.array([NU[k][1] for k in ('s12', 's23', 's13', 'rat')]))


def model(x, T):
    d = T['d']*np.exp(T['sd']*x[0:3]); e = T['e']*np.exp(T['se']*x[3:6])
    U = np.diag(np.exp(1j*x[6:9])) @ mix(np.sin(x[9]), np.sin(x[10]), np.sin(x[11]), x[12]) @ np.diag(np.exp(1j*np.array([x[13], x[14], 0])))
    Yd = np.diag(d).astype(complex); Ye = U.T @ np.diag(e) @ U
    r = np.exp(x[15]); s = x[16]+1j*x[17]
    Yu = r*((3+s)*Yd+(1-s)*Ye)/4; Yn = r*(3*(1-s)*Yd+(1+3*s)*Ye)/4; F = (Yd-Ye)/4
    mn = Yn @ np.linalg.solve(F, Yn)
    yu, Uu = left(Yu); _, Ud = left(Yd); _, Ue = left(Ye); nu, Un = left(mn)
    return dict(yu=yu, ck=angles(Uu.conj().T@Ud), pm=Ue.conj().T@Un, nu=nu, F=F, x=x)


def resid(x, T):
    try:
        m = model(x, T)
    except np.linalg.LinAlgError:
        return np.full(17, 1e3)
    a = angles(m['pm']); n = m['nu']
    p = np.array([a[0]**2, a[1]**2, a[2]**2, (n[1]**2-n[0]**2)/(n[2]**2-n[0]**2+1e-300)])
    return np.nan_to_num(np.concatenate([x[:6], np.log(m['yu']/T['u'])/T['su'], (np.array(m['ck'])/T['ck']-1)/T['sck'], (p-T['nu'])/T['snu']]), nan=1e3, posinf=1e3, neginf=-1e3)


def predictions(x, T):
    m = model(x, T); U = m['pm']; s12, s23, s13, J = angles(U); n = m['nu']
    c12, c23, c13 = np.sqrt(1-np.array([s12, s23, s13])**2)
    sd = J/(s12*c12*s23*c23*s13*c13**2); cd = (s12**2*s23**2+c12**2*c23**2*s13**2-abs(U[2, 0])**2)/(2*s12*c12*s23*c23*s13)
    k = ATM/np.sqrt(n[2]**2-n[0]**2)            # light mass per unit of n
    cR = V**2/k                                 # m = V^2 Yn (cR F)^-1 Yn
    return dict(delta=np.degrees(np.arctan2(sd, cd)) % 360, m=n*k*1e12, MR=cR*np.linalg.svd(m['F'], compute_uv=False)[::-1], s23sq=s23**2)


def one(a):
    seed, T = a; g = np.random.default_rng(seed)
    x = np.concatenate([g.normal(0, .5, 6), g.uniform(-np.pi, np.pi, 3), g.uniform(0, np.pi/2, 3)*g.choice([.1, 1], 3), g.uniform(-np.pi, np.pi, 3), [np.log(T['u'][2]/T['d'][2])+g.normal(0, .3)], g.normal(0, .5, 2)])
    r = least_squares(resid, x, args=(T,), method='trf', loss='linear', x_scale='jac', max_nfev=150)
    return 2*r.cost, r.x


def polish(a):
    """Basin hopping from a start point."""
    seed, x, T, hops = a; g = np.random.default_rng(seed)
    best = least_squares(resid, x, args=(T,), x_scale='jac', max_nfev=400)
    c, x = 2*best.cost, best.x
    for i in range(hops):
        w = 10**g.uniform(-2.5, -.3)
        r = least_squares(resid, x+g.normal(0, w, 18)*np.r_[np.ones(6), np.ones(12)], args=(T,), x_scale='jac', max_nfev=120)
        if 2*r.cost < c: c, x = 2*r.cost, r.x
        if c < .5: break
    return c, x


def search(T, pool, starts=600, keep=48, hops=60, seed=0):
    R = sorted(pool.map(one, [(seed+i, T) for i in range(starts)], chunksize=8), key=lambda z: z[0])[:keep]
    return sorted(pool.map(polish, [(seed+i, x, T, hops) for i, (c, x) in enumerate(R)], chunksize=1), key=lambda z: z[0])
