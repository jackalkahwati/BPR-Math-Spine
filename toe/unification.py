"""Clue 1: do the Standard Model's charges and couplings come from one group?

(a) Anomaly cancellation fixes the hypercharges of one matter family.
(b) One-loop running. SM alone: three lines, do they meet? SO(10) broken in two
steps: unknowns (M_I, M_U, alpha_U) = three measured couplings, so nothing is left
to tune once the breaking chain and minimal Higgs content are chosen.
Known physics (Georgi 1974; Fritzsch-Minkowski 1975; Bertolini et al. 2009), one
loop, no threshold corrections: scales good to roughly a power of ten.
"""
import numpy as np
import sympy as sp

MZ = 91.19
AINV = np.array([59.01, 29.59, 8.47])           # alpha_1 (GUT norm), alpha_2, alpha_3 at MZ
B_SM = np.array([41 / 10, -19 / 6, -7.0])


def hypercharges():
    """Gauge and gravitational anomaly conditions for Q,u^c,d^c,L,e^c; scale set by Y_Q = 1/6."""
    Q, u, d, L, e = sp.symbols("Q u d L e")
    eqs = [2*Q + u + d, 3*Q + L, 6*Q + 3*u + 3*d + 2*L + e,
           6*Q**3 + 3*u**3 + 3*d**3 + 2*L**3 + e**3]
    s = sp.solve([x.subs(Q, sp.Rational(1, 6)) for x in eqs], [u, d, L, e], dict=True)
    return s


# (b_3or4, b_2L, b_2R, b_BL); SU(4): b_BL = b_4. Minimal Higgs: 10 + 126.
CHAINS = {
    "SU4 x SU2L x SU2R": (-23/3, -3, 11/3, -23/3),
    "SU4 x SU2L x SU2R x D": (-14/3, 11/3, 11/3, -14/3),
    "SU3 x SU2L x SU2R x U1": (-7, -3, -7/3, 11/2),
    "SU3 x SU2L x SU2R x U1 x D": (-7, -7/3, -7/3, 7),
}


def solve_chain(b, ainv=AINV):
    b3, bL, bR, bX = b
    bh = np.array([.6 * bR + .4 * bX, bL, b3])
    # ainv - b_SM x/2pi - bh y/2pi = a_U
    A = np.column_stack([B_SM / (2*np.pi), bh / (2*np.pi), np.ones(3)])
    x, y, aU = np.linalg.solve(A, ainv)
    MI = MZ * np.exp(x)
    return MI, MI * np.exp(y), aU


def proton_years(MU, aU):
    """Order of magnitude only: M^4/(alpha^2 m_p^5)."""
    return aU**2 * MU**4 / 0.938**5 * 6.58e-25 / 3.156e7


if __name__ == "__main__":
    print("(a) charges allowed:", hypercharges())
    print("(b) SM alone, pairwise crossing scales (GeV):")
    for i, j in ((0, 1), (0, 2), (1, 2)):
        x = 2*np.pi*(AINV[i]-AINV[j])/(B_SM[i]-B_SM[j]); print(f"   a{i+1}=a{j+1}: {MZ*np.exp(x):.1e}")
    print("(c) SO(10) chains")
    for k, b in CHAINS.items():
        MI, MU, a = solve_chain(b)
        print(f"   {k:28s} M_I={MI:.1e}  M_U={MU:.1e}  1/alpha_U={a:.1f}  proton~{proton_years(MU,a):.0e} yr  nu mass if M_R=M_I, top-like Yukawa: {100**2/MI*1e9:.1e} eV")
