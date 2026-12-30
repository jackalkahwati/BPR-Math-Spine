"""Original BPR premise with a gauge-invariant coupling.

A compact phase phi on a surface, stiffness 1/lam, minimally coupled to light:
    L_sheet = -(1/(2 mu0 lam)) (A_t - (hbar/q) grad phi)^2 + (time part)
Integrating phi out gives a sheet with sigma(i xi) = 1/(mu0 lam xi). `lam` (a
length) is the only parameter and is independently measurable. This is the
known plasma-sheet / thin-superconductor model, not new physics; it is valid
below the pair-breaking gap and for films much thinner than the separation.
"""
import numpy as np
from scipy.constants import c, hbar, pi


def _nodes(n, a, b):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def casimir_ratio(s: float, n: int = 400) -> float:
    """Zero-temperature P/P_ideal for two identical sheets, s = lam/d (Lifshitz)."""
    x, wx = _nodes(n, 1e-9, 30.0)
    t, wt = _nodes(n, 0.0, 1.0)
    X, T = np.meshgrid(x, t, indexing="ij")
    te = 1 + 2 * X * s                 # 1/|r_TE|
    tm = 1 + 2 * X * T**2 * s          # 1/r_TM
    f = X**3 * (1 / (te**2 * np.exp(2 * X) - 1) + 1 / (tm**2 * np.exp(2 * X) - 1))
    return float(wx @ f @ wt / (pi**4 / 120))


def casimir_pressure(d: float, lam: float) -> float:
    return -pi**2 * hbar * c / (240 * d**4) * casimir_ratio(lam / d)


def resonance_speed(d: float, lam: float) -> float:
    """Long-wave speed of the out-of-phase boundary mode of two facing sheets."""
    return c * np.sqrt(d / (d + 2 * lam))


def exact_mode_speed(d: float, lam: float, q: float) -> float:
    """Solve kappa(1-exp(-kappa d)) = 2 lam w^2/c^2, kappa^2 = q^2-w^2/c^2."""
    from scipy.optimize import brentq
    g = lambda k: (lambda kap: kap * -np.expm1(-kap * d) - 2 * lam * k**2)(np.sqrt(q*q - k*k))
    return c * brentq(g, 0.0, q * (1 - 1e-14)) / q


# --- device: two equal films, thickness t, dielectric gap d, half-wave length L ---

def film_length(lam_L, t):
    """Effective length per film, any thickness; -> lam_L^2/t when t << lam_L."""
    return lam_L / np.tanh(t / lam_L)


def two_fluid(lam0, T, Tc):
    return lam0 / np.sqrt(1 - (np.asarray(T) / Tc) ** 4)


def device_frequency(d, t, lam_L, eps_r, L):
    return c / np.sqrt(eps_r * (1 + 2 * film_length(lam_L, t) / d)) / (2 * L)


def shift(f_cold, f_warm):
    """y-1 = (f_cold/f_warm)^2 - 1 = 2[Lam(T)-Lam0]/(d+2 Lam0).
    Independent of eps_r and L if both are temperature independent."""
    return (np.asarray(f_cold) / np.asarray(f_warm)) ** 2 - 1


def predict_third(d1, d2, d3, y1, y2):
    """From shifts at gaps d1,d2 predict the shift at d3 with no free parameter.
    Also returns Lam0. Works at each temperature without a lam(T) model."""
    r = y1 / y2                                   # (d2+2Lam0)/(d1+2Lam0)
    lam0 = (d2 - r * d1) / (2 * (r - 1))
    return y1 * (d1 + 2 * lam0) / (d3 + 2 * lam0), lam0
