"""Boundary phase -> vacuum energy -> gravity: what is derivable.

See doc/derivations/phase_gravity_bridge_2026-12-30.md. Energies in units hbar c / L.
"""
import numpy as np


def ring_energy_continuum(x):
    """Zeta-regularised energy of a massless complex scalar, twist 2 pi x."""
    x = np.asarray(x) % 1.0
    return -2 * np.pi * (x * x - x + 1 / 6)


def ring_energy_lattice(N, x):
    """Exact mode sum for N sites, w = (2/a)|sin(ka/2)|, a = L/N."""
    n = np.arange(N)
    return N * np.sum(2 * np.abs(np.sin(np.pi * (n + x % 1.0) / N)))


def lattice_shift(N, x):
    """Closed form of E(x)-E(0). Smooth in N: primality of N cannot appear."""
    x = x % 1.0
    h = np.pi / (2 * N)
    # cos(h(1-2x)) - cos(h), written to avoid cancellation
    return 2 * N * 2 * np.sin(h * (1 - x)) * np.sin(h * x) / np.sin(h)


def robin_hessian(n, kappa, lam=0.0, phi=None):
    """Fluctuation operator on [0,1] with boundary term kappa/2 (phi-theta)^2 and
    V = lam phi^4/4. theta enters only through the background phi (if lam != 0)."""
    h = 1.0 / (n - 1)
    H = (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h
    H[0, 0] = H[-1, -1] = 1 / h + kappa
    if lam:
        w = np.full(n, h); w[[0, -1]] /= 2
        H += np.diag(3 * lam * phi**2 * w)
    return H


def robin_background(n, kappa, theta, lam=0.0):
    """Static solution by Newton iteration."""
    phi = np.full(n, float(theta)); h = 1.0 / (n - 1)
    w = np.full(n, h); w[[0, -1]] /= 2
    K = robin_hessian(n, kappa); b = np.zeros(n); b[[0, -1]] = kappa * theta
    for _ in range(60):
        d = np.linalg.solve(K + np.diag(3 * lam * phi**2 * w), K @ phi + lam * phi**3 * w - b)
        phi -= d
        if np.abs(d).max() < 1e-13:
            break
    return phi
