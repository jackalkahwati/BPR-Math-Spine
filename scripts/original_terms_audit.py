"""Numbers behind doc/derivations/original_terms_audit_2026-12-30.md."""
import numpy as np
from scipy.constants import hbar, c, e, m_e, alpha, physical_constants as pc

lam_C = pc["Compton wavelength"][0]
Ecrit = m_e**2 * c**3 / (e * hbar)
grad = 1e8                                     # rad/m, value assumed in Ch. 5
force = hbar * c / lam_C * grad                # J/m, NOT V/m
base = lambda E: 2 * alpha**2 / 45 * (E / Ecrit) ** 2
print("PHONON CLAIM (Ch. 5-6)")
print(f" (hbar c/lam)|grad phi| = {force:.2e} J/m; divide by e -> {force/e:.2e} V/m (doc used 1e-6 V/m)")
print(f" base: doc-style {base(1e-6):.1e}   units fixed {base(force/e):.1e}")
print(f" with the doc's 1e50 x 1e-4: doc-style {base(1e-6)*1e46:.1e}   units fixed {base(force/e)*1e46:.1e}")


def rotor_gap(p, ratio):
    """Axioms 1-2 for one bond: H = pi^2/2 + ratio(1-cos theta), theta=2 pi q/p, q in Z_p."""
    q = np.arange(p); n = q - (p // 2)
    F = np.exp(2j * np.pi * np.outer(q, n) / p) / np.sqrt(p)
    H = F @ np.diag(n**2 / 2.0) @ F.conj().T + np.diag(ratio * (1 - np.cos(2 * np.pi * q / p)))
    w = np.linalg.eigvalsh(H)
    return w[1] - w[0]


print("PRIME IN THE AXIOMS: gap error vs p (EJ/m^-1 = 50)")
ref = rotor_gap(401, 50.)
for p in (7, 8, 9, 11, 12, 13, 16, 17, 23, 24, 29, 41):
    print(f"  p={p:3d}: {rotor_gap(p, 50.)/ref-1:+.1e}")
print("LATTICE DISPERSION, half-wave mode on N sites: df/f = -(pi/N)^2/24")
for N in (100, 1000, 104761):
    print(f"  N={N}: {2*N/np.pi*np.sin(np.pi/(2*N))-1:+.1e}")
print("SCALING RULE: kinetic term in d boundary dims needs Delta=(d-2)/2, delta=2Delta=d-2 ->", 3 - 2)
