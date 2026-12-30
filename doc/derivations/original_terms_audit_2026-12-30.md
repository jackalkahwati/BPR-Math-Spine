# Do BPR's original terms predict a new resonator effect?

Definitions are from the first commit (772dba2). Numbers:
`python3 scripts/original_terms_audit.py`. A term counts only if it gives a
non-standard shift whose size is fixed by BPR.

| Term | Effect on the resonator | Verdict |
|---|---|---|
| Axioms 1-2, lattice phases | Is the quantum-rotor / Josephson-array Hamiltonian | Standard |
| - lattice spacing a | df/f = -(q a)^2/24 | Size free: a unspecified. 4e-11 if the 1 cm strip has p sites (an assumption) |
| - modulus p | Exponentially small; <1e-12 by p = 41 (EJ/EC-type ratio 50), smooth through primes and composites | Unobservable |
| Eq 2 kinetic | Sheet stiffness | Standard; measured |
| Eq 2 potential V(phi) | On one film's phase it breaks charge conservation; on the phase difference it is Josephson coupling | Forbidden or standard |
| Eq 3 / Axiom 3, lambda | Rescales the stiffness; through gravity 1e-94 | None |
| Eq 4 information | As coded: variances plus histogram entropy of phi | Not gauge invariant; xi set by hand |
| Eq 5 biological | Linear source: quadratic modes do not move; chi_b = 0 here | None |
| Postulate 0, C6 rule | Forbids m = 1..5 modes | False as a universal rule: m = 1 modes are routine. True only for six-fold devices, as in ordinary physics |
| Postulate 0, scaling | See below | delta = 1, standard |
| Postulate 0c, phasons | Only in quasicrystalline material | Standard there |
| E8 sketch | No dynamics given for the extra fields | No prediction |

## Scaling exponent
Postulate 0 requires S_bndy to be scale invariant. The kinetic term in d boundary
dimensions then forces Delta = (d-2)/2, so delta = 2 Delta = d - 2 = 1 for the
2+1-dimensional boundary. This agrees with the sheet calculation and rules out
1.37 and 2 under BPR's own postulate. It is dimensional analysis, so standard
theory gives it too.

## The 1e-8 phonon-MEMS prediction does not stand
1. **Units.** (hbar c/lam)|grad phi| is 1.3e-6 J/m, a force. It was used as
   1e-6 V/m. Dividing by e gives 8e12 V/m, which moves the base from 1e-54 to
   9e-17. The document's own multipliers then give 1e30, not 1e-8.
2. **Multipliers.** (E_crit/E_mode)^2 swaps in a different material response, not
   a gain on the QED one. N^2 applies to radiated intensity, not a fractional
   frequency shift. Q narrows the line; it does not enlarge df/f.
3. **Derating.** The final 1e-4 was chosen, not derived.

No replacement value is offered: the framework defines no phase-phonon coupling.

## Result
No original term supplies a non-standard resonator deviation of fixed size. The
resonator is an ordinary superconductivity project. The audit covers the terms
listed, not every later module.
