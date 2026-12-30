# Rebuilding the original premise

**Premise:** a phase field on a surface has resonances and affects the space around it.

1. **As written it does nothing.** In Eq (3), P^ab_mn g^mn = h^ab (n.n) = h^ab, so
   S_int only rescales the kinetic term of Eq (2). It leaves no non-gravitational
   link to the bulk. The field energy on fixed flat plates does not depend on their
   separation, so the predicted Casimir deviation is zero. Eq (7) was added
   separately and does not follow from Eqs (1)-(6).
2. **Minimal repair.** Couple the phase to light gauge-invariantly:
   grad phi -> grad phi - qA/hbar. One parameter remains, a length `lam` set by the
   surface's phase stiffness (lam = lambda_L^2/t for a thin superconducting film).
3. **Derived results** (`bpr/boundary_phase_sheet.py`, two identical sheets, T = 0):
   - Casimir: dF/F = -(16/3)(lam/d) at large d, so delta = 1, not 1.37 or 2.
   - Resonance: v = c sqrt(d/(d + 2 lam)) for the out-of-phase mode.
   - Both follow from the same lam, so measuring one predicts the other.

**Limits.** This is the known plasma-sheet/thin-superconductor model, not new
physics. It holds for real films only below the gap frequency; Casimir forces at
micron distances are dominated by higher frequencies, where the film acts as an
ordinary metal, so the Casimir formula must not be applied to films unmodified.
It requires a real charged phase on a material surface. Nothing here supports a
phase field on the boundary of the universe, the prime p, z = 6, or particle masses.

## Device test: three gaps, no free parameter

Equal films (effective length Lam = lam_L coth(t/lam_L)) separated by gap d give
f = c / (2L sqrt(eps (1 + 2 Lam/d))). With y(T) = [f(cold)/f(T)]^2 - 1,

    y_d(T) = 2 [Lam(T) - Lam0] / (d + 2 Lam0).

Gap permittivity and strip length cancel, and no model of Lam(T) is needed. Two
gaps fix Lam0; the shift of a third is then predicted at every temperature.

Simulation (`scripts/boundary_phase_device.py`; 50 nm film, lam_L = 300 nm,
Tc = 14 K, gaps 100/400/1000 nm, 1e-4 frequency error, 12 K): predicted to 0.13%
for 1% gap error and 0.39% for 3%, so a 0.4-1.2% anomaly at one gap would show at
3 sigma. Film values are illustrative, not measured.

**Not modelled:** film differences between devices, fringing fields, loss,
temperature-dependent permittivity. An anomaly varying smoothly with gap could be
partly absorbed into Lam0; a fourth gap would guard against that. Agreement would
confirm standard superconductor theory. **No published-data comparison was made**:
candidate sources (Mason & Gould 1969; Langley et al. 1991) were unreachable.
