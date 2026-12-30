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
