# Whole-project review: is there a new theory here?

2026-12-30. Reproduce with `python3 scripts/whole_project_review.py`.
Complements the [September audit](toe_audit_2026-09-12.md) and the
[foundation decision](foundation_decision_2026-09-13.md); regrades neither.

**Answer: no.** No new law or distinguishing prediction was found. The flavor
sector, previously described as the live positive program, fails when masses are
compared at one renormalization scale.

## 1. Quark mass ratios fail at a common scale

The formulas were matched to m_u, m_d, m_s at 2 GeV, m_c(m_c), m_b(m_b) and the
top pole mass. Ratios across those conventions are not physical ratios. At M_Z:

| Ratio | BPR | Data | Difference |
|---|---|---|---|
| m_t/m_c | 139.0 | 271 +- 8 | -49% (17.6 sigma) |
| m_t/m_b | 41.5 | 59.3 +- 0.6 | -30% (29.5 sigma) |
| m_t/m_u | 80089 | 136797 +- 23364 | -41% (2.4 sigma) |
| m_b/m_s | 44.7 | 53.4 +- 4.7 | -16% (1.9 sigma) |
| m_c/m_u | 576 | 504 +- 87 | +14% (0.8 sigma) |
| m_s/m_d | 19.84 | 19.9 +- 2.2 | 0% |

A rescue would need a derived reason why each formula applies at a different
scale. None exists in the repository.

## 2. Why the original matches looked good

- With m proportional to l^2 and l free, rounding alone guarantees small errors:
  under 0.4% for t/u and 1.7% for tau/e. The achieved 0.1% values are typical.
- Integers built from {6, 3, 1, 2} with +, -, x reach 82% of 1..300 using five
  symbols and 100% using six. A formula for 283 was therefore always available.
- p was selected from the 1/alpha formula (exact solution 104,749, rounded to the
  nearest prime that is 1 mod 4; `p_selection_principle.md`), so alpha is an input.

## 3. Path B's charge assignment forbids observed quark mixing

M3 assigned quark flavors D_n charges by l mod n. If D_n is an exact gauge
symmetry and the W is neutral, quarks of unequal charge cannot mix. For every
allowed n (5, 8, 9, 12), t and b differ, so V_tb = 0; it is measured near 1.
The M3 "PASS" checked only that relabeling a list preserves it. Escapes (a
charged W, or broken D_n) would be new, unstated assumptions.

## 4. The wave-condensation result was a misreading

`condensate_mechanism.py` reported k=0 at 16%, "24x baseline". The baseline was
1/p, but energy began in 12 low modes; an equal share among those plus k=0 is
7.7%. Over 16 seeds the late-time average is 7.9%. That is sharing, not
condensation. One seed was reported. The uniform ground state remains correct,
but it is a general property of this kind of hopping model.

## 5. Other corrections

- Translation symmetry allows any kernel K(i-j). The Legendre kernel was a
  choice, so "K_ij derived" and "coherence is not in the primes" do not follow.
- The phason "exponent 7" encodes the weight of a 1500 kg object. It is not a
  property of nature, and closeness to 6 or 8 carries no information.
- Glueball Gate 1 used an attractive sign and Gates 2-4 a repulsive one. The
  gates did not test one frozen theory. The Gates 2-4 failure stands for the
  repulsive branch.
- The 85.9 MeV Xi_cc* value is a measured splitting times a chosen 4/3, inside
  the 70-100 MeV lattice band. Confirmation would not favor BPR.

## 6. Search for something new

11,396 simple power relations among nine fermion masses and three CKM elements
were compared with data, with a null made by randomly shifting the inputs.
Matches within 1 sigma: 29 found, 30.5 +- 4.8 expected. Within 0.1 sigma: 5
found, 3.0 +- 1.7 expected. No excess.

Two known regularities remain: sin(theta_C) = sqrt(m_d/m_s) (0.224 +- 0.013
against 0.2243; Gatto-Sartori-Tonin, 1968), and Koide's lepton relation
(0.666664 against 2/3; 1981). BPR derives neither.

## 7. Limits

This covers the claim chains above, not every file. Mass inputs should be
rechecked against the paper's table. The search covers one family of relations.
