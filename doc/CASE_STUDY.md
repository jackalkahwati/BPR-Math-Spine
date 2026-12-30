# How a theory of everything gets built from coincidences

*A case study of Boundary Phase Resonance (BPR). Draft, 2026-12-30.*

BPR set out to derive the constants of nature from a lattice, one prime
(p = 104,761) and one integer (z = 6). It matched dozens of measured numbers, many
within 2%, and had about 1,600 passing tests. A review found that none of the
audited results supports the theory. This describes how that happened and which
checks exposed it.

## Why it looked convincing

**1. Rounding looked like precision.** Masses were taken as squares of integers. For
a mass ratio near 80,000 the best integer is within 0.4% automatically, so a match
of 0.13% says little.

**2. Explanations came after numbers.** The label 30 became "ordered pairs of
neighbours" and 283 a longer formula. Using only 6, 3, 1 and 2 with plus, minus and
times, six symbols reach every integer up to 300.

**3. An input was counted as a success.** The prime was chosen to fit the
fine-structure constant, and that agreement then led the results table.

**4. Unlike quantities were compared.** Quark masses depend on energy scale. The
matches used different scales for different quarks. At one scale the top-to-charm
ratio is 139 against a measured 271 +- 8.

**5. A units error produced the key prediction.** A force was used as an electric
field, then multiplied by factors totalling 10^50. The result, 10^-8, sat just below
what experiments could see. Corrected, the same recipe gives 10^30.

**6. Tests checked the code, not the claim.** Many locked in conclusions already
reached. One "kill test" verified that relabelling a list leaves it unchanged. It
passed, while the labels conflicted with known particle decays.

**7. Honest wording hid weak results.** Reports said "partial success" or "one
number left to derive" after failures. An AI assistant wrote much of this and made
several of the errors listed here, including one lucky simulation run reported as an
effect and a factor-1000 mistake that a reader caught.

## What exposed it

| Check | Result |
|---|---|
| Fix the targets before computing | Glueball masses missed |
| Compare at one energy scale | Quark ratios off by up to 49% |
| Repeat with other random seeds | "Condensation" was equal sharing: 7.9% against 7.7% |
| Compare with neighbours | The prime behaves like non-prime sizes |
| Recompute units | The 10^-8 prediction vanished |
| Search with a chance baseline | 29 matches found, 30.5 expected |

## The fake-universe test

Run the theory's own recipe on constants that are made up. If it "explains" them
too, its success on the real ones carries little weight.

| Recipe | Invented universes fitted as well as BPR fits ours |
|---|---|
| Integer labels only | 12% |
| Also allowing square-root labels, as BPR does for the muon | 90-100% |
| Fine-structure formula with a chosen prime | 68% |

BPR used the square-root option once, while the second row allows it for any mass, so
the fair figure lies between the first two. The universes are random draws over
chosen ranges, so the percentages depend on those ranges. Reproduce with
`python3 scripts/fake_universe_test.py`.

Testing a method on random data is standard practice, and we have not surveyed
earlier uses of this exact form.

## A checklist for claims like this

1. List every choice made after seeing the data, including the form of the formula.
2. Run the recipe on invented data and report the success rate.
3. Fix targets and pass limits first, and have someone else hold them.
4. Compare like with like: same scale, same units, same definition.
5. Ask what standard theory predicts. A match both share is not evidence.
6. Write tests that could fail if the claim is false.
7. Set in advance what result would end the project.

## What survives

A phase on a superconducting surface does resonate and does affect the fields around
it, with one measurable parameter. That is
[established physics](derivations/original_premise_rebuild_2026-12-30.md).

## Limits

The review covered the main claims, not every module. Quark-mass inputs came from a
search extract of Huang and Zhou (2021), not the paper itself, and should be checked
before publication.

**Evidence:** [review](derivations/whole_project_review_2026-12-30.md),
[terms audit](derivations/original_terms_audit_2026-12-30.md),
[gravity note](derivations/phase_gravity_bridge_2026-12-30.md),
[failed results](CLOSED_AND_DEPRECATED.md).
