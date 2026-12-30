# TOE track (independent of BPR)

Start from established clues, count every parameter, state what would fail.

1. `unification.py`: anomaly-fixed charges; one-loop SO(10) breaking scales.
2. `so10_fit.py`: minimal SO(10) (Higgs 10 + 126bar) against all fermion masses and
   mixings at 1e16 GeV. 18 parameters, 17 data.

## Result, 2026-12-30
Best misfit chi2 = 3.5; largest pull 1.6 sigma (theta_23). Not proven global.

| Not fitted | Value at best fit | Notes |
|---|---|---|
| Leptonic delta_CP | ~330 deg | chi2: 300: 5.5, 330: 3.6, 0: 5.1, 30: 9.4, 270: 12.4, 240: 18, 180: 43, 90: 39 |
| Lightest neutrino mass | ~3 meV | 3.0-3.3 for delta 300-0 |
| Heavy neutrinos | 4e10, 4e11, 4e12 GeV | |

theta_23 was fitted loosely (sin^2 = 0.50 +- 0.05) and prefers about 0.42.

**Tension.** NuFIT normal-ordering best fit is delta ~ 212 (+26/-36) (secondary source).
The profile values are upper bounds from local searches.

**Link to clue 1.** The heaviest neutrino (4e12 GeV) needs a breaking scale of about
1e12 GeV or more with couplings below ~3.5. Routes C (1e9) and D (1e10) look
excluded; B conflicts with proton decay; A (5e11 one-loop) is borderline.

**Fake-universe check.** Equal short searches: real data 34-64 (4 runs); invented data
14-1297 (8 universes), one of eight better than the real one. Unconverged and small.

## Known shortcomings
One-loop running; no heavy-neutrino or intermediate thresholds; type-I seesaw only;
normal ordering; quark masses from a search extract; min 3% mass errors. SO(10) fits
of this kind are published (Babu-Mohapatra, Joshipura-Patel, Dueck-Rodejohann,
Babu-Bajc-Saad); no novelty is claimed. Gravity, three families: not addressed.
