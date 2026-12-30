# Boundary phase and gravity: which steps survive

Reviews a supplied proposal (obligations BPR-G01..G08). Code and checks:
`bpr/phase_gravity_bridge.py`, `tests/test_phase_gravity_bridge.py`.

## Confirmed
Twisted ring: E = -(2 pi hbar c/L) B2(x), shift 2 pi x(1-x) hbar c/L. The Casimir
benchmark (433 J, 4.8e-15 kg, 3.2e-27 m/s^2 at 10 m) and the Laue-condition
objection to the Sixth Force are correct.

## Gap: the Robin action does not lead to the twisted ring
For V = 0 or quadratic, the action is quadratic and theta is only a linear source.
The fluctuation operator, hence the resonances and one-loop vacuum energy, does not
depend on theta. Changing kappa, or a nonlinear V, is needed. The twist is a
different model (a charged field on a ring threaded by flux).

## G05: no amplification
Assume (a) Einstein's equation in the weak field, (b) total stress-energy
conserved, (c) an isolated, bounded, stationary (or time-averaged) system. Then
integral T^ii = 0 and M_active = E_total/c^2. The derivation never refers to the
substrate, so no spectrum, prime or otherwise, changes the ratio. If the energy to
change theta comes from on board, E_total and the far monopole field do not change.

Scope: this fixes the far-field monopole only. Moving energy or stress around
inside the system does change nearby fields and higher multipoles, as in ordinary
gravity, with sources still limited to the stress-energy actually present.

## G06: primes are invisible in the nearest-neighbour substrate
For N sites, the exact mode sum gives, in units hbar c/L,

    E(x) - E(0) = 4N sin(h(1-x)) sin(hx) / sin(h),   h = pi/(2N),

a smooth function of N that equals the continuum up to O(1/N^2): 2e-11 relative at
N = 104761. Prime and composite N lie on one curve. Keeping only prime-numbered
modes fails instead: sum p exp(-pt) ~ 1/(t^2 ln(1/t)), not a power divergence, and
the prime zeta function has a natural boundary at Re s = 0, so the value at s = -1
that zeta regularization needs does not exist. Couplings built from other
arithmetic functions, or other topologies, are not covered here. Under the G05
assumptions they cannot raise the far-field monopole above E_total/c^2 either.

## G08: no self-propulsion
For an isolated system P is conserved and the centre of energy moves uniformly.
Sustained thrust needs momentum carried away; for radiation F <= P/c (3.34 micronewtons per kW, perfectly
collimated; an earlier version of this note said nanonewtons, a factor 1000 error).
Pushing on external matter or fields remains allowed.

## G07
Not excluded for a region; the complete apparatus must have positive total energy
(positive energy theorem, given its conditions). In the benchmark, one million
0.3 nm aluminium layers weigh 0.8 kg, about 1.7e14 times the Casimir deficit.

## Only way out
Change (a): let the field alter gravity itself, e.g. F(phi) R. That is
scalar-tensor gravity, already tightly tested (Cassini: |gamma-1| ~ 1e-5), and it
needs an added coupling that BPR does not supply.

## Status of the resonator test
`bpr/boundary_phase_sheet.py` is the conventional thin-superconductor model, so
agreement cannot distinguish BPR from existing physics. It becomes a BPR test only
if BPR first derives a deviation of stated size and form.
