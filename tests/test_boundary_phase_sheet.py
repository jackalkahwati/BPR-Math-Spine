import numpy as np
import pytest
import sympy as sp
from bpr.boundary_phase_sheet import casimir_ratio, resonance_speed, exact_mode_speed


def test_original_coupling_is_only_a_kinetic_term():
    """Eq (3): P^ab_mn g^mn = h^ab (n.n) = h^ab, i.e. S_int just shifts 1/kappa."""
    a = sp.symbols("a", real=True)
    g = sp.diag(-1, 1, 1, 1)
    n = sp.Matrix([0, sp.cos(a), sp.sin(a), 0])       # any unit normal
    assert sp.simplify((n.T * g.inv() * n)[0]) == 1


def test_ideal_limit():
    assert casimir_ratio(0.0) == pytest.approx(1, abs=1e-6)


def test_exponent_one_and_coefficient():
    for s in (1e-4, 1e-3):
        assert (1 - casimir_ratio(s)) / s == pytest.approx(16 / 3, rel=0.02)


def test_mode_speed():
    for lam in (1e-8, 1e-7, 1e-6):
        assert exact_mode_speed(1e-7, lam, 1e3) == pytest.approx(resonance_speed(1e-7, lam), rel=1e-3)


def test_third_gap_is_predicted_without_free_parameters():
    from bpr.boundary_phase_sheet import device_frequency, two_fluid, shift, predict_third, film_length
    d, lam, t = (1e-7, 1e-6, 4e-7), 3e-7, 5e-8
    y = [shift(device_frequency(x, t, lam, e, L), device_frequency(x, t, two_fluid(lam, 10, 14), e, L))
         for x, e, L in zip(d, (3.9, 4.4, 5.1), (.01, .013, .008))]   # different eps, L on purpose
    y3, l0 = predict_third(d[0], d[1], d[2], y[0], y[1])
    assert y3 == pytest.approx(y[2], rel=1e-9)
    assert l0 == pytest.approx(film_length(lam, t), rel=1e-9)
