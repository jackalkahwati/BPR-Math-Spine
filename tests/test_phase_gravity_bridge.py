import numpy as np
import pytest
from bpr.phase_gravity_bridge import *


def test_continuum_values():
    assert ring_energy_continuum(.5) == pytest.approx(np.pi / 6)
    assert ring_energy_continuum(.5) - ring_energy_continuum(0) == pytest.approx(np.pi / 2)


@pytest.mark.parametrize("N", [100, 101, 102, 103, 104])
def test_lattice_closed_form(N):
    for x in (.1, .3, .5):
        assert ring_energy_lattice(N, x) - ring_energy_lattice(N, 0) == pytest.approx(lattice_shift(N, x), rel=1e-8)


def test_primality_is_invisible():
    """Prime 104761 lies on the smooth interpolation of its composite neighbours."""
    f = lambda N: lattice_shift(N, .3)
    assert f(104761) == pytest.approx((f(104760) + f(104762)) / 2, rel=1e-13)
    assert f(104761) == pytest.approx(2 * np.pi * .3 * .7, rel=1e-9)


def test_robin_theta_only_matters_with_nonlinearity():
    ev = lambda th, lam: np.linalg.eigvalsh(robin_hessian(80, 2., lam, robin_background(80, 2., th, lam)))
    assert np.allclose(ev(0., 0.), ev(1.5, 0.))
    assert not np.allclose(ev(0., 1.), ev(1.5, 1.), rtol=1e-3)
