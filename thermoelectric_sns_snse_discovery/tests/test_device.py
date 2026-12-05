import numpy as np
import pytest

from tesd.device import LegProperties, ideal_efficiency, optimise_leg, solve_leg


def _const(zT=1.0, Tm=450.0):
    S, kappa = 200e-6, 1.0
    sigma = zT * kappa / (S ** 2 * Tm)
    T = np.array([250.0, 700.0])
    return LegProperties(T, [sigma] * 2, [S] * 2, [kappa] * 2)


def test_constant_properties_match_textbook_limit():
    Th, Tc = 600.0, 300.0
    p = _const(zT=1.0, Tm=0.5 * (Th + Tc))
    best = optimise_leg(p, 4e-6, 4e-3, Th, Tc)
    assert best.converged
    assert best.efficiency == pytest.approx(ideal_efficiency(1.0, Th, Tc), rel=2e-3)


def test_energy_balance_and_open_circuit():
    p = LegProperties([300, 450, 600], [5e4, 3e4, 2e4], [-250e-6, -300e-6, -330e-6], [1.2, 0.9, 0.7])
    r = solve_leg(p, 9e-6, 5e-3, 600.0, 300.0, current=2.0)
    assert r.converged and r.P > 0
    assert r.Qh - r.Qc == pytest.approx(r.P)
    assert r.V * r.I == pytest.approx(r.P)
    # n-type input is treated through |S|
    assert p.S.min() > 0


def test_power_target_not_below_efficiency_target_power():
    p = _const()
    e = optimise_leg(p, 4e-6, 4e-3, 600.0, 300.0, "efficiency")
    w = optimise_leg(p, 4e-6, 4e-3, 600.0, 300.0, "power")
    assert w.P >= e.P * (1 - 1e-6)
    assert w.efficiency <= e.efficiency + 1e-9
