import numpy as np
import pytest

from tesd import physics
from tesd.composition import SiteComposition, candidate_from_formula
from tesd.constants import UW_PER_CM_K2_TO_W_PER_M_K2
from tesd.stoichiometry import (
    dopant_fraction_x, gamma_mass, gamma_mass_binary_closed_form, gamma_radius,
    molar_mass, n_sn_sites, precursor_masses, y_for_gamma_mass,
)


def test_zt_units_he2019_row():
    # sysTEm row for SnS0.91Se0.09 (He et al. 2019) at 873 K, reported zT 1.6425.
    # S^2 sigma T / kappa gives 1.50: digitised curves agree to ~9 %, inside sysTEm's
    # own 10 % validation tolerance. A unit error would be off by 100x.
    S, sigma_S_cm, kappa, T = 379.3e-6, 75.0, 0.628, 873.0
    assert physics.zT(S, sigma_S_cm * 100, kappa, T) == pytest.approx(1.6425, rel=0.10)


def test_pf_unit_conversion():
    # 1 uW/(cm K^2) = 1e-4 W/(m K^2)
    pf = physics.power_factor(200e-6, 1000 * 100)  # S/cm -> S/m
    assert pf / UW_PER_CM_K2_TO_W_PER_M_K2 == pytest.approx(40.0)


def test_lorenz_limits():
    assert physics.lorenz_kim2015(0.0) == pytest.approx(2.5e-8)
    assert physics.lorenz_kim2015(1e-3) == pytest.approx(1.5e-8, rel=1e-3)


def test_wf_violation():
    # sigma 1e5 S/m, T 600, L~1.6e-8 -> kappa_e ~ 0.96
    assert physics.wf_violation(200e-6, 1e5, 0.5, 600)
    assert not physics.wf_violation(200e-6, 1e5, 2.0, 600)


def test_n_sn_from_lattice():
    assert n_sn_sites("SnS") == pytest.approx(2.07e22, rel=0.01)
    assert n_sn_sites("SnSe") == pytest.approx(1.89e22, rel=0.01)
    # Se alloying expands SnS -> lower site density
    assert n_sn_sites("SnS", ("Se", 0.1)) < n_sn_sites("SnS")


def test_x_formula_and_clip():
    r = dopant_fraction_x(2e19, "Na", "SnS", eta=0.1)
    assert r.x_raw == pytest.approx(2e19 / (0.1 * 1 * n_sn_sites("SnS")))
    assert not r.clipped
    low = dopant_fraction_x(1e19, "Na", "SnS", eta=0.5)
    assert low.clipped and low.x == 0.005 and low.n_implied_cm3 > 1e19
    with pytest.raises(ValueError):
        dopant_fraction_x(1e19, "Pb", "SnS")


def test_gamma_mass_general_matches_closed_form():
    for y in (0.05, 0.09, 0.25):
        sc = candidate_from_formula(f"SnS{1 - y:g}Se{y:g}").sites()
        assert gamma_mass(sc) == pytest.approx(gamma_mass_binary_closed_form(y, "SnS", "Se"), rel=1e-9)


def test_gamma_pure_is_zero():
    sc = SiteComposition({"Sn": 1.0}, {"Se": 1.0})
    assert gamma_mass(sc) == 0 and gamma_radius(sc) == 0


def test_gamma_monotone_in_window_and_inverse():
    g = gamma_mass_binary_closed_form(0.12, "SnS", "Se")
    r = y_for_gamma_mass(g, "SnS", "Se")
    assert r["y"] == pytest.approx(0.12, abs=1e-6)
    assert y_for_gamma_mass(10.0, "SnS", "Se")["y"] is None


def test_precursors_mass_balance():
    lines = precursor_masses("Sn0.98Na0.02Se", 10.0)
    assert sum(l.mass_g for l in lines) == pytest.approx(10.0, rel=1e-9)
    lines2 = precursor_masses("Sn0.98Na0.02Se", 10.0, compound_precursors={"Na": "Na2Se"})
    assert sum(l.mass_g for l in lines2) == pytest.approx(10.0, rel=1e-9)
    names = {l.precursor for l in lines2}
    assert "Na2Se" in names and "Na" not in names
    assert molar_mass("SnSe") == pytest.approx(118.71 + 78.96)
