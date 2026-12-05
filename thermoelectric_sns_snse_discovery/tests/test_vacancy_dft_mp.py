import numpy as np
import pytest

from tesd.composition import candidate_from_formula, parse_formula, to_sites, validate_candidate
from tesd.dft_descriptors import DFT_FEATURES, load_table
from tesd.features import featurise_composition
from tesd import stability


def test_sn_deficit_is_a_vacancy_and_round_trips():
    c = candidate_from_formula("Sn0.97Na0.01Se")
    assert c.vacancy == pytest.approx(0.02)
    assert c.formula == "Sn0.97Na0.01Se"
    assert to_sites(c.sites().as_atomic()).vacancy == pytest.approx(0.02)
    assert featurise_composition(parse_formula("Sn0.97Se"))["v_Sn"] == pytest.approx(0.03)
    assert not validate_candidate(c)


def test_vacancy_window_enforced():
    c = candidate_from_formula("Sn0.96Se")
    assert any("vacancy" in e for e in validate_candidate(c))


def test_cation_excess_is_not_a_vacancy():
    assert to_sites(parse_formula("Na0.01SnSe")).vacancy == 0.0


@pytest.mark.skipif(load_table() is None, reason="KRICT table not present")
def test_dft_descriptors_zero_for_pristine_and_scale_with_dopant():
    p = featurise_composition(parse_formula("SnSe"))
    assert all(p[k] == 0 for k in DFT_FEATURES)
    a = featurise_composition(parse_formula("Sn0.99Na0.01Se"))["dft_d_gap"]
    b = featurise_composition(parse_formula("Sn0.98Na0.02Se"))["dft_d_gap"]
    assert b == pytest.approx(2 * a)
    assert np.isnan(featurise_composition(parse_formula("Bi2Te3"))["dft_d_gap"])


class _Resp:
    def __init__(self, data):
        self._d = data

    def raise_for_status(self):
        pass

    def json(self):
        return {"data": self._d}


class _Session:
    DB = {"Se-Sn": [{"material_id": "mp-691", "formula_pretty": "SnSe", "energy_above_hull": 0.0, "elements": ["Se", "Sn"]}],
          "Na-Se": [{"material_id": "mp-1", "formula_pretty": "Na2Se", "energy_above_hull": 0.0, "elements": ["Na", "Se"]}],
          "Na-Se-Sn": [{"material_id": "mp-2", "formula_pretty": "Na4SnSe4", "energy_above_hull": 0.0, "elements": ["Na", "Se", "Sn"]},
                       {"material_id": "mp-3", "formula_pretty": "NaSnSe2", "energy_above_hull": 0.05, "elements": ["Na", "Se", "Sn"]}]}

    def __init__(self):
        self.calls = 0

    def get(self, url, params, headers, timeout):
        self.calls += 1
        assert headers["X-API-KEY"] == "k"
        return _Resp(self.DB.get(params["chemsys"], []))


def test_mp_context_with_mock_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(stability, "CACHE", tmp_path / "c.json")
    s = _Session()
    r = stability.candidate_context({"Sn": 0.98, "Na": 0.02, "Se": 1.0}, "SnSe", key="k", session=s)
    assert r["mp_status"] == "ok" and r["host_e_above_hull"] == 0.0
    assert r["competing_phases"] == "Na2Se Na4SnSe4" and r["ternary_with_host"] is True
    n = s.calls
    stability.candidate_context({"Sn": 0.98, "Na": 0.02, "Se": 1.0}, "SnSe", key="k", session=s)
    assert s.calls == n  # second call served from cache


def test_mp_without_key_reports_instead_of_guessing(tmp_path, monkeypatch):
    monkeypatch.setattr(stability, "CACHE", tmp_path / "c.json")
    monkeypatch.delenv("MP_API_KEY", raising=False)
    monkeypatch.setattr(stability, "KEY_FILE", tmp_path / "nokey")
    r = stability.candidate_context({"Sn": 1, "Pb": 0.02, "Se": 1}, "SnSe")
    assert r["mp_status"].startswith("unavailable") and r["host_e_above_hull"] is None
