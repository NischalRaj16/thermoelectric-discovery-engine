"""Loaders for the extra experimental sources (all inputs built in memory, no third-party files)."""
import json

import numpy as np
import pandas as pd
import pytest

from tesd.composition import FormulaError, parse_formula
from tesd.data_pipeline import merge_sources
from tesd.extra_sources import _frame, _sheet_series, load_starrydata_curves


def test_frame_broadcasts_scalars():
    f = _frame("src", "init", "https://doi.org/10.1/ABC", "SnSe", [300, 350], [1e4, 2e4], [3e-4, 3e-4],
               [1.0, 0.9], np.nan, is_single_crystal=1, _sample="s1")
    assert len(f) == 2
    assert f.doi.tolist() == ["10.1/abc"] * 2
    assert f.zT_reported.isna().all() and (f.is_single_crystal == 1).all()


class _Sheet:
    def __init__(self, rows):
        self.rows = rows

    def iter_rows(self, values_only=True):
        return iter(self.rows)


def test_sheet_reads_only_first_block():
    rows = [("T", "kappa_total"), (None, "x = 0", "x = 0.01"),
            (300, "2.658 ± 0.121", "2.766 ± 0.137"), (323, 2.5, 2.6),
            (None, None, None),
            ("T", "kappa_simulation"), (None, "U+P", None), (300, 1.931, None)]
    out = _sheet_series(_Sheet(rows))
    assert out[0.0] == {300.0: 2.658, 323.0: 2.5}
    assert out[0.01][300.0] == pytest.approx(2.766)


def test_unknown_element_rejected():
    with pytest.raises(FormulaError):
        parse_formula("TI0.1In0.2Co4Sb12")  # Starrydata typo for Tl
    assert parse_formula("Tl0.1In0.2Co4Sb12")["Tl"] == pytest.approx(0.1)


def _curve(sid, prop, unit, x, y):
    return {"sample_id": sid, "prop_x": "Temperature", "unit_x": "K", "prop_y": prop, "unit_y": unit,
            "x": json.dumps(x), "y": json.dumps(y)}


def test_starrydata_interpolates_inside_common_range(tmp_path):
    info_bulk = json.dumps({"DataType": {"category": "Experiment"}, "Form": {"category": "SingleCrystal"}})
    info_film = json.dumps({"Form": {"category": "Film"}})
    smp = pd.DataFrame([{"sample_id": 1, "DOI": "10.1/a", "composition": "SnSe", "sample_info": info_bulk},
                        {"sample_id": 2, "DOI": "10.1/b", "composition": "SnSe", "sample_info": info_film}])
    cur = pd.DataFrame([
        _curve(1, "Seebeck coefficient", "V*K^(-1)", [290, 610], [3e-4, 4e-4]),
        _curve(1, "Electrical resistivity", "ohm*m", [300, 700], [1e-4, 2e-4]),
        _curve(1, "Thermal conductivity", "W*m^(-1)*K^(-1)", [280, 560], [1.0, 0.6]),
        _curve(2, "Seebeck coefficient", "V*K^(-1)", [300, 600], [3e-4, 4e-4]),
    ])
    smp.to_csv(tmp_path / "s.csv", index=False); cur.to_csv(tmp_path / "c.csv", index=False)
    df, rep = load_starrydata_curves(tmp_path / "s.csv", tmp_path / "c.csv")
    assert df.T_K.tolist() == [300.0, 350.0, 400.0, 450.0, 500.0, 550.0]  # inside 300-560, no extrapolation
    assert df.sigma_S_m.iloc[0] == pytest.approx(1e4)  # 1/rho
    assert (df.is_single_crystal == 1).all() and (df.axis == "unknown").all()
    assert rep["dropped"] == {"film": 1}


def test_merge_drops_estm_paper_in_system_and_extra_duplicates():
    def rows(source, doi, formula, T=300.0):
        return _frame(source, source, doi, formula, [T], [1e4], [3e-4], [1.0], np.nan)
    system = rows("sysTEm", "10.1/a", "SnSe")
    estm = pd.concat([rows("ESTM", "10.1/a", "SnS"), rows("ESTM", "10.1/z", "SnS")])
    extra = pd.concat([rows("SD", "10.1/a", "SnSe", 350.0), rows("SD", "10.1/c", "SnSe")])
    out, rep = merge_sources(system, estm, [extra])
    assert rep["estm_rows_dropped_paper_in_sysTEm"] == 1
    assert sorted(out.doi.tolist()) == ["10.1/a", "10.1/c", "10.1/z"]


def test_blank_dois_never_match():
    def rows(source, doi, formula):
        return _frame(source, source, doi, formula, [300.0], [1e4], [3e-4], [1.0], np.nan)
    system = rows("sysTEm", np.nan, "SnSe")
    estm = rows("ESTM", "", "SnS")
    extra = rows("SD", "nan", "SnSe")
    assert system.doi.isna().all() and estm.doi.isna().all() and extra.doi.isna().all()
    out, rep = merge_sources(system, estm, [extra])
    assert rep["estm_rows_dropped_paper_in_sysTEm"] == 0
    assert len(out) == 3


def test_merge_extras_only():
    ex1 = _frame("A", "A", "10.1/a", "SnSe", [300.0], [1e4], [3e-4], [1.0], np.nan)
    ex2 = _frame("B", "B", "10.1/a", "SnSe", [350.0], [1e4], [3e-4], [1.0], np.nan)
    out, rep = merge_sources(None, None, [ex1, ex2])
    assert out.source.tolist() == ["A"] and rep["dropped_as_duplicate"]["B"] == 1
