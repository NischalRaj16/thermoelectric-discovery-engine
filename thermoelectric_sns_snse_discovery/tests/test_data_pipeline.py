import pandas as pd
import pytest

from tesd.data_pipeline import (
    apply_crystallinity, audit_physics, load_estm, load_system, merge_sources, normalise_doi,
    trainable_mask,
)
from tesd.synthetic import make_fixture


def _write_system(path):
    df = pd.DataFrame({
        "#": [0, 1, 2, 3, 4],
        "Initial Dataset": ["ESTM", "ESTM", "This Work", "This Work", "This Work"],
        "Source Paper": ["https://doi.org/10.1/X", "https://doi.org/10.1/X", "https://doi.org/10.2/Y",
                         "https://doi.org/10.2/Y", "https://doi.org/10.3/Z"],
        "Pymatgen Composition": ["Sn1 Se1", "Sn1 Se1", "Sn0.98 Na0.02 Se1", "Sn0.98 Na0.02 Se1", "Sn1 Se0.95"],
        "Pretty Formula": ["SnSe", "SnSe", "Sn0.98Na0.02Se", "Sn0.98Na0.02Se", "SnSe0.95 + 1 wt% SmCl3"],
        "Type of Formula": ["Stoichiometric Formula"] * 4 + ["Mixed Formula"],
        "Temperature (K)": [300.0, 600.0, 300.0, 300.0, 300.0],
        "Electrical Conductivity (S/cm)": [10.0, 20.0, 1500.0, 1000.0, 5.0],
        "Seebeck Coefficient (µV/K)": [500.0, 450.0, 160.0, 158.0, 400.0],
        "Total Thermal Conductivity (W/mK)": [0.7, 0.5, 1.6, 1.3, 0.6],
        "zT": [0.0107, 0.243, 0.72, 0.576, 0.04],
    })
    df.to_excel(path, index=False)


def _write_estm(path):
    pd.DataFrame({
        "formula": ["SnSe", "SnS"], "family": ["SeSn", "SSn"], "T": [300.0, 300.0],
        "zt": [0.0107, 0.05], "seebeck_uV_K": [500.0, 400.0], "sigma_S_m": [1000.0, 300.0],
        "kappa": [0.7, 1.0], "pf": [2.5e-4, 4.8e-5], "doi": ["10.1/x", "10.4/W"],
    }).to_csv(path, index=False)


def test_units_and_dedup(tmp_path):
    sp, ep = tmp_path / "s.xlsx", tmp_path / "e.csv"
    _write_system(sp); _write_estm(ep)
    s, e = load_system(sp), load_estm(ep)
    assert s.loc[0, "sigma_S_m"] == pytest.approx(1000.0)  # 10 S/cm
    assert s.loc[0, "S_V_K"] == pytest.approx(500e-6)
    assert e.loc[0, "sigma_S_m"] == pytest.approx(1000.0)  # already S/m
    df, rep = merge_sources(s, e)
    # the ESTM SnSe row comes from a paper sysTEm already holds (same DOI case-insensitively):
    # dropped at paper level, before the row-level key
    assert rep["estm_rows_dropped_paper_in_sysTEm"] == 1
    assert rep["dropped_as_duplicate"] == {}
    assert (df["source"] == "sysTEm").sum() == 5


def test_doi_normalisation():
    assert normalise_doi("https://doi.org/10.1126/Science.AAX5123") == "10.1126/science.aax5123"


def test_axis_inference_by_sigma(tmp_path):
    sp = tmp_path / "s.xlsx"; _write_system(sp)
    df, _ = merge_sources(load_system(sp), None)
    ov = tmp_path / "ov.csv"
    pd.DataFrame({"doi": ["10.2/y"], "is_single_crystal": [1], "axis": ["infer"], "note": [""]}).to_csv(ov, index=False)
    df = apply_crystallinity(df, ov)
    y = df[df.doi == "10.2/y"].sort_values("sigma_S_m", ascending=False)
    assert list(y["axis"]) == ["b", "c"]
    assert set(df.loc[df.doi != "10.2/y", "crystallinity_source"]) == {"default_assumed"}


def test_mixed_excluded_from_training(tmp_path):
    sp = tmp_path / "s.xlsx"; _write_system(sp)
    df, _ = merge_sources(load_system(sp), None)
    df = audit_physics(apply_crystallinity(df))
    m = trainable_mask(df)
    assert not m[df.formula_type == "mixed"].any()


def test_zt_audit_flags_unit_error(tmp_path):
    ep = tmp_path / "e.csv"; _write_estm(ep)
    e = load_estm(ep)
    e.loc[0, "sigma_S_m"] *= 100  # simulate an S/cm-as-S/m mistake
    df, _ = merge_sources(None, e)
    df = audit_physics(df)
    assert bool(df.loc[df.formula_raw == "SnSe", "zt_inconsistent"].iloc[0])


def test_fixture_is_labelled_synthetic():
    df = make_fixture()
    assert df["is_synthetic"].all() and (df["source"] == "SYNTHETIC").all()
    assert df["is_target_family"].sum() > 0 and (~df["is_target_family"]).sum() > 0
