import json

import numpy as np
import pandas as pd

from tesd.composition import validate_candidate
from tesd.features import featurise_frame
from tesd.inverse import Family, inverse_design
from tesd.screening import (
    NearestNeighbourDomain, candidates_frame, consensus, generate_candidates, rank_candidates,
)


def test_generator_only_valid_dual_triple():
    cands = generate_candidates()
    assert len(cands) > 100
    assert all(validate_candidate(c) == [] for c in cands)
    assert {c.doping_class for c in cands} == {"dual", "triple"}
    assert not any(c.carrier_type == "compensated" for c in cands)


def test_features_for_candidates():
    fr = candidates_frame(generate_candidates()[:5], temps=[300, 600])
    X = featurise_frame(fr)
    assert len(X) == 10 and X["is_target"].eq(1).all()
    assert X.notna().all().all()


def _fake_predict(fr):
    """Analytic stand-in used only to exercise the plumbing (not a model)."""
    comp = fr["composition_json"].map(json.loads)
    na = comp.map(lambda d: d.get("Na", 0) + d.get("Ag", 0))
    pred = pd.DataFrame({"log_sigma": 4 + 20 * na, "S_uV": 250 - 3000 * na,
                         "log_kappa": np.log10(0.6 + 0 * na)}, index=fr.index)
    return {"m1": pred, "m2": pred.assign(S_uV=pred.S_uV * 1.05)}


def test_consensus_and_rank():
    fr = candidates_frame(generate_candidates()[:20])
    cons = consensus(_fake_predict(fr), fr["T_K"])
    ranked = rank_candidates(fr, cons)
    assert ranked["score"].is_monotonic_decreasing
    assert (ranked["zT_spread"] > 0).all()


def test_inverse_design_runs_and_respects_windows():
    def pfn(fr):
        return consensus(_fake_predict(fr), fr["T_K"])
    res = inverse_design(pfn, families=[Family("SnSe", ("Na",), "Pb", None)], maxiter=3, popsize=4)
    r = res.iloc[0]
    assert r["valid"] and 0.005 <= r["x"] <= 0.03 and 0.02 <= r["z"] <= 0.12


def test_domain_flag():
    fr = candidates_frame(generate_candidates()[:30], temps=[300])
    X = featurise_frame(fr)
    dom = NearestNeighbourDomain(X.iloc[:20])
    far = X.iloc[[0]].copy()
    far["gamma_M"] = 50.0
    assert dom.flag(far)[0]
