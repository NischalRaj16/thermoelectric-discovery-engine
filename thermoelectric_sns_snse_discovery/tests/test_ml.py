"""Smoke tests for the ML stages on the SYNTHETIC fixture (fast configs).

They check that code paths run, that grouped validation never leaks a held-out
composition, and that the Predictor refuses synthetic models by default. The
numbers they produce mean nothing physically.
"""
import json

import numpy as np
import pytest

from tesd.data_pipeline import trainable_mask
from tesd.ml_transfer import STRATEGIES, MLConfig, fit_final, grouped_oof
from tesd.pinn import NNConfig, PhysicsNN
from tesd.predictor import Predictor, SyntheticModelError
from tesd.synthetic import make_fixture
from tesd.training_data import frames_to_split


@pytest.fixture(scope="module")
def split():
    df = make_fixture()
    df = df[trainable_mask(df)].reset_index(drop=True)
    return frames_to_split(df[~df.is_target_family], df[df.is_target_family])


def test_split_is_synthetic(split):
    assert split.synthetic
    assert split.groups.nunique() >= 5


def test_grouped_oof_runs_and_covers_all_rows(split):
    res = grouped_oof(split.Xs, split.Ys, split.Xt, split.Yt, split.groups, MLConfig(fast=True),
                      log=lambda *_: None)
    assert set(res["metrics"]) == set(STRATEGIES)
    for s, df in res["oof"].items():
        assert not df.isna().any().any(), s


def test_heldout_groups_unseen(split, monkeypatch):
    seen = []
    import tesd.ml_transfer as mt

    def spy(Xs, ys, Xt, yt, cfg):
        seen.append(set(split.groups.loc[Xt.index]))
        return mt.fit_dummy(Xs, ys, Xt, yt, cfg)

    monkeypatch.setitem(mt.STRATEGIES, "dummy_mean", spy)
    from sklearn.model_selection import GroupKFold
    grouped_oof(split.Xs, split.Ys, split.Xt, split.Yt, split.groups, MLConfig(fast=True),
                strategies=["dummy_mean"], log=lambda *_: None)
    folds = list(GroupKFold(n_splits=5).split(split.Xt, groups=split.groups.values))
    for (tr, te), train_groups in zip(folds, seen[::3]):
        assert not train_groups & set(split.groups.iloc[te])


def test_nn_pretrain_finetune_save_load(split, tmp_path):
    m = PhysicsNN(list(split.Xs.columns), NNConfig().fast())
    m.pretrain(split.Xs, split.Ys, split.Ys["zT"]).finetune(split.Xt, split.Yt, split.Yt["zT"])
    p = m.predict(split.Xt)
    assert np.isfinite(p.values).all()
    m.save(tmp_path / "m.pt")
    q = PhysicsNN.load(tmp_path / "m.pt").predict(split.Xt)
    np.testing.assert_allclose(p.values, q.values, rtol=1e-5)


def test_predictor_refuses_synthetic(split, tmp_path):
    ens = fit_final(split.Xs, split.Ys, split.Xt, split.Yt, MLConfig(fast=True),
                    meta={"trained_on_synthetic": True})
    ens.save(tmp_path / "ml_transfer/ensemble.joblib")
    (tmp_path / "run_meta.json").write_text(json.dumps({"trained_on_synthetic": True}))
    with pytest.raises(SyntheticModelError):
        Predictor(tmp_path)
    p = Predictor(tmp_path, allow_synthetic=True, use_nn=False)
    out = p.predict(split.target_train.head(3))
    assert out["provenance"].str.contains("SYNTHETIC").all()
