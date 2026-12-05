"""Split v2 leakage rules and the one-use test override (all frames built in memory)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ML = Path(__file__).resolve().parents[1] / "ml_pipeline"
sys.path.insert(0, str(ML))
import guard  # noqa: E402
from run_prep import frames, train_frames  # noqa: E402


def _rows(source, doi, comp, target, n=1):
    return pd.DataFrame({"source": [source] * n, "doi": [doi] * n, "comp_key": [comp] * n,
                         "is_target_family": [target] * n, "T_K": np.arange(n) * 50.0 + 300,
                         "sigma_S_m": 1e4, "S_V_K": 3e-4, "kappa_W_mK": 1.0, "zT_calc": 0.5})


def test_source_rows_of_test_papers_never_reach_training():
    tgt = pd.concat([_rows("SD", "10.1/t", "SnSe", True), _rows("SD", "10.1/k", "SnS", True)])
    src = pd.concat([_rows("SD", "10.1/t", "PbSe", False, 3), _rows("sysTEm", "10.1/o", "PbTe", False)])
    train_t, src_tr, leak = train_frames(tgt, src, ["10.1/t"])
    assert leak == 3
    assert "10.1/t" not in set(train_t.doi) | set(src_tr.doi)


def test_old_paper_dois_taken_before_row_filter(monkeypatch):
    import run_prep
    df = pd.concat([_rows("sysTEm", "10.1/a", "SnSe", True), _rows("SD", "10.1/a", "SnS", True),
                    _rows("SD", "10.1/n", "SnS", True)], ignore_index=True)
    # the sysTEm row is not trainable; its paper must still be barred from the pool
    monkeypatch.setattr(run_prep, "trainable_mask", lambda d: d.source != "sysTEm")
    _, _, pool = frames(df)
    assert pool.doi.tolist() == ["10.1/n"]


def test_override_allows_exactly_one_more_evaluation(tmp_path):
    df = pd.DataFrame({"g": np.repeat(np.arange(10), 2), "x": np.arange(20.0), "y": np.arange(20.0)})
    _, _, test = guard.split(df, target="y", group_col="g", test_size=0.2, val_size=0.0, state_dir=tmp_path)
    md = tmp_path / "PIPELINE.md"
    md.write_text("# log\n")
    mae = lambda a, b: float(np.mean(np.abs(a - b)))  # noqa: E731
    kw = dict(target="y", metric_fn=mae, state_dir=tmp_path, pipeline_md=md)
    guard.final_test(lambda X: X["x"].to_numpy(), test, **kw)
    with pytest.raises(guard.TestSetAlreadyUsed):
        guard.final_test(lambda X: X["x"].to_numpy(), test, **kw)
    md.write_text(md.read_text() + "- Override: final test - user approved a second evaluation 2026-12-05 - reason: x\n")
    guard.final_test(lambda X: X["x"].to_numpy(), test, **kw)
    with pytest.raises(guard.TestSetAlreadyUsed):  # the same override line is spent
        guard.final_test(lambda X: X["x"].to_numpy(), test, **kw)
    # re-running the split keeps the record of spent overrides
    guard.split(df, target="y", group_col="g", test_size=0.2, val_size=0.0, state_dir=tmp_path)
    assert len(json.loads((tmp_path / guard.STATE_FILE).read_text())["overrides_consumed"]) == 1


def test_used_test_set_stays_used_after_splitting_away_and_back(tmp_path):
    df = pd.DataFrame({"g": np.repeat(np.arange(10), 2), "x": np.arange(20.0), "y": np.arange(20.0)})
    md = tmp_path / "PIPELINE.md"
    md.write_text("# log\n")
    mae = lambda a, b: float(np.mean(np.abs(a - b)))  # noqa: E731
    kw = dict(target="y", metric_fn=mae, state_dir=tmp_path, pipeline_md=md)
    split = lambda seed: guard.split(df, target="y", group_col="g", test_size=0.2, val_size=0.0,  # noqa: E731
                                     seed=seed, state_dir=tmp_path)[2]
    test_a = split(0)
    guard.final_test(lambda X: X["x"].to_numpy(), test_a, **kw)
    test_b = split(1)
    assert guard._fingerprint(test_b) != guard._fingerprint(test_a)
    test_a = split(0)
    with pytest.raises(guard.TestSetAlreadyUsed):
        guard.final_test(lambda X: X["x"].to_numpy(), test_a, **kw)


def test_new_draw_with_scored_papers_is_refused(tmp_path):
    from run_prep import refuse_reused_papers
    (tmp_path / "final_test.json").write_text(json.dumps({"test_papers": ["10.1/a"]}))
    t = pd.DataFrame({"doi": ["10.1/a", "10.1/b"], "zT_calc": [0.1, 0.2]})
    with pytest.raises(SystemExit):
        refuse_reused_papers(t, tmp_path)
    refuse_reused_papers(t[t.doi == "10.1/b"], tmp_path)  # unscored papers pass


def test_scored_groups_recorded_before_scoring_and_cumulative(tmp_path):
    from run_prep import refuse_reused_papers
    df = pd.DataFrame({"g": np.repeat([f"p{i}" for i in range(10)], 2), "x": np.arange(20.0), "y": np.arange(20.0)})
    _, _, test = guard.split(df, target="y", group_col="g", test_size=0.2, val_size=0.0, state_dir=tmp_path)
    md = tmp_path / "PIPELINE.md"
    md.write_text("# log\n")

    def boom(X):
        raise RuntimeError("model failed")
    with pytest.raises(RuntimeError):
        guard.final_test(boom, test, target="y", metric_fn=lambda a, b: 0.0, state_dir=tmp_path,
                         pipeline_md=md, group_col="g")
    scored = set(json.loads((tmp_path / guard.STATE_FILE).read_text())["scored_groups"])
    assert scored == set(test.g)
    guard.split(df, target="y", group_col="g", test_size=0.2, val_size=0.0, seed=5, state_dir=tmp_path)
    assert set(json.loads((tmp_path / guard.STATE_FILE).read_text())["scored_groups"]) == scored
    redraw = pd.DataFrame({"doi": [next(iter(scored)), "new"], "zT_calc": [0.1, 0.2]})
    with pytest.raises(SystemExit):
        refuse_reused_papers(redraw, tmp_path)
