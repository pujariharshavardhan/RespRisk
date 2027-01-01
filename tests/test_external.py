"""WP6: external test on the ICBHI fixture cache (AC-5.6): per-recording mean, present-class macro, files."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from resprisk.data.labels import DISEASE
from resprisk.eval import external as X
from resprisk.eval import metrics as M
from resprisk.eval import predict as pred_mod
from tests.conftest import make_fixture_cfg
from tests.wp6_support import prepare_env


def test_aggregate_recordings_mean_and_order():
    rec = np.array(["r2", "r1", "r1", "r2", "r3"])
    p = np.array([[0.2, 0.8], [0.6, 0.4], [0.8, 0.2], [0.4, 0.6], [0.5, 0.5]])
    y = np.array([1, 0, 0, 1, 0])
    agg = X.aggregate_recordings(rec, p, y, patient_ids=["a", "b", "b", "a", "c"])
    assert list(agg["recording_ids"]) == ["r2", "r1", "r3"]
    np.testing.assert_allclose(agg["p"], [[0.3, 0.7], [0.7, 0.3], [0.5, 0.5]])
    assert agg["y"].tolist() == [1, 0, 0] and list(agg["patient_ids"]) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        X.aggregate_recordings(rec, p, np.array([1, 0, 1, 1, 0]))


def test_present_class_macro():
    y = np.array([2, 2, 3, 3, 2, 3])                    # only copd and healthy present
    rng = np.random.default_rng(0)
    p = rng.random((6, 5))
    p[np.arange(6), y] += 1.0
    p /= p.sum(axis=1, keepdims=True)
    m = M.disease_metrics(y, p, present_only=True)
    pred = p.argmax(axis=1)
    assert m["classes_present"] == [2, 3] and m["auc_restricted"]
    assert m["macro_f1"] == pytest.approx(f1_score(y, pred, labels=[2, 3], average="macro"))
    assert m["macro_auc"] == pytest.approx(np.mean([roc_auc_score((y == c).astype(int), p[:, c]) for c in (2, 3)]))
    pc = X.per_class_external(y, p)
    assert list(pc.columns) == ["class", "n", "present", "precision", "recall", "f1", "auc"]
    assert pc["n"].tolist() == [0, 0, 3, 3, 0] and pc["present"].tolist() == [False, False, True, True, False]


@pytest.fixture(scope="module")
def env(fixture_base):
    cfg = make_fixture_cfg(fixture_base)
    info = prepare_env(cfg, neural=("B3", "F"), external=True)
    return cfg, info


def test_external_run_files(env):
    cfg, info = env
    df = X.run(cfg)
    assert list(df.columns) == X.COLUMNS
    assert set(zip(df["exp"], df["head"])) == {("B3", "disease"), ("F", "disease"), ("F", "risk")}
    d = df[(df["exp"] == "F") & (df["head"] == "disease")].iloc[0]
    assert d["n_windows"] == info["n_external"] and d["n_recordings"] < d["n_windows"]
    assert set(d["classes_present"].split(";")) <= set(DISEASE)
    assert "simulated" in df[df["head"] == "risk"].iloc[0]["note"]
    res = cfg.resolve(cfg.paths.results)
    assert pd.read_csv(res / "table_x_external.csv").shape[0] == 3
    pc = pd.read_csv(res / "per_class_external_F.csv")
    assert pc["n"].sum() == d["n_recordings"] and list(pc["class"]) == DISEASE
    p = pred_mod.load_preds(cfg, "F", "external")
    assert {"recording_ids", "recording_ids_rec", "p_disease_rec", "y_disease_rec", "p_risk_rec", "y_risk_rec"} <= set(p)
    n_w, n_r = len(p["y_disease"]), len(p["y_disease_rec"])
    assert n_w == info["n_external"] and n_r == d["n_recordings"] and p["p_disease_rec"].shape == (n_r, 5)
    # per-recording mean of the window probabilities, recomputed from the file
    agg = X.aggregate_recordings(p["recording_ids"], p["p_disease"], p["y_disease"])
    np.testing.assert_allclose(agg["p"], p["p_disease_rec"], atol=1e-6)
    assert list(agg["recording_ids"]) == list(p["recording_ids_rec"])


def test_missing_cache_is_skipped(tmp_path, caplog):
    cfg = make_fixture_cfg(tmp_path)
    with caplog.at_level("WARNING"):
        df = X.run(cfg)
    assert df.empty and list(df.columns) == X.COLUMNS
    assert any("ICBHI cache is absent" in r.message for r in caplog.records)
    assert not (cfg.resolve(cfg.paths.results) / "table_x_external.csv").exists()
