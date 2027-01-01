"""WP4: classical baselines B1 / B2 (spec AC-3.5, contract 2.3)."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

from resprisk.data.labels import NUM_DISEASE, NUM_RISK
from resprisk.train import classical

NPZ_KEYS = {"y_disease", "p_disease", "y_risk", "p_risk", "filepaths", "patient_ids"}


@pytest.fixture(scope="module")
def ready(fixture_base, fixture_split, fixture_combined):
    from tests.conftest import make_fixture_cfg
    from tests.wp3_support import ensure_cache

    cfg = make_fixture_cfg(fixture_base)
    ensure_cache(cfg)
    return cfg


def _npz(cfg, name):
    z = np.load(cfg.resolve(cfg.paths.preds) / f"{name}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def test_b1(ready):
    from resprisk.features.cache import open_cache

    r = classical.main(ready, exp="B1")
    t = pd.read_csv(ready.resolve(ready.paths.results) / "table_b1.csv")
    assert list(t.columns) == classical.TABLE_B1_COLUMNS
    assert t["model"].tolist() == ["rf", "xgb"]
    assert t.drop(columns="model").notna().all().all()
    _, hand, index = open_cache(ready, "test")
    from resprisk.data.dataset import load_hand_scaler
    from resprisk.features.handcrafted import scale
    X = scale(hand, load_hand_scaler(ready))
    for name in ("b1_rf", "b1_xgb"):
        m = joblib.load(classical.model_path(ready, name))
        p = m.predict_proba(X)
        assert p.shape == (len(index), NUM_DISEASE)
        assert list(m.classes_) == list(range(NUM_DISEASE))
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
    z = _npz(ready, "B1_xgb_test")
    assert set(z) == NPZ_KEYS
    assert z["p_disease"].shape == (len(index), 5) and z["p_disease"].dtype == np.float32
    assert z["y_disease"].dtype == np.int32 and z["y_disease"].tolist() == index["label_index"].tolist()
    assert z["p_risk"].shape == (0, 3) and z["y_risk"].dtype == np.int32
    assert z["filepaths"].tolist() == index["filepath"].tolist()
    assert r["exp"] == "B1"


def test_b2_and_determinism(ready):
    r1 = classical.train_b2(ready)
    t = pd.read_csv(ready.resolve(ready.paths.results) / "table_b2.csv")
    assert list(t.columns) == classical.TABLE_B2_COLUMNS
    assert t["head"].tolist() == ["disease", "risk"]
    assert t.loc[0, ["test_qwk", "test_high_recall"]].isna().all()
    assert t.loc[1, ["test_qwk", "test_macro_auc"]].notna().all()
    d = _npz(ready, "B2_disease_test")
    k = _npz(ready, "B2_risk_test")
    assert set(d) == NPZ_KEYS and set(k) == NPZ_KEYS
    n = len(d["y_disease"])
    assert d["p_disease"].shape == (n, NUM_DISEASE) and d["p_risk"].shape == (0, NUM_RISK)
    assert k["p_risk"].shape == (n, NUM_RISK) and k["p_disease"].shape == (0, NUM_DISEASE)
    assert set(k["y_risk"].tolist()) <= {0, 1, 2}
    m = joblib.load(classical.model_path(ready, "b2_risk"))
    assert list(m.classes_) == [0, 1, 2]
    X, _, _, _ = classical.b2_data(ready)["test"]
    assert X.shape == (n, 13)
    np.testing.assert_allclose(m.predict_proba(X), k["p_risk"], rtol=1e-6)
    classical.train_b2(ready)
    d2, k2 = _npz(ready, "B2_disease_test"), _npz(ready, "B2_risk_test")
    np.testing.assert_array_equal(d["p_disease"], d2["p_disease"])
    np.testing.assert_array_equal(k["p_risk"], k2["p_risk"])
    assert r1["rows"][0]["head"] == "disease"


def test_b1_deterministic(ready):
    classical.train_b1(ready)
    a = _npz(ready, "B1_xgb_test")["p_disease"]
    classical.train_b1(ready)
    np.testing.assert_array_equal(a, _npz(ready, "B1_xgb_test")["p_disease"])


def test_fit_requires_every_class(fixture_cfg):
    X = np.random.default_rng(0).normal(size=(12, 3))
    with pytest.raises(ValueError, match="cover all"):
        classical.fit_classifier(classical.make_xgb(fixture_cfg), X, np.array([0, 1, 3] * 4), 5)


def test_dispatch_rejects_neural(fixture_cfg):
    with pytest.raises(ValueError):
        classical.main(fixture_cfg, exp="F")


def test_metrics():
    y = np.array([0, 1, 2, 2, 1, 0])
    p = np.eye(3)[[0, 2, 2, 1, 1, 0]].astype(np.float32) * 0.9 + 0.1 / 3
    m = classical.metrics(y, p, risk_head=True)
    pred = p.argmax(1)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["qwk"] == pytest.approx(cohen_kappa_score(y, pred, weights="quadratic"))
    assert m["high_recall"] == pytest.approx(0.5)
    assert 0 <= m["macro_auc"] <= 1
