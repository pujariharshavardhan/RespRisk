"""WP7: SHAP over the 83-d tabular vector (AC-6.4, F14): shapes, names, speed, global files, waterfalls, B2."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from resprisk.clinical.encode import CLINICAL_NAMES
from resprisk.data import labels
from resprisk.explain import common, shap_tabular as st
from resprisk.features.handcrafted import FEATURE_NAMES
from tests.wp7_support import f_cfg, fresh_f, synthetic_data


@pytest.fixture(scope="module")
def cfg(fixture_base):
    return f_cfg(fixture_base, "F")


@pytest.fixture(scope="module")
def models(cfg):
    m = fresh_f(cfg, seed=7)
    rng = np.random.default_rng(1)
    m["shap_background"] = rng.standard_normal((cfg.explain.shap_background_k, 83)).astype(np.float32)
    return m


@pytest.fixture(scope="module")
def data(cfg):
    return synthetic_data(cfg, n=8, seed=8)


def test_tabular_submodel_matches_full_forward(models, data):
    model = models["model_F"]
    full = common.batched_call(model, common.model_inputs(data))
    ctx = np.stack([st.acoustic_context(model, m) for m in data["mel"]])
    for i in range(len(data["y"])):
        probs = st.head_probs(model, ctx[i], np.concatenate([data["hand"][i], data["clin"][i]])[None])
        np.testing.assert_allclose(probs["disease"][0], full["disease"][i], atol=1e-5)
        np.testing.assert_allclose(probs["risk"][0], full["risk"][i], atol=1e-5)
    f = st.make_f(model, data["mel"][0], 3)
    X2 = np.concatenate([data["hand"][:2], data["clin"][:2]], axis=1)
    out = f(X2)
    assert out.shape == (2, 2)
    probs2 = st.head_probs(model, ctx[0], X2)
    np.testing.assert_allclose(out[:, 0], probs2["disease"][:, 3], atol=1e-6)
    np.testing.assert_allclose(out[:, 1], probs2["risk"][:, st.HIGH], atol=1e-6)
    np.testing.assert_allclose(out[0], [full["disease"][0, 3], full["risk"][0, st.HIGH]], atol=1e-5)


def test_explain_one_shapes_names_and_latency(cfg, models, data):
    pred_inputs = {"mel": data["mel"][0], "hand_scaled": data["hand"][0], "clin_scaled": data["clin"][0]}
    t0 = time.time()
    res = st.explain_one(cfg, models, pred_inputs, target="disease", nsamples=128)
    seconds = time.time() - t0
    assert res["names"] == list(FEATURE_NAMES) + list(CLINICAL_NAMES) and len(res["names"]) == 83
    assert res["values"].shape == (83,) and np.isfinite(res["values"]).all()
    assert isinstance(res["base_value"], float) and len(res["top"]) == 8
    assert all(isinstance(n, str) and isinstance(v, float) for n, v in res["top"])
    assert abs(res["top"][0][1]) >= abs(res["top"][-1][1])
    assert res["target"] == "disease" and 0 <= res["class_index"] < labels.NUM_DISEASE and res["nsamples"] == 128
    # local accuracy: base + sum(values) ~ P(predicted class)
    assert res["base_value"] + res["values"].sum() == pytest.approx(res["prob"], abs=0.05)
    assert seconds < 5.0, f"explain_one took {seconds:.1f}s for nsamples=128"
    risk = st.explain_one(cfg, models, {"mel": data["mel"][0], "hand": data["hand"][0], "clin": data["clin"][0]}, target="risk", nsamples=32)
    assert risk["class_index"] == st.HIGH and risk["class_name"] == "High" and risk["values"].shape == (83,)
    with pytest.raises(ValueError):
        st.explain_one(cfg, models, pred_inputs, target="both")
    with pytest.raises(ValueError):
        st.explain_one(cfg, models, {"mel": data["mel"][0]}, target="disease")


def test_run_global_files_and_waterfalls(cfg, models, data, tmp_path):
    preds = common.predict_split(cfg, models, data)
    # tiny B2 stand-ins so the TreeExplainer figures are exercised (random labels, 5 trees)
    from xgboost import XGBClassifier

    rng = np.random.default_rng(2)
    X = rng.standard_normal((40, 13)).astype(np.float32)
    models["b2_disease"] = XGBClassifier(n_estimators=5, max_depth=2, random_state=0).fit(X, rng.integers(0, 5, 40))
    models["b2_risk"] = XGBClassifier(n_estimators=5, max_depth=2, random_state=0).fit(X, rng.integers(0, 3, 40))
    files = st.run_global(cfg, models, split="test", data=data, preds=preds, out_dir=tmp_path, max_samples=4, nsamples=32)
    assert files["n"] == 4 and files["nsamples"] == 32
    for name in ("fig_shap_global_disease.png", "fig_shap_global_risk.png", "shap_top_features.csv",
                 "fig_shap_waterfall_0.png", "fig_shap_waterfall_1.png", "fig_shap_waterfall_2.png",
                 "fig_shap_b2_disease.png", "fig_shap_b2_risk.png", "shap_values_test.npz"):
        assert (tmp_path / name).is_file(), name
    assert len(files["waterfalls"]) == cfg.explain.shap_waterfalls
    df = pd.read_csv(tmp_path / "shap_top_features.csv")
    assert df.columns.tolist() == ["target", "rank", "feature", "mean_abs_shap"]
    assert set(df["target"]) == {"disease", "risk"} and len(df) == 2 * 83
    assert set(df["feature"]) == set(FEATURE_NAMES) | set(CLINICAL_NAMES)
    assert (df.groupby("target")["rank"].apply(lambda r: r.tolist() == list(range(1, 84)))).all()
    with np.load(tmp_path / "shap_values_test.npz", allow_pickle=True) as z:
        assert z["values"].shape == (4, 83, 2) and list(z["names"]) == common.tabular_names()
    assert len(files["top"]["disease"]) == 8


def test_waterfall_row_selection():
    pred = np.array([1, 2, 0, 2, 2, 0])
    true = np.array([0, 0, 0, 0, 0, 0])
    sel = st._select_waterfall_rows(pred, true, 6, 3)
    assert sel == [(1, "High"), (3, "High"), (2, "Low")]
    # no predicted High -> fall back to true tiers, then any row
    sel2 = st._select_waterfall_rows(np.ones(4, int), np.array([2, 0, 0, 0]), 4, 3)
    assert sel2 == [(0, "High"), (1, "Low"), (2, "any")]
    assert st._select_waterfall_rows(None, None, 2, 3) == [(0, "any"), (1, "any")]


def test_b2_shap_shape(models):
    sv = st.b2_shap(models["b2_disease"], np.zeros((3, 13), np.float32))
    assert sv.shape == (3, 13, 5)


def test_background_saved_and_reloaded(cfg, models, tmp_path, monkeypatch):
    path = tmp_path / "models" / st.BACKGROUND_FILE
    monkeypatch.setattr(st, "background_path", lambda c: path)
    bg = models.pop("shap_background")
    path.parent.mkdir(parents=True)
    np.savez(path, background=bg)
    got = st.get_background(cfg, models)
    np.testing.assert_array_equal(got, bg)
    assert "shap_background" in models
