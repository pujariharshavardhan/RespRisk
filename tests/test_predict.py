"""WP6: load_models / predict_one contract (2.5), in-memory audio path, temperature application."""
from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from resprisk.data.labels import DISEASE, NUM_CLIN, NUM_DISEASE, NUM_HAND, NUM_RISK, RISK
from resprisk.eval import predict as P
from tests.conftest import make_fixture_cfg
from tests.wp6_support import prepare_env

FORM = {"age": 52, "spo2": 94.5, "sex": "F", "smoking": "former", "pack_years": 12, "symptoms": ["cough", "dyspnoea"]}


@pytest.fixture(scope="module")
def env(fixture_base):
    cfg = make_fixture_cfg(fixture_base)
    prepare_env(cfg, neural=("F",), external=False)
    P.temperature_path(cfg, "F").unlink(missing_ok=True)
    return cfg, P.load_models(cfg)


def _wav(cfg):
    return cfg.resolve(cfg.paths.asthma_raw) / "Asthma" / "P101_1.wav"


def test_load_models_keys(env):
    cfg, models = env
    assert set(models) >= {"model_F", "explain_F", "hand_scaler", "clin_scaler", "temperature", "b2_disease", "b2_risk"}
    assert models["temperature"] is None
    assert set(models["explain_F"].output) >= {"disease", "risk", "attn_weights", "gate"}
    assert len(models["hand_scaler"]["mean"]) == NUM_HAND and len(models["clin_scaler"]["mean"]) == 3
    assert models["b2_disease"] is not None and hasattr(models["b2_risk"], "predict_proba")


def test_predict_one_contract(env):
    cfg, models = env
    out = P.predict_one(cfg, _wav(cfg), FORM, models=models)
    assert out["p_disease"].shape == (NUM_DISEASE,) and out["p_risk"].shape == (NUM_RISK,)
    assert np.isclose(out["p_disease"].sum(), 1, atol=1e-4) and np.isclose(out["p_risk"].sum(), 1, atol=1e-4)
    assert out["disease"] in DISEASE and out["disease"] == DISEASE[int(out["p_disease"].argmax())]
    assert out["disease_display"][0].isupper() and out["risk"] in RISK and out["risk_display"] in ("Low", "Moderate", "High")
    assert out["gate"].shape == (3,) and np.isclose(out["gate"].sum(), 1, atol=1e-4)
    assert out["attn"].shape == (15,) and np.isclose(out["attn"].sum(), 1, atol=1e-4)
    assert out["mel"].shape == (128, 251) and out["hand"].shape == (NUM_HAND,) and out["clin"].shape == (NUM_CLIN,)
    assert out["clin"][3] == 0.0 and out["clin"][5] == 1.0 and out["clin"][7] == 1.0     # sex F, former, cough
    assert out["temperature_applied"] is False


def test_in_memory_array_matches_file_path(env):
    cfg, models = env
    data, sr = sf.read(str(_wav(cfg)), dtype="float32", always_2d=False)
    a = P.predict_one(cfg, _wav(cfg), FORM, models=models)
    b = P.predict_one(cfg, (data, sr), FORM, models=models)
    c = P.predict_one(cfg, {"wave": data, "sr": sr}, FORM, models=models)
    np.testing.assert_allclose(a["p_disease"], b["p_disease"], atol=1e-6)
    np.testing.assert_allclose(a["p_risk"], c["p_risk"], atol=1e-6)
    np.testing.assert_allclose(a["mel"], b["mel"], atol=1e-6)
    with pytest.raises(TypeError):
        P.predict_one(cfg, 12345, FORM, models=models)


def test_form_validation_before_model(env):
    cfg, models = env
    from resprisk.clinical.encode import FormError

    with pytest.raises(FormError):
        P.predict_one(cfg, _wav(cfg), {**FORM, "age": 400}, models=models)


def test_temperature_applied(env):
    cfg, models = env
    base = P.predict_one(cfg, _wav(cfg), FORM, models=models)
    m1 = {**models, "temperature": {"disease": 1.0, "risk": 1.0}}
    same = P.predict_one(cfg, _wav(cfg), FORM, models=m1)
    np.testing.assert_allclose(same["p_disease"], base["p_disease"], atol=1e-6)      # T = 1 is a no-op
    m2 = {**models, "temperature": {"disease": 3.0, "risk": 0.5}}
    hot = P.predict_one(cfg, _wav(cfg), FORM, models=m2)
    assert hot["temperature_applied"]
    assert hot["p_disease"].max() < base["p_disease"].max() + 1e-6                      # flatter
    assert hot["p_risk"].max() >= base["p_risk"].max() - 1e-6                           # sharper
    assert hot["disease"] == base["disease"]                                            # argmax unchanged
    off = P.predict_one(cfg, _wav(cfg), FORM, models=m2, apply_temperature=False)
    np.testing.assert_allclose(off["p_disease"], base["p_disease"], atol=1e-6)
    # the saved file is picked up by load_models
    P.temperature_path(cfg, "F").write_text(json.dumps({"disease": 2.0, "risk": 2.0}))
    try:
        assert P.load_temperature(cfg, "F") == {"disease": 2.0, "risk": 2.0}
    finally:
        P.temperature_path(cfg, "F").unlink()


def test_apply_temperature_math():
    p = np.array([[0.7, 0.2, 0.1]])
    np.testing.assert_allclose(P.apply_temperature(p, 1.0), p, atol=1e-7)
    np.testing.assert_allclose(P.apply_temperature(p, None), p, atol=1e-7)
    z = np.log(p) / 2.0
    expected = np.exp(z) / np.exp(z).sum()
    np.testing.assert_allclose(P.apply_temperature(p, 2.0), expected, atol=1e-6)
