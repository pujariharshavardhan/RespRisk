"""WP5: experiment registry (AC-4.6, contract 2.4, AC-5.7/F9 frozen head)."""
from __future__ import annotations

import numpy as np
import pytest
from tensorflow import keras

from resprisk import config
from resprisk.models import registry
from tests.conftest import REPO_ROOT

EXPECTED = {
    # exp: (inputs, outputs, has attn, has gate)
    "B3": (["mel", "hand"], ["disease"], True, False),
    "A1": (["mel"], ["disease"], True, False),
    "A2": (["hand"], ["disease"], False, False),
    "A3": (["mel", "hand"], ["disease"], False, False),
    "A4": (["mel", "hand"], ["disease"], False, False),
    "A5": (["mel", "hand", "clin"], ["disease"], True, True),
    "A6": (["mel", "hand", "clin"], ["risk"], True, True),
    "A7": (["mel", "hand", "clin"], ["disease", "risk"], True, False),
    "F": (["mel", "hand", "clin"], ["disease", "risk"], True, True),
    "F_l05": (["mel", "hand", "clin"], ["disease", "risk"], True, True),
    "F_l20": (["mel", "hand", "clin"], ["disease", "risk"], True, True),
    "F_md": (["mel", "hand", "clin"], ["disease", "risk"], True, True),
}


def _cfg(exp):
    return config.load(REPO_ROOT / "config.yaml", exp=exp, quick=True)


def _data(keys, n=2, seed=0):
    rng = np.random.default_rng(seed)
    shapes = {"mel": (n, 128, 251, 1), "hand": (n, 70), "clin": (n, 13)}
    return {k: rng.standard_normal(shapes[k]).astype(np.float32) for k in keys}


@pytest.mark.parametrize("exp", list(EXPECTED))
def test_build_inputs_outputs_param_bands(exp):
    inputs, outputs, has_attn, has_gate = EXPECTED[exp]
    cfg = _cfg(exp)
    m = registry.build(cfg)
    assert registry.input_names(m) == inputs
    assert registry.output_names(m) == outputs
    lo, hi = registry.PARAM_BANDS[exp]
    assert lo <= m.count_params() <= hi, (exp, m.count_params())
    out = m(_data(inputs), training=False)
    assert isinstance(out, dict) and list(out) == outputs
    for h, width in (("disease", 5), ("risk", 3)):
        if h in outputs:
            assert tuple(out[h].shape) == (2, width)
            np.testing.assert_allclose(np.sum(np.asarray(out[h]), axis=1), 1.0, atol=1e-5)
    names = {l.name for l in m.layers}
    assert ("attn_context" in names) == has_attn
    assert ("gate" in names) == has_gate
    assert "fusion" in names
    spec = registry.exp_spec(cfg)
    assert spec["lambda_risk"] == {"F_l05": 0.5, "F_l20": 2.0}.get(exp, 1.0)


def test_a1_refuses_hand():
    m = registry.build(_cfg("A1"))
    x = _data(["mel", "hand"])
    with pytest.raises(ValueError, match="unexpected \\['hand'\\]"):
        registry.validate_inputs(m, x)
    with pytest.raises(ValueError, match="missing"):
        registry.validate_inputs(m, {})
    with pytest.warns(UserWarning):              # Keras itself only warns and drops the key
        m(x, training=False)
    assert list(registry.validate_inputs(m, {"mel": x["mel"]})) == ["mel"]


def test_explain_model_exposes_attention_and_gate():
    cfg = _cfg("F")
    m = registry.build(cfg)
    xm = registry.explain_model(m)
    assert registry.output_names(xm) == ["disease", "risk", "attn_weights", "gate"]
    assert xm.count_params() == m.count_params()                 # no new weights
    x = _data(["mel", "hand", "clin"], n=3)
    out = xm(x, training=False)
    assert tuple(out["attn_weights"].shape) == (3, 15) and tuple(out["gate"].shape) == (3, 3)
    np.testing.assert_allclose(np.sum(np.asarray(out["attn_weights"]), axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.sum(np.asarray(out["gate"]), axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out["disease"]), np.asarray(m(x, training=False)["disease"]), atol=1e-6)
    assert registry.output_names(registry.explain_model(registry.build(_cfg("B3")))) == ["disease", "attn_weights"]
    assert registry.output_names(registry.explain_model(registry.build(_cfg("A3")))) == ["disease"]
    assert registry.output_names(registry.explain_model(registry.build(_cfg("A7")))) == ["disease", "risk", "attn_weights"]


def test_save_load_roundtrip_with_custom_objects(tmp_path):
    cfg = _cfg("F")
    m = registry.build(cfg)
    x = _data(["mel", "hand", "clin"])
    before = registry.explain_model(m)(x, training=False)
    path = tmp_path / "F.keras"
    m.save(path)
    loaded = keras.models.load_model(path, custom_objects=registry.CUSTOM_OBJECTS, compile=False)
    after = registry.explain_model(loaded)(x, training=False)
    for k in ("disease", "risk", "attn_weights", "gate"):
        np.testing.assert_allclose(np.asarray(before[k]), np.asarray(after[k]), atol=1e-5)
    for name in ("conv_block4", "seq_reshape", "bilstm", "attn_context", "hand_embed", "clin_embed", "gate", "fusion",
                 "disease", "risk"):
        assert loaded.get_layer(name) is not None


def test_build_frozen_head_trains_one_step():
    cfg = _cfg("F")
    fh = registry.build_frozen_head(cfg)
    assert registry.input_names(fh) == ["emb", "clin"] and registry.output_names(fh) == ["disease", "risk"]
    assert tuple(fh.input["emb"].shape[1:]) == (384,) and registry.embedding_width(cfg) == 384
    assert fh.get_layer("clin_embed") is not None and fh.get_layer("gate").n_branches == 3
    assert fh.count_params() < 150_000
    rng = np.random.default_rng(0)
    n = 32
    x = {"emb": rng.standard_normal((n, 384)).astype(np.float32), "clin": rng.standard_normal((n, 13)).astype(np.float32)}
    y = {"disease": keras.utils.to_categorical(rng.integers(0, 5, n), 5),
         "risk": keras.utils.to_categorical(rng.integers(0, 3, n), 3)}
    fh.compile(optimizer=keras.optimizers.Adam(1e-3), loss={"disease": "categorical_crossentropy",
                                                            "risk": "categorical_crossentropy"})
    w0 = np.asarray(fh.get_layer("disease").kernel).copy()
    hist = fh.fit(x, y, batch_size=16, epochs=1, verbose=0)
    assert np.isfinite(hist.history["loss"][0])
    assert not np.allclose(w0, np.asarray(fh.get_layer("disease").kernel))
    out = fh(x, training=False)
    np.testing.assert_allclose(np.sum(np.asarray(out["risk"]), axis=1), 1.0, atol=1e-5)


def test_exp_spec_errors():
    cfg = _cfg("B1")
    with pytest.raises(ValueError, match="classical"):
        registry.build(cfg)
    cfg = _cfg("F")
    cfg.exp = None
    with pytest.raises(ValueError):
        registry.exp_spec(cfg)
