"""Helpers shared by the WP7 tests (explainability). Owner: WP7.

* ``fresh_f(cfg, seed)``      - a freshly built, seeded F model (no training) + its models dict for the explain code.
* ``synthetic_data(cfg, n)``  - a contract-shaped inputs dict (``mel, hand, clin, y, risk, index, split``) with a bright
                                patch per class so Grad-CAM / SHAP tests do not need caches or trained models.
* ``toy_cam_model()``         - a tiny model with input ``mel`` and a Conv2D named ``conv_block4`` whose weights are fixed
                                positive, so its Grad-CAM must light up where the input is bright (deterministic check).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from tensorflow import keras

from resprisk import config
from resprisk.data import labels
from resprisk.models import registry
from tests.conftest import REPO_ROOT, fixture_overrides

N_MELS, N_FRAMES = 128, 251


def f_cfg(base, exp="F"):
    return config.load(REPO_ROOT / "config.yaml", exp=exp, quick=True, overrides=fixture_overrides(base))


def fresh_f(cfg, seed: int = 0) -> dict:
    keras.utils.set_random_seed(seed)
    model = registry.build(cfg)
    return {"model_F": model, "explain_F": registry.explain_model(model), "exp": "F",
            "hand_scaler": None, "clin_scaler": None, "b2_disease": None, "b2_risk": None}


def synthetic_mel(rng: np.random.Generator, bins: tuple[int, int], frames: tuple[int, int]) -> np.ndarray:
    mel = rng.normal(0.0, 0.3, (N_MELS, N_FRAMES)).astype(np.float32)
    mel[bins[0]:bins[1], frames[0]:frames[1]] += 3.0
    return mel


def synthetic_data(cfg, n: int = 10, seed: int = 0, split: str = "test") -> dict:
    rng = np.random.default_rng(seed)
    y = np.arange(n) % labels.NUM_DISEASE
    mel = np.stack([synthetic_mel(rng, (10 + 20 * int(c), 30 + 20 * int(c)), (40, 120)) for c in y])
    hand = rng.standard_normal((n, labels.NUM_HAND)).astype(np.float32)
    clin = rng.standard_normal((n, labels.NUM_CLIN)).astype(np.float32)
    risk = rng.integers(0, labels.NUM_RISK, size=n)
    index = pd.DataFrame({"filepath": [f"synthetic/{labels.DISEASE[c]}_{i}.wav" for i, c in enumerate(y)],
                          "label": [labels.DISEASE[c] for c in y], "label_index": y,
                          "patient_id": [f"P{i}" for i in range(n)], "row": np.arange(n),
                          "recording_id": [f"rec{i}" for i in range(n)], "window": 0})
    return {"mel": mel, "hand": hand, "clin": clin, "y": y, "risk": risk, "index": index, "split": split}


def toy_cam_model() -> keras.Model:
    """``mel (128,251,1)`` -> Conv2D(4, 3x3, ones, relu) named conv_block4 -> GAP -> Dense 5 softmax ``disease``."""
    inp = keras.Input(shape=(N_MELS, N_FRAMES, 1), name="mel")
    x = keras.layers.Conv2D(4, 3, padding="same", activation="relu", name="conv_block4",
                            kernel_initializer="ones", bias_initializer="zeros")(inp)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    out = keras.layers.Dense(labels.NUM_DISEASE, activation="softmax", name="disease",
                             kernel_initializer=keras.initializers.Constant(0.1), bias_initializer="zeros")(x)
    model = keras.Model(inputs={"mel": inp}, outputs={"disease": out}, name="toy_cam")
    # make class 0 the one that grows with activation: positive weights for class 0, negative for the rest
    w, b = model.get_layer("disease").get_weights()
    w[:] = -0.5
    w[:, 0] = 1.0
    model.get_layer("disease").set_weights([w, b])
    return model
