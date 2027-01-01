"""WP4: the 13-d clinical vector, its scaler and the app form helper (spec AC-3.3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from resprisk import config
from resprisk.clinical import encode as enc
from resprisk.data import labels


@pytest.fixture(scope="module")
def cfg():
    return config.load()


def frame():
    return pd.DataFrame({
        "age": [30, 50, 70, 90], "spo2": [98.0, 95.0, 90.0, 85.0], "pack_years": [0.0, 10.0, 30.0, 100.0],
        "sex": ["F", "M", "M", "F"], "smoking": ["never", "former", "current", "current"],
        "cough": [1, 0, 0, 0], "wheeze": [0, 1, 0, 0], "dyspnoea": [0, 0, 1, 0], "fever": [0, 0, 0, 1],
        "chest_pain": [0, 0, 0, 1], "sputum": [1, 1, 1, 1], "split": ["train", "train", "val", "val"]})


def test_names_exact():
    assert enc.CLINICAL_NAMES == ["age_z", "spo2_z", "pack_years_z", "sex_m", "smoking_never", "smoking_former",
                                  "smoking_current", "cough", "wheeze", "dyspnoea", "fever", "chest_pain", "sputum"]
    assert labels.CLINICAL_NAMES == enc.CLINICAL_NAMES and len(enc.CLINICAL_NAMES) == labels.NUM_CLIN


def test_scaler_from_train_rows_only():
    df = frame()
    train = df[df["split"] == "train"]
    s = enc.fit_scaler(train)
    assert s["names"] == ["age", "spo2", "pack_years"]
    assert s["mean"] == pytest.approx([40.0, 96.5, 5.0])
    assert s["std"] == pytest.approx([10.0, 1.5, 5.0])
    s_all = enc.fit_scaler(df)
    assert s_all["mean"] != s["mean"]


def test_encode_order_and_values():
    df = frame()
    s = enc.fit_scaler(df[df["split"] == "train"])
    X = enc.encode(df, s)
    assert X.shape == (4, 13) and X.dtype == np.float32
    assert X[0, :3] == pytest.approx([-1.0, 1.0, -1.0])
    assert X[2, :3] == pytest.approx([3.0, -13 / 3, 5.0])
    assert X[:, 3].tolist() == [0, 1, 1, 0]
    assert X[:, 4:7].tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]]
    assert X[:, 7:].tolist() == [[1, 0, 0, 0, 0, 1], [0, 1, 0, 0, 0, 1], [0, 0, 1, 0, 0, 1], [0, 0, 0, 1, 1, 1]]
    one = enc.encode(df.iloc[1], s)                 # a Series is one row
    assert np.array_equal(one, X[1:2])


def test_zero_variance_floor():
    df = frame()
    df["age"] = 50
    s = enc.fit_scaler(df)
    assert s["std"][0] == 1.0
    assert np.isfinite(enc.encode(df, s)).all()


def test_save_load_roundtrip(tmp_path):
    s = enc.fit_scaler(frame())
    p = enc.save_scaler(s, tmp_path / "m" / "clin_scaler.json")
    back = enc.load_scaler(p)
    assert back["names"] == s["names"]
    assert back["mean"] == pytest.approx(s["mean"]) and back["std"] == pytest.approx(s["std"])


def test_scaler_path(cfg):
    assert enc.scaler_path(cfg).name == "clin_scaler.json"
    assert enc.scaler_path(cfg).parent == cfg.resolve(cfg.paths.models)


def test_form_to_row_valid(cfg):
    r = enc.form_to_row({"age": "64", "spo2": "93.5", "sex": "male", "smoking": "former", "pack_years": "22",
                         "symptoms": ["dyspnoea", "fever"], "cough": "on"}, cfg)
    assert r.shape == (1, 11)
    assert r.iloc[0]["sex"] == "M" and r.iloc[0]["age"] == 64.0
    assert r.iloc[0][["cough", "dyspnoea", "fever", "wheeze"]].tolist() == [1, 1, 1, 0]
    X = enc.encode(r, enc.fit_scaler(frame()))
    assert X.shape == (1, 13)
    r2 = enc.form_to_row({"age": 30, "spo2": 98, "sex": "F", "smoking": "never"}, cfg)   # pack-years default 0
    assert r2.iloc[0]["pack_years"] == 0.0


@pytest.mark.parametrize("form,bad", [
    ({"age": 0, "spo2": 98, "sex": "F", "smoking": "never"}, "age"),
    ({"age": 101, "spo2": 98, "sex": "F", "smoking": "never"}, "age"),
    ({"age": 40, "spo2": 69, "sex": "F", "smoking": "never"}, "spo2"),
    ({"age": 40, "spo2": "abc", "sex": "F", "smoking": "never"}, "spo2"),
    ({"age": 40, "spo2": 98, "sex": "F", "smoking": "current", "pack_years": 151}, "pack_years"),
    ({"age": 40, "spo2": 98, "sex": "F", "smoking": "never", "pack_years": 5}, "pack_years"),
    ({"age": 40, "spo2": 98, "sex": "X", "smoking": "never"}, "sex"),
    ({"age": 40, "spo2": 98, "sex": "F", "smoking": "sometimes"}, "smoking"),
    ({"age": 40, "spo2": 98, "sex": "F", "smoking": "never", "symptoms": "cough,headache"}, "symptoms"),
    ({"spo2": 98, "sex": "F", "smoking": "never"}, "age"),
])
def test_form_to_row_rejects(cfg, form, bad):
    with pytest.raises(enc.FormError) as exc:
        enc.form_to_row(form, cfg)
    assert bad in exc.value.errors
    assert isinstance(exc.value, ValueError)
