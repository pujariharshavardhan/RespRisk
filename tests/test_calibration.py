"""WP6: temperature scaling, ECE, Brier (AC-5.5): T > 1 on over-confident logits, ECE drops, T = 1 no-op."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from resprisk.eval import calibration as C
from resprisk.eval import predict as pred_mod
from resprisk.eval import run as ev
from tests.conftest import make_fixture_cfg
from tests.wp6_support import prepare_env


def _overconfident(seed=0, n=600, k=4, scale=4.0):
    """Logits whose argmax is right ~65 % of the time but whose confidence is far higher (over-confident)."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, size=n)
    z = rng.standard_normal((n, k))
    z[np.arange(n), y] += 0.9                      # modest signal ...
    return z * scale, y                            # ... blown up: over-confident


def test_grid_values():
    g = C.grid_values([0.5, 5.0, 0.01])
    assert g[0] == 0.5 and g[-1] == 5.0 and len(g) == 451 and np.allclose(np.diff(g), 0.01)


def test_temperature_above_one_and_ece_drops():
    logits, y = _overconfident()
    fit = C.fit_temperature(logits, y, [0.5, 5.0, 0.01])
    T = fit["temperature"]
    assert T > 1.0 and fit["nll"] < fit["nll_at_1"]
    p0, p1 = C.softmax(logits), C.scale_logits(logits, T)
    assert C.ece(p1, y, 15) < C.ece(p0, y, 15)
    assert C.brier(p1, y) < C.brier(p0, y)
    np.testing.assert_allclose(pred_mod.apply_temperature(p0, T), p1, atol=1e-5)   # same thing via probabilities


def test_temperature_one_is_noop_and_underconfident_gets_below_one():
    logits, y = _overconfident(scale=1.0)
    p = C.softmax(logits)
    np.testing.assert_allclose(C.scale_logits(logits, 1.0), p, atol=1e-12)
    np.testing.assert_allclose(pred_mod.apply_temperature(p, 1.0), p, atol=1e-7)
    assert C.ece(pred_mod.apply_temperature(p, 1.0), y, 15) == pytest.approx(C.ece(p, y, 15), abs=1e-6)
    under, y2 = _overconfident(seed=1, scale=0.3)
    assert C.fit_temperature(under, y2, [0.5, 5.0, 0.01])["temperature"] < 1.0


def test_ece_and_brier_by_hand():
    p = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.55, 0.45]])
    y = np.array([0, 1, 0, 1])
    # 2 bins: [0,0.5] empty, (0.5,1] all four: conf mean 0.7125, acc 0.5 -> ECE 0.2125
    assert C.ece(p, y, 2) == pytest.approx(0.2125)
    assert C.ece(np.array([[1.0, 0.0]]), np.array([0]), 15) == pytest.approx(0.0)
    onehot = np.eye(2)[y]
    assert C.brier(p, y) == pytest.approx(((p - onehot) ** 2).sum(axis=1).mean())
    rel = C.reliability(p, y, 2)
    assert list(rel.columns) == ["lo", "hi", "count", "confidence", "accuracy"] and rel["count"].tolist() == [0, 4]


@pytest.fixture(scope="module")
def env(fixture_base):
    cfg = make_fixture_cfg(fixture_base)
    prepare_env(cfg, neural=("B3", "F"), external=False)
    ev.build_preds(cfg, exps=["B3", "F"])
    return cfg


def test_calibrate_run_files(env):
    df = C.run(env)
    assert list(df.columns) == C.COLUMNS
    assert set(zip(df["exp"], df["head"])) == {("B3", "disease"), ("F", "disease"), ("F", "risk")}
    assert ((df["temperature"] >= 0.5) & (df["temperature"] <= 5.0)).all()
    assert df[["ece_before", "ece_after", "brier_before", "brier_after"]].notna().all().all()
    res = env.resolve(env.paths.results)
    assert pd.read_csv(res / "table_calibration.csv").shape[0] == 3
    for name in ("fig_reliability_B3_disease.png", "fig_reliability_F_disease.png", "fig_reliability_F_risk.png"):
        assert (res / name).is_file()
    tf_ = json.loads(pred_mod.temperature_path(env, "F").read_text())
    assert set(tf_) == {"disease", "risk"}
    tb3 = json.loads(pred_mod.temperature_path(env, "B3").read_text())
    assert set(tb3) == {"disease"}
    assert pred_mod.load_models(env)["temperature"] == tf_
    for exp in ("B3", "F"):
        pred_mod.temperature_path(env, exp).unlink()
