"""WP6: metrics vs sklearn on hand fixtures (AC-5.2)."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)

from resprisk.data.labels import DISEASE, RISK
from resprisk.eval import metrics as M


@pytest.fixture
def three_class():
    rng = np.random.default_rng(3)
    y = np.array([0, 1, 2] * 10)
    p = rng.random((30, 3))
    p[np.arange(30), y] += 0.6
    p /= p.sum(axis=1, keepdims=True)
    return y, p


def test_risk_metrics_match_sklearn(three_class):
    y, p = three_class
    pred = p.argmax(axis=1)
    out = M.risk_metrics(y, p)
    assert out["accuracy"] == pytest.approx(accuracy_score(y, pred))
    assert out["macro_f1"] == pytest.approx(f1_score(y, pred, average="macro"))
    assert out["qwk"] == pytest.approx(cohen_kappa_score(y, pred, weights="quadratic"))
    assert out["macro_auc"] == pytest.approx(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    assert out["high_recall"] == pytest.approx(recall_score(y == 2, pred == 2))
    assert out["classes_present"] == [0, 1, 2] and not out["auc_restricted"]


def test_disease_metrics_match_sklearn():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 5, size=60)
    p = rng.random((60, 5))
    p[np.arange(60), y] += 0.5
    p /= p.sum(axis=1, keepdims=True)
    pred = p.argmax(axis=1)
    out = M.disease_metrics(y, p)
    assert out["accuracy"] == pytest.approx(accuracy_score(y, pred))
    assert out["macro_precision"] == pytest.approx(precision_score(y, pred, average="macro", zero_division=0))
    assert out["macro_recall"] == pytest.approx(recall_score(y, pred, average="macro", zero_division=0))
    assert out["macro_f1"] == pytest.approx(f1_score(y, pred, average="macro", zero_division=0))
    assert out["mcc"] == pytest.approx(matthews_corrcoef(y, pred))
    assert out["macro_auc"] == pytest.approx(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    assert set(out) >= {"accuracy", "macro_precision", "macro_recall", "macro_f1", "mcc", "macro_auc"}


def test_absent_class_restricts_auc_and_present_only_macro():
    rng = np.random.default_rng(1)
    y = np.array([0, 0, 2, 2, 3, 3, 3, 0])            # classes 1 and 4 absent
    p = rng.random((8, 5))
    p[np.arange(8), y] += 1.0
    p /= p.sum(axis=1, keepdims=True)
    out = M.disease_metrics(y, p)
    assert out["classes_present"] == [0, 2, 3] and out["auc_restricted"]
    expected = np.mean([roc_auc_score((y == c).astype(int), p[:, c]) for c in (0, 2, 3)])
    assert out["macro_auc"] == pytest.approx(expected)
    pred = p.argmax(axis=1)
    full = M.disease_metrics(y, p)["macro_f1"]
    present = M.disease_metrics(y, p, present_only=True)["macro_f1"]
    assert full == pytest.approx(f1_score(y, pred, labels=list(range(5)), average="macro", zero_division=0))
    assert present == pytest.approx(f1_score(y, pred, labels=[0, 2, 3], average="macro", zero_division=0))
    assert present >= full


def test_high_recall_nan_without_high_rows():
    y = np.array([0, 1, 0, 1])
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.6, 0.3, 0.1], [0.2, 0.7, 0.1]])
    out = M.risk_metrics(y, p)
    assert np.isnan(out["high_recall"]) and out["accuracy"] == 1.0
    assert out["classes_present"] == [0, 1]


def test_per_class_table(three_class):
    y, p = three_class
    df = M.per_class(y, p, RISK)
    assert list(df.columns) == ["class", "precision", "recall", "f1", "support", "auc"]
    assert list(df["class"]) == RISK and df["support"].sum() == 30
    pred = p.argmax(axis=1)
    np.testing.assert_allclose(df["f1"], f1_score(y, pred, average=None), atol=1e-12)
    np.testing.assert_allclose(df["auc"], [roc_auc_score((y == c).astype(int), p[:, c]) for c in range(3)])
    df5 = M.per_class(np.array([0, 1, 2, 3, 4]), np.eye(5))
    assert list(df5["class"]) == DISEASE
    with pytest.raises(ValueError):
        M.per_class(y, p, ["a", "b"])
