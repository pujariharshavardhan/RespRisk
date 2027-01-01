"""Evaluation metrics (spec AC-5.2, contract 2.5). Owner: WP6. No TensorFlow import.

::

    from resprisk.eval import metrics
    metrics.disease_metrics(y, p)          # {accuracy, macro_precision, macro_recall, macro_f1, mcc, macro_auc}
    metrics.risk_metrics(y, p)             # {accuracy, macro_f1, qwk, high_recall, macro_auc}
    metrics.per_class(y, p, names)         # DataFrame: class, precision, recall, f1, support, auc

``y`` are integer class ids in label order (``resprisk.data.labels``), ``p`` is ``(n, k)`` probabilities
with ``k`` columns in the same order. Macro averages run over **all** ``k`` classes (absent classes count
as zero for precision / recall / F1, like sklearn with ``labels=range(k)``), except ``macro_auc``, which is
one-vs-rest over the classes **present** in ``y`` (a class with no positives or no negatives has no ROC
curve); ``classes_present`` and ``auc_restricted`` say when that happened (external test, AC-5.6).
``present_only=True`` restricts every macro average to the present classes (used by ``external``).
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)

from resprisk.data.labels import DISEASE, NUM_DISEASE, NUM_RISK, RISK

HIGH_RISK = RISK.index("high")


def _check(y, p) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"p must be (n, k), got {p.shape}")
    if len(y) != len(p):
        raise ValueError(f"y has {len(y)} rows, p has {len(p)}")
    return y, p


def present_classes(y: np.ndarray, k: int) -> list[int]:
    return [c for c in range(int(k)) if (np.asarray(y) == c).any()]


def macro_auc(y, p, classes: Optional[Iterable[int]] = None) -> float:
    """One-vs-rest macro AUC over the classes that have both positives and negatives in ``y``."""
    y, p = _check(y, p)
    classes = list(classes) if classes is not None else list(range(p.shape[1]))
    aucs = []
    for c in classes:
        pos = (y == c).astype(int)
        if 0 < pos.sum() < len(y):
            aucs.append(roc_auc_score(pos, p[:, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


def per_class_auc(y, p, k: int) -> list[float]:
    y, p = _check(y, p)
    out = []
    for c in range(int(k)):
        pos = (y == c).astype(int)
        out.append(float(roc_auc_score(pos, p[:, c])) if 0 < pos.sum() < len(y) else float("nan"))
    return out


def disease_metrics(y, p, present_only: bool = False) -> dict:
    y, p = _check(y, p)
    k = p.shape[1]
    labels = present_classes(y, k) if present_only else list(range(k))
    pred = p.argmax(axis=1)
    kw = dict(labels=labels, average="macro", zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y, pred)) if len(y) else float("nan"),
        "macro_precision": float(precision_score(y, pred, **kw)) if len(y) else float("nan"),
        "macro_recall": float(recall_score(y, pred, **kw)) if len(y) else float("nan"),
        "macro_f1": float(f1_score(y, pred, **kw)) if len(y) else float("nan"),
        "mcc": float(matthews_corrcoef(y, pred)) if len(y) else float("nan"),
        "macro_auc": macro_auc(y, p, present_classes(y, k)),
        "n": int(len(y)),
        "classes_present": present_classes(y, k),
    }
    out["auc_restricted"] = len(out["classes_present"]) < k
    return out


def risk_metrics(y, p, present_only: bool = False) -> dict:
    y, p = _check(y, p)
    k = p.shape[1]
    labels = present_classes(y, k) if present_only else list(range(k))
    pred = p.argmax(axis=1)
    kw = dict(labels=labels, average="macro", zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y, pred)) if len(y) else float("nan"),
        "macro_f1": float(f1_score(y, pred, **kw)) if len(y) else float("nan"),
        "qwk": (float(cohen_kappa_score(y, pred, weights="quadratic", labels=list(range(k))))
                if len(y) and len(np.unique(np.concatenate([y, pred]))) > 1 else float("nan")),
        "high_recall": (float(recall_score(y, pred, labels=[HIGH_RISK], average="macro", zero_division=0))
                        if (y == HIGH_RISK).any() else float("nan")),
        "macro_auc": macro_auc(y, p, present_classes(y, k)),
        "n": int(len(y)),
        "classes_present": present_classes(y, k),
    }
    out["auc_restricted"] = len(out["classes_present"]) < k
    return out


def per_class(y, p, names: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Per-class precision / recall / F1 / support / one-vs-rest AUC (NaN when the class has no ROC)."""
    y, p = _check(y, p)
    k = p.shape[1]
    names = list(names) if names is not None else (DISEASE if k == NUM_DISEASE else RISK if k == NUM_RISK
                                                   else [str(i) for i in range(k)])
    if len(names) != k:
        raise ValueError(f"{len(names)} names for {k} classes")
    pred = p.argmax(axis=1)
    labels = list(range(k))
    prec = precision_score(y, pred, labels=labels, average=None, zero_division=0)
    rec = recall_score(y, pred, labels=labels, average=None, zero_division=0)
    f1 = f1_score(y, pred, labels=labels, average=None, zero_division=0)
    support = [int((y == c).sum()) for c in labels]
    aucs = per_class_auc(y, p, k)
    return pd.DataFrame({"class": names, "precision": prec.astype(float), "recall": rec.astype(float),
                         "f1": f1.astype(float), "support": support, "auc": aucs})


def head_metrics(head: str, y, p, present_only: bool = False) -> dict:
    return risk_metrics(y, p, present_only) if head == "risk" else disease_metrics(y, p, present_only)


__all__ = ["disease_metrics", "risk_metrics", "per_class", "macro_auc", "per_class_auc", "head_metrics",
           "present_classes", "HIGH_RISK"]
