"""Classical baselines B1 (handcrafted, RF + XGBoost) and B2 (clinical-only XGBoost) (spec AC-3.5). Owner: WP4.

Called by WP5's ``train`` CLI (``train --exp B1|B2``) as ``classical.main(cfg, exp="B1")``; also
``train_b1(cfg) -> dict`` and ``train_b2(cfg) -> dict``.

* B1: the **scaled** 70-d handcrafted vectors of the train/val/test caches (``features.cache.open_cache``
  + ``data.dataset.load_hand_scaler``) -> ``RandomForestClassifier(cfg.classical.rf)`` and
  ``XGBClassifier(cfg.classical.xgb)``. Files ``<models>/b1_rf.joblib``, ``b1_xgb.joblib``; table
  ``<results>/table_b1.csv`` (``model,val_accuracy,val_macro_f1,test_accuracy,test_macro_f1,test_macro_auc``);
  ``<preds>/B1_xgb_test.npz``.
* B2: the scaled 13-d clinical vector (``clinical.table.align_clinical``) on the same cache index rows (so
  the test rows match every other experiment; falls back to the Asthma rows of ``combined.csv`` when the
  cache is absent) -> XGBoost for the disease label and, separately, for the risk tier. Files
  ``<models>/b2_disease.joblib``, ``b2_risk.joblib``; table ``<results>/table_b2.csv``
  (``head,val_accuracy,val_macro_f1,test_accuracy,test_macro_f1,test_qwk,test_high_recall,test_macro_auc``;
  qwk / high_recall empty for the disease head); ``<preds>/B2_disease_test.npz``, ``B2_risk_test.npz``.

Saved models are plain scikit-learn / xgboost estimators trained on integer labels ``0..k-1`` in
``labels.DISEASE`` / ``labels.RISK`` order, so ``model.predict_proba(X)`` is ``(n, 5)`` / ``(n, 3)`` in label
order (every class must be present in the train rows; otherwise training stops with an error).
Preds files follow contract 2.5: ``y_disease`` int32, ``p_disease`` float32 (n, 5) (empty (0, 5) for the
risk-only file), ``y_risk`` int32 (-1 where no tier is known), ``p_risk`` float32 (n, 3) (empty (0, 3)
where the model has no risk head), ``filepaths`` and ``patient_ids`` object arrays.
XGBoost: ``objective="multi:softprob"``, ``tree_method="hist"``, ``random_state=cfg.seed``,
``n_jobs=cfg.cpu.threads``. Metrics: accuracy, macro-F1, macro one-vs-rest AUC over the classes present in
``y`` (both positives and negatives), quadratic-weighted kappa (``cohen_kappa_score(weights="quadratic")``)
and the recall of the ``high`` tier.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, recall_score, roc_auc_score

from resprisk.data.labels import NUM_DISEASE, NUM_RISK, label_to_index

log = logging.getLogger(__name__)

TABLE_B1_COLUMNS = ["model", "val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1", "test_macro_auc"]
TABLE_B2_COLUMNS = ["head", "val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1", "test_qwk",
                    "test_high_recall", "test_macro_auc"]
MODEL_FILES = {"b1_rf": "b1_rf.joblib", "b1_xgb": "b1_xgb.joblib", "b2_disease": "b2_disease.joblib",
               "b2_risk": "b2_risk.joblib"}
HIGH = 2


# ---------------------------------------------------------------- estimators
def make_xgb(cfg):
    from xgboost import XGBClassifier

    x = cfg.classical.xgb
    return XGBClassifier(n_estimators=int(x.n_estimators), max_depth=int(x.max_depth),
                         learning_rate=float(x.learning_rate), objective="multi:softprob",
                         tree_method="hist", eval_metric="mlogloss", random_state=int(cfg.seed),
                         n_jobs=int(cfg.cpu.threads))


def make_rf(cfg):
    from sklearn.ensemble import RandomForestClassifier

    r = cfg.classical.rf
    return RandomForestClassifier(n_estimators=int(r.n_estimators), min_samples_leaf=int(r.min_samples_leaf),
                                  random_state=int(cfg.seed), n_jobs=int(cfg.cpu.threads))


def fit_classifier(model, X: np.ndarray, y: np.ndarray, n_classes: int):
    """Fit on integer labels 0..k-1; every class must be present so predict_proba is (n, k) in label order."""
    y = np.asarray(y, dtype=np.int64)
    present = sorted(set(y.tolist()))
    if present != list(range(n_classes)):
        raise ValueError(f"train labels {present} do not cover all {n_classes} classes; "
                         "predict_proba would not be in label order")
    model.fit(np.asarray(X, dtype=np.float32), y)
    return model


def model_path(cfg, name: str) -> Path:
    return cfg.resolve(cfg.paths.models) / MODEL_FILES[name]


def load_model(cfg, name: str):
    import joblib

    return joblib.load(model_path(cfg, name))


# ---------------------------------------------------------------- metrics
def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    aucs = []
    for c in range(p.shape[1]):
        pos = (y == c)
        if 0 < pos.sum() < len(y):
            aucs.append(roc_auc_score(pos.astype(int), p[:, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


def metrics(y: np.ndarray, p: np.ndarray, risk_head: bool = False) -> dict:
    y = np.asarray(y, dtype=int)
    k = p.shape[1]
    pred = p.argmax(axis=1)
    out = {"accuracy": float(accuracy_score(y, pred)),
           "macro_f1": float(f1_score(y, pred, labels=list(range(k)), average="macro", zero_division=0)),
           "macro_auc": macro_auc(y, p)}
    if risk_head:
        out["qwk"] = float(cohen_kappa_score(y, pred, weights="quadratic", labels=list(range(k))))
        out["high_recall"] = (float(recall_score(y, pred, labels=[HIGH], average="macro", zero_division=0))
                              if (y == HIGH).any() else float("nan"))
    return out


# ---------------------------------------------------------------- data
def _labels(index: pd.DataFrame) -> np.ndarray:
    if "label_index" in index.columns:
        return index["label_index"].to_numpy(dtype=np.int32)
    return index["label"].map(label_to_index).to_numpy(dtype=np.int32)


def _risk_for(cfg, index: pd.DataFrame) -> np.ndarray:
    try:
        from resprisk.clinical.table import align_clinical
        return align_clinical(cfg, index)[1]
    except (FileNotFoundError, KeyError) as exc:
        log.info("risk labels unavailable for preds (%s); y_risk = -1", exc)
        return np.full(len(index), -1, dtype=np.int32)


def save_preds(cfg, name: str, index: pd.DataFrame, y_disease, p_disease=None, y_risk=None, p_risk=None) -> Path:
    n = len(index)
    path = cfg.resolve(cfg.paths.preds) / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path,
             y_disease=np.asarray(y_disease, dtype=np.int32).reshape(n),
             p_disease=(np.asarray(p_disease, dtype=np.float32) if p_disease is not None
                        else np.zeros((0, NUM_DISEASE), dtype=np.float32)),
             y_risk=(np.asarray(y_risk, dtype=np.int32).reshape(n) if y_risk is not None
                     else np.full(n, -1, dtype=np.int32)),
             p_risk=(np.asarray(p_risk, dtype=np.float32) if p_risk is not None
                     else np.zeros((0, NUM_RISK), dtype=np.float32)),
             filepaths=index["filepath"].astype(str).to_numpy(dtype=object),
             patient_ids=index["patient_id"].fillna("").astype(str).to_numpy(dtype=object))
    return path


def _save_model(cfg, name: str, model) -> Path:
    import joblib

    path = model_path(cfg, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def _write_table(cfg, name: str, rows: list[dict], columns: list[str]) -> Path:
    path = cfg.resolve(cfg.paths.results) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).round(4).to_csv(path, index=False, lineterminator="\n")
    return path


# ---------------------------------------------------------------- B1
def b1_data(cfg) -> dict:
    from resprisk.data.dataset import load_hand_scaler
    from resprisk.features.cache import open_cache
    from resprisk.features.handcrafted import scale

    scaler = load_hand_scaler(cfg)
    out = {}
    for s in ("train", "val", "test"):
        _, hand, index = open_cache(cfg, s)
        out[s] = (scale(hand, scaler), _labels(index), index)
    return out


def train_b1(cfg) -> dict:
    t0 = time.time()
    d = b1_data(cfg)
    X_tr, y_tr, _ = d["train"]
    rows, result = [], {"exp": "B1", "models": {}}
    for name, factory in (("rf", make_rf), ("xgb", make_xgb)):
        model = fit_classifier(factory(cfg), X_tr, y_tr, NUM_DISEASE)
        mv = metrics(d["val"][1], model.predict_proba(d["val"][0]))
        p_test = model.predict_proba(d["test"][0])
        mt = metrics(d["test"][1], p_test)
        rows.append({"model": name, "val_accuracy": mv["accuracy"], "val_macro_f1": mv["macro_f1"],
                     "test_accuracy": mt["accuracy"], "test_macro_f1": mt["macro_f1"],
                     "test_macro_auc": mt["macro_auc"]})
        result["models"][name] = str(_save_model(cfg, f"b1_{name}", model))
        if name == "xgb":
            idx = d["test"][2]
            result["preds"] = str(save_preds(cfg, "B1_xgb_test", idx, d["test"][1], p_disease=p_test,
                                             y_risk=_risk_for(cfg, idx)))
        log.info("B1 %s: val acc %.3f macro-F1 %.3f | test acc %.3f macro-F1 %.3f", name, mv["accuracy"],
                 mv["macro_f1"], mt["accuracy"], mt["macro_f1"])
    result["table"] = str(_write_table(cfg, "table_b1.csv", rows, TABLE_B1_COLUMNS))
    result["rows"] = rows
    result["seconds"] = round(time.time() - t0, 2)
    return result


# ---------------------------------------------------------------- B2
def b2_data(cfg) -> dict:
    """``{split: (X clin (n,13) scaled, y_disease, y_risk, index)}`` on the cache rows (or combined.csv rows)."""
    from resprisk.clinical.table import align_clinical, load_combined
    from resprisk.features.cache import index_path

    out = {}
    use_cache = all(index_path(cfg, s).is_file() for s in ("train", "val", "test"))
    combined = None if use_cache else load_combined(cfg)
    if not use_cache:
        log.info("feature cache not found: B2 uses the Asthma rows of %s", cfg.paths.combined)
    for s in ("train", "val", "test"):
        if use_cache:
            index = pd.read_csv(index_path(cfg, s), dtype={"filepath": str, "label": str, "patient_id": str,
                                                           "recording_id": str})
            index["patient_id"] = index["patient_id"].fillna("")
        else:
            index = combined[(combined["dataset"] == "asthma") & (combined["split"] == s)].reset_index(drop=True)
        X, y_risk = align_clinical(cfg, index)
        out[s] = (X, _labels(index), y_risk, index)
    return out


def train_b2(cfg) -> dict:
    t0 = time.time()
    d = b2_data(cfg)
    X_tr = d["train"][0]
    rows, result = [], {"exp": "B2", "models": {}, "preds": {}}
    for head, col, k in (("disease", 1, NUM_DISEASE), ("risk", 2, NUM_RISK)):
        model = fit_classifier(make_xgb(cfg), X_tr, d["train"][col], k)
        mv = metrics(d["val"][col], model.predict_proba(d["val"][0]), risk_head=head == "risk")
        p_test = model.predict_proba(d["test"][0])
        mt = metrics(d["test"][col], p_test, risk_head=head == "risk")
        rows.append({"head": head, "val_accuracy": mv["accuracy"], "val_macro_f1": mv["macro_f1"],
                     "test_accuracy": mt["accuracy"], "test_macro_f1": mt["macro_f1"],
                     "test_qwk": mt.get("qwk", np.nan), "test_high_recall": mt.get("high_recall", np.nan),
                     "test_macro_auc": mt["macro_auc"]})
        result["models"][head] = str(_save_model(cfg, f"b2_{head}", model))
        idx, y_d, y_r = d["test"][3], d["test"][1], d["test"][2]
        if head == "disease":
            path = save_preds(cfg, "B2_disease_test", idx, y_d, p_disease=p_test, y_risk=y_r)
        else:
            path = save_preds(cfg, "B2_risk_test", idx, y_d, y_risk=y_r, p_risk=p_test)
        result["preds"][head] = str(path)
        log.info("B2 %s: val acc %.3f macro-F1 %.3f | test acc %.3f macro-F1 %.3f", head, mv["accuracy"],
                 mv["macro_f1"], mt["accuracy"], mt["macro_f1"])
    result["table"] = str(_write_table(cfg, "table_b2.csv", rows, TABLE_B2_COLUMNS))
    result["rows"] = rows
    result["seconds"] = round(time.time() - t0, 2)
    return result


# ---------------------------------------------------------------- dispatch
def main(cfg, exp: Optional[str] = None, **kwargs: Any) -> dict:
    exp_id = exp or (cfg.exp.id if getattr(cfg, "exp", None) is not None else None)
    if exp_id == "B1":
        return train_b1(cfg)
    if exp_id == "B2":
        return train_b2(cfg)
    raise ValueError(f"classical.main handles B1 and B2, got {exp_id!r}")
