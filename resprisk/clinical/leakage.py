"""Leakage guard (spec AC-3.6, contract 2.3). Owner: WP4.

``check(cfg, combined) -> {val_accuracy, passed, threshold, n_train, n_val}``: fits B2-disease (XGBoost with
``cfg.classical.xgb`` on the 13-d clinical vector, z-scaler fitted on the train rows) on the Asthma
``split == train`` rows of ``combined`` and scores accuracy on the ``split == val`` rows. ``passed`` is
``val_accuracy <= cfg.clinical.leakage_max_val_accuracy``. ``make-clinical`` exits with
``failure_message(result)`` when it fails.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from resprisk.clinical.encode import encode, fit_scaler
from resprisk.data.labels import NUM_DISEASE, label_to_index


def check(cfg, combined: pd.DataFrame) -> dict:
    from resprisk.train.classical import fit_classifier, make_xgb

    df = combined
    if "dataset" in df.columns:
        df = df[df["dataset"] == "asthma"]
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    threshold = float(cfg.clinical.leakage_max_val_accuracy)
    if train.empty or val.empty:
        raise ValueError(f"leakage check needs train and val rows (train {len(train)}, val {len(val)})")
    scaler = fit_scaler(train)
    X_tr, X_va = encode(train, scaler), encode(val, scaler)
    y_tr = train["label"].map(label_to_index).to_numpy(dtype=np.int32)
    y_va = val["label"].map(label_to_index).to_numpy(dtype=np.int32)
    model = fit_classifier(make_xgb(cfg), X_tr, y_tr, NUM_DISEASE)
    acc = float((model.predict(X_va).astype(int) == y_va).mean())
    return {"val_accuracy": round(acc, 4), "passed": bool(acc <= threshold), "threshold": threshold,
            "n_train": int(len(train)), "n_val": int(len(val))}


def failure_message(result: dict) -> str:
    return (f"Leakage guard failed: clinical-only B2-disease validation accuracy {result['val_accuracy']:.3f} > "
            f"clinical.leakage_max_val_accuracy {result['threshold']:.2f}. The simulated clinical table makes the "
            "diagnosis too easy; raise clinical.background_share or the spreads (sd) of the clinical profiles in "
            "config.yaml and re-run `python -m resprisk make-clinical --force`.")
