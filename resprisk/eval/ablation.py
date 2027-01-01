"""Clinical-overlap ablation, ``evaluate --ablation`` (spec AC-5.7, F9). Owner: WP6.

``run(cfg, force=False) -> DataFrame`` writes ``<results>/table_ablation_overlap.csv`` with the columns
``background_share,b2_disease_accuracy,f_disease_accuracy,f_risk_macro_f1`` plus ``note,b2_risk_macro_f1,
f_disease_macro_f1,f_risk_high_recall,n_train,n_test,epochs_run,seconds,leakage_val_accuracy``:

For every share ``s`` in ``cfg.eval.ablation_shares`` (0 / 0.25 / 0.5):

1. ``clinical.table.fresh_tables(cfg, background_share=s)`` rebuilds the clinical and combined tables **in
   memory** (same seed, same patient groups; nothing on disk changes).
2. The clinical scaler is re-fitted on that table's Asthma train rows and every cache row of train / val /
   test is re-encoded (``encode_rows``: the ``align_clinical`` join on ``(dataset, patient_id)`` against the
   in-memory table), with the share's own risk tiers.
3. **B2-disease**: XGBoost (``train.classical.make_xgb``) on the train rows, accuracy on the test rows.
4. **Frozen F**: ``train.run.export_embeddings`` of the trained F for train / val / test (cached once per
   call, in memory, and under ``<results>/ablation/emb_<split>.npy``), then ``registry.build_frozen_head``
   (clinical branch + gated fusion + both heads of F) trained with WP5's recipe through
   ``resprisk.eval.cv.fit_arrays`` (same optimiser, losses, class weights, callbacks; epochs =
   ``cfg.cpu.cv_max_epochs``, ``cfg.quick.epochs`` in quick mode; no augmentation, which only exists for Mel
   inputs anyway). F disease accuracy and F risk macro-F1 on the test rows.

The ``0.25`` row (the production share) carries the note ``frozen-branch variant of F, not the headline
model``: the headline F in Table M was trained end to end. The ``0.0`` row is the no-overlap upper bound
of what the form alone can tell (B2) and the ``0.5`` row the heavy-overlap case.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from resprisk.data.labels import NUM_DISEASE, NUM_RISK, risk_to_index
from resprisk.eval import metrics as metrics_mod

log = logging.getLogger(__name__)

COLUMNS = ["background_share", "b2_disease_accuracy", "f_disease_accuracy", "f_risk_macro_f1", "note",
           "b2_risk_macro_f1", "f_disease_macro_f1", "f_risk_high_recall", "n_train", "n_test", "epochs_run",
           "seconds", "leakage_val_accuracy"]
SPLITS = ("train", "val", "test")
PRODUCTION_NOTE = "frozen-branch variant of F, not the headline model (production share)"
FROZEN_NOTE = "frozen acoustic + handcrafted embeddings from the trained F; clinical branch, fusion and heads retrained"


def planned_epochs(cfg: Any) -> int:
    if getattr(cfg, "quick_mode", False):
        return max(1, int(cfg.quick.epochs))
    return max(1, int(cfg.cpu.cv_max_epochs))


# ---------------------------------------------------------------- clinical re-encoding
def encode_rows(combined: pd.DataFrame, scaler: dict, index: pd.DataFrame, dataset: str = "asthma") -> tuple:
    """``(clin (n,13), y_risk (n,))`` for cache index rows joined on ``(dataset, patient_id)`` in-memory."""
    from resprisk.clinical import encode as enc
    from resprisk.clinical.table import CLINICAL_FIELDS

    prof = combined[combined["dataset"] == dataset].drop_duplicates("patient_id")
    prof = prof[["patient_id", *CLINICAL_FIELDS, "risk_tier"]]
    keys = pd.DataFrame({"patient_id": index["patient_id"].fillna("").astype(str).to_numpy()})
    rows = keys.merge(prof, on="patient_id", how="left", validate="many_to_one")
    if rows["risk_tier"].isna().any():
        raise KeyError("ablation: cache rows without a clinical profile in the fresh table")
    return enc.encode(rows, scaler), rows["risk_tier"].map(risk_to_index).to_numpy(dtype=np.int32)


def share_data(cfg: Any, share: float, indexes: dict) -> dict:
    """``{split: {clin, risk}}`` + ``leakage_val_accuracy`` for one background share, nothing written."""
    from resprisk.clinical import encode as enc
    from resprisk.clinical import leakage
    from resprisk.clinical.table import fresh_tables

    t = fresh_tables(cfg, background_share=float(share))
    combined = t["combined"]
    train_rows = combined[(combined["dataset"] == "asthma") & (combined["split"] == "train")]
    scaler = enc.fit_scaler(train_rows)
    out: dict[str, Any] = {s: dict(zip(("clin", "risk"), encode_rows(combined, scaler, indexes[s]))) for s in SPLITS}
    try:
        out["leakage_val_accuracy"] = leakage.check(cfg, combined)["val_accuracy"]
    except ValueError as exc:  # pragma: no cover - needs train and val rows
        log.warning("ablation share %.2f: leakage check skipped (%s)", share, exc)
        out["leakage_val_accuracy"] = np.nan
    out["cutoffs"] = t["cutoffs"]
    return out


# ---------------------------------------------------------------- models
def b2_scores(cfg: Any, data: dict, y_disease: dict) -> dict:
    from resprisk.train.classical import fit_classifier, make_xgb

    out = {}
    disease = fit_classifier(make_xgb(cfg), data["train"]["clin"], y_disease["train"], NUM_DISEASE)
    out["b2_disease_accuracy"] = metrics_mod.disease_metrics(
        y_disease["test"], disease.predict_proba(data["test"]["clin"]))["accuracy"]
    try:
        risk = fit_classifier(make_xgb(cfg), data["train"]["clin"], data["train"]["risk"], NUM_RISK)
        out["b2_risk_macro_f1"] = metrics_mod.risk_metrics(
            data["test"]["risk"], risk.predict_proba(data["test"]["clin"]))["macro_f1"]
    except ValueError as exc:
        log.warning("ablation: B2-risk skipped (%s)", exc)
        out["b2_risk_macro_f1"] = np.nan
    return out


def embeddings(cfg: Any, exp: str = "F", cache_dir: Optional[Path] = None) -> dict[str, np.ndarray]:
    """``{split: (n, 384)}`` from the trained F, cached under ``cache_dir`` (``<results>/ablation``)."""
    from resprisk.train import run as train_run

    cache_dir = Path(cache_dir) if cache_dir is not None else cfg.resolve(cfg.paths.results) / "ablation"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    model = None
    for s in SPLITS:
        path = cache_dir / f"emb_{s}.npy"
        if path.is_file():
            out[s] = np.load(path)
            continue
        model = model if model is not None else train_run.load_model(cfg, exp)
        out[s] = train_run.export_embeddings(cfg, exp, s, model=model)
        np.save(path, out[s])
    return out


def frozen_scores(cfg: Any, emb: dict, data: dict, y_disease: dict, epochs: int) -> dict:
    from resprisk.eval.cv import fit_arrays, predict_arrays
    from resprisk.models import registry
    from resprisk.seed import seed_everything

    seed_everything(cfg)
    heads = ["disease", "risk"]
    xs = {s: {"emb": emb[s], "clin": data[s]["clin"]} for s in SPLITS}
    ts = {s: {"disease": y_disease[s], "risk": data[s]["risk"]} for s in SPLITS}
    model = registry.build_frozen_head(cfg)
    fit = fit_arrays(cfg, model, xs["train"], ts["train"], xs["val"], ts["val"], heads, epochs,
                     lambda_risk=float(cfg.train.lambda_risk))
    p = predict_arrays(model, xs["test"])
    d = metrics_mod.disease_metrics(ts["test"]["disease"], p["disease"])
    r = metrics_mod.risk_metrics(ts["test"]["risk"], p["risk"])
    return {"f_disease_accuracy": d["accuracy"], "f_disease_macro_f1": d["macro_f1"], "f_risk_macro_f1": r["macro_f1"],
            "f_risk_high_recall": r["high_recall"], "epochs_run": fit["epochs_run"], "seconds": fit["seconds"]}


# ---------------------------------------------------------------- driver
def run(cfg: Any, force: bool = False, shares: Optional[list[float]] = None, write: bool = True) -> pd.DataFrame:
    from resprisk.eval.run import neural_available, results_dir
    from resprisk.features import cache as cache_mod
    from resprisk.seed import seed_everything

    seed_everything(cfg)
    path = results_dir(cfg) / "table_ablation_overlap.csv"
    if path.is_file() and not force:
        log.info("ablation: %s exists, reusing (use --force to recompute)", path.name)
        return pd.read_csv(path)
    if not neural_available(cfg, "F"):
        log.warning("ablation: F is not trained; skipped")
        return pd.DataFrame(columns=COLUMNS)
    shares = [float(s) for s in (shares if shares is not None else cfg.eval.ablation_shares)]
    indexes = {s: cache_mod.open_cache(cfg, s)[2] for s in SPLITS}
    y_disease = {s: indexes[s]["label_index"].to_numpy(dtype=np.int32) for s in SPLITS}
    emb_cache = results_dir(cfg) / "ablation"
    if force:
        for s in SPLITS:
            (emb_cache / f"emb_{s}.npy").unlink(missing_ok=True)
    emb = embeddings(cfg, "F", emb_cache)
    epochs = planned_epochs(cfg)
    production = float(cfg.clinical.background_share)
    rows = []
    for share in shares:
        t0 = time.time()
        data = share_data(cfg, share, indexes)
        row: dict[str, Any] = {"background_share": share, "leakage_val_accuracy": data["leakage_val_accuracy"],
                               "n_train": int(len(y_disease["train"])), "n_test": int(len(y_disease["test"]))}
        row.update(b2_scores(cfg, data, y_disease))
        row.update(frozen_scores(cfg, emb, data, y_disease, epochs))
        row["seconds"] = time.time() - t0
        row["note"] = PRODUCTION_NOTE if abs(share - production) < 1e-9 else FROZEN_NOTE
        rows.append(row)
        log.info("ablation share %.2f: B2 acc %.3f | frozen F disease acc %.3f, risk macro-F1 %.3f (%.0fs)", share,
                 row["b2_disease_accuracy"], row["f_disease_accuracy"], row["f_risk_macro_f1"], row["seconds"])
    df = pd.DataFrame(rows, columns=COLUMNS)
    if write:
        df.round(4).to_csv(path, index=False, lineterminator="\n")
    return df


__all__ = ["run", "share_data", "encode_rows", "b2_scores", "embeddings", "frozen_scores", "planned_epochs", "COLUMNS"]
