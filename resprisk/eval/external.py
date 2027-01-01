"""Sub-command ``external``: B3 and F on the ICBHI external cache (spec AC-5.6, F12). Owner: WP6.

Usage::

    python -m resprisk external [--quick] [--exps B3,F]

``run(cfg, exps=("B3", "F")) -> DataFrame``: the external cache (``mel_external.npy`` etc., one row per 4 s
window with ``recording_id`` and ``window`` in the index; built by ``build-features`` from
``icbhi_index.csv``) is run through each trained model with ``make_dataset(cfg, "external", ...)``; the
clinical vectors and risk labels come from ``align_clinical`` on ``index_external.csv`` (real ICBHI age /
sex, simulated remaining fields). Window probabilities are **averaged per recording**
(``aggregate_recordings``); the recording label is the label of its windows. Metrics are computed over
the classes **present** in the external labels only (``metrics.*(present_only=True)``: macro averages and
one-vs-rest AUC restricted to those classes; ``classes_present`` is written to the table so the caption
can say so).

Outputs: ``<results>/table_x_external.csv`` (``exp,head,n_recordings,classes_present,accuracy,macro_f1,
macro_auc`` + ``n_windows,n_patients,note``; the risk head is a secondary row with the caveat that ICBHI
risk labels are simulated), ``per_class_external_<exp>.csv`` (disease head, with ``n`` recordings per
class), ``<preds>/<exp>_external.npz`` (contract 2.5 window arrays plus ``recording_ids`` per window and
per-recording ``recording_ids_rec``, ``patient_ids_rec``, ``p_disease_rec``, ``y_disease_rec``,
``p_risk_rec``, ``y_risk_rec``). An absent external cache logs a clear warning and the command skips.
"""
from __future__ import annotations

import logging
from typing import Any, Iterable

import numpy as np
import pandas as pd

from resprisk.data.labels import DISEASE
from resprisk.eval import metrics as metrics_mod
from resprisk.eval import predict as pred_mod

log = logging.getLogger(__name__)

DEFAULT_EXPS = ("B3", "F")
COLUMNS = ["exp", "head", "n_recordings", "classes_present", "accuracy", "macro_f1", "macro_auc", "n_windows",
           "n_patients", "note"]
RISK_NOTE = "secondary: ICBHI risk labels are simulated (real age/sex, simulated SpO2/smoking/symptoms)"
DISEASE_NOTE = "macro averages and AUC over the classes present in ICBHI only; windows averaged per recording"


# ---------------------------------------------------------------- CLI
def register(subparsers) -> None:
    p = subparsers.add_parser("external", help="external validation on ICBHI 2017")
    p.add_argument("--exps", default=",".join(DEFAULT_EXPS), help="comma-separated experiment ids")


def main(cfg: Any, exps: str = ",".join(DEFAULT_EXPS), **kwargs: Any) -> int:
    from resprisk.data.card import setup_logging

    setup_logging()
    run(cfg, exps=[e.strip() for e in exps.split(",") if e.strip()])
    return 0


# ---------------------------------------------------------------- pure aggregation
def aggregate_recordings(recording_ids, p: np.ndarray, y: np.ndarray, patient_ids=None) -> dict:
    """Mean probability per recording (first-appearance order); the label must be constant per recording."""
    rec = np.asarray(recording_ids).astype(str)
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    order = list(dict.fromkeys(rec.tolist()))
    p_rec = np.zeros((len(order), p.shape[1]), np.float32)
    y_rec = np.zeros(len(order), np.int32)
    pid_rec = np.empty(len(order), dtype=object)
    pids = np.asarray(patient_ids).astype(str) if patient_ids is not None else np.full(len(rec), "", dtype=object)
    for i, r in enumerate(order):
        m = rec == r
        labels = np.unique(y[m])
        if len(labels) != 1:
            raise ValueError(f"recording {r} has {len(labels)} different labels")
        p_rec[i] = p[m].mean(axis=0)
        y_rec[i] = int(labels[0])
        pid_rec[i] = str(pids[m][0])
    return {"recording_ids": np.asarray(order, dtype=object), "p": p_rec, "y": y_rec, "patient_ids": pid_rec}


def external_available(cfg: Any) -> bool:
    from resprisk.features import cache as cache_mod

    return all(p.is_file() for p in (cache_mod.mel_path(cfg, "external"), cache_mod.hand_path(cfg, "external"),
                                     cache_mod.index_path(cfg, "external")))


def per_class_external(y_rec: np.ndarray, p_rec: np.ndarray) -> pd.DataFrame:
    df = metrics_mod.per_class(y_rec, p_rec, DISEASE)
    df = df.rename(columns={"support": "n"})
    df["present"] = df["n"] > 0
    return df[["class", "n", "present", "precision", "recall", "f1", "auc"]]


# ---------------------------------------------------------------- driver
def evaluate_external(cfg: Any, exp: str, write: bool = True) -> dict:
    from resprisk.eval.run import predict_neural, results_dir

    res = predict_neural(cfg, exp, split="external")
    index = res["index"]
    rec_ids = index["recording_id"].astype(str).to_numpy()
    pids = index["patient_id"].fillna("").astype(str).to_numpy()
    out: dict[str, Any] = {"exp": exp, "rows": [], "n_windows": int(len(index))}
    extra: dict[str, np.ndarray] = {"recording_ids": rec_ids.astype(object)}
    agg_d = aggregate_recordings(rec_ids, res["p_disease"], res["y_disease"], pids)
    extra.update({"recording_ids_rec": agg_d["recording_ids"], "patient_ids_rec": agg_d["patient_ids"],
                  "p_disease_rec": agg_d["p"], "y_disease_rec": agg_d["y"]})
    n_pat = int(len(np.unique(agg_d["patient_ids"])))
    m = metrics_mod.disease_metrics(agg_d["y"], agg_d["p"], present_only=True)
    out["rows"].append({"exp": exp, "head": "disease", "n_recordings": int(len(agg_d["y"])),
                        "classes_present": ";".join(DISEASE[c] for c in m["classes_present"]),
                        "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "macro_auc": m["macro_auc"],
                        "n_windows": out["n_windows"], "n_patients": n_pat, "note": DISEASE_NOTE})
    out["per_class"] = per_class_external(agg_d["y"], agg_d["p"])
    if res["p_risk"] is not None and res["y_risk"] is not None and (np.asarray(res["y_risk"]) >= 0).all():
        agg_r = aggregate_recordings(rec_ids, res["p_risk"], res["y_risk"], pids)
        extra.update({"p_risk_rec": agg_r["p"], "y_risk_rec": agg_r["y"]})
        r = metrics_mod.risk_metrics(agg_r["y"], agg_r["p"], present_only=True)
        out["rows"].append({"exp": exp, "head": "risk", "n_recordings": int(len(agg_r["y"])),
                            "classes_present": ";".join(metrics_mod.RISK[c] for c in r["classes_present"]),
                            "accuracy": r["accuracy"], "macro_f1": r["macro_f1"], "macro_auc": r["macro_auc"],
                            "n_windows": out["n_windows"], "n_patients": n_pat, "note": RISK_NOTE})
    if write:
        out["preds"] = pred_mod.save_preds(cfg, exp, "external", index, res["y_disease"], res["p_disease"],
                                           res["y_risk"], res["p_risk"], **extra)
        out["per_class"].round(4).to_csv(results_dir(cfg) / f"per_class_external_{exp}.csv", index=False,
                                         lineterminator="\n")
    log.info("external %s: %d recordings (%d windows), classes %s, acc %.3f macro-F1 %.3f AUC %.3f", exp,
             len(agg_d["y"]), out["n_windows"], out["rows"][0]["classes_present"], m["accuracy"], m["macro_f1"],
             m["macro_auc"])
    return out


def run(cfg: Any, exps: Iterable[str] = DEFAULT_EXPS, write: bool = True) -> pd.DataFrame:
    from resprisk.eval.run import neural_available, results_dir
    from resprisk.features import cache as cache_mod
    from resprisk.seed import seed_everything

    seed_everything(cfg)
    if not external_available(cfg):
        log.warning("external: the ICBHI cache is absent under %s (no icbhi_index.csv when build-features ran, "
                    "or the ICBHI folder %s is missing); Table X skipped", cache_mod.cache_dir(cfg), cfg.paths.icbhi)
        return pd.DataFrame(columns=COLUMNS)
    rows = []
    for exp in exps:
        if not neural_available(cfg, exp):
            log.warning("external: %s not trained, skipped", exp)
            continue
        rows.extend(evaluate_external(cfg, exp, write=write)["rows"])
    df = pd.DataFrame(rows, columns=COLUMNS)
    if write:
        df.round(4).to_csv(results_dir(cfg) / "table_x_external.csv", index=False, lineterminator="\n")
    return df
