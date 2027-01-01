"""Clip-level split control for the reproduction gap (leakage experiment). Not part of ``run_all``.

Usage::

    python scripts/leakage_control.py [--exp B3] [--epochs N] [--quick]

``run(cfg, exp="B3", epochs=None, out_dir=None) -> dict`` trains ``exp`` (B3 by default) on a stratified
**random clip-level** 70/15/15 split of the same QC-passed clips that the committed patient-grouped split
uses (``seed = cfg.seed``, no grouping: clips of one recording group may land in train and test), and
evaluates on that clip-level test part. It writes under ``<results>/leakage_control/``:

* ``asthma_split_clip.csv`` (``filepath,label,patient_id,split``, same columns as the committed split);
* ``table_leakage_control.csv`` with rows ``grouped`` (the real B3 test numbers from
  ``table_r_reproduction.csv`` and the grouped CV mean from ``table_cv.csv`` of the parent results dir)
  and ``clip_level`` (this run), columns ``split,accuracy,macro_f1,macro_auc,cv_accuracy,cv_macro_f1,
  cv_macro_auc,n_train,n_val,n_test,epochs,groups_shared_train_test``;
* ``README.md``, one paragraph on what the table shows;
* ``leakage_control.json`` with everything above.

The per-split arrays are taken from the existing Mel / handcrafted caches (``cv.pooled_arrays``), the
handcrafted scaler is fitted on the clip-level train rows only, and the model is trained with
``cv.fit_arrays`` (the standard optimiser, losses, class weights, label smoothing and callbacks) on the
in-memory arrays: **without the augmentation bank or SpecAugment**, like the CV folds. Epochs default to
``cv.planned_cv_epochs`` (``min(cpu.cv_max_epochs, train.epochs)``, ``quick.epochs`` in quick mode).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from resprisk.eval import cv as cv_mod
from resprisk.eval import metrics as metrics_mod

log = logging.getLogger(__name__)

SUBDIR = "leakage_control"
SPLIT_FILE = "asthma_split_clip.csv"
TABLE_FILE = "table_leakage_control.csv"
COLUMNS = ["split", "accuracy", "macro_f1", "macro_auc", "cv_accuracy", "cv_macro_f1", "cv_macro_auc",
           "n_train", "n_val", "n_test", "epochs", "groups_shared_train_test"]


def clip_split(labels: np.ndarray, cfg: Any, seed: Optional[int] = None) -> np.ndarray:
    """Stratified random clip-level ``train / val / test`` assignment with ``split.train/val/test`` shares."""
    labels = np.asarray(labels).astype(str)
    seed = int(cfg.seed if seed is None else seed)
    p_test, p_val = float(cfg.split.test), float(cfg.split.val)
    idx = np.arange(len(labels))
    rest, test = train_test_split(idx, test_size=p_test, stratify=labels, random_state=seed)
    train, val = train_test_split(rest, test_size=p_val / (1.0 - p_test), stratify=labels[rest], random_state=seed)
    out = np.array(["train"] * len(labels), dtype=object)
    out[val] = "val"
    out[test] = "test"
    return out


def shared_groups(groups: np.ndarray, assign: np.ndarray) -> int:
    """Number of recording groups that appear in the train part and in the test part."""
    groups = np.asarray(groups).astype(str)
    tr = set(groups[assign == "train"]) - {""}
    te = set(groups[assign == "test"]) - {""}
    return len(tr & te)


def out_dir(cfg: Any) -> Path:
    from resprisk.eval.run import results_dir

    d = results_dir(cfg) / SUBDIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def grouped_numbers(cfg: Any, exp: str) -> dict:
    """Real test and grouped CV-mean numbers of ``exp`` from the parent results tables (NaN when missing)."""
    from resprisk.eval.run import results_dir

    out = {k: float("nan") for k in ("accuracy", "macro_f1", "macro_auc", "cv_accuracy", "cv_macro_f1",
                                      "cv_macro_auc", "n_test", "epochs")}
    rd = results_dir(cfg)
    for name in ("table_r_reproduction.csv", "table_m_main.csv"):
        p = rd / name
        if not p.is_file():
            continue
        t = pd.read_csv(p)
        if name == "table_r_reproduction.csv":
            t = t[(t["exp"] == exp) & (t["source"] == "ours")]
            cols = {"accuracy": "accuracy", "macro_f1": "macro_f1", "macro_auc": "macro_auc"}
        else:
            t = t[t["exp"] == exp]
            cols = {"accuracy": "d_accuracy", "macro_f1": "d_macro_f1", "macro_auc": "d_macro_auc"}
        if len(t):
            for k, c in cols.items():
                out[k] = float(t.iloc[0][c])
            break
    p = rd / "table_cv.csv"
    if p.is_file():
        t = pd.read_csv(p)
        t = t[(t["exp"] == exp) & (t["head"] == "disease") & (t["fold"].astype(str) == "mean")]
        if len(t):
            for k in ("accuracy", "macro_f1", "macro_auc"):
                out[f"cv_{k}"] = float(t.iloc[0][k])
            out["epochs"] = float(t.iloc[0]["epochs_run"])
    rj = cfg.resolve(cfg.paths.runs) / exp / "run.json"
    if rj.is_file():
        info = json.loads(rj.read_text(encoding="utf-8"))
        out["n_test"] = float(info.get("n", {}).get("test", float("nan")))
        out["epochs"] = float(info.get("epochs_run", out["epochs"]))
    return out


def readme_text(exp: str, grouped: dict, clip: dict, n_groups_shared: int) -> str:
    return (
        f"# Clip-level split control\n\n"
        f"The committed split groups clips by recording id (class folder plus the P<n> prefix of the file name), "
        f"so no recording group is shared between train, validation and test. This control retrains {exp} with "
        f"the same recipe, without the augmentation bank or SpecAugment (the in-memory trainer of the CV folds), "
        f"on a stratified random clip-level 70/15/15 split of the same QC-passed clips, seed 42, where "
        f"{n_groups_shared} recording groups appear in both the train and the test part. "
        f"Grouped test: accuracy {grouped['accuracy']:.3f}, macro-F1 {grouped['macro_f1']:.3f}, "
        f"macro AUC {grouped['macro_auc']:.3f} (grouped 5-fold CV mean {grouped['cv_accuracy']:.3f} / "
        f"{grouped['cv_macro_f1']:.3f} / {grouped['cv_macro_auc']:.3f}). Clip-level test: accuracy "
        f"{clip['accuracy']:.3f}, macro-F1 {clip['macro_f1']:.3f}, macro AUC {clip['macro_auc']:.3f} "
        f"({int(clip['n_test'])} clips, {int(clip['epochs'])} epochs). The difference between the two rows is the "
        f"optimism that a split which lets clips of one recording leak across the train/test boundary adds to the "
        f"headline number; it is the first explanation we offer for the gap between our grouped B3 result and the "
        f"accuracy reported by the Paper, whose split protocol is not stated at the recording level.\n"
    )


def run(cfg: Any, exp: str = "B3", epochs: Optional[int] = None, write: bool = True,
        out: Optional[Path] = None) -> dict:
    from resprisk.features.handcrafted import fit_scaler, scale
    from resprisk.models import registry
    from resprisk.seed import seed_everything
    from resprisk.train import run as train_run

    cfg_e = train_run.with_exp(cfg, exp)
    spec = registry.exp_spec(cfg_e)
    if spec["kind"] != "neural":
        raise ValueError(f"leakage control supports the neural experiments, got {exp}")
    seed_everything(cfg_e)
    pooled = cv_mod.pooled_arrays(cfg_e)
    index = pooled["index"]
    labels = index["label"].astype(str).to_numpy()
    groups = index["patient_id"].fillna("").astype(str).to_numpy()
    assign = clip_split(labels, cfg_e)
    n_shared = shared_groups(groups, assign)
    split_df = pd.DataFrame({"filepath": index["filepath"].astype(str), "label": labels, "patient_id": groups,
                             "split": assign}).sort_values("filepath", kind="mergesort").reset_index(drop=True)
    d = Path(out) if out is not None else out_dir(cfg)
    if write:
        d.mkdir(parents=True, exist_ok=True)
        split_df.to_csv(d / SPLIT_FILE, index=False, lineterminator="\n")

    rows = {s: np.flatnonzero(assign == s) for s in ("train", "val", "test")}
    y_d = index["label_index"].to_numpy(dtype=np.int32)
    clin = risk = None
    if "C" in spec["branches"] or "risk" in spec["heads"]:
        from resprisk.clinical.table import align_clinical

        clin, risk = align_clinical(cfg_e, index)
    scaler = fit_scaler(pooled["hand"][rows["train"]])
    hand_scaled = scale(pooled["hand"], scaler)
    xs = {s: cv_mod._inputs_for(spec, pooled["mel"], hand_scaled, clin, r) for s, r in rows.items()}
    ts = {s: cv_mod._targets_for(spec, y_d, risk, r) for s, r in rows.items()}
    n_epochs = int(epochs) if epochs else cv_mod.planned_cv_epochs(cfg)
    log.info("leakage control %s: clip-level split %d / %d / %d, %d groups shared train/test, epochs %d", exp,
             len(rows["train"]), len(rows["val"]), len(rows["test"]), n_shared, n_epochs)
    model = registry.build(cfg_e)
    fit = cv_mod.fit_arrays(cfg_e, model, xs["train"], ts["train"], xs["val"], ts["val"], spec["heads"], n_epochs,
                            spec["lambda_risk"])
    probs = cv_mod.predict_arrays(model, xs["test"])
    m = metrics_mod.disease_metrics(ts["test"]["disease"], probs["disease"])
    clip = {"split": "clip_level", "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "macro_auc": m["macro_auc"],
            "cv_accuracy": np.nan, "cv_macro_f1": np.nan, "cv_macro_auc": np.nan,
            "n_train": len(rows["train"]), "n_val": len(rows["val"]), "n_test": len(rows["test"]),
            "epochs": fit["epochs_run"], "groups_shared_train_test": n_shared}
    g = grouped_numbers(cfg, exp)
    grouped = {"split": "grouped", **{k: g[k] for k in ("accuracy", "macro_f1", "macro_auc", "cv_accuracy",
                                                           "cv_macro_f1", "cv_macro_auc")},
               "n_train": np.nan, "n_val": np.nan, "n_test": g["n_test"], "epochs": g["epochs"],
               "groups_shared_train_test": 0}
    table = pd.DataFrame([grouped, clip], columns=COLUMNS)
    result = {"exp": exp, "grouped": grouped, "clip_level": clip, "epochs_run": fit["epochs_run"],
              "best_epoch": fit["best_epoch"], "seconds": fit["seconds"], "n_groups_shared": n_shared,
              "augment": False, "seed": int(cfg_e.seed), "table": table}
    log.info("leakage control %s: clip-level acc %.4f macro-F1 %.4f AUC %.4f (grouped %.4f / %.4f / %.4f)", exp,
             m["accuracy"], m["macro_f1"], m["macro_auc"], g["accuracy"], g["macro_f1"], g["macro_auc"])
    if write:
        table.round(4).to_csv(d / TABLE_FILE, index=False, lineterminator="\n")
        (d / "README.md").write_text(readme_text(exp, grouped, clip, n_shared), encoding="utf-8")
        payload = {k: v for k, v in result.items() if k != "table"}
        (d / "leakage_control.json").write_text(json.dumps(payload, indent=1, default=_json_default),
                                                encoding="utf-8")
    return result


def _json_default(o: Any):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    from resprisk import config
    from resprisk.data.card import setup_logging

    p = argparse.ArgumentParser(description="clip-level split control (leakage experiment)")
    p.add_argument("--exp", default="B3")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--config", default="config.yaml")
    a = p.parse_args(argv)
    setup_logging()
    cfg = config.load(a.config, quick=a.quick)
    run(cfg, exp=a.exp, epochs=a.epochs)
    return 0


__all__ = ["run", "clip_split", "shared_groups", "grouped_numbers", "COLUMNS", "SUBDIR", "TABLE_FILE", "SPLIT_FILE"]
