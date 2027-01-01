"""Training utilities shared by ``train`` / ``train-all`` (spec AC-4.7, contract 2.4). Owner: WP5.

* ``class_weights(labels, n_classes)`` - sklearn ``compute_class_weight("balanced")`` as a ``(n_classes,)`` array.
* ``head_class_weights(cfg, index_train, risk_train)`` - ``{head: weights}`` for the present heads.
* ``prepare(ds, heads, n_classes, weights)`` - maps a dataset of ``(inputs, int targets)`` to
  ``(inputs, one-hot targets, per-head sample weights)`` for ``model.fit``; keeps the ``set_epoch`` API.
* ``make_loss(cfg)`` - label-smoothed categorical cross-entropy (or focal when ``train.focal.enabled``).
* ``loss_weights(cfg, heads, lambda_risk)`` - ``{disease: 1, risk: lambda}``.
* ``curves_frame(history, heads)`` / ``write_curves(df, run_dir)`` - ``curves.csv`` with the exact columns
  ``epoch,loss,loss_disease,loss_risk,val_loss,val_macro_f1_disease,val_macro_f1_risk,val_monitor,lr``
  and ``fig_curves.png`` (matplotlib Agg).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from resprisk.data.labels import NUM_DISEASE, NUM_RISK

log = logging.getLogger(__name__)

CURVE_COLUMNS = ["epoch", "loss", "loss_disease", "loss_risk", "val_loss", "val_macro_f1_disease",
                 "val_macro_f1_risk", "val_monitor", "lr"]
N_CLASSES = {"disease": NUM_DISEASE, "risk": NUM_RISK}


# ---------------------------------------------------------------- class weights
def class_weights(labels: Iterable[int], n_classes: int) -> np.ndarray:
    """Balanced class weights ``n / (k * count_c)`` as a float32 ``(n_classes,)`` array (absent class -> 1)."""
    from sklearn.utils.class_weight import compute_class_weight

    y = np.asarray(list(labels), dtype=np.int64).reshape(-1)
    out = np.ones(int(n_classes), dtype=np.float32)
    if y.size == 0:
        return out
    present = np.unique(y)
    w = compute_class_weight("balanced", classes=present, y=y)
    out[present] = w.astype(np.float32)
    return out


def head_class_weights(cfg: Any, index_train: pd.DataFrame, risk_train: Optional[np.ndarray],
                       heads: Iterable[str]) -> dict[str, np.ndarray]:
    """``{head: (n_classes,) weights}``; all ones when ``train.class_weights`` is off."""
    heads = list(heads)
    out = {}
    enabled = bool(cfg.train.class_weights)
    for h in heads:
        if h == "disease":
            y = index_train["label_index"].to_numpy()
        elif h == "risk":
            if risk_train is None:
                raise ValueError("risk head needs the train risk labels")
            y = np.asarray(risk_train)
        else:
            raise ValueError(f"unknown head {h!r}")
        out[h] = class_weights(y, N_CLASSES[h]) if enabled else np.ones(N_CLASSES[h], np.float32)
    return out


# ---------------------------------------------------------------- dataset preparation
def prepare(ds, heads: Iterable[str], weights: Optional[Mapping[str, np.ndarray]] = None, repeat: bool = False):
    """``(inputs, {head: int})`` -> ``(inputs, {head: one-hot}, {head: sample weight})``.

    Keeps ``set_epoch`` / ``get_epoch`` / ``steps_per_epoch`` / ``input_keys`` / ``target_keys`` of ``ds``.
    """
    import tensorflow as tf

    heads = list(heads)
    weights = dict(weights or {})
    w_t = {h: tf.constant(np.asarray(weights.get(h, np.ones(N_CLASSES[h])), np.float32)) for h in heads}

    def _map(x, y):
        y_oh, sw = {}, {}
        for h in heads:
            yi = tf.cast(y[h], tf.int32)
            y_oh[h] = tf.one_hot(yi, N_CLASSES[h], dtype=tf.float32)
            sw[h] = tf.gather(w_t[h], yi)
        return x, y_oh, sw

    out = ds.map(_map, num_parallel_calls=1)
    if repeat:
        out = out.repeat()
    out = out.prefetch(tf.data.AUTOTUNE)
    for attr in ("set_epoch", "get_epoch", "epoch", "steps_per_epoch", "input_keys", "target_keys", "index",
                 "rows", "n_rows", "bank_size", "hand_scaler", "augment"):
        if hasattr(ds, attr):
            setattr(out, attr, getattr(ds, attr))
    out.source = ds
    return out


# ---------------------------------------------------------------- losses
def make_loss(cfg: Any):
    """Label-smoothed CE on one-hot targets; ``CategoricalFocalCrossentropy`` when ``train.focal.enabled``."""
    from tensorflow import keras

    smoothing = float(cfg.train.label_smoothing)
    focal = cfg.train.focal
    if bool(getattr(focal, "enabled", False)):
        return keras.losses.CategoricalFocalCrossentropy(gamma=float(focal.gamma), label_smoothing=smoothing,
                                                         name="focal_ce")
    return keras.losses.CategoricalCrossentropy(label_smoothing=smoothing, name="smoothed_ce")


def loss_weights(cfg: Any, heads: Iterable[str], lambda_risk: Optional[float] = None) -> dict[str, float]:
    if lambda_risk is None:
        exp = getattr(cfg, "exp", None)
        lambda_risk = exp.lambda_risk if (exp is not None and exp.lambda_risk is not None) else cfg.train.lambda_risk
    return {h: (float(lambda_risk) if h == "risk" else 1.0) for h in heads}


def monitor_value(logs: Mapping[str, float], heads: Iterable[str]) -> float:
    """Disease macro-F1 single-task, mean of both heads' macro-F1 multi-task (spec F13)."""
    heads = list(heads)
    vals = [float(logs[f"val_macro_f1_{h}"]) for h in heads]
    return float(np.mean(vals))


# ---------------------------------------------------------------- curves
def curves_frame(history: Mapping[str, list], heads: Iterable[str]) -> pd.DataFrame:
    """``keras`` history dict -> DataFrame with exactly ``CURVE_COLUMNS`` (absent head columns are NaN)."""
    heads = list(heads)
    n = len(history.get("loss", []))
    multi = len(heads) > 1

    def col(name: str) -> list:
        v = history.get(name)
        if v is None or len(v) == 0:
            return [np.nan] * n
        return [float(x) for x in v] + [np.nan] * (n - len(v))

    df = pd.DataFrame({"epoch": np.arange(1, n + 1)})
    df["loss"] = col("loss")
    df["loss_disease"] = col("disease_loss") if multi else (col("loss") if "disease" in heads else [np.nan] * n)
    df["loss_risk"] = col("risk_loss") if multi else (col("loss") if "risk" in heads else [np.nan] * n)
    df["val_loss"] = col("val_loss")
    df["val_macro_f1_disease"] = col("val_macro_f1_disease")
    df["val_macro_f1_risk"] = col("val_macro_f1_risk")
    df["val_monitor"] = col("val_monitor")
    df["lr"] = col("learning_rate") if "learning_rate" in history else col("lr")
    return df[CURVE_COLUMNS]


def write_curves(df: pd.DataFrame, run_dir: str | Path, title: str = "") -> tuple[Path, Path]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "curves.csv"
    df[CURVE_COLUMNS].to_csv(csv_path, index=False)
    png_path = run_dir / "fig_curves.png"
    _plot_curves(df, png_path, title)
    return csv_path, png_path


def _plot_curves(df: pd.DataFrame, path: Path, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), dpi=110)
    ax = axes[0]
    ax.plot(df["epoch"], df["loss"], color="#3b5b7a", label="train loss")
    if df["val_loss"].notna().any():
        ax.plot(df["epoch"], df["val_loss"], color="#b5542b", label="val loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend(frameon=False)
    ax = axes[1]
    if df["val_macro_f1_disease"].notna().any():
        ax.plot(df["epoch"], df["val_macro_f1_disease"], color="#3b5b7a", label="val macro-F1 disease")
    if df["val_macro_f1_risk"].notna().any():
        ax.plot(df["epoch"], df["val_macro_f1_risk"], color="#b5542b", label="val macro-F1 risk")
    ax.plot(df["epoch"], df["val_monitor"], color="#1d1c1a", linestyle="--", label="monitor")
    ax.set_ylim(0, 1)
    ax.set_xlabel("epoch")
    ax.set_ylabel("macro-F1")
    ax.legend(frameon=False)
    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
