"""Sub-command ``calibrate``: temperature scaling, ECE, Brier, reliability diagrams (spec AC-5.5). Owner: WP6.

Usage::

    python -m resprisk calibrate [--quick] [--exps B3,F]

``run(cfg, exps=("B3", "F")) -> DataFrame`` for every trained experiment in ``exps``, per head present:

* validation probabilities from the saved model on the **val** split (``make_dataset``), logits taken as
  ``log(p)`` (the softmax output's log is the logit up to a per-row constant, which temperature scaling
  does not see);
* ``fit_temperature(logits, y, grid)``: one scalar ``T`` per head on the grid ``cfg.eval.temperature_grid``
  = ``[start, stop, step]`` (0.5 .. 5.0 step 0.01) minimising the validation NLL;
* before / after on the **test** split from ``<preds>/<exp>_test.npz`` (the same run as every other table):
  ``ece(p, y, bins)`` with ``cfg.eval.calibration_bins`` equal-width confidence bins (gap between accuracy
  and confidence of the top class, weighted by bin mass) and ``brier(p, y)`` (multi-class sum of squares,
  mean over samples);
* ``<results>/table_calibration.csv`` (``exp,head,temperature,ece_before,ece_after,brier_before,
  brier_after`` + ``nll_before,nll_after,n_val,n_test``), ``fig_reliability_<exp>_<head>.png``,
  ``<models>/temperature_<exp>.json`` (``{disease: T, risk: T}``; a head the model lacks is omitted).

Pure functions (``fit_temperature``, ``apply_temperature``, ``ece``, ``brier``, ``nll``) take NumPy arrays and
import no TensorFlow, so they are unit-tested on synthetic logits.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from resprisk.eval import predict as pred_mod
from resprisk.eval.predict import apply_temperature

log = logging.getLogger(__name__)

COLUMNS = ["exp", "head", "temperature", "ece_before", "ece_after", "brier_before", "brier_after",
           "nll_before", "nll_after", "n_val", "n_test"]
DEFAULT_EXPS = ("B3", "F")
EPS = 1e-12


# ---------------------------------------------------------------- CLI
def register(subparsers) -> None:
    p = subparsers.add_parser("calibrate", help="temperature scaling and reliability")
    p.add_argument("--exps", default=",".join(DEFAULT_EXPS), help="comma-separated experiment ids")


def main(cfg: Any, exps: str = ",".join(DEFAULT_EXPS), **kwargs: Any) -> int:
    from resprisk.data.card import setup_logging

    setup_logging()
    run(cfg, exps=[e.strip() for e in exps.split(",") if e.strip()])
    return 0


# ---------------------------------------------------------------- pure functions
def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def scale_logits(logits: np.ndarray, T: float) -> np.ndarray:
    return softmax(np.asarray(logits, dtype=np.float64) / float(T))


def nll(p: np.ndarray, y: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, None)).mean()) if len(y) else float("nan")


def grid_values(grid: Iterable[float]) -> np.ndarray:
    start, stop, step = [float(g) for g in grid]
    n = int(round((stop - start) / step)) + 1
    return np.round(start + step * np.arange(n), 6)


def fit_temperature(logits: np.ndarray, y: np.ndarray, grid: Iterable[float] = (0.5, 5.0, 0.01)) -> dict:
    """Grid search of the scalar temperature minimising the NLL of ``softmax(logits / T)`` on ``y``."""
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    values = grid_values(grid)
    losses = np.array([nll(scale_logits(logits, T), y) for T in values])
    best = int(np.nanargmin(losses))
    return {"temperature": float(values[best]), "nll": float(losses[best]), "nll_at_1": nll(scale_logits(logits, 1.0), y),
            "grid": [float(values[0]), float(values[-1]), float(values[1] - values[0]) if len(values) > 1 else 0.0]}


def reliability(p: np.ndarray, y: np.ndarray, bins: int) -> pd.DataFrame:
    """Per equal-width confidence bin: ``lo, hi, count, confidence, accuracy``."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    hit = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, int(bins) - 1)
    rows = []
    for b in range(int(bins)):
        m = idx == b
        rows.append({"lo": edges[b], "hi": edges[b + 1], "count": int(m.sum()),
                     "confidence": float(conf[m].mean()) if m.any() else np.nan,
                     "accuracy": float(hit[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error on the top-class confidence with equal-width bins."""
    r = reliability(p, y, bins)
    n = r["count"].sum()
    if n == 0:
        return float("nan")
    valid = r["count"] > 0
    return float(((r.loc[valid, "count"] / n) * (r.loc[valid, "accuracy"] - r.loc[valid, "confidence"]).abs()).sum())


def brier(p: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier score: mean over samples of the sum of squared errors against the one-hot target."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    if len(y) == 0:
        return float("nan")
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((p - onehot) ** 2).sum(axis=1).mean())


def logits_from_probs(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(np.asarray(p, dtype=np.float64), EPS, None))


# ---------------------------------------------------------------- figures
def plot_reliability(p_before: np.ndarray, p_after: np.ndarray, y: np.ndarray, bins: int, path: Path,
                     title: str = "") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.4, 4.2), dpi=120)
    ax.plot([0, 1], [0, 1], color="#9a9893", linewidth=0.8, linestyle="--", label="perfect calibration")
    for p, colour, label in ((p_before, "#b5542b", "before"), (p_after, "#3b5b7a", "after temperature")):
        r = reliability(p, y, bins).dropna(subset=["accuracy"])
        ax.plot(r["confidence"], r["accuracy"], color=colour, linewidth=1.6, marker="o", markersize=4,
                label=f"{label} (ECE {ece(p, y, bins):.3f})")
    ax.set_xlabel("confidence (top class)")
    ax.set_ylabel("accuracy in bin")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- driver
def validation_probs(cfg: Any, exp: str) -> dict[str, dict]:
    """``{head: {"y", "p"}}`` on the val split from the saved model (no preds file exists for val)."""
    from resprisk.eval.run import predict_neural

    res = predict_neural(cfg, exp, split="val")
    out = {}
    if res["p_disease"] is not None:
        out["disease"] = {"y": res["y_disease"].astype(np.int64), "p": res["p_disease"]}
    if res["p_risk"] is not None and res["y_risk"] is not None:
        out["risk"] = {"y": np.asarray(res["y_risk"]).astype(np.int64), "p": res["p_risk"]}
    return out


def calibrate_experiment(cfg: Any, exp: str, write: bool = True) -> list[dict]:
    from resprisk.eval.run import load_exp_preds, results_dir

    bins = int(cfg.eval.calibration_bins)
    grid = list(cfg.eval.temperature_grid)
    val = validation_probs(cfg, exp)
    test = load_exp_preds(cfg, exp)
    rows, temps = [], {}
    for head in ("disease", "risk"):
        if head not in val:
            continue
        fit = fit_temperature(logits_from_probs(val[head]["p"]), val[head]["y"], grid)
        T = fit["temperature"]
        temps[head] = T
        row = {"exp": exp, "head": head, "temperature": T, "n_val": int(len(val[head]["y"])),
               "ece_before": np.nan, "ece_after": np.nan, "brier_before": np.nan, "brier_after": np.nan,
               "nll_before": np.nan, "nll_after": np.nan, "n_test": 0}
        if head in test:
            y, p0 = test[head]["y"], test[head]["p"]
            p1 = apply_temperature(p0, T)
            row.update({"ece_before": ece(p0, y, bins), "ece_after": ece(p1, y, bins),
                        "brier_before": brier(p0, y), "brier_after": brier(p1, y),
                        "nll_before": nll(p0, y), "nll_after": nll(p1, y), "n_test": int(len(y))})
            if write:
                plot_reliability(p0, p1, y, bins, results_dir(cfg) / f"fig_reliability_{exp}_{head}.png",
                                 f"{exp}: {head} head, test split, T = {T:.2f}")
        else:
            log.warning("calibrate %s/%s: no test preds (run `evaluate` first); temperature fitted only", exp, head)
        rows.append(row)
        log.info("calibrate %s/%s: T=%.2f ECE %.4f -> %.4f Brier %.4f -> %.4f", exp, head, T, row["ece_before"],
                 row["ece_after"], row["brier_before"], row["brier_after"])
    if write and temps:
        path = pred_mod.temperature_path(cfg, exp)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(temps, indent=1) + "\n", encoding="utf-8")
    return rows


def run(cfg: Any, exps: Iterable[str] = DEFAULT_EXPS, write: bool = True) -> pd.DataFrame:
    from resprisk.eval.run import neural_available, results_dir
    from resprisk.seed import seed_everything

    seed_everything(cfg)
    rows = []
    for exp in exps:
        if not neural_available(cfg, exp):
            log.warning("calibrate: %s not trained, skipped", exp)
            continue
        rows.extend(calibrate_experiment(cfg, exp, write=write))
    df = pd.DataFrame(rows, columns=COLUMNS)
    if write:
        df.round(4).to_csv(results_dir(cfg) / "table_calibration.csv", index=False, lineterminator="\n")
    return df


__all__ = ["run", "fit_temperature", "apply_temperature", "ece", "brier", "nll", "reliability", "softmax",
           "scale_logits", "logits_from_probs", "grid_values", "COLUMNS"]
