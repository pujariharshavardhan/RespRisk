"""Sub-command ``evaluate``: test-set metrics, tables, McNemar, timing (spec AC-5.1 to AC-5.3, AC-5.8).

Owner: WP6. Contract 2.5.

Usage::

    python -m resprisk evaluate [--quick] [--force] [--no-timing] [--ablation]

``evaluate(cfg, force=False, timing=True) -> dict``:

1. ``build_preds``: every trained experiment (neural: ``<runs>/<exp>/run.json`` + ``<models>/<exp>.keras``;
   classical: the WP4 artefacts) is run on the **test split exactly once** and its predictions saved to
   ``<preds>/<exp>_test.npz`` (contract 2.5 keys; ``y_risk`` -1 and ``p_risk`` empty where absent). The
   B1 / B2 preds files written by WP4 (``B1_xgb_test``, ``B2_disease_test``, ``B2_risk_test``) are reused;
   ``B1_rf_test.npz`` is produced here from ``b1_rf.joblib``. An existing preds file is kept unless
   ``force`` so later statistics always read the same run. Missing experiments are logged and skipped.
2. ``build_tables``: everything below is computed from the preds files alone (no model is touched):
   ``table_r_reproduction.csv`` (``exp,source,accuracy,macro_precision,macro_recall,macro_f1,macro_auc``,
   rows B1_rf, B1_xgb, B3, A1-A4 with ``source = ours`` plus ``source = reported`` rows for B3 / A1-A4 from
   ``report/number_sources.txt`` ``paper.table5.*``: Full -> B3, A -> A1, B -> A2, C -> A3, D -> A4),
   ``table_m_main.csv`` (``exp,fusion,heads,lambda,d_accuracy,d_macro_f1,d_macro_auc,d_mcc,r_accuracy,
   r_macro_f1,r_qwk,r_high_recall,r_macro_auc``, rows B2, B3, A5, A6, A7, F, F_l05, F_l20, F_md; empty cells
   where a head does not exist), ``per_class_<exp>_<head>.csv`` for every experiment and head,
   ``fig_cm_<exp>_<head>.png`` and ``fig_roc_<exp>_<head>.png`` for B3 and F (both heads where present),
   and ``per_class_reported_disease.csv`` from the Paper's Table 4.
3. ``resprisk.eval.mcnemar.run`` -> ``mcnemar.json``; ``resprisk.eval.timing.run`` -> ``timing.json``.

``--ablation`` runs ``resprisk.eval.ablation.run`` instead (AC-5.7).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

from resprisk.data.labels import DISEASE, DISEASE_DISPLAY, RISK, RISK_DISPLAY
from resprisk.eval import metrics as metrics_mod
from resprisk.eval import predict as pred_mod

log = logging.getLogger(__name__)

NEURAL = ("B3", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "F", "F_l05", "F_l20", "F_md")
CLASSICAL_PREDS = {"B1_rf": "B1_rf_test", "B1_xgb": "B1_xgb_test", "B2_disease": "B2_disease_test",
                   "B2_risk": "B2_risk_test"}
TABLE_R_EXPS = ("B1_rf", "B1_xgb", "B3", "A1", "A2", "A3", "A4")
REPORTED_MAP = {"B3": "full", "A1": "A", "A2": "B", "A3": "C", "A4": "D"}
TABLE_M_EXPS = ("B2", "B3", "A5", "A6", "A7", "F", "F_l05", "F_l20", "F_md")
TABLE_R_COLUMNS = ["exp", "source", "accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_auc"]
TABLE_M_COLUMNS = ["exp", "fusion", "heads", "lambda", "d_accuracy", "d_macro_f1", "d_macro_auc", "d_mcc",
                   "r_accuracy", "r_macro_f1", "r_qwk", "r_high_recall", "r_macro_auc"]
FIGURE_EXPS = ("B3", "F")
HEAD_NAMES = {"disease": DISEASE, "risk": RISK}
HEAD_DISPLAY = {"disease": [DISEASE_DISPLAY[c] for c in DISEASE], "risk": [RISK_DISPLAY[c] for c in RISK]}
INK, ACCENT = "#1d1c1a", "#3b5b7a"
CLASS_COLOURS = ["#3b5b7a", "#b5542b", "#5f8a5f", "#8a6d9e", "#b08a2e"]   # fixed order = label order


# ---------------------------------------------------------------- CLI
def register(subparsers) -> None:
    p = subparsers.add_parser("evaluate", help="test-set metrics, tables, McNemar, timing")
    p.add_argument("--ablation", action="store_true", help="run the clinical-overlap ablation instead (AC-5.7)")
    p.add_argument("--force", action="store_true", help="recompute preds files that already exist")
    p.add_argument("--no-timing", action="store_true", help="skip the inference timing")


def main(cfg: Any, ablation: bool = False, force: bool = False, no_timing: bool = False, **kwargs: Any) -> int:
    from resprisk.data.card import setup_logging

    setup_logging()
    if ablation:
        from resprisk.eval import ablation as ablation_mod

        ablation_mod.run(cfg, force=force)
        return 0
    evaluate(cfg, force=force, timing=not no_timing)
    return 0


# ---------------------------------------------------------------- availability
def results_dir(cfg: Any) -> Path:
    out = cfg.resolve(cfg.paths.results)
    out.mkdir(parents=True, exist_ok=True)
    return out


def neural_available(cfg: Any, exp: str) -> bool:
    from resprisk.train import run as train_run

    return (train_run.run_dir(cfg, exp) / "run.json").is_file() and train_run.model_path(cfg, exp).is_file()


def available_experiments(cfg: Any) -> list[str]:
    from resprisk.train import classical

    out = []
    if classical.model_path(cfg, "b1_rf").is_file():
        out.append("B1_rf")
    if classical.model_path(cfg, "b1_xgb").is_file():
        out.append("B1_xgb")
    if classical.model_path(cfg, "b2_disease").is_file() and classical.model_path(cfg, "b2_risk").is_file():
        out.append("B2")
    out.extend(e for e in NEURAL if neural_available(cfg, e))
    return out


# ---------------------------------------------------------------- preds
def _risk_labels(cfg: Any, index: pd.DataFrame) -> Optional[np.ndarray]:
    try:
        from resprisk.clinical.table import align_clinical

        return align_clinical(cfg, index)[1]
    except (FileNotFoundError, KeyError, ImportError) as exc:
        log.info("risk labels unavailable (%s); y_risk = -1", exc)
        return None


def predict_neural(cfg: Any, exp: str, split: str = "test", model=None) -> dict:
    """Run ``<exp>`` on ``split`` through ``make_dataset``: ``{index, y_disease, p_disease, y_risk, p_risk, heads}``."""
    from resprisk.data.dataset import make_dataset
    from resprisk.models import registry
    from resprisk.train import run as train_run

    cfg_e = train_run.with_exp(cfg, exp)
    spec = registry.exp_spec(cfg_e)
    heads = spec["heads"]
    need_clin, need_risk = "C" in spec["branches"], "risk" in heads
    arrays = train_run.clinical_arrays(cfg_e, (split,), need_clin, need_risk)
    clin, risk = arrays[split]
    ds = make_dataset(cfg_e, split, cfg_e.exp, augment=False, shuffle=False, seed=cfg.seed, clinical=clin, risk=risk)
    model = model if model is not None else train_run.load_model(cfg_e, exp)
    ys, ps = pred_mod.predict_dataset(model, ds, heads)
    index = ds.index
    y_d = index["label_index"].to_numpy(dtype=np.int32)
    y_r = risk if risk is not None else _risk_labels(cfg, index)
    return {"exp": exp, "split": split, "index": index, "heads": heads, "y_disease": y_d,
            "p_disease": ps.get("disease") if "disease" in heads else None,
            "y_risk": y_r, "p_risk": ps.get("risk") if "risk" in heads else None}


def predict_b1_rf(cfg: Any) -> dict:
    from resprisk.train import classical

    d = classical.b1_data(cfg)
    X, y, index = d["test"]
    model = classical.load_model(cfg, "b1_rf")
    return {"exp": "B1_rf", "split": "test", "index": index, "heads": ["disease"], "y_disease": y,
            "p_disease": model.predict_proba(X).astype(np.float32), "y_risk": _risk_labels(cfg, index), "p_risk": None}


def write_preds(cfg: Any, res: dict) -> Path:
    return pred_mod.save_preds(cfg, res["exp"], res["split"], res["index"], res["y_disease"], res["p_disease"],
                               res["y_risk"], res["p_risk"])


def build_preds(cfg: Any, force: bool = False, exps: Optional[Iterable[str]] = None) -> dict:
    """``{exp: preds path}`` for every available experiment; existing files kept unless ``force``."""
    available = available_experiments(cfg)
    wanted = list(exps) if exps is not None else available
    out: dict[str, Optional[Path]] = {}
    for exp in wanted:
        if exp not in available:
            log.info("evaluate: %s not trained, skipped", exp)
            out[exp] = None
            continue
        names = ["B2_disease", "B2_risk"] if exp == "B2" else [exp]
        for name in names:
            path = pred_mod.preds_path(cfg, name, "test")
            if path.is_file() and not force:
                log.info("evaluate: %s preds exist (%s), reused", name, path.name)
                out[name] = path
                continue
            if name in ("B1_xgb", "B2_disease", "B2_risk"):
                log.warning("evaluate: %s preds missing although the model exists; retrain B1/B2 "
                            "(`train --exp B1|B2`) to regenerate %s", name, path.name)
                out[name] = None
                continue
            res = predict_b1_rf(cfg) if name == "B1_rf" else predict_neural(cfg, name)
            out[name] = write_preds(cfg, res)
            log.info("evaluate: %s -> %s (%d test rows)", name, out[name].name, len(res["index"]))
    return out


# ---------------------------------------------------------------- tables
def reported_table5() -> dict[str, dict[str, float]]:
    from resprisk.train.run import reported_numbers

    rep = reported_numbers("paper.table5")
    out: dict[str, dict[str, float]] = {}
    for key, item in rep.items():
        variant, metric = key.split(".", 1)
        out.setdefault(variant, {})[metric] = float(item["value"])
    return out


def reported_table4() -> pd.DataFrame:
    from resprisk.train.run import reported_numbers

    rep = reported_numbers("paper.table4")
    rows = []
    for c in DISEASE:
        get = lambda m: rep.get(f"{c}.{m}", {}).get("value", np.nan)  # noqa: E731
        rows.append({"class": c, "precision": get("precision"), "recall": get("recall"), "f1": get("f1"),
                     "support": get("support"), "auc": get("auc")})
    return pd.DataFrame(rows)


def exp_meta(cfg: Any, exp: str) -> dict:
    """``{fusion, heads, lambda}`` for the Table M columns from ``configs/<exp>.yaml``."""
    if exp == "B2":
        return {"fusion": "none", "heads": "disease,risk", "lambda": np.nan}
    from resprisk.train import run as train_run

    e = train_run.with_exp(cfg, exp).exp
    heads = [str(h) for h in e.heads]
    lam = float(e.lambda_risk) if (e.lambda_risk is not None and "risk" in heads) else np.nan
    return {"fusion": str(e.fusion), "heads": ",".join(heads), "lambda": lam}


def load_exp_preds(cfg: Any, exp: str) -> dict[str, dict]:
    """``{head: {"y", "p"}}`` from the preds file(s) of ``exp`` (B2 merges its two files)."""
    out: dict[str, dict] = {}
    names = {"disease": "B2_disease", "risk": "B2_risk"} if exp == "B2" else {"disease": exp, "risk": exp}
    for head, name in names.items():
        pr = pred_mod.load_preds(cfg, name)
        if pr is not None and pred_mod.has_head(pr, head):
            out[head] = {"y": pr[f"y_{head}"].astype(np.int64), "p": pr[f"p_{head}"].astype(np.float32)}
    return out


def table_r(cfg: Any, write: bool = True) -> pd.DataFrame:
    rows = []
    for exp in TABLE_R_EXPS:
        heads = load_exp_preds(cfg, exp)
        if "disease" not in heads:
            log.info("table R: %s has no disease preds, skipped", exp)
            continue
        m = metrics_mod.disease_metrics(heads["disease"]["y"], heads["disease"]["p"])
        rows.append({"exp": exp, "source": "ours", **{k: m[k] for k in TABLE_R_COLUMNS[2:]}})
    rep = reported_table5()
    for exp, variant in REPORTED_MAP.items():
        r = rep.get(variant)
        if not r:
            continue
        rows.append({"exp": exp, "source": "reported", "accuracy": r.get("accuracy", np.nan),
                     "macro_precision": np.nan, "macro_recall": np.nan, "macro_f1": r.get("macro_f1", np.nan),
                     "macro_auc": r.get("macro_auc", np.nan)})
    df = pd.DataFrame(rows, columns=TABLE_R_COLUMNS)
    if write:
        df.round(4).to_csv(results_dir(cfg) / "table_r_reproduction.csv", index=False, lineterminator="\n")
    return df


def table_m(cfg: Any, write: bool = True) -> pd.DataFrame:
    rows = []
    for exp in TABLE_M_EXPS:
        heads = load_exp_preds(cfg, exp)
        if not heads:
            log.info("table M: %s has no preds, skipped", exp)
            continue
        row: dict[str, Any] = {"exp": exp, **exp_meta(cfg, exp)}
        if "disease" in heads:
            d = metrics_mod.disease_metrics(heads["disease"]["y"], heads["disease"]["p"])
            row.update({"d_accuracy": d["accuracy"], "d_macro_f1": d["macro_f1"], "d_macro_auc": d["macro_auc"],
                        "d_mcc": d["mcc"]})
        if "risk" in heads:
            r = metrics_mod.risk_metrics(heads["risk"]["y"], heads["risk"]["p"])
            row.update({"r_accuracy": r["accuracy"], "r_macro_f1": r["macro_f1"], "r_qwk": r["qwk"],
                        "r_high_recall": r["high_recall"], "r_macro_auc": r["macro_auc"]})
        rows.append(row)
    df = pd.DataFrame(rows, columns=TABLE_M_COLUMNS)
    if write:
        df.round(4).to_csv(results_dir(cfg) / "table_m_main.csv", index=False, lineterminator="\n")
    return df


def per_class_tables(cfg: Any, exps: Optional[Iterable[str]] = None) -> dict[str, Path]:
    out = {}
    exps = list(exps) if exps is not None else [*TABLE_R_EXPS, *TABLE_M_EXPS]
    for exp in dict.fromkeys(exps):
        for head, d in load_exp_preds(cfg, exp).items():
            df = metrics_mod.per_class(d["y"], d["p"], HEAD_NAMES[head])
            path = results_dir(cfg) / f"per_class_{exp}_{head}.csv"
            df.round(4).to_csv(path, index=False, lineterminator="\n")
            out[f"{exp}_{head}"] = path
    rep = reported_table4()
    if rep["f1"].notna().any():
        path = results_dir(cfg) / "per_class_reported_disease.csv"
        rep.to_csv(path, index=False, lineterminator="\n")
        out["reported_disease"] = path
    return out


# ---------------------------------------------------------------- figures
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_confusion(y, p, names: list[str], path: Path, title: str = "") -> Path:
    from sklearn.metrics import confusion_matrix

    plt = _plt()
    k = len(names)
    cm = confusion_matrix(np.asarray(y), np.asarray(p).argmax(axis=1), labels=list(range(k)))
    fig, ax = plt.subplots(figsize=(1.1 * k + 2.2, 1.1 * k + 1.6), dpi=120)
    ax.imshow(cm, cmap="Blues", vmin=0)                     # one hue, light -> dark = magnitude
    for i in range(k):
        for j in range(k):
            dark = cm[i, j] > cm.max() * 0.6 if cm.max() else False
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9, color="white" if dark else INK)
    ax.set_xticks(range(k), names, rotation=30, ha="right")
    ax.set_yticks(range(k), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_roc(y, p, names: list[str], path: Path, title: str = "") -> Path:
    from sklearn.metrics import roc_curve

    plt = _plt()
    y, p = np.asarray(y), np.asarray(p)
    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=120)
    for c, name in enumerate(names):
        pos = (y == c).astype(int)
        colour = CLASS_COLOURS[c % len(CLASS_COLOURS)]
        if 0 < pos.sum() < len(y):
            fpr, tpr, _ = roc_curve(pos, p[:, c])
            auc = metrics_mod.per_class_auc(y, p, p.shape[1])[c]
            ax.plot(fpr, tpr, color=colour, linewidth=1.6, label=f"{name} (AUC {auc:.3f})")
        else:
            ax.plot([], [], color=colour, linewidth=1.6, label=f"{name} (no ROC: class absent)")
    ax.plot([0, 1], [0, 1], color="#9a9893", linewidth=0.8, linestyle="--")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def figures(cfg: Any, exps: Iterable[str] = FIGURE_EXPS) -> dict[str, Path]:
    out = {}
    for exp in exps:
        for head, d in load_exp_preds(cfg, exp).items():
            names = HEAD_DISPLAY[head]
            cm = results_dir(cfg) / f"fig_cm_{exp}_{head}.png"
            roc = results_dir(cfg) / f"fig_roc_{exp}_{head}.png"
            plot_confusion(d["y"], d["p"], names, cm, f"{exp}: {head} head, test split (n = {len(d['y'])})")
            plot_roc(d["y"], d["p"], names, roc, f"{exp}: {head} head, one-vs-rest ROC")
            out[f"cm_{exp}_{head}"], out[f"roc_{exp}_{head}"] = cm, roc
    return out


# ---------------------------------------------------------------- driver
def build_tables(cfg: Any) -> dict:
    """Tables and figures from the preds files alone."""
    return {"table_r": table_r(cfg), "table_m": table_m(cfg), "per_class": per_class_tables(cfg),
            "figures": figures(cfg)}


def evaluate(cfg: Any, force: bool = False, timing: bool = True) -> dict:
    from resprisk.eval import mcnemar as mcnemar_mod
    from resprisk.eval import timing as timing_mod
    from resprisk.seed import seed_everything

    seed_everything(cfg)
    out: dict[str, Any] = {"preds": build_preds(cfg, force=force)}
    out.update(build_tables(cfg))
    out["mcnemar"] = mcnemar_mod.run(cfg)
    if timing:
        try:
            out["timing"] = timing_mod.run(cfg)
        except FileNotFoundError as exc:
            log.warning("timing skipped: %s", exc)
            out["timing"] = None
    log.info("evaluate: Table R %d rows, Table M %d rows", len(out["table_r"]), len(out["table_m"]))
    return out
