"""SHAP over the 83-d tabular vector (handcrafted 70 || clinical 13) of the fusion model F (spec AC-6.4,
F14, contract 2.6). Owner: WP7.

::

    from resprisk.explain import shap_tabular as st
    files = st.run_global(cfg, models, split="test")        # figures, CSV, waterfalls, B2 TreeExplainer
    res = st.explain_one(cfg, models, {"mel": mel, "hand_scaled": hand, "clin_scaled": clin},
                         target="disease", nsamples=128)
    res["names"], res["values"], res["base_value"], res["top"]     # (83,), (83,), float, [(name, value) x 8]

Method (F14): ``shap.KernelExplainer`` on a function ``f(X_tab)`` that evaluates F with the sample's own
Mel-spectrogram fixed and the 83-d tabular vector varied. Because the acoustic branch depends only on the
Mel, ``f`` runs the acoustic branch once (``attn_context`` embedding) and evaluates the trained tabular
graph ``{ctx, hand, clin} -> heads`` (``head_model``) in batches of 256 rows; the result is numerically
identical to a full forward pass with the Mel tiled, and ~100x faster (about 0.1 s for ``nsamples=128``
with 20 background rows on 2 vCPU). Background = ``shap.kmeans(train tabular rows, explain.shap_background_k)``
(cached in ``models["shap_background"]`` and in ``<models>/shap_background.npz`` so the app does not need
the train cache). Targets: ``"disease"`` = probability of the predicted disease class of the sample,
``"risk"`` = probability of the High tier; both are computed together from one explainer call.

``run_global`` explains the first ``explain.shap_max_samples`` (quick: ``quick.shap_max_samples``) rows of
``split`` with ``nsamples = explain.shap_nsamples`` (quick: ``quick.shap_nsamples``) and writes
``fig_shap_global_<target>.png`` (beeswarm + mean |SHAP| bar), ``shap_top_features.csv``
(``target,rank,feature,mean_abs_shap``), ``fig_shap_waterfall_<i>.png`` for ``explain.shap_waterfalls``
patients (predicted High-risk first, then Low-risk; target = P(High)) and ``fig_shap_b2_<head>.png`` from
``shap.TreeExplainer`` on the B2 XGBoost models; ``shap_values_<split>.npz`` keeps the raw values.
"""
from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import numpy as np
import pandas as pd

from resprisk.data.labels import NUM_CLIN, NUM_HAND, NUM_RISK, RISK, RISK_DISPLAY
from resprisk.explain import common

log = logging.getLogger(__name__)
logging.getLogger("shap").setLevel(logging.WARNING)      # shap logs every phi vector at INFO

TARGETS = ("disease", "risk")
HIGH = RISK.index("high")
LOW = RISK.index("low")
N_TOP = 8
BATCH = 256
BACKGROUND_FILE = "shap_background.npz"
_TAB_MODELS: dict[int, tuple] = {}


# ---------------------------------------------------------------- tabular sub-model
def tabular_model(model) -> tuple:
    """``(ctx_model: {mel} -> ctx, head_model: {ctx, hand, clin} -> heads)`` on the trained graph of F."""
    from tensorflow import keras

    from resprisk.models import registry

    cached = _TAB_MODELS.get(id(model))
    if cached is not None and cached[0] is model:
        return cached[1], cached[2]
    inputs = model.input
    if not isinstance(inputs, dict) or not {"mel", "hand", "clin"} <= set(inputs):
        raise ValueError("SHAP on the tabular vector needs a model with mel, hand and clin inputs (F)")
    try:
        ctx = model.get_layer("attn_context").output[0]
    except ValueError:
        ctx = model.get_layer("acoustic_gap").output
    heads = {k: v for k, v in registry._outputs_dict(model).items() if k in ("disease", "risk")}
    ctx_model = keras.Model(inputs={"mel": inputs["mel"]}, outputs=ctx, name=f"{model.name}_ctx")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)      # Keras notes the dict key "ctx" != the tensor's name
        head_model = keras.Model(inputs={"ctx": ctx, "hand": inputs["hand"], "clin": inputs["clin"]}, outputs=heads,
                                 name=f"{model.name}_tabular")
    _TAB_MODELS[id(model)] = (model, ctx_model, head_model)
    return ctx_model, head_model


def acoustic_context(model, mel: np.ndarray) -> np.ndarray:
    """``(256,)`` acoustic embedding of one Mel ``(128, 251)``."""
    ctx_model, _ = tabular_model(model)
    mel = np.asarray(mel, dtype=np.float32)
    mel = mel.reshape(1, mel.shape[0], mel.shape[1], 1) if mel.ndim == 2 else mel.reshape(1, *mel.shape[-3:])
    return np.asarray(ctx_model({"mel": mel}, training=False), dtype=np.float32)[0]


def head_probs(model, ctx: np.ndarray, X_tab: np.ndarray, batch: int = BATCH) -> dict:
    """``{disease (m,5), risk (m,3)}`` for ``m`` tabular rows with the acoustic embedding ``ctx`` fixed."""
    _, head_model = tabular_model(model)
    X_tab = np.asarray(X_tab, dtype=np.float32)
    m = len(X_tab)
    out: dict[str, list] = {}
    for start in range(0, m, batch):
        xb = X_tab[start:start + batch]
        res = head_model({"ctx": np.repeat(ctx[None].astype(np.float32), len(xb), 0),
                          "hand": xb[:, :NUM_HAND], "clin": xb[:, NUM_HAND:NUM_HAND + NUM_CLIN]}, training=False)
        for k, v in res.items():
            out.setdefault(k, []).append(np.asarray(v, dtype=np.float32))
    return {k: np.concatenate(v) for k, v in out.items()}


def make_f(model, mel: np.ndarray, disease_class: int) -> Callable[[np.ndarray], np.ndarray]:
    """``f(X_tab) -> (m, 2)``: columns = P(disease = ``disease_class``), P(risk = High) with the Mel fixed."""
    ctx = acoustic_context(model, mel)
    has_risk = "risk" in tabular_model(model)[1].output

    def f(X_tab: np.ndarray) -> np.ndarray:
        probs = head_probs(model, ctx, np.atleast_2d(X_tab))
        d = probs["disease"][:, int(disease_class)]
        r = probs["risk"][:, HIGH] if has_risk else np.zeros_like(d)
        return np.stack([d, r], axis=1).astype(np.float64)

    return f


# ---------------------------------------------------------------- background
def background_path(cfg: Any) -> Path:
    return cfg.resolve(cfg.paths.models) / BACKGROUND_FILE


def build_background(cfg: Any, models: Mapping[str, Any], k: Optional[int] = None) -> np.ndarray:
    """k-means (``explain.shap_background_k``) of the train tabular rows -> ``(k, 83)`` float32."""
    import shap

    data = common.split_inputs(cfg, "train", models)
    X = np.concatenate([data["hand"], data["clin"]], axis=1).astype(np.float32)
    k = int(k or cfg.explain.shap_background_k)
    k = max(1, min(k, len(X)))
    if k < int(cfg.explain.shap_background_k):
        log.warning("shap background: only %d train rows, using k=%d", len(X), k)
    bg = shap.kmeans(X, k)
    return np.asarray(bg.data, dtype=np.float32)


def get_background(cfg: Any, models: dict, k: Optional[int] = None, save: bool = True) -> np.ndarray:
    """Background rows: ``models["shap_background"]`` -> ``<models>/shap_background.npz`` -> rebuilt from the
    train cache (and saved)."""
    bg = models.get("shap_background")
    if bg is not None:
        return np.asarray(bg, dtype=np.float32)
    path = background_path(cfg)
    if path.is_file():
        with np.load(path) as z:
            bg = np.asarray(z["background"], dtype=np.float32)
        if bg.shape[1] == NUM_HAND + NUM_CLIN:
            models["shap_background"] = bg
            return bg
        log.warning("%s has width %d, rebuilding", path, bg.shape[1])
    bg = build_background(cfg, models, k)
    models["shap_background"] = bg
    if save:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, background=bg, names=np.array(common.tabular_names(), dtype=object))
    return bg


# ---------------------------------------------------------------- core explain
def explain_sample(models: Mapping[str, Any], background: np.ndarray, mel: np.ndarray, x_tab: np.ndarray,
                   nsamples: int, disease_class: Optional[int] = None, seed: int = 0) -> dict:
    """KernelExplainer for one sample -> ``{values (83,2), base_values (2,), disease_class, p}``."""
    import shap

    model = models["model_F"]
    x_tab = np.asarray(x_tab, dtype=np.float32).reshape(1, -1)
    if x_tab.shape[1] != NUM_HAND + NUM_CLIN:
        raise ValueError(f"tabular vector must have {NUM_HAND + NUM_CLIN} entries, got {x_tab.shape[1]}")
    ctx = acoustic_context(model, mel)
    probs = head_probs(model, ctx, x_tab)
    if disease_class is None:
        disease_class = int(np.argmax(probs["disease"][0]))
    f = make_f(model, mel, int(disease_class))
    explainer = shap.KernelExplainer(f, background, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")        # LARS "degenerate regressor" notes from shap's feature selection
        sv = explainer.shap_values(x_tab, nsamples=int(nsamples), silent=True)
    sv = np.asarray(sv, dtype=np.float32)
    if sv.ndim == 3:                       # (1, 83, 2)
        values = sv[0]
    elif sv.ndim == 2 and sv.shape[0] == 2:   # legacy list-of-outputs
        values = sv.T
    else:
        values = sv.reshape(NUM_HAND + NUM_CLIN, -1)
    base = np.asarray(explainer.expected_value, dtype=np.float32).reshape(-1)
    return {"values": values, "base_values": base, "disease_class": int(disease_class),
            "p_disease": probs["disease"][0], "p_risk": probs.get("risk", np.zeros((1, NUM_RISK), np.float32))[0]}


def _pred_inputs(pred: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    mel = pred.get("mel")
    hand = pred.get("hand_scaled", pred.get("hand"))
    clin = pred.get("clin_scaled", pred.get("clin"))
    if mel is None or hand is None or clin is None:
        raise ValueError("pred_inputs needs mel (128,251), hand_scaled (70,) and clin_scaled (13,)")
    mel = np.asarray(mel, dtype=np.float32)
    mel = mel[..., 0] if mel.ndim == 3 else mel
    x_tab = np.concatenate([np.asarray(hand, np.float32).reshape(-1), np.asarray(clin, np.float32).reshape(-1)])
    return mel, x_tab


def explain_one(cfg: Any, models: dict, pred_inputs: Mapping[str, Any], target: str = "disease",
                nsamples: Optional[int] = None) -> dict:
    """Per-request SHAP for the app (contract 2.6): ``{names (83,), values (83,), base_value, top: [(name,
    value) x 8], target, class_index, class_name, prob, nsamples, seconds}``.

    ``pred_inputs``: ``mel (128,251)`` z-scored dB Mel, ``hand_scaled (70,)``, ``clin_scaled (13,)`` (the
    keys ``hand`` / ``clin`` are accepted as aliases and must already be scaled). ``target`` ``"disease"``
    explains the probability of the predicted disease class, ``"risk"`` the probability of High risk.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    t0 = time.time()
    nsamples = int(nsamples or cfg.app.shap_nsamples)
    mel, x_tab = _pred_inputs(pred_inputs)
    bg = get_background(cfg, models)
    res = explain_sample(models, bg, mel, x_tab, nsamples, seed=int(cfg.seed))
    col = TARGETS.index(target)
    names = common.tabular_names()
    values = res["values"][:, col].astype(np.float32)
    order = np.argsort(-np.abs(values))[:N_TOP]
    if target == "disease":
        class_index, class_name, prob = res["disease_class"], common.disease_name(res["disease_class"]), float(res["p_disease"][res["disease_class"]])
    else:
        class_index, class_name, prob = HIGH, RISK_DISPLAY["high"], float(res["p_risk"][HIGH])
    return {"names": names, "values": values, "base_value": float(res["base_values"][col]),
            "top": [(names[i], float(values[i])) for i in order], "target": target, "class_index": int(class_index),
            "class_name": class_name, "prob": prob, "nsamples": nsamples, "seconds": time.time() - t0,
            "data": x_tab.astype(np.float32)}


# ---------------------------------------------------------------- global run
def _select_waterfall_rows(pred_risk: Optional[np.ndarray], true_risk: Optional[np.ndarray], n_rows: int,
                           k: int) -> list[tuple[int, str]]:
    """``[(row, "High"|"Low")]``: predicted High first, then Low; topped up from true tiers, then any row."""
    k = max(0, int(k))
    n_low = max(1, k // 3) if k >= 2 else (1 if k == 1 else 0)
    n_high = k - n_low
    chosen: list[tuple[int, str]] = []
    used: set[int] = set()

    def take(tier_idx: int, tiers: Optional[np.ndarray], want: int, tag: str):
        if tiers is None:
            return
        for r in np.flatnonzero(np.asarray(tiers) == tier_idx):
            if sum(1 for _, t in chosen if t == tag) >= want:
                break
            if int(r) not in used:
                chosen.append((int(r), tag))
                used.add(int(r))

    for tiers in (pred_risk, true_risk):
        take(HIGH, tiers, n_high, "High")
        take(LOW, tiers, n_low, "Low")
    for r in range(n_rows):
        if len(chosen) >= k:
            break
        if r not in used:
            chosen.append((r, "any"))
            used.add(r)
    return chosen[:k]


def run_global(cfg: Any, models: dict, split: str = "test", data: Optional[Mapping[str, Any]] = None,
               preds: Optional[Mapping[str, Any]] = None, out_dir: Optional[Path] = None,
               max_samples: Optional[int] = None, nsamples: Optional[int] = None) -> dict:
    """Global SHAP over ``split`` (capped), waterfalls and the B2 TreeExplainer view -> files dict."""
    out_dir = Path(out_dir) if out_dir else common.results_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = data if data is not None else common.split_inputs(cfg, split, models)
    preds = preds if preds is not None else common.predict_split(cfg, models, data)
    max_samples = int(max_samples or common.quick_value(cfg, "shap_max_samples"))
    nsamples = int(nsamples or common.quick_value(cfg, "shap_nsamples"))
    n = min(max_samples, len(data["y"]))
    names = common.tabular_names()
    bg = get_background(cfg, models)
    t0 = time.time()
    X = np.concatenate([data["hand"][:n], data["clin"][:n]], axis=1).astype(np.float32)
    values = np.zeros((n, len(names), 2), np.float32)
    bases = np.zeros((n, 2), np.float32)
    classes = np.zeros(n, np.int64)
    for i in range(n):
        res = explain_sample(models, bg, np.asarray(data["mel"][i], np.float32), X[i], nsamples,
                             disease_class=int(preds["pred_disease"][i]), seed=int(cfg.seed))
        values[i], bases[i], classes[i] = res["values"], res["base_values"], res["disease_class"]
    seconds = time.time() - t0
    log.info("SHAP: %d samples x nsamples %d in %.1f s", n, nsamples, seconds)
    files: dict[str, Any] = {"n": n, "nsamples": nsamples, "seconds": seconds, "split": split}

    rows = []
    top: dict[str, list] = {}
    for col, target in enumerate(TARGETS):
        v = values[:, :, col]
        mean_abs = np.abs(v).mean(axis=0)
        order = np.argsort(-mean_abs)
        for rank, j in enumerate(order, start=1):
            rows.append({"target": target, "rank": rank, "feature": names[j], "mean_abs_shap": float(mean_abs[j])})
        top[target] = [(names[j], float(mean_abs[j])) for j in order[:N_TOP]]
        files[f"fig_shap_global_{target}"] = global_figure(v, X, names, bases[:, col], out_dir / f"fig_shap_global_{target}.png",
                                                           target, split, n, nsamples)
    csv_path = out_dir / "shap_top_features.csv"
    pd.DataFrame(rows, columns=["target", "rank", "feature", "mean_abs_shap"]).to_csv(csv_path, index=False, float_format="%.6f")
    files["shap_top_features"] = csv_path
    files["top"] = top
    np.savez(out_dir / f"shap_values_{split}.npz", values=values, base_values=bases, data=X, disease_class=classes,
             names=np.array(names, dtype=object), rows=np.arange(n))

    # waterfalls (target: P(High))
    k = int(cfg.explain.shap_waterfalls)
    pred_risk = preds.get("pred_risk")
    chosen = _select_waterfall_rows(None if pred_risk is None else pred_risk[:n], data["risk"][:n], n, k)
    files["waterfalls"] = []
    for i, (row, tag) in enumerate(chosen):
        col = TARGETS.index("risk")
        title = (f"Waterfall {i}: row {row} ({tag}-risk; predicted {common.risk_name(int(pred_risk[row])) if pred_risk is not None else '-'}, "
                 f"true {common.risk_name(int(data['risk'][row]))}) - P(High) = "
                 f"{float(preds['p_risk'][row][HIGH]) if preds.get('p_risk') is not None else float('nan'):.2f}")
        path = waterfall_figure(values[row, :, col], bases[row, col], X[row], names, out_dir / f"fig_shap_waterfall_{i}.png", title)
        files["waterfalls"].append({"file": path, "row": int(row), "tier": tag})

    # B2 TreeExplainer
    files["b2"] = {}
    for head in ("disease", "risk"):
        b2 = models.get(f"b2_{head}")
        if b2 is None:
            log.warning("B2 %s model missing: skipping fig_shap_b2_%s.png", head, head)
            continue
        files["b2"][head] = b2_figure(b2, data["clin"], head, out_dir / f"fig_shap_b2_{head}.png")
    return files


# ---------------------------------------------------------------- figures
def _style(ax):
    ax.tick_params(labelsize=7, colors=common.INK_SOFT)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_edgecolor(common.GRID)


def global_figure(values: np.ndarray, X: np.ndarray, names: list[str], base: np.ndarray, out_path: Path,
                  target: str, split: str, n: int, nsamples: int, max_display: int = 15) -> Path:
    """Beeswarm (left) + mean |SHAP| bar (right) for one target."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    label = "P(predicted disease class)" if target == "disease" else "P(High risk)"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 0.33 * max_display + 2.2), gridspec_kw={"width_ratios": [1.5, 1.0]})
    try:
        import shap

        expl = shap.Explanation(values=values, base_values=base, data=X, feature_names=names)
        shap.plots.beeswarm(expl, max_display=max_display, ax=ax1, show=False, color_bar=True, plot_size=None)
    except Exception as exc:  # pragma: no cover - plotting fallback
        log.warning("shap beeswarm failed (%s); drawing a strip plot instead", exc)
        _strip_fallback(ax1, values, names, max_display)
    ax1.set_title(f"SHAP values per sample - {label}", fontsize=9, color=common.INK)
    mean_abs = np.abs(values).mean(axis=0)
    order = np.argsort(-mean_abs)[:max_display][::-1]
    ax2.barh(np.arange(len(order)), mean_abs[order], color=common.ACCENT, height=0.62)
    ax2.set_yticks(np.arange(len(order)))
    ax2.set_yticklabels([names[j] for j in order], fontsize=7)
    ax2.set_xlabel("mean |SHAP|", fontsize=8)
    ax2.set_title(f"Mean |SHAP| ({split} split, n={n}, nsamples={nsamples})", fontsize=9, color=common.INK)
    ax2.grid(axis="x", color=common.GRID, lw=0.6)
    ax2.set_axisbelow(True)
    _style(ax2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _strip_fallback(ax, values: np.ndarray, names: list[str], max_display: int):
    mean_abs = np.abs(values).mean(axis=0)
    order = np.argsort(-mean_abs)[:max_display][::-1]
    rng = np.random.default_rng(0)
    for y, j in enumerate(order):
        ax.scatter(values[:, j], y + rng.uniform(-0.2, 0.2, len(values)), s=10, color=common.ACCENT, alpha=0.7)
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([names[j] for j in order], fontsize=7)
    ax.axvline(0, color=common.INK_SOFT, lw=0.8)
    ax.set_xlabel("SHAP value", fontsize=8)
    _style(ax)


def waterfall_figure(values: np.ndarray, base_value: float, x: np.ndarray, names: list[str], out_path: Path,
                     title: str = "", max_display: int = 12) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.close("all")
    try:
        import shap

        expl = shap.Explanation(values=np.asarray(values, np.float64), base_values=float(base_value),
                                data=np.asarray(x, np.float64), feature_names=list(names))
        shap.plots.waterfall(expl, max_display=max_display, show=False)
        fig = plt.gcf()
    except Exception as exc:  # pragma: no cover - plotting fallback
        log.warning("shap waterfall failed (%s); drawing a bar chart instead", exc)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        order = np.argsort(-np.abs(values))[:max_display][::-1]
        ax.barh(np.arange(len(order)), values[order],
                color=[common.ACCENT if v >= 0 else common.ACCENT_2 for v in values[order]], height=0.62)
        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels([f"{names[j]} = {x[j]:.2f}" for j in order], fontsize=7)
        ax.axvline(0, color=common.INK_SOFT, lw=0.8)
        ax.set_xlabel(f"SHAP value (base {base_value:.3f})", fontsize=8)
        _style(ax)
    if title:
        fig.suptitle(title, fontsize=9, color=common.INK)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


def b2_shap(b2_model, clin: np.ndarray) -> np.ndarray:
    """TreeExplainer SHAP values ``(n, 13, n_classes)`` for a B2 XGBoost model."""
    import shap

    sv = np.asarray(shap.TreeExplainer(b2_model).shap_values(np.asarray(clin, np.float32)))
    if sv.ndim == 2:
        sv = sv[..., None]
    elif sv.ndim == 3 and sv.shape[0] != len(clin):      # legacy list-of-classes layout
        sv = np.transpose(sv, (1, 2, 0))
    return sv


def b2_figure(b2_model, clin: np.ndarray, head: str, out_path: Path) -> Path:
    """Mean |SHAP| of each clinical feature per class (stacked bars) from the B2 TreeExplainer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from resprisk.clinical.encode import CLINICAL_NAMES

    sv = b2_shap(b2_model, clin)
    n_cls = sv.shape[2]
    per_class = np.abs(sv).mean(axis=0)          # (13, n_cls)
    order = np.argsort(-per_class.sum(axis=1))[::-1]
    class_names = [common.disease_name(i) for i in range(n_cls)] if head == "disease" else [common.risk_name(i) for i in range(n_cls)]
    palette = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    left = np.zeros(len(order))
    for c in range(n_cls):
        vals = per_class[order, c]
        ax.barh(np.arange(len(order)), vals, left=left, color=palette[c % len(palette)], label=class_names[c],
                height=0.62, edgecolor="#ffffff", linewidth=0.8)
        left += vals
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([CLINICAL_NAMES[j] for j in order], fontsize=7)
    ax.set_xlabel("mean |SHAP| (log-odds), summed over classes", fontsize=8)
    ax.set_title(f"B2 ({head}) XGBoost - TreeExplainer on the 13 clinical features (n={len(clin)})", fontsize=9, color=common.INK)
    ax.legend(fontsize=7, frameon=False, title="class", title_fontsize=7)
    ax.grid(axis="x", color=common.GRID, lw=0.6)
    ax.set_axisbelow(True)
    _style(ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path
