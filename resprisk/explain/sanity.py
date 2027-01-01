"""Randomisation sanity check for Grad-CAM (spec AC-6.5, Plan section 7). Owner: WP7.

::

    from resprisk.explain import sanity
    res = sanity.run(cfg, models, data, preds)     # results/sanity_check.json + fig_sanity_check.png
    res["mean_rank_corr"], res["mean_ssim"], res["passed"]

Grad-CAM maps for ``explain.sanity_clips`` test clips (the first rows of the split, in index order) are
computed from the trained F and from an F with re-initialised weights (``keras.models.clone_model``,
which rebuilds every layer from its config with fresh initialisers; the clone is seeded from
``cfg.seed``). Per pair: Spearman rank correlation (``scipy.stats.spearmanr`` over the flattened maps)
and SSIM (``skimage.metrics.structural_similarity`` when available, else a windowed numpy SSIM with the
same 7x7 uniform window and constants). ``passed`` = ``mean_rank_corr < explain.sanity_max_corr`` (soft
target; a map that does not change under randomisation would show the explanation reflects the input,
not the learned weights - Adebayo et al., 2018).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from resprisk.explain import common, gradcam

log = logging.getLogger(__name__)


def random_copy(model, seed: int = 0):
    """Same architecture, freshly initialised weights (``keras.models.clone_model``)."""
    from tensorflow import keras

    keras.utils.set_random_seed(int(seed))
    clone = keras.models.clone_model(model)
    return clone


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    r = spearmanr(a, b).statistic
    return float(0.0 if np.isnan(r) else r)


def ssim(a: np.ndarray, b: np.ndarray, data_range: float = 1.0, win: int = 7) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    try:
        from skimage.metrics import structural_similarity

        return float(structural_similarity(a, b, data_range=data_range, win_size=win))
    except ImportError:  # pragma: no cover - numpy fallback
        return float(_ssim_numpy(a, b, data_range, win))


def _ssim_numpy(a: np.ndarray, b: np.ndarray, data_range: float, win: int) -> float:
    from scipy.ndimage import uniform_filter

    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_a, mu_b = uniform_filter(a, win), uniform_filter(b, win)
    n = win * win
    cov_norm = n / (n - 1)
    var_a = cov_norm * (uniform_filter(a * a, win) - mu_a ** 2)
    var_b = cov_norm * (uniform_filter(b * b, win) - mu_b ** 2)
    cov = cov_norm * (uniform_filter(a * b, win) - mu_a * mu_b)
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    pad = (win - 1) // 2
    return s[pad:-pad, pad:-pad].mean() if pad else s.mean()


def compare_maps(trained: np.ndarray, random: np.ndarray) -> list[dict]:
    return [{"rank_corr": rank_corr(t, r), "ssim": ssim(t, r)} for t, r in zip(trained, random)]


def run(cfg: Any, models: Mapping[str, Any], data: Mapping[str, Any], preds: Mapping[str, Any],
        out_dir: Optional[Path] = None, n_clips: Optional[int] = None, rows: Optional[list[int]] = None) -> dict:
    out_dir = Path(out_dir) if out_dir else common.results_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = models["model_F"]
    n_clips = int(n_clips or cfg.explain.sanity_clips)
    rows = list(rows) if rows is not None else list(range(min(n_clips, len(data["y"]))))
    layer = str(cfg.explain.gradcam_layer)
    keys = tuple(common.model_input_names(model))
    inputs = common.model_inputs(data, rows, keys=keys)
    cls = np.asarray(preds["pred_disease"])[rows]
    maps_t = gradcam.heatmaps(model, inputs, head="disease", class_index=cls, layer=layer)
    rnd = random_copy(model, seed=int(cfg.seed))
    maps_r = gradcam.heatmaps(rnd, inputs, head="disease", class_index=cls, layer=layer)
    per_clip = compare_maps(maps_t, maps_r)
    for i, row in enumerate(rows):
        per_clip[i].update({"row": int(row), "filepath": str(data["index"].iloc[row]["filepath"]),
                            "label": common.disease_name(int(data["y"][row])), "pred": common.disease_name(int(cls[i]))})
    threshold = float(cfg.explain.sanity_max_corr)
    mean_rc = float(np.mean([c["rank_corr"] for c in per_clip])) if per_clip else float("nan")
    mean_ss = float(np.mean([c["ssim"] for c in per_clip])) if per_clip else float("nan")
    result = {"per_clip": per_clip, "mean_rank_corr": mean_rc, "mean_ssim": mean_ss,
              "passed": bool(mean_rc < threshold), "threshold": threshold, "n_clips": len(rows),
              "layer": layer, "split": data.get("split", "test"), "seed": int(cfg.seed)}
    json_path = out_dir / "sanity_check.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    fig_path = sanity_figure(cfg, data, rows, maps_t, maps_r, per_clip, out_dir / "fig_sanity_check.png", result)
    result.update({"json": json_path, "fig": fig_path})
    log.info("sanity check: mean rank corr %.3f (threshold %.2f) -> %s; mean SSIM %.3f", mean_rc, threshold,
             "passed" if result["passed"] else "NOT passed", mean_ss)
    return result


def sanity_figure(cfg: Any, data: Mapping[str, Any], rows: list[int], maps_t: np.ndarray, maps_r: np.ndarray,
                  per_clip: list[dict], out_path: Path, result: Mapping[str, Any], max_rows: int = 10) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = min(len(rows), max_rows)
    fig, axes = plt.subplots(k, 3, figsize=(10.5, 2.0 * k), squeeze=False)
    t_max = common.clip_seconds(cfg)
    ext = [0.0, t_max, 0, int(cfg.mel.n_mels)]
    for i in range(k):
        mel = np.asarray(data["mel"][rows[i]], np.float32)
        gradcam.draw_mel(axes[i][0], mel, cfg)
        axes[i][1].imshow(gradcam.overlay(mel, maps_t[i])[::-1], origin="lower", aspect="auto", extent=ext)
        axes[i][2].imshow(gradcam.overlay(mel, maps_r[i])[::-1], origin="lower", aspect="auto", extent=ext)
        axes[i][0].set_title(f"{per_clip[i]['label']} (row {rows[i]})", fontsize=8, color=common.INK)
        axes[i][1].set_title("trained F", fontsize=8, color=common.INK)
        axes[i][2].set_title(f"random init: rho={per_clip[i]['rank_corr']:.2f}, SSIM={per_clip[i]['ssim']:.2f}",
                             fontsize=8, color=common.INK)
        for j, ax in enumerate(axes[i]):
            ax.tick_params(labelsize=6, colors=common.INK_SOFT)
            if j:
                ax.set_yticks([])
            if i == k - 1:
                ax.set_xlabel("time (s)", fontsize=7)
            else:
                ax.set_xticks([])
            for s in ax.spines.values():
                s.set_edgecolor(common.GRID)
        axes[i][0].set_ylabel("Mel bin", fontsize=7)
    fig.suptitle(f"Grad-CAM randomisation check: mean rank corr {result['mean_rank_corr']:.3f} "
                 f"(pass < {result['threshold']:.2f}: {'yes' if result['passed'] else 'no'}), mean SSIM {result['mean_ssim']:.3f}",
                 fontsize=10, color=common.INK)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
