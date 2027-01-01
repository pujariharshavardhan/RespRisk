"""Attention-weight plots (spec AC-6.2). Owner: WP7.

::

    from resprisk.explain import attention
    t = attention.frame_times(cfg, n_steps=15)           # centre of each attention step in seconds (0-4 s)
    attention.attention_figure(cfg, data, preds, clips, out_path)   # results/fig_attention.png

The acoustic branch pools the 251 Mel frames four times (251 -> 15 time steps); step ``j`` covers frames
``[j*16, (j+1)*16)`` i.e. seconds ``[j*16*hop/sr, ...)``. The figure shows, for the same clips as the
Grad-CAM grid, the Mel-spectrogram on top and the 15 attention weights (which sum to 1) as a step plot
against time underneath, sharing the time axis.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from resprisk.explain import common
from resprisk.explain.gradcam import draw_mel

log = logging.getLogger(__name__)


def frame_times(cfg: Any, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """``(edges (n_steps+1,), centres (n_steps,))`` in seconds for ``n_steps`` attention steps over the clip."""
    n_frames = int(cfg.mel.n_frames)
    hop_s = float(cfg.mel.hop_length) / float(cfg.audio.sample_rate)
    frames_per_step = n_frames // int(n_steps)
    edges = np.arange(int(n_steps) + 1) * frames_per_step * hop_s
    edges[-1] = min(edges[-1], float(cfg.audio.clip_seconds))
    centres = 0.5 * (edges[:-1] + edges[1:])
    return edges, centres


def attention_figure(cfg: Any, data: Mapping[str, Any], preds: Mapping[str, Any], clips: list[dict],
                     out_path: Optional[Path] = None) -> dict:
    """``results/fig_attention.png``: Mel on top, attention weight vs time underneath, per clip."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    attn = preds.get("attn")
    if attn is None:
        raise ValueError("the model exposes no attn_weights output (acoustic variant must be 'full')")
    attn = np.asarray(attn, dtype=np.float32)
    out_path = Path(out_path) if out_path else common.results_dir(cfg) / "fig_attention.png"
    n = len(clips)
    per_row = max(1, int(cfg.explain.clips_per_class))
    nrow = int(np.ceil(n / per_row))
    edges, centres = frame_times(cfg, attn.shape[1])
    fig = plt.figure(figsize=(3.6 * per_row, 3.0 * nrow))
    outer = fig.add_gridspec(nrow, per_row, hspace=0.6, wspace=0.3, top=0.93 if nrow > 1 else 0.82)
    t_max = common.clip_seconds(cfg)
    for i, clip in enumerate(clips):
        r, c = divmod(i, per_row)
        inner = outer[r, c].subgridspec(2, 1, height_ratios=[2.2, 1.0], hspace=0.08)
        ax_m = fig.add_subplot(inner[0])
        ax_a = fig.add_subplot(inner[1], sharex=ax_m)
        row = clip["row"]
        draw_mel(ax_m, np.asarray(data["mel"][row], dtype=np.float32), cfg)
        ax_m.set_ylabel("Mel bin", fontsize=7)
        ax_m.tick_params(labelbottom=False, labelsize=7, colors=common.INK_SOFT)
        w = attn[row]
        ax_a.stairs(w, edges, fill=True, color=common.ACCENT, alpha=0.35, baseline=0)
        ax_a.stairs(w, edges, color=common.ACCENT, lw=1.6)
        ax_a.set_xlim(0.0, t_max)
        ax_a.set_ylim(0.0, max(float(w.max()) * 1.25, 1e-3))
        ax_a.set_xlabel("time (s)", fontsize=7)
        ax_a.set_ylabel("attention", fontsize=7)
        ax_a.tick_params(labelsize=7, colors=common.INK_SOFT)
        ax_a.grid(axis="y", color=common.GRID, lw=0.6)
        for ax in (ax_m, ax_a):
            for s in ax.spines.values():
                s.set_edgecolor(common.GRID)
        pred = int(preds["pred_disease"][row])
        peak = float(centres[int(np.argmax(w))])
        ax_m.set_title(f"{common.disease_name(clip['label'])} -> pred {common.disease_name(pred)}; "
                       f"peak at {peak:.2f} s", fontsize=8, color=common.INK)
    fig.suptitle(f"Temporal attention weights ({attn.shape[1]} steps over {t_max:.0f} s) for the Grad-CAM clips",
                 fontsize=10, color=common.INK)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    rows = [c["row"] for c in clips]
    peaks = [float(centres[int(np.argmax(attn[r]))]) for r in rows]
    ent = [float(-(attn[r] * np.log(attn[r] + 1e-12)).sum() / np.log(attn.shape[1])) for r in rows]
    return {"file": out_path, "peaks_s": peaks, "mean_peak_s": float(np.mean(peaks)) if peaks else float("nan"),
            "mean_norm_entropy": float(np.mean(ent)) if ent else float("nan"), "n_steps": int(attn.shape[1]),
            "max_weight_mean": float(np.mean([attn[r].max() for r in rows])) if rows else float("nan")}
