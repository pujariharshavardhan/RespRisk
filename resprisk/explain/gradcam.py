"""Grad-CAM over the Mel-spectrogram (spec AC-6.1, contract 2.6). Owner: WP7.

::

    from resprisk.explain import gradcam
    hm = gradcam.heatmap(model, {"mel": mel, "hand": hand_scaled, "clin": clin_scaled}, "disease", class_index=None)
    rgb = gradcam.overlay(mel, hm, alpha=0.4)         # uint8 (128, 251, 3), low frequencies at the bottom
    s = gradcam.to_png_base64(rgb)                    # "iVBORw0..." (no data: prefix)
    s = gradcam.mel_png_base64(mel)                   # greyscale Mel alone, same geometry
    gradcam.gradcam_grid(cfg, models, data, preds, out_path)   # results/fig_gradcam_grid.png

``heatmap`` works on the plain model or on ``explain_model(model)`` (any model with branch A): a
sub-model ``inputs -> (conv layer output, heads)`` is built once per (model, layer) and cached; the
gradient of the chosen head's class probability (``class_index`` None = argmax) with respect to the
``layer`` feature map (``conv_block4``: ``(16, 31, 128)``) is taken with ``tf.GradientTape``; channel
weights are the spatial mean of the gradient, the map is ``relu(sum_c w_c A_c)``, bilinearly resized
to ``(128, 251)`` and min-max normalised to ``[0, 1]`` (a constant map stays all zeros). Inputs are
single samples without the batch axis (``mel (128, 251)`` or ``(128, 251, 1)``, ``hand (70,)``,
``clin (13,)`` already scaled); the other inputs are held at the sample's values. ``heatmaps`` is the
batched variant used by the grid and the sanity check.

Image conventions: the Mel array has frequency along axis 0 (bin 0 = lowest) and time along axis 1.
``overlay`` / ``mel_png_base64`` flip the rows so the image shows low frequencies at the bottom
(matplotlib ``origin="lower"``), Mel in greyscale underneath, the heat map in the ``inferno`` colour map
blended with ``alpha``.
"""
from __future__ import annotations

import base64
import io
import logging
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from resprisk.explain import common

log = logging.getLogger(__name__)

DEFAULT_LAYER = "conv_block4"
_CAM_MODELS: dict[tuple[int, str], Any] = {}


# ---------------------------------------------------------------- core
def cam_model(model, layer: str = DEFAULT_LAYER):
    """``keras.Model(inputs -> [layer output, {head: prob}])`` on the trained graph (cached per model)."""
    from tensorflow import keras

    from resprisk.models import registry

    key = (id(model), str(layer))
    cached = _CAM_MODELS.get(key)
    if cached is not None and cached[0] is model:
        return cached[1]
    try:
        feat = model.get_layer(layer).output
    except ValueError as exc:
        raise ValueError(f"model {model.name} has no layer {layer!r} (Grad-CAM needs branch A)") from exc
    heads = {k: v for k, v in registry._outputs_dict(model).items() if k in ("disease", "risk")}
    sub = keras.Model(inputs=model.input, outputs=[feat, heads], name=f"{model.name}_cam")
    _CAM_MODELS[key] = (model, sub)
    return sub


def _as_batch(inputs: Mapping[str, Any], expected: list[str]) -> dict:
    batch = {}
    for name in expected:
        if name not in inputs:
            raise ValueError(f"Grad-CAM inputs lack {name!r}; model expects {expected}")
        arr = np.asarray(inputs[name], dtype=np.float32)
        if name == "mel":
            if arr.ndim == 2:
                arr = arr[None, :, :, None]
            elif arr.ndim == 3:
                arr = arr[None] if arr.shape[-1] == 1 else arr[..., None]
        elif arr.ndim == 1:
            arr = arr[None]
        batch[name] = arr
    return batch


def heatmaps(model, inputs: Mapping[str, np.ndarray], head: str = "disease",
             class_index: Optional[np.ndarray | int] = None, layer: str = DEFAULT_LAYER,
             size: Optional[tuple[int, int]] = None) -> np.ndarray:
    """Batched Grad-CAM: ``inputs`` with a leading batch axis (``mel (k,128,251[,1])`` ...) ->
    ``(k, 128, 251)`` float32 in [0, 1]; ``class_index`` scalar, ``(k,)`` or None (per-sample argmax)."""
    import tensorflow as tf

    sub = cam_model(model, layer)
    expected = common.model_input_names(model)
    batch = {}
    for name in expected:
        if name not in inputs:
            raise ValueError(f"Grad-CAM inputs lack {name!r}; model expects {expected}")
        arr = np.asarray(inputs[name], dtype=np.float32)
        if name == "mel" and arr.ndim == 3:
            arr = arr[..., None]
        batch[name] = tf.convert_to_tensor(arr)
    k = int(batch["mel"].shape[0])
    h, w = size or (int(batch["mel"].shape[1]), int(batch["mel"].shape[2]))
    with tf.GradientTape() as tape:
        feat, heads = sub(batch, training=False)
        if head not in heads:
            raise ValueError(f"model {model.name} has no head {head!r}; heads: {list(heads)}")
        prob = heads[head]
        if class_index is None:
            idx = tf.argmax(prob, axis=1, output_type=tf.int32)
        else:
            idx = tf.convert_to_tensor(np.broadcast_to(np.asarray(class_index, dtype=np.int32), (k,)))
        target = tf.gather(prob, idx, axis=1, batch_dims=1)
        score = tf.reduce_sum(target)          # samples are independent in inference mode
    grads = tape.gradient(score, feat)
    if grads is None:
        raise RuntimeError("no gradient reached the Grad-CAM layer")
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)          # (k,1,1,C)
    cam = tf.nn.relu(tf.reduce_sum(weights * feat, axis=-1, keepdims=True))   # (k,h',w',1)
    cam = tf.image.resize(cam, (h, w), method="bilinear")[..., 0]
    cam = np.asarray(cam, dtype=np.float32)
    return normalise(cam)


def normalise(cam: np.ndarray) -> np.ndarray:
    """Per-map min-max to [0, 1]; a constant map becomes all zeros."""
    cam = np.asarray(cam, dtype=np.float32)
    single = cam.ndim == 2
    if single:
        cam = cam[None]
    lo = cam.min(axis=(1, 2), keepdims=True)
    hi = cam.max(axis=(1, 2), keepdims=True)
    span = hi - lo
    out = np.where(span > 1e-12, (cam - lo) / np.where(span > 1e-12, span, 1.0), 0.0).astype(np.float32)
    out = np.clip(out, 0.0, 1.0)
    return out[0] if single else out


def heatmap(model, inputs: Mapping[str, Any], head: str = "disease", class_index: Optional[int] = None,
            layer: str = DEFAULT_LAYER) -> np.ndarray:
    """Grad-CAM for one sample -> ``(128, 251)`` float32 in [0, 1] (contract 2.6)."""
    expected = common.model_input_names(model)
    batch = _as_batch(inputs, expected)
    return heatmaps(model, batch, head=head, class_index=None if class_index is None else int(class_index),
                    layer=layer)[0]


# ---------------------------------------------------------------- images
def _grey(mel: np.ndarray) -> np.ndarray:
    mel = np.asarray(mel, dtype=np.float32)
    if mel.ndim == 3:
        mel = mel[..., 0]
    lo, hi = float(mel.min()), float(mel.max())
    g = (mel - lo) / (hi - lo) if hi > lo else np.zeros_like(mel)
    return g


def overlay(mel: np.ndarray, heatmap_: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """uint8 RGB ``(128, 251, 3)``: greyscale Mel with the heat map blended on top, low frequencies at the
    bottom row of the image (``origin="lower"``)."""
    import matplotlib

    grey = _grey(mel)
    hm = np.clip(np.asarray(heatmap_, dtype=np.float32), 0.0, 1.0)
    if hm.shape != grey.shape:
        raise ValueError(f"heatmap shape {hm.shape} != mel shape {grey.shape}")
    base = np.repeat(grey[..., None], 3, axis=-1)
    colour = matplotlib.colormaps[common.CAM_CMAP](hm)[..., :3]
    a = float(alpha) * np.sqrt(hm)[..., None]   # transparent where the map is cold, alpha at the peak
    rgb = (1.0 - a) * base + a * colour
    rgb = np.flipud(rgb)
    return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def mel_rgb(mel: np.ndarray) -> np.ndarray:
    """uint8 greyscale RGB of the Mel alone (same geometry as ``overlay``)."""
    grey = np.flipud(_grey(mel))
    return (np.repeat(grey[..., None], 3, axis=-1) * 255.0 + 0.5).astype(np.uint8)


def to_png_base64(rgb: np.ndarray) -> str:
    """uint8 RGB array -> base64 PNG string (no ``data:`` prefix)."""
    from PIL import Image

    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB" if arr.ndim == 3 else "L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def from_png_base64(s: str) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(base64.b64decode(s))))


def mel_png_base64(mel: np.ndarray) -> str:
    return to_png_base64(mel_rgb(mel))


# ---------------------------------------------------------------- grid figure
def band_bins(cfg: Any) -> tuple[float, float]:
    n = int(cfg.mel.n_mels)
    return (common.mel_bin_of_hz(common.BAND_HZ[0], n), common.mel_bin_of_hz(common.BAND_HZ[1], n))


def draw_mel(ax, mel: np.ndarray, cfg: Any, cmap: str = common.MEL_CMAP):
    t_max = common.clip_seconds(cfg)
    ax.imshow(np.asarray(mel, dtype=np.float32), origin="lower", aspect="auto", cmap=cmap,
              extent=[0.0, t_max, 0, int(cfg.mel.n_mels)], interpolation="nearest")


def draw_band(ax, cfg: Any):
    lo, hi = band_bins(cfg)
    for b in (lo, hi):
        ax.axhline(b, color="#ffffff", lw=1.0, ls="--", alpha=0.9)
    ax.text(0.03, hi + 1.5, f"{int(common.BAND_HZ[0])}-{int(common.BAND_HZ[1])} Hz", color="#ffffff",
            fontsize=7, va="bottom")


def gradcam_grid(cfg: Any, models: Mapping[str, Any], data: Mapping[str, Any], preds: Mapping[str, Any],
                 out_path: Optional[Path] = None, clips: Optional[list[dict]] = None) -> dict:
    """``results/fig_gradcam_grid.png``: ``clips_per_class`` test clips per class, Mel + overlay side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per_class = int(cfg.explain.clips_per_class)
    clips = clips if clips is not None else common.select_clips(data["y"], preds["pred_disease"], per_class)
    rows = [c["row"] for c in clips]
    model = models["model_F"]
    inputs = common.model_inputs(data, rows, keys=tuple(common.model_input_names(model)))
    maps = heatmaps(model, inputs, head="disease", class_index=None, layer=str(cfg.explain.gradcam_layer))
    out_path = Path(out_path) if out_path else common.results_dir(cfg) / "fig_gradcam_grid.png"

    n = len(clips)
    ncol = 2 * per_class
    nrow = max(1, int(np.ceil(n / per_class)))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.3 * nrow), squeeze=False)
    t_max = common.clip_seconds(cfg)
    for i, clip in enumerate(clips):
        r, c = divmod(i, per_class)
        ax_m, ax_o = axes[r][2 * c], axes[r][2 * c + 1]
        mel = np.asarray(data["mel"][clip["row"]], dtype=np.float32)
        draw_mel(ax_m, mel, cfg)
        ax_o.imshow(overlay(mel, maps[i], alpha=0.4)[::-1], origin="lower", aspect="auto",
                    extent=[0.0, t_max, 0, int(cfg.mel.n_mels)], interpolation="nearest")
        for ax in (ax_m, ax_o):
            draw_band(ax, cfg)
            ax.set_xlabel("time (s)", fontsize=7)
            ax.tick_params(labelsize=7, colors=common.INK_SOFT)
            for s in ax.spines.values():
                s.set_edgecolor(common.GRID)
        ax_m.set_ylabel("Mel bin", fontsize=7)
        ax_o.set_yticks([])
        pred = int(preds["pred_disease"][clip["row"]])
        p = float(preds["p_disease"][clip["row"]][pred])
        tag = "correct" if clip["correct"] else "misclassified"
        ax_m.set_title(f"{common.disease_name(clip['label'])} - Mel ({Path(str(data['index'].iloc[clip['row']]['filepath'])).stem})",
                       fontsize=8, color=common.INK)
        ax_o.set_title(f"Grad-CAM: pred {common.disease_name(pred)} p={p:.2f} ({tag})", fontsize=8, color=common.INK)
    for j in range(n, nrow * per_class):
        r, c = divmod(j, per_class)
        axes[r][2 * c].axis("off")
        axes[r][2 * c + 1].axis("off")
    fig.suptitle(f"Grad-CAM ({cfg.explain.gradcam_layer}) on the disease head - {data.get('split', 'test')} split, "
                 f"dashed lines mark {int(common.BAND_HZ[0])}-{int(common.BAND_HZ[1])} Hz", fontsize=10, color=common.INK)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    band = band_bins(cfg)
    inside = [float(m[int(band[0]):int(np.ceil(band[1])) + 1].mean()) for m in maps]
    outside = [float(np.concatenate([m[:int(band[0])].ravel(), m[int(np.ceil(band[1])) + 1:].ravel()]).mean())
               if (int(band[0]) > 0 or int(np.ceil(band[1])) + 1 < m.shape[0]) else float("nan") for m in maps]
    return {"file": out_path, "clips": clips, "maps": maps, "band_bins": band,
            "band_mass_inside": float(np.mean(inside)), "band_mass_outside": float(np.nanmean(outside)),
            "n_correct": int(sum(c["correct"] for c in clips))}
