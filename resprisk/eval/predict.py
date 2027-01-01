"""Single-clip prediction and shared prediction helpers (contract 2.5). Owner: WP6.

Used by the app (WP8), the explainability package (WP7) and every ``resprisk.eval`` module::

    from resprisk.eval import predict
    models = predict.load_models(cfg)                     # once at startup
    out = predict.predict_one(cfg, "clip.wav", form, models=models)
    out = predict.predict_one(cfg, (wave_array, orig_sr), form, models=models)   # in-memory upload

``load_models(cfg)`` -> ``{model_F, explain_F, hand_scaler, clin_scaler, temperature, b2_disease, b2_risk}``:
``model_F`` is ``<models>/F.keras``, ``explain_F`` the same graph with ``attn_weights`` and ``gate`` exposed,
the scalers the JSON dicts of WP3 / WP4, ``temperature`` the ``{disease: T, risk: T}`` dict of
``<models>/temperature_F.json`` (``None`` when ``calibrate`` has not run), ``b2_disease`` / ``b2_risk`` the
XGBoost estimators (``None`` when B2 was not trained).

``predict_one(cfg, wav_path_or_array, form, models=None, apply_temperature=True)`` -> ::

    {p_disease (5,), disease, disease_display, p_risk (3,), risk, risk_display,
     gate (3,), attn (15,), mel (128, 251), hand (70,) scaled, clin (13,) scaled, temperature_applied}

``wav_path_or_array`` is a path (``features.audio.load_clip``) or a tuple ``(array, orig_sr)`` /
``{"wave": array, "sr": orig_sr}`` of raw samples (``features.audio.preprocess_array``; uploads are never
written to disk). ``form`` goes through ``clinical.encode.form_to_row`` (bounds from
``cfg.clinical.app_bounds``; raises ``FormError``). Temperature scaling: ``softmax(log(p) / T)`` per head
with the saved ``T`` (the softmax output's log is the logit up to a constant). The same preprocessing
functions as training / evaluation are used, which is what the parity test of AC-7.3 checks.

Shared helpers: ``predict_dataset(model, ds, heads)`` runs a ``make_dataset`` dataset through a model
(eval mode, batch order preserved) and returns ``({head: y}, {head: p})``; ``preds_path``, ``save_preds``,
``load_preds`` handle the ``<preds>/<exp>_<split>.npz`` files of contract 2.5; ``apply_temperature``.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from resprisk.data.labels import (DISEASE, DISEASE_DISPLAY, NUM_DISEASE, NUM_RISK, RISK, RISK_DISPLAY)

log = logging.getLogger(__name__)

PRED_KEYS = ("y_disease", "p_disease", "y_risk", "p_risk", "filepaths", "patient_ids")
TEMPERATURE_FILE = "temperature_{exp}.json"


# ---------------------------------------------------------------- temperature
def temperature_path(cfg: Any, exp: str = "F") -> Path:
    return cfg.resolve(cfg.paths.models) / TEMPERATURE_FILE.format(exp=exp)


def load_temperature(cfg: Any, exp: str = "F") -> Optional[dict]:
    path = temperature_path(cfg, exp)
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return {k: float(v) for k, v in data.items() if v is not None}


def apply_temperature(p: np.ndarray, T: Optional[float], eps: float = 1e-12) -> np.ndarray:
    """``softmax(log(p) / T)`` row-wise; ``T`` None or 1 -> unchanged (renormalised copy)."""
    p = np.asarray(p, dtype=np.float64)
    if T is None or float(T) == 1.0:
        out = p / np.clip(p.sum(axis=-1, keepdims=True), eps, None)
        return out.astype(np.float32)
    z = np.log(np.clip(p, eps, None)) / float(T)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)


_apply_T = apply_temperature   # predict_one's keyword argument shadows the module function


# ---------------------------------------------------------------- models
def load_models(cfg: Any, exp: str = "F") -> dict:
    """Everything the app / predict_one needs, loaded once (contract 2.5)."""
    from resprisk.clinical import encode as enc
    from resprisk.features import handcrafted as hc
    from resprisk.models import registry
    from resprisk.train import run as train_run

    model = train_run.load_model(cfg, exp)
    out = {
        "exp": exp,
        "model_F": model,
        "explain_F": registry.explain_model(model),
        "hand_scaler": hc.load_scaler(hc.scaler_path(cfg)),
        "clin_scaler": enc.load_scaler(enc.scaler_path(cfg)),
        "temperature": load_temperature(cfg, exp),
        "b2_disease": None,
        "b2_risk": None,
    }
    try:
        from resprisk.train import classical

        for name in ("b2_disease", "b2_risk"):
            if classical.model_path(cfg, name).is_file():
                out[name] = classical.load_model(cfg, name)
            else:
                log.info("load_models: %s not trained (%s)", name, classical.model_path(cfg, name))
    except ImportError as exc:  # pragma: no cover - WP4 always present in this repo
        log.warning("load_models: classical module unavailable (%s)", exc)
    return out


def _wave_from(cfg: Any, src: Any) -> np.ndarray:
    from resprisk.features import audio

    if isinstance(src, (str, Path)):
        return audio.load_clip(src, cfg)
    if isinstance(src, Mapping):
        return audio.preprocess_array(np.asarray(src["wave"]), int(src["sr"]), cfg)
    if isinstance(src, (tuple, list)) and len(src) == 2:
        return audio.preprocess_array(np.asarray(src[0]), int(src[1]), cfg)
    raise TypeError("wav_path_or_array must be a path, (array, orig_sr) or {'wave': array, 'sr': orig_sr}")


def clip_inputs(cfg: Any, src: Any, hand_scaler: dict) -> dict:
    """``{mel (128,251), hand (70,) scaled, wave}`` for one clip through the shared feature path."""
    from resprisk.features.handcrafted import handcrafted, scale
    from resprisk.features.mel import mel

    wave = _wave_from(cfg, src)
    m = mel(wave, cfg)
    h = scale(handcrafted(wave, cfg)[None, :], hand_scaler)[0]
    return {"mel": m, "hand": h, "wave": wave}


def encode_form(cfg: Any, form: Mapping, clin_scaler: dict) -> np.ndarray:
    from resprisk.clinical import encode as enc

    row = enc.form_to_row(form, cfg) if not isinstance(form, pd.DataFrame) else form
    return enc.encode(row, clin_scaler)[0]


def _to_np(x) -> np.ndarray:
    return np.asarray(x.numpy() if hasattr(x, "numpy") else x)


def predict_one(cfg: Any, wav_path_or_array: Any, form: Mapping, models: Optional[dict] = None,
                apply_temperature: bool = True) -> dict:
    models = models if models is not None else load_models(cfg)
    feats = clip_inputs(cfg, wav_path_or_array, models["hand_scaler"])
    clin = encode_form(cfg, form, models["clin_scaler"])
    model = models["explain_F"]
    inputs = {"mel": feats["mel"][None, :, :, None].astype(np.float32),
              "hand": feats["hand"][None, :].astype(np.float32),
              "clin": clin[None, :].astype(np.float32)}
    names = list(model.input) if isinstance(model.input, dict) else ["mel", "hand", "clin"]
    out = model({k: inputs[k] for k in names}, training=False)
    if not isinstance(out, dict):
        out = dict(zip(model.output_names, out if isinstance(out, (list, tuple)) else [out]))
    temps = models.get("temperature") if apply_temperature else None
    temps = temps or {}
    result: dict[str, Any] = {"mel": feats["mel"], "hand": feats["hand"], "clin": clin,
                              "temperature_applied": bool(temps)}
    p_d = _to_np(out["disease"])[0] if "disease" in out else np.full(NUM_DISEASE, np.nan, np.float32)
    p_r = _to_np(out["risk"])[0] if "risk" in out else np.full(NUM_RISK, np.nan, np.float32)
    if "disease" in out:
        p_d = _apply_T(p_d, temps.get("disease"))
    if "risk" in out:
        p_r = _apply_T(p_r, temps.get("risk"))
    result["p_disease"] = p_d.astype(np.float32)
    result["disease"] = DISEASE[int(np.argmax(p_d))]
    result["disease_display"] = DISEASE_DISPLAY[result["disease"]]
    result["p_risk"] = p_r.astype(np.float32)
    result["risk"] = RISK[int(np.argmax(p_r))] if "risk" in out else None
    result["risk_display"] = RISK_DISPLAY[result["risk"]] if result["risk"] else None
    result["gate"] = _to_np(out["gate"])[0].astype(np.float32) if "gate" in out else None
    result["attn"] = _to_np(out["attn_weights"])[0].astype(np.float32) if "attn_weights" in out else None
    return result


# ---------------------------------------------------------------- dataset prediction
def predict_dataset(model, ds, heads: Optional[list[str]] = None) -> tuple[dict, dict]:
    """``({head: y int64 (n,)}, {head: p float32 (n, k)})`` over a ``make_dataset`` dataset, in order."""
    heads = list(heads or getattr(ds, "target_keys", ["disease"]))
    ys = {h: [] for h in heads}
    ps = {h: [] for h in heads}
    for batch in ds:
        x, y = batch[0], batch[1]
        out = model(x, training=False)
        if not isinstance(out, dict):
            out = dict(zip(model.output_names, out if isinstance(out, (list, tuple)) else [out]))
        for h in heads:
            if h in y:
                yy = _to_np(y[h])
                ys[h].append(yy.argmax(axis=-1) if yy.ndim == 2 else yy.astype(np.int64).reshape(-1))
            if h in out:
                ps[h].append(_to_np(out[h]).astype(np.float32))
    k = {"disease": NUM_DISEASE, "risk": NUM_RISK}
    y_out = {h: (np.concatenate(v).astype(np.int64) if v else np.zeros(0, np.int64)) for h, v in ys.items()}
    p_out = {h: (np.concatenate(v) if v else np.zeros((0, k[h]), np.float32)) for h, v in ps.items()}
    return y_out, p_out


# ---------------------------------------------------------------- preds files (contract 2.5)
def preds_path(cfg: Any, exp: str, split: str = "test") -> Path:
    return cfg.resolve(cfg.paths.preds) / f"{exp}_{split}.npz"


def save_preds(cfg: Any, exp: str, split: str, index: pd.DataFrame, y_disease, p_disease=None, y_risk=None,
               p_risk=None, **extra) -> Path:
    n = len(index)
    path = preds_path(cfg, exp, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "y_disease": np.asarray(y_disease, dtype=np.int32).reshape(n),
        "p_disease": (np.asarray(p_disease, dtype=np.float32).reshape(n, NUM_DISEASE) if p_disease is not None
                      else np.zeros((0, NUM_DISEASE), np.float32)),
        "y_risk": (np.asarray(y_risk, dtype=np.int32).reshape(n) if y_risk is not None
                   else np.full(n, -1, dtype=np.int32)),
        "p_risk": (np.asarray(p_risk, dtype=np.float32).reshape(n, NUM_RISK) if p_risk is not None
                   else np.zeros((0, NUM_RISK), np.float32)),
        "filepaths": index["filepath"].astype(str).to_numpy(dtype=object),
        "patient_ids": index["patient_id"].fillna("").astype(str).to_numpy(dtype=object),
    }
    for k, v in extra.items():
        payload[k] = np.asarray(v)
    np.savez(path, **payload)
    return path


def load_preds(path_or_cfg: Any, exp: Optional[str] = None, split: str = "test") -> Optional[dict]:
    """The preds file as a dict of arrays, or ``None`` when it is missing."""
    path = Path(path_or_cfg) if exp is None else preds_path(path_or_cfg, exp, split)
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def has_head(preds: Mapping[str, np.ndarray], head: str) -> bool:
    p = preds.get(f"p_{head}")
    y = preds.get(f"y_{head}")
    return p is not None and y is not None and len(p) > 0 and len(p) == len(y) and bool((y >= 0).all())


__all__ = ["load_models", "predict_one", "predict_dataset", "preds_path", "save_preds", "load_preds",
           "apply_temperature", "load_temperature", "temperature_path", "clip_inputs", "encode_form", "has_head",
           "PRED_KEYS"]
