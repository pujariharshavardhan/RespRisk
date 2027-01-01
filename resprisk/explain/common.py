"""Shared helpers for the explainability modules (WP7): model loading, test-split inputs, clip
selection, Hz -> Mel-bin conversion, figure palette.

::

    from resprisk.explain import common
    models = common.load_models(cfg)                 # {model_F, explain_F, hand_scaler, clin_scaler, b2_disease, b2_risk}
    data = common.split_inputs(cfg, "test", models)  # {mel (n,128,251), hand (n,70) scaled, clin (n,13), y, risk, index}
    preds = common.predict_split(cfg, models, data)  # {p_disease, p_risk, attn, gate, pred_disease, pred_risk}
    rows = common.select_clips(data["y"], preds["pred_disease"], per_class=2)

``load_models`` tolerates missing pieces (a missing B2 model or clinical scaler is ``None``); the callers
decide what they need. ``split_inputs`` needs the trained F, the feature cache of the split and WP4's
clinical profiles (``align_clinical``).

``predict_split`` prefers ``<preds>/F_<split>.npz`` (WP6, contract 2.5) for the disease / risk
probabilities when the file exists and its row count matches, so the clips called "correctly
classified" agree with the evaluation tables; the attention weights and gate shares always come from
a fresh forward pass of ``explain_model(F)``.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from resprisk.data.labels import DISEASE, DISEASE_DISPLAY, NUM_DISEASE, RISK, RISK_DISPLAY

log = logging.getLogger(__name__)

# Figure palette (dataviz reference palette, categorical slots 1-3 + inks); fixed order audio/hand/clin.
BRANCH_COLORS = {"audio": "#257de0", "hand": "#f47230", "clin": "#00b894"}
BRANCH_LABELS = {"audio": "Audio (A)", "hand": "Handcrafted (B)", "clin": "Clinical (C)"}
INK = "#191919"
INK_SOFT = "#666666"
GRID = "#e4e4e4"
ACCENT = "#257de0"
ACCENT_2 = "#f47230"
MEL_CMAP = "gray"
CAM_CMAP = "inferno"

INPUT_TO_BRANCH = {"mel": "audio", "hand": "hand", "clin": "clin"}
GATE_COLUMNS = ("audio", "hand", "clin")
BAND_HZ = (400.0, 2000.0)          # Paper section 3.9.1 reference band marked on the Grad-CAM grid
MEL_FMAX_HZ = 8000.0               # librosa default fmax = sr / 2 at 16 kHz


def disease_name(i: int) -> str:
    return DISEASE_DISPLAY[DISEASE[int(i)]]


def risk_name(i: int) -> str:
    return RISK_DISPLAY[RISK[int(i)]]


def results_dir(cfg: Any) -> Path:
    out = cfg.resolve(cfg.paths.results)
    out.mkdir(parents=True, exist_ok=True)
    return out


def quick_value(cfg: Any, key: str) -> Any:
    """``cfg.explain.<key>`` or, in quick mode and when ``cfg.quick`` has it, the quick cap."""
    if getattr(cfg, "quick_mode", False) and key in cfg.quick:
        return cfg.quick[key]
    return cfg.explain[key]


# ---------------------------------------------------------------- models
def f_config(cfg: Any, exp: str = "F") -> Any:
    """``cfg`` with ``cfg.exp`` = the experiment to explain (F by default)."""
    if getattr(cfg, "exp", None) is not None and cfg.exp.id == exp:
        return cfg
    from resprisk.train.run import with_exp

    return with_exp(cfg, exp)


def load_models(cfg: Any, exp: str = "F") -> dict:
    """Load F (plain + explain graph), the two scalers and the B2 models; missing optional parts are None."""
    from resprisk.models import registry
    from resprisk.train.run import load_model

    cfg_f = f_config(cfg, exp)
    model = load_model(cfg_f, exp)
    models: dict[str, Any] = {"model_F": model, "explain_F": registry.explain_model(model), "exp": exp}
    models["hand_scaler"] = _load_hand_scaler(cfg)
    models["clin_scaler"] = _load_clin_scaler(cfg)
    for name in ("b2_disease", "b2_risk"):
        models[name] = _load_b2(cfg, name)
    return models


def _load_hand_scaler(cfg: Any) -> Optional[dict]:
    from resprisk.features.handcrafted import load_scaler, scaler_path

    path = scaler_path(cfg)
    if not path.is_file():
        log.warning("hand scaler missing: %s", path)
        return None
    return load_scaler(path)


def _load_clin_scaler(cfg: Any) -> Optional[dict]:
    from resprisk.clinical import encode as enc

    path = enc.scaler_path(cfg)
    if not path.is_file():
        log.warning("clinical scaler missing: %s", path)
        return None
    return enc.load_scaler(path)


def _load_b2(cfg: Any, name: str):
    from resprisk.train import classical

    path = classical.model_path(cfg, name)
    if not path.is_file():
        log.warning("B2 model missing: %s", path)
        return None
    return classical.load_model(cfg, name)


def model_input_names(model) -> list[str]:
    from resprisk.models import registry

    return registry.input_names(model)


# ---------------------------------------------------------------- inputs
def split_inputs(cfg: Any, split: str, models: Optional[Mapping[str, Any]] = None) -> dict:
    """Inputs of ``split`` for F in model units: ``mel (n,128,251)`` (memmap, z-scored dB), ``hand (n,70)``
    scaled, ``clin (n,13)`` scaled, ``y`` disease ids, ``risk`` tier ids, ``index`` DataFrame."""
    from resprisk.clinical.table import align_clinical
    from resprisk.data.dataset import load_hand_scaler
    from resprisk.features import cache as cache_mod
    from resprisk.features.handcrafted import scale

    mel, hand, index = cache_mod.open_cache(cfg, split)
    scaler = (models or {}).get("hand_scaler") or load_hand_scaler(cfg)
    hand_scaled = scale(hand, scaler)
    clin, risk = align_clinical(cfg, index)
    y = index["label_index"].to_numpy(dtype=np.int64)
    return {"mel": mel, "hand": hand_scaled.astype(np.float32), "clin": clin.astype(np.float32),
            "y": y, "risk": np.asarray(risk, dtype=np.int64), "index": index, "split": split}


def model_inputs(data: Mapping[str, Any], rows: Optional[np.ndarray] = None,
                 keys: tuple[str, ...] = ("mel", "hand", "clin")) -> dict:
    """``{mel (k,128,251,1), hand (k,70), clin (k,13)}`` for ``rows`` (all rows when None)."""
    out = {}
    for key in keys:
        if key not in data:
            continue
        arr = data[key]
        arr = np.asarray(arr if rows is None else arr[np.asarray(rows)], dtype=np.float32)
        if key == "mel" and arr.ndim == 3:
            arr = arr[..., None]
        out[key] = arr
    return out


def one_input(mel: np.ndarray, hand_scaled: Optional[np.ndarray] = None,
              clin_scaled: Optional[np.ndarray] = None) -> dict:
    """Single-sample input dict (no batch axis): ``mel (128,251)``, ``hand (70,)``, ``clin (13,)``."""
    out = {"mel": np.asarray(mel, dtype=np.float32).reshape(mel.shape[0], mel.shape[1])}
    if hand_scaled is not None:
        out["hand"] = np.asarray(hand_scaled, dtype=np.float32).reshape(-1)
    if clin_scaled is not None:
        out["clin"] = np.asarray(clin_scaled, dtype=np.float32).reshape(-1)
    return out


def batched_call(model, inputs: Mapping[str, np.ndarray], batch_size: int = 32) -> dict:
    """Run a Keras model over a dict of arrays in batches; returns ``{output_name: (n, ...)}``."""
    from resprisk.models import registry

    names = registry.output_names(model)
    n = len(next(iter(inputs.values())))
    chunks: dict[str, list] = {k: [] for k in names}
    for start in range(0, n, batch_size):
        batch = {k: np.asarray(v[start:start + batch_size], dtype=np.float32) for k, v in inputs.items()}
        out = model(batch, training=False)
        if not isinstance(out, dict):
            out = dict(zip(names, out if isinstance(out, (list, tuple)) else [out]))
        for k in names:
            chunks[k].append(np.asarray(out[k]))
    return {k: (np.concatenate(v) if v else np.zeros((0,), np.float32)) for k, v in chunks.items()}


def preds_path(cfg: Any, exp: str, split: str) -> Path:
    return cfg.resolve(cfg.paths.preds) / f"{exp}_{split}.npz"


def predict_split(cfg: Any, models: Mapping[str, Any], data: Mapping[str, Any], batch_size: int = 32) -> dict:
    """``{p_disease (n,5), p_risk (n,3)|None, attn (n,15)|None, gate (n,b)|None, pred_disease, pred_risk}``."""
    xm = models["explain_F"]
    keys = tuple(k for k in model_input_names(xm))
    out = batched_call(xm, model_inputs(data, keys=keys), batch_size=batch_size)
    p_disease = out.get("disease")
    p_risk = out.get("risk")
    saved = _saved_preds(cfg, models.get("exp", "F"), data.get("split", "test"), len(data["y"]))
    if saved is not None:
        p_disease = saved.get("p_disease", p_disease)
        if saved.get("p_risk") is not None and saved["p_risk"].size:
            p_risk = saved["p_risk"]
    preds = {"p_disease": np.asarray(p_disease, np.float32), "p_risk": None if p_risk is None else np.asarray(p_risk, np.float32),
             "attn": out.get("attn_weights"), "gate": out.get("gate")}
    preds["pred_disease"] = preds["p_disease"].argmax(1)
    preds["pred_risk"] = None if preds["p_risk"] is None else preds["p_risk"].argmax(1)
    return preds


def _saved_preds(cfg: Any, exp: str, split: str, n: int) -> Optional[dict]:
    path = preds_path(cfg, exp, split)
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=True) as z:
            saved = {k: z[k] for k in z.files}
    except Exception as exc:  # pragma: no cover - corrupt file
        log.warning("could not read %s (%s); using a fresh forward pass", path, exc)
        return None
    if saved.get("p_disease") is None or len(saved["p_disease"]) != n:
        log.warning("%s has %s rows, cache has %d; using a fresh forward pass", path,
                    None if saved.get("p_disease") is None else len(saved["p_disease"]), n)
        return None
    log.info("using saved predictions %s", path)
    return saved


# ---------------------------------------------------------------- clip selection
def select_clips(y: np.ndarray, pred: np.ndarray, per_class: int, n_classes: int = NUM_DISEASE) -> list[dict]:
    """First ``per_class`` correctly classified rows per class in index order; classes with fewer correct
    rows are topped up with their first rows (``correct`` False). Returns ``[{row, label, correct}]``."""
    y = np.asarray(y)
    pred = np.asarray(pred)
    chosen: list[dict] = []
    for c in range(n_classes):
        rows_c = np.flatnonzero(y == c)
        good = [int(r) for r in rows_c if pred[r] == c][:per_class]
        picked = list(good)
        for r in rows_c:
            if len(picked) >= per_class:
                break
            if int(r) not in picked:
                picked.append(int(r))
        for r in picked:
            chosen.append({"row": int(r), "label": int(c), "correct": bool(pred[r] == c)})
    return chosen


# ---------------------------------------------------------------- axes helpers
def mel_bin_of_hz(hz: float, n_mels: int = 128, fmin: float = 0.0, fmax: float = MEL_FMAX_HZ) -> float:
    """Fractional Mel-bin index whose centre frequency is closest to ``hz`` (librosa Mel filter bank)."""
    import librosa

    centres = librosa.mel_frequencies(n_mels=int(n_mels), fmin=float(fmin), fmax=float(fmax))
    return float(np.interp(hz, centres, np.arange(len(centres))))


def frame_seconds(cfg: Any, n_frames: Optional[int] = None) -> np.ndarray:
    """Centre time (s) of every Mel frame (``hop / sr``)."""
    n_frames = int(n_frames or cfg.mel.n_frames)
    return np.arange(n_frames) * float(cfg.mel.hop_length) / float(cfg.audio.sample_rate)


def clip_seconds(cfg: Any) -> float:
    return float(cfg.audio.clip_seconds)


def tabular_names() -> list[str]:
    from resprisk.clinical.encode import CLINICAL_NAMES
    from resprisk.features.handcrafted import FEATURE_NAMES

    return list(FEATURE_NAMES) + list(CLINICAL_NAMES)


def rows_table(index: pd.DataFrame, rows: list[int]) -> pd.DataFrame:
    return index.iloc[list(rows)].reset_index(drop=True)
