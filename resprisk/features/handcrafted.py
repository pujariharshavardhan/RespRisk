"""Handcrafted 70-d acoustic features and their scaler (spec AC-2.3, contract 2.2). Owner: WP3.

``handcrafted(wave, cfg) -> np.ndarray float32 (70,)`` in the fixed order
``[mfcc_mean x20, mfcc_sd x20, zcr_mean, zcr_sd, centroid_mean, centroid_sd, bandwidth_mean,
bandwidth_sd, chroma_mean x12, chroma_sd x12]`` (``FEATURE_NAMES`` gives the 70 names, used by SHAP).
Frame parameters follow ``cfg.mel`` (n_fft 1024, hop 256) so every descriptor sees the same frames.

Scaler (a StandardScaler fitted on **train rows only**, AC-2.3)::

    scaler = fit_scaler(X_train)           # {"mean": [70], "std": [70], "names": FEATURE_NAMES}
    save_scaler(scaler, path); scaler = load_scaler(path)   # JSON, path = <cfg.paths.models>/hand_scaler.json
    X_scaled = scale(X, scaler)            # float32, (X - mean) / std
    scaler_path(cfg) -> Path

Caches store the **unscaled** vectors; ``resprisk.data.dataset`` and the app scale at use time.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

N_MFCC = 20
N_CHROMA = 12
SCALER_FILE = "hand_scaler.json"
STD_FLOOR = 1e-6


def feature_names(n_mfcc: int = N_MFCC, n_chroma: int = N_CHROMA) -> list[str]:
    names = [f"mfcc_mean_{i:02d}" for i in range(n_mfcc)]
    names += [f"mfcc_sd_{i:02d}" for i in range(n_mfcc)]
    names += ["zcr_mean", "zcr_sd", "centroid_mean", "centroid_sd", "bandwidth_mean", "bandwidth_sd"]
    names += [f"chroma_mean_{i:02d}" for i in range(n_chroma)]
    names += [f"chroma_sd_{i:02d}" for i in range(n_chroma)]
    return names


FEATURE_NAMES: list[str] = feature_names()
NUM_FEATURES: int = len(FEATURE_NAMES)  # 70


def handcrafted(wave: np.ndarray, cfg: Any) -> np.ndarray:
    import librosa

    sr = int(cfg.audio.sample_rate)
    n_fft, hop = int(cfg.mel.n_fft), int(cfg.mel.hop_length)
    n_mfcc, n_chroma = int(cfg.handcrafted.n_mfcc), int(cfg.handcrafted.n_chroma)
    wave = np.asarray(wave, dtype=np.float32)

    mfcc = librosa.feature.mfcc(y=wave, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop)          # (20, T)
    zcr = librosa.feature.zero_crossing_rate(wave, frame_length=n_fft, hop_length=hop)                # (1, T)
    centroid = librosa.feature.spectral_centroid(y=wave, sr=sr, n_fft=n_fft, hop_length=hop)          # (1, T)
    bandwidth = librosa.feature.spectral_bandwidth(y=wave, sr=sr, n_fft=n_fft, hop_length=hop)        # (1, T)
    chroma = librosa.feature.chroma_stft(y=wave, sr=sr, n_fft=n_fft, hop_length=hop, n_chroma=n_chroma)

    parts = [
        mfcc.mean(axis=1), mfcc.std(axis=1),
        zcr.mean(axis=1), zcr.std(axis=1),
        centroid.mean(axis=1), centroid.std(axis=1),
        bandwidth.mean(axis=1), bandwidth.std(axis=1),
        chroma.mean(axis=1), chroma.std(axis=1),
    ]
    out = np.concatenate([np.atleast_1d(p) for p in parts]).astype(np.float32)
    expected = int(cfg.handcrafted.dim)
    if out.shape != (expected,):
        raise AssertionError(f"handcrafted dim {out.shape} != ({expected},)")
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------- scaler
def fit_scaler(X_train: np.ndarray, names: list[str] | None = None) -> dict:
    """StandardScaler statistics from train rows only: ``{"mean", "std", "names"}`` (std floored)."""
    X = np.asarray(X_train, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"expected (n, d), got {X.shape}")
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std > STD_FLOOR, std, 1.0)
    names = list(names) if names is not None else (FEATURE_NAMES if X.shape[1] == NUM_FEATURES
                                                   else [f"f{i}" for i in range(X.shape[1])])
    return {"mean": mean.tolist(), "std": std.tolist(), "names": names}


def scale(X: np.ndarray, scaler: dict) -> np.ndarray:
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    std = np.asarray(scaler["std"], dtype=np.float32)
    return ((np.asarray(X, dtype=np.float32) - mean) / std).astype(np.float32)


def save_scaler(scaler: dict, path: str | os.PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"mean": list(map(float, scaler["mean"])), "std": list(map(float, scaler["std"])),
                   "names": list(scaler["names"])}, fh, indent=1)
    return path


def load_scaler(path: str | os.PathLike) -> dict:
    with open(path, encoding="utf-8") as fh:
        scaler = json.load(fh)
    for key in ("mean", "std", "names"):
        if key not in scaler:
            raise ValueError(f"scaler file {path} lacks key {key!r}")
    return scaler


def scaler_path(cfg: Any) -> Path:
    return cfg.resolve(cfg.paths.models) / SCALER_FILE
