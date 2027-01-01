"""Asthma Detection Dataset v2 loader (spec AC-1.1, contract 2.1). Owner: WP2.

``scan(cfg) -> DataFrame(filepath, label, filename)`` walks the five class folders under
``cfg.paths.asthma_raw`` (``Asthma``, ``Bronchial``, ``COPD``, ``Healthy``, ``Pneumonia``; never renamed,
label map from ``resprisk.data.labels``), recursively, for ``.wav`` files (any case). ``filepath`` is
repo-relative POSIX (``cfg.relative``), rows sorted by filepath. Missing folders are logged.

Shared helpers (re-exported by ``qc``): ``load_16k_mono(path)`` (decode, channel mean, librosa resample
to 16 kHz, no normalisation), ``measure(y, clip_threshold)`` -> (clipping fraction, RMS after peak
normalisation), ``load_removed(cfg)`` (the QC list), ``NoData`` (input dataset missing; CLI exit 2).

``select(cfg, df=None)`` applies the ``--quick`` cap: when ``cfg.quick_mode`` it keeps at most
``cfg.quick.max_clips_per_class`` clips per class, taking whole patient groups in a seeded order
(deterministic), so the quick split stays grouped. Without quick mode it returns ``df`` unchanged.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import soundfile as sf

from resprisk.data.labels import ASTHMA_FOLDER_TO_LABEL, DISEASE

log = logging.getLogger(__name__)
COLUMNS = ["filepath", "label", "filename"]
REMOVED_COLUMNS = ["filepath", "reason", "value"]


class NoData(RuntimeError):
    """The input dataset is missing; CLI exit status 2."""


def load_16k_mono(path, sample_rate: int = 16000) -> tuple[np.ndarray, dict]:
    """Decode ``path`` to float32 mono at ``sample_rate`` (no normalisation) + raw file info."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    info = {"sample_rate": int(sr), "channels": int(data.shape[1]),
            "duration_s": float(data.shape[0] / sr) if sr else 0.0}
    y = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    if sr != sample_rate and y.size:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=sample_rate)
    return np.ascontiguousarray(y, dtype=np.float32), info


def measure(y: np.ndarray, clip_threshold: float) -> tuple[float, float]:
    """(clipping fraction on the raw waveform, RMS after peak normalisation)."""
    if y.size == 0:
        return 0.0, 0.0
    a = np.abs(y)
    clip_frac = float(np.mean(a >= clip_threshold))
    peak = float(a.max())
    rms = float(np.sqrt(np.mean((y / peak) ** 2))) if peak > 0 else 0.0
    return clip_frac, rms


def load_removed(cfg) -> pd.DataFrame:
    p = cfg.resolve(cfg.paths.qc_removed)
    if not p.is_file():
        return pd.DataFrame(columns=REMOVED_COLUMNS)
    return pd.read_csv(p)


def scan(cfg) -> pd.DataFrame:
    root = cfg.resolve(cfg.paths.asthma_raw)
    rows = []
    if not root.is_dir():
        log.warning("Asthma dataset folder not found: %s (run `python -m resprisk download --asthma`)", root)
        return pd.DataFrame(columns=COLUMNS)
    # The Kaggle ZIP ships the folders as ``asthma, Bronchial, copd, healthy, pneumonia``; match the
    # class folder case-insensitively (folder names are never renamed, AC-1.1).
    present = {d.name.lower(): d for d in root.iterdir() if d.is_dir()}
    for folder, label in ASTHMA_FOLDER_TO_LABEL.items():
        cdir = present.get(folder.lower())
        if cdir is None:
            log.warning("class folder missing: %s", root / folder)
            continue
        for p in sorted(cdir.rglob("*")):
            if p.is_file() and p.suffix.lower() == ".wav":
                rows.append((cfg.relative(p), label, p.name))
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.sort_values("filepath", kind="mergesort").reset_index(drop=True)


def rel_names(cfg, filepaths) -> list[str]:
    """``Class/file.wav`` style names (relative to asthma_raw) used for patient-id discovery."""
    root = cfg.resolve(cfg.paths.asthma_raw).resolve()
    out = []
    for fp in filepaths:
        p = cfg.resolve(fp).resolve()
        try:
            out.append(p.relative_to(root).as_posix())
        except ValueError:
            out.append(Path(fp).name)
    return out


def select(cfg, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    if df is None:
        df = scan(cfg)
    if not getattr(cfg, "quick_mode", False) or df.empty:
        return df
    from resprisk.data.patients import discover_patient_ids

    cap = int(cfg.quick.max_clips_per_class)
    ids, _ = discover_patient_ids(rel_names(cfg, df["filepath"]), cfg)
    df = df.assign(_pid=ids)
    keep = []
    for ci, label in enumerate(DISEASE):
        sub = df[df["label"] == label]
        if len(sub) <= cap:
            keep.append(sub)
            continue
        groups = sorted(sub["_pid"].unique())
        order = np.random.default_rng([int(cfg.seed), ci]).permutation(len(groups))
        chosen, n = [], 0
        for gi in order:
            size = int((sub["_pid"] == groups[gi]).sum())
            if n and n + size > cap:
                continue
            chosen.append(groups[gi])
            n += size
            if n >= cap:
                break
        keep.append(sub[sub["_pid"].isin(chosen)])
    out = pd.concat(keep).drop(columns="_pid")
    return out.sort_values("filepath", kind="mergesort").reset_index(drop=True)
