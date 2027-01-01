"""Waveform preprocessing shared by training, evaluation and the app (spec AC-2.1, contract 2.2).

Owner: WP3.

* ``load_clip(path, cfg) -> np.ndarray float32 (cfg.audio.n_samples,)`` - the single preprocessing
  path for the Asthma set and the app: soundfile load -> mono (channel average) -> resample to
  ``cfg.audio.sample_rate`` (``soxr_hq`` when soxr is installed, else ``kaiser_fast`` when resampy is,
  else librosa's ``fft``) -> optional Butterworth band-pass (``cfg.audio.bandpass``, off by default,
  applied identically everywhere when on) -> centre-crop (``cfg.audio.crop``) or zero-pad to
  ``cfg.audio.n_samples`` -> peak-normalise to [-1, 1] -> z-score.
* ``load_windows(path, cfg) -> np.ndarray float32 (k, n_samples)`` - ICBHI recordings cut into
  non-overlapping 4 s windows (``cfg.icbhi.window_seconds``); the last partial window is zero-padded
  when it is at least half full and dropped otherwise; a recording always yields at least one window.
  Every window goes through the same peak-normalise + z-score as ``load_clip``.
* ``preprocess_array(wave, orig_sr, cfg)`` - the same chain starting from an in-memory array (the app
  decodes uploads from memory via soundfile and calls this; AC-7.x "audio never written to disk").

All functions are deterministic (no randomness, soxr is deterministic).
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import soundfile as sf

EPS = 1e-8


def resample_type() -> str:
    """``soxr_hq`` if soxr is importable, else ``kaiser_fast`` if resampy is, else ``fft``."""
    import importlib.util

    if importlib.util.find_spec("soxr") is not None:
        return "soxr_hq"
    if importlib.util.find_spec("resampy") is not None:
        return "kaiser_fast"
    return "fft"


def to_mono(data: np.ndarray) -> np.ndarray:
    """(n,) or (n, channels) -> (n,) float32 channel average."""
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32)


def resample(wave: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if int(orig_sr) == int(target_sr):
        return np.asarray(wave, dtype=np.float32)
    import librosa

    out = librosa.resample(np.asarray(wave, dtype=np.float32), orig_sr=int(orig_sr),
                           target_sr=int(target_sr), res_type=resample_type())
    return np.ascontiguousarray(out, dtype=np.float32)


def bandpass(wave: np.ndarray, cfg: Any) -> np.ndarray:
    """Zero-phase Butterworth band-pass from ``cfg.audio.bandpass``; identity when disabled."""
    bp = cfg.audio.bandpass
    if not bp.enabled:
        return np.asarray(wave, dtype=np.float32)
    from scipy.signal import butter, sosfiltfilt

    nyq = 0.5 * float(cfg.audio.sample_rate)
    low = max(float(bp.low_hz) / nyq, 1e-5)
    high = min(float(bp.high_hz) / nyq, 1 - 1e-5)
    sos = butter(int(bp.order), [low, high], btype="band", output="sos")
    return np.ascontiguousarray(sosfiltfilt(sos, np.asarray(wave, dtype=np.float64)), dtype=np.float32)


def fit_length(wave: np.ndarray, n_samples: int, crop: str = "center") -> np.ndarray:
    """Centre-crop (or crop from the start) longer waves, zero-pad shorter ones to ``n_samples``."""
    wave = np.asarray(wave, dtype=np.float32)
    n = len(wave)
    if n == n_samples:
        return wave
    if n > n_samples:
        start = (n - n_samples) // 2 if crop == "center" else 0
        return np.ascontiguousarray(wave[start:start + n_samples])
    pad = n_samples - n
    left = pad // 2
    return np.pad(wave, (left, pad - left), mode="constant")


def normalise(wave: np.ndarray) -> np.ndarray:
    """Peak-normalise to [-1, 1] then z-score (both guarded for silent input)."""
    wave = np.asarray(wave, dtype=np.float32)
    peak = float(np.max(np.abs(wave))) if wave.size else 0.0
    if peak > EPS:
        wave = wave / peak
    std = float(wave.std())
    wave = (wave - float(wave.mean())) / (std if std > EPS else 1.0)
    return np.ascontiguousarray(wave, dtype=np.float32)


def read_audio(path: str | os.PathLike) -> tuple[np.ndarray, int]:
    """soundfile read -> (float32 (n,) or (n, ch), sample rate)."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return np.asarray(data, dtype=np.float32), int(sr)


def load_resampled(path: str | os.PathLike, cfg: Any) -> np.ndarray:
    """Mono float32 wave at ``cfg.audio.sample_rate`` with the band-pass applied (not length-fitted)."""
    data, sr = read_audio(path)
    return prepare_array(data, sr, cfg)


def prepare_array(data: np.ndarray, orig_sr: int, cfg: Any) -> np.ndarray:
    """mono -> resample -> band-pass; shared by file and in-memory paths."""
    wave = to_mono(data)
    wave = resample(wave, orig_sr, cfg.audio.sample_rate)
    return bandpass(wave, cfg)


def preprocess_array(data: np.ndarray, orig_sr: int, cfg: Any) -> np.ndarray:
    """Full ``load_clip`` chain on an in-memory array (app uploads decoded from memory)."""
    wave = prepare_array(data, orig_sr, cfg)
    wave = fit_length(wave, int(cfg.audio.n_samples), cfg.audio.crop)
    return normalise(wave)


def load_clip(path: str | os.PathLike, cfg: Any) -> np.ndarray:
    """One fixed-length preprocessed clip: float32 ``(cfg.audio.n_samples,)`` (64000 at 16 kHz / 4 s)."""
    data, sr = read_audio(path)
    return preprocess_array(data, sr, cfg)


def n_windows(n_samples_total: int, window: int) -> int:
    """Number of windows for a wave of ``n_samples_total``: full windows plus a last one if >= 50 % full,
    and never fewer than one."""
    full, rem = divmod(int(n_samples_total), int(window))
    k = full + (1 if rem * 2 >= window else 0)
    return max(k, 1)


def split_windows(wave: np.ndarray, window: int) -> np.ndarray:
    """Non-overlapping windows ``(k, window)``; last zero-padded when >= 50 % full, else dropped."""
    wave = np.asarray(wave, dtype=np.float32)
    k = n_windows(len(wave), window)
    out = np.zeros((k, window), dtype=np.float32)
    for i in range(k):
        seg = wave[i * window:(i + 1) * window]
        out[i, :len(seg)] = seg
    return out


def load_windows(path: str | os.PathLike, cfg: Any) -> np.ndarray:
    """ICBHI recording -> float32 ``(k, n_samples)`` of normalised non-overlapping windows."""
    wave = load_resampled(path, cfg)
    window = int(round(float(cfg.icbhi.window_seconds) * int(cfg.audio.sample_rate)))
    if window != int(cfg.audio.n_samples):
        raise ValueError(f"icbhi.window_seconds * sample_rate = {window} != audio.n_samples = {cfg.audio.n_samples}")
    wins = split_windows(wave, window)
    return np.stack([normalise(w) for w in wins]).astype(np.float32)
