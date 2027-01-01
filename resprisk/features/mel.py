"""Log-Mel spectrogram (spec AC-2.2, contract 2.2). Owner: WP3.

``mel(wave, cfg) -> np.ndarray float32 (cfg.mel.n_mels, cfg.mel.n_frames)`` = (128, 251) for a
64000-sample wave: ``librosa.feature.melspectrogram`` (n_fft 1024, hop 256, Hamming window,
``center=True``, power 2) -> ``power_to_db(ref=max, top_db=80)`` -> z-score per spectrogram.
The frame count is asserted against ``cfg.mel.n_frames`` (= 64000 // 256 + 1).
"""
from __future__ import annotations

from typing import Any

import numpy as np

EPS = 1e-8


def mel(wave: np.ndarray, cfg: Any) -> np.ndarray:
    import librosa

    m = cfg.mel
    wave = np.asarray(wave, dtype=np.float32)
    power = librosa.feature.melspectrogram(
        y=wave, sr=int(cfg.audio.sample_rate), n_fft=int(m.n_fft), hop_length=int(m.hop_length),
        win_length=int(m.n_fft), window=str(m.window), center=True, power=2.0, n_mels=int(m.n_mels),
    )
    db = librosa.power_to_db(power, ref=np.max, top_db=float(m.top_db))
    std = float(db.std())
    out = (db - float(db.mean())) / (std if std > EPS else 1.0)
    out = np.ascontiguousarray(out, dtype=np.float32)
    if out.shape != (int(m.n_mels), int(m.n_frames)):
        raise AssertionError(f"mel shape {out.shape} != ({m.n_mels}, {m.n_frames}); "
                             f"wave length {len(wave)} vs audio.n_samples {cfg.audio.n_samples}")
    return out


def mel_shape(cfg: Any) -> tuple[int, int]:
    return int(cfg.mel.n_mels), int(cfg.mel.n_frames)
