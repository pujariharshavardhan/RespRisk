"""Augmentation (spec AC-2.5, contract 2.2). Owner: WP3.

Waveform augmentation (NumPy / librosa, used **offline** by ``resprisk.features.cache.build_bank``)::

    rng = np.random.default_rng([cfg.seed, row, k])      # deterministic per (clip row, variant k)
    aug = augment_wave(wave, cfg, rng)                    # time-stretch -> pitch-shift -> noise -> re-normalise

* ``time_stretch(wave, rate, cfg)``: ``librosa.effects.time_stretch`` then re-fit to ``cfg.audio.n_samples``
  (centre crop / zero pad); ``rate`` sampled uniformly from ``cfg.augment.time_stretch``.
* ``pitch_shift(wave, n_steps, cfg)``: ``librosa.effects.pitch_shift``; ``n_steps`` uniform in
  ``[-cfg.augment.pitch_semitones, +cfg.augment.pitch_semitones]``.
* ``add_noise(wave, snr_db, rng)``: Gaussian noise at the given SNR; ``snr_db`` uniform in ``cfg.augment.snr_db``.
* ``augment_wave`` returns the result peak-normalised and z-scored (same ``normalise`` as ``load_clip``)
  so bank variants live on the same scale as clean clips. ``sample_params(cfg, rng)`` exposes the draws.

SpecAugment (pure TensorFlow, applied **on the fly** inside the ``tf.data`` map by ``resprisk.data.dataset``)::

    out = specaugment(mel_tensor, cfg, seed)     # mel (128, 251) or (128, 251, 1); seed int or shape-(2,) tensor

Up to ``time_masks`` time masks of width <= ``time_max`` frames and ``freq_masks`` frequency masks of
height <= ``freq_max`` bands are zeroed (0 = the per-spectrogram mean after z-scoring), the whole thing
applied with probability ``p``; all randomness comes from ``tf.random.stateless_uniform`` keyed on
``seed`` so a given (seed) always yields the same masks. A no-op (identity) when ``p <= 0`` or no mask
is configured. ``specaugment_enabled(cfg)`` tells whether it does anything.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from resprisk.features.audio import fit_length, normalise

EPS = 1e-8


# ---------------------------------------------------------------- waveform (NumPy / librosa)
def time_stretch(wave: np.ndarray, rate: float, cfg: Any) -> np.ndarray:
    import librosa

    wave = np.asarray(wave, dtype=np.float32)
    if abs(float(rate) - 1.0) < 1e-6:
        return fit_length(wave, int(cfg.audio.n_samples), cfg.audio.crop)
    # float64 in: librosa's phase vocoder emits a numba cast warning on float32 input
    out = librosa.effects.time_stretch(wave.astype(np.float64), rate=float(rate), n_fft=int(cfg.mel.n_fft),
                                       hop_length=int(cfg.mel.hop_length))
    return fit_length(out, int(cfg.audio.n_samples), cfg.audio.crop)


def pitch_shift(wave: np.ndarray, n_steps: float, cfg: Any) -> np.ndarray:
    import librosa

    from resprisk.features.audio import resample_type

    wave = np.asarray(wave, dtype=np.float32)
    if abs(float(n_steps)) < 1e-6:
        return wave
    out = librosa.effects.pitch_shift(wave.astype(np.float64), sr=int(cfg.audio.sample_rate), n_steps=float(n_steps),
                                      res_type=resample_type(), n_fft=int(cfg.mel.n_fft),
                                      hop_length=int(cfg.mel.hop_length))
    return fit_length(out, len(wave), cfg.audio.crop)


def add_noise(wave: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    wave = np.asarray(wave, dtype=np.float32)
    power = float(np.mean(wave ** 2))
    if power <= EPS:
        return wave
    noise_power = power / (10.0 ** (float(snr_db) / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=wave.shape).astype(np.float32)
    return (wave + noise).astype(np.float32)


def sample_params(cfg: Any, rng: np.random.Generator) -> dict:
    a = cfg.augment
    return {
        "rate": float(rng.uniform(float(a.time_stretch[0]), float(a.time_stretch[1]))),
        "n_steps": float(rng.uniform(-float(a.pitch_semitones), float(a.pitch_semitones))),
        "snr_db": float(rng.uniform(float(a.snr_db[0]), float(a.snr_db[1]))),
    }


def augment_wave(wave: np.ndarray, cfg: Any, rng: np.random.Generator) -> np.ndarray:
    """time-stretch -> pitch-shift -> additive noise -> peak-normalise + z-score. Deterministic per rng."""
    params = sample_params(cfg, rng)
    out = time_stretch(wave, params["rate"], cfg)
    out = pitch_shift(out, params["n_steps"], cfg)
    out = add_noise(out, params["snr_db"], rng)
    return normalise(out)


def variant_rng(seed: int, row: int, k: int) -> np.random.Generator:
    """The generator ``build_bank`` uses for clip ``row``, variant ``k`` (seeded from (cfg.seed, row, k))."""
    return np.random.default_rng([int(seed), int(row), int(k)])


# ---------------------------------------------------------------- SpecAugment (TensorFlow)
def specaugment_enabled(cfg: Any) -> bool:
    s = cfg.augment.specaugment
    has_time = int(s.time_masks) > 0 and int(s.time_max) > 0
    has_freq = int(s.freq_masks) > 0 and int(s.freq_max) > 0
    return float(s.p) > 0.0 and (has_time or has_freq)


def _as_seed(seed: Any):
    import tensorflow as tf

    seed_t = tf.convert_to_tensor(seed)
    if seed_t.shape.rank == 0:
        seed_t = tf.stack([seed_t, tf.zeros_like(seed_t)])
    return tf.cast(seed_t, tf.int64)


def _axis_mask(length: int, n_masks: int, max_width: int, seed, offset: int):
    """Boolean (length,) mask: union of ``n_masks`` random bands of width in [0, max_width]."""
    import tensorflow as tf

    idx = tf.range(length, dtype=tf.int64)
    masked = tf.zeros([length], dtype=tf.bool)
    for i in range(int(n_masks)):
        s = seed + tf.constant([0, offset + 2 * i], dtype=tf.int64)
        width = tf.cast(tf.floor(tf.random.stateless_uniform([], seed=s, minval=0.0,
                                                             maxval=float(max_width) + 1.0)), tf.int64)
        width = tf.minimum(width, tf.constant(max_width, tf.int64))
        s2 = seed + tf.constant([0, offset + 2 * i + 1], dtype=tf.int64)
        span = tf.cast(tf.constant(length, tf.int64) - width, tf.float32)
        start = tf.cast(tf.floor(tf.random.stateless_uniform([], seed=s2, minval=0.0, maxval=1.0) * span),
                        tf.int64)
        start = tf.minimum(start, tf.constant(length, tf.int64) - width)
        masked = tf.logical_or(masked, tf.logical_and(idx >= start, idx < start + width))
    return masked


def specaugment(mel_tensor, cfg: Any, seed) :
    """Pure-TF SpecAugment on one Mel tensor ``(n_mels, n_frames)`` or ``(n_mels, n_frames, 1)``.

    ``seed``: an int or a shape-``(2,)`` integer tensor. Same seed -> same masks (stateless RNG).
    Returns a tensor of the input's shape and dtype. Identity when ``specaugment_enabled(cfg)`` is False.
    """
    import tensorflow as tf

    x = tf.convert_to_tensor(mel_tensor)
    if not specaugment_enabled(cfg):
        return x
    s = cfg.augment.specaugment
    n_mels, n_frames = int(cfg.mel.n_mels), int(cfg.mel.n_frames)
    seed_t = _as_seed(seed)

    freq_mask = _axis_mask(n_mels, int(s.freq_masks), min(int(s.freq_max), n_mels), seed_t, 100)
    time_mask = _axis_mask(n_frames, int(s.time_masks), min(int(s.time_max), n_frames), seed_t, 200)
    mask2d = tf.logical_or(freq_mask[:, None], time_mask[None, :])          # (n_mels, n_frames)
    if x.shape.rank == 3:
        mask2d = mask2d[:, :, None]
    masked = tf.where(mask2d, tf.zeros_like(x), x)

    gate = tf.random.stateless_uniform([], seed=seed_t + tf.constant([0, 1], tf.int64), minval=0.0, maxval=1.0)
    apply = gate < tf.constant(float(s.p), tf.float32)
    return tf.where(apply, masked, x)
