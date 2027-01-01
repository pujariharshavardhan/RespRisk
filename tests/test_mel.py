"""WP3: log-Mel spectrogram (AC-2.2)."""
from __future__ import annotations

import numpy as np
import pytest

from resprisk.features import audio
from resprisk.features.mel import mel, mel_shape
from tests.wp3_support import fixture_root


def test_mel_shape_dtype_finite(fixture_cfg):
    w = audio.load_clip(fixture_root(fixture_cfg) / "Asthma" / "P101_1.wav", fixture_cfg)
    m = mel(w, fixture_cfg)
    assert m.shape == (128, 251) == mel_shape(fixture_cfg)
    assert m.dtype == np.float32
    assert np.isfinite(m).all()


def test_mel_zscored_per_spectrogram(fixture_cfg):
    w = audio.load_clip(fixture_root(fixture_cfg) / "Pneumonia" / "P501_1.wav", fixture_cfg)
    m = mel(w, fixture_cfg)
    assert abs(float(m.mean())) < 1e-4 and abs(float(m.std()) - 1.0) < 1e-3


def test_mel_deterministic_and_wheeze_band(fixture_cfg):
    w = audio.load_clip(fixture_root(fixture_cfg) / "Asthma" / "P101_2.wav", fixture_cfg)
    assert np.array_equal(mel(w, fixture_cfg), mel(w, fixture_cfg))
    # a pure 500 Hz tone must light up a single Mel band region, not the whole axis
    t = np.arange(64000) / 16000
    tone = audio.normalise(np.sin(2 * np.pi * 500 * t).astype(np.float32))
    m = mel(tone, fixture_cfg)
    profile = m.mean(axis=1)
    assert 5 <= int(np.argmax(profile)) <= 40


def test_mel_asserts_frame_count(fixture_cfg):
    with pytest.raises(AssertionError):
        mel(np.zeros(32000, np.float32), fixture_cfg)
    silent = mel(np.zeros(64000, np.float32), fixture_cfg)
    assert np.isfinite(silent).all()
