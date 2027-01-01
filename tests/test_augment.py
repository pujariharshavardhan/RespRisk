"""WP3: waveform augmentation and SpecAugment (AC-2.5)."""
from __future__ import annotations

import numpy as np
import pytest

from resprisk.features import audio, augment
from tests.wp3_support import fixture_root


@pytest.fixture
def wave(fixture_cfg):
    return audio.load_clip(fixture_root(fixture_cfg) / "Asthma" / "P101_1.wav", fixture_cfg)


def test_time_stretch_refits_length(fixture_cfg, wave):
    for rate in (0.9, 1.0, 1.1):
        out = augment.time_stretch(wave, rate, fixture_cfg)
        assert out.shape == (64000,) and out.dtype == np.float32 and np.isfinite(out).all()
    assert not np.allclose(augment.time_stretch(wave, 0.9, fixture_cfg), wave, atol=1e-3)
    assert np.array_equal(augment.time_stretch(wave, 1.0, fixture_cfg), wave)


def test_pitch_shift(fixture_cfg, wave):
    out = augment.pitch_shift(wave, 2.0, fixture_cfg)
    assert out.shape == (64000,) and np.isfinite(out).all()
    assert not np.allclose(out, wave, atol=1e-3)
    assert np.array_equal(augment.pitch_shift(wave, 0.0, fixture_cfg), wave)


def test_add_noise_snr(fixture_cfg, wave):
    rng = np.random.default_rng(3)
    out = augment.add_noise(wave, 20.0, rng)
    noise = out - wave
    snr = 10 * np.log10(np.mean(wave ** 2) / np.mean(noise ** 2))
    assert abs(snr - 20.0) < 0.5
    assert np.array_equal(augment.add_noise(np.zeros(10, np.float32), 20.0, rng), np.zeros(10, np.float32))


def test_augment_wave_deterministic_in_range_and_different(fixture_cfg, wave):
    a = augment.augment_wave(wave, fixture_cfg, augment.variant_rng(42, 0, 0))
    b = augment.augment_wave(wave, fixture_cfg, augment.variant_rng(42, 0, 0))
    c = augment.augment_wave(wave, fixture_cfg, augment.variant_rng(42, 0, 1))
    d = augment.augment_wave(wave, fixture_cfg, augment.variant_rng(42, 1, 0))
    assert np.array_equal(a, b)
    assert not np.allclose(a, c, atol=1e-3) and not np.allclose(a, d, atol=1e-3)
    assert not np.allclose(a, wave, atol=1e-3)
    assert a.shape == (64000,) and abs(float(a.mean())) < 1e-4 and abs(float(a.std()) - 1.0) < 1e-4
    p = augment.sample_params(fixture_cfg, augment.variant_rng(42, 0, 0))
    ts, pitch, snr = fixture_cfg.augment.time_stretch, fixture_cfg.augment.pitch_semitones, fixture_cfg.augment.snr_db
    assert ts[0] <= p["rate"] <= ts[1] and -pitch <= p["n_steps"] <= pitch and snr[0] <= p["snr_db"] <= snr[1]


def _mel_tensor():
    import tensorflow as tf

    rng = np.random.default_rng(0)
    return tf.constant(rng.normal(size=(128, 251)).astype(np.float32) + 5.0)   # strictly non-zero


def test_specaugment_masks_within_bounds(fixture_cfg):
    import tensorflow as tf

    cfg = fixture_cfg.model_copy(deep=True)
    cfg.augment.specaugment.p = 1.0
    x = _mel_tensor()
    s = cfg.augment.specaugment
    seen_any = False
    for seed in range(12):
        out = augment.specaugment(x, cfg, seed)
        assert out.shape == x.shape and out.dtype == tf.float32
        zero = (out.numpy() == 0.0)
        freq_rows = zero.all(axis=1)
        time_cols = zero.all(axis=0)
        assert freq_rows.sum() <= s.freq_masks * s.freq_max
        assert time_cols.sum() <= s.time_masks * s.time_max
        # every zero is explained by a full row or a full column mask
        assert np.array_equal(zero, freq_rows[:, None] | time_cols[None, :])
        seen_any = seen_any or zero.any()
    assert seen_any
    # same seed -> same mask; seeds as int or as a (2,) tensor
    a = augment.specaugment(x, cfg, 7).numpy()
    b = augment.specaugment(x, cfg, tf.constant([7, 0], tf.int64)).numpy()
    assert np.array_equal(a, b)
    assert not np.array_equal(a, augment.specaugment(x, cfg, 8).numpy())
    # channel-last input keeps its shape
    out3 = augment.specaugment(x[..., None], cfg, 7)
    assert out3.shape == (128, 251, 1) and np.array_equal(out3.numpy()[..., 0], a)


def test_specaugment_probability(fixture_cfg):
    cfg = fixture_cfg.model_copy(deep=True)
    cfg.augment.specaugment.p = 0.5
    x = _mel_tensor()
    changed = sum(int(not np.array_equal(augment.specaugment(x, cfg, s).numpy(), x.numpy())) for s in range(40))
    assert 5 <= changed <= 35


def test_specaugment_noop_when_disabled(fixture_cfg):
    x = _mel_tensor()
    for field, value in (("p", 0.0), ("time_masks", 0), ("time_max", 0)):
        cfg = fixture_cfg.model_copy(deep=True)
        setattr(cfg.augment.specaugment, field, value)
        if field != "p":
            cfg.augment.specaugment.freq_masks = 0
        assert not augment.specaugment_enabled(cfg)
        out = augment.specaugment(x, cfg, 3)
        assert np.array_equal(out.numpy(), x.numpy())
    assert augment.specaugment_enabled(fixture_cfg)


def test_specaugment_inside_tf_function(fixture_cfg):
    import tensorflow as tf

    cfg = fixture_cfg.model_copy(deep=True)
    cfg.augment.specaugment.p = 1.0
    x = _mel_tensor()

    @tf.function
    def f(t, seed):
        return augment.specaugment(t, cfg, seed)

    out = f(x, tf.constant([5, 0], tf.int64))
    assert np.array_equal(out.numpy(), augment.specaugment(x, cfg, 5).numpy())
