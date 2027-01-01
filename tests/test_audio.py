"""WP3: waveform preprocessing (AC-2.1, contract 2.2)."""
from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from resprisk.features import audio
from tests.wp3_support import fixture_root


def _clip(cfg, folder, name):
    return fixture_root(cfg) / folder / name


def test_stereo_44k_fixture_to_mono_16k_64000(fixture_cfg):
    path = _clip(fixture_cfg, "Asthma", "P102_1.wav")
    info = sf.info(str(path))
    assert info.samplerate == 44100 and info.channels == 2
    w = audio.load_clip(path, fixture_cfg)
    assert w.shape == (64000,) and w.dtype == np.float32
    assert np.isfinite(w).all()


def test_peak_and_zscore(fixture_cfg):
    w = audio.load_clip(_clip(fixture_cfg, "Healthy", "P401_1.wav"), fixture_cfg)
    assert abs(float(w.mean())) < 1e-4
    assert abs(float(w.std()) - 1.0) < 1e-4
    raw = np.array([0.0, 0.5, -0.25, 0.25], dtype=np.float32)
    peak = raw / 0.5
    expected = (peak - peak.mean()) / peak.std()
    assert np.allclose(audio.normalise(raw), expected, atol=1e-6)
    assert np.all(audio.normalise(np.zeros(10, np.float32)) == 0)


def test_pad_short_clip(fixture_cfg):
    path = _clip(fixture_cfg, "Asthma", "P103_1.wav")       # 2.5 s
    assert abs(sf.info(str(path)).duration - 2.5) < 1e-3
    w = audio.load_clip(path, fixture_cfg)
    assert w.shape == (64000,)
    # 40000 real samples centred, 12000 zeros on each side before normalisation -> constant edges after z-score
    assert np.allclose(w[:12000], w[0]) and np.allclose(w[-12000:], w[-1])
    assert w[12000:52000].std() > 0.5


def test_crop_long_clip_center(fixture_cfg):
    path = _clip(fixture_cfg, "Asthma", "P105_2.wav")       # 6 s
    assert abs(sf.info(str(path)).duration - 6.0) < 1e-3
    w = audio.load_clip(path, fixture_cfg)
    assert w.shape == (64000,)
    raw = audio.load_resampled(path, fixture_cfg)
    start = (len(raw) - 64000) // 2
    assert np.allclose(w, audio.normalise(raw[start:start + 64000]), atol=1e-6)
    cfg_start = fixture_cfg.model_copy(deep=True)
    cfg_start.audio.crop = "start"
    w2 = audio.preprocess_array(raw, 16000, cfg_start)
    assert np.allclose(w2, audio.normalise(raw[:64000]), atol=1e-6)


def test_fit_length_and_n_windows():
    assert audio.fit_length(np.arange(10, dtype=np.float32), 4).tolist() == [3, 4, 5, 6]
    assert audio.fit_length(np.ones(3, np.float32), 6).tolist() == [0, 1, 1, 1, 0, 0]
    assert audio.n_windows(64000 * 2, 64000) == 2
    assert audio.n_windows(64000 * 2 + 32000, 64000) == 3        # exactly half -> kept
    assert audio.n_windows(64000 * 2 + 31999, 64000) == 2        # under half -> dropped
    assert audio.n_windows(100, 64000) == 1                      # at least one window


def test_bandpass_switch(fixture_cfg):
    path = _clip(fixture_cfg, "Bronchial", "P201_1.wav")
    off = audio.load_clip(path, fixture_cfg)
    cfg_on = fixture_cfg.model_copy(deep=True)
    cfg_on.audio.bandpass.enabled = True
    on = audio.load_clip(path, cfg_on)
    assert on.shape == off.shape and np.isfinite(on).all()
    assert not np.allclose(on, off)
    # band-pass applies identically to the in-memory path used by the app
    data, sr = audio.read_audio(path)
    assert np.allclose(audio.preprocess_array(data, sr, cfg_on), on, atol=1e-6)
    # high-frequency energy drops when the band-pass is on
    spec_off = np.abs(np.fft.rfft(off)); spec_on = np.abs(np.fft.rfft(on))
    freqs = np.fft.rfftfreq(64000, 1 / 16000)
    hf = freqs > 4000
    assert spec_on[hf].sum() / spec_on.sum() < spec_off[hf].sum() / spec_off.sum()


def test_load_windows_icbhi(fixture_cfg):
    root = fixture_cfg.resolve(fixture_cfg.paths.icbhi) / "audio_and_txt_files"
    w10 = audio.load_windows(root / "101_1b1_Al_sc_LittC2SE.wav", fixture_cfg)   # 10 s -> 2 full + 2 s (50 %) kept
    assert w10.shape == (3, 64000) and w10.dtype == np.float32
    w6 = audio.load_windows(root / "101_2b1_Pr_mc_Meditron.wav", fixture_cfg)    # 6 s -> 1 full + 2 s kept
    assert w6.shape == (2, 64000)
    for win in w10:
        assert abs(float(win.mean())) < 1e-4 and abs(float(win.std()) - 1.0) < 1e-4
    short = audio.split_windows(np.ones(1000, np.float32), 64000)
    assert short.shape == (1, 64000)


def test_load_clip_deterministic(fixture_cfg):
    path = _clip(fixture_cfg, "COPD", "P302_1.wav")
    a = audio.load_clip(path, fixture_cfg)
    b = audio.load_clip(path, fixture_cfg)
    assert np.array_equal(a, b)


def test_resample_type_available():
    assert audio.resample_type() in {"soxr_hq", "kaiser_fast", "fft"}
    y = np.sin(np.linspace(0, 100, 44100)).astype(np.float32)
    out = audio.resample(y, 44100, 16000)
    assert abs(len(out) - 16000) <= 1


@pytest.mark.parametrize("folder", ["Asthma", "Bronchial", "COPD", "Healthy", "Pneumonia"])
def test_every_fixture_clip_loads(fixture_cfg, folder):
    for p in sorted((fixture_root(fixture_cfg) / folder).glob("*.wav")):
        w = audio.load_clip(p, fixture_cfg)
        assert w.shape == (64000,) and np.isfinite(w).all()
