"""WP3: 70-d handcrafted features and the train-only scaler (AC-2.3)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from resprisk.data import labels
from resprisk.features import audio, handcrafted as hc
from tests.wp3_support import fixture_root


def test_feature_names_order_and_count():
    names = hc.FEATURE_NAMES
    assert len(names) == 70 == labels.NUM_HAND
    assert len(set(names)) == 70
    assert names[:20] == [f"mfcc_mean_{i:02d}" for i in range(20)]
    assert names[20:40] == [f"mfcc_sd_{i:02d}" for i in range(20)]
    assert names[40:46] == ["zcr_mean", "zcr_sd", "centroid_mean", "centroid_sd", "bandwidth_mean", "bandwidth_sd"]
    assert names[46:58] == [f"chroma_mean_{i:02d}" for i in range(12)]
    assert names[58:70] == [f"chroma_sd_{i:02d}" for i in range(12)]
    assert labels.FEATURE_NAMES == names          # lazy re-export from WP1's labels module


def test_handcrafted_vector_and_block_order(fixture_cfg):
    import librosa

    w = audio.load_clip(fixture_root(fixture_cfg) / "Asthma" / "P101_1.wav", fixture_cfg)
    x = hc.handcrafted(w, fixture_cfg)
    assert x.shape == (70,) and x.dtype == np.float32 and np.isfinite(x).all()
    mfcc = librosa.feature.mfcc(y=w, sr=16000, n_mfcc=20, n_fft=1024, hop_length=256)
    assert np.allclose(x[:20], mfcc.mean(axis=1), rtol=1e-4, atol=1e-4)
    assert np.allclose(x[20:40], mfcc.std(axis=1), rtol=1e-4, atol=1e-4)
    zcr = librosa.feature.zero_crossing_rate(w, frame_length=1024, hop_length=256)
    assert np.isclose(x[40], zcr.mean(), rtol=1e-4) and np.isclose(x[41], zcr.std(), rtol=1e-4)
    cen = librosa.feature.spectral_centroid(y=w, sr=16000, n_fft=1024, hop_length=256)
    assert np.isclose(x[42], cen.mean(), rtol=1e-4)
    bw = librosa.feature.spectral_bandwidth(y=w, sr=16000, n_fft=1024, hop_length=256)
    assert np.isclose(x[44], bw.mean(), rtol=1e-4)
    chroma = librosa.feature.chroma_stft(y=w, sr=16000, n_fft=1024, hop_length=256, n_chroma=12)
    assert np.allclose(x[46:58], chroma.mean(axis=1), rtol=1e-4, atol=1e-4)
    assert np.allclose(x[58:70], chroma.std(axis=1), rtol=1e-4, atol=1e-4)
    assert 0.0 <= x[40] <= 1.0                     # ZCR is a rate
    assert 0.0 < x[42] < 8000.0                    # centroid in Hz below Nyquist
    assert np.array_equal(x, hc.handcrafted(w, fixture_cfg))


def test_scaler_fit_from_train_only_save_load_scale(tmp_path):
    rng = np.random.default_rng(0)
    X_train = rng.normal(5.0, 2.0, size=(50, 70)).astype(np.float32)
    X_val = rng.normal(0.0, 1.0, size=(10, 70)).astype(np.float32)
    scaler = hc.fit_scaler(X_train)
    assert set(scaler) == {"mean", "std", "names"} and scaler["names"] == hc.FEATURE_NAMES
    assert np.allclose(scaler["mean"], X_train.mean(axis=0), atol=1e-4)
    assert np.allclose(scaler["std"], X_train.std(axis=0), atol=1e-4)
    scaled_train = hc.scale(X_train, scaler)
    assert scaled_train.dtype == np.float32
    assert np.allclose(scaled_train.mean(axis=0), 0, atol=1e-4) and np.allclose(scaled_train.std(axis=0), 1, atol=1e-3)
    # val is scaled with train statistics, so it is NOT centred on zero
    assert abs(float(hc.scale(X_val, scaler).mean())) > 1.0
    path = hc.save_scaler(scaler, tmp_path / "models" / "hand_scaler.json")
    assert path.name == "hand_scaler.json"
    loaded = hc.load_scaler(path)
    assert loaded["names"] == scaler["names"] and np.allclose(loaded["mean"], scaler["mean"])
    assert np.allclose(hc.scale(X_val, loaded), hc.scale(X_val, scaler))
    with open(path) as fh:
        assert set(json.load(fh)) == {"mean", "std", "names"}


def test_scaler_constant_column_guard():
    X = np.zeros((5, 70), np.float32)
    scaler = hc.fit_scaler(X)
    assert np.all(np.asarray(scaler["std"]) == 1.0)
    assert np.isfinite(hc.scale(X, scaler)).all()


def test_scaler_path_under_models(fixture_cfg):
    assert hc.scaler_path(fixture_cfg) == fixture_cfg.resolve(fixture_cfg.paths.models) / "hand_scaler.json"


def test_fit_scaler_rejects_1d():
    with pytest.raises(ValueError):
        hc.fit_scaler(np.zeros(70))
