"""WP2: quality control (AC-1.4) on a tmp copy of the fixture Asthma set."""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from conftest import FIXTURE_AUDIO, make_fixture_cfg
from resprisk.data import qc


@pytest.fixture
def qc_cfg(tmp_path):
    raw = tmp_path / "raw" / "asthma"
    shutil.copytree(FIXTURE_AUDIO / "asthma", raw)
    sr = 16000
    t = np.arange(4 * sr) / sr
    clipped = np.clip(1.6 * np.sin(2 * np.pi * 300 * t), -1.0, 1.0)           # ~60 % of samples at full scale
    sf.write(raw / "Asthma" / "clipped_a.wav", clipped.astype(np.float32), sr, subtype="PCM_16")
    spike = np.zeros(4 * sr, dtype=np.float32)
    spike[sr] = 0.5                                                          # RMS after peak norm = 1/sqrt(64000)
    sf.write(raw / "Healthy" / "silent_a.wav", spike, sr, subtype="PCM_16")
    sf.write(raw / "COPD" / "zero_a.wav", np.zeros(2 * 44100, dtype=np.float32), 44100, subtype="PCM_16")
    (raw / "Pneumonia" / "broken_a.wav").write_bytes(b"RIFF not really a wav")
    cfg = make_fixture_cfg(tmp_path / "work")
    cfg.paths.asthma_raw = raw.as_posix()
    return cfg


def test_measure():
    clip, rms = qc.measure(np.array([1.0, -1.0, 0.0, 0.0], dtype=np.float32), 0.99)
    assert clip == 0.5 and abs(rms - np.sqrt(0.5)) < 1e-6
    assert qc.measure(np.zeros(10, dtype=np.float32), 0.99) == (0.0, 0.0)


def test_load_16k_mono_resamples_and_mixes():
    p = FIXTURE_AUDIO / "asthma" / "Asthma" / "P102_1.wav"     # index 2: 44.1 kHz stereo
    y, info = qc.load_16k_mono(p)
    assert info["sample_rate"] == 44100 and info["channels"] == 2
    assert y.ndim == 1 and y.dtype == np.float32 and abs(len(y) - 64000) <= 2


def test_qc_removes_clipped_silent_unreadable(qc_cfg):
    summary = Path(qc_cfg.paths.results) / "data_summary.json"
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps({"clinical": {"n_patients": 3}, "patient_id": {"stale": True}}))

    removed = qc.run(qc_cfg)
    reasons = {Path(fp).name: r for fp, r in zip(removed["filepath"], removed["reason"])}
    assert reasons == {"clipped_a.wav": "clipped", "silent_a.wav": "silent", "zero_a.wav": "silent",
                       "broken_a.wav": "unreadable"}
    on_disk = pd.read_csv(qc_cfg.paths.qc_removed)
    assert list(on_disk.columns) == ["filepath", "reason", "value"] and len(on_disk) == 4
    clip_val = on_disk.loc[on_disk["reason"] == "clipped", "value"].iloc[0]
    assert clip_val > qc_cfg.qc.clip_fraction
    assert on_disk.loc[on_disk["filepath"].str.endswith("silent_a.wav"), "value"].iloc[0] < qc_cfg.qc.rms_floor

    data = json.loads(summary.read_text())
    assert data["clinical"] == {"n_patients": 3}             # other keys kept
    assert data["qc_removed"] == 4 and data["seed"] == 42
    assert data["patient_id"]["available"] is True and data["patient_id"]["n_ids"] == 30
    assert data["icbhi"]["n_recordings"] == 14
    assert sum(data["counts_per_class"].values()) == 64
    files = pd.read_csv(Path(qc_cfg.paths.results) / "qc_files.csv")
    assert len(files) == 64 and {"sample_rate", "channels", "duration_s"} <= set(files.columns)

    # removed files never reach the split
    from resprisk.data.split import build_split
    split = build_split(qc_cfg, force=True)
    assert len(split) == 60
    assert not split["filepath"].isin(removed["filepath"]).any()


def test_clean_fixture_removes_nothing(fixture_cfg):
    removed = qc.run(fixture_cfg)
    assert removed.empty
    assert pd.read_csv(fixture_cfg.paths.qc_removed).columns.tolist() == ["filepath", "reason", "value"]
