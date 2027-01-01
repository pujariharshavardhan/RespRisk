"""Synthetic fixture set (build_plan section 0). Owner: WP1."""
from __future__ import annotations

import filecmp
import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIO = REPO_ROOT / "tests" / "fixtures" / "audio"
ASTHMA = AUDIO / "asthma"
ICBHI = AUDIO / "icbhi"
CLASSES = ["Asthma", "Bronchial", "COPD", "Healthy", "Pneumonia"]
ICBHI_RE = re.compile(r"^(?P<pid>\d{3})_(?P<idx>\d+b\d+)_(?P<chest>Tc|Al|Ar|Pl|Pr|Ll|Lr)_(?P<mode>sc|mc)_"
                      r"(?P<dev>Meditron|LittC2SE|Litt3200|AKGC417L)\.wav$")
SIZE_BUDGET_MB = 16.0  # see build report: 3 MB is not reachable with 16-bit PCM at the specified rates


def _load_generator():
    spec = importlib.util.spec_from_file_location("make_fixtures", REPO_ROOT / "scripts" / "make_fixtures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_asthma_layout_and_counts():
    assert sorted(p.name for p in ASTHMA.iterdir() if p.is_dir()) == CLASSES
    for cls in CLASSES:
        files = sorted((ASTHMA / cls).glob("*.wav"))
        assert len(files) == 12, cls
        assert all(re.match(r"^P\d{3}_[12]\.wav$", f.name) for f in files)
        pids = {f.name.split("_")[0] for f in files}
        assert len(pids) == 6


def test_asthma_rates_channels_durations():
    for cls in CLASSES:
        infos = [sf.info(str(f)) for f in sorted((ASTHMA / cls).glob("*.wav"))]
        hires = [i for i in infos if i.samplerate == 44100]
        std = [i for i in infos if i.samplerate == 16000]
        assert len(hires) == 2 and len(std) == 10, cls
        assert all(i.channels == 2 and i.frames == 4 * 44100 for i in hires)
        assert all(i.channels == 1 for i in std)
        durations = sorted(i.frames / i.samplerate for i in std)
        assert durations.count(4.0) == 8 and 2.5 in durations and 6.0 in durations, (cls, durations)
        assert all(i.subtype == "PCM_16" and i.format == "WAV" for i in infos)


def test_all_wavs_loadable_and_pass_qc_thresholds():
    for f in sorted(AUDIO.rglob("*.wav")):
        x, sr = sf.read(str(f), dtype="float32", always_2d=True)
        assert x.size and np.isfinite(x).all(), f
        mono = x.mean(axis=1)
        peak = np.abs(mono).max()
        assert 0.1 < peak < 0.99, f                     # no clipping (qc.clip_threshold 0.99)
        assert np.sqrt(np.mean((mono / peak) ** 2)) > 0.005, f   # above qc.rms_floor after peak norm


def test_icbhi_layout():
    wavs = sorted((ICBHI / "audio_and_txt_files").glob("*.wav"))
    assert len(wavs) == 16
    pids = set()
    durations = []
    for w in wavs:
        m = ICBHI_RE.match(w.name)
        assert m, w.name
        pids.add(m["pid"])
        info = sf.info(str(w))
        assert info.channels == 1 and info.samplerate in (4000, 10000)
        dur = info.frames / info.samplerate
        durations.append(dur)
        txt = w.with_suffix(".txt")
        assert txt.is_file()
        ann = pd.read_csv(txt, sep=r"\s+", header=None)
        assert ann.shape[1] == 4 and len(ann) >= 1
        assert (ann[0] < ann[1]).all() and (ann[1] <= dur + 1e-6).all()
        assert set(ann[2]) <= {0, 1} and set(ann[3]) <= {0, 1}
    assert len(pids) == 8
    assert durations.count(10.0) == 8 and all(d >= 4.0 for d in durations)


def test_icbhi_diagnosis_and_demographics():
    diag = pd.read_csv(ICBHI / "patient_diagnosis.csv", header=None, names=["pid", "diagnosis"])
    assert len(diag) == 8
    assert {"COPD", "Pneumonia", "Asthma", "Healthy", "Bronchiectasis", "URTI"} <= set(diag["diagnosis"])
    demo = pd.read_csv(ICBHI / "demographic_info.txt", sep=" ", header=None, na_values="NA",
                       names=["pid", "age", "sex", "bmi", "child_weight", "child_height"])
    assert len(demo) == 8 and list(demo["pid"]) == list(diag["pid"])
    assert set(demo["sex"]) == {"F", "M"}
    assert demo["bmi"].isna().any() and demo["child_weight"].notna().any()
    wav_pids = {int(p.name[:3]) for p in (ICBHI / "audio_and_txt_files").glob("*.wav")}
    assert wav_pids == set(diag["pid"])


def test_total_size():
    total = sum(f.stat().st_size for f in AUDIO.rglob("*") if f.is_file())
    assert total < SIZE_BUDGET_MB * 1e6, total


def test_generator_deterministic_and_committed_files_current(tmp_path):
    files = _load_generator().generate(tmp_path, seed=42)
    for f in files:
        rel = f.relative_to(tmp_path)
        assert filecmp.cmp(f, AUDIO / rel, shallow=False), rel
    committed = {p.relative_to(AUDIO) for p in AUDIO.rglob("*") if p.is_file()}
    assert committed == {f.relative_to(tmp_path) for f in files}


def test_cues_are_present():
    """Spot check that the class cues exist (spectral energy in the cue band vs healthy)."""
    def band_ratio(path, lo, hi):
        x, sr = sf.read(str(path), dtype="float64", always_2d=True)
        x = x.mean(axis=1)
        spec = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / sr)
        return spec[(f >= lo) & (f <= hi)].sum() / spec[(f >= 20) & (f <= 4000)].sum()

    def pick(cls):
        return ASTHMA / cls / f"P{CLASSES.index(cls) + 1}01_1.wav"
    assert band_ratio(pick("Asthma"), 380, 640) > 1.5 * band_ratio(pick("Healthy"), 380, 640)
    assert band_ratio(pick("COPD"), 20, 150) > band_ratio(pick("Healthy"), 20, 150)
    assert band_ratio(pick("Pneumonia"), 1500, 4000) > band_ratio(pick("Healthy"), 1500, 4000)
