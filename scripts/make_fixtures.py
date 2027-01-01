"""Generate the synthetic fixture audio set (build_plan section 0). Owner: WP1.

    python scripts/make_fixtures.py                 # writes tests/fixtures/audio/ (seed 42)
    python scripts/make_fixtures.py --out DIR --seed 42 --clean

Layout mirrors the real datasets so no code path is fixture-specific:

* ``asthma/<Asthma|Bronchial|COPD|Healthy|Pneumonia>/P<c><nn>_<k>.wav``: 12 clips per class, 6 "patients"
  per class with 2 clips each (prefix ids match ``split.patient_id_regexes[0]``). Mostly 16 kHz mono
  4.0 s; per class 2 clips at 44.1 kHz stereo (4.0 s), 1 clip of 2.5 s and 1 of 6.0 s (16 kHz mono) to
  exercise resampling, mono mix, padding and cropping.
* ``icbhi/audio_and_txt_files/<pid>_<idx>_<chest>_<mode>_<device>.wav`` + ``.txt`` (start, end, crackles,
  wheezes; tab separated, one row per breathing cycle): 8 patients x 2 recordings, recording ``1b1`` is
  10 s at 4 kHz and ``2b1`` is 6 s at 10 kHz (mono, as in ICBHI). ``icbhi/patient_diagnosis.csv``
  (``pid,diagnosis``, no header, like the real file) and ``icbhi/demographic_info.txt`` (``pid age sex
  adult_bmi child_weight child_height``, space separated, ``NA`` where missing, no header, like the real
  file).

Acoustic cues (deliberately learnable, never quoted as results): 0.25 Hz breathing envelope over pink
noise for every class; asthma adds a continuous 400-600 Hz tone during expiration (wheeze); bronchial a
200-300 Hz rough tone with harmonics (rhonchus); COPD low-frequency rumble + weak wheeze + longer
expiration; pneumonia short broadband clicks (crackles) during inspiration; healthy the plain envelope.

All files are 16-bit PCM WAV and byte-identical for a given seed.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

ASTHMA_CLASSES = ["Asthma", "Bronchial", "COPD", "Healthy", "Pneumonia"]
CLIPS_PER_CLASS = 12
# file index within a class -> special variant; every other index is 16 kHz mono 4.0 s
SPECIAL = {2: "hires", 7: "hires", 4: "short", 9: "long"}
STD_SR, HIRES_SR = 16000, 44100
STD_DUR, SHORT_DUR, LONG_DUR = 4.0, 2.5, 6.0

# pid, diagnosis, age, sex, adult_bmi, child_weight, child_height  (None -> NA)
ICBHI_PATIENTS = [
    (101, "URTI", 3, "F", None, 19.0, 99.0),
    (102, "Healthy", 25, "M", 22.1, None, None),
    (103, "Asthma", 70, "F", 33.0, None, None),
    (104, "COPD", 72, "M", 25.5, None, None),
    (105, "COPD", 68, "F", None, None, None),
    (106, "Pneumonia", 75, "M", 24.8, None, None),
    (107, "Bronchiectasis", 63, "F", 28.0, None, None),
    (108, "Bronchiolitis", 0.5, "M", None, 8.2, 70.0),
]
# recording index, chest location, mode, device, sample rate, seconds
ICBHI_RECORDINGS = [
    ("1b1", "Al", "sc", "LittC2SE", 4000, 10.0),
    ("2b1", "Pr", "mc", "Meditron", 10000, 6.0),
]
ICBHI_SYNTH = {"URTI": "healthy", "Healthy": "healthy", "Asthma": "asthma", "COPD": "copd",
               "Pneumonia": "pneumonia", "Bronchiectasis": "bronchial", "Bronchiolitis": "bronchial"}


# ---------------------------------------------------------------- synthesis
def _rng(seed: int, *keys: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, *keys]))


def _shaped_noise(n: int, sr: int, rng: np.random.Generator, exponent: float = 0.5,
                  low: float = 20.0, high: float | None = None) -> np.ndarray:
    """1/f**(2*exponent) noise (pink for exponent 0.5) band-limited to [low, high] Hz, unit std."""
    spec = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    shape = np.zeros_like(freqs)
    high = sr / 2 if high is None else min(high, sr / 2)
    band = (freqs >= low) & (freqs <= high)
    shape[band] = 1.0 / np.power(freqs[band], exponent)
    x = np.fft.irfft(spec * shape, n)
    return (x / (x.std() + 1e-12)).astype(np.float64)


def _tone(t: np.ndarray, f0: float, glide: float, glide_hz: float, rng: np.random.Generator) -> np.ndarray:
    inst = f0 * (1.0 + glide * np.sin(2 * np.pi * glide_hz * t + rng.uniform(0, 2 * np.pi)))
    dt = t[1] - t[0] if len(t) > 1 else 1.0
    return np.sin(2 * np.pi * np.cumsum(inst) * dt + rng.uniform(0, 2 * np.pi))


def synth(kind: str, sr: int, seconds: float, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """One mono breathing clip of class ``kind``; returns (signal float64, meta with breathing timing)."""
    n = int(round(sr * seconds))
    t = np.arange(n) / sr
    rate = 0.25 * rng.uniform(0.92, 1.08)            # breaths per second (0.25 Hz AM)
    phase0 = rng.uniform(0.0, 1.0)
    insp_frac = 0.30 if kind == "copd" else 0.40      # COPD: longer expiration
    phase = (t * rate + phase0) % 1.0
    insp = phase < insp_frac
    exp_ = ~insp
    env_in = np.where(insp, np.sin(np.pi * phase / insp_frac), 0.0)
    env_ex = np.where(exp_, 0.8 * np.sin(np.pi * (phase - insp_frac) / (1.0 - insp_frac)), 0.0)
    env = 0.05 + env_in + env_ex

    x = 0.30 * env * _shaped_noise(n, sr, rng, 0.5, 20.0)
    if kind == "asthma":
        x += 0.25 * env_ex * _tone(t, rng.uniform(400, 600), 0.05, rng.uniform(0.2, 0.5), rng)
    elif kind == "bronchial":
        f0 = rng.uniform(200, 300)
        rough = 1.0 + 0.6 * np.sin(2 * np.pi * rng.uniform(20, 40) * t)
        harm = sum((1.0 / k) * np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 2 * np.pi))
                   for k in range(1, 5) if k * f0 < sr / 2)
        x += 0.15 * env_ex * rough * harm
    elif kind == "copd":
        x += 0.35 * env * _shaped_noise(n, sr, rng, 0.0, 20.0, 150.0)
        x += 0.08 * env_ex * _tone(t, rng.uniform(350, 500), 0.03, rng.uniform(0.2, 0.5), rng)
    elif kind == "pneumonia":
        insp_seconds = insp.sum() / sr
        n_clicks = rng.poisson(14.0 * insp_seconds)
        candidates = np.flatnonzero(insp)
        click_len = max(4, int(0.004 * sr))
        decay = np.exp(-np.arange(click_len) / max(1.0, 0.0008 * sr))
        for start in np.sort(rng.choice(candidates, size=min(n_clicks, len(candidates)), replace=False)):
            seg = rng.standard_normal(click_len) * decay * rng.uniform(0.4, 0.8)
            end = min(n, start + click_len)
            x[start:end] += seg[: end - start]
    elif kind != "healthy":
        raise ValueError(f"unknown kind {kind!r}")

    x = x / (np.abs(x).max() + 1e-12) * rng.uniform(0.4, 0.7)
    return x, {"rate": rate, "phase0": phase0, "insp_frac": insp_frac}


def _write(path: Path, data: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), data.astype(np.float32), sr, subtype="PCM_16", format="WAV")


# ---------------------------------------------------------------- datasets
def make_asthma(out: Path, seed: int) -> list[Path]:
    written = []
    for ci, cls in enumerate(ASTHMA_CLASSES):
        kind = cls.lower()
        for fi in range(CLIPS_PER_CLASS):
            rng = _rng(seed, 1, ci, fi)
            variant = SPECIAL.get(fi, "std")
            sr = HIRES_SR if variant == "hires" else STD_SR
            dur = {"short": SHORT_DUR, "long": LONG_DUR}.get(variant, STD_DUR)
            sig, _ = synth(kind, sr, dur, rng)
            if variant == "hires":
                other = 0.9 * sig + 0.02 * _shaped_noise(len(sig), sr, rng, 0.5, 20.0)
                data = np.stack([sig, other], axis=1)
                data = data / (np.abs(data).max() + 1e-12) * np.abs(sig).max()
            else:
                data = sig
            path = out / "asthma" / cls / f"P{ci + 1}{fi // 2 + 1:02d}_{fi % 2 + 1}.wav"
            _write(path, data, sr)
            written.append(path)
    return written


def _fmt(v) -> str:
    if v is None:
        return "NA"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def make_icbhi(out: Path, seed: int) -> list[Path]:
    root = out / "icbhi"
    audio = root / "audio_and_txt_files"
    audio.mkdir(parents=True, exist_ok=True)
    written = []
    for pi, (pid, diag, *_rest) in enumerate(ICBHI_PATIENTS):
        kind = ICBHI_SYNTH[diag]
        for ri, (idx, chest, mode, device, sr, dur) in enumerate(ICBHI_RECORDINGS):
            rng = _rng(seed, 2, pi, ri)
            sig, meta = synth(kind, sr, dur, rng)
            stem = f"{pid}_{idx}_{chest}_{mode}_{device}"
            _write(audio / f"{stem}.wav", sig, sr)
            # one annotation row per breathing cycle (cycle starts at phase 0), clipped to the
            # recording; fragments shorter than 0.5 s at either edge are dropped
            period = 1.0 / meta["rate"]
            start = ((1.0 - meta["phase0"]) % 1.0) * period - period
            rows = []
            while start < dur:
                lo, hi = max(0.0, start), min(dur, start + period)
                if hi - lo >= 0.5:
                    crackles = int(diag in ("Pneumonia", "Bronchiectasis", "Bronchiolitis") and rng.random() < 0.8)
                    wheezes = int(diag in ("Asthma", "COPD", "Bronchiolitis") and rng.random() < 0.8)
                    rows.append(f"{lo:.3f}\t{hi:.3f}\t{crackles}\t{wheezes}")
                start += period
            (audio / f"{stem}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
            written += [audio / f"{stem}.wav", audio / f"{stem}.txt"]
    diag_path = root / "patient_diagnosis.csv"
    diag_path.write_text("".join(f"{p[0]},{p[1]}\n" for p in ICBHI_PATIENTS), encoding="utf-8", newline="\n")
    demo_path = root / "demographic_info.txt"
    demo_path.write_text("".join(" ".join([str(p[0])] + [_fmt(v) for v in p[2:]]) + "\n" for p in ICBHI_PATIENTS),
                         encoding="utf-8", newline="\n")
    return written + [diag_path, demo_path]


def generate(out: str | Path = "tests/fixtures/audio", seed: int = 42, clean: bool = False) -> list[Path]:
    out = Path(out)
    if clean:
        for sub in ("asthma", "icbhi"):
            shutil.rmtree(out / sub, ignore_errors=True)
    return make_asthma(out, seed) + make_icbhi(out, seed)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "audio"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--clean", action="store_true", help="remove asthma/ and icbhi/ under --out first")
    args = ap.parse_args(argv)
    files = generate(args.out, args.seed, args.clean)
    total = sum(f.stat().st_size for f in files)
    print(f"wrote {len(files)} files, {total / 1e6:.2f} MB under {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
