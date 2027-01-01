"""ICBHI 2017 Respiratory Sound Database loader (spec AC-1.3, contract 2.1). Owner: WP2.

``scan(cfg) -> DataFrame(filepath, recording_id, patient_id, label, label_original, approximate, age,
sex, bmi, duration_s)``, one row per recording, sorted by filepath.

* Recordings: every ``<patient>_<index>_<chest>_<mode>_<device>.wav`` found recursively under
  ``cfg.paths.icbhi`` (works for the official ZIP layout and the Kaggle mirror's nested folders).
* ``patient_diagnosis.csv`` (official: ``ICBHI_Challenge_diagnosis.txt``): ``pid,diagnosis`` without a
  header (comma or tab separated).
* ``demographic_info.txt`` (official: ``ICBHI_Challenge_demographic_information.txt``): ``pid age sex adult_bmi child_weight child_height`` without a header,
  whitespace separated, ``NA`` for missing. ``bmi`` = adult BMI, else child weight / (height/100)^2.
* Diagnosis -> label by ``cfg.icbhi.class_map``; a ``null`` target (URTI, LRTI) or an unmapped
  diagnosis drops the recording. ``approximate`` is True for diagnoses in ``cfg.icbhi.approximate``.
* ``duration_s`` from ``soundfile.info``. ``patient_id`` is the ICBHI patient number as a string.

``scan_all(cfg)`` returns the same frame *including* dropped recordings (``label`` = None) for the
summary/data card. ``parse_filename(name)`` exposes the filename parse. Every ICBHI row is
``split = external``: it is never used for training, scaling statistics or profile fitting.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import soundfile as sf

log = logging.getLogger(__name__)

COLUMNS = ["filepath", "recording_id", "patient_id", "label", "label_original", "approximate",
           "age", "sex", "bmi", "duration_s"]
FILENAME_RE = re.compile(r"^(?P<pid>\d+)_(?P<index>[^_]+)_(?P<chest>[^_]+)_(?P<mode>[^_]+)_(?P<device>[^_.]+)$")


def parse_filename(name: str) -> Optional[dict]:
    stem = Path(name).stem
    m = FILENAME_RE.match(stem)
    if not m:
        return None
    d = m.groupdict()
    d["recording_id"] = stem
    return d


DIAGNOSIS_FILES = ("patient_diagnosis.csv", "ICBHI_Challenge_diagnosis.txt")
DEMOGRAPHIC_FILES = ("demographic_info.txt", "ICBHI_Challenge_demographic_information.txt")


def _find(root: Path, *names: str) -> Optional[Path]:
    for name in names:
        hits = sorted(p for p in root.rglob(name) if p.is_file())
        if hits:
            return hits[0]
    return None


def read_diagnosis(path: Path) -> dict[str, str]:
    df = pd.read_csv(path, header=None, sep=r"[,\t]", engine="python", dtype=str, skipinitialspace=True)
    df = df.iloc[:, :2].dropna()
    df.columns = ["pid", "diagnosis"]
    df = df[df["pid"].str.strip().str.fullmatch(r"\d+")]   # tolerate a header row if one exists
    return {p.strip(): d.strip() for p, d in zip(df["pid"], df["diagnosis"])}


def read_demographics(path: Path) -> pd.DataFrame:
    names = ["pid", "age", "sex", "adult_bmi", "child_weight", "child_height"]
    df = pd.read_csv(path, header=None, sep=r"\s+", names=names, na_values=["NA", "na", "N/A", ""],
                     dtype={"pid": str, "sex": str}, engine="python")
    df = df[df["pid"].astype(str).str.fullmatch(r"\d+")].copy()
    for col in ("age", "adult_bmi", "child_weight", "child_height"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    child = df["child_weight"] / (df["child_height"] / 100.0) ** 2
    df["bmi"] = df["adult_bmi"].where(df["adult_bmi"].notna(), child)
    return df.set_index("pid")


def scan_all(cfg) -> pd.DataFrame:
    root = cfg.resolve(cfg.paths.icbhi)
    if not root.is_dir():
        log.warning("ICBHI folder not found: %s (run `python -m resprisk download --icbhi`)", root)
        return pd.DataFrame(columns=COLUMNS)
    diag_path = _find(root, *DIAGNOSIS_FILES)
    demo_path = _find(root, *DEMOGRAPHIC_FILES)
    if diag_path is None:
        raise FileNotFoundError(f"patient_diagnosis.csv not found under {root}")
    diagnosis = read_diagnosis(diag_path)
    demo = read_demographics(demo_path) if demo_path is not None else None
    if demo is None:
        log.warning("demographic_info.txt not found under %s; age/sex/bmi left empty", root)

    class_map = dict(cfg.icbhi.class_map)
    approx = set(cfg.icbhi.approximate)
    rows = []
    for wav in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"):
        parsed = parse_filename(wav.name)
        if parsed is None:
            log.warning("skipping ICBHI file with unexpected name: %s", wav.name)
            continue
        pid = str(int(parsed["pid"]))
        original = diagnosis.get(pid) or diagnosis.get(parsed["pid"])
        label = class_map.get(original) if original is not None else None
        age = sex = bmi = np.nan
        if demo is not None and pid in demo.index:
            r = demo.loc[pid]
            age, sex, bmi = r["age"], r["sex"], r["bmi"]
        try:
            duration = float(sf.info(str(wav)).duration)
        except Exception as exc:  # unreadable file: keep the row, duration NaN
            log.warning("cannot read %s: %s", wav, exc)
            duration = np.nan
        rows.append({
            "filepath": cfg.relative(wav), "recording_id": parsed["recording_id"], "patient_id": pid,
            "label": label, "label_original": original, "approximate": bool(original in approx),
            "age": float(age) if pd.notna(age) else np.nan,
            "sex": sex if isinstance(sex, str) else None,
            "bmi": float(bmi) if pd.notna(bmi) else np.nan, "duration_s": duration,
        })
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["approximate"] = df["approximate"].astype(bool)
    return df.sort_values("filepath", kind="mergesort").reset_index(drop=True)


def scan(cfg) -> pd.DataFrame:
    df = scan_all(cfg)
    if df.empty:
        return df
    return df[df["label"].notna()].reset_index(drop=True)


def summary(cfg, df_all: Optional[pd.DataFrame] = None) -> dict:
    """``data_summary.json['icbhi']`` block."""
    if df_all is None:
        df_all = scan_all(cfg)
    if df_all.empty:
        return {"available": False, "n_recordings": 0, "n_patients": 0, "counts_per_mapped_class": {},
                "dropped": {"n_recordings": 0, "n_patients": 0, "diagnoses": {}}}
    kept = df_all[df_all["label"].notna()]
    dropped = df_all[df_all["label"].isna()]
    from resprisk.data.labels import DISEASE
    return {
        "available": True,
        "n_recordings": int(len(kept)),
        "n_patients": int(kept["patient_id"].nunique()),
        "counts_per_mapped_class": {c: int((kept["label"] == c).sum()) for c in DISEASE},
        "counts_per_diagnosis": {str(k): int(v) for k, v in df_all["label_original"].fillna("unknown")
                                 .value_counts().sort_index().items()},
        "approximate_recordings": int(kept["approximate"].sum()),
        "n_windows_planned": int(sum(max(1, int(d // cfg.icbhi.window_seconds))
                                     for d in kept["duration_s"].fillna(0.0))),
        "total_recordings_found": int(len(df_all)),
        "dropped": {
            "n_recordings": int(len(dropped)),
            "n_patients": int(dropped["patient_id"].nunique()),
            "diagnoses": {str(k): int(v) for k, v in dropped["label_original"].fillna("unknown")
                          .value_counts().sort_index().items()},
        },
    }
