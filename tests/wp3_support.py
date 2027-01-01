"""Helpers shared by the WP3 tests (features / caches / dataset). Owner: WP3.

``fixture_split_frame(cfg)`` builds a minimal contract-2.1 split table (``filepath,label,patient_id,split``)
straight from the fixture folders without importing WP2's ``resprisk.data.split``; patients are
assigned by their numeric suffix so no patient appears in two splits and every class is in every split.
``ensure_split_file(cfg)`` writes it to ``cfg.paths.split_file`` (once) and returns the DataFrame.
``ensure_cache(cfg, aug)`` builds the caches (and bank) under the fixture cfg's tmp dirs when they are not
valid yet. ``fixture_icbhi_frame(cfg)`` builds the ICBHI external frame (``filepath,recording_id,patient_id,label``)
from the fixture ``patient_diagnosis.csv`` and ``cfg.icbhi.class_map``.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from resprisk.data.labels import ASTHMA_FOLDER_TO_LABEL

PID_RE = re.compile(r"^(?P<pid>[A-Za-z]+\d+)[_-]")


def fixture_split_frame(cfg) -> pd.DataFrame:
    root = cfg.resolve(cfg.paths.asthma_raw)
    rows = []
    for folder, label in ASTHMA_FOLDER_TO_LABEL.items():
        for p in sorted((root / folder).glob("*.wav")):
            pid = PID_RE.match(p.name).group("pid")
            slot = int(re.sub(r"\D", "", pid)) % 6          # 6 patients per class: 4 train, 1 val, 1 test
            split = "train" if slot < 4 else ("val" if slot == 4 else "test")
            rows.append({"filepath": cfg.relative(p), "label": label, "patient_id": pid, "split": split})
    return pd.DataFrame(rows).sort_values("filepath").reset_index(drop=True)


def ensure_split_file(cfg) -> pd.DataFrame:
    path = cfg.resolve(cfg.paths.split_file)
    if path.is_file():                      # e.g. written by WP2's build_split via the fixture_split fixture
        from resprisk.features.cache import load_split_table

        return load_split_table(path)
    df = fixture_split_frame(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def ensure_cache(cfg, aug: bool = False) -> dict:
    from resprisk.features import cache

    df = ensure_split_file(cfg)
    return cache.build_features(cfg, df, aug=aug)


def fixture_icbhi_frame(cfg) -> pd.DataFrame:
    root = cfg.resolve(cfg.paths.icbhi)
    diag = pd.read_csv(root / "patient_diagnosis.csv", header=None, names=["pid", "diagnosis"], dtype=str)
    mapping = dict(zip(diag["pid"], diag["diagnosis"]))
    rows = []
    for p in sorted((root / "audio_and_txt_files").glob("*.wav")):
        pid = p.stem.split("_")[0]
        label = cfg.icbhi.class_map.get(mapping.get(pid, ""))
        if label is None:
            continue
        rows.append({"filepath": cfg.relative(p), "recording_id": p.stem, "patient_id": pid, "label": label})
    return pd.DataFrame(rows)


def fixture_root(cfg) -> Path:
    return cfg.resolve(cfg.paths.asthma_raw)
