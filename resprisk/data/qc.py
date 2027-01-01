"""Sub-command ``qc``: quality control of the Asthma set (spec AC-1.1, AC-1.2, AC-1.4). Owner: WP2.

    python -m resprisk qc [--quick]

For every Asthma clip (capped per class under ``--quick``):

* load as 16 kHz mono (``soundfile`` read, channel mean, ``librosa.resample``), no normalisation;
* **clipped**: fraction of samples with ``|x| >= qc.clip_threshold`` above ``qc.clip_fraction``;
* **silent**: RMS below ``qc.rms_floor`` after peak normalisation (an all-zero clip has RMS 0);
* **unreadable**: soundfile cannot decode it (value empty).

Writes ``cfg.paths.qc_removed`` (``filepath,reason,value``; header only when nothing is removed) and
``<results>/qc_files.csv`` (per file: sample rate, channels, duration, clip fraction, RMS, reason).
Logs per-class counts against the Plan's 288 / 104 / 401 / 133 / 255 (differences are logged, never
asserted), sample-rate / duration / channel distributions, runs patient-id discovery (AC-1.2) and
merges ``counts_per_class``, ``qc_removed``, ``patient_id``, ``icbhi`` and ``seed`` into
``<results>/data_summary.json`` (other keys are kept). ``run(cfg) -> DataFrame`` of removed files.
Removed files are excluded by ``build-split``.
"""
from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from resprisk.data.asthma import NoData, load_16k_mono, load_removed, measure  # noqa: F401  (re-export)
from resprisk.data.card import setup_logging  # noqa: F401  (re-export)
from resprisk.data.labels import DISEASE

log = logging.getLogger(__name__)

PLAN_COUNTS = {"asthma": 288, "bronchial": 104, "copd": 401, "healthy": 133, "pneumonia": 255}
REMOVED_COLUMNS = ["filepath", "reason", "value"]


def check_file(path, cfg) -> dict:
    out = {"sample_rate": np.nan, "channels": np.nan, "duration_s": np.nan, "clip_fraction": np.nan,
           "rms": np.nan, "reason": "", "value": np.nan}
    try:
        y, info = load_16k_mono(cfg.resolve(path), cfg.audio.sample_rate)
    except Exception as exc:
        log.warning("unreadable: %s (%s)", path, exc)
        out.update(reason="unreadable")
        return out
    out.update(info)
    clip_frac, rms = measure(y, cfg.qc.clip_threshold)
    out.update(clip_fraction=clip_frac, rms=rms)
    if clip_frac > cfg.qc.clip_fraction:
        out.update(reason="clipped", value=clip_frac)
    elif rms < cfg.qc.rms_floor:
        out.update(reason="silent", value=rms)
    return out


def results_dir(cfg) -> Path:
    return cfg.resolve(cfg.paths.results)


def _dist(values) -> dict:
    c = Counter(values)
    return {str(k): int(v) for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))}


def run(cfg, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    from resprisk.data import asthma, icbhi
    from resprisk.data.card import merge_summary
    from resprisk.data.patients import discover_patient_ids

    if df is None:
        df = asthma.select(cfg)
    if df.empty:
        raise NoData(f"no Asthma clips found under {cfg.paths.asthma_raw} "
                     "(run `python -m resprisk download --asthma`)")

    rows = []
    for fp, label in zip(df["filepath"], df["label"]):
        rows.append({"filepath": fp, "label": label, **check_file(fp, cfg)})
    files = pd.DataFrame(rows, columns=["filepath", "label", "sample_rate", "channels", "duration_s",
                                        "clip_fraction", "rms", "reason", "value"])

    removed = files.loc[files["reason"] != "", REMOVED_COLUMNS].reset_index(drop=True)
    out = cfg.resolve(cfg.paths.qc_removed)
    out.parent.mkdir(parents=True, exist_ok=True)
    removed.to_csv(out, index=False, lineterminator="\n", float_format="%.6g")
    res = results_dir(cfg)
    res.mkdir(parents=True, exist_ok=True)
    files.to_csv(res / "qc_files.csv", index=False, lineterminator="\n", float_format="%.6g")

    # ---- logging (AC-1.1)
    counts = {c: int((df["label"] == c).sum()) for c in DISEASE}
    tag = " (quick cap)" if getattr(cfg, "quick_mode", False) else ""
    for c in DISEASE:
        diff = counts[c] - PLAN_COUNTS[c]
        log.info("class %-9s %5d clips%s  (Plan %d, difference %+d)", c, counts[c], tag, PLAN_COUNTS[c], diff)
    log.info("total %d clips (Plan per-class sum %d; the Plan states 1,211)", sum(counts.values()),
             sum(PLAN_COUNTS.values()))
    ok = files[files["reason"] != "unreadable"]
    log.info("sample rates: %s", _dist(ok["sample_rate"].astype(int)))
    log.info("channels: %s", _dist(ok["channels"].astype(int)))
    if len(ok):
        d = ok["duration_s"]
        log.info("durations (s): min %.2f median %.2f max %.2f", d.min(), d.median(), d.max())
    log.info("QC removed %d file(s): %s -> %s", len(removed), _dist(removed["reason"]), cfg.relative(out))

    # ---- patient ids (AC-1.2)
    kept = df[~df["filepath"].isin(removed["filepath"])]
    _, pinfo = discover_patient_ids(asthma.rel_names(cfg, kept["filepath"]), cfg)
    if pinfo["available"]:
        log.info("patient ids: %d/%d files matched %r -> %d ids; clips per id %s",
                 pinfo["n_matched"], pinfo["n_files"], pinfo["regex"], pinfo["n_ids"],
                 pinfo["clips_per_id_histogram"])
    else:
        log.info("patient ids NOT available (best coverage %.1f%% <= %.0f%%): the Asthma split is clip-level, "
                 "ICBHI stays patient-level", 100 * pinfo["coverage"], 100 * cfg.split.min_id_coverage)

    try:
        icbhi_block = icbhi.summary(cfg)
    except Exception as exc:
        log.warning("ICBHI scan failed: %s", exc)
        icbhi_block = {"available": False, "error": str(exc)}

    merge_summary(cfg, {
        "counts_per_class": counts,
        "counts_plan": PLAN_COUNTS,
        "quick_mode": bool(getattr(cfg, "quick_mode", False)),
        "qc_removed": int(len(removed)),
        "qc_removed_reasons": _dist(removed["reason"]),
        "qc_thresholds": {"clip_threshold": cfg.qc.clip_threshold, "clip_fraction": cfg.qc.clip_fraction,
                          "rms_floor": cfg.qc.rms_floor},
        "audio_files": {"sample_rates": _dist(ok["sample_rate"].astype(int)),
                        "channels": _dist(ok["channels"].astype(int)),
                        "duration_s": ({"min": float(ok["duration_s"].min()),
                                        "median": float(ok["duration_s"].median()),
                                        "max": float(ok["duration_s"].max())} if len(ok) else {})},
        "patient_id": pinfo,
        "icbhi": icbhi_block,
        "seed": int(cfg.seed),
    })
    return removed


def register(subparsers):
    subparsers.add_parser("qc", help="quality control: clipped and near-silent files, patient-id discovery")


def main(cfg, **kwargs):
    setup_logging()
    try:
        run(cfg)
    except NoData as exc:
        log.error("%s", exc)
        return 2
    from resprisk.data.card import try_write_card
    try_write_card(cfg)
    return 0
