"""Sub-command ``make-clinical``: clinical profiles, risk index, combined table (spec AC-3.1-3.6). Owner: WP4.

    python -m resprisk make-clinical [--quick] [--force] [--check]

Chain (``build_combined(cfg, force=False, check=False) -> combined DataFrame``):

1. Asthma split (``cfg.paths.split_file``, WP2 ``load_split``) + ICBHI scan (WP2 ``icbhi.scan``; an absent
   ICBHI folder is logged and skipped).
2. Patient groups, one per ``(dataset, patient_id)`` (ICBHI with real age/sex) -> ``simulate.make_clinical``.
3. Risk points on the true label; cut-offs by ``risk.choose_cutoffs`` over the **Asthma** patient groups
   (ICBHI is external and never shapes anything); tiers for every group.
4. Leakage guard (``leakage.check``: B2-disease on train -> val accuracy). On failure the summary records it
   and the command exits (``SystemExit``, status 1) **before** writing any table, so no leaky artefact is
   left behind for the trainers.
5. ``cfg.paths.clinical`` (``CLINICAL_COLUMNS``, one row per group) and ``cfg.paths.combined``
   (``COMBINED_COLUMNS``): Asthma rows = one per clip (``recording_id`` = file stem, ``window`` = 0, split
   from the split file); ICBHI rows = one per recording, ``split = external``, ``window = -1`` meaning "all
   windows of the recording" (window cutting is WP3's ``build_external_cache``). Sorted by dataset
   (asthma, icbhi) then filepath.
6. ``<cfg.paths.splits>/icbhi_index.csv`` (``filepath,recording_id,patient_id,label``) from the scan, so
   ``build-features`` builds the external cache.
7. ``<models>/clin_scaler.json`` fitted on the Asthma train rows of the combined table.
8. ``data_summary.json`` merge (``clinical`` block of contract 2.3) and the risk index page
   (``report/risk_index.md``; ``<results>/risk_index.md`` in quick mode so fixture runs never touch the repo).

Existing tables are never silently replaced: identical content is left alone, different content raises
``FileExistsError`` unless ``force``. ``check=True`` compares both tables with a fresh build, writes
nothing and raises ``ClinicalMismatch`` on any difference (status 1 from the CLI).

Python API::

    load_combined(cfg) -> DataFrame
    align_clinical(cfg, index_df) -> (clin float32 (n, 13) scaled, risk int32 (n,))

``align_clinical`` keys every row of a cache index (``index_<split>.csv``) on ``(dataset, patient_id)``:
``dataset`` from an explicit column, else from the combined table's filepaths, else from the filepath
prefix (``cfg.paths.icbhi``). The scaler is ``<models>/clin_scaler.json`` (fitted from the combined
train rows and saved when missing). Risk ids follow ``labels.RISK`` (0 low, 1 moderate, 2 high).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from resprisk.clinical import encode as enc
from resprisk.clinical import leakage, risk
from resprisk.clinical.simulate import PROFILE_COLUMNS, make_clinical
from resprisk.data.labels import RISK, SYMPTOMS, risk_to_index

log = logging.getLogger(__name__)

CLINICAL_FIELDS = ["age", "sex", "spo2", "smoking", "pack_years", *SYMPTOMS]
CLINICAL_COLUMNS = ["patient_id", "dataset", "label", *CLINICAL_FIELDS, "risk_points", "risk_tier",
                    "clinical_source", "clinical_profile"]
COMBINED_COLUMNS = ["filepath", "dataset", "label", "patient_id", "split", "recording_id", "window",
                    "risk_tier", "risk_points", "clinical_source", *CLINICAL_FIELDS, "clinical_profile"]
ICBHI_INDEX_COLUMNS = ["filepath", "recording_id", "patient_id", "label"]
DATASETS = ("asthma", "icbhi")
ICBHI_INDEX_FILE = "icbhi_index.csv"
_DTYPES = {"patient_id": str, "filepath": str, "recording_id": str, "dataset": str, "label": str,
           "split": str, "sex": str, "smoking": str, "risk_tier": str, "clinical_source": str,
           "clinical_profile": str}


class ClinicalMismatch(RuntimeError):
    """``--check`` found a difference between the tables on disk and a fresh build."""


# ---------------------------------------------------------------- inputs
def _scan_icbhi(cfg) -> pd.DataFrame:
    from resprisk.data import icbhi

    root = cfg.resolve(cfg.paths.icbhi)
    if not root.is_dir():
        log.info("ICBHI folder %s not found: building the clinical tables for the Asthma set only", root)
        return pd.DataFrame(columns=icbhi.COLUMNS)
    try:
        return icbhi.scan(cfg)
    except FileNotFoundError as exc:
        log.warning("ICBHI skipped: %s", exc)
        return pd.DataFrame(columns=icbhi.COLUMNS)


def make_groups(split: pd.DataFrame, icbhi_df: pd.DataFrame) -> pd.DataFrame:
    a = split.copy()
    a["patient_id"] = a["patient_id"].astype(str)
    conflict = a.groupby("patient_id")["label"].nunique()
    if (conflict > 1).any():
        log.warning("%d Asthma patient ids carry more than one label; the first label is used for the profile",
                    int((conflict > 1).sum()))
    ga = a.drop_duplicates("patient_id")[["patient_id", "label"]].copy()
    ga["dataset"], ga["age_real"], ga["sex_real"] = "asthma", np.nan, None
    ga = ga.sort_values("patient_id", kind="mergesort")
    parts = [ga]
    if icbhi_df is not None and not icbhi_df.empty:
        gi = icbhi_df.copy()
        gi["patient_id"] = gi["patient_id"].astype(str)
        gi = gi.drop_duplicates("patient_id")[["patient_id", "label", "age", "sex"]]
        gi = gi.rename(columns={"age": "age_real", "sex": "sex_real"})
        gi["dataset"] = "icbhi"
        gi["_k"] = pd.to_numeric(gi["patient_id"], errors="coerce")
        gi = gi.sort_values(["_k", "patient_id"], kind="mergesort").drop(columns="_k")
        parts.append(gi)
    groups = pd.concat(parts, ignore_index=True)
    return groups[["patient_id", "dataset", "label", "age_real", "sex_real"]]


# ---------------------------------------------------------------- build
def fresh_tables(cfg, split: Optional[pd.DataFrame] = None, icbhi_df: Optional[pd.DataFrame] = None,
                 background_share: Optional[float] = None) -> dict:
    """In-memory build: ``{clinical, combined, icbhi_index, cutoffs, groups}`` (no files written)."""
    from resprisk.data.split import load_split

    if split is None:
        split = load_split(cfg)
    if icbhi_df is None:
        icbhi_df = _scan_icbhi(cfg)
    groups = make_groups(split, icbhi_df)
    prof = make_clinical(groups, cfg, seed=int(cfg.seed), background_share=background_share)
    prof["risk_points"] = risk.risk_points_frame(prof, cfg)
    asthma_mask = prof["dataset"] == "asthma"
    cutoffs = risk.choose_cutoffs(prof.loc[asthma_mask, "risk_points"], cfg)
    prof["risk_tier"] = risk.risk_tiers(prof["risk_points"], cutoffs)
    clinical = prof[CLINICAL_COLUMNS].reset_index(drop=True)

    key = ["dataset", "patient_id"]
    a = split.copy()
    a["patient_id"] = a["patient_id"].astype(str)
    a["dataset"] = "asthma"
    a["recording_id"] = a["filepath"].map(lambda p: Path(str(p)).stem)
    a["window"] = 0
    a = a.drop(columns=["label"]).merge(clinical, on=key, how="left", validate="many_to_one")
    parts = [a]
    icbhi_index = pd.DataFrame(columns=ICBHI_INDEX_COLUMNS)
    if icbhi_df is not None and not icbhi_df.empty:
        icbhi_index = icbhi_df[ICBHI_INDEX_COLUMNS].copy()
        icbhi_index["patient_id"] = icbhi_index["patient_id"].astype(str)
        icbhi_index = icbhi_index.sort_values("filepath", kind="mergesort").reset_index(drop=True)
        i = icbhi_index.drop(columns=["label"]).copy()
        i["dataset"], i["split"], i["window"] = "icbhi", "external", -1
        i = i.merge(clinical, on=key, how="left", validate="many_to_one")
        parts.append(i)
    combined = pd.concat(parts, ignore_index=True)
    if combined["risk_tier"].isna().any():
        raise RuntimeError("combined table has rows without a clinical profile")
    combined["window"] = combined["window"].astype(int)
    combined["_d"] = combined["dataset"].map({d: k for k, d in enumerate(DATASETS)})
    combined = combined.sort_values(["_d", "filepath"], kind="mergesort").drop(columns="_d")
    combined = combined[COMBINED_COLUMNS].reset_index(drop=True)
    return {"clinical": clinical, "combined": combined, "icbhi_index": icbhi_index, "cutoffs": cutoffs,
            "groups": groups}


def _csv_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, lineterminator="\n")


def icbhi_index_path(cfg) -> Path:
    """``<cfg.paths.splits>/icbhi_index.csv`` (same as ``features.cache.icbhi_index_path``, without importing TF)."""
    return cfg.resolve(cfg.paths.splits) / ICBHI_INDEX_FILE


def risk_index_path(cfg) -> Path:
    if getattr(cfg, "quick_mode", False):
        return cfg.resolve(cfg.paths.results) / "risk_index.md"
    return cfg.root / "report" / "risk_index.md"


def build_combined(cfg, force: bool = False, check: bool = False) -> pd.DataFrame:
    t = fresh_tables(cfg)
    clinical, combined, cutoffs = t["clinical"], t["combined"], t["cutoffs"]
    clin_path, comb_path = cfg.resolve(cfg.paths.clinical), cfg.resolve(cfg.paths.combined)
    texts = ((clin_path, _csv_text(clinical)), (comb_path, _csv_text(combined)))

    if check:
        problems = []
        for path, text in texts:
            if not path.is_file():
                problems.append(f"{cfg.relative(path)} does not exist")
            elif path.read_text(encoding="utf-8") != text:
                problems.append(f"{cfg.relative(path)} differs from a fresh build")
        if problems:
            raise ClinicalMismatch("; ".join(problems))
        log.info("clinical check passed: %s and %s match a fresh build", cfg.relative(clin_path), cfg.relative(comb_path))
        return combined

    for path, text in texts:
        if path.is_file() and not force and path.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"{cfg.relative(path)} exists and differs from a fresh build; "
                                  "use --force to overwrite (or --check to compare)")

    from resprisk.data.card import merge_summary

    asthma = clinical[clinical["dataset"] == "asthma"]
    n_icbhi = int((clinical["dataset"] == "icbhi").sum())
    guard = leakage.check(cfg, combined)
    log.info("leakage guard: B2-disease val accuracy %.3f (threshold %.2f, %d train / %d val rows) -> %s",
             guard["val_accuracy"], guard["threshold"], guard["n_train"], guard["n_val"],
             "passed" if guard["passed"] else "FAILED")
    summary = {
        "background_share": float(cfg.clinical.background_share),
        "leakage_val_accuracy": guard["val_accuracy"],
        "leakage_passed": guard["passed"],
        "leakage_threshold": guard["threshold"],
        "tier_cutoffs": {"moderate_min": int(cutoffs["moderate_min"]), "high_min": int(cutoffs["high_min"])},
        "tier_cutoffs_default": cfg.clinical.risk.tier_cutoffs.to_dict(),
        "tier_cutoffs_changed": bool(cutoffs["changed"]),
        "tier_shares": cutoffs["shares"],
        "tier_shares_basis": "asthma patient groups",
        "n_patients": int(len(clinical)),
        "n_patients_per_dataset": {"asthma": int(len(asthma)), "icbhi": n_icbhi},
        "background_profiles": int((clinical["clinical_profile"] == "background").sum()),
        "fields_real": {"icbhi": ["age", "sex"]} if n_icbhi else {},
    }
    if not guard["passed"]:
        merge_summary(cfg, {"clinical": summary})
        raise SystemExit(leakage.failure_message(guard))

    for path, text in texts:
        if path.is_file() and path.read_text(encoding="utf-8") == text:
            log.info("%s already up to date", cfg.relative(path))
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        log.info("wrote %s (%d rows)", cfg.relative(path), text.count("\n") - 1)

    if not t["icbhi_index"].empty:
        ip = icbhi_index_path(cfg)
        ip.parent.mkdir(parents=True, exist_ok=True)
        t["icbhi_index"].to_csv(ip, index=False, lineterminator="\n")
        log.info("wrote %s (%d recordings)", cfg.relative(ip), len(t["icbhi_index"]))

    train = combined[(combined["dataset"] == "asthma") & (combined["split"] == "train")]
    sp = enc.save_scaler(enc.fit_scaler(train), enc.scaler_path(cfg))
    log.info("clinical scaler fitted on %d train rows -> %s", len(train), cfg.relative(sp))

    merge_summary(cfg, {"clinical": summary})
    rp = risk.write_risk_index(cfg, cutoffs, risk_index_path(cfg), n_patients=len(asthma))
    log.info("risk index: cut-offs moderate>=%d high>=%d, shares %s -> %s", cutoffs["moderate_min"],
             cutoffs["high_min"], cutoffs["shares"], cfg.relative(rp))
    return combined


# ---------------------------------------------------------------- readers
def load_combined(cfg) -> pd.DataFrame:
    path = cfg.resolve(cfg.paths.combined)
    if not path.is_file():
        raise FileNotFoundError(f"combined table not found: {path} (run `python -m resprisk make-clinical`)")
    df = pd.read_csv(path, dtype=_DTYPES, keep_default_na=False, na_values=[""])
    return df[COMBINED_COLUMNS]


def load_clinical(cfg) -> pd.DataFrame:
    path = cfg.resolve(cfg.paths.clinical)
    if not path.is_file():
        raise FileNotFoundError(f"clinical table not found: {path} (run `python -m resprisk make-clinical`)")
    return pd.read_csv(path, dtype=_DTYPES, keep_default_na=False, na_values=[""])[CLINICAL_COLUMNS]


def load_clin_scaler(cfg, combined: Optional[pd.DataFrame] = None) -> dict:
    """``<models>/clin_scaler.json``; fitted from the combined train rows and saved when missing."""
    path = enc.scaler_path(cfg)
    if path.is_file():
        return enc.load_scaler(path)
    combined = load_combined(cfg) if combined is None else combined
    train = combined[(combined["dataset"] == "asthma") & (combined["split"] == "train")]
    scaler = enc.fit_scaler(train)
    enc.save_scaler(scaler, path)
    return scaler


def infer_dataset(cfg, filepaths, combined: Optional[pd.DataFrame] = None) -> np.ndarray:
    fps = pd.Series(filepaths, dtype=object).astype(str)
    known = {}
    if combined is not None:
        known = dict(zip(combined["filepath"].astype(str), combined["dataset"].astype(str)))
    prefix = cfg.relative(cfg.paths.icbhi).rstrip("/") + "/"
    return np.array([known.get(f) or ("icbhi" if f.startswith(prefix) else "asthma") for f in fps], dtype=object)


def align_clinical(cfg, index_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    combined = load_combined(cfg)
    scaler = load_clin_scaler(cfg, combined)
    if "dataset" in index_df.columns:
        datasets = index_df["dataset"].astype(str).to_numpy(dtype=object)
    else:
        datasets = infer_dataset(cfg, index_df["filepath"], combined)
    keys = pd.DataFrame({"dataset": datasets, "patient_id": index_df["patient_id"].fillna("").astype(str).to_numpy()})
    prof = combined.drop_duplicates(["dataset", "patient_id"])[["dataset", "patient_id", *CLINICAL_FIELDS, "risk_tier"]]
    rows = keys.merge(prof, on=["dataset", "patient_id"], how="left", validate="many_to_one")
    missing = rows["risk_tier"].isna()
    if missing.any():
        sample = rows.loc[missing, ["dataset", "patient_id"]].drop_duplicates().head(5).values.tolist()
        raise KeyError(f"{int(missing.sum())} index rows have no clinical profile in {cfg.paths.combined} "
                       f"(e.g. {sample}); re-run `python -m resprisk make-clinical`")
    clin = enc.encode(rows, scaler)
    risk_ids = rows["risk_tier"].map(risk_to_index).to_numpy(dtype=np.int32)
    return clin, risk_ids


# ---------------------------------------------------------------- CLI
def register(subparsers):
    p = subparsers.add_parser("make-clinical", help="simulate clinical profiles, risk index, combined table")
    p.add_argument("--force", action="store_true", help="overwrite clinical.csv / combined.csv that differ")
    p.add_argument("--check", action="store_true", help="verify the tables on disk match a fresh build")


def main(cfg, force: bool = False, check: bool = False, **kwargs):
    from resprisk.data.card import setup_logging

    setup_logging()
    split_path = cfg.resolve(cfg.paths.split_file)
    if not split_path.is_file():
        log.error("split file not found: %s (run `python -m resprisk build-split` first)", split_path)
        return 2
    try:
        combined = build_combined(cfg, force=force, check=check)
    except (ClinicalMismatch, FileExistsError) as exc:
        log.error("%s", exc)
        return 1
    if not check:
        counts = combined.groupby(["dataset", "split"]).size().to_dict()
        log.info("combined rows per (dataset, split): %s", {f"{d}/{s}": int(n) for (d, s), n in counts.items()})
        from resprisk.data.card import try_write_card
        try_write_card(cfg)
    return 0


__all__ = ["build_combined", "load_combined", "load_clinical", "align_clinical", "load_clin_scaler",
           "fresh_tables", "make_groups", "CLINICAL_COLUMNS", "COMBINED_COLUMNS", "ICBHI_INDEX_COLUMNS",
           "RISK", "PROFILE_COLUMNS"]
