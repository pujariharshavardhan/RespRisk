"""Sub-command ``build-split``: grouped stratified 70/15/15 split and CV folds (spec AC-1.5). Owner: WP2.

    python -m resprisk build-split [--quick] [--force] [--check]

``build_split(cfg, force=False, check=False) -> DataFrame(filepath, label, patient_id, split)``:

1. Asthma clips (``asthma.select``: ``--quick`` caps clips per class), minus ``cfg.paths.qc_removed``
   (run ``qc`` first; a missing file is logged and nothing is excluded).
2. Groups from ``patients.discover_patient_ids`` (clip-level groups when ids are not available).
3. Two-stage grouped assignment with ``StratifiedGroupKFold(shuffle=True, random_state=seed)``:
   stage 1 carves the test groups (the fold closest to ``split.test`` of the clips, preferring folds
   holding every class), stage 2 carves validation from the rest the same way. A deterministic repair
   step then guarantees every class in every split by moving the smallest group of a missing class
   from the split that holds the most groups of it. No group ever spans two splits.
4. Written to ``cfg.paths.split_file`` (exact columns, sorted by filepath, ``\\n`` line ends) and the
   CV folds (``build_cv_folds``: ``StratifiedGroupKFold(split.cv_folds)`` over all rows, same repair so
   every fold holds every class) to ``cfg.paths.cv_file`` (``filepath,fold``).

An existing split file is never silently replaced: identical content -> left untouched; different ->
``FileExistsError`` unless ``force``. ``check=True`` compares the file (and the CV file) with a fresh
build and raises ``SplitMismatch`` on any difference (exit status 1 from the CLI). Also merges
``counts_per_class_split``, ``total`` and ``seed`` into ``<results>/data_summary.json``.

``load_split(cfg)`` reads the split file (``patient_id`` as str).
"""
from __future__ import annotations

import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from resprisk.data.labels import DISEASE

log = logging.getLogger(__name__)

SPLIT_COLUMNS = ["filepath", "label", "patient_id", "split"]
CV_COLUMNS = ["filepath", "fold"]
SPLITS = ["train", "val", "test"]


class SplitMismatch(RuntimeError):
    """``--check`` found a difference between the committed split and a fresh build."""


# ---------------------------------------------------------------- grouped assignment helpers
def _sgkf_folds(labels: np.ndarray, groups: np.ndarray, n_splits: int, seed: int) -> list[np.ndarray]:
    """Row-index arrays of the held-out part of each StratifiedGroupKFold fold."""
    n_groups = len(np.unique(groups))
    _, counts = np.unique(labels, return_counts=True)
    # sklearn refuses n_splits above every class size; tiny (quick/fixture) sets get fewer folds
    n_splits = int(max(2, min(n_splits, n_groups, counts.max())))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    x = np.zeros(len(labels))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*least populated class.*")
        return [test for _, test in sgkf.split(x, labels, groups)]


def _pick_fold(folds: list[np.ndarray], labels: np.ndarray, target: float) -> np.ndarray:
    classes = set(np.unique(labels))
    def key(i):
        f = folds[i]
        complete = set(np.unique(labels[f])) == classes
        return (0 if complete else 1, abs(len(f) - target), i)
    return folds[min(range(len(folds)), key=key)]


def _repair(assign: np.ndarray, labels: np.ndarray, groups: np.ndarray, parts: list) -> np.ndarray:
    """Move whole groups so every class appears in every part (deterministic)."""
    assign = assign.copy()
    classes = sorted(np.unique(labels))
    for _ in range(len(classes) * len(parts) * 4):
        changed = False
        for c in classes:
            for part in parts:
                if np.any((assign == part) & (labels == c)):
                    continue
                # candidate donors: parts holding >1 group with class c
                best = None
                for donor in parts:
                    if donor == part:
                        continue
                    gs = np.unique(groups[(assign == donor) & (labels == c)])
                    if len(gs) < 2:
                        continue
                    sizes = sorted(((int((groups == g).sum()), str(g)) for g in gs))
                    cand = (-len(gs), parts.index(donor), sizes[0])
                    if best is None or cand < best[0]:
                        best = (cand, donor, sizes[0][1])
                if best is None:
                    continue
                g = best[2]
                assign[groups.astype(str) == g] = part
                changed = True
        if not changed:
            break
    return assign


def assign_splits(labels, groups, cfg) -> np.ndarray:
    labels = np.asarray(labels).astype(str)
    groups = np.asarray(groups).astype(str)
    n = len(labels)
    seed = int(cfg.seed)
    p_test, p_val = float(cfg.split.test), float(cfg.split.val)
    assign = np.array(["train"] * n, dtype=object)

    # stage 1: test
    k1 = int(round(1.0 / p_test))
    test_idx = _pick_fold(_sgkf_folds(labels, groups, k1, seed), labels, p_test * n)
    assign[test_idx] = "test"
    # stage 2: val from the remainder
    rest = np.flatnonzero(assign == "train")
    p_val_rest = p_val / max(1e-9, 1.0 - p_test)
    k2 = int(round(1.0 / p_val_rest))
    if len(np.unique(groups[rest])) >= 2:
        folds = _sgkf_folds(labels[rest], groups[rest], k2, seed)
        val_local = _pick_fold(folds, labels[rest], p_val * n)
        assign[rest[val_local]] = "val"
    return _repair(assign, labels, groups, SPLITS)


def build_cv_folds(cfg, df: pd.DataFrame, n_folds: Optional[int] = None, write: bool = True) -> pd.DataFrame:
    """``filepath,fold`` for patient-grouped StratifiedGroupKFold over all rows of ``df``."""
    n_folds = int(n_folds or cfg.split.cv_folds)
    labels = df["label"].astype(str).to_numpy()
    groups = df["patient_id"].astype(str).to_numpy()
    fold = np.full(len(df), -1, dtype=int)
    for k, idx in enumerate(_sgkf_folds(labels, groups, n_folds, int(cfg.seed))):
        fold[idx] = k
    parts = sorted(set(fold.tolist()))
    fold = _repair(fold.astype(object), labels, groups, parts).astype(int)
    out = pd.DataFrame({"filepath": df["filepath"].to_numpy(), "fold": fold}, columns=CV_COLUMNS)
    out = out.sort_values("filepath", kind="mergesort").reset_index(drop=True)
    if write:
        path = cfg.resolve(cfg.paths.cv_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False, lineterminator="\n")
    return out


# ---------------------------------------------------------------- build / load
def fresh_split(cfg) -> pd.DataFrame:
    from resprisk.data import asthma
    from resprisk.data.patients import discover_patient_ids
    from resprisk.data.asthma import load_removed

    df = asthma.select(cfg)
    qc_path = cfg.resolve(cfg.paths.qc_removed)
    if not qc_path.is_file():
        log.warning("%s not found: run `qc` first; no files excluded", cfg.relative(qc_path))
    removed = set(load_removed(cfg)["filepath"].astype(str))
    if removed:
        n0 = len(df)
        df = df[~df["filepath"].isin(removed)].reset_index(drop=True)
        log.info("excluded %d QC-removed file(s)", n0 - len(df))
    if df.empty:
        from resprisk.data.asthma import NoData
        raise NoData(f"no Asthma clips to split under {cfg.paths.asthma_raw}")
    missing = [c for c in DISEASE if not (df["label"] == c).any()]
    if missing:
        raise RuntimeError(f"classes without clips: {missing}")

    ids, info = discover_patient_ids(asthma.rel_names(cfg, df["filepath"]), cfg)
    df = df.assign(patient_id=ids)
    df["split"] = assign_splits(df["label"], df["patient_id"], cfg)
    out = df[SPLIT_COLUMNS].sort_values("filepath", kind="mergesort").reset_index(drop=True)
    out["patient_id"] = out["patient_id"].astype(str)
    return out


def load_split(cfg) -> pd.DataFrame:
    path = cfg.resolve(cfg.paths.split_file)
    df = pd.read_csv(path, dtype={"patient_id": str, "filepath": str, "label": str, "split": str})
    return df[SPLIT_COLUMNS]


def _to_csv_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, lineterminator="\n")


def _counts(df: pd.DataFrame) -> dict:
    return {c: {s: int(((df["label"] == c) & (df["split"] == s)).sum()) for s in SPLITS} for c in DISEASE}


def build_split(cfg, force: bool = False, check: bool = False) -> pd.DataFrame:
    fresh = fresh_split(cfg)
    folds = build_cv_folds(cfg, fresh, write=False)
    split_path = cfg.resolve(cfg.paths.split_file)
    cv_path = cfg.resolve(cfg.paths.cv_file)
    split_text, cv_text = _to_csv_text(fresh), _to_csv_text(folds)

    if check:
        problems = []
        for path, text in ((split_path, split_text), (cv_path, cv_text)):
            if not path.is_file():
                problems.append(f"{cfg.relative(path)} does not exist")
            elif path.read_text(encoding="utf-8") != text:
                problems.append(f"{cfg.relative(path)} differs from a fresh build")
        if problems:
            raise SplitMismatch("; ".join(problems))
        log.info("split check passed: %s and %s match a fresh build", cfg.relative(split_path), cfg.relative(cv_path))
        return fresh

    for path, text in ((split_path, split_text), (cv_path, cv_text)):
        if path.is_file() and not force:
            if path.read_text(encoding="utf-8") == text:
                log.info("%s already up to date", cfg.relative(path))
                continue
            raise FileExistsError(f"{cfg.relative(path)} exists and differs from a fresh build; "
                                  "use --force to overwrite (or --check to compare)")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        log.info("wrote %s (%d rows)", cfg.relative(path), text.count("\n") - 1)

    counts = _counts(fresh)
    for s in SPLITS:
        sub = fresh[fresh["split"] == s]
        log.info("%-5s %4d clips (%.1f%%), %d groups: %s", s, len(sub), 100 * len(sub) / len(fresh),
                 sub["patient_id"].nunique(), {c: counts[c][s] for c in DISEASE})
    from resprisk.data.card import merge_summary
    merge_summary(cfg, {
        "counts_per_class_split": counts,
        "total": int(len(fresh)),
        "totals_per_split": {s: int((fresh["split"] == s).sum()) for s in SPLITS},
        "groups_per_split": {s: int(fresh.loc[fresh["split"] == s, "patient_id"].nunique()) for s in SPLITS},
        "cv_folds": int(folds["fold"].nunique()),
        "seed": int(cfg.seed),
    })
    return fresh


def register(subparsers):
    p = subparsers.add_parser("build-split", help="grouped stratified 70/15/15 split and CV folds")
    p.add_argument("--force", action="store_true", help="overwrite an existing split that differs")
    p.add_argument("--check", action="store_true", help="verify the split file matches a fresh build")


def main(cfg, force: bool = False, check: bool = False, **kwargs):
    from resprisk.data.card import setup_logging
    from resprisk.data.asthma import NoData
    setup_logging()
    try:
        build_split(cfg, force=force, check=check)
    except NoData as exc:
        log.error("%s", exc)
        return 2
    except (SplitMismatch, FileExistsError) as exc:
        log.error("%s", exc)
        return 1
    if not check:
        from resprisk.data.card import try_write_card
        try_write_card(cfg)
    return 0
