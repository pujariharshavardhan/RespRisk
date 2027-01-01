"""Sub-command ``build-features``: Mel + handcrafted caches and the augmentation bank (spec AC-2.4/2.5).

Owner: WP3. Contract 2.2.

Usage::

    python -m resprisk build-features [--quick] [--aug] [--force]

Reads the split table ``cfg.paths.split_file`` (contract 2.1: ``filepath,label,patient_id,split``) with
pandas and writes, under ``<cfg.paths.cache>`` (``data/cache`` or ``data/cache_quick``), for each split
``s`` in ``train, val, test``:

* ``mel_<s>.npy``    float32 ``(n, 128, 251)`` (``.npy`` memmap, opened with ``mmap_mode="r"``)
* ``hand_<s>.npy``   float32 ``(n, 70)`` **unscaled** handcrafted vectors
* ``index_<s>.csv``  columns ``filepath,label,label_index,patient_id,row,recording_id,window``
  (``row`` = position in the memmap; Asthma clips: ``recording_id`` = file stem, ``window`` = 0)
* ``cache_meta.json`` ``{split_sha256, config_sha256, n: {split: n}, bank: {...} when built}``

External (ICBHI) split: ``build_external_cache(cfg, df_icbhi)`` with ``df_icbhi`` columns
``filepath,recording_id,patient_id,label`` (WP2 ``resprisk.data.icbhi.scan`` output) cuts every recording
into 4 s windows (``audio.load_windows``) and writes ``mel_external.npy`` etc. with one row per window
and the ``recording_id`` column for per-recording averaging (AC-2.4). The CLI calls it only when the
index CSV ``<cfg.paths.splits>/icbhi_index.csv`` exists (``ICBHI_INDEX_FILE``) - WP2's ``build-split``
(or WP4 / WP6 before ``external``) writes that file from ``icbhi.scan``; WP6 may also call
``build_external_cache`` directly with the scan DataFrame.

Validity: ``cache_is_valid(cfg)`` compares the SHA-256 of the canonical split table content and of the
preprocessing config sections (``audio, mel, handcrafted, seed`` + the quick cap when ``--quick``)
with ``cache_meta.json``; ``build-features`` skips a valid cache unless ``--force``. A changed split
file or preprocessing key therefore triggers a rebuild automatically.

Bank (``--aug``): ``build_bank(cfg)`` writes ``<cfg.paths.aug_bank>/mel_train_v<k>.npy`` (memmap
``(n_train, 128, 251)``) and ``hand_train_v<k>.npy`` (``(n_train, 70)`` unscaled) for
``k in range(bank_size)`` in ``index_train.csv`` row order, ``bank_size = cfg.augment.bank_size``
(``cfg.quick.aug_bank_size`` in quick mode). Variant ``k`` of row ``r`` draws its own stretch / pitch /
SNR from ``np.random.default_rng([cfg.seed, r, k])`` so two builds are byte-identical (AC-2.5).
``bank_meta.json`` records the hashes; ``bank_is_valid(cfg)`` checks them; ``open_bank(cfg, k)`` opens
one variant.

Quick mode caps the rows per (split, label) at ``cfg.quick.max_clips_per_class`` (first rows in split
file order, which is sorted by filepath) - ``cap_per_class(df, cfg)``.

Python API (used by WP5/6/7/8)::

    from resprisk.features import cache
    cache.build_features(cfg, df, aug=False) -> dict{n: {...}, cache: Path, ...}
    cache.open_cache(cfg, split) -> (mel memmap (n,128,251), hand ndarray (n,70), index DataFrame)
    cache.cache_is_valid(cfg) -> bool
    cache.build_bank(cfg) -> dict; cache.open_bank(cfg, k) -> (mel memmap, hand ndarray); cache.bank_size(cfg)
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from resprisk.data.labels import label_to_index
from resprisk.features import audio as audio_mod
from resprisk.features.augment import augment_wave, variant_rng
from resprisk.features.handcrafted import handcrafted
from resprisk.features.mel import mel

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
SPLIT_COLUMNS = ["filepath", "label", "patient_id", "split"]
INDEX_COLUMNS = ["filepath", "label", "label_index", "patient_id", "row", "recording_id", "window"]
EXTERNAL_COLUMNS = ["filepath", "recording_id", "patient_id", "label"]
META_FILE = "cache_meta.json"
BANK_META_FILE = "bank_meta.json"
ICBHI_INDEX_FILE = "icbhi_index.csv"
CONFIG_SECTIONS = ("audio", "mel", "handcrafted")
BANK_SECTIONS = ("augment",)


# ---------------------------------------------------------------- CLI
def register(subparsers) -> None:
    p = subparsers.add_parser("build-features", help="Mel + handcrafted caches and the augmentation bank")
    p.add_argument("--aug", action="store_true", help="also build the augmentation bank for the train split")
    p.add_argument("--force", action="store_true", help="rebuild even when the cache / bank hashes match")


def main(cfg: Any, aug: bool = False, force: bool = False, **kwargs: Any) -> int:
    split_path = cfg.resolve(cfg.paths.split_file)
    if not split_path.is_file():
        raise FileNotFoundError(f"split file not found: {split_path} (run `python -m resprisk build-split` first)")
    df = load_split_table(split_path)
    df_icbhi = None
    icbhi_index = icbhi_index_path(cfg)
    if icbhi_index.is_file():
        df_icbhi = pd.read_csv(icbhi_index)
    result = build_features(cfg, df, aug=aug, force=force, df_icbhi=df_icbhi)
    sys.stdout.write(json.dumps({k: v for k, v in result.items() if k != "index"}, indent=1, default=str) + "\n")
    return 0


# ---------------------------------------------------------------- paths and hashes
def cache_dir(cfg: Any) -> Path:
    return cfg.resolve(cfg.paths.cache)


def bank_dir(cfg: Any) -> Path:
    return cfg.resolve(cfg.paths.aug_bank)


def icbhi_index_path(cfg: Any) -> Path:
    return cfg.resolve(cfg.paths.splits) / ICBHI_INDEX_FILE


def mel_path(cfg: Any, split: str) -> Path:
    return cache_dir(cfg) / f"mel_{split}.npy"


def hand_path(cfg: Any, split: str) -> Path:
    return cache_dir(cfg) / f"hand_{split}.npy"


def index_path(cfg: Any, split: str) -> Path:
    return cache_dir(cfg) / f"index_{split}.csv"


def bank_size(cfg: Any) -> int:
    return int(cfg.quick.aug_bank_size) if getattr(cfg, "quick_mode", False) else int(cfg.augment.bank_size)


def load_split_table(path: str | os.PathLike) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"filepath": str, "label": str, "patient_id": str, "split": str})
    missing = [c for c in SPLIT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"split file {path} lacks columns {missing}; expected {SPLIT_COLUMNS}")
    return df


def canonical_split(df: pd.DataFrame) -> pd.DataFrame:
    out = df[SPLIT_COLUMNS].copy()
    out["patient_id"] = out["patient_id"].fillna("").astype(str)
    return out.sort_values("filepath", kind="mergesort").reset_index(drop=True)


def split_sha256(df: pd.DataFrame) -> str:
    return hashlib.sha256(canonical_split(df).to_csv(index=False).encode("utf-8")).hexdigest()


def _sections_dict(cfg: Any, sections: tuple[str, ...]) -> dict:
    d = {name: cfg[name].to_dict() for name in sections}
    d["seed"] = int(cfg.seed)
    if getattr(cfg, "quick_mode", False):
        d["quick"] = {"max_clips_per_class": int(cfg.quick.max_clips_per_class)}
    return d


def config_sha256(cfg: Any, sections: tuple[str, ...] = CONFIG_SECTIONS) -> str:
    payload = json.dumps(_sections_dict(cfg, sections), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def bank_config_sha256(cfg: Any) -> str:
    d = _sections_dict(cfg, CONFIG_SECTIONS + BANK_SECTIONS)
    d["bank_size"] = bank_size(cfg)
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _read_json(path: Path) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True)


def read_meta(cfg: Any) -> Optional[dict]:
    return _read_json(cache_dir(cfg) / META_FILE)


def _current_split_sha(cfg: Any, df: Optional[pd.DataFrame] = None) -> Optional[str]:
    if df is None:
        path = cfg.resolve(cfg.paths.split_file)
        if not path.is_file():
            return None
        df = load_split_table(path)
    return split_sha256(df)


def cache_is_valid(cfg: Any, df: Optional[pd.DataFrame] = None, splits: tuple[str, ...] = SPLITS) -> bool:
    """True when ``cache_meta.json`` matches the current split table and preprocessing config and every
    cache file of ``splits`` exists."""
    meta = read_meta(cfg)
    if not meta:
        return False
    sha = _current_split_sha(cfg, df)
    if sha is None or meta.get("split_sha256") != sha or meta.get("config_sha256") != config_sha256(cfg):
        return False
    n = meta.get("n") or {}
    for s in splits:
        if s not in n:
            return False
        if not (mel_path(cfg, s).is_file() and hand_path(cfg, s).is_file() and index_path(cfg, s).is_file()):
            return False
    return True


def bank_is_valid(cfg: Any, df: Optional[pd.DataFrame] = None) -> bool:
    meta = _read_json(bank_dir(cfg) / BANK_META_FILE)
    if not meta:
        return False
    sha = _current_split_sha(cfg, df)
    if sha is None or meta.get("split_sha256") != sha or meta.get("config_sha256") != bank_config_sha256(cfg):
        return False
    k = int(meta.get("bank_size", -1))
    if k != bank_size(cfg):
        return False
    return all((bank_dir(cfg) / f"mel_train_v{i}.npy").is_file() and (bank_dir(cfg) / f"hand_train_v{i}.npy").is_file()
               for i in range(k))


# ---------------------------------------------------------------- building
def cap_per_class(df: pd.DataFrame, cfg: Any) -> pd.DataFrame:
    """Quick mode: keep at most ``cfg.quick.max_clips_per_class`` rows per (split, label), in table order."""
    if not getattr(cfg, "quick_mode", False):
        return df
    cap = int(cfg.quick.max_clips_per_class)
    keys = ["split", "label"] if "split" in df.columns else ["label"]
    return df.groupby(keys, sort=False, group_keys=False).head(cap).reset_index(drop=True)


def _write_split_cache(cfg: Any, split: str, rows: list[dict], waves_iter) -> int:
    """Write mel/hand/index for one split from an iterator of (row dict, wave) pairs; returns n."""
    n = len(rows)
    out = cache_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    n_mels, n_frames, dim = int(cfg.mel.n_mels), int(cfg.mel.n_frames), int(cfg.handcrafted.dim)
    mel_mm = np.lib.format.open_memmap(mel_path(cfg, split), mode="w+", dtype=np.float32, shape=(n, n_mels, n_frames))
    hand = np.zeros((n, dim), dtype=np.float32)
    for i, wave in enumerate(waves_iter):
        mel_mm[i] = mel(wave, cfg)
        hand[i] = handcrafted(wave, cfg)
    mel_mm.flush()
    del mel_mm
    np.save(hand_path(cfg, split), hand)
    index = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    index["row"] = np.arange(n, dtype=int)
    index.to_csv(index_path(cfg, split), index=False)
    return n


def _asthma_rows(cfg: Any, part: pd.DataFrame) -> list[dict]:
    rows = []
    for fp, label, pid in zip(part["filepath"], part["label"], part["patient_id"]):
        rows.append({"filepath": str(fp), "label": str(label), "label_index": label_to_index(label),
                     "patient_id": "" if pd.isna(pid) else str(pid), "row": 0,
                     "recording_id": Path(str(fp)).stem, "window": 0})
    return rows


def build_split_cache(cfg: Any, df: pd.DataFrame, split: str) -> int:
    part = canonical_split(df)
    part = part[part["split"] == split].reset_index(drop=True)
    part = cap_per_class(part, cfg)
    rows = _asthma_rows(cfg, part)
    waves = (audio_mod.load_clip(cfg.resolve(fp), cfg) for fp in part["filepath"])
    n = _write_split_cache(cfg, split, rows, waves)
    log.info("cache %s: %d clips", split, n)
    return n


def build_external_cache(cfg: Any, df_icbhi: pd.DataFrame, force: bool = False) -> int:
    """ICBHI windows -> ``mel_external.npy``, ``hand_external.npy``, ``index_external.csv``; returns n windows."""
    missing = [c for c in EXTERNAL_COLUMNS if c not in df_icbhi.columns]
    if missing:
        raise ValueError(f"df_icbhi lacks columns {missing}; expected {EXTERNAL_COLUMNS}")
    part = df_icbhi[EXTERNAL_COLUMNS].copy()
    part = part[part["label"].notna()].sort_values("filepath", kind="mergesort").reset_index(drop=True)
    ext_sha = hashlib.sha256(part.to_csv(index=False).encode("utf-8")).hexdigest()
    meta = read_meta(cfg) or {}
    files_ok = all(p.is_file() for p in (mel_path(cfg, "external"), hand_path(cfg, "external"), index_path(cfg, "external")))
    if not force and files_ok and meta.get("external_sha256") == ext_sha and "external" in (meta.get("n") or {}):
        log.info("external cache valid, skipping")
        return int(meta["n"]["external"])
    # pass 1: window counts (cheap decode + resample, no features) so the memmap size is exact
    window = int(cfg.audio.n_samples)
    rows: list[dict] = []
    for fp, rec, pid, label in zip(part["filepath"], part["recording_id"], part["patient_id"], part["label"]):
        k = audio_mod.n_windows(len(audio_mod.load_resampled(cfg.resolve(fp), cfg)), window)
        for w in range(k):
            rows.append({"filepath": str(fp), "label": str(label), "label_index": label_to_index(label),
                         "patient_id": str(pid), "row": 0, "recording_id": str(rec), "window": w})
    # pass 2: features, streamed window by window into the memmap
    waves = (w for fp in part["filepath"] for w in audio_mod.load_windows(cfg.resolve(fp), cfg))
    n = _write_split_cache(cfg, "external", rows, waves)
    meta = read_meta(cfg) or {}
    meta.setdefault("n", {})["external"] = n
    meta["external_sha256"] = ext_sha
    _write_json(cache_dir(cfg) / META_FILE, meta)
    log.info("cache external: %d windows from %d recordings", n, len(part))
    return n


def build_features(cfg: Any, df: pd.DataFrame, aug: bool = False, force: bool = False,
                   df_icbhi: Optional[pd.DataFrame] = None) -> dict:
    """Build (or validate and skip) the train/val/test caches, optionally external and the bank."""
    df = canonical_split(df)
    bad = sorted(set(df["split"]) - set(SPLITS))
    if bad:
        raise ValueError(f"unknown split values {bad}; expected {list(SPLITS)}")
    result: dict[str, Any] = {"cache": str(cache_dir(cfg)), "aug_bank": str(bank_dir(cfg)), "skipped": False}
    if cache_is_valid(cfg, df) and not force:
        meta = read_meta(cfg) or {}
        result.update({"skipped": True, "n": meta.get("n", {})})
        log.info("cache valid, skipping (use --force to rebuild): %s", cache_dir(cfg))
    else:
        out = cache_dir(cfg)
        if out.is_dir():
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        n = {s: build_split_cache(cfg, df, s) for s in SPLITS}
        _write_json(out / META_FILE, {"split_sha256": split_sha256(df), "config_sha256": config_sha256(cfg), "n": n})
        result["n"] = n
    if df_icbhi is not None:
        n_ext = build_external_cache(cfg, df_icbhi, force=force)
        result.setdefault("n", {})["external"] = n_ext
    if aug:
        result["bank"] = build_bank(cfg, df=df, force=force)
    return result


def build_bank(cfg: Any, df: Optional[pd.DataFrame] = None, force: bool = False) -> dict:
    """Augmentation bank for the train cache rows (AC-2.5). Deterministic per (cfg.seed, row, k)."""
    k_total = bank_size(cfg)
    if bank_is_valid(cfg, df) and not force:
        meta = _read_json(bank_dir(cfg) / BANK_META_FILE) or {}
        log.info("bank valid, skipping: %s", bank_dir(cfg))
        return {"skipped": True, "bank_size": k_total, "n": meta.get("n")}
    if not index_path(cfg, "train").is_file():
        raise FileNotFoundError(f"train cache missing ({index_path(cfg, 'train')}); build the cache first")
    index = pd.read_csv(index_path(cfg, "train"))
    n = len(index)
    out = bank_dir(cfg)
    if out.is_dir():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    n_mels, n_frames, dim = int(cfg.mel.n_mels), int(cfg.mel.n_frames), int(cfg.handcrafted.dim)
    mels = [np.lib.format.open_memmap(out / f"mel_train_v{k}.npy", mode="w+", dtype=np.float32,
                                      shape=(n, n_mels, n_frames)) for k in range(k_total)]
    hands = [np.zeros((n, dim), dtype=np.float32) for _ in range(k_total)]
    seed = int(cfg.seed)
    for fp, row in zip(index["filepath"], index["row"]):
        clean = audio_mod.load_clip(cfg.resolve(fp), cfg)
        for k in range(k_total):
            wave = augment_wave(clean, cfg, variant_rng(seed, int(row), k))
            mels[k][int(row)] = mel(wave, cfg)
            hands[k][int(row)] = handcrafted(wave, cfg)
    for k in range(k_total):
        mels[k].flush()
        np.save(out / f"hand_train_v{k}.npy", hands[k])
    del mels
    split_sha = _current_split_sha(cfg, df) or (read_meta(cfg) or {}).get("split_sha256", "")
    _write_json(out / BANK_META_FILE, {"split_sha256": split_sha, "config_sha256": bank_config_sha256(cfg),
                                       "bank_size": k_total, "n": n})
    meta = read_meta(cfg) or {}
    meta["bank"] = {"bank_size": k_total, "n": n, "dir": str(out)}
    _write_json(cache_dir(cfg) / META_FILE, meta)
    log.info("bank: %d variants x %d clips -> %s", k_total, n, out)
    return {"skipped": False, "bank_size": k_total, "n": n}


# ---------------------------------------------------------------- reading
def open_cache(cfg: Any, split: str) -> tuple[np.memmap, np.ndarray, pd.DataFrame]:
    """``(mel memmap (n,128,251), hand ndarray (n,70) unscaled, index DataFrame)`` for ``split``."""
    for p in (mel_path(cfg, split), hand_path(cfg, split), index_path(cfg, split)):
        if not p.is_file():
            raise FileNotFoundError(f"cache file missing: {p} (run `python -m resprisk build-features`)")
    mel_mm = np.load(mel_path(cfg, split), mmap_mode="r")
    hand = np.load(hand_path(cfg, split))
    index = pd.read_csv(index_path(cfg, split), dtype={"filepath": str, "label": str, "patient_id": str,
                                                       "recording_id": str})
    index["patient_id"] = index["patient_id"].fillna("")
    if not (len(mel_mm) == len(hand) == len(index)):
        raise ValueError(f"cache {split} inconsistent: mel {len(mel_mm)}, hand {len(hand)}, index {len(index)}")
    return mel_mm, hand, index


def open_bank(cfg: Any, k: int) -> tuple[np.memmap, np.ndarray]:
    mp, hp = bank_dir(cfg) / f"mel_train_v{k}.npy", bank_dir(cfg) / f"hand_train_v{k}.npy"
    if not (mp.is_file() and hp.is_file()):
        raise FileNotFoundError(f"bank variant {k} missing under {bank_dir(cfg)} (run `build-features --aug`)")
    return np.load(mp, mmap_mode="r"), np.load(hp)
