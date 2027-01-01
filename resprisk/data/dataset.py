"""``tf.data`` pipeline over the feature caches (spec AC-2.6, contract 2.2). Owner: WP3.

::

    from resprisk.data.dataset import make_dataset
    ds = make_dataset(cfg, "train", cfg.exp, augment=True, shuffle=True, seed=cfg.seed,
                      clinical=clin, risk=risk)          # clin (n,13) float32, risk (n,) int - aligned to index_train.csv
    ds.set_epoch(0)                                      # WP5 calls this from a callback at every epoch begin
    for inputs, targets in ds: ...                       # inputs/targets are dicts (see below)

``make_dataset(cfg, split, exp_cfg, augment, shuffle, seed, clinical=None, risk=None, max_per_class=None)``
returns a batched, prefetched ``tf.data.Dataset`` of ``(inputs: dict, targets: dict)``:

* ``inputs`` holds **only** the keys the experiment's branches need (missing inputs are omitted by
  name, never zero-filled): ``"mel"`` ``(128, 251, 1)`` float32 for branch A, ``"hand"`` ``(70,)``
  float32 **scaled** with ``<models>/hand_scaler.json`` for branch B (the scaler is fitted from the
  train cache and saved when the file is missing), ``"clin"`` ``(13,)`` float32 for branch C
  (``clinical`` must then be given, aligned to the rows of ``index_<split>.csv`` - WP4's
  ``align_clinical(cfg, index_df)``; it is passed through unchanged, i.e. already scaled).
* ``targets`` holds ``"disease"`` int32 (from ``index_<split>.csv::label_index``) when ``disease`` is in
  ``exp_cfg.heads`` and ``"risk"`` int32 (from ``risk``) when ``risk`` is.
* ``exp_cfg``: a ``resprisk.config.Exp`` node (``cfg.exp``), a dict with ``branches`` / ``heads`` or
  ``None`` (then ``cfg.exp``). Batch size ``cfg.train.batch_size``, ``prefetch(AUTOTUNE)``.
* ``max_per_class``: keep at most that many rows per disease label (first rows in index order).
* ``shuffle``: per-epoch reshuffle seeded with ``seed`` (``cfg.seed`` when None).

Augmentation (``augment=True``, honoured for ``split == "train"`` only; val/test/external are never
augmented): for every row the pipeline picks the clean cache with probability
``cfg.augment.p_clean`` or bank variant ``k`` (``build-features --aug``) using
``tf.random.stateless_uniform`` keyed on ``(seed, epoch, row)``, then applies SpecAugment
(``resprisk.features.augment.specaugment``) to the Mel tensor with a seed keyed on the same triple.
The choice is therefore a pure function of ``(seed, epoch, row)``: the same epoch always sees the
same variants and masks, and different epochs see different ones.

The epoch is a ``tf.Variable`` attached to the returned dataset, **the API WP5 uses**::

    ds.set_epoch(epoch: int) -> None     # assign before iterating the epoch (keras Callback.on_epoch_begin)
    ds.get_epoch() -> int
    ds.epoch                             # the tf.Variable itself (int64)

Both methods exist on every dataset returned here (a no-op in effect when ``augment=False`` so WP5 can
call them unconditionally). Other attributes: ``ds.index`` (the selected index rows, DataFrame),
``ds.rows`` (their ``row`` ids), ``ds.n_rows``, ``ds.steps_per_epoch``, ``ds.input_keys``,
``ds.target_keys``, ``ds.bank_size`` (0 when not augmenting), ``ds.hand_scaler``.
Call ``set_epoch`` before the epoch's iterator is created (``on_epoch_begin``); elements already sitting
in the prefetch buffer of a persistent iterator keep the previous epoch's value.

Memmaps are read through one ``tf.py_function`` per element (sequential map -> deterministic order).
``load_hand_scaler(cfg)`` returns the scaler used (fitting and saving it when needed).
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from resprisk.data.labels import NUM_CLIN
from resprisk.features import cache as cache_mod
from resprisk.features.augment import specaugment, specaugment_enabled
from resprisk.features.handcrafted import fit_scaler, load_scaler, save_scaler, scale, scaler_path

log = logging.getLogger(__name__)

INPUT_BY_BRANCH = (("mel", "A"), ("hand", "B"), ("clin", "C"))
TARGET_KEYS = ("disease", "risk")


def load_hand_scaler(cfg: Any) -> dict:
    """``<models>/hand_scaler.json``; fitted from the **train** cache and saved when missing."""
    path = scaler_path(cfg)
    if path.is_file():
        return load_scaler(path)
    _, hand_train, _ = cache_mod.open_cache(cfg, "train")
    scaler = fit_scaler(hand_train)
    save_scaler(scaler, path)
    log.info("fitted hand scaler on %d train rows -> %s", len(hand_train), path)
    return scaler


def exp_parts(exp_cfg: Any, cfg: Any = None) -> tuple[list[str], list[str]]:
    """(branches, heads) from an Exp node, a dict or None (-> cfg.exp)."""
    if exp_cfg is None:
        exp_cfg = getattr(cfg, "exp", None)
    if exp_cfg is None:
        raise ValueError("no experiment config: pass exp_cfg or load cfg with exp=<id>")
    if isinstance(exp_cfg, dict):
        branches, heads = exp_cfg.get("branches", []), exp_cfg.get("heads", [])
    else:
        branches, heads = exp_cfg.branches, exp_cfg.heads
    return [str(b) for b in branches], [str(h) for h in heads]


def select_rows(index: pd.DataFrame, max_per_class: Optional[int]) -> np.ndarray:
    rows = index["row"].to_numpy(dtype=np.int64)
    if max_per_class is None:
        return rows
    keep = index.groupby("label_index", sort=False, group_keys=False).head(int(max_per_class))
    return keep["row"].to_numpy(dtype=np.int64)


def make_dataset(cfg: Any, split: str, exp_cfg: Any = None, augment: bool = False, shuffle: bool = False,
                 seed: Optional[int] = None, clinical: Optional[np.ndarray] = None,
                 risk: Optional[np.ndarray] = None, max_per_class: Optional[int] = None):
    import tensorflow as tf

    seed = int(cfg.seed if seed is None else seed)
    branches, heads = exp_parts(exp_cfg, cfg)
    input_keys = [key for key, branch in INPUT_BY_BRANCH if branch in branches]
    target_keys = [key for key in TARGET_KEYS if key in heads]
    if not input_keys:
        raise ValueError(f"experiment has no branches: {branches}")
    if not target_keys:
        raise ValueError(f"experiment has no heads: {heads}")

    mel_mm, hand, index = cache_mod.open_cache(cfg, split)
    n_cache = len(index)
    rows = select_rows(index, max_per_class)
    n_mels, n_frames = int(cfg.mel.n_mels), int(cfg.mel.n_frames)
    dim = int(cfg.handcrafted.dim)

    labels_np = index["label_index"].to_numpy(dtype=np.int32)
    if "clin" in input_keys:
        if clinical is None:
            raise ValueError("branch C needs `clinical` (n,13) aligned to the cache index rows")
        clinical = np.asarray(clinical, dtype=np.float32)
        if clinical.shape != (n_cache, NUM_CLIN):
            raise ValueError(f"clinical shape {clinical.shape} != ({n_cache}, {NUM_CLIN})")
    if "risk" in target_keys:
        if risk is None:
            raise ValueError("head `risk` needs `risk` (n,) aligned to the cache index rows")
        risk = np.asarray(risk, dtype=np.int32).reshape(-1)
        if risk.shape != (n_cache,):
            raise ValueError(f"risk shape {risk.shape} != ({n_cache},)")

    scaler = load_hand_scaler(cfg) if "hand" in input_keys else None
    hand_clean = scale(hand, scaler) if scaler is not None else np.zeros((n_cache, dim), np.float32)

    aug_on = bool(augment) and split == "train"
    bank_mels: list = []
    bank_hands = np.zeros((0, n_cache, dim), np.float32)
    k_total = 0
    if aug_on:
        k_total = cache_mod.bank_size(cfg)
        opened = [cache_mod.open_bank(cfg, k) for k in range(k_total)]
        bank_mels = [m for m, _ in opened]
        bank_hands = np.stack([scale(h, scaler) if scaler is not None else np.zeros_like(h) for _, h in opened])
        for k, m in enumerate(bank_mels):
            if len(m) != n_cache:
                raise ValueError(f"bank variant {k} has {len(m)} rows, cache has {n_cache}; rebuild with --aug --force")
    p_clean = float(cfg.augment.p_clean)
    spec_on = aug_on and specaugment_enabled(cfg)

    epoch = tf.Variable(0, dtype=tf.int64, trainable=False, name="dataset_epoch")
    seed_t = tf.constant(seed, tf.int64)
    labels_t = tf.constant(labels_np, tf.int32)
    clin_t = tf.constant(clinical, tf.float32) if clinical is not None else None
    risk_t = tf.constant(risk, tf.int32) if risk is not None else None

    def _fetch_np(row, variant):
        r, v = int(row), int(variant)
        if v < 0:
            m, h = mel_mm[r], hand_clean[r]
        else:
            m, h = bank_mels[v][r], bank_hands[v, r]
        return np.asarray(m, dtype=np.float32)[..., None], np.asarray(h, dtype=np.float32)

    def _choose(row):
        row = tf.cast(row, tf.int64)
        e = tf.cast(epoch.read_value(), tf.int64)
        if not aug_on or k_total == 0:
            return row, tf.constant(-1, tf.int64), e
        u = tf.random.stateless_uniform([], seed=tf.stack([seed_t * 1000003 + e, row]), minval=0.0, maxval=1.0)
        span = max(1.0 - p_clean, 1e-6)
        k = tf.cast(tf.floor((u - p_clean) / span * float(k_total)), tf.int64)
        k = tf.clip_by_value(k, 0, k_total - 1)
        variant = tf.where(u < p_clean, tf.constant(-1, tf.int64), k)
        return row, variant, e

    def _build(row, variant, e):
        m, h = tf.py_function(_fetch_np, [row, variant], [tf.float32, tf.float32])
        m.set_shape((n_mels, n_frames, 1))
        h.set_shape((dim,))
        if spec_on:
            m = specaugment(m, cfg, seed=tf.stack([seed_t * 7919 + e, row]))
        inputs = {}
        if "mel" in input_keys:
            inputs["mel"] = m
        if "hand" in input_keys:
            inputs["hand"] = h
        if "clin" in input_keys:
            inputs["clin"] = tf.gather(clin_t, row)
        targets = {}
        if "disease" in target_keys:
            targets["disease"] = tf.gather(labels_t, row)
        if "risk" in target_keys:
            targets["risk"] = tf.gather(risk_t, row)
        return inputs, targets

    ds = tf.data.Dataset.from_tensor_slices(tf.constant(rows, tf.int64))
    if shuffle:
        ds = ds.shuffle(max(len(rows), 1), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(_choose)
    ds = ds.map(_build)
    batch = int(cfg.train.batch_size)
    ds = ds.batch(batch).prefetch(tf.data.AUTOTUNE)

    # ---- attach the epoch API and bookkeeping (contract 2.2; WP5 calls ds.set_epoch(e)) ----
    ds.epoch = epoch
    ds.set_epoch = lambda e: epoch.assign(int(e))
    ds.get_epoch = lambda: int(epoch.numpy())
    ds.index = index.set_index("row", drop=False).loc[rows].reset_index(drop=True)
    ds.rows = rows
    ds.n_rows = int(len(rows))
    ds.steps_per_epoch = int(np.ceil(len(rows) / batch)) if len(rows) else 0
    ds.input_keys = list(input_keys)
    ds.target_keys = list(target_keys)
    ds.bank_size = int(k_total)
    ds.hand_scaler = scaler
    ds.augment = aug_on
    return ds
