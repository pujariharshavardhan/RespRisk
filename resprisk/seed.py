"""Determinism helpers (spec AC-0.4). Owner: WP1.

Every entry point calls ``seed_everything(cfg)`` (or ``seed_everything(cfg.seed, threads=cfg.cpu.threads)``)
before doing anything else.
"""
from __future__ import annotations

import logging
import os
import random
from typing import Any, Optional

import numpy as np

log = logging.getLogger(__name__)


def seed_everything(seed: Any = 42, threads: Optional[int] = None) -> int:
    """Seed Python, NumPy and TensorFlow, enable TF op determinism and set TF thread pools.

    ``seed`` may be an int or a ``resprisk.config.Config`` (then ``cfg.seed`` and ``cfg.cpu.threads``
    are used unless ``threads`` is given). Returns the integer seed. Thread settings can only be
    applied before TensorFlow initialises its runtime; a later call logs and keeps the current pools.
    """
    if hasattr(seed, "seed") and hasattr(seed, "cpu"):
        cfg = seed
        seed = cfg.seed
        if threads is None:
            threads = cfg.cpu.threads
    seed = int(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    random.seed(seed)
    np.random.seed(seed)

    try:
        import tensorflow as tf
    except ImportError:  # pragma: no cover - TF is a hard dependency, but stay usable without it
        log.warning("tensorflow not importable; only Python/NumPy seeded")
        return seed

    tf.random.set_seed(seed)
    try:
        tf.keras.utils.set_random_seed(seed)
    except Exception:  # pragma: no cover - keras utils missing in exotic builds
        pass
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception as exc:  # pragma: no cover
        log.warning("enable_op_determinism failed: %s", exc)

    if threads:
        threads = int(threads)
        try:
            if tf.config.threading.get_intra_op_parallelism_threads() != threads:
                tf.config.threading.set_intra_op_parallelism_threads(threads)
            if tf.config.threading.get_inter_op_parallelism_threads() != threads:
                tf.config.threading.set_inter_op_parallelism_threads(threads)
        except RuntimeError as exc:
            log.info("TF thread pools already initialised, keeping them (%s)", exc)
    return seed
