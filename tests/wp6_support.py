"""Helpers shared by the WP6 tests (evaluation, predict, CV, calibration, external, ablation, run_all). Owner: WP6.

``prepare_env(cfg)`` makes the fixture tmp tree evaluable without any TF training: split + clinical tables
(WP2 / WP4), the feature caches incl. the ICBHI external cache (WP3), the hand scaler, B1 / B2 (WP4, a
second), and **untrained** saved models for the neural experiments listed (``registry.build`` -> ``.keras`` +
a minimal ``run.json``) so ``evaluate`` / ``calibrate`` / ``external`` / ``predict_one`` run in seconds.
Numbers from these models are random; the tests check shapes, files, columns and invariants only.
``write_preds(cfg, exp, y, p, ...)`` writes a contract-2.5 preds file from arrays.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from resprisk.data.labels import NUM_DISEASE, NUM_RISK
from tests.wp3_support import ensure_cache, fixture_icbhi_frame

UNTRAINED = ("B3", "F")


def ensure_tables(cfg) -> None:
    """Split (build_split) and clinical / combined tables (build_combined) on the fixture set, once."""
    from resprisk.clinical.table import build_combined
    from resprisk.data.split import build_split

    if not cfg.resolve(cfg.paths.split_file).is_file():
        build_split(cfg, force=True)
    if not (cfg.resolve(cfg.paths.combined).is_file() and cfg.resolve(cfg.paths.clinical).is_file()):
        build_combined(cfg, force=True)


def ensure_external_cache(cfg) -> int:
    from resprisk.features import cache as cache_mod

    if cache_mod.index_path(cfg, "external").is_file():
        return len(pd.read_csv(cache_mod.index_path(cfg, "external")))
    return cache_mod.build_external_cache(cfg, fixture_icbhi_frame(cfg))


def save_untrained(cfg, exp: str) -> Path:
    """``<models>/<exp>.keras`` from ``registry.build`` (random weights) + a minimal ``run.json``; idempotent."""
    from resprisk.models import registry
    from resprisk.train import run as train_run

    cfg_e = train_run.with_exp(cfg, exp)
    path = train_run.model_path(cfg_e, exp)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        registry.build(cfg_e).save(path)
    rd = train_run.run_dir(cfg_e, exp)
    rd.mkdir(parents=True, exist_ok=True)
    rj = rd / "run.json"
    if not rj.is_file():
        spec = registry.exp_spec(cfg_e)
        rj.write_text(json.dumps({"exp": exp, "kind": "neural", "untrained_fixture_model": True, "heads": spec["heads"],
                                  "epochs_run": 0, "best_epoch": 0, "seconds": 0.0,
                                  "caps": train_run.caps_used(cfg_e, 0, None)}), encoding="utf-8")
    return path


def ensure_classical(cfg) -> None:
    from resprisk.train import classical

    if not classical.model_path(cfg, "b1_xgb").is_file():
        classical.train_b1(cfg)
    if not classical.model_path(cfg, "b2_risk").is_file():
        classical.train_b2(cfg)


def prepare_env(cfg, neural=UNTRAINED, external: bool = True, classical: bool = True) -> dict:
    from resprisk.data.dataset import load_hand_scaler

    ensure_tables(cfg)
    ensure_cache(cfg, aug=False)
    load_hand_scaler(cfg)
    n_ext = ensure_external_cache(cfg) if external else 0
    if classical:
        ensure_classical(cfg)
    models = {e: save_untrained(cfg, e) for e in neural}
    return {"models": models, "n_external": n_ext}


def write_preds(cfg, exp: str, y_disease, p_disease=None, y_risk=None, p_risk=None, split: str = "test",
                filepaths=None, patient_ids=None) -> Path:
    from resprisk.eval import predict as pred_mod

    n = len(y_disease)
    index = pd.DataFrame({"filepath": filepaths if filepaths is not None else [f"clip_{i}.wav" for i in range(n)],
                          "patient_id": patient_ids if patient_ids is not None else [f"P{i}" for i in range(n)]})
    return pred_mod.save_preds(cfg, exp, split, index, y_disease, p_disease, y_risk, p_risk)


def random_probs(rng: np.random.Generator, y: np.ndarray, k: int, sharpness: float = 2.0) -> np.ndarray:
    """Random probabilities that favour the true class (so metrics are not degenerate)."""
    z = rng.standard_normal((len(y), k))
    z[np.arange(len(y)), y] += sharpness
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def dummy_test_set(rng: np.random.Generator, n: int = 40) -> dict:
    y_d = rng.integers(0, NUM_DISEASE, size=n)
    y_r = rng.integers(0, NUM_RISK, size=n)
    return {"y_disease": y_d, "p_disease": random_probs(rng, y_d, NUM_DISEASE), "y_risk": y_r,
            "p_risk": random_probs(rng, y_r, NUM_RISK)}
