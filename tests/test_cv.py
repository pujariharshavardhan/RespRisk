"""WP6: patient-grouped CV (AC-5.4, F15): no patient in two folds, inner split grouped, table rows."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from resprisk.eval import cv as CV
from tests.conftest import make_fixture_cfg
from tests.wp6_support import prepare_env


@pytest.fixture(scope="module")
def env(fixture_base):
    cfg = make_fixture_cfg(fixture_base)
    prepare_env(cfg, neural=(), external=False, classical=False)
    return cfg


def test_pooled_and_folds_grouped(env):
    pooled = CV.pooled_arrays(env)
    n = len(pooled["index"])
    assert pooled["mel"].shape == (n, 128, 251) and pooled["hand"].shape == (n, 70)
    assert set(pooled["index"]["split"]) == {"train", "val", "test"} and pooled["index"]["row"].tolist() == list(range(n))
    folds = CV.fold_assignments(env, pooled["index"])
    assert folds.shape == (n,) and folds.min() == 0 and len(np.unique(folds)) == env.split.cv_folds
    per_patient = pd.DataFrame({"pid": pooled["index"]["patient_id"], "fold": folds}).groupby("pid")["fold"].nunique()
    assert (per_patient == 1).all()                                   # no patient in two folds
    # file-based folds match data/splits/cv_folds.csv
    table = pd.read_csv(env.resolve(env.paths.cv_file))
    mapping = dict(zip(table["filepath"], table["fold"]))
    assert all(mapping[f] == k for f, k in zip(pooled["index"]["filepath"], folds))


def test_fallback_folds_when_file_missing(env, caplog):
    pooled = CV.pooled_arrays(env)
    cfg = env.model_copy(deep=True)
    cfg._root = env.root
    cfg.paths.cv_file = str(env.resolve(env.paths.cv_file).with_name("nope.csv"))
    with caplog.at_level("WARNING"):
        folds = CV.fold_assignments(cfg, pooled["index"])
    assert any("missing" in r.message for r in caplog.records)
    groups = pooled["index"]["patient_id"].to_numpy()
    assert pd.DataFrame({"g": groups, "f": folds}).groupby("g")["f"].nunique().max() == 1
    assert len(np.unique(folds)) == env.split.cv_folds


def test_inner_split_grouped():
    rng = np.random.default_rng(0)
    groups = np.repeat([f"P{i}" for i in range(40)], 3)
    labels = np.repeat(rng.integers(0, 5, size=40), 3)
    tr, va = CV.inner_split(labels, groups, 0.15, seed=42)
    assert len(tr) + len(va) == len(groups) and not set(tr) & set(va)
    assert not set(groups[tr]) & set(groups[va])                      # grouped
    assert 0.08 <= len(va) / len(groups) <= 0.25                       # ~15 %
    tr2, va2 = CV.inner_split(labels, groups, 0.15, seed=42)
    assert np.array_equal(tr, tr2) and np.array_equal(va, va2)        # deterministic


def test_summarise_rows():
    rows = [{"exp": "F", "fold": k, "head": h, "accuracy": a, "macro_f1": a - 0.1, "macro_auc": 0.9, "qwk": np.nan,
             "high_recall": np.nan, "n_train": 10, "n_val": 2, "n_test": 3, "epochs_run": 2, "best_epoch": 1,
             "seconds": 1.0} for k, a in ((0, 0.8), (1, 0.6)) for h in ("disease",)]
    df = CV.summarise(pd.DataFrame(rows, columns=CV.COLUMNS))
    assert list(df.columns) == CV.COLUMNS and df["fold"].astype(str).tolist() == ["0", "1", "mean", "sd"]
    mean, sd = df.iloc[2], df.iloc[3]
    assert mean["accuracy"] == pytest.approx(0.7) and sd["accuracy"] == pytest.approx(np.std([0.8, 0.6], ddof=1))
    assert mean["seconds"] == pytest.approx(2.0)


def test_planned_epochs(env):
    assert CV.planned_cv_epochs(env) == env.quick.epochs
    cfg = env.model_copy(deep=True)
    cfg.quick_mode = False
    assert CV.planned_cv_epochs(cfg) == min(cfg.cpu.cv_max_epochs, cfg.train.epochs)


def test_run_small_experiment_writes_table(env):
    """One fold of the handcrafted-only A2 (tiny model) exercises the whole fold trainer in seconds."""
    cfg = env.model_copy(deep=True)
    cfg._root = env.root
    cfg.quick.epochs = 1
    df = CV.run(cfg, "A2", folds_to_run=[0])
    assert list(df.columns) == CV.COLUMNS
    sub = df[df["exp"] == "A2"]
    assert sub["fold"].astype(str).tolist() == ["0", "mean", "sd"] and (sub["head"] == "disease").all()
    row = sub.iloc[0]
    assert row["epochs_run"] == 1 and 0 <= row["accuracy"] <= 1 and row["n_train"] + row["n_val"] + row["n_test"] == 60
    saved = pd.read_csv(env.resolve(env.paths.results) / "table_cv.csv")
    assert (saved["exp"] == "A2").sum() == 3
    # a second experiment's rows are appended, the first kept
    df2 = CV.run(cfg, "A2", folds_to_run=[1])
    assert (df2["exp"] == "A2").sum() == 3 and str(df2.iloc[0]["fold"]) == "1"


@pytest.mark.slow
def test_cv_f_quick(env):
    """`cv --exp F --quick`: cfg.quick.cv_folds folds, both heads, mean / sd rows."""
    cfg = env.model_copy(deep=True)
    cfg._root = env.root
    df = CV.run(cfg, "F")
    sub = df[df["exp"] == "F"]
    numeric = sub[~sub["fold"].astype(str).isin(["mean", "sd"])]
    assert numeric["fold"].astype(int).nunique() == cfg.quick.cv_folds
    assert set(sub["head"]) == {"disease", "risk"}
    assert sub[sub["head"] == "risk"]["qwk"].notna().sum() >= cfg.quick.cv_folds
