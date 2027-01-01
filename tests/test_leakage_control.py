"""Clip-level split control (resprisk.eval.leakage_control): split shape, shared groups, one-epoch run."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from resprisk.eval import leakage_control as LC
from tests.conftest import make_fixture_cfg
from tests.wp6_support import prepare_env


@pytest.fixture(scope="module")
def env(fixture_base):
    cfg = make_fixture_cfg(fixture_base)
    prepare_env(cfg, neural=(), external=False, classical=False)
    return cfg


def test_clip_split_stratified_and_deterministic(env):
    rng = np.random.default_rng(0)
    labels = rng.choice(["a", "b", "c"], size=200, p=[0.5, 0.3, 0.2])
    a = LC.clip_split(labels, env, seed=42)
    b = LC.clip_split(labels, env, seed=42)
    assert np.array_equal(a, b) and set(a) == {"train", "val", "test"}
    assert abs((a == "test").mean() - 0.15) < 0.02 and abs((a == "val").mean() - 0.15) < 0.02
    for c in "abc":
        share = (labels[a == "test"] == c).mean()
        assert abs(share - (labels == c).mean()) < 0.05
    groups = np.repeat([f"P{i}" for i in range(50)], 4)
    assert LC.shared_groups(groups, a) > 0                      # clip-level split leaks groups


def test_run_one_epoch_writes_files(env, tmp_path):
    cfg = env.model_copy(deep=True)
    cfg._root = env.root
    res = LC.run(cfg, exp="A2", epochs=1, out=tmp_path)        # tiny handcrafted-only model: seconds
    table = pd.read_csv(tmp_path / LC.TABLE_FILE)
    assert list(table.columns) == LC.COLUMNS and table["split"].tolist() == ["grouped", "clip_level"]
    clip = table.iloc[1]
    assert clip["epochs"] == 1 and 0 <= clip["accuracy"] <= 1 and clip["n_train"] + clip["n_val"] + clip["n_test"] == 60
    grouped = table.iloc[0]
    assert grouped["groups_shared_train_test"] == 0              # parent tables may or may not exist in the shared tree
    assert np.isnan(grouped["accuracy"]) or 0 <= grouped["accuracy"] <= 1
    split = pd.read_csv(tmp_path / LC.SPLIT_FILE)
    assert list(split.columns) == ["filepath", "label", "patient_id", "split"] and len(split) == 60
    assert (tmp_path / "README.md").read_text(encoding="utf-8").startswith("# Clip-level split control")
    assert res["augment"] is False and res["n_groups_shared"] == clip["groups_shared_train_test"]
