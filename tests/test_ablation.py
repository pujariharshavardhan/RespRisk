"""WP6: clinical-overlap ablation (AC-5.7, F9): rows, columns, 0 % share has the highest B2 accuracy on fixtures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from resprisk.data.labels import NUM_CLIN
from resprisk.eval import ablation as A
from tests.conftest import make_fixture_cfg
from tests.wp6_support import prepare_env


@pytest.fixture(scope="module")
def env(fixture_base):
    cfg = make_fixture_cfg(fixture_base)
    prepare_env(cfg, neural=("F",), external=False)
    return cfg


def test_share_data_in_memory_and_b2_scores(env):
    from resprisk.features import cache as cache_mod

    indexes = {s: cache_mod.open_cache(env, s)[2] for s in A.SPLITS}
    y_d = {s: indexes[s]["label_index"].to_numpy(dtype=np.int32) for s in A.SPLITS}
    before = env.resolve(env.paths.clinical).read_bytes()
    accs = {}
    for share in (0.0, 0.25, 0.5):
        data = A.share_data(env, share, indexes)
        for s in A.SPLITS:
            assert data[s]["clin"].shape == (len(indexes[s]), NUM_CLIN) and data[s]["risk"].shape == (len(indexes[s]),)
        assert 0.0 <= data["leakage_val_accuracy"] <= 1.0
        accs[share] = A.b2_scores(env, data, y_d)["b2_disease_accuracy"]
    assert env.resolve(env.paths.clinical).read_bytes() == before                 # nothing written to disk
    assert accs[0.0] >= max(accs[0.25], accs[0.5])                                # no overlap -> easiest for B2


def test_run_rows_and_note(env, monkeypatch):
    calls = []

    def fake_frozen(cfg, emb, data, y_disease, epochs):
        calls.append(epochs)
        assert set(emb) == set(A.SPLITS) and emb["train"].shape[1] == 384
        return {"f_disease_accuracy": 0.5, "f_disease_macro_f1": 0.4, "f_risk_macro_f1": 0.3,
                "f_risk_high_recall": 0.2, "epochs_run": epochs, "seconds": 0.0}

    monkeypatch.setattr(A, "frozen_scores", fake_frozen)
    df = A.run(env, force=True)
    assert list(df.columns) == A.COLUMNS
    assert df["background_share"].tolist() == [0.0, 0.25, 0.5]
    assert calls == [env.quick.epochs] * 3
    notes = dict(zip(df["background_share"], df["note"]))
    assert "frozen-branch variant" in notes[0.25] and "not the headline" in notes[0.25]
    assert "frozen-branch variant" not in notes[0.0]
    assert df.iloc[0]["b2_disease_accuracy"] >= df["b2_disease_accuracy"].max() - 1e-12
    res = env.resolve(env.paths.results)
    saved = pd.read_csv(res / "table_ablation_overlap.csv")
    assert saved.columns[:4].tolist() == ["background_share", "b2_disease_accuracy", "f_disease_accuracy", "f_risk_macro_f1"]
    for s in A.SPLITS:
        assert (res / "ablation" / f"emb_{s}.npy").is_file()                       # embeddings cached once
    # without --force the table is reused
    calls.clear()
    A.run(env, force=False)
    assert calls == []


def test_frozen_head_trains_on_fixture(env):
    """The real frozen-head path for one share (tiny model, one epoch)."""
    from resprisk.features import cache as cache_mod

    cfg = env.model_copy(deep=True)
    cfg._root = env.root
    cfg.quick.epochs = 1
    indexes = {s: cache_mod.open_cache(cfg, s)[2] for s in A.SPLITS}
    y_d = {s: indexes[s]["label_index"].to_numpy(dtype=np.int32) for s in A.SPLITS}
    emb = A.embeddings(cfg, "F", cfg.resolve(cfg.paths.results) / "ablation")
    out = A.frozen_scores(cfg, emb, A.share_data(cfg, 0.25, indexes), y_d, epochs=1)
    assert out["epochs_run"] == 1 and 0 <= out["f_disease_accuracy"] <= 1 and 0 <= out["f_risk_macro_f1"] <= 1
