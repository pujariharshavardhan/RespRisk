"""WP5: training loop, callbacks, curves, reproduction guard, embeddings (AC-4.7 to AC-4.9, AC-5.7/F9).

Clinical inputs / risk labels come from a random ``(n, 13)`` float32 array and random tiers aligned to
the cache index (``clinical_override`` / ``risk_override``); when WP4's ``build_combined`` exists the
``fixture_combined`` fixture is used instead through ``align_clinical`` (fallback kept).
"""
from __future__ import annotations

import importlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tensorflow import keras

from resprisk import config
from resprisk.data import labels
from resprisk.features import cache as cache_mod
from resprisk.models import registry
from resprisk.train import common
from resprisk.train import run as train_run
from resprisk.train.callbacks import MONITOR, EpochSetter, MacroF1Monitor, standard_callbacks
from tests.conftest import REPO_ROOT, fixture_overrides
from tests.wp3_support import ensure_cache


def _cfg(base, exp, quick=True):
    return config.load(REPO_ROOT / "config.yaml", exp=exp, quick=quick, overrides=fixture_overrides(base))


@pytest.fixture(scope="module")
def built(fixture_base):
    cfg = _cfg(fixture_base, "F")
    ensure_cache(cfg, aug=True)
    return cfg


def random_overrides(cfg, seed=0):
    """Random clinical (n,13) and risk (n,) arrays aligned to every split's cache index (no WP4 import)."""
    rng = np.random.default_rng(seed)
    clin, risk = {}, {}
    for split in ("train", "val", "test"):
        _, _, index = cache_mod.open_cache(cfg, split)
        clin[split] = rng.standard_normal((len(index), labels.NUM_CLIN)).astype(np.float32)
        risk[split] = rng.integers(0, labels.NUM_RISK, size=len(index)).astype(np.int32)
    return clin, risk


def clinical_kwargs(cfg, request):
    """``fixture_combined`` (WP4) when available -> let ``train`` call ``align_clinical``; else random overrides."""
    try:
        request.getfixturevalue("fixture_combined")
        table = importlib.import_module("resprisk.clinical.table")
        if hasattr(table, "align_clinical") and Path(cfg.resolve(cfg.paths.combined)).is_file():
            ensure_cache(cfg, aug=True)          # build_combined may have rewritten the split table
            return {}
    except (pytest.skip.Exception, ImportError, AttributeError):
        pass
    clin, risk = random_overrides(cfg)
    return {"clinical_override": clin, "risk_override": risk}


# ---------------------------------------------------------------- common.py
def test_class_weights_balanced():
    w = common.class_weights([0, 0, 0, 1, 2, 2], 5)
    assert w.shape == (5,) and w.dtype == np.float32
    np.testing.assert_allclose(w[:3], [6 / 9, 6 / 3, 6 / 6], atol=1e-6)      # n / (k * count)
    np.testing.assert_allclose(w[3:], 1.0)                                    # absent classes -> 1
    index = pd.DataFrame({"label_index": [0, 0, 1, 3]})
    hw = common.head_class_weights(_cfg_plain(), index, np.array([0, 1, 1, 2]), ["disease", "risk"])
    assert set(hw) == {"disease", "risk"} and hw["risk"].shape == (3,)
    cfg = _cfg_plain()
    cfg.train.class_weights = False
    np.testing.assert_allclose(common.head_class_weights(cfg, index, None, ["disease"])["disease"], 1.0)


def _cfg_plain(exp="F"):
    return config.load(REPO_ROOT / "config.yaml", exp=exp, quick=True)


def test_prepare_one_hot_and_sample_weights():
    import tensorflow as tf

    x = {"hand": np.zeros((4, 70), np.float32)}
    y = {"disease": np.array([0, 1, 1, 4], np.int32), "risk": np.array([2, 2, 0, 1], np.int32)}
    ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(4)
    ds.set_epoch = lambda e: None
    ds.steps_per_epoch = 1
    weights = {"disease": np.arange(1, 6, dtype=np.float32), "risk": np.array([1, 2, 3], np.float32)}
    out = common.prepare(ds, ["disease", "risk"], weights)
    assert out.steps_per_epoch == 1 and callable(out.set_epoch)
    xb, yb, sw = next(iter(out))
    assert tuple(yb["disease"].shape) == (4, 5) and tuple(yb["risk"].shape) == (4, 3)
    np.testing.assert_array_equal(np.argmax(yb["disease"], axis=1), y["disease"])
    np.testing.assert_allclose(sw["disease"], [1, 2, 2, 5])
    np.testing.assert_allclose(sw["risk"], [3, 3, 1, 2])


def test_losses_and_loss_weights():
    cfg = _cfg_plain("F_l05")
    loss = common.make_loss(cfg)
    assert isinstance(loss, keras.losses.CategoricalCrossentropy) and loss.label_smoothing == pytest.approx(0.05)
    assert common.loss_weights(cfg, ["disease", "risk"]) == {"disease": 1.0, "risk": 0.5}
    assert common.loss_weights(cfg, ["disease", "risk"], 2.0) == {"disease": 1.0, "risk": 2.0}
    assert common.loss_weights(_cfg_plain("B3"), ["disease"]) == {"disease": 1.0}
    cfg.train.focal.enabled = True
    assert isinstance(common.make_loss(cfg), keras.losses.CategoricalFocalCrossentropy)
    assert common.monitor_value({"val_macro_f1_disease": 0.8, "val_macro_f1_risk": 0.4}, ["disease", "risk"]) == pytest.approx(0.6)
    assert common.monitor_value({"val_macro_f1_disease": 0.8}, ["disease"]) == pytest.approx(0.8)


def test_curves_frame_columns_and_png(tmp_path):
    hist = {"loss": [2.0, 1.5], "val_loss": [1.9, 1.6], "val_macro_f1_disease": [0.3, 0.5], "val_monitor": [0.3, 0.5],
            "lr": [3e-4, 3e-4]}
    df = common.curves_frame(hist, ["disease"])
    assert list(df.columns) == common.CURVE_COLUMNS
    assert df["loss_disease"].tolist() == [2.0, 1.5] and df["loss_risk"].isna().all()
    assert df["val_macro_f1_risk"].isna().all() and df["epoch"].tolist() == [1, 2]
    hist2 = {**hist, "disease_loss": [1.2, 1.0], "risk_loss": [0.8, 0.5], "val_macro_f1_risk": [0.2, 0.4]}
    df2 = common.curves_frame(hist2, ["disease", "risk"])
    assert df2["loss_disease"].tolist() == [1.2, 1.0] and df2["loss_risk"].tolist() == [0.8, 0.5]
    csv_path, png_path = common.write_curves(df2, tmp_path / "run")
    assert pd.read_csv(csv_path).columns.tolist() == common.CURVE_COLUMNS
    assert png_path.is_file() and png_path.stat().st_size > 1000


# ---------------------------------------------------------------- callbacks
def _tiny_model(heads):
    inp = keras.Input(shape=(6,), name="hand")
    h = keras.layers.Dense(8, activation="relu")(inp)
    outs = {name: keras.layers.Dense(k, activation="softmax", name=name)(h)
            for name, k in (("disease", 5), ("risk", 3)) if name in heads}
    return keras.Model(inp, outs)


def _tiny_dataset(heads, n=20, seed=0):
    import tensorflow as tf

    rng = np.random.default_rng(seed)
    x = {"hand": rng.standard_normal((n, 6)).astype(np.float32)}
    y = {h: rng.integers(0, k, n).astype(np.int32) for h, k in (("disease", 5), ("risk", 3)) if h in heads}
    ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(8)
    return ds, x, y


@pytest.mark.parametrize("heads", [["disease"], ["disease", "risk"]])
def test_macro_f1_monitor_equals_sklearn(heads):
    from sklearn.metrics import f1_score

    model = _tiny_model(heads)
    ds, x, y = _tiny_dataset(heads)
    mon = MacroF1Monitor(ds, heads, model=model)
    logs = mon.compute()
    pred = model.predict(x, verbose=0)
    if not isinstance(pred, dict):
        pred = {heads[0]: pred}
    expected = []
    for h in heads:
        k = 5 if h == "disease" else 3
        f1 = f1_score(y[h], pred[h].argmax(axis=1), average="macro", labels=list(range(k)), zero_division=0)
        assert logs[f"val_macro_f1_{h}"] == pytest.approx(f1, abs=1e-6)
        expected.append(f1)
    assert logs[MONITOR] == pytest.approx(float(np.mean(expected)), abs=1e-6)
    # one-hot targets (as produced by common.prepare) give the same numbers
    ds_oh = common.prepare(ds, heads, None)
    assert MacroF1Monitor(ds_oh, heads, model=model).compute()[MONITOR] == pytest.approx(logs[MONITOR], abs=1e-6)


def test_callback_order_makes_monitor_visible_to_early_stopping(tmp_path):
    heads = ["disease", "risk"]
    model = _tiny_model(heads)
    model.compile(optimizer=keras.optimizers.Adam(1e-2), loss={h: "categorical_crossentropy" for h in heads})
    ds, _, _ = _tiny_dataset(heads)
    train_ds = common.prepare(ds, heads, None)
    calls = []
    train_ds.set_epoch = lambda e: calls.append(int(e))
    cfg = _cfg_plain()
    cbs = standard_callbacks(cfg, train_ds, heads, datasets=[train_ds], checkpoint_path=tmp_path / "m.keras")
    assert isinstance(cbs[0], EpochSetter) and isinstance(cbs[1], MacroF1Monitor)
    assert isinstance(cbs[2], keras.callbacks.EarlyStopping) and cbs[2].monitor == MONITOR and cbs[2].mode == "max"
    assert isinstance(cbs[3], keras.callbacks.ReduceLROnPlateau) and cbs[3].monitor == MONITOR
    assert isinstance(cbs[4], keras.callbacks.ModelCheckpoint) and cbs[4].monitor == MONITOR
    hist = model.fit(train_ds, epochs=3, callbacks=cbs, verbose=0)
    assert calls == [0, 1, 2]                                           # set_epoch before every epoch
    monitors = hist.history[MONITOR]
    assert len(monitors) == 3 and all(np.isfinite(monitors))
    assert cbs[2].best == pytest.approx(max(monitors))                 # EarlyStopping saw val_monitor
    assert (tmp_path / "m.keras").is_file()                             # checkpoint on val_monitor
    assert "lr" in hist.history and "val_macro_f1_risk" in hist.history


# ---------------------------------------------------------------- reproduction print-out and guard
def test_number_sources_and_reproduction_report():
    rep = train_run.reported_numbers("B3")
    assert rep["accuracy"]["value"] == pytest.approx(0.9121)
    assert rep["macro_f1"]["value"] == pytest.approx(0.8990)
    assert rep["macro_auc"]["value"] == pytest.approx(0.9866)
    assert all("reported by Saky et al." in rep[m]["source"] for m in ("accuracy", "macro_f1", "macro_auc"))
    text = train_run.NUMBER_SOURCES.read_text(encoding="utf-8")
    for key, val in (("paper.table5.A.accuracy", "0.9066"), ("paper.table5.B.macro_f1", "0.7389"),
                     ("paper.table5.C.macro_auc", "0.9590"), ("paper.table5.D.accuracy", "0.8736")):
        assert f"{key} {val} reported by Saky et al." in text
    result = {"val_metrics": {"disease_accuracy": 0.5, "disease_macro_f1": 0.4, "disease_macro_auc": 0.7},
              "test_metrics_preview": {"disease_accuracy": 0.6, "disease_macro_f1": 0.5, "disease_macro_auc": 0.8},
              "caps": {"quick": True}}
    out = train_run.reproduction_report(result)
    assert "0.9121" in out and "reported by Saky et al." in out and "quick mode" in out
    assert "-0.3121" in out                                               # gap on the test accuracy


def test_b3_guard_only_outside_quick_mode():
    cfg = _cfg_plain("B3")
    train_run.b3_guard(cfg, 0.1)                       # quick mode: never exits
    cfg.quick_mode = False
    train_run.b3_guard(cfg, 0.41)
    with pytest.raises(SystemExit, match="label order"):
        train_run.b3_guard(cfg, 0.39)


def test_planned_epochs_and_caps():
    cfg = _cfg_plain("B3")
    assert train_run.planned_epochs(cfg) == cfg.quick.epochs
    assert train_run.planned_epochs(cfg, 7) == 7
    cfg.quick_mode = False
    assert train_run.planned_epochs(cfg) == 80
    cfg.cpu.max_epochs = 5
    assert train_run.planned_epochs(cfg) == 5
    caps = train_run.caps_used(cfg, 5, 3)
    assert caps["threads"] == cfg.cpu.threads and caps["max_epochs"] == 5 and caps["steps_per_epoch_used"] == 3


def test_with_exp_keeps_paths(fixture_base):
    cfg = _cfg(fixture_base, "B3")
    other = train_run.with_exp(cfg, "F_l20")
    assert other.exp.id == "F_l20" and other.exp.lambda_risk == 2.0 and other.exp.heads == ["disease", "risk"]
    assert other.paths.cache == cfg.paths.cache and other.quick_mode and other.root == cfg.root
    assert cfg.exp.id == "B3"
    with pytest.raises(ValueError):
        train_run.with_exp(cfg, "ZZ")


def test_clinical_arrays_overrides_and_missing(built):
    cfg = built
    clin, risk = random_overrides(cfg)
    arrays = train_run.clinical_arrays(cfg, ("val",), True, True, clin, risk)
    assert arrays["val"][0].shape[1] == 13 and arrays["val"][1].ndim == 1
    assert train_run.clinical_arrays(cfg, ("val",), False, False)["val"] == (None, None)
    with pytest.raises(ValueError):
        train_run.clinical_arrays(cfg, ("val",), True, False, {"val": clin["val"][:1]}, None)


def test_b3_guard_trips_on_shuffled_labels(built, tmp_path):
    """Non-quick path on the tiny fixture table with shuffled labels: one epoch, guard must exit."""
    src = cache_mod.cache_dir(built)
    dst = tmp_path / "cache_shuffled"
    shutil.copytree(src, dst)
    rng = np.random.default_rng(3)
    for split in ("train", "val", "test"):
        p = dst / f"index_{split}.csv"
        df = pd.read_csv(p)
        perm = rng.permutation(len(df))
        df["label_index"] = df["label_index"].to_numpy()[perm]
        df["label"] = df["label"].to_numpy()[perm]
        df.to_csv(p, index=False)
    cfg = _cfg(tmp_path, "B3")
    cfg.paths.cache = dst.as_posix()
    cfg.quick_mode = False
    cfg.train.b3_min_val_macro_f1 = 0.40
    with pytest.raises(SystemExit, match="validation macro-F1"):
        train_run.train(cfg, epochs=1, augment=False, verbose=0)
    assert (train_run.run_dir(cfg, "B3") / "run.json").is_file()       # the run is recorded before the exit
    assert train_run.model_path(cfg, "B3").is_file()


# ---------------------------------------------------------------- embeddings (fast: untrained model)
def test_export_embeddings_shape_and_frozen_head(built):
    cfg = built
    model = registry.build(cfg)
    emb = train_run.export_embeddings(cfg, exp="F", split="val", model=model)
    _, _, index = cache_mod.open_cache(cfg, "val")
    assert emb.shape == (len(index), 384) and emb.dtype == np.float32 and np.all(np.isfinite(emb))
    sub = train_run.embedding_model(model)
    assert registry.input_names(sub) == ["mel", "hand"] and tuple(sub.output.shape[1:]) == (384,)
    fh = registry.build_frozen_head(cfg)
    fh.compile(optimizer="adam", loss={"disease": "categorical_crossentropy", "risk": "categorical_crossentropy"})
    rng = np.random.default_rng(0)
    y = {"disease": keras.utils.to_categorical(index["label_index"].to_numpy(), 5),
         "risk": keras.utils.to_categorical(rng.integers(0, 3, len(index)), 3)}
    hist = fh.fit({"emb": emb, "clin": rng.standard_normal((len(index), 13)).astype(np.float32)}, y,
                  batch_size=16, epochs=1, verbose=0)
    assert np.isfinite(hist.history["loss"][0])
    with pytest.raises(ValueError):
        train_run.embedding_model(registry.build(_cfg_plain("A1")))
    with pytest.raises(FileNotFoundError):
        train_run.load_model(cfg, "nope")


# ---------------------------------------------------------------- end to end (slow)
@pytest.mark.slow
def test_train_b3_quick_cli_end_to_end(built, fixture_base, monkeypatch):
    from resprisk import __main__ as entry

    for key, value in fixture_overrides(fixture_base)["paths"].items():
        monkeypatch.setenv(f"RESPRISK_PATHS__{key.upper()}", str(value))
    monkeypatch.chdir(REPO_ROOT)
    assert entry.main(["train", "--exp", "B3", "--quick"]) == 0
    cfg = _cfg(fixture_base, "B3")
    run = train_run.load_run(cfg, "B3")
    for key in ("exp", "best_epoch", "epochs_run", "val_metrics", "test_metrics_preview", "seconds", "caps",
                "reported", "config_sha256", "seed"):
        assert key in run
    assert run["exp"] == "B3" and run["epochs_run"] == cfg.quick.epochs and 1 <= run["best_epoch"] <= run["epochs_run"]
    assert set(run["val_metrics"]) >= {"disease_macro_f1", "monitor"}
    assert set(run["test_metrics_preview"]) >= {"disease_accuracy", "disease_macro_f1"}
    assert run["caps"]["quick"] is True and run["caps"]["threads"] == cfg.cpu.threads
    curves = train_run.load_curves(cfg, "B3")
    assert curves.columns.tolist() == common.CURVE_COLUMNS and len(curves) == run["epochs_run"]
    assert curves["val_macro_f1_risk"].isna().all() and curves["val_monitor"].notna().all()
    assert (train_run.run_dir(cfg, "B3") / "fig_curves.png").is_file()
    model = train_run.load_model(cfg, "B3")
    assert registry.input_names(model) == ["mel", "hand"] and registry.output_names(model) == ["disease"]
    xm = registry.explain_model(model)
    _, _, index = cache_mod.open_cache(cfg, "val")
    from resprisk.data.dataset import make_dataset

    x, _ = next(iter(make_dataset(cfg, "val", cfg.exp)))
    out = xm(x, training=False)
    np.testing.assert_allclose(np.sum(np.asarray(out["attn_weights"]), axis=1), 1.0, atol=1e-5)
    assert model_size_mb(train_run.model_path(cfg, "B3")) < 12


def model_size_mb(path) -> float:
    return os.path.getsize(path) / 1e6


@pytest.mark.slow
def test_train_f_quick_both_heads(built, fixture_base, request):
    cfg = _cfg(fixture_base, "F")
    kwargs = clinical_kwargs(cfg, request)
    result = train_run.train(cfg, verbose=0, **kwargs)
    assert result["exp"] == "F" and result["heads"] == ["disease", "risk"] and result["lambda_risk"] == 1.0
    assert set(result["val_metrics"]) >= {"disease_macro_f1", "risk_macro_f1", "monitor"}
    assert set(result["test_metrics_preview"]) >= {"disease_accuracy", "disease_macro_f1", "risk_accuracy", "risk_macro_f1"}
    assert result["val_metrics"]["monitor"] == pytest.approx(
        (result["val_metrics"]["disease_macro_f1"] + result["val_metrics"]["risk_macro_f1"]) / 2)
    curves = train_run.load_curves(cfg, "F")
    assert curves["loss_risk"].notna().all() and curves["val_macro_f1_risk"].notna().all()
    run = json.loads((train_run.run_dir(cfg, "F") / "run.json").read_text())
    assert run["class_weights"]["risk"] and len(run["class_weights"]["disease"]) == 5
    model = train_run.load_model(cfg, "F")
    assert registry.output_names(registry.explain_model(model)) == ["disease", "risk", "attn_weights", "gate"]
    emb = train_run.export_embeddings(cfg, exp="F", split="test")
    _, _, index = cache_mod.open_cache(cfg, "test")
    assert emb.shape == (len(index), 384)
