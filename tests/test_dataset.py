"""WP3: tf.data pipeline over the caches (AC-2.6, contract 2.2)."""
from __future__ import annotations

import numpy as np
import pytest

from resprisk import config
from resprisk.data import labels
from resprisk.data.dataset import exp_parts, load_hand_scaler, make_dataset, select_rows
from resprisk.features import cache
from resprisk.features.handcrafted import scale, scaler_path
from tests.conftest import REPO_ROOT, fixture_overrides
from tests.wp3_support import ensure_cache


def _cfg(fixture_base, exp):
    return config.load(REPO_ROOT / "config.yaml", exp=exp, quick=True, overrides=fixture_overrides(fixture_base))


@pytest.fixture(scope="module")
def built(fixture_base):
    cfg = _cfg(fixture_base, "F")
    ensure_cache(cfg, aug=True)
    return cfg


def _aligned(cfg, split, seed=0):
    _, _, index = cache.open_cache(cfg, split)
    rng = np.random.default_rng(seed)
    clin = rng.normal(size=(len(index), labels.NUM_CLIN)).astype(np.float32)
    risk = rng.integers(0, labels.NUM_RISK, size=len(index)).astype(np.int32)
    return index, clin, risk


def _batches(ds):
    return [(x, y) for x, y in ds]


@pytest.mark.parametrize("exp,inputs,targets", [
    ("A1", ["mel"], ["disease"]),
    ("A2", ["hand"], ["disease"]),
    ("B3", ["mel", "hand"], ["disease"]),
    ("A5", ["mel", "hand", "clin"], ["disease"]),
    ("A6", ["mel", "hand", "clin"], ["risk"]),
    ("A7", ["mel", "hand", "clin"], ["disease", "risk"]),
    ("F", ["mel", "hand", "clin"], ["disease", "risk"]),
])
def test_dataset_structure_per_experiment(built, fixture_base, exp, inputs, targets):
    cfg = _cfg(fixture_base, exp)
    index, clin, risk = _aligned(cfg, "val")
    ds = make_dataset(cfg, "val", cfg.exp, augment=False, shuffle=False, seed=0, clinical=clin, risk=risk)
    assert ds.input_keys == inputs and ds.target_keys == targets
    x, y = next(iter(ds))
    assert list(x) == inputs and list(y) == targets            # absent inputs are omitted by name
    n = min(len(index), cfg.train.batch_size)
    if "mel" in x:
        assert tuple(x["mel"].shape) == (n, 128, 251, 1) and x["mel"].dtype.name == "float32"
    if "hand" in x:
        assert tuple(x["hand"].shape) == (n, 70) and x["hand"].dtype.name == "float32"
    if "clin" in x:
        assert tuple(x["clin"].shape) == (n, 13) and np.array_equal(x["clin"].numpy(), clin[:n])
    if "disease" in y:
        assert y["disease"].dtype.name == "int32"
        assert y["disease"].numpy().tolist() == index["label_index"].tolist()[:n]
    if "risk" in y:
        assert y["risk"].dtype.name == "int32" and y["risk"].numpy().tolist() == risk[:n].tolist()
    spec_in, spec_out = ds.element_spec
    assert set(spec_in) == set(inputs) and set(spec_out) == set(targets)


def test_dataset_requires_aligned_arrays(built, fixture_base):
    cfg = _cfg(fixture_base, "F")
    index, clin, risk = _aligned(cfg, "val")
    with pytest.raises(ValueError):
        make_dataset(cfg, "val", cfg.exp, augment=False, shuffle=False, seed=0, clinical=None, risk=risk)
    with pytest.raises(ValueError):
        make_dataset(cfg, "val", cfg.exp, augment=False, shuffle=False, seed=0, clinical=clin, risk=None)
    with pytest.raises(ValueError):
        make_dataset(cfg, "val", cfg.exp, augment=False, shuffle=False, seed=0, clinical=clin[:-1], risk=risk)
    assert exp_parts({"branches": ["A"], "heads": ["disease"]}) == (["A"], ["disease"])
    assert exp_parts(None, cfg) == (["A", "B", "C"], ["disease", "risk"])


def test_hand_is_scaled_with_saved_train_scaler(built, fixture_base):
    cfg = _cfg(fixture_base, "A2")
    path = scaler_path(cfg)
    if path.is_file():
        path.unlink()
    ds = make_dataset(cfg, "train", cfg.exp, augment=False, shuffle=False, seed=0)
    assert path.is_file()                                   # fitted from the train cache and saved
    scaler = load_hand_scaler(cfg)
    _, hand_train, _ = cache.open_cache(cfg, "train")
    assert np.allclose(scaler["mean"], hand_train.mean(axis=0), atol=1e-3)
    got = np.concatenate([x["hand"].numpy() for x, _ in ds])
    assert np.allclose(got, scale(hand_train, scaler), atol=1e-5)
    assert np.allclose(got.mean(axis=0), 0, atol=1e-3)
    # val uses the same (train) statistics
    ds_val = make_dataset(cfg, "val", cfg.exp, augment=False, shuffle=False, seed=0)
    _, hand_val, _ = cache.open_cache(cfg, "val")
    got_val = np.concatenate([x["hand"].numpy() for x, _ in ds_val])
    assert np.allclose(got_val, scale(hand_val, scaler), atol=1e-5)


def test_batching_order_and_max_per_class(built, fixture_base):
    cfg = _cfg(fixture_base, "A1")
    mel_mm, _, index = cache.open_cache(cfg, "train")
    ds = make_dataset(cfg, "train", cfg.exp, augment=False, shuffle=False, seed=0)
    batches = _batches(ds)
    assert len(batches) == ds.steps_per_epoch == int(np.ceil(len(index) / cfg.train.batch_size))
    assert tuple(batches[0][0]["mel"].shape) == (cfg.train.batch_size, 128, 251, 1)
    mels = np.concatenate([x["mel"].numpy()[..., 0] for x, _ in batches])
    assert np.array_equal(mels, np.asarray(mel_mm))         # clean cache, cache order, no masking
    ds2 = make_dataset(cfg, "train", cfg.exp, augment=False, shuffle=False, seed=0, max_per_class=2)
    assert ds2.n_rows == 2 * labels.NUM_DISEASE and len(ds2.index) == ds2.n_rows
    ys = np.concatenate([y["disease"].numpy() for _, y in ds2])
    assert np.bincount(ys, minlength=5).tolist() == [2] * 5
    assert select_rows(index, None).tolist() == index["row"].tolist()


def test_shuffle_is_seeded_and_reshuffles_per_epoch(built, fixture_base):
    cfg = _cfg(fixture_base, "A2")
    ds_a = make_dataset(cfg, "train", cfg.exp, augment=False, shuffle=True, seed=3)
    ds_b = make_dataset(cfg, "train", cfg.exp, augment=False, shuffle=True, seed=3)
    ya1 = np.concatenate([y["disease"].numpy() for _, y in ds_a])
    yb1 = np.concatenate([y["disease"].numpy() for _, y in ds_b])
    ya2 = np.concatenate([y["disease"].numpy() for _, y in ds_a])
    assert np.array_equal(ya1, yb1)                          # same seed -> same first-epoch order
    assert not np.array_equal(ya1, ya2)                      # reshuffled on the second pass
    assert sorted(ya1.tolist()) == sorted(ya2.tolist())


def test_val_test_never_augmented(built, fixture_base):
    cfg = _cfg(fixture_base, "A1")
    for split in ("val", "test"):
        mel_mm, _, _ = cache.open_cache(cfg, split)
        ds = make_dataset(cfg, split, cfg.exp, augment=True, shuffle=False, seed=0)
        assert ds.augment is False and ds.bank_size == 0
        ds.set_epoch(5)
        mels = np.concatenate([x["mel"].numpy()[..., 0] for x, _ in ds])
        assert np.array_equal(mels, np.asarray(mel_mm))


def _classify(mels, clean, bank):
    kinds = []
    for i in range(len(mels)):
        if np.array_equal(mels[i], clean[i]):
            kinds.append("clean")
        elif np.array_equal(mels[i], bank[i]):
            kinds.append("bank")
        else:
            kinds.append("masked")
    return kinds


def test_augmented_train_picks_clean_or_bank_and_set_epoch_changes_choice(built, fixture_base):
    cfg = _cfg(fixture_base, "B3")
    mel_clean, hand_clean, index = cache.open_cache(cfg, "train")
    mel_bank, hand_bank = cache.open_bank(cfg, 0)
    scaler = load_hand_scaler(cfg)
    ds = make_dataset(cfg, "train", cfg.exp, augment=True, shuffle=False, seed=11)
    assert ds.augment is True and ds.bank_size == 1
    assert ds.get_epoch() == 0

    def epoch_arrays(e):
        ds.set_epoch(e)
        assert ds.get_epoch() == e
        xs = _batches(ds)
        return (np.concatenate([x["mel"].numpy()[..., 0] for x, _ in xs]),
                np.concatenate([x["hand"].numpy() for x, _ in xs]))

    m0, h0 = epoch_arrays(0)
    m0b, _ = epoch_arrays(0)
    assert np.array_equal(m0, m0b)                           # pure function of (seed, epoch, row)
    m1, h1 = epoch_arrays(1)
    assert not np.array_equal(m0, m1)                        # set_epoch changes the choice / masks
    clean = np.asarray(mel_clean)
    bank = np.asarray(mel_bank)
    kinds0 = _classify(m0, clean, bank)
    assert set(kinds0) <= {"clean", "bank", "masked"} and kinds0.count("clean") < len(kinds0)
    # hand vectors are either the scaled clean or the scaled bank row, never masked
    sc_clean, sc_bank = scale(hand_clean, scaler), scale(hand_bank, scaler)
    for e, h in ((0, h0), (1, h1)):
        for i in range(len(h)):
            assert np.allclose(h[i], sc_clean[i], atol=1e-5) or np.allclose(h[i], sc_bank[i], atol=1e-5)
    # masked rows: every zero sits in a full row / column mask of the chosen source
    for i, kind in enumerate(kinds0):
        if kind == "masked":
            src = clean[i] if np.allclose(h0[i], sc_clean[i], atol=1e-5) else bank[i]
            zero = m0[i] == 0.0
            rows, cols = zero.all(axis=1), zero.all(axis=0)
            assert rows.any() or cols.any()
            assert np.array_equal(np.where(rows[:, None] | cols[None, :], 0.0, src), m0[i])
    # the variant choice (clean vs bank) itself differs between epochs for at least one row
    sources0 = [np.allclose(h0[i], sc_clean[i], atol=1e-5) for i in range(len(h0))]
    sources1 = [np.allclose(h1[i], sc_clean[i], atol=1e-5) for i in range(len(h1))]
    changed = any(a != b for a, b in zip(sources0, sources1))
    if not changed:                                          # p_clean 0.2 with 40 rows: vanishingly unlikely
        m2, h2 = epoch_arrays(2)
        sources2 = [np.allclose(h2[i], sc_clean[i], atol=1e-5) for i in range(len(h2))]
        changed = any(a != b for a, b in zip(sources0, sources2))
    assert changed
    # epoch variable is the documented API
    import tensorflow as tf

    assert isinstance(ds.epoch, tf.Variable)


def test_p_clean_one_means_clean_only_and_shuffle_with_augment(built, fixture_base):
    cfg = _cfg(fixture_base, "A1")
    cfg.augment.p_clean = 1.0
    cfg.augment.specaugment.p = 0.0
    mel_clean, _, index = cache.open_cache(cfg, "train")
    ds = make_dataset(cfg, "train", cfg.exp, augment=True, shuffle=True, seed=2)
    ds.set_epoch(3)
    xs = _batches(ds)
    mels = np.concatenate([x["mel"].numpy()[..., 0] for x, _ in xs])
    ys = np.concatenate([y["disease"].numpy() for _, y in xs])
    clean = np.asarray(mel_clean)
    labels_np = index["label_index"].to_numpy()
    assert sorted(ys.tolist()) == sorted(labels_np.tolist())
    for i in range(len(mels)):
        matches = [r for r in range(len(clean)) if np.array_equal(mels[i], clean[r])]
        assert matches and labels_np[matches[0]] == ys[i]
