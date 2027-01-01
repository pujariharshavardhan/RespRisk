"""WP3: feature caches, validity hashes, the augmentation bank and the external cache (AC-2.4, AC-2.5)."""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from resprisk.data import labels
from resprisk.features import cache
from tests.conftest import REPO_ROOT, make_fixture_cfg
from tests.wp3_support import ensure_cache, ensure_split_file, fixture_icbhi_frame, fixture_split_frame


def test_fixture_split_frame_contract(fixture_cfg):
    df = fixture_split_frame(fixture_cfg)
    assert df.columns.tolist() == ["filepath", "label", "patient_id", "split"]
    assert set(df["split"]) == {"train", "val", "test"} and set(df["label"]) == set(labels.DISEASE)
    assert df["filepath"].is_monotonic_increasing
    assert not df["filepath"].str.startswith("/").any()
    assert df.groupby("patient_id")["split"].nunique().max() == 1
    for split in ("train", "val", "test"):
        assert set(df[df.split == split]["label"]) == set(labels.DISEASE)


def test_build_features_writes_contract_files(fixture_cfg):
    result = ensure_cache(fixture_cfg, aug=True)
    cdir = cache.cache_dir(fixture_cfg)
    df = cache.canonical_split(ensure_split_file(fixture_cfg))
    for split in ("train", "val", "test"):
        n = int((df.split == split).sum())
        mel_mm, hand, index = cache.open_cache(fixture_cfg, split)
        assert isinstance(mel_mm, np.memmap) and mel_mm.dtype == np.float32 and mel_mm.shape == (n, 128, 251)
        assert hand.dtype == np.float32 and hand.shape == (n, 70)
        assert index.columns.tolist() == ["filepath", "label", "label_index", "patient_id", "row", "recording_id", "window"]
        assert index["row"].tolist() == list(range(n))
        assert (index["window"] == 0).all()
        assert index["label_index"].tolist() == [labels.label_to_index(l) for l in index["label"]]
        assert index["filepath"].tolist() == df[df.split == split]["filepath"].tolist()
        assert np.isfinite(np.asarray(mel_mm)).all() and np.isfinite(hand).all()
        # unscaled: MFCC means of z-scored audio are far from zero-mean/unit-sd
        assert abs(float(hand[:, 0].mean())) > 1.0
    meta = json.loads((cdir / "cache_meta.json").read_text())
    assert set(meta) >= {"split_sha256", "config_sha256", "n"}
    assert meta["n"]["train"] == int((df.split == "train").sum())
    assert result["n"]["val"] == int((df.split == "val").sum())
    assert cache.cache_is_valid(fixture_cfg)


def test_cache_skip_when_valid_and_force(tmp_path):
    cfg = make_fixture_cfg(tmp_path)
    df = ensure_split_file(cfg)
    r1 = cache.build_features(cfg, df)
    assert r1["skipped"] is False
    mtime = cache.mel_path(cfg, "train").stat().st_mtime_ns
    r2 = cache.build_features(cfg, df)
    assert r2["skipped"] is True and cache.mel_path(cfg, "train").stat().st_mtime_ns == mtime
    r3 = cache.build_features(cfg, df, force=True)
    assert r3["skipped"] is False


def test_cache_invalidates_on_split_change_and_config_change(tmp_path):
    cfg = make_fixture_cfg(tmp_path)
    df = ensure_split_file(cfg)
    cache.build_features(cfg, df)
    assert cache.cache_is_valid(cfg)
    # 1. split content changes on disk -> invalid, rebuild picks it up
    df2 = df.copy()
    i = df2.index[df2.split == "val"][0]
    df2.loc[i, "split"] = "test"
    df2.to_csv(cfg.resolve(cfg.paths.split_file), index=False)
    assert not cache.cache_is_valid(cfg)
    assert not cache.cache_is_valid(cfg, df2)
    r = cache.build_features(cfg, df2)
    assert r["skipped"] is False and cache.cache_is_valid(cfg)
    assert r["n"]["test"] == int((df2.split == "test").sum())
    # 2. a preprocessing key changes -> invalid
    cfg_bp = cfg.model_copy(deep=True)
    cfg_bp.audio.bandpass.enabled = True
    assert not cache.cache_is_valid(cfg_bp)
    cfg_mel = cfg.model_copy(deep=True)
    cfg_mel.mel.top_db = 60
    assert not cache.cache_is_valid(cfg_mel)
    # 3. an unrelated section does not
    cfg_tr = cfg.model_copy(deep=True)
    cfg_tr.train.lr = 1e-3
    assert cache.cache_is_valid(cfg_tr)
    # 4. a missing file does
    cache.hand_path(cfg, "val").unlink()
    assert not cache.cache_is_valid(cfg)


def test_cache_rejects_bad_split_values(tmp_path):
    cfg = make_fixture_cfg(tmp_path)
    df = fixture_split_frame(cfg)
    df.loc[0, "split"] = "external"
    with pytest.raises(ValueError):
        cache.build_features(cfg, df)


def test_cap_per_class_quick(fixture_cfg):
    df = fixture_split_frame(fixture_cfg)
    cfg = fixture_cfg.model_copy(deep=True)
    cfg.quick.max_clips_per_class = 2
    capped = cache.cap_per_class(df, cfg)
    assert capped.groupby(["split", "label"]).size().max() == 2
    assert len(cache.cap_per_class(df, fixture_cfg)) == len(df)          # fixture < 40 per class
    assert cache.config_sha256(cfg) != cache.config_sha256(fixture_cfg)  # the cap is part of the hash


def test_bank_deterministic_and_differs_from_clean(tmp_path):
    cfg = make_fixture_cfg(tmp_path)
    df = ensure_split_file(cfg)
    cache.build_features(cfg, df, aug=True)
    assert cache.bank_size(cfg) == cfg.quick.aug_bank_size == 1
    bdir = cache.bank_dir(cfg)
    assert (bdir / "mel_train_v0.npy").is_file() and (bdir / "hand_train_v0.npy").is_file()
    mel_clean, hand_clean, index = cache.open_cache(cfg, "train")
    mel_v0, hand_v0 = cache.open_bank(cfg, 0)
    assert mel_v0.shape == mel_clean.shape and hand_v0.shape == hand_clean.shape and mel_v0.dtype == np.float32
    for r in range(len(index)):
        assert not np.allclose(mel_v0[r], mel_clean[r], atol=1e-3)
        assert not np.allclose(hand_v0[r], hand_clean[r], atol=1e-3)
    assert np.isfinite(np.asarray(mel_v0)).all() and np.isfinite(hand_v0).all()
    first = np.asarray(mel_v0).copy(), hand_v0.copy()
    del mel_v0
    assert cache.bank_is_valid(cfg)
    assert cache.build_bank(cfg)["skipped"] is True
    cache.build_bank(cfg, force=True)
    mel_again, hand_again = cache.open_bank(cfg, 0)
    assert np.array_equal(np.asarray(mel_again), first[0]) and np.array_equal(hand_again, first[1])
    # two variants of the same clip differ from each other (own parameters per (row, k))
    cfg2 = cfg.model_copy(deep=True)
    cfg2.quick.aug_bank_size = 2
    cache.build_bank(cfg2, force=True)
    v0, _ = cache.open_bank(cfg2, 0)
    v1, _ = cache.open_bank(cfg2, 1)
    assert np.array_equal(np.asarray(v0), first[0])                 # variant 0 unchanged by bank size
    assert not np.allclose(v0[0], v1[0], atol=1e-3)
    assert not cache.bank_is_valid(cfg)                             # bank_size mismatch -> invalid for cfg


def test_external_cache_from_icbhi_windows(tmp_path):
    cfg = make_fixture_cfg(tmp_path)
    df = ensure_split_file(cfg)
    df_icbhi = fixture_icbhi_frame(cfg)
    assert df_icbhi.columns.tolist() == ["filepath", "recording_id", "patient_id", "label"]
    assert len(df_icbhi) == 14                                     # 8 patients x 2, URTI patient dropped
    result = cache.build_features(cfg, df, df_icbhi=df_icbhi)
    n_rec = len(df_icbhi)
    expected = (n_rec // 2) * 3 + (n_rec // 2) * 2                 # 10 s -> 3 windows, 6 s -> 2 windows
    assert result["n"]["external"] == expected
    mel_ext, hand_ext, index = cache.open_cache(cfg, "external")
    assert mel_ext.shape == (expected, 128, 251) and hand_ext.shape == (expected, 70)
    assert index["recording_id"].nunique() == n_rec
    assert index.groupby("recording_id")["window"].apply(lambda s: s.tolist() == list(range(len(s)))).all()
    assert set(index["label"]) <= set(labels.DISEASE)
    meta = cache.read_meta(cfg)
    assert meta["n"]["external"] == expected and cache.cache_is_valid(cfg)
    # second call skips (same frame), force rebuilds
    mtime = cache.mel_path(cfg, "external").stat().st_mtime_ns
    cache.build_external_cache(cfg, df_icbhi)
    assert cache.mel_path(cfg, "external").stat().st_mtime_ns == mtime
    with pytest.raises(ValueError):
        cache.build_external_cache(cfg, df_icbhi.drop(columns=["recording_id"]))


def test_open_cache_missing_raises(tmp_path):
    cfg = make_fixture_cfg(tmp_path)
    with pytest.raises(FileNotFoundError):
        cache.open_cache(cfg, "train")
    with pytest.raises(FileNotFoundError):
        cache.open_bank(cfg, 0)
    assert not cache.cache_is_valid(cfg)


def test_cli_build_features_quick_aug(tmp_path):
    """`python -m resprisk build-features --quick --aug` on the fixture split (CLI registration + main)."""
    cfg = make_fixture_cfg(tmp_path)
    ensure_split_file(cfg)
    env = {
        "RESPRISK_PATHS__ASTHMA_RAW": cfg.paths.asthma_raw,
        "RESPRISK_PATHS__ICBHI": cfg.paths.icbhi,
        "RESPRISK_PATHS__SPLITS": cfg.paths.splits,
        "RESPRISK_PATHS__SPLIT_FILE": cfg.paths.split_file,
        "RESPRISK_PATHS__CACHE": cfg.paths.cache,
        "RESPRISK_PATHS__AUG_BANK": cfg.paths.aug_bank,
        "RESPRISK_PATHS__RESULTS": cfg.paths.results,
    }
    import os
    proc = subprocess.run([sys.executable, "-m", "resprisk", "build-features", "--quick", "--aug"],
                          cwd=REPO_ROOT, env={**os.environ, **env}, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert cache.cache_is_valid(cfg) and cache.bank_is_valid(cfg)
    out = json.loads(proc.stdout[proc.stdout.index("{"):])
    assert out["n"]["train"] > 0 and out["bank"]["bank_size"] == 1
    # help lists the command with its flags
    proc = subprocess.run([sys.executable, "-m", "resprisk", "build-features", "--help"], cwd=REPO_ROOT,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0 and "--aug" in proc.stdout and "--force" in proc.stdout


def test_cli_without_split_file_fails_clearly(tmp_path):
    cfg = make_fixture_cfg(tmp_path)
    with pytest.raises(FileNotFoundError):
        cache.main(cfg)
