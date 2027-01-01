"""WP2: grouped stratified split and CV folds (AC-1.5)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import make_fixture_cfg
from resprisk.data import split as split_mod
from resprisk.data.labels import DISEASE


def test_columns_sorted_and_contract(fixture_split, fixture_cfg):
    df = fixture_split
    assert list(df.columns) == ["filepath", "label", "patient_id", "split"]
    assert df["filepath"].tolist() == sorted(df["filepath"])
    assert set(df["split"]) == {"train", "val", "test"} and set(df["label"]) == set(DISEASE)
    on_disk = split_mod.load_split(fixture_cfg)
    pd.testing.assert_frame_equal(on_disk, df)
    assert Path(fixture_cfg.paths.split_file).read_text().splitlines()[0] == "filepath,label,patient_id,split"


def test_no_patient_in_two_splits(fixture_split):
    assert (fixture_split.groupby("patient_id")["split"].nunique() == 1).all()


def test_proportions_every_class_every_split(fixture_split):
    ct = pd.crosstab(fixture_split["label"], fixture_split["split"])
    for c in DISEASE:                                       # fixtures: 12 per class -> 8/2/2
        assert (ct.loc[c, "train"], ct.loc[c, "val"], ct.loc[c, "test"]) == (8, 2, 2)


def test_deterministic(tmp_path, fixture_split, fixture_cfg):
    cfg2 = make_fixture_cfg(tmp_path)
    df2 = split_mod.build_split(cfg2)
    pd.testing.assert_frame_equal(df2, fixture_split)
    assert Path(cfg2.paths.split_file).read_bytes() == Path(fixture_cfg.paths.split_file).read_bytes()
    assert Path(cfg2.paths.cv_file).read_bytes() == Path(fixture_cfg.paths.cv_file).read_bytes()


def test_check_and_force(tmp_path):
    cfg = make_fixture_cfg(tmp_path)
    with pytest.raises(split_mod.SplitMismatch):           # nothing to check yet
        split_mod.build_split(cfg, check=True)
    split_mod.build_split(cfg)
    split_mod.build_split(cfg, check=True)
    split_mod.build_split(cfg)                              # identical -> no error, untouched
    path = Path(cfg.paths.split_file)
    good = path.read_text()
    lines = good.splitlines()
    lines[1] = lines[1].rsplit(",", 1)[0] + (",test" if not lines[1].endswith(",test") else ",train")
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(split_mod.SplitMismatch):
        split_mod.build_split(cfg, check=True)
    assert split_mod.main(cfg, check=True) == 1
    with pytest.raises(FileExistsError):
        split_mod.build_split(cfg)
    assert split_mod.main(cfg) == 1
    assert path.read_text() != good                         # refused to overwrite
    assert split_mod.main(cfg, force=True) == 0
    assert path.read_text() == good
    assert split_mod.main(cfg, check=True) == 0


def test_cv_folds(fixture_split, fixture_cfg):
    cv = pd.read_csv(fixture_cfg.paths.cv_file)
    assert list(cv.columns) == ["filepath", "fold"]
    assert sorted(cv["fold"].unique()) == [0, 1, 2, 3, 4]
    assert cv["filepath"].tolist() == fixture_split["filepath"].tolist()
    m = cv.merge(fixture_split, on="filepath")
    assert (m.groupby("patient_id")["fold"].nunique() == 1).all()
    for _, g in m.groupby("fold"):
        assert set(g["label"]) == set(DISEASE)


def test_clip_level_fallback(tmp_path):
    cfg = make_fixture_cfg(tmp_path)
    cfg.split.patient_id_regexes = [r"^(?P<pid>zzz)\d"]
    df = split_mod.build_split(cfg)
    assert df["patient_id"].str.startswith("clip_").all() and df["patient_id"].nunique() == 60
    assert pd.crosstab(df["label"], df["split"]).min().min() >= 1


def test_quick_cap_in_split(tmp_path):
    cfg = make_fixture_cfg(tmp_path)
    cfg.quick.max_clips_per_class = 6
    df = split_mod.build_split(cfg)
    assert len(df) == 30
    assert pd.crosstab(df["label"], df["split"]).min().min() >= 1


@pytest.mark.parametrize("sizes", [
    {"asthma": 288, "bronchial": 104, "copd": 401, "healthy": 133, "pneumonia": 255},   # Plan counts
    {"asthma": 30, "bronchial": 30, "copd": 30, "healthy": 30, "pneumonia": 30},
])
def test_assign_splits_proportions_large(fixture_cfg, sizes):
    rng = np.random.default_rng(0)
    labels, groups = [], []
    for c, n in sizes.items():
        g = 0
        while n > 0:
            k = min(n, int(rng.integers(1, 5)))
            labels += [c] * k
            groups += [f"{c}_{g}"] * k
            n -= k
            g += 1
    assign = split_mod.assign_splits(labels, groups, fixture_cfg)
    df = pd.DataFrame({"label": labels, "g": groups, "s": assign})
    assert (df.groupby("g")["s"].nunique() == 1).all()
    share = df["s"].value_counts(normalize=True)
    tol = 0.03 if len(df) > 1000 else 0.06
    assert abs(share["train"] - 0.70) <= tol and abs(share["val"] - 0.15) <= tol and abs(share["test"] - 0.15) <= tol
    assert pd.crosstab(df["label"], df["s"]).min().min() >= 1
    again = split_mod.assign_splits(labels, groups, fixture_cfg)
    assert (again == assign).all()
