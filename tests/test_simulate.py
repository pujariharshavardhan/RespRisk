"""WP4: clinical profile simulation (spec AC-3.1)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from resprisk import config
from resprisk.clinical.simulate import PROFILE_COLUMNS, make_clinical
from resprisk.data.labels import DISEASE, SMOKING, SYMPTOMS

N = 10_000


@pytest.fixture(scope="module")
def cfg():
    return config.load()


def _groups(label: str, n: int = N, dataset: str = "asthma") -> pd.DataFrame:
    return pd.DataFrame({"patient_id": [f"{label}_{i}" for i in range(n)], "dataset": dataset, "label": label,
                         "age_real": np.nan, "sex_real": None})


@pytest.fixture(scope="module")
def draws(cfg):
    return {lab: make_clinical(_groups(lab), cfg, seed=7, background_share=0.0) for lab in DISEASE}


def test_columns_and_one_row_per_group(cfg, draws):
    df = draws["copd"]
    assert list(df.columns) == PROFILE_COLUMNS
    assert len(df) == N and not df.duplicated(["dataset", "patient_id"]).any()
    assert (df["clinical_profile"] == "class").all() and (df["clinical_source"] == "simulated").all()


def test_duplicate_groups_rejected(cfg):
    g = pd.concat([_groups("copd", 3), _groups("copd", 1)], ignore_index=True)
    with pytest.raises(ValueError, match="one row per"):
        make_clinical(g, cfg, seed=1)


@pytest.mark.parametrize("label", DISEASE)
def test_normal_draw_statistics(cfg, draws, label):
    df = draws[label]
    c = cfg.clinical
    mu, sd = c.age[label]
    assert abs(df["age"].mean() - mu) < 0.8          # clipping at 5 shifts asthma by ~0.3
    assert abs(df["age"].std() - sd) < 0.12 * sd
    mu, sd = c.spo2[label]
    assert abs(df["spo2"].mean() - mu) < 0.15
    assert abs(df["spo2"].std() - sd) < 0.12 * sd


@pytest.mark.parametrize("label", DISEASE)
def test_clipping_and_rounding(cfg, draws, label):
    df = draws[label]
    c = cfg.clinical
    assert df["age"].between(*c.age.clip).all() and df["age"].dtype.kind == "i"
    assert df["spo2"].between(*c.spo2.clip).all()
    assert np.allclose(df["spo2"], df["spo2"].round(1))
    assert df["pack_years"].between(*c.pack_years.clip).all()
    assert np.allclose(df["pack_years"], df["pack_years"].round(1))


def test_clip_bounds_are_hit():
    cfg = config.load(overrides={"clinical.age.copd": [65, 60], "clinical.spo2.copd": [92, 30]})
    df = make_clinical(_groups("copd", 2000), cfg, seed=3, background_share=0.0)
    assert df["age"].min() == 5 and df["age"].max() == 90
    assert df["spo2"].min() == 82 and df["spo2"].max() == 100


@pytest.mark.parametrize("label", DISEASE)
def test_categorical_proportions(cfg, draws, label):
    df = draws[label]
    c = cfg.clinical
    for s, p in zip(SMOKING, c.smoking[label]):
        assert abs((df["smoking"] == s).mean() - p) < 0.02, s
    for s in SYMPTOMS:
        assert abs(df[s].mean() - c.symptoms[s][label]) < 0.02, s
        assert set(df[s].unique()) <= {0, 1}
    assert abs((df["sex"] == "M").mean() - c.sex_p_male) < 0.02


@pytest.mark.parametrize("label", DISEASE)
def test_pack_years(cfg, draws, label):
    df = draws[label]
    assert (df.loc[df["smoking"] == "never", "pack_years"] == 0).all()
    smokers = df.loc[df["smoking"] != "never", "pack_years"]
    med = cfg.clinical.pack_years.median[label]
    assert abs(smokers.median() - med) < 0.08 * med
    assert abs(np.log(smokers[smokers > 0]).std() - cfg.clinical.pack_years.log_sd) < 0.05


def test_background_share_and_profile(cfg):
    df = make_clinical(_groups("copd"), cfg, seed=11)            # default share 0.25
    share = (df["clinical_profile"] == "background").mean()
    assert abs(share - cfg.clinical.background_share) < 0.02
    bg = make_clinical(_groups("copd"), cfg, seed=11, background_share=1.0)
    assert (bg["clinical_profile"] == "background").all()
    mu, sd = cfg.clinical.age.background
    assert abs(bg["age"].mean() - mu) < 1.0
    assert abs((bg["fever"]).mean() - cfg.clinical.symptoms.fever.background) < 0.02


def test_ablation_shares_change_only_switched_rows(cfg):
    g = _groups("pneumonia", 2000)
    a = make_clinical(g, cfg, seed=5, background_share=0.0)
    b = make_clinical(g, cfg, seed=5, background_share=0.25)
    same = (b["clinical_profile"] == "class").to_numpy()
    assert 0.6 < same.mean() < 0.9
    pd.testing.assert_frame_equal(a[same].drop(columns="clinical_profile"), b[same].drop(columns="clinical_profile"))


def test_real_values_override(cfg):
    g = pd.DataFrame({"patient_id": ["101", "102", "103", "P1"], "dataset": ["icbhi", "icbhi", "icbhi", "asthma"],
                      "label": ["copd", "healthy", "copd", "copd"], "age_real": [70.0, 0.5, np.nan, np.nan],
                      "sex_real": ["F", "M", None, None]})
    df = make_clinical(g, cfg, seed=1)
    assert df.loc[0, "age"] == 70 and df.loc[0, "sex"] == "F"
    assert df.loc[1, "age"] == 0 and df.loc[1, "sex"] == "M"         # real values are not clipped
    assert list(df["clinical_source"]) == ["real_demographics", "real_demographics", "simulated", "simulated"]


def test_deterministic(cfg):
    g = _groups("asthma", 500)
    pd.testing.assert_frame_equal(make_clinical(g, cfg, seed=42), make_clinical(g, cfg, seed=42))
    assert not make_clinical(g, cfg, seed=42).equals(make_clinical(g, cfg, seed=43))
