"""WP4: risk points, tiers and the cut-off search (spec AC-3.2)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from resprisk import config
from resprisk.clinical import risk
from resprisk.clinical.simulate import make_clinical
from resprisk.data.labels import DISEASE


@pytest.fixture(scope="module")
def cfg():
    return config.load()


def row(**kw):
    base = {"label": "healthy", "spo2": 98.0, "age": 30, "smoking": "never", "pack_years": 0.0,
            "cough": 0, "wheeze": 0, "dyspnoea": 0, "fever": 0, "chest_pain": 0, "sputum": 0}
    base.update(kw)
    return base


def test_thirteen_point_example(cfg):
    r = row(label="copd", spo2=90.0, age=70, smoking="current", pack_years=30.0, dyspnoea=1, fever=1)
    assert risk.risk_points(r, cfg) == 13
    assert risk.risk_points(pd.Series(r), cfg) == 13
    assert risk.risk_tier(13, cfg.clinical.risk.tier_cutoffs) == "high"


def test_zero_point_case(cfg):
    assert risk.risk_points(row(), cfg) == 0


@pytest.mark.parametrize("label,pts", [("healthy", 0), ("bronchial", 1), ("asthma", 2), ("pneumonia", 3), ("copd", 3)])
def test_diagnosis_points(cfg, label, pts):
    assert risk.risk_points(row(label=label), cfg) == pts


@pytest.mark.parametrize("spo2,pts", [(100, 0), (96.0, 0), (95.9, 1), (94.0, 1), (93.9, 2), (92.0, 2), (91.9, 3), (82, 3)])
def test_spo2_bands(cfg, spo2, pts):
    assert risk.risk_points(row(spo2=spo2), cfg) == pts


@pytest.mark.parametrize("age,pts", [(5, 0), (39, 0), (40, 1), (64, 1), (65, 2), (90, 2)])
def test_age_bands(cfg, age, pts):
    assert risk.risk_points(row(age=age), cfg) == pts


@pytest.mark.parametrize("smoking,pack,pts", [("never", 0, 0), ("former", 19.9, 1), ("former", 20.0, 2),
                                              ("current", 10, 2), ("current", 45, 3)])
def test_smoking_and_pack_years(cfg, smoking, pack, pts):
    assert risk.risk_points(row(smoking=smoking, pack_years=pack), cfg) == pts


def test_symptoms_and_cap(cfg):
    assert risk.risk_points(row(cough=1, wheeze=1, sputum=1), cfg) == 0           # unscored symptoms
    assert risk.risk_points(row(dyspnoea=1, fever=1, chest_pain=1), cfg) == 3
    capped = config.load(overrides={"clinical.risk.symptom_points.cap": 2})
    assert risk.risk_points(row(dyspnoea=1, fever=1, chest_pain=1), capped) == 2


def test_vectorised_matches_rowwise(cfg):
    g = pd.DataFrame({"patient_id": [str(i) for i in range(500)], "dataset": "asthma",
                      "label": np.resize(DISEASE, 500)})
    df = make_clinical(g, cfg, seed=3)
    vec = risk.risk_points_frame(df, cfg)
    assert vec.tolist() == [risk.risk_points(r, cfg) for _, r in df.iterrows()]


def test_tier_boundaries(cfg):
    cut = {"moderate_min": 4, "high_min": 8}
    assert [risk.risk_tier(p, cut) for p in (0, 3, 4, 7, 8, 15)] == ["low", "low", "moderate", "moderate", "high", "high"]
    assert list(risk.risk_tiers([3, 4, 8], cut)) == ["low", "moderate", "high"]


def test_cutoff_search_on_skewed_points(cfg):
    pts = pd.Series([1] * 60 + [5] * 20 + [6] * 10 + [7] * 6 + [9] * 4)
    # defaults: low 0.60, moderate 0.36, high 0.04 -> the high tier is under 15 %
    assert risk.tier_shares(pts, {"moderate_min": 4, "high_min": 8})["high"] < 0.15
    out = risk.choose_cutoffs(pts, cfg)
    assert (out["moderate_min"], out["high_min"]) == (4, 6)
    assert out["changed"] and out["n_under"] == 0
    assert min(out["shares"].values()) >= cfg.clinical.min_tier_share
    assert abs(sum(out["shares"].values()) - 1) < 1e-6


def test_cutoff_search_keeps_defaults_on_ties(cfg):
    balanced = pd.Series([1] * 30 + [5] * 40 + [9] * 30)
    out = risk.choose_cutoffs(balanced, cfg)
    assert (out["moderate_min"], out["high_min"]) == (4, 8) and not out["changed"]
    hopeless = pd.Series([0] * 100)            # every candidate leaves two tiers empty -> defaults
    out = risk.choose_cutoffs(hopeless, cfg)
    assert (out["moderate_min"], out["high_min"]) == (4, 8)


def test_cutoff_search_stays_within_range(cfg):
    pts = pd.Series([0] * 90 + [12] * 10)
    out = risk.choose_cutoffs(pts, cfg)
    k = cfg.clinical.risk.cutoff_search
    assert abs(out["moderate_min"] - 4) <= k and abs(out["high_min"] - 8) <= k


def test_risk_index_page(cfg, tmp_path):
    out = risk.choose_cutoffs(pd.Series([1] * 30 + [5] * 40 + [9] * 30), cfg)
    p = risk.write_risk_index(cfg, out, tmp_path / "risk_index.md", n_patients=100)
    text = p.read_text()
    for needle in ("NEWS2", "CURB-65", "GOLD", "research construct, not a validated clinical score",
                   "| SpO2 | < 92 % | 3 |", "| Age | >= 65 years | 2 |", "moderate_min = 4, high_min = 8"):
        assert needle in text, needle
