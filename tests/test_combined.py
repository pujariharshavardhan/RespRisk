"""WP4: clinical.csv / combined.csv, make-clinical chain, --check, align_clinical (spec AC-3.1, 3.3, 3.4)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from resprisk.clinical import encode as enc
from resprisk.clinical import table
from resprisk.data.labels import RISK, risk_to_index

CLIN_FIELDS = ["age", "sex", "spo2", "smoking", "pack_years", "cough", "wheeze", "dyspnoea", "fever",
               "chest_pain", "sputum", "risk_points", "risk_tier", "clinical_source", "clinical_profile"]


def test_clinical_columns_exact(fixture_cfg, fixture_combined):
    clin = pd.read_csv(fixture_cfg.resolve(fixture_cfg.paths.clinical), dtype={"patient_id": str})
    assert list(clin.columns) == ["patient_id", "dataset", "label", "age", "sex", "spo2", "smoking", "pack_years",
                                  "cough", "wheeze", "dyspnoea", "fever", "chest_pain", "sputum", "risk_points",
                                  "risk_tier", "clinical_source", "clinical_profile"]
    assert not clin.duplicated(["dataset", "patient_id"]).any()
    assert set(clin["risk_tier"]) <= set(RISK)


def test_combined_columns_and_rows(fixture_cfg, fixture_split, fixture_combined):
    comb = pd.read_csv(fixture_cfg.resolve(fixture_cfg.paths.combined), dtype={"patient_id": str})
    assert list(comb.columns) == ["filepath", "dataset", "label", "patient_id", "split", "recording_id", "window",
                                  "risk_tier", "risk_points", "clinical_source", "age", "sex", "spo2", "smoking",
                                  "pack_years", "cough", "wheeze", "dyspnoea", "fever", "chest_pain", "sputum",
                                  "clinical_profile"]
    assert list(fixture_combined.columns) == list(comb.columns)
    a = comb[comb["dataset"] == "asthma"]
    assert sorted(a["filepath"]) == sorted(fixture_split["filepath"])
    m = a.merge(fixture_split, on="filepath", suffixes=("", "_s"))
    assert (m["split"] == m["split_s"]).all() and (m["label"] == m["label_s"]).all()
    assert (a["window"] == 0).all()
    assert (a["recording_id"] == a["filepath"].str.rsplit("/", n=1).str[-1].str[:-4]).all()
    i = comb[comb["dataset"] == "icbhi"]
    assert len(i) > 0 and (i["split"] == "external").all() and (i["window"] == -1).all()
    assert set(comb["split"]) <= {"train", "val", "test", "external", "pilot"}


def test_one_profile_per_group(fixture_combined):
    nun = fixture_combined.groupby(["dataset", "patient_id"])[CLIN_FIELDS].nunique()
    assert (nun == 1).all().all()


def test_icbhi_real_demographics(fixture_cfg, fixture_combined):
    from resprisk.data import icbhi

    scan = icbhi.scan(fixture_cfg)
    i = fixture_combined[fixture_combined["dataset"] == "icbhi"].merge(scan, on="filepath", suffixes=("", "_r"))
    assert len(i) == len(scan)
    assert (i["age"] == np.rint(i["age_r"]).astype(int)).all()
    assert (i["sex"] == i["sex_r"]).all()
    assert (i["clinical_source"] == "real_demographics").all()
    assert (fixture_combined.loc[fixture_combined["dataset"] == "asthma", "clinical_source"] == "simulated").all()


def test_icbhi_index_written(fixture_cfg, fixture_combined):
    p = fixture_cfg.resolve(fixture_cfg.paths.splits) / "icbhi_index.csv"
    df = pd.read_csv(p, dtype={"patient_id": str})
    assert list(df.columns) == ["filepath", "recording_id", "patient_id", "label"]
    assert sorted(df["filepath"]) == sorted(fixture_combined.loc[fixture_combined["dataset"] == "icbhi", "filepath"])


def test_summary_and_risk_index(fixture_cfg, fixture_combined):
    s = json.loads((fixture_cfg.resolve(fixture_cfg.paths.results) / "data_summary.json").read_text())
    c = s["clinical"]
    for key in ("background_share", "leakage_val_accuracy", "leakage_passed", "tier_cutoffs", "tier_shares",
                "n_patients", "fields_real"):
        assert key in c, key
    assert c["fields_real"] == {"icbhi": ["age", "sex"]}
    assert "counts_per_class_split" in s                      # WP2 keys survive the merge
    assert set(c["tier_shares"]) == set(RISK)
    assert (fixture_cfg.resolve(fixture_cfg.paths.results) / "risk_index.md").is_file()


def test_scaler_fitted_on_train_rows(fixture_cfg, fixture_combined):
    saved = enc.load_scaler(enc.scaler_path(fixture_cfg))
    train = fixture_combined[(fixture_combined["dataset"] == "asthma") & (fixture_combined["split"] == "train")]
    ref = enc.fit_scaler(train)
    assert saved["mean"] == pytest.approx(ref["mean"]) and saved["std"] == pytest.approx(ref["std"])
    assert saved["mean"] != pytest.approx(enc.fit_scaler(fixture_combined)["mean"])


def test_check_and_force(fixture_cfg, fixture_combined):
    table.build_combined(fixture_cfg, check=True)               # matches a fresh build
    assert table.main(fixture_cfg, check=True) == 0
    path = fixture_cfg.resolve(fixture_cfg.paths.combined)
    original = path.read_text()
    try:
        path.write_text(original.replace("simulated", "edited", 1))
        with pytest.raises(table.ClinicalMismatch):
            table.build_combined(fixture_cfg, check=True)
        with pytest.raises(FileExistsError):
            table.build_combined(fixture_cfg)
        assert table.main(fixture_cfg, check=True) == 1
        table.build_combined(fixture_cfg, force=True)
        assert path.read_text() == original
    finally:
        path.write_text(original)
    table.build_combined(fixture_cfg)                           # identical content: no error without --force


def test_load_combined_roundtrip(fixture_cfg, fixture_combined):
    df = table.load_combined(fixture_cfg)
    assert df["patient_id"].tolist() == fixture_combined["patient_id"].astype(str).tolist()
    assert df["filepath"].tolist() == fixture_combined["filepath"].tolist()


def _expected(cfg, comb, index):
    scaler = enc.load_scaler(enc.scaler_path(cfg))
    by_fp = comb.drop_duplicates("filepath").set_index("filepath")
    rows = by_fp.loc[index["filepath"].tolist()].reset_index()
    return enc.encode(rows, scaler), rows["risk_tier"].map(risk_to_index).to_numpy()


def test_align_clinical_with_cache_index(fixture_cfg, fixture_combined):
    from tests.wp3_support import ensure_cache
    from resprisk.features.cache import open_cache

    ensure_cache(fixture_cfg)
    _, _, index = open_cache(fixture_cfg, "train")
    clin, risk = table.align_clinical(fixture_cfg, index)
    assert clin.shape == (len(index), 13) and clin.dtype == np.float32
    assert risk.shape == (len(index),) and risk.dtype == np.int32
    exp_clin, exp_risk = _expected(fixture_cfg, fixture_combined, index)
    np.testing.assert_allclose(clin, exp_clin)
    assert risk.tolist() == exp_risk.tolist()
    perm = np.random.default_rng(0).permutation(len(index))
    clin_p, risk_p = table.align_clinical(fixture_cfg, index.iloc[perm].reset_index(drop=True))
    np.testing.assert_allclose(clin_p, clin[perm])
    assert risk_p.tolist() == risk[perm].tolist()


def test_align_clinical_external_windows(fixture_cfg, fixture_combined):
    ext = fixture_combined[fixture_combined["dataset"] == "icbhi"][["filepath", "recording_id", "patient_id", "label"]]
    windows = pd.concat([ext.assign(window=w) for w in range(3)], ignore_index=True)   # like index_external.csv
    clin, risk = table.align_clinical(fixture_cfg, windows)
    exp_clin, exp_risk = _expected(fixture_cfg, fixture_combined, windows)
    np.testing.assert_allclose(clin, exp_clin)
    assert risk.tolist() == exp_risk.tolist()


def test_align_clinical_keys_on_dataset(fixture_cfg, fixture_combined):
    a = fixture_combined[fixture_combined["dataset"] == "asthma"].iloc[:1]
    i = fixture_combined[fixture_combined["dataset"] == "icbhi"].iloc[:1]
    idx = pd.DataFrame({"filepath": ["x/unknown.wav", "y/unknown.wav"], "patient_id": [a["patient_id"].iloc[0],
                        i["patient_id"].iloc[0]], "dataset": ["asthma", "icbhi"]})
    clin, risk = table.align_clinical(fixture_cfg, idx)
    assert risk.tolist() == [risk_to_index(a["risk_tier"].iloc[0]), risk_to_index(i["risk_tier"].iloc[0])]
    with pytest.raises(KeyError):          # an ICBHI id looked up as an Asthma patient has no profile
        table.align_clinical(fixture_cfg, idx.assign(dataset="asthma").iloc[1:])
