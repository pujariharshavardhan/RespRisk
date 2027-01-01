"""WP2: ICBHI 2017 loader (AC-1.3)."""
import math
import shutil
from pathlib import Path

from resprisk.data import icbhi

REPO = Path(__file__).resolve().parent.parent
COLUMNS = ["filepath", "recording_id", "patient_id", "label", "label_original", "approximate",
           "age", "sex", "bmi", "duration_s"]


def test_parse_filename():
    d = icbhi.parse_filename("101_1b1_Al_sc_Meditron.wav")
    assert d == {"pid": "101", "index": "1b1", "chest": "Al", "mode": "sc", "device": "Meditron",
                 "recording_id": "101_1b1_Al_sc_Meditron"}
    assert icbhi.parse_filename("notes.wav") is None


def test_scan_fixture(fixture_cfg):
    df = icbhi.scan(fixture_cfg)
    assert list(df.columns) == COLUMNS
    assert len(df) == 14                                  # 8 patients x 2, URTI patient 101 dropped
    assert "101" not in set(df["patient_id"]) and df["label"].notna().all()
    assert df["filepath"].tolist() == sorted(df["filepath"])
    by_pid = df.groupby("patient_id").first()
    assert by_pid.loc["107", "label"] == "bronchial" and by_pid.loc["107", "label_original"] == "Bronchiectasis"
    assert by_pid.loc["108", "label"] == "bronchial" and bool(by_pid.loc["108", "approximate"])
    assert not df.loc[~df["label_original"].isin(["Bronchiectasis", "Bronchiolitis"]), "approximate"].any()
    assert df["approximate"].dtype == bool
    assert by_pid.loc["104", "label"] == "copd" and by_pid.loc["104", "age"] == 72 and by_pid.loc["104", "sex"] == "M"
    assert abs(by_pid.loc["104", "bmi"] - 25.5) < 1e-9
    assert abs(by_pid.loc["108", "bmi"] - 8.2 / 0.7 ** 2) < 1e-6        # child weight / height^2
    assert math.isnan(by_pid.loc["105", "bmi"])
    durs = df.set_index("recording_id")["duration_s"]
    assert abs(durs["104_1b1_Al_sc_LittC2SE"] - 10.0) < 1e-3 and abs(durs["104_2b1_Pr_mc_Meditron"] - 6.0) < 1e-3


def test_scan_all_and_summary(fixture_cfg):
    all_df = icbhi.scan_all(fixture_cfg)
    assert len(all_df) == 16 and all_df["label"].isna().sum() == 2
    s = icbhi.summary(fixture_cfg, all_df)
    assert s["n_recordings"] == 14 and s["n_patients"] == 7
    assert s["counts_per_mapped_class"] == {"asthma": 2, "bronchial": 4, "copd": 4, "healthy": 2, "pneumonia": 2}
    assert s["dropped"] == {"n_recordings": 2, "n_patients": 1, "diagnoses": {"URTI": 2}}


def test_tab_separated_diagnosis_and_nested_layout(fixture_cfg, tmp_path):
    root = tmp_path / "icbhi" / "Respiratory_Sound_Database" / "Respiratory_Sound_Database"
    shutil.copytree(REPO / "tests/fixtures/audio/icbhi", root)
    diag = root / "patient_diagnosis.csv"
    diag.write_text(diag.read_text().replace(",", "\t"))
    fixture_cfg.paths.icbhi = str(tmp_path / "icbhi")
    df = icbhi.scan(fixture_cfg)
    assert len(df) == 14 and set(df["label"]) == {"asthma", "bronchial", "copd", "healthy", "pneumonia"}


def test_class_map_from_config(fixture_cfg):
    fixture_cfg.icbhi.class_map = {**fixture_cfg.icbhi.class_map, "Bronchiolitis": None}
    df = icbhi.scan(fixture_cfg)
    assert len(df) == 12 and "108" not in set(df["patient_id"])


def test_download_verify_fixture(fixture_cfg, capsys):
    from resprisk.data.download import load_script
    mod = load_script(fixture_cfg, "download_icbhi")
    res = mod.verify(REPO / "tests/fixtures/audio/icbhi", expected=16)
    assert res["ok"] and res["pairs"] == 16
    assert mod.verify(REPO / "tests/fixtures/audio/icbhi")["ok"] is False   # 920 expected for the real set
