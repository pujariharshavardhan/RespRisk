"""WP2: patient-id discovery (AC-1.2)."""
from resprisk.data.patients import clip_group_id, discover_patient_ids


def test_prefix_ids_available(fixture_cfg):
    names = [f"Asthma/P1{p:02d}_{k}.wav" for p in range(1, 7) for k in (1, 2)]
    ids, info = discover_patient_ids(names, fixture_cfg)
    assert info["available"] is True
    assert ids[:4] == ["P101", "P101", "P102", "P102"]
    assert info["n_ids"] == 6 and info["coverage"] == 1.0
    assert info["regex"] == fixture_cfg.split.patient_id_regexes[1]
    assert info["clips_per_id_histogram"] == {"2": 6}
    for key in ("coverage", "n_ids", "available", "regex"):
        assert key in info


def test_no_ids_each_clip_own_group(fixture_cfg):
    names = ["Healthy/recording.wav", "Healthy/breath.wav", "COPD/breath.wav", "COPD/abc.wav"]
    ids, info = discover_patient_ids(names, fixture_cfg)
    assert info["available"] is False and info["regex"] is None
    assert len(set(ids)) == len(names)          # same file name in two folders stays two groups
    assert ids[1] == clip_group_id("Healthy/breath.wav") != ids[2]
    assert info["n_ids"] == 4


def test_coverage_threshold_is_strict(fixture_cfg):
    half = ["P1_a.wav", "P2_b.wav", "x.wav", "y.wav"]
    _, info = discover_patient_ids(half, fixture_cfg)
    assert info["coverage"] == 0.5 and info["available"] is False
    more = ["P1_a.wav", "P1_b.wav", "P2_c.wav", "x.wav"]
    ids, info = discover_patient_ids(more, fixture_cfg)
    assert info["available"] is True
    assert ids[:3] == ["P1", "P1", "P2"] and ids[3] == clip_group_id("x.wav")


def test_numeric_and_best_regex(fixture_cfg):
    names = ["101_1b1_Al.wav", "101_2b1_Pr.wav", "102_1b1_Al.wav"]
    ids, info = discover_patient_ids(names, fixture_cfg)
    assert info["available"] and ids == ["101", "101", "102"]
    assert info["regex"] == fixture_cfg.split.patient_id_regexes[2]


def test_custom_regex_and_empty():
    ids, info = discover_patient_ids([], regexes=[r"^(?P<pid>\w+)-"], min_coverage=0.5)
    assert ids == [] and info["available"] is False
    ids, info = discover_patient_ids(["ab-1.wav", "ab-2.wav"], regexes=[r"^(?P<pid>\w+?)-"], min_coverage=0.5)
    assert ids == ["ab", "ab"] and info["available"]


def test_kaggle_asthma_names_group_by_class_and_p_prefix(fixture_cfg):
    from resprisk.data.patients import discover_patient_ids
    names = ["asthma/P10WheezingRS_3.wav", "asthma/P10AsthmaIE_7.wav", "copd/P10COPDMc_74.wav",
             "healthy/P3Healthy10S.wav", "pneumonia/P3Pneumonia52A.wav", "Bronchial/P21BronchialTc_9.wav"]
    ids, info = discover_patient_ids(names, fixture_cfg)
    assert info["available"] and info["coverage"] == 1.0
    assert ids[0] == ids[1] == "asthma/P10" and ids[2] == "copd/P10" and ids[3] == "healthy/P3"
    assert len(set(ids)) == 5
