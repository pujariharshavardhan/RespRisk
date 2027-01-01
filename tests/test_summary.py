"""WP6: summary.md / summary.json from the results tables (AC-5.9): targets, statuses, box wording."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from resprisk.eval import summary as S
from resprisk.eval.cv import COLUMNS as CV_COLUMNS
from resprisk.eval.run import TABLE_M_COLUMNS, TABLE_R_COLUMNS
from tests.conftest import make_fixture_cfg

TARGET_KEYS = {"b3_accuracy", "b3_macro_f1", "b3_macro_auc", "f_accuracy", "f_macro_f1", "f_macro_auc",
               "f_risk_macro_f1", "f_risk_qwk", "f_risk_high_recall", "b2_leakage", "f_vs_b2_risk", "external_b3",
               "external_f", "cv_f_sd", "calibration_ece", "mcnemar_f_b3", "sanity_rank_corr", "inference_ms"}


def _fake_results(cfg, good: bool = True):
    res = cfg.resolve(cfg.paths.results)
    res.mkdir(parents=True, exist_ok=True)
    acc = 0.93 if good else 0.80
    pd.DataFrame([["B3", "ours", 0.91, 0.9, 0.9, 0.89, 0.98], ["B3", "reported", 0.9121, None, None, 0.899, 0.9866]],
                 columns=TABLE_R_COLUMNS).to_csv(res / "table_r_reproduction.csv", index=False)
    pd.DataFrame([
        {"exp": "B2", "fusion": "none", "heads": "disease,risk", "lambda": None, "d_accuracy": 0.55, "d_macro_f1": 0.5,
         "d_macro_auc": 0.8, "d_mcc": 0.4, "r_accuracy": 0.7, "r_macro_f1": 0.7, "r_qwk": 0.7, "r_high_recall": 0.8,
         "r_macro_auc": 0.85},
        {"exp": "B3", "fusion": "concat", "heads": "disease", "lambda": None, "d_accuracy": 0.91, "d_macro_f1": 0.89,
         "d_macro_auc": 0.98, "d_mcc": 0.88},
        {"exp": "F", "fusion": "gated", "heads": "disease,risk", "lambda": 1.0, "d_accuracy": acc, "d_macro_f1": 0.91,
         "d_macro_auc": 0.985, "d_mcc": 0.9, "r_accuracy": 0.9, "r_macro_f1": 0.88, "r_qwk": 0.9, "r_high_recall": 0.95,
         "r_macro_auc": 0.95}], columns=TABLE_M_COLUMNS).to_csv(res / "table_m_main.csv", index=False)
    pd.DataFrame([["F", "mean", "disease", 0.9, 0.88, 0.97, None, None, None, None, None, 30, None, 10],
                  ["F", "sd", "disease", 0.01, 0.02, 0.01, None, None, None, None, None, None, None, None]],
                 columns=CV_COLUMNS).to_csv(res / "table_cv.csv", index=False)
    pd.DataFrame([{"exp": "F", "head": "disease", "temperature": 1.3, "ece_before": 0.08, "ece_after": 0.03,
                   "brier_before": 0.2, "brier_after": 0.18, "nll_before": 0.4, "nll_after": 0.3, "n_val": 10, "n_test": 10}]
                 ).to_csv(res / "table_calibration.csv", index=False)
    pd.DataFrame([{"exp": "B3", "head": "disease", "n_recordings": 100, "classes_present": "copd;healthy", "accuracy": 0.8,
                   "macro_f1": 0.7, "macro_auc": 0.85, "n_windows": 300, "n_patients": 50, "note": "x"}]
                 ).to_csv(res / "table_x_external.csv", index=False)
    (res / "mcnemar.json").write_text(json.dumps({"F_vs_B3": {"b": 2, "c": 12, "n": 182, "p_value": 0.013,
                                                               "sentence": "s", "skipped": False}}))
    (res / "timing.json").write_text(json.dumps({"cpu": "x", "threads": 2, "total_ms": {"F": 120.0}}))
    (res / "sanity_check.json").write_text(json.dumps({"mean_rank_corr": 0.2, "passed": True}))
    (res / "data_summary.json").write_text(json.dumps({
        "counts_per_class_split": {c: {"train": 10, "val": 2, "test": 2} for c in
                                   ("asthma", "bronchial", "copd", "healthy", "pneumonia")},
        "total": 70, "qc_removed": 1, "patient_id": {"available": False, "coverage": 0.0, "n_ids": 0, "n_files": 70},
        "clinical": {"leakage_val_accuracy": 0.52, "leakage_passed": True, "leakage_threshold": 0.7,
                     "background_share": 0.25}}))
    (res / "run_info.json").write_text(json.dumps({"started": "t0", "finished": "t1", "seconds_per_step": {"qc": 1.5},
                                                   "steps_skipped": []}))


def test_targets_all_present_and_statuses(tmp_path):
    cfg = make_fixture_cfg(tmp_path)
    cfg.quick_mode = False
    _fake_results(cfg, good=True)
    s = S.run(cfg)
    assert set(s["targets"]) == TARGET_KEYS
    status = {k: v["status"] for k, v in s["targets"].items()}
    assert status["b3_accuracy"] == "met" and status["f_accuracy"] == "met" and status["b2_leakage"] == "met"
    assert status["f_vs_b2_risk"] == "met" and status["cv_f_sd"] == "met" and status["calibration_ece"] == "met"
    assert status["mcnemar_f_b3"] == "met" and status["sanity_rank_corr"] == "met" and status["inference_ms"] == "met"
    assert status["external_b3"] == "met" and status["external_f"] == "not run"
    assert s["leakage"]["val_accuracy"] == 0.52 and s["reproduction"]["accuracy"]["gap"] == pytest.approx(0.91 - 0.9121)
    assert s["runtimes"]["steps"] == {"qc": 1.5}
    res = cfg.resolve(cfg.paths.results)
    md = (res / "summary.md").read_text()
    assert "audio-only numbers are the headline diagnosis result" in md
    assert "clinical branch's main value is the risk tier" in md
    assert "| met |" in md and "not run" in md and "clip-level" in md and "Quick mode" not in md
    js = json.loads((res / "summary.json").read_text())
    assert set(js) >= {"quick", "targets", "leakage", "data", "caps", "runtimes", "reproduction", "box", "tables_present"}
    assert js["box"]["audio_only_b3"]["accuracy"] == 0.91 and js["tables_present"]["table_ablation_overlap"] is False


def test_not_met_and_empty_results(tmp_path):
    cfg = make_fixture_cfg(tmp_path)
    _fake_results(cfg, good=False)
    s = S.run(cfg, write=False)
    assert s["targets"]["f_accuracy"]["status"] == "not met" and s["quick"] is True
    assert "never be quoted" in S.render(s)
    empty = make_fixture_cfg(tmp_path / "empty")
    s0 = S.run(empty)
    assert all(t["status"] == "not run" for t in s0["targets"].values())
    assert (empty.resolve(empty.paths.results) / "summary.md").is_file()
