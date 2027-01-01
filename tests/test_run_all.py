"""WP6: run_all chain (AC-0.5): step order, skip-if-present, run_info.json, explain absent; slow end-to-end run."""
from __future__ import annotations

import json
import sys
import time
import types

import pytest

from resprisk import run_all as RA
from tests.conftest import make_fixture_cfg

EXPECTED_ORDER = ["qc", "build-split", "eda", "make-clinical", "build-features", "train-all", "evaluate", "cv-B3",
                  "cv-F", "calibrate", "external", "ablation", "explain", "summary"]


def test_step_order_and_flags(tmp_path):
    cfg = make_fixture_cfg(tmp_path)
    assert [s.name for s in RA.steps(cfg)] == EXPECTED_ORDER
    names = [s.name for s in RA.steps(cfg, skip_cv=True, skip_external=True, skip_explain=True)]
    assert "cv-F" not in names and "external" not in names and "explain" not in names and names[-1] == "summary"


def _patch_steps(monkeypatch, calls, fail=None):
    """Replace every step function with a stub that records the call and creates the step's outputs."""
    real_steps = RA.steps
    ever: set = set()

    def fake_steps(cfg, *a, **k):
        out = real_steps(cfg, *a, **k)
        for s in out:
            def fn(c, force, _s=s):
                calls.append(_s.name)
                ever.add(_s.name)
                if fail == _s.name:
                    raise RuntimeError("boom")
                for p in _s.outputs(c):
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text("x")
                return 0
            s.fn = fn
            if s.name in ("build-features", "train-all", "cv-B3", "cv-F"):
                s.done = (lambda c, _n=s.name: _n in ever)        # type: ignore[method-assign]
        return out

    monkeypatch.setattr(RA, "steps", fake_steps)


def test_skip_if_present_and_run_info(tmp_path, monkeypatch):
    cfg = make_fixture_cfg(tmp_path)
    calls: list = []
    _patch_steps(monkeypatch, calls)
    info = RA.run_all(cfg, skip_explain=True)
    assert calls == [n for n in EXPECTED_ORDER if n != "explain"]
    assert info["steps_run"] == calls and info["steps_skipped"] == [] and info["steps_failed"] == {}
    assert {"started", "finished", "seconds_per_step", "caps", "quick", "tf_version", "python", "steps_skipped"} <= set(info)
    assert info["quick"] is True and set(info["seconds_per_step"]) == set(calls)
    assert info["caps"]["cv_max_epochs"] == cfg.cpu.cv_max_epochs and info["caps"]["threads"] == cfg.cpu.threads
    saved = json.loads((cfg.resolve(cfg.paths.results) / RA.RUN_INFO).read_text())
    assert saved["finished"] == info["finished"] and saved["seconds_total"] >= 0
    # second run: everything with outputs is skipped; summary always runs
    calls.clear()
    info2 = RA.run_all(cfg, skip_explain=True)
    assert calls == ["summary"]
    assert set(info2["steps_skipped"]) == set(EXPECTED_ORDER) - {"explain", "summary"}
    # --force re-runs everything
    calls.clear()
    RA.run_all(cfg, skip_explain=True, force=True)
    assert calls == [n for n in EXPECTED_ORDER if n != "explain"]


def test_failed_step_is_recorded_and_chain_continues(tmp_path, monkeypatch):
    cfg = make_fixture_cfg(tmp_path)
    calls: list = []
    _patch_steps(monkeypatch, calls, fail="evaluate")
    info = RA.run_all(cfg, skip_explain=True)
    assert "evaluate" in info["steps_failed"] and "boom" in info["steps_failed"]["evaluate"]
    assert "summary" in calls and calls[-1] == "summary"
    assert RA.main(cfg, skip_explain=True) == 1


def test_explain_missing_is_skipped_with_warning(tmp_path, monkeypatch, caplog):
    cfg = make_fixture_cfg(tmp_path)
    stub = types.ModuleType("resprisk.explain.cli")

    def main(cfg, **kw):
        raise NotImplementedError("WP7")

    stub.main = main
    monkeypatch.setitem(sys.modules, "resprisk.explain.cli", stub)
    with caplog.at_level("WARNING"):
        with pytest.raises(RA.ExplainUnavailable):
            RA._explain(cfg, False)
    calls: list = []
    _patch_steps(monkeypatch, calls)
    real = RA.steps

    def with_real_explain(c, *a, **k):
        out = real(c, *a, **k)
        for s in out:
            if s.name == "explain":
                s.fn = RA._explain
        return out

    monkeypatch.setattr(RA, "steps", with_real_explain)
    with caplog.at_level("WARNING"):
        info = RA.run_all(cfg)
    assert "explain" in info["steps_skipped"] and "explain" not in info["steps_failed"]
    assert "not implemented" in info["explain_unavailable"]
    assert any("explain skipped" in r.message for r in caplog.records)
    assert calls[-1] == "summary"


def test_cli_registered():
    from resprisk.__main__ import build_parser

    args = build_parser(warn=False).parse_args(["run_all", "--quick", "--skip-cv", "--force"])
    assert args._module == "resprisk.run_all" and args.skip_cv and args.force and args.quick


@pytest.mark.slow
def test_run_all_quick_end_to_end(tmp_path):
    """`run_all --quick` from an empty results dir on the fixture set; must finish well under 15 minutes."""
    import pandas as pd

    cfg = make_fixture_cfg(tmp_path)
    t0 = time.time()
    info = RA.run_all(cfg)
    seconds = time.time() - t0
    assert info["steps_failed"] == {}, info["steps_failed"]
    assert seconds < 15 * 60
    res = cfg.resolve(cfg.paths.results)
    for name in ("table_r_reproduction.csv", "table_m_main.csv", "table_cv.csv", "table_calibration.csv",
                 "table_x_external.csv", "table_ablation_overlap.csv", "mcnemar.json", "timing.json", "summary.md",
                 "summary.json", "run_info.json", "data_summary.json", "fig_cm_F_disease.png", "fig_roc_B3_disease.png",
                 "fig_reliability_F_risk.png", "per_class_external_F.csv"):
        assert (res / name).is_file(), name
    m = pd.read_csv(res / "table_m_main.csv")
    assert list(m["exp"]) == ["B2", "B3", "A5", "A6", "A7", "F", "F_l05", "F_l20", "F_md"]
    r = pd.read_csv(res / "table_r_reproduction.csv")
    assert set(r.loc[r["source"] == "ours", "exp"]) == {"B1_rf", "B1_xgb", "B3", "A1", "A2", "A3", "A4"}
    cv = pd.read_csv(res / "table_cv.csv")
    assert set(cv["exp"]) == {"B3", "F"}
    assert (res / "preds" / "F_test.npz").is_file() and (res / "preds" / "F_external.npz").is_file()
    assert "explain" in info["steps_run"] or "explain" in info["steps_skipped"]
    # a second call skips every step but summary
    info2 = RA.run_all(cfg)
    assert info2["steps_run"] == ["summary"]
