"""WP4: leakage guard (spec AC-3.6)."""
from __future__ import annotations

import json
import shutil

import pytest

from resprisk import config
from resprisk.clinical import leakage, table
from resprisk.config import deep_merge
from tests.conftest import REPO_ROOT, fixture_overrides

TIGHT = {"clinical": {"background_share": 0.0,
                      "age": {k: [m, 0.1] for k, m in
                              {"healthy": 35, "asthma": 30, "bronchial": 45, "pneumonia": 55, "copd": 65}.items()},
                      "spo2": {k: [m, 0.1] for k, m in
                               {"healthy": 97.5, "asthma": 95.5, "bronchial": 95.5, "pneumonia": 92.5,
                                "copd": 92.0}.items()}}}


def test_guard_passes_on_defaults(fixture_cfg, fixture_combined):
    r = leakage.check(fixture_cfg, fixture_combined)
    assert set(r) >= {"val_accuracy", "passed", "threshold"}
    assert r["threshold"] == fixture_cfg.clinical.leakage_max_val_accuracy
    assert r["passed"] and 0.0 <= r["val_accuracy"] <= r["threshold"]


@pytest.fixture
def tight_cfg(tmp_path, fixture_cfg, fixture_split):
    (tmp_path / "data" / "splits").mkdir(parents=True)
    shutil.copy2(fixture_cfg.resolve(fixture_cfg.paths.split_file), tmp_path / "data" / "splits" / "asthma_split.csv")
    return config.load(REPO_ROOT / "config.yaml", quick=True, overrides=deep_merge(fixture_overrides(tmp_path), TIGHT))


def test_guard_fails_on_tight_profiles(tight_cfg):
    t = table.fresh_tables(tight_cfg)
    r = leakage.check(tight_cfg, t["combined"])
    assert not r["passed"] and r["val_accuracy"] > 0.70


def test_make_clinical_exits_without_writing(tight_cfg):
    with pytest.raises(SystemExit) as exc:
        table.build_combined(tight_cfg, force=True)
    msg = str(exc.value.code)
    assert "background_share" in msg and "0.70" in msg
    assert not tight_cfg.resolve(tight_cfg.paths.combined).exists()
    assert not tight_cfg.resolve(tight_cfg.paths.clinical).exists()
    summary = json.loads((tight_cfg.resolve(tight_cfg.paths.results) / "data_summary.json").read_text())
    assert summary["clinical"]["leakage_passed"] is False
