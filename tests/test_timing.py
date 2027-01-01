"""WP6: inference timing keys (AC-5.8)."""
from __future__ import annotations

import json

import pytest

from resprisk.eval import timing
from tests.conftest import make_fixture_cfg
from tests.wp6_support import prepare_env


@pytest.fixture(scope="module")
def env(fixture_base):
    cfg = make_fixture_cfg(fixture_base)
    prepare_env(cfg, neural=("B3", "F"), external=False)
    cfg.eval.timing_runs = 3
    cfg.eval.timing_warmup = 1
    return cfg


def test_timing_keys_and_file(env):
    out = timing.run(env)
    assert {"cpu", "threads", "tf_version", "python", "runs", "warmup", "clip", "features", "models", "total_ms"} <= set(out)
    assert out["runs"] == 3 and out["warmup"] == 1 and out["threads"] == env.cpu.threads
    assert isinstance(out["cpu"], str) and out["cpu"]
    assert out["features"]["runs"] == 3 and out["features"]["mean_ms"] > 0 and out["features"]["sd_ms"] >= 0
    assert set(out["models"]) == {"B3", "F"}
    assert out["models"]["F"]["inputs"] == ["mel", "hand", "clin"] and out["models"]["B3"]["inputs"] == ["mel", "hand"]
    for exp in ("B3", "F"):
        assert out["total_ms"][exp] == pytest.approx(out["features"]["mean_ms"] + out["models"][exp]["mean_ms"])
    saved = json.loads((env.resolve(env.paths.results) / "timing.json").read_text())
    assert saved["models"]["F"]["mean_ms"] == pytest.approx(out["models"]["F"]["mean_ms"])


def test_untrained_model_is_skipped(env, caplog):
    with caplog.at_level("INFO"):
        out = timing.run(env, exps=("B3", "A7"), write=False)
    assert set(out["models"]) == {"B3"}
    assert any("A7" in r.message for r in caplog.records)
