"""WP5: train-all ordering, skipping and the classical dispatch (AC-4.7)."""
from __future__ import annotations

import json
import sys
import types

import pytest

from resprisk import config
from resprisk.train import all as train_all_mod
from resprisk.train import run as train_run
from tests.conftest import REPO_ROOT, fixture_overrides
from tests.test_train import random_overrides
from tests.wp3_support import ensure_cache


def _cfg(base, exp=None):
    return config.load(REPO_ROOT / "config.yaml", exp=exp, quick=True, overrides=fixture_overrides(base))


def _fake_classical(calls: list, cfg_models_dir):
    """Stand-in for WP4's resprisk.train.classical: records the call and writes the contract-2.3 artefacts."""
    mod = types.ModuleType("resprisk.train.classical")

    def main(cfg, exp=None, **kwargs):
        calls.append(exp)
        models = cfg.resolve(cfg.paths.models)
        models.mkdir(parents=True, exist_ok=True)
        for name in train_all_mod.CLASSICAL_ARTEFACTS[exp]:
            (models / name).write_bytes(b"")
        return {"exp": exp, "fake": True}

    mod.main = main
    return mod


def _install_fake(monkeypatch, module):
    """Replace resprisk.train.classical both in sys.modules and as the package attribute (WP4 may be present)."""
    import resprisk.train as train_pkg

    monkeypatch.setitem(sys.modules, "resprisk.train.classical", module)
    if module is None:
        monkeypatch.delattr(train_pkg, "classical", raising=False)
    else:
        monkeypatch.setattr(train_pkg, "classical", module, raising=False)


def test_order_and_is_done(tmp_path):
    assert train_all_mod.ORDER == ("B1", "B2", "B3", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "F", "F_l05", "F_l20", "F_md")
    cfg = _cfg(tmp_path)
    assert not train_all_mod.is_done(cfg, "B3") and not train_all_mod.is_done(cfg, "B1")
    rd = train_run.run_dir(cfg, "B3")
    rd.mkdir(parents=True)
    (rd / "run.json").write_text("{}")
    assert train_all_mod.is_done(cfg, "B3")
    models = cfg.resolve(cfg.paths.models)
    models.mkdir(parents=True, exist_ok=True)
    for name in train_all_mod.CLASSICAL_ARTEFACTS["B1"]:
        (models / name).write_bytes(b"")
    assert train_all_mod.is_done(cfg, "B1")
    with pytest.raises(ValueError):
        train_all_mod.train_all(cfg, only=["ZZ"])


def test_missing_classical_is_skipped_with_warning(tmp_path, monkeypatch, caplog):
    cfg = _cfg(tmp_path)
    _install_fake(monkeypatch, None)                                       # import -> ImportError
    with caplog.at_level("WARNING"):
        out = train_all_mod.train_all(cfg, only=["B1", "B2"])
    assert out["missing_classical"] == ["B1", "B2"] and out["ran"] == [] and not out["failed"]
    assert any("classical" in r.message for r in caplog.records)


def test_classical_dispatch_and_cli_only(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    calls: list = []
    _install_fake(monkeypatch, _fake_classical(calls, None))
    assert train_all_mod.main(cfg, only="B2,B1") == 0
    assert calls == ["B1", "B2"]                                          # standard order, not the --only order
    out = train_all_mod.train_all(cfg, only=["B1", "B2"])
    assert out["skipped"] == ["B1", "B2"] and calls == ["B1", "B2"]       # artefacts exist -> skipped
    out = train_all_mod.train_all(cfg, only=["B1"], skip_done=False)
    assert out["ran"] == ["B1"] and calls == ["B1", "B2", "B1"]
    # `train --exp B1` goes through the same module
    assert train_run.main(_cfg(tmp_path, "B1")) == 0 and calls[-1] == "B1"


@pytest.mark.slow
def test_train_all_quick_runs_then_skips(tmp_path, monkeypatch):
    base = tmp_path
    cfg = _cfg(base)
    ensure_cache(cfg, aug=True)
    cfg.quick.epochs = 1                                                   # keep the 11 neural runs short
    calls: list = []
    monkeypatch.setitem(sys.modules, "resprisk.train.classical", _fake_classical(calls, None))
    clin, risk = random_overrides(cfg)
    monkeypatch.setattr(train_run, "clinical_arrays",
                        lambda c, splits, need_clin, need_risk, co=None, ro=None, _f=train_run.clinical_arrays:
                        _f(c, splits, need_clin, need_risk, co or clin, ro or risk))
    out = train_all_mod.train_all(cfg)
    assert not out["failed"], out["failed"]
    assert out["ran"] == list(train_all_mod.ORDER) and calls == ["B1", "B2"]
    for exp in train_all_mod.ORDER[2:]:
        run = json.loads((train_run.run_dir(cfg, exp) / "run.json").read_text())
        assert run["exp"] == exp and run["epochs_run"] == 1
        assert train_run.model_path(cfg, exp).is_file()
    again = train_all_mod.train_all(cfg)
    assert again["ran"] == [] and again["skipped"] == list(train_all_mod.ORDER) and calls == ["B1", "B2"]
    forced = train_all_mod.train_all(cfg, skip_done=False, only=["A2"])
    assert forced["ran"] == ["A2"]
