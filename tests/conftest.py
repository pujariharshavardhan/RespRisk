"""Shared pytest fixtures (build_plan section 1.1). Owner: WP1.

* ``fixture_cfg``  - Config pointed at the synthetic fixture datasets (``tests/fixtures/audio``), every
  writable path (splits, clinical/combined tables, cache, aug bank, results, models, preds, runs, eda,
  app db) under one session-scoped tmp directory, ``quick=True``. A fresh Config object per test
  (mutating it does not leak), but the directories are shared within the session so expensive
  artefacts (split, caches) are built once.
* ``fixture_split``    - lazily calls ``resprisk.data.split.build_split`` (WP2); skips until it exists.
* ``fixture_combined`` - lazily calls ``resprisk.clinical.table.build_combined`` (WP4); skips until it exists.
* ``tmp_repo``     - an empty repo-like tmp dir (config.yaml + configs/ copied, data/ and results/
  created), with the working directory changed into it.
"""
from __future__ import annotations

import importlib
import shutil
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_AUDIO = REPO_ROOT / "tests" / "fixtures" / "audio"
FIXTURE_ASTHMA = "tests/fixtures/audio/asthma"
FIXTURE_ICBHI = "tests/fixtures/audio/icbhi"


def fixture_overrides(base: Path) -> dict:
    """Overrides used by ``fixture_cfg``; reusable by tests that need their own isolated dirs."""
    base = Path(base)
    results = base / "results_quick"
    return {
        "paths": {
            "asthma_raw": FIXTURE_ASTHMA,
            "icbhi": FIXTURE_ICBHI,
            "splits": (base / "data" / "splits").as_posix(),
            "split_file": (base / "data" / "splits" / "asthma_split.csv").as_posix(),
            "cv_file": (base / "data" / "splits" / "cv_folds.csv").as_posix(),
            "qc_removed": (base / "data" / "qc_removed.csv").as_posix(),
            "clinical": (base / "data" / "clinical.csv").as_posix(),
            "combined": (base / "data" / "combined.csv").as_posix(),
            "cache": (base / "data" / "cache_quick").as_posix(),
            "aug_bank": (base / "data" / "aug_bank_quick").as_posix(),
            "results": results.as_posix(),
            "models": (results / "models").as_posix(),
            "preds": (results / "preds").as_posix(),
            "runs": (results / "runs").as_posix(),
            "eda": (results / "eda").as_posix(),
            "app_db": (base / "app" / "predictions.db").as_posix(),
        }
    }


def make_fixture_cfg(base: Path, exp: str | None = None):
    from resprisk import config

    base = Path(base)
    for sub in ("data/splits", "results_quick", "app"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    return config.load(REPO_ROOT / "config.yaml", exp=exp, quick=True, overrides=fixture_overrides(base))


@pytest.fixture(scope="session")
def fixture_base(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("resprisk_fixture")


@pytest.fixture
def fixture_cfg(fixture_base):
    return make_fixture_cfg(fixture_base)


def _lazy_call(module_name: str, func_name: str, *args, **kwargs):
    try:
        module = importlib.import_module(module_name)
        func = getattr(module, func_name)
    except (ImportError, AttributeError) as exc:
        pytest.skip(f"{module_name}.{func_name} not available yet: {exc}")
    try:
        return func(*args, **kwargs)
    except NotImplementedError as exc:
        pytest.skip(f"{module_name}.{func_name} not implemented yet ({exc})")


@pytest.fixture(scope="session")
def fixture_split(fixture_base):
    """Split DataFrame (contract 2.1) built from the fixture Asthma set; skips until WP2 lands."""
    cfg = make_fixture_cfg(fixture_base)
    return _lazy_call("resprisk.data.split", "build_split", cfg, force=True)


@pytest.fixture(scope="session")
def fixture_combined(fixture_base, fixture_split):
    """Combined table (contract 2.3) on the fixture split; skips until WP4 lands."""
    cfg = make_fixture_cfg(fixture_base)
    return _lazy_call("resprisk.clinical.table", "build_combined", cfg, force=True)


@pytest.fixture
def tmp_repo(tmp_path, monkeypatch) -> Path:
    shutil.copy2(REPO_ROOT / "config.yaml", tmp_path / "config.yaml")
    shutil.copytree(REPO_ROOT / "configs", tmp_path / "configs")
    (tmp_path / "data").mkdir()
    (tmp_path / "results").mkdir()
    monkeypatch.chdir(tmp_path)
    return tmp_path
