"""Sub-command ``train-all``: every experiment in order, skipping finished ones (spec AC-4.7). Owner: WP5.

Usage::

    python -m resprisk train-all [--quick] [--force] [--only B3,F]

Order: B1 -> B2 -> B3 -> A1 .. A4 -> A5 .. A7 -> F -> F_l05 -> F_l20 -> F_md. B1 / B2 go through
``resprisk.train.classical`` (WP4) and are skipped with a warning when that module is missing. A run is
"done" when ``<runs>/<exp>/run.json`` exists (neural) or the classical artefacts of contract 2.3 exist
(``<models>/b1_xgb.joblib`` for B1, ``<models>/b2_risk.joblib`` for B2).

``train_all(cfg, skip_done=True, only=None) -> {"ran": [...], "skipped": [...], "failed": {exp: error},
"missing_classical": [...], "seconds": float, "results": {exp: run dict}}``.
"""
from __future__ import annotations

import importlib
import logging
import time
from typing import Any, Iterable, Optional

from resprisk.train import run as run_mod

log = logging.getLogger(__name__)

ORDER: tuple[str, ...] = ("B1", "B2", "B3", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "F", "F_l05", "F_l20", "F_md")
CLASSICAL = ("B1", "B2")
CLASSICAL_ARTEFACTS = {"B1": ("b1_rf.joblib", "b1_xgb.joblib"), "B2": ("b2_disease.joblib", "b2_risk.joblib")}


def register(subparsers) -> None:
    p = subparsers.add_parser("train-all", help="train every experiment, skipping finished ones")
    p.add_argument("--force", action="store_true", help="retrain even when run.json / artefacts exist")
    p.add_argument("--only", default=None, help="comma-separated subset of ids, kept in the standard order")
    p.add_argument("--no-aug", action="store_true", help="train on the clean cache only")


def main(cfg: Any, force: bool = False, only: Optional[str] = None, no_aug: bool = False, **kwargs: Any) -> int:
    ids = [s.strip() for s in only.split(",") if s.strip()] if only else None
    result = train_all(cfg, skip_done=not force, only=ids, augment=not no_aug)
    return 1 if result["failed"] else 0


def is_done(cfg: Any, exp: str) -> bool:
    if exp in CLASSICAL:
        models = cfg.resolve(cfg.paths.models)
        if all((models / f).is_file() for f in CLASSICAL_ARTEFACTS[exp]):
            return True
    return (run_mod.run_dir(cfg, exp) / "run.json").is_file()


def train_all(cfg: Any, skip_done: bool = True, only: Optional[Iterable[str]] = None, augment: bool = True,
              stop_on_error: bool = False) -> dict:
    from resprisk.seed import seed_everything

    seed_everything(cfg)
    wanted = set(only) if only else set(ORDER)
    unknown = wanted - set(ORDER)
    if unknown:
        raise ValueError(f"unknown experiment ids {sorted(unknown)}; known: {list(ORDER)}")
    out: dict = {"ran": [], "skipped": [], "failed": {}, "missing_classical": [], "results": {}, "seconds": 0.0}
    t0 = time.time()
    for exp in ORDER:
        if exp not in wanted:
            continue
        if skip_done and is_done(cfg, exp):
            log.info("train-all: %s already done, skipping", exp)
            out["skipped"].append(exp)
            continue
        cfg_exp = run_mod.with_exp(cfg, exp)
        try:
            if exp in CLASSICAL:
                try:
                    classical = importlib.import_module("resprisk.train.classical")
                except ImportError as exc:
                    log.warning("train-all: %s skipped, resprisk.train.classical (WP4) missing: %s", exp, exc)
                    out["missing_classical"].append(exp)
                    continue
                res = classical.main(cfg_exp, exp=exp)
            else:
                res = run_mod.train(cfg_exp, augment=augment)
        except SystemExit as exc:
            log.error("train-all: %s failed: %s", exp, exc)
            out["failed"][exp] = str(exc)
            if stop_on_error:
                raise
            continue
        except Exception as exc:  # noqa: BLE001 - keep going, report at the end
            log.exception("train-all: %s failed", exp)
            out["failed"][exp] = f"{type(exc).__name__}: {exc}"
            if stop_on_error:
                raise
            continue
        out["ran"].append(exp)
        out["results"][exp] = res if isinstance(res, dict) else {"returncode": res}
    out["seconds"] = time.time() - t0
    log.info("train-all: ran %s, skipped %s, failed %s, missing classical %s in %.1fs", out["ran"], out["skipped"],
             list(out["failed"]), out["missing_classical"], out["seconds"])
    return out
