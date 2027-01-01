"""Sub-command ``run_all``: the whole pipeline end to end (spec AC-0.5, O7). Owner: WP6.

Usage::

    python -m resprisk run_all [--quick] [--skip-cv] [--skip-external] [--skip-explain] [--force]

Steps, each a module ``main(cfg, ...)`` called in-process (no subprocess), in order::

    qc -> build-split -> eda -> make-clinical -> build-features --aug -> train-all -> evaluate
    -> cv B3 -> cv F -> calibrate -> external -> evaluate --ablation -> explain -> summary

A step is **skipped when its output files exist** (``STEPS[*].outputs``; ``train-all`` and
``build-features`` also skip internally per experiment / cache hash) unless ``--force``, which re-runs
every step and passes ``force`` on to the steps that take it. ``explain`` (WP7) is imported lazily:
``resprisk.explain.cli.main(cfg)``; when the module is missing or still raises ``NotImplementedError`` the
step is skipped with a warning. ``summary`` always runs last so ``summary.md`` reflects the latest files.

``<results>/run_info.json``: ``{started, finished, seconds_total, seconds_per_step, caps, quick, tf_version,
python, steps_skipped, steps_run, steps_failed, flags}``. A failing step is logged with its traceback, recorded
in ``steps_failed`` and the chain continues with the next step whose inputs may still exist (``run_all``
returns 1 at the end). ``run_all(cfg, quick=None, skip_cv=..., ...) -> dict`` is the Python entry point.
"""
from __future__ import annotations

import importlib
import json
import logging
import platform
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

RUN_INFO = "run_info.json"


def register(subparsers) -> None:
    p = subparsers.add_parser("run_all", help="run the whole pipeline end to end")
    p.add_argument("--skip-cv", action="store_true", help="skip the cross-validation of B3 and F")
    p.add_argument("--skip-external", action="store_true", help="skip the ICBHI external test")
    p.add_argument("--skip-explain", action="store_true", help="skip the explainability step (WP7)")
    p.add_argument("--force", action="store_true", help="re-run every step even when its outputs exist")


def main(cfg: Any, skip_cv: bool = False, skip_external: bool = False, skip_explain: bool = False,
         force: bool = False, **kwargs: Any) -> int:
    from resprisk.data.card import setup_logging

    setup_logging()
    info = run_all(cfg, skip_cv=skip_cv, skip_external=skip_external, skip_explain=skip_explain, force=force)
    return 1 if info["steps_failed"] else 0


# ---------------------------------------------------------------- step table
class Step:
    def __init__(self, name: str, fn: Callable[[Any, bool], Any], outputs: Callable[[Any], list[Path]],
                 optional: bool = False):
        self.name, self.fn, self.outputs, self.optional = name, fn, outputs, optional

    def done(self, cfg: Any) -> bool:
        outs = self.outputs(cfg)
        return bool(outs) and all(Path(p).exists() for p in outs)


def _res(cfg: Any, *names: str) -> list[Path]:
    return [cfg.resolve(cfg.paths.results) / n for n in names]


def _qc(cfg, force):
    from resprisk.data import qc
    return qc.main(cfg)


def _split(cfg, force):
    from resprisk.data import split
    return split.main(cfg, force=force)


def _eda(cfg, force):
    from resprisk.data import eda
    return eda.main(cfg)


def _clinical(cfg, force):
    from resprisk.clinical import table
    return table.main(cfg, force=force)


def _features(cfg, force):
    from resprisk.features import cache
    return cache.main(cfg, aug=True, force=force)


def _features_done(cfg) -> bool:
    from resprisk.features import cache
    try:
        return cache.cache_is_valid(cfg) and cache.bank_is_valid(cfg)
    except Exception:  # noqa: BLE001 - a missing split file etc. means "not done"
        return False


def _train_all(cfg, force):
    from resprisk.train import all as train_all_mod
    return train_all_mod.main(cfg, force=force)


def _train_all_done(cfg) -> bool:
    from resprisk.train import all as train_all_mod
    return all(train_all_mod.is_done(cfg, e) for e in train_all_mod.ORDER)


def _evaluate(cfg, force):
    from resprisk.eval import run as eval_run
    return eval_run.main(cfg, force=force)


def _cv(exp: str):
    def fn(cfg, force):
        from resprisk.eval import cv
        from resprisk.train.run import with_exp
        cv.run(with_exp(cfg, exp), exp)
        return 0
    return fn


def _cv_done(exp: str):
    def done(cfg) -> bool:
        import pandas as pd
        path = cfg.resolve(cfg.paths.results) / "table_cv.csv"
        if not path.is_file():
            return False
        try:
            return bool((pd.read_csv(path)["exp"].astype(str) == exp).any())
        except Exception:  # noqa: BLE001
            return False
    return done


def _calibrate(cfg, force):
    from resprisk.eval import calibration
    return calibration.main(cfg)


def _external(cfg, force):
    from resprisk.eval import external
    return external.main(cfg)


def _ablation(cfg, force):
    from resprisk.eval import run as eval_run
    return eval_run.main(cfg, ablation=True, force=force)


class ExplainUnavailable(RuntimeError):
    pass


def _explain(cfg, force):
    try:
        module = importlib.import_module("resprisk.explain.cli")
    except ImportError as exc:
        raise ExplainUnavailable(f"resprisk.explain.cli (WP7) not importable: {exc}") from exc
    try:
        return module.main(cfg)
    except NotImplementedError as exc:
        raise ExplainUnavailable(f"resprisk.explain.cli.main not implemented yet ({exc or 'WP7'})") from exc


def _summary(cfg, force):
    from resprisk.eval import summary
    summary.run(cfg)
    return 0


def steps(cfg: Any, skip_cv: bool = False, skip_external: bool = False, skip_explain: bool = False) -> list[Step]:
    out = [
        Step("qc", _qc, lambda c: [c.resolve(c.paths.qc_removed), *_res(c, "qc_files.csv")]),
        Step("build-split", _split, lambda c: [c.resolve(c.paths.split_file), c.resolve(c.paths.cv_file)]),
        Step("eda", _eda, lambda c: [c.resolve(c.paths.eda) / "eda_summary.md"]),
        Step("make-clinical", _clinical, lambda c: [c.resolve(c.paths.clinical), c.resolve(c.paths.combined),
                                                    c.resolve(c.paths.models) / "clin_scaler.json"]),
        Step("build-features", _features, lambda c: []),
        Step("train-all", _train_all, lambda c: []),
        Step("evaluate", _evaluate, lambda c: _res(c, "table_r_reproduction.csv", "table_m_main.csv", "mcnemar.json",
                                                   "timing.json")),
    ]
    out[4].done = _features_done           # type: ignore[method-assign]
    out[5].done = _train_all_done          # type: ignore[method-assign]
    if not skip_cv:
        for exp in ("B3", "F"):
            s = Step(f"cv-{exp}", _cv(exp), lambda c: [])
            s.done = _cv_done(exp)         # type: ignore[method-assign]
            out.append(s)
    out.append(Step("calibrate", _calibrate, lambda c: _res(c, "table_calibration.csv")))
    if not skip_external:
        out.append(Step("external", _external, lambda c: _res(c, "table_x_external.csv")))
    out.append(Step("ablation", _ablation, lambda c: _res(c, "table_ablation_overlap.csv")))
    if not skip_explain:
        out.append(Step("explain", _explain, lambda c: _res(c, "figure_notes.md"), optional=True))
    out.append(Step("summary", _summary, lambda c: []))     # always runs
    return out


# ---------------------------------------------------------------- driver
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_all(cfg: Any, skip_cv: bool = False, skip_external: bool = False, skip_explain: bool = False,
            force: bool = False) -> dict:
    from resprisk.seed import seed_everything

    seed_everything(cfg)
    t_start = time.time()
    info: dict[str, Any] = {"started": _now(), "finished": None, "seconds_total": None, "seconds_per_step": {},
                            "steps_run": [], "steps_skipped": [], "steps_failed": {},
                            "flags": {"skip_cv": skip_cv, "skip_external": skip_external, "skip_explain": skip_explain,
                                      "force": force},
                            "quick": bool(getattr(cfg, "quick_mode", False)), "python": platform.python_version(),
                            "tf_version": None, "results": str(cfg.resolve(cfg.paths.results)),
                            "caps": {"threads": int(cfg.cpu.threads), "max_epochs": cfg.cpu.max_epochs,
                                     "steps_per_epoch": cfg.cpu.steps_per_epoch,
                                     "cv_max_epochs": int(cfg.cpu.cv_max_epochs),
                                     "quick_epochs": int(cfg.quick.epochs), "quick_cv_folds": int(cfg.quick.cv_folds),
                                     "quick_max_clips_per_class": int(cfg.quick.max_clips_per_class)}}
    try:
        import tensorflow as tf
        info["tf_version"] = tf.__version__
    except ImportError:  # pragma: no cover
        pass
    res = cfg.resolve(cfg.paths.results)
    res.mkdir(parents=True, exist_ok=True)
    for step in steps(cfg, skip_cv, skip_external, skip_explain):
        if not force and step.done(cfg):
            log.info("run_all: %s skipped (outputs present)", step.name)
            info["steps_skipped"].append(step.name)
            continue
        log.info("run_all: %s ...", step.name)
        t0 = time.time()
        try:
            rc = step.fn(cfg, force)
            if isinstance(rc, int) and rc != 0:
                raise RuntimeError(f"step returned status {rc}")
            info["steps_run"].append(step.name)
        except ExplainUnavailable as exc:
            log.warning("run_all: %s skipped: %s", step.name, exc)
            info["steps_skipped"].append(step.name)
            info["explain_unavailable"] = str(exc)
        except SystemExit as exc:
            log.error("run_all: %s failed: %s", step.name, exc)
            info["steps_failed"][step.name] = str(exc)
        except Exception as exc:  # noqa: BLE001 - record and continue
            log.error("run_all: %s failed: %s\n%s", step.name, exc, traceback.format_exc())
            info["steps_failed"][step.name] = f"{type(exc).__name__}: {exc}"
        info["seconds_per_step"][step.name] = round(time.time() - t0, 2)
        _write_info(res, info)
    info["finished"] = _now()
    info["seconds_total"] = round(time.time() - t_start, 2)
    _write_info(res, info)
    log.info("run_all: done in %.1fs; ran %s, skipped %s, failed %s", info["seconds_total"], info["steps_run"],
             info["steps_skipped"], list(info["steps_failed"]))
    return info


def _write_info(res: Path, info: dict) -> None:
    (res / RUN_INFO).write_text(json.dumps(info, indent=1, default=str) + "\n", encoding="utf-8")


__all__ = ["run_all", "steps", "Step", "RUN_INFO"]
