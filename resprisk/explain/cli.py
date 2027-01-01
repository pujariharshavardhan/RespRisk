"""Sub-command ``explain``: Grad-CAM, attention, gates, SHAP, sanity check, figure notes (spec FR-6,
contract 2.6). Owner: WP7.

Usage::

    python -m resprisk explain [--quick] [--skip-shap] [--skip-sanity] [--split test]

Runs, in order, on the trained fusion model F (``<models>/F.keras``) and the feature cache of the split:
Grad-CAM grid -> attention plot -> gate table/figure -> SHAP (global + waterfalls + B2 TreeExplainer) ->
randomisation sanity check -> ``figure_notes.md``. Every step is guarded: a missing prerequisite (trained F,
caches, clinical profiles, B2 models) is logged with the command that produces it and the step is skipped;
the notes mark skipped figures. Outputs (contract 2.6) go to ``<results>/`` (``results_quick/`` with
``--quick``): ``fig_gradcam_grid.png``, ``fig_attention.png``, ``table_gates.csv``, ``fig_gates.png``,
``fig_shap_global_<target>.png``, ``fig_shap_waterfall_<i>.png``, ``fig_shap_b2_<head>.png``,
``shap_top_features.csv``, ``sanity_check.json``, ``fig_sanity_check.png``, ``figure_notes.md``.

Python API::

    from resprisk.explain import cli as explain_cli
    results = explain_cli.run(cfg, skip_shap=False, skip_sanity=False, split="test")   # dict per step
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

log = logging.getLogger(__name__)

STEPS = ("gradcam", "attention", "gates", "shap", "sanity", "notes")


def register(subparsers) -> None:
    p = subparsers.add_parser("explain", help="Grad-CAM, attention, gates, SHAP, sanity check (WP7)")
    p.add_argument("--skip-shap", action="store_true", help="skip the SHAP step (KernelExplainer + TreeExplainer)")
    p.add_argument("--skip-sanity", action="store_true", help="skip the Grad-CAM randomisation check")
    p.add_argument("--split", default="test", help="split to explain (default: test)")


def main(cfg: Any, skip_shap: bool = False, skip_sanity: bool = False, split: str = "test", **kwargs: Any) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    results = run(cfg, skip_shap=skip_shap, skip_sanity=skip_sanity, split=split)
    done = [s for s in STEPS if results.get(s)]
    log.info("explain: finished %s in %.1f s -> %s", ", ".join(done), results["seconds"], results["out_dir"])
    return 0


def _guard(step: str, fn, *args, **kwargs) -> Optional[dict]:
    """Run one step; a missing prerequisite or failure is logged and the step returns None."""
    t0 = time.time()
    try:
        out = fn(*args, **kwargs)
    except FileNotFoundError as exc:
        log.warning("explain/%s skipped: prerequisite missing - %s", step, exc)
        return None
    except (KeyError, ValueError, ImportError) as exc:
        log.warning("explain/%s skipped: %s: %s", step, type(exc).__name__, exc)
        return None
    log.info("explain/%s done in %.1f s", step, time.time() - t0)
    return out


def run(cfg: Any, skip_shap: bool = False, skip_sanity: bool = False, split: str = "test") -> dict:
    from resprisk.explain import attention, common, gates, gradcam, notes, sanity, shap_tabular

    t_start = time.time()
    results: dict[str, Any] = {k: None for k in STEPS}
    out_dir = common.results_dir(cfg)
    results["out_dir"] = out_dir

    models = _guard("load-models", common.load_models, cfg)
    data = _guard("inputs", common.split_inputs, cfg, split, models) if models else None
    if models is None or data is None:
        log.warning("explain: nothing to do without the trained F, the %s cache and the clinical profiles "
                    "(run build-features, make-clinical and `train --exp F` first)", split)
        results["notes"] = notes.write_notes(cfg, results, out_dir / "figure_notes.md")
        results["seconds"] = time.time() - t_start
        return results
    preds = common.predict_split(cfg, models, data)
    results["models"], results["data"], results["preds"] = models, data, preds

    results["gradcam"] = _guard("gradcam", gradcam.gradcam_grid, cfg, models, data, preds, out_dir / "fig_gradcam_grid.png")
    clips = results["gradcam"]["clips"] if results["gradcam"] else common.select_clips(
        data["y"], preds["pred_disease"], int(cfg.explain.clips_per_class))
    results["attention"] = _guard("attention", attention.attention_figure, cfg, data, preds, clips, out_dir / "fig_attention.png")
    results["gates"] = _guard("gates", gates.run, cfg, data, preds, out_dir)
    if skip_shap:
        log.info("explain/shap skipped (--skip-shap)")
    else:
        results["shap"] = _guard("shap", shap_tabular.run_global, cfg, models, split, data, preds, out_dir)
    if skip_sanity:
        log.info("explain/sanity skipped (--skip-sanity)")
    else:
        results["sanity"] = _guard("sanity", sanity.run, cfg, models, data, preds, out_dir)
    results["notes"] = notes.write_notes(cfg, results, out_dir / "figure_notes.md")
    results["seconds"] = time.time() - t_start
    return results
