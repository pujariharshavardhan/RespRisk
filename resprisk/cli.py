"""CLI registry (build_plan sections 1.1 and 1.3). Owner: WP1.

``COMMANDS`` lists the dotted module path of every sub-command. ``python -m resprisk`` imports each
module and calls ``module.register(subparsers)``. A module implements::

    def register(subparsers):
        p = subparsers.add_parser("qc", help="quality control on the Asthma set")
        p.add_argument("--force", action="store_true")      # command-specific options only

    def main(cfg, **kwargs):          # kwargs = the command-specific options parsed above
        ...

``subparsers.add_parser`` automatically adds the global options ``--config``, ``--exp``, ``--quick``,
``--results`` and ``--seed`` and wires dispatch to ``main``; do not add them yourself. ``__main__``
builds ``cfg = resprisk.config.load(...)`` from the global options and calls
``resprisk.seed.seed_everything(cfg)`` before ``main(cfg, **kwargs)``.

A module that is missing, or whose ``register`` raises ``NotImplementedError`` (the WP1 stubs), is
listed as a placeholder that exits with status 2 until the owning WP lands.
"""
from __future__ import annotations

COMMANDS: list[str] = [
    "resprisk.data.download",
    "resprisk.data.qc",
    "resprisk.data.split",
    "resprisk.data.eda",
    "resprisk.features.cache",
    "resprisk.clinical.table",
    "resprisk.train.run",
    "resprisk.train.all",
    "resprisk.eval.run",
    "resprisk.eval.cv",
    "resprisk.eval.calibration",
    "resprisk.eval.external",
    "resprisk.explain.cli",
    "resprisk.run_all",
    "resprisk.app_cli",
]

# module path -> (sub-command name, owning WP, one-line help)
COMMAND_INFO: dict[str, tuple[str, str, str]] = {
    "resprisk.data.download": ("download", "WP2", "download the Asthma and ICBHI datasets (Kaggle API or manual steps)"),
    "resprisk.data.qc": ("qc", "WP2", "quality control: clipped and near-silent files, patient-id discovery"),
    "resprisk.data.split": ("build-split", "WP2", "grouped stratified 70/15/15 split and CV folds"),
    "resprisk.data.eda": ("eda", "WP2", "exploratory figures and eda_summary.md"),
    "resprisk.features.cache": ("build-features", "WP3", "Mel + handcrafted caches and the augmentation bank"),
    "resprisk.clinical.table": ("make-clinical", "WP4", "simulate clinical profiles, risk index, combined table"),
    "resprisk.train.run": ("train", "WP5", "train one experiment (--exp B1..F_md)"),
    "resprisk.train.all": ("train-all", "WP5", "train every experiment, skipping finished ones"),
    "resprisk.eval.run": ("evaluate", "WP6", "test-set metrics, tables, McNemar, timing"),
    "resprisk.eval.cv": ("cv", "WP6", "patient-grouped 5-fold cross-validation"),
    "resprisk.eval.calibration": ("calibrate", "WP6", "temperature scaling and reliability"),
    "resprisk.eval.external": ("external", "WP6", "external validation on ICBHI 2017"),
    "resprisk.explain.cli": ("explain", "WP7", "Grad-CAM, attention, gates, SHAP, sanity check"),
    "resprisk.run_all": ("run_all", "WP6", "run the whole pipeline end to end"),
    "resprisk.app_cli": ("app", "WP8", "serve the Flask demo app"),
}

COMMAND_NAMES: list[str] = [COMMAND_INFO[m][0] for m in COMMANDS]

GLOBAL_OPTIONS: tuple[str, ...] = ("config", "exp", "quick", "results", "seed")
