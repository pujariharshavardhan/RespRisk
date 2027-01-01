"""Sub-command ``download``: fetch / check the Asthma and ICBHI datasets (spec AC-1.1, AC-1.3). Owner: WP2.

    python -m resprisk download [--asthma] [--icbhi] [--wait] [--icbhi-source kaggle|official|auto]

Thin wrapper over ``scripts/download_asthma.py`` and ``scripts/download_icbhi.py`` (neither flag = both),
writing to ``cfg.paths.asthma_raw`` / ``cfg.paths.icbhi``. Uses the Kaggle API when ``kaggle.json``
(or ``KAGGLE_USERNAME``/``KAGGLE_KEY``) is present, otherwise prints the manual steps. The tests never
download anything.
"""
from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def load_script(cfg, name: str):
    path = Path(cfg.root) / "scripts" / f"{name}.py"
    if not path.is_file():
        from resprisk.config import REPO_ROOT
        path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"resprisk_scripts_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def register(subparsers):
    p = subparsers.add_parser("download", help="download the Asthma and ICBHI datasets (Kaggle API or manual steps)")
    p.add_argument("--asthma", action="store_true", help="Asthma Detection Dataset v2 only")
    p.add_argument("--icbhi", action="store_true", help="ICBHI 2017 only")
    p.add_argument("--wait", action="store_true", help="wait for a manual download (press Enter)")
    p.add_argument("--icbhi-source", choices=["auto", "kaggle", "official"], default="auto")


def main(cfg, asthma: bool = False, icbhi: bool = False, wait: bool = False, icbhi_source: str = "auto", **kwargs):
    both = not asthma and not icbhi
    status = 0
    wait_args = ["--wait"] if wait else ["--no-wait"]
    if asthma or both:
        mod = load_script(cfg, "download_asthma")
        status |= int(mod.main(["--out", str(cfg.resolve(cfg.paths.asthma_raw))] + wait_args) or 0)
    if icbhi or both:
        mod = load_script(cfg, "download_icbhi")
        status |= int(mod.main(["--out", str(cfg.resolve(cfg.paths.icbhi)), "--source", icbhi_source] + wait_args) or 0)
    return status
