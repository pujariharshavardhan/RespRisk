#!/usr/bin/env python
"""Clip-level split control (leakage experiment), kept out of ``run_all``.

    python scripts/leakage_control.py [--exp B3] [--epochs N] [--quick]

Writes ``results/leakage_control/{asthma_split_clip.csv,table_leakage_control.csv,README.md}``.
See ``resprisk.eval.leakage_control``.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from resprisk.eval.leakage_control import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
