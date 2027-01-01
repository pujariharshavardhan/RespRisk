"""McNemar's exact test between experiments on the disease head (spec AC-5.3). Owner: WP6. No TF import.

::

    python -m resprisk evaluate            # calls run(cfg) after the tables
    from resprisk.eval import mcnemar
    mcnemar.run(cfg) -> {pair_key: {b, c, p_value, n, sentence, ...}}   # writes <results>/mcnemar.json

Pairs come from ``cfg.eval.mcnemar_pairs`` (``[[F, B3], [F, A7], [F, A5]]``); the key is ``"F_vs_B3"``.
For a pair ``(X, Y)`` read from ``<preds>/X_test.npz`` and ``<preds>/Y_test.npz`` (same rows, checked by
``filepaths``): ``b`` = Y right and X wrong, ``c`` = X right and Y wrong, exact two-sided binomial p-value
``scipy.stats.binomtest(min(b, c), b + c, 0.5)`` (p = 1 when ``b + c = 0``). A pair whose preds file is
missing is recorded with ``"skipped"`` and a reason, never faked.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Optional

import numpy as np
from scipy.stats import binomtest

from resprisk.eval import predict as pred_mod

log = logging.getLogger(__name__)

FILE = "mcnemar.json"


def exact_test(b: int, c: int) -> float:
    """Two-sided exact binomial p-value for discordant counts ``b`` and ``c``."""
    b, c = int(b), int(c)
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)


def discordant(y: np.ndarray, p_x: np.ndarray, p_y: np.ndarray) -> tuple[int, int]:
    """``(b, c)``: b = Y right & X wrong, c = X right & Y wrong."""
    y = np.asarray(y).reshape(-1)
    right_x = np.asarray(p_x).argmax(axis=1) == y
    right_y = np.asarray(p_y).argmax(axis=1) == y
    return int((right_y & ~right_x).sum()), int((right_x & ~right_y).sum())


def sentence(x: str, y: str, b: int, c: int, p: float, n: int) -> str:
    better = x if c > b else (y if b > c else None)
    verdict = ("significant at the 5 % level" if p < 0.05 else "not significant at the 5 % level")
    who = f"{better} is right more often on the discordant clips" if better else "the two models tie on the discordant clips"
    return (f"McNemar's exact test, {x} vs {y} on the disease head ({n} test clips): {y} right and {x} wrong on "
            f"b = {b} clips, {x} right and {y} wrong on c = {c} clips, two-sided p = {p:.4f} ({verdict}; {who}).")


def compare(cfg: Any, x: str, y: str, head: str = "disease") -> dict:
    px, py = pred_mod.load_preds(cfg, x), pred_mod.load_preds(cfg, y)
    if px is None or py is None:
        missing = [e for e, pr in ((x, px), (y, py)) if pr is None]
        return {"skipped": True, "reason": f"preds missing for {missing}", "x": x, "y": y}
    if not (pred_mod.has_head(px, head) and pred_mod.has_head(py, head)):
        return {"skipped": True, "reason": f"head {head} absent in {x} or {y}", "x": x, "y": y}
    if len(px["filepaths"]) != len(py["filepaths"]) or not np.array_equal(px["filepaths"], py["filepaths"]):
        return {"skipped": True, "reason": "test rows differ between the two preds files", "x": x, "y": y}
    yy = px[f"y_{head}"]
    b, c = discordant(yy, px[f"p_{head}"], py[f"p_{head}"])
    p = exact_test(b, c)
    n = int(len(yy))
    return {"x": x, "y": y, "head": head, "b": b, "c": c, "n": n, "p_value": p,
            "accuracy_x": float((px[f"p_{head}"].argmax(1) == yy).mean()),
            "accuracy_y": float((py[f"p_{head}"].argmax(1) == yy).mean()),
            "sentence": sentence(x, y, b, c, p, n), "skipped": False}


def run(cfg: Any, pairs: Optional[list] = None, write: bool = True) -> dict:
    pairs = pairs if pairs is not None else [list(p) for p in cfg.eval.mcnemar_pairs]
    out = {}
    for x, y in pairs:
        key = f"{x}_vs_{y}"
        out[key] = compare(cfg, str(x), str(y))
        if out[key].get("skipped"):
            log.warning("mcnemar %s skipped: %s", key, out[key]["reason"])
        else:
            log.info("mcnemar %s: b=%d c=%d p=%.4f", key, out[key]["b"], out[key]["c"], out[key]["p_value"])
    if write:
        path = cfg.resolve(cfg.paths.results) / FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out
