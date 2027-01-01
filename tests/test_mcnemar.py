"""WP6: McNemar's exact test vs scipy binomtest and hand counts (AC-5.3)."""
from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.stats import binomtest

from resprisk.eval import mcnemar
from tests.conftest import make_fixture_cfg
from tests.wp6_support import write_preds


def _onehot(pred, k=5):
    p = np.full((len(pred), k), 0.05, np.float32)
    p[np.arange(len(pred)), pred] = 0.8
    return p


def test_exact_test_matches_binomtest():
    for b, c in ((3, 0), (5, 2), (10, 10), (0, 7), (1, 1)):
        assert mcnemar.exact_test(b, c) == pytest.approx(binomtest(min(b, c), b + c, 0.5).pvalue)
    assert mcnemar.exact_test(0, 0) == 1.0


def test_discordant_counts_and_run(tmp_path, caplog):
    cfg = make_fixture_cfg(tmp_path)
    y = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    pred_f = y.copy()
    pred_f[[0, 1]] = 4            # F wrong on 2 clips
    pred_b3 = y.copy()
    pred_b3[[1, 2, 3, 4, 5]] = 1  # B3 wrong on 5 clips (idx 1 wrong for both; 1 is y=1 -> pred 1 right!)
    pred_b3[1] = 3                # make idx 1 wrong for B3 too
    b, c = mcnemar.discordant(y, _onehot(pred_f), _onehot(pred_b3))
    # b = B3 right & F wrong: idx 0 -> 1 ; c = F right & B3 wrong: idx 2,3,4,5 -> 4
    assert (b, c) == (1, 4)
    write_preds(cfg, "F", y, _onehot(pred_f))
    write_preds(cfg, "B3", y, _onehot(pred_b3))
    with caplog.at_level("WARNING"):
        out = mcnemar.run(cfg)
    assert set(out) == {"F_vs_B3", "F_vs_A7", "F_vs_A5"}
    r = out["F_vs_B3"]
    assert (r["b"], r["c"], r["n"]) == (1, 4, 10) and not r["skipped"]
    assert r["p_value"] == pytest.approx(binomtest(1, 5, 0.5).pvalue)
    assert "F vs B3" in r["sentence"] and "p = " in r["sentence"]
    assert out["F_vs_A7"]["skipped"] and "A7" in out["F_vs_A7"]["reason"]
    saved = json.loads((cfg.resolve(cfg.paths.results) / "mcnemar.json").read_text())
    assert saved["F_vs_B3"]["p_value"] == pytest.approx(r["p_value"])


def test_mismatched_rows_are_skipped(tmp_path):
    cfg = make_fixture_cfg(tmp_path)
    y = np.array([0, 1, 2])
    write_preds(cfg, "F", y, _onehot(y), filepaths=["a", "b", "c"])
    write_preds(cfg, "B3", y, _onehot(y), filepaths=["a", "b", "x"])
    out = mcnemar.run(cfg, pairs=[["F", "B3"]], write=False)
    assert out["F_vs_B3"]["skipped"] and "rows differ" in out["F_vs_B3"]["reason"]
