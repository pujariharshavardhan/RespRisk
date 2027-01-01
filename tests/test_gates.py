"""WP7: gate-share table and figure (AC-6.3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from resprisk.explain import common, gates
from tests.wp7_support import f_cfg, fresh_f, synthetic_data


def test_gate_table_rows_and_sums():
    rng = np.random.default_rng(0)
    g = rng.dirichlet(np.ones(3), size=20)
    y = np.arange(20) % 5
    pred_risk = np.arange(20) % 3
    table = gates.gate_table(g, y, pred_risk)
    assert table.columns.tolist()[:5] == gates.COLUMNS
    kinds = table["kind"].tolist()
    assert kinds.count("true_disease") == 5 and kinds.count("pred_risk") == 3 and kinds.count("all") == 1
    sums = table[["audio", "hand", "clin"]].sum(axis=1).to_numpy()
    np.testing.assert_allclose(sums, 1.0, atol=1e-6)
    asthma = table[(table["kind"] == "true_disease") & (table["group"] == "Asthma")].iloc[0]
    np.testing.assert_allclose(asthma[["audio", "hand", "clin"]].to_numpy(dtype=float), g[y == 0].mean(axis=0), atol=1e-6)
    assert int(asthma["n"]) == 4
    # risk absent -> only disease + all rows; a class absent from the split is left out
    table2 = gates.gate_table(g[:4], y[:4], None)
    assert set(table2["kind"]) == {"true_disease", "all"} and len(table2) == 5


def test_gates_run_writes_csv_and_png(fixture_base, tmp_path):
    cfg = f_cfg(fixture_base, "F")
    models = fresh_f(cfg, seed=4)
    data = synthetic_data(cfg, n=10, seed=6)
    preds = common.predict_split(cfg, models, data)
    out = gates.run(cfg, data, preds, tmp_path)
    assert (tmp_path / "table_gates.csv").is_file() and (tmp_path / "fig_gates.png").is_file()
    df = pd.read_csv(tmp_path / "table_gates.csv")
    assert df.columns.tolist() == gates.COLUMNS
    np.testing.assert_allclose(df[["audio", "hand", "clin"]].sum(axis=1), 1.0, atol=1e-3)
    assert set(out["overall"]) == {"audio", "hand", "clin"}
    out_md = gates.run(cfg, data, preds, tmp_path, exp="F_md")       # other experiments get a suffix
    assert out_md["csv"] == tmp_path / "table_gates_F_md.csv" and (tmp_path / "fig_gates_F_md.png").is_file()


def test_gates_run_without_gate_output(fixture_base, tmp_path):
    cfg = f_cfg(fixture_base, "F")
    data = synthetic_data(cfg, n=3)
    with pytest.raises(ValueError):
        gates.run(cfg, data, {"gate": None, "pred_risk": None}, tmp_path)
