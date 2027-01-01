"""WP6: evaluate -> preds files, Table R / M, per-class tables, figures; later statistics from preds/ alone (AC-5.1)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from resprisk.data.labels import NUM_DISEASE, NUM_RISK
from resprisk.eval import predict as pred_mod
from resprisk.eval import run as ev
from tests.conftest import make_fixture_cfg
from tests.wp6_support import prepare_env


@pytest.fixture(scope="module")
def env(fixture_base):
    cfg = make_fixture_cfg(fixture_base)
    prepare_env(cfg, neural=("B3", "F", "A2"))
    out = ev.evaluate(cfg, force=True, timing=False)
    return cfg, out


def test_available_and_preds_contract(env):
    cfg, out = env
    avail = ev.available_experiments(cfg)
    assert {"B1_rf", "B1_xgb", "B2", "B3", "F", "A2"} <= set(avail)
    for exp in ("B3", "F", "A2", "B1_rf"):
        p = pred_mod.load_preds(cfg, exp)
        assert p is not None, exp
        assert set(pred_mod.PRED_KEYS) <= set(p)
        n = len(p["y_disease"])
        assert p["y_disease"].dtype == np.int32 and p["p_disease"].shape == (n, NUM_DISEASE)
        assert p["p_disease"].dtype == np.float32 and np.allclose(p["p_disease"].sum(axis=1), 1, atol=1e-4)
        assert p["y_risk"].shape == (n,) and p["y_risk"].dtype == np.int32
        assert p["filepaths"].shape == (n,) and p["patient_ids"].shape == (n,)
        if exp == "F":
            assert p["p_risk"].shape == (n, NUM_RISK) and (p["y_risk"] >= 0).all()
        else:
            assert p["p_risk"].shape == (0, NUM_RISK)
    # same test rows for every experiment
    fps = {e: tuple(pred_mod.load_preds(cfg, e)["filepaths"]) for e in ("B3", "F", "A2", "B1_xgb", "B2_disease")}
    assert len(set(fps.values())) == 1


def test_table_r_and_m_rows_and_columns(env):
    cfg, out = env
    r = pd.read_csv(cfg.resolve(cfg.paths.results) / "table_r_reproduction.csv")
    assert list(r.columns) == ev.TABLE_R_COLUMNS
    ours = set(r.loc[r["source"] == "ours", "exp"])
    assert ours == {"B1_rf", "B1_xgb", "B3", "A2"}                       # A1, A3, A4 not trained -> absent
    reported = r[r["source"] == "reported"].set_index("exp")
    assert set(reported.index) == {"B3", "A1", "A2", "A3", "A4"}
    assert reported.loc["B3", "accuracy"] == pytest.approx(0.9121)
    assert reported.loc["A4", "macro_auc"] == pytest.approx(0.9668)
    assert reported["macro_precision"].isna().all()
    m = pd.read_csv(cfg.resolve(cfg.paths.results) / "table_m_main.csv")
    assert list(m.columns) == ev.TABLE_M_COLUMNS
    assert list(m["exp"]) == ["B2", "B3", "F"]                           # standard order, missing ones skipped
    mi = m.set_index("exp")
    assert mi.loc["F", "fusion"] == "gated" and mi.loc["F", "heads"] == "disease,risk" and mi.loc["F", "lambda"] == 1.0
    assert mi.loc["B3", "fusion"] == "concat" and pd.isna(mi.loc["B3", "r_macro_f1"]) and pd.isna(mi.loc["B3", "lambda"])
    assert mi.loc["B2", "fusion"] == "none" and not pd.isna(mi.loc["B2", "r_qwk"])
    assert m[["d_accuracy", "d_macro_f1", "d_macro_auc", "d_mcc"]].notna().all().all()


def test_per_class_and_figures(env):
    cfg, out = env
    res = cfg.resolve(cfg.paths.results)
    for name in ("per_class_B3_disease.csv", "per_class_F_disease.csv", "per_class_F_risk.csv",
                 "per_class_B2_risk.csv", "per_class_reported_disease.csv"):
        assert (res / name).is_file(), name
    pc = pd.read_csv(res / "per_class_F_risk.csv")
    assert list(pc.columns) == ["class", "precision", "recall", "f1", "support", "auc"] and len(pc) == NUM_RISK
    for name in ("fig_cm_B3_disease.png", "fig_roc_B3_disease.png", "fig_cm_F_disease.png", "fig_roc_F_disease.png",
                 "fig_cm_F_risk.png", "fig_roc_F_risk.png"):
        assert (res / name).stat().st_size > 1000, name
    assert not (res / "fig_cm_B3_risk.png").exists()                     # B3 has no risk head
    assert (res / "mcnemar.json").is_file()


def test_tables_from_preds_alone(env, monkeypatch):
    """After evaluate, every table rebuilds without touching a model."""
    cfg, out = env
    from resprisk.train import run as train_run

    def boom(*a, **k):
        raise AssertionError("a model was loaded while rebuilding tables from preds/")

    monkeypatch.setattr(train_run, "load_model", boom)
    tables = ev.build_tables(cfg)
    assert len(tables["table_m"]) == 3 and (tables["table_r"]["source"] == "ours").sum() == 4
    # and existing preds files are reused, not recomputed
    before = pred_mod.preds_path(cfg, "F").stat().st_mtime_ns
    ev.build_preds(cfg, force=False, exps=["F", "A1"])
    assert pred_mod.preds_path(cfg, "F").stat().st_mtime_ns == before
    assert pred_mod.load_preds(cfg, "A1") is None


def test_cli_registered():
    from resprisk.__main__ import build_parser

    parser = build_parser(warn=False)
    args = parser.parse_args(["evaluate", "--ablation", "--quick"])
    assert args.ablation and args._module == "resprisk.eval.run"
