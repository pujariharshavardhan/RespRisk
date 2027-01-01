"""Gate-weight shares (spec AC-6.3). Owner: WP7.

::

    from resprisk.explain import gates
    table = gates.gate_table(gate (n,3), y_true (n,), pred_risk (n,)|None)    # group,kind,audio,hand,clin
    gates.write_outputs(cfg, table, out_dir)   # results/table_gates.csv + fig_gates.png

The gated fusion of F emits a softmax over the present branches in order A (audio), B (handcrafted),
C (clinical); ``gate_table`` averages the shares over the test split per true disease class
(``kind = "true_disease"``), per predicted risk tier (``kind = "pred_risk"``) and overall
(``kind = "all"``). Every row sums to 1 (up to float error).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from resprisk.data.labels import DISEASE, DISEASE_DISPLAY, RISK, RISK_DISPLAY
from resprisk.explain import common

log = logging.getLogger(__name__)

COLUMNS = ["group", "kind", "audio", "hand", "clin"]


def gate_table(gate: np.ndarray, y_true: np.ndarray, pred_risk: Optional[np.ndarray] = None,
               branch_names: tuple[str, ...] = common.GATE_COLUMNS) -> pd.DataFrame:
    gate = np.asarray(gate, dtype=np.float64)
    if gate.ndim != 2:
        raise ValueError(f"gate must be (n, n_branches); got {gate.shape}")
    names = list(branch_names)[:gate.shape[1]]
    y_true = np.asarray(y_true)
    rows = []

    def add(group: str, kind: str, mask: np.ndarray):
        if not mask.any():
            return
        mean = gate[mask].mean(axis=0)
        row = {"group": group, "kind": kind, "audio": 0.0, "hand": 0.0, "clin": 0.0}
        for name, value in zip(names, mean):
            row[name] = float(value)
        row["n"] = int(mask.sum())
        rows.append(row)

    for i, key in enumerate(DISEASE):
        add(DISEASE_DISPLAY[key], "true_disease", y_true == i)
    if pred_risk is not None:
        pred_risk = np.asarray(pred_risk)
        for i, key in enumerate(RISK):
            add(RISK_DISPLAY[key], "pred_risk", pred_risk == i)
    add("all", "all", np.ones(len(gate), dtype=bool))
    return pd.DataFrame(rows, columns=COLUMNS + ["n"])


def gates_figure(table: pd.DataFrame, out_path: Path, title: str = "Mean gate share per group (test split)") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = table[table["kind"] != "all"].reset_index(drop=True)
    if sub.empty:
        sub = table.reset_index(drop=True)
    labels = [f"{g}\n({k.replace('_', ' ')})" for g, k in zip(sub["group"], sub["kind"])]
    fig, ax = plt.subplots(figsize=(max(5.0, 0.9 * len(sub) + 2.0), 3.6))
    left = np.zeros(len(sub))
    x = np.arange(len(sub))
    for name in common.GATE_COLUMNS:
        vals = sub[name].to_numpy(dtype=float)
        ax.bar(x, vals, bottom=left, width=0.62, color=common.BRANCH_COLORS[name], label=common.BRANCH_LABELS[name],
               edgecolor="#ffffff", linewidth=1.0)
        for xi, (b, v) in enumerate(zip(left, vals)):
            if v >= 0.12:
                ax.text(xi, b + v / 2, f"{v:.2f}", ha="center", va="center", fontsize=7, color=common.INK)
        left = left + vals
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7, color=common.INK)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("gate share", fontsize=8, color=common.INK)
    ax.tick_params(colors=common.INK_SOFT, labelsize=7)
    ax.grid(axis="y", color=common.GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_edgecolor(common.GRID)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax.set_title(title, fontsize=10, color=common.INK)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def run(cfg: Any, data: Mapping[str, Any], preds: Mapping[str, Any], out_dir: Optional[Path] = None,
        exp: str = "F") -> dict:
    """``table_gates.csv`` + ``fig_gates.png`` from the test-split gate output (``table_gates_<exp>.csv`` and
    ``fig_gates_<exp>.png`` for an experiment other than F, e.g. F_md)."""
    gate = preds.get("gate")
    if gate is None:
        raise ValueError("the model exposes no gate output (fusion must be 'gated')")
    out_dir = Path(out_dir) if out_dir else common.results_dir(cfg)
    table = gate_table(gate, data["y"], preds.get("pred_risk"))
    suffix = "" if exp == "F" else f"_{exp}"
    csv_path = out_dir / f"table_gates{suffix}.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    table[COLUMNS].to_csv(csv_path, index=False, float_format="%.4f")
    fig_path = gates_figure(table, out_dir / f"fig_gates{suffix}.png",
                            title=f"Mean gate share per group (test split, {exp})")
    overall = table[table["kind"] == "all"].iloc[0]
    return {"table": table, "csv": csv_path, "fig": fig_path,
            "overall": {k: float(overall[k]) for k in common.GATE_COLUMNS}}


def run_for_exp(cfg: Any, exp: str, split: str = "test", out_dir: Optional[Path] = None) -> dict:
    """Gate table of any trained gated experiment (``python -m resprisk.explain.gates --exp F_md``)."""
    models = common.load_models(cfg, exp)
    data = common.split_inputs(cfg, split, models)
    preds = common.predict_split(cfg, models, data)
    return run(cfg, data, preds, out_dir, exp=exp)


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    from resprisk import config
    from resprisk.data.card import setup_logging

    p = argparse.ArgumentParser(description="gate-share table for one gated experiment")
    p.add_argument("--exp", default="F_md")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--config", default="config.yaml")
    a = p.parse_args(argv)
    setup_logging()
    res = run_for_exp(config.load(a.config, quick=a.quick), a.exp)
    log.info("gates %s: overall %s -> %s", a.exp, res["overall"], res["csv"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
