"""``results/summary.md`` and ``summary.json``: soft targets, counts, caps, runtimes (spec AC-5.9). Owner: WP6.

``run(cfg) -> dict`` reads whatever ``results/`` holds (``data_summary.json``, Table R / M / CV / calibration /
X / ablation, ``mcnemar.json``, ``timing.json``, ``sanity_check.json`` from WP7, ``run_info.json``,
``<runs>/<exp>/run.json``) and writes:

* ``summary.md``: every spec section 5 soft target with the achieved value and ``met`` / ``not met`` /
  ``not run``; the leakage value; data counts per class and split; QC removals; the patient-id finding;
  the CPU caps used; runtimes per step; the B3 vs reported comparison; the Plan section 6.4 box wording
  with our numbers. Quick-mode output is headed with a "fixture numbers, never quoted" warning.
* ``summary.json``: the same facts as a dict for WP9's ``check_numbers.py`` / report tokens:
  ``{quick, targets: {key: {label, target, value, met, detail}}, leakage, data, caps, runtimes,
  reproduction, box, tables_present}``. Target keys: ``b3_accuracy, b3_macro_f1, b3_macro_auc, f_accuracy,
  f_macro_f1, f_macro_auc, f_risk_macro_f1, f_risk_qwk, f_risk_high_recall, b2_leakage, f_vs_b2_risk,
  external_b3, external_f, cv_f_sd, calibration_ece, mcnemar_f_b3, sanity_rank_corr, inference_ms``.

Nothing here imports TensorFlow; a missing input is reported as ``not run``, never invented.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from resprisk.data.labels import DISEASE

log = logging.getLogger(__name__)

BOX = ("Per the Plan section 6.4: the audio-only numbers are the headline diagnosis result; the clinical "
       "branch's main value is the risk tier.")


def reading(box: dict, targets: dict) -> list[str]:
    """Plain-language sentences the summary adds under the box when the numbers contradict the Plan's hopes."""
    out: list[str] = []
    b3, fd = box["audio_only_b3"], box["f_disease"]
    if b3.get("accuracy") is not None and fd.get("accuracy") is not None and fd["accuracy"] < b3["accuracy"]:
        out.append("F's disease head is below the audio-only B3 on the test split, so the fusion did not help diagnosis "
                   "in this run (see table_gates.csv: a clinical gate share near 1 means gate collapse).")
    t = targets.get("f_vs_b2_risk") or {}
    if t.get("met") is False:
        out.append("F-risk is not clearly above the clinical-only B2-risk, so in this run the tier is carried by the "
                   "form and the audio adds little to it (Plan risk R3).")
    fm = box.get("f_md")
    if fm and fm.get("d_macro_f1") is not None:
        out.append(f"F_md (modality dropout on the clinical branch): disease accuracy {_fmt(fm['d_accuracy'])}, "
                   f"macro-F1 {_fmt(fm['d_macro_f1'])}; risk macro-F1 {_fmt(fm['r_macro_f1'])}, High-risk recall "
                   f"{_fmt(fm['r_high_recall'])}.")
    return out


# ---------------------------------------------------------------- readers
def _json(path: Path) -> Optional[dict]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        log.warning("summary: %s is not valid JSON", path)
        return None


def _csv(path: Path) -> Optional[pd.DataFrame]:
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        log.warning("summary: cannot read %s (%s)", path, exc)
        return None


def _row(df: Optional[pd.DataFrame], **where) -> Optional[pd.Series]:
    if df is None or df.empty:
        return None
    m = pd.Series(True, index=df.index)
    for k, v in where.items():
        if k not in df.columns:
            return None
        m &= df[k].astype(str) == str(v)
    sub = df[m]
    return sub.iloc[0] if len(sub) else None


def _val(row: Optional[pd.Series], col: str) -> Optional[float]:
    if row is None or col not in row.index:
        return None
    v = row[col]
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "not run"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _target(label: str, target: str, value: Any, met: Optional[bool], detail: str = "") -> dict:
    status = "not run" if value is None or met is None else ("met" if met else "not met")
    return {"label": label, "target": target, "value": value, "met": met, "status": status, "detail": detail}


# ---------------------------------------------------------------- collection
def collect(cfg: Any) -> dict:
    res = cfg.resolve(cfg.paths.results)
    quick = bool(getattr(cfg, "quick_mode", False))
    data = _json(res / "data_summary.json") or {}
    table_m, table_r = _csv(res / "table_m_main.csv"), _csv(res / "table_r_reproduction.csv")
    table_cv, table_cal = _csv(res / "table_cv.csv"), _csv(res / "table_calibration.csv")
    table_x, table_ab = _csv(res / "table_x_external.csv"), _csv(res / "table_ablation_overlap.csv")
    mcn = _json(res / "mcnemar.json") or {}
    timing = _json(res / "timing.json")
    sanity = _json(res / "sanity_check.json")
    run_info = _json(res / "run_info.json") or {}
    runs = {}
    runs_dir = cfg.resolve(cfg.paths.runs)
    if runs_dir.is_dir():
        for p in sorted(runs_dir.glob("*/run.json")):
            r = _json(p)
            if r:
                runs[p.parent.name] = r

    F, B3, B2 = _row(table_m, exp="F"), _row(table_m, exp="B3"), _row(table_m, exp="B2")
    b3_rep = _row(table_r, exp="B3", source="reported")
    b3_ours = _row(table_r, exp="B3", source="ours")
    clinical = data.get("clinical", {})
    leakage = clinical.get("leakage_val_accuracy")
    t: dict[str, dict] = {}

    def within(v, lo, hi):
        return None if v is None else bool(lo <= v <= hi)

    v = _val(b3_ours, "accuracy")
    t["b3_accuracy"] = _target("B3 disease accuracy (reproduction, test)", "0.89-0.93", v, within(v, 0.89, 0.93),
                               f"reported {_fmt(_val(b3_rep, 'accuracy'))}")
    v = _val(b3_ours, "macro_f1")
    t["b3_macro_f1"] = _target("B3 disease macro-F1", "0.88-0.90", v, within(v, 0.88, 0.90),
                               f"reported {_fmt(_val(b3_rep, 'macro_f1'))}")
    v = _val(b3_ours, "macro_auc")
    t["b3_macro_auc"] = _target("B3 disease macro AUC", "0.97-0.99", v, within(v, 0.97, 0.99),
                                f"reported {_fmt(_val(b3_rep, 'macro_auc'))}")
    v = _val(F, "d_accuracy")
    t["f_accuracy"] = _target("F disease accuracy (test)", ">= 0.92", v, None if v is None else v >= 0.92)
    v = _val(F, "d_macro_f1")
    t["f_macro_f1"] = _target("F disease macro-F1", ">= 0.90", v, None if v is None else v >= 0.90)
    v = _val(F, "d_macro_auc")
    t["f_macro_auc"] = _target("F disease macro AUC", ">= 0.98", v, None if v is None else v >= 0.98)
    v = _val(F, "r_macro_f1")
    t["f_risk_macro_f1"] = _target("F risk macro-F1", ">= 0.85", v, None if v is None else v >= 0.85)
    v = _val(F, "r_qwk")
    t["f_risk_qwk"] = _target("F risk QWK", ">= 0.85", v, None if v is None else v >= 0.85)
    v = _val(F, "r_high_recall")
    t["f_risk_high_recall"] = _target("F High-risk recall", ">= 0.90", v, None if v is None else v >= 0.90)
    v = None if leakage is None else float(leakage)
    t["b2_leakage"] = _target("B2 clinical-only disease validation accuracy (leakage guard)", "< 0.70 (expected 0.45-0.65)",
                              v, None if v is None else v < float(cfg.clinical.leakage_max_val_accuracy),
                              f"threshold {cfg.clinical.leakage_max_val_accuracy}")
    f_r, b2_r = _val(F, "r_macro_f1"), _val(B2, "r_macro_f1")
    f_h, b2_h = _val(F, "r_high_recall"), _val(B2, "r_high_recall")
    gap = None if (f_r is None or b2_r is None) else f_r - b2_r
    t["f_vs_b2_risk"] = _target("F-risk above B2-risk (macro-F1 and High-risk recall)", "F clearly above (>= +0.02 macro-F1)",
                                gap, None if gap is None else bool(gap >= 0.02 and (f_h or 0) >= (b2_h or 0)),
                                f"F macro-F1 {_fmt(f_r)} vs B2 {_fmt(b2_r)}; High recall {_fmt(f_h)} vs {_fmt(b2_h)}")
    for exp in ("B3", "F"):
        v = _val(_row(table_x, exp=exp, head="disease"), "accuracy")
        t[f"external_{exp.lower()}"] = _target(f"ICBHI external accuracy, {exp} (present classes)", "~0.75-0.85", v,
                                               within(v, 0.75, 0.85) if v is not None else None,
                                               f"macro-F1 {_fmt(_val(_row(table_x, exp=exp, head='disease'), 'macro_f1'))}")
    v = _val(_row(table_cv, exp="F", fold="sd", head="disease"), "macro_f1")
    t["cv_f_sd"] = _target("5-fold CV, F: sd of disease macro-F1", "<= 0.03", v, None if v is None else v <= 0.03,
                           f"mean {_fmt(_val(_row(table_cv, exp='F', fold='mean', head='disease'), 'macro_f1'))}")
    cal_ok, cal_detail = None, []
    if table_cal is not None and not table_cal.empty:
        cal_ok = True
        for _, r in table_cal.iterrows():
            b, a = _val(r, "ece_before"), _val(r, "ece_after")
            if b is None or a is None:
                continue
            cal_ok = cal_ok and a <= b
            cal_detail.append(f"{r['exp']}/{r['head']} {b:.4f}->{a:.4f}")
    t["calibration_ece"] = _target("ECE lower after temperature scaling (both heads)", "after <= before",
                                   "; ".join(cal_detail) if cal_detail else None, cal_ok, "")
    m = mcn.get("F_vs_B3") or {}
    v = None if m.get("skipped", True) else float(m["p_value"])
    t["mcnemar_f_b3"] = _target("McNemar F vs B3 (disease head)", "p < 0.05", v, None if v is None else v < 0.05,
                                m.get("sentence", ""))
    v = None if not sanity else sanity.get("mean_rank_corr")
    t["sanity_rank_corr"] = _target("Grad-CAM sanity: mean rank correlation trained vs random", "< 0.5", v,
                                    None if v is None else float(v) < float(cfg.explain.sanity_max_corr))
    v = None if not timing else (timing.get("total_ms") or {}).get("F")
    t["inference_ms"] = _target("Inference time per clip (features + F)", "<= 300 ms on the laptop CPU", v,
                                None if v is None else float(v) <= 300.0,
                                f"cpu {timing.get('cpu') if timing else ''}, threads {timing.get('threads') if timing else ''}")

    caps = {}
    for exp in ("F", "B3"):
        if exp in runs and "caps" in runs[exp]:
            caps = dict(runs[exp]["caps"])
            caps["from_run"] = exp
            break
    caps.update({"threads": int(cfg.cpu.threads), "max_epochs": cfg.cpu.max_epochs,
                 "steps_per_epoch": cfg.cpu.steps_per_epoch, "cv_max_epochs": int(cfg.cpu.cv_max_epochs),
                 "quick": quick, "quick_epochs": int(cfg.quick.epochs) if quick else None})
    runtimes = {"steps": run_info.get("seconds_per_step", {}),
                "training": {k: {"seconds": r.get("seconds"), "epochs_run": r.get("epochs_run"),
                                 "best_epoch": r.get("best_epoch")} for k, r in runs.items()}}
    reproduction = {m: {"ours": _val(b3_ours, m), "reported": _val(b3_rep, m),
                        "gap": (None if _val(b3_ours, m) is None or _val(b3_rep, m) is None
                                else _val(b3_ours, m) - _val(b3_rep, m))}
                    for m in ("accuracy", "macro_f1", "macro_auc")}
    box = {"text": BOX, "audio_only_b3": {m: _val(B3, f"d_{m}") for m in ("accuracy", "macro_f1", "macro_auc")},
           "f_disease": {m: _val(F, f"d_{m}") for m in ("accuracy", "macro_f1", "macro_auc")},
           "f_risk": {"macro_f1": f_r, "qwk": _val(F, "r_qwk"), "high_recall": f_h},
           "b2_risk": {"macro_f1": b2_r, "qwk": _val(B2, "r_qwk"), "high_recall": b2_h}}
    F_md = _row(table_m, exp="F_md")
    if F_md is not None:
        box["f_md"] = {"d_accuracy": _val(F_md, "d_accuracy"), "d_macro_f1": _val(F_md, "d_macro_f1"),
                       "r_macro_f1": _val(F_md, "r_macro_f1"), "r_high_recall": _val(F_md, "r_high_recall")}
    box["reading"] = reading(box, t)
    return {"quick": quick, "targets": t, "leakage": {"val_accuracy": leakage, "passed": clinical.get("leakage_passed"),
                                                       "threshold": clinical.get("leakage_threshold"),
                                                       "background_share": clinical.get("background_share")},
            "data": {"counts_per_class_split": data.get("counts_per_class_split"), "total": data.get("total"),
                     "totals_per_split": data.get("totals_per_split"), "qc_removed": data.get("qc_removed"),
                     "qc_removed_reasons": data.get("qc_removed_reasons"), "patient_id": data.get("patient_id"),
                     "icbhi": data.get("icbhi"), "tier_cutoffs": clinical.get("tier_cutoffs"),
                     "tier_shares": clinical.get("tier_shares")},
            "caps": caps, "runtimes": runtimes, "reproduction": reproduction, "box": box,
            "mcnemar": {k: {kk: vv for kk, vv in v.items() if kk != "sentence"} for k, v in mcn.items()},
            "ablation": None if table_ab is None else table_ab.to_dict(orient="records"),
            "external": None if table_x is None else table_x.to_dict(orient="records"),
            "tables_present": {name: (res / f"{name}.csv").is_file() for name in
                               ("table_r_reproduction", "table_m_main", "table_cv", "table_calibration",
                                "table_x_external", "table_ablation_overlap")},
            "run_info": {k: run_info.get(k) for k in ("started", "finished", "steps_skipped", "tf_version", "python")}}


# ---------------------------------------------------------------- rendering
def render(s: dict) -> str:
    L: list[str] = ["# Results summary", ""]
    if s["quick"]:
        L += ["**Quick mode on fixture data: every number below is a smoke-test value and must never be quoted.**", ""]
    L += [f"{BOX}", ""]
    b = s["box"]
    L += ["## Headline (Plan section 6.4 box)", "",
          f"- Audio-only diagnosis (B3, test): accuracy {_fmt(b['audio_only_b3']['accuracy'])}, "
          f"macro-F1 {_fmt(b['audio_only_b3']['macro_f1'])}, macro AUC {_fmt(b['audio_only_b3']['macro_auc'])}.",
          f"- Proposed F diagnosis head (test): accuracy {_fmt(b['f_disease']['accuracy'])}, "
          f"macro-F1 {_fmt(b['f_disease']['macro_f1'])}, macro AUC {_fmt(b['f_disease']['macro_auc'])} "
          "(the clinical fields partly encode the diagnosis, so this is not the headline diagnosis number).",
          f"- Risk tier, F (test): macro-F1 {_fmt(b['f_risk']['macro_f1'])}, QWK {_fmt(b['f_risk']['qwk'])}, "
          f"High-risk recall {_fmt(b['f_risk']['high_recall'])}; clinical-only B2-risk: macro-F1 "
          f"{_fmt(b['b2_risk']['macro_f1'])}, QWK {_fmt(b['b2_risk']['qwk'])}, High-risk recall "
          f"{_fmt(b['b2_risk']['high_recall'])}.", ""]
    for line in b.get("reading") or []:
        L.append(f"- {line}")
    if b.get("reading"):
        L.append("")
    L += ["## Soft targets (spec section 5)", "", "| Target | Goal | Achieved | Status | Note |", "|---|---|---|---|---|"]
    for key, t in s["targets"].items():
        L.append(f"| {t['label']} | {t['target']} | {_fmt(t['value'])} | {t['status']} | {t['detail']} |")
    L.append("")
    r = s["reproduction"]
    L += ["## B3 reproduction vs reported (Saky et al. 2025)", "", "| Metric | Ours | Reported | Gap |", "|---|---|---|---|"]
    for m, v in r.items():
        L.append(f"| {m} | {_fmt(v['ours'])} | {_fmt(v['reported'])} | {_fmt(v['gap'])} |")
    L.append("")
    lk = s["leakage"]
    L += ["## Leakage guard", "",
          f"- B2 clinical-only disease validation accuracy: {_fmt(lk['val_accuracy'])} "
          f"(threshold {_fmt(lk['threshold'])}, passed: {lk['passed']}, background share {_fmt(lk['background_share'])}).", ""]
    d = s["data"]
    L += ["## Data", ""]
    cps = d.get("counts_per_class_split") or {}
    if cps:
        L += ["| Class | train | val | test |", "|---|---|---|---|"]
        for c in DISEASE:
            row = cps.get(c, {})
            L.append(f"| {c} | {row.get('train', 0)} | {row.get('val', 0)} | {row.get('test', 0)} |")
        L.append(f"| total | {sum(cps[c].get('train', 0) for c in cps)} | {sum(cps[c].get('val', 0) for c in cps)} | "
                 f"{sum(cps[c].get('test', 0) for c in cps)} |")
        L.append("")
    L.append(f"- QC removals: {_fmt(d.get('qc_removed'))} ({d.get('qc_removed_reasons') or {}}).")
    pid = d.get("patient_id") or {}
    if pid:
        L.append(f"- Patient ids in the Asthma set: available = {pid.get('available')}, coverage {_fmt(pid.get('coverage'))}, "
                 f"{pid.get('n_ids')} ids over {pid.get('n_files')} files (regex `{pid.get('regex')}`). "
                 + ("The Asthma split is patient-grouped." if pid.get("available") else
                    "No usable id: the Asthma split is clip-level; ICBHI carries the patient-level claim."))
    else:
        L.append("- Patient-id finding: not run.")
    ic = d.get("icbhi") or {}
    if ic:
        L.append(f"- ICBHI: {ic.get('n_recordings')} recordings, {ic.get('n_patients')} patients, mapped classes "
                 f"{ic.get('counts_per_mapped_class')}, dropped {ic.get('dropped')}.")
    L.append(f"- Risk tier cut-offs: {d.get('tier_cutoffs')}, tier shares {d.get('tier_shares')}.")
    L.append("")
    L += ["## Caps used", "", f"- {json.dumps(s['caps'], default=str)}", ""]
    L += ["## Runtimes", ""]
    steps = s["runtimes"].get("steps") or {}
    if steps:
        L += ["| Step | Seconds |", "|---|---|"]
        for k, v in steps.items():
            L.append(f"| {k} | {_fmt(float(v), 1)} |")
        L.append("")
    tr = s["runtimes"].get("training") or {}
    if tr:
        L += ["| Run | Seconds | Epochs run | Best epoch |", "|---|---|---|---|"]
        for k, v in tr.items():
            L.append(f"| {k} | {_fmt(float(v['seconds']), 1) if v.get('seconds') is not None else 'n/a'} | "
                     f"{v.get('epochs_run')} | {v.get('best_epoch')} |")
        L.append("")
    if s.get("external"):
        L += ["## External test (ICBHI)", "", "| exp | head | n recordings | classes present | accuracy | macro-F1 | macro AUC |",
              "|---|---|---|---|---|---|---|"]
        for r_ in s["external"]:
            L.append(f"| {r_['exp']} | {r_['head']} | {r_['n_recordings']} | {r_['classes_present']} | "
                     f"{_fmt(float(r_['accuracy']))} | {_fmt(float(r_['macro_f1']))} | {_fmt(float(r_['macro_auc']))} |")
        L += ["", "Metrics over the classes present in ICBHI only; risk rows use simulated risk labels.", ""]
    if s.get("ablation"):
        L += ["## Clinical-overlap ablation", "", "| background share | B2 disease acc | frozen-F disease acc | frozen-F risk macro-F1 | note |",
              "|---|---|---|---|---|"]
        for r_ in s["ablation"]:
            L.append(f"| {r_['background_share']} | {_fmt(float(r_['b2_disease_accuracy']))} | "
                     f"{_fmt(float(r_['f_disease_accuracy']))} | {_fmt(float(r_['f_risk_macro_f1']))} | {r_.get('note', '')} |")
        L.append("")
    if s.get("mcnemar"):
        L += ["## McNemar", ""]
        for k, v in s["mcnemar"].items():
            if v.get("skipped"):
                L.append(f"- {k}: skipped ({v.get('reason')})")
            else:
                L.append(f"- {k}: b = {v['b']}, c = {v['c']}, n = {v['n']}, p = {_fmt(float(v['p_value']))}")
        L.append("")
    return "\n".join(L) + "\n"


def run(cfg: Any, write: bool = True) -> dict:
    s = collect(cfg)
    if write:
        res = cfg.resolve(cfg.paths.results)
        res.mkdir(parents=True, exist_ok=True)
        (res / "summary.md").write_text(render(s), encoding="utf-8")
        (res / "summary.json").write_text(json.dumps(s, indent=1, default=str) + "\n", encoding="utf-8")
        log.info("summary: %d targets (%s) -> %s", len(s["targets"]),
                 ", ".join(f"{sum(1 for t in s['targets'].values() if t['status'] == st)} {st}"
                           for st in ("met", "not met", "not run")), res / "summary.md")
    return s


__all__ = ["run", "collect", "render", "BOX"]
