"""Pulmonary risk index and tiers (spec AC-3.2, contract 2.3). Owner: WP4.

Points (all values from ``cfg.clinical.risk``), computed on the **true** diagnosis; the model never
sees the diagnosis at prediction time:

* diagnosis: ``diagnosis_points[label]`` (healthy 0, bronchial 1, asthma 2, pneumonia 3, copd 3)
* SpO2: ``spo2_points`` = ``[[lower_bound, points], ...]``, first row from the top with
  ``spo2 >= lower_bound`` (>= 96: 0, 94-95.9: 1, 92-93.9: 2, < 92: 3)
* age: ``age_points`` the same way (>= 65: 2, 40-64: 1, < 40: 0)
* smoking: ``smoking_points[smoking]`` + ``pack_years_bonus.points`` when
  ``pack_years >= pack_years_bonus.threshold``
* symptoms: ``symptom_points`` per present flag (dyspnoea, fever, chest pain), total capped at ``cap``

``risk_points(row, cfg) -> int``; ``risk_points_frame(df, cfg) -> ndarray`` (vectorised, same values);
``risk_tier(points, cutoffs) -> "low"|"moderate"|"high"`` (``points >= high_min`` -> high,
``>= moderate_min`` -> moderate); ``choose_cutoffs(points, cfg) -> {moderate_min, high_min, shares,
changed, n_under}`` searches ``+-cutoff_search`` around each default boundary for the pair that
minimises the number of tiers holding fewer than ``min_tier_share`` of the patients; ties keep the
default cut-offs when they are among the best, otherwise the smallest total shift wins (then the
largest smallest-tier share, then the lower cut-offs). ``write_risk_index(cfg, cutoffs, path)`` writes
``report/risk_index.md``.

The index is a research construct inspired by NEWS2, CURB-65 and GOLD, not a validated clinical score.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from resprisk.data.labels import RISK

SCORED_SYMPTOMS = ("dyspnoea", "fever", "chest_pain")


def _table_points(value: float, table) -> int:
    for bound, pts in table:
        if value >= bound:
            return int(pts)
    return int(table[-1][1])


def _get(row: Any, key: str):
    return row[key] if not hasattr(row, "get") else row.get(key)


def risk_points(row: Mapping | pd.Series, cfg) -> int:
    r = cfg.clinical.risk
    label = str(_get(row, "label")).strip().lower()
    pts = int(r.diagnosis_points[label])
    pts += _table_points(float(_get(row, "spo2")), r.spo2_points)
    pts += _table_points(float(_get(row, "age")), r.age_points)
    smoking = str(_get(row, "smoking")).strip().lower()
    pts += int(r.smoking_points[smoking])
    if smoking != "never" and float(_get(row, "pack_years") or 0.0) >= float(r.pack_years_bonus.threshold):
        pts += int(r.pack_years_bonus.points)
    sym = sum(int(r.symptom_points[s]) for s in SCORED_SYMPTOMS if int(_get(row, s) or 0) == 1)
    pts += min(sym, int(r.symptom_points.cap))
    return int(pts)


def _table_vec(values: np.ndarray, table) -> np.ndarray:
    out = np.full(len(values), int(table[-1][1]), dtype=int)
    done = np.zeros(len(values), dtype=bool)
    for bound, pts in table:
        hit = (~done) & (values >= bound)
        out[hit] = int(pts)
        done |= hit
    return out


def risk_points_frame(df: pd.DataFrame, cfg) -> np.ndarray:
    """Vectorised ``risk_points`` over a frame (int array)."""
    r = cfg.clinical.risk
    pts = df["label"].astype(str).str.lower().map(lambda k: int(r.diagnosis_points[k])).to_numpy(dtype=int)
    pts = pts + _table_vec(df["spo2"].to_numpy(dtype=float), r.spo2_points)
    pts = pts + _table_vec(df["age"].to_numpy(dtype=float), r.age_points)
    smoking = df["smoking"].astype(str).str.lower()
    pts = pts + smoking.map(lambda k: int(r.smoking_points[k])).to_numpy(dtype=int)
    bonus = (smoking != "never").to_numpy() & (df["pack_years"].fillna(0).to_numpy(dtype=float)
                                              >= float(r.pack_years_bonus.threshold))
    pts = pts + bonus.astype(int) * int(r.pack_years_bonus.points)
    sym = sum(df[s].fillna(0).astype(int).eq(1).to_numpy().astype(int) * int(r.symptom_points[s])
              for s in SCORED_SYMPTOMS)
    pts = pts + np.minimum(sym, int(r.symptom_points.cap))
    return pts.astype(int)


def _cut(cutoffs, key: str) -> int:
    return int(cutoffs[key])


def risk_tier(points: int, cutoffs) -> str:
    p = int(points)
    if p >= _cut(cutoffs, "high_min"):
        return "high"
    if p >= _cut(cutoffs, "moderate_min"):
        return "moderate"
    return "low"


def risk_tiers(points, cutoffs) -> np.ndarray:
    p = np.asarray(points, dtype=int)
    return np.where(p >= _cut(cutoffs, "high_min"), "high",
                    np.where(p >= _cut(cutoffs, "moderate_min"), "moderate", "low")).astype(object)


def tier_shares(points, cutoffs) -> dict:
    tiers = risk_tiers(points, cutoffs)
    n = max(1, len(tiers))
    return {t: round(float((tiers == t).sum()) / n, 4) for t in RISK}


def choose_cutoffs(points: pd.Series, cfg) -> dict:
    r = cfg.clinical.risk
    m0, h0 = int(r.tier_cutoffs.moderate_min), int(r.tier_cutoffs.high_min)
    k = int(r.cutoff_search)
    floor = float(cfg.clinical.min_tier_share)
    pts = np.asarray(points, dtype=int)
    best_key, best = None, None
    for m in range(m0 - k, m0 + k + 1):
        for h in range(h0 - k, h0 + k + 1):
            if m < 1 or h <= m:
                continue
            cut = {"moderate_min": m, "high_min": h}
            shares = tier_shares(pts, cut)
            n_under = sum(1 for t in RISK if shares[t] < floor)
            is_default = (m, h) == (m0, h0)
            key = (n_under, 0 if is_default else 1, abs(m - m0) + abs(h - h0), -min(shares.values()), m, h)
            if best_key is None or key < best_key:
                best_key, best = key, {"moderate_min": m, "high_min": h, "shares": shares,
                                       "n_under": n_under, "changed": not is_default}
    return best


# ---------------------------------------------------------------- report/risk_index.md
def _range_rows(table, unit: str) -> list[tuple[str, int]]:
    """``[[96, 0], [94, 1], [92, 2], [-1, 3]]`` -> ``[(">= 96", 0), ("94 to < 96", 1), ..., ("< 92", 3)]``."""
    rows, upper = [], None
    for i, (bound, pts) in enumerate(table):
        last = i == len(table) - 1
        if last:
            rng = "any value" if upper is None else f"< {upper:g}"
        else:
            rng = f">= {bound:g}" if upper is None else f"{bound:g} to < {upper:g}"
        rows.append((rng + unit, int(pts)))
        upper = bound
    return rows


def render_risk_index(cfg, cutoffs: dict, n_patients: int | None = None) -> str:
    r = cfg.clinical.risk
    L = ["# Pulmonary risk index (research construct)", "",
         "Generated by `python -m resprisk make-clinical` (`resprisk.clinical.risk`). The points table below is read "
         "from `config.yaml` (`clinical.risk`); the tier cut-offs are the ones chosen for this build.", "",
         "The index is inspired by NEWS2 (oxygen-saturation bands), CURB-65 (age and severity markers such as fever "
         "and chest pain in pneumonia) and GOLD (smoking exposure, dyspnoea and chronic obstructive disease). "
         "It is a research construct, not a validated clinical score. It is computed on the true diagnosis "
         "and simulated clinical profiles; the model never sees the diagnosis at prediction time.", "",
         "## Points", "", "| Component | Value | Points |", "|---|---|---|"]
    for lab, p in r.diagnosis_points.to_dict().items():
        L.append(f"| Diagnosis | {lab} | {p} |")
    for rng, p in _range_rows(r.spo2_points, " %"):
        L.append(f"| SpO2 | {rng} | {p} |")
    for rng, p in _range_rows(r.age_points, " years"):
        L.append(f"| Age | {rng} | {p} |")
    for s, p in r.smoking_points.to_dict().items():
        L.append(f"| Smoking | {s} | {p} |")
    L.append(f"| Pack-years bonus | smoker with >= {r.pack_years_bonus.threshold:g} pack-years | "
             f"+{r.pack_years_bonus.points} |")
    sp = r.symptom_points
    for s in SCORED_SYMPTOMS:
        L.append(f"| Symptom | {s.replace('_', ' ')} present | +{sp[s]} |")
    L.append(f"| Symptom cap | total symptom points | at most {sp.cap} |")
    m, h = int(cutoffs["moderate_min"]), int(cutoffs["high_min"])
    shares = cutoffs.get("shares", {})
    L += ["", "## Tiers", "",
          f"Default cut-offs: low 0-{r.tier_cutoffs.moderate_min - 1}, moderate "
          f"{r.tier_cutoffs.moderate_min}-{r.tier_cutoffs.high_min - 1}, high >= {r.tier_cutoffs.high_min}. "
          f"Search: +-{r.cutoff_search} on each boundary so that no tier holds fewer than "
          f"{cfg.clinical.min_tier_share:.0%} of the patients (ties keep the defaults).", "",
          "| Tier | Points | Share of patients |", "|---|---|---|",
          f"| Low | 0-{m - 1} | {shares.get('low', float('nan')):.1%} |",
          f"| Moderate | {m}-{h - 1} | {shares.get('moderate', float('nan')):.1%} |",
          f"| High | >= {h} | {shares.get('high', float('nan')):.1%} |", ""]
    chosen = "changed from the defaults" if cutoffs.get("changed") else "the defaults"
    extra = f" over {n_patients} Asthma-set patient groups" if n_patients else ""
    L.append(f"Chosen cut-offs ({chosen}){extra}: moderate_min = {m}, high_min = {h}.")
    if getattr(cfg, "quick_mode", False):
        L += ["", "Quick / fixture build: shares are from synthetic fixtures and are not results."]
    return "\n".join(L) + "\n"


def write_risk_index(cfg, cutoffs: dict, path: str | Path, n_patients: int | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_risk_index(cfg, cutoffs, n_patients), encoding="utf-8")
    return path
