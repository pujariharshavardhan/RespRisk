"""Simulated clinical profiles, one per patient group (spec AC-3.1, contract 2.3). Owner: WP4.

``make_clinical(groups, cfg, seed, background_share=None) -> DataFrame``

``groups``: one row per patient group with columns ``patient_id, dataset, label, age_real, sex_real``
(``age_real`` / ``sex_real`` NaN/None where the dataset has no value; ICBHI carries both). Output: one
row per ``(dataset, patient_id)`` in input order with columns ``PROFILE_COLUMNS``::

    patient_id, dataset, label, age, sex, spo2, smoking, pack_years,
    cough, wheeze, dyspnoea, fever, chest_pain, sputum, clinical_source, clinical_profile

Draws (all parameters from ``cfg.clinical``):

* ``clinical_profile``: ``background`` with probability ``background_share`` (default
  ``cfg.clinical.background_share``), else ``class``; a background profile takes every parameter from the
  ``background`` column instead of the row's diagnosis column. Hidden column for the ablation (AC-5.7),
  never a model input.
* ``age`` ~ N(mean, sd), clipped to ``age.clip``, rounded to an integer.
* ``spo2`` ~ N(mean, sd), clipped to ``spo2.clip``, one decimal.
* ``smoking`` in ``never/former/current`` with the per-diagnosis probabilities.
* ``pack_years``: 0 for never smokers, else log-normal with the per-diagnosis median and
  ``pack_years.log_sd``, clipped to ``pack_years.clip``, one decimal.
* six Bernoulli symptom flags (0/1), ``sex`` ``M`` with probability ``sex_p_male`` else ``F``.
* Real values override: a non-missing ``age_real`` (rounded to an integer) / ``sex_real`` (``M``/``F``)
  replaces the simulated one and the row gets ``clinical_source = real_demographics``; every other row
  is ``simulated``.

Deterministic for a seed (``numpy.random.default_rng(seed)``). The random streams are drawn for every
row in a fixed order independent of the background share, so rebuilding at another share (the
ablation) changes only the rows whose profile switches.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from resprisk.data.labels import DISEASE, SMOKING, SYMPTOMS

GROUP_COLUMNS = ["patient_id", "dataset", "label", "age_real", "sex_real"]
PROFILE_COLUMNS = ["patient_id", "dataset", "label", "age", "sex", "spo2", "smoking", "pack_years",
                   *SYMPTOMS, "clinical_source", "clinical_profile"]
PROFILE_KEYS = [*DISEASE, "background"]
SOURCE_REAL = "real_demographics"
SOURCE_SIM = "simulated"


def _norm_sex(v) -> Optional[str]:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip().upper()
    if s in ("M", "MALE"):
        return "M"
    if s in ("F", "FEMALE"):
        return "F"
    return None


def make_clinical(groups: pd.DataFrame, cfg, seed: int, background_share: Optional[float] = None) -> pd.DataFrame:
    missing = [c for c in ("patient_id", "dataset", "label") if c not in groups.columns]
    if missing:
        raise ValueError(f"groups lacks columns {missing}; expected {GROUP_COLUMNS}")
    g = groups.reset_index(drop=True).copy()
    for col in ("age_real", "sex_real"):
        if col not in g.columns:
            g[col] = np.nan
    g["patient_id"] = g["patient_id"].astype(str)
    g["dataset"] = g["dataset"].astype(str)
    dup = g.duplicated(["dataset", "patient_id"])
    if dup.any():
        raise ValueError(f"groups must hold one row per (dataset, patient_id); duplicates: "
                         f"{g.loc[dup, ['dataset', 'patient_id']].head().values.tolist()}")
    bad = sorted(set(g["label"]) - set(DISEASE))
    if bad:
        raise ValueError(f"unknown labels {bad}; expected {DISEASE}")

    c = cfg.clinical
    share = float(c.background_share if background_share is None else background_share)
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"background_share must be in [0, 1], got {share}")
    n = len(g)
    rng = np.random.default_rng(int(seed))
    # fixed draw order: every stream for every row, whatever the share
    u_bg = rng.random(n)
    z_age = rng.standard_normal(n)
    z_spo2 = rng.standard_normal(n)
    u_smoke = rng.random(n)
    z_pack = rng.standard_normal(n)
    u_sym = rng.random((n, len(SYMPTOMS)))
    u_sex = rng.random(n)

    is_bg = u_bg < share
    key = np.where(is_bg, "background", g["label"].to_numpy(dtype=object)).astype(object)

    def per_row(fn) -> np.ndarray:
        table = {k: fn(k) for k in PROFILE_KEYS}
        return np.array([table[k] for k in key], dtype=np.float64) if n else np.zeros((0,))

    age_mu, age_sd = per_row(lambda k: c.age[k][0]), per_row(lambda k: c.age[k][1])
    age = np.clip(age_mu + age_sd * z_age, c.age.clip[0], c.age.clip[1])
    age = np.rint(age).astype(int)

    spo2_mu, spo2_sd = per_row(lambda k: c.spo2[k][0]), per_row(lambda k: c.spo2[k][1])
    spo2 = np.round(np.clip(spo2_mu + spo2_sd * z_spo2, c.spo2.clip[0], c.spo2.clip[1]), 1)

    probs = np.array([c.smoking[k] for k in key], dtype=np.float64).reshape(n, len(SMOKING))
    probs = probs / probs.sum(axis=1, keepdims=True)
    cum = np.cumsum(probs, axis=1)
    smoke_idx = np.minimum((u_smoke[:, None] >= cum).sum(axis=1), len(SMOKING) - 1)
    smoking = np.array(SMOKING, dtype=object)[smoke_idx]

    med = per_row(lambda k: c.pack_years.median[k])
    pack = np.exp(np.log(np.maximum(med, 1e-9)) + float(c.pack_years.log_sd) * z_pack)
    pack = np.round(np.clip(pack, c.pack_years.clip[0], c.pack_years.clip[1]), 1)
    pack = np.where(smoking == "never", 0.0, pack)

    out = pd.DataFrame({
        "patient_id": g["patient_id"], "dataset": g["dataset"], "label": g["label"].astype(str),
        "age": age, "sex": np.where(u_sex < float(c.sex_p_male), "M", "F"),
        "spo2": spo2, "smoking": smoking, "pack_years": pack,
    })
    for j, s in enumerate(SYMPTOMS):
        p = per_row(lambda k, s=s: c.symptoms[s][k])
        out[s] = (u_sym[:, j] < p).astype(int)

    # real values override the simulated ones
    age_real = pd.to_numeric(g["age_real"], errors="coerce")
    sex_real = g["sex_real"].map(_norm_sex)
    has_age, has_sex = age_real.notna().to_numpy(), sex_real.notna().to_numpy()
    if has_age.any():
        out.loc[has_age, "age"] = np.rint(age_real[has_age].to_numpy()).astype(int)
    if has_sex.any():
        out.loc[has_sex, "sex"] = sex_real[has_sex].to_numpy()
    out["age"] = out["age"].astype(int)
    out["clinical_source"] = np.where(has_age | has_sex, SOURCE_REAL, SOURCE_SIM)
    out["clinical_profile"] = np.where(is_bg, "background", "class")
    return out[PROFILE_COLUMNS]
