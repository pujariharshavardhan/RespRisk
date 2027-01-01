"""13-d clinical feature vector (spec AC-3.3, contract 2.3). Owner: WP4.

``CLINICAL_NAMES`` (fixed order, used by the clinical branch, SHAP and the app)::

    age_z, spo2_z, pack_years_z, sex_m, smoking_never, smoking_former, smoking_current,
    cough, wheeze, dyspnoea, fever, chest_pain, sputum

* ``fit_scaler(train_rows) -> {"mean": [3], "std": [3], "names": ["age", "spo2", "pack_years"]}``
  (population sd, floored to 1.0 when ~0) from **train rows only**.
* ``save_scaler(scaler, path)`` / ``load_scaler(path)``; default file ``scaler_path(cfg)`` =
  ``<cfg.paths.models>/clin_scaler.json``.
* ``encode(df_rows, scaler) -> float32 (n, 13)``; ``df_rows`` needs ``age, spo2, pack_years, sex,
  smoking`` and the six symptom flags (a dict or Series is taken as one row).
* ``form_to_row(form, cfg=None) -> one-row DataFrame`` for the app (WP8): validates a web form against
  ``cfg.clinical.app_bounds`` and raises ``FormError`` (a ``ValueError`` with ``.errors``: field ->
  message) on any problem. Accepted keys: ``age``, ``spo2``, ``pack_years`` (missing/empty -> 0;
  must be 0 for never smokers), ``sex`` (M/F/male/female), ``smoking`` (never/former/current),
  symptoms either as ``symptoms`` (list or comma-separated string) or as one key per symptom with a
  truthy value (``on``, ``1``, ``true``, ``yes``, True).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

from resprisk.data.labels import SMOKING, SYMPTOMS

NUMERIC = ["age", "spo2", "pack_years"]
CLINICAL_NAMES: list[str] = ["age_z", "spo2_z", "pack_years_z", "sex_m",
                             "smoking_never", "smoking_former", "smoking_current", *SYMPTOMS]
ROW_COLUMNS = [*NUMERIC, "sex", "smoking", *SYMPTOMS]
SCALER_FILE = "clin_scaler.json"
STD_FLOOR = 1e-8


def scaler_path(cfg) -> Path:
    return cfg.resolve(cfg.paths.models) / SCALER_FILE


def _as_frame(df_rows) -> pd.DataFrame:
    if isinstance(df_rows, pd.DataFrame):
        return df_rows
    if isinstance(df_rows, pd.Series):
        return df_rows.to_frame().T
    if isinstance(df_rows, Mapping):
        return pd.DataFrame([dict(df_rows)])
    return pd.DataFrame(df_rows)


def fit_scaler(train_rows) -> dict:
    df = _as_frame(train_rows)
    X = df[NUMERIC].to_numpy(dtype=np.float64)
    if len(X) == 0:
        raise ValueError("fit_scaler needs at least one train row")
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std > STD_FLOOR, std, 1.0)
    return {"mean": mean.tolist(), "std": std.tolist(), "names": list(NUMERIC)}


def save_scaler(scaler: dict, path: str | os.PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"mean": [float(v) for v in scaler["mean"]], "std": [float(v) for v in scaler["std"]],
               "names": list(scaler["names"])}
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return path


def load_scaler(path: str | os.PathLike) -> dict:
    scaler = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("mean", "std", "names"):
        if key not in scaler:
            raise ValueError(f"clinical scaler {path} lacks key {key!r}")
    if list(scaler["names"]) != NUMERIC:
        raise ValueError(f"clinical scaler {path} names {scaler['names']} != {NUMERIC}")
    return scaler


def encode(df_rows, scaler: dict) -> np.ndarray:
    df = _as_frame(df_rows)
    missing = [c for c in ROW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"encode: rows lack columns {missing}")
    n = len(df)
    out = np.zeros((n, len(CLINICAL_NAMES)), dtype=np.float32)
    mean = np.asarray(scaler["mean"], dtype=np.float64)
    std = np.asarray(scaler["std"], dtype=np.float64)
    out[:, 0:3] = (df[NUMERIC].to_numpy(dtype=np.float64) - mean) / std
    out[:, 3] = df["sex"].astype(str).str.strip().str.upper().eq("M").to_numpy()
    smoking = df["smoking"].astype(str).str.strip().str.lower()
    bad = sorted(set(smoking) - set(SMOKING))
    if bad:
        raise ValueError(f"encode: unknown smoking values {bad}; expected {SMOKING}")
    for j, s in enumerate(SMOKING):
        out[:, 4 + j] = smoking.eq(s).to_numpy()
    out[:, 7:] = df[SYMPTOMS].fillna(0).astype(float).to_numpy() > 0.5
    return out.astype(np.float32)


# ---------------------------------------------------------------- app form
class FormError(ValueError):
    def __init__(self, errors: dict[str, str]):
        self.errors = dict(errors)
        super().__init__("; ".join(f"{k}: {v}" for k, v in self.errors.items()))


_TRUE = {"1", "true", "on", "yes", "y", "checked"}
_FALSE = {"", "0", "false", "off", "no", "n", "none"}


def _truthy(v: Any) -> Optional[bool]:
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return bool(v)
    s = str(v).strip().lower()
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    return None


def _number(form: Mapping, key: str, errors: dict, bounds, default: Optional[float] = None) -> Optional[float]:
    raw = form.get(key)
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        if default is not None:
            return default
        errors[key] = "required"
        return None
    try:
        v = float(raw)
    except (TypeError, ValueError):
        errors[key] = f"not a number: {raw!r}"
        return None
    if not np.isfinite(v):
        errors[key] = "not a finite number"
        return None
    lo, hi = float(bounds[0]), float(bounds[1])
    if not lo <= v <= hi:
        errors[key] = f"must be between {lo:g} and {hi:g}"
        return None
    return v


def form_to_row(form: Mapping, cfg=None) -> pd.DataFrame:
    if cfg is None:
        from resprisk import config
        cfg = config.load()
    b = cfg.clinical.app_bounds
    errors: dict[str, str] = {}
    age = _number(form, "age", errors, b.age)
    spo2 = _number(form, "spo2", errors, b.spo2)
    pack = _number(form, "pack_years", errors, b.pack_years, default=0.0)

    sex_raw = str(form.get("sex", "") or "").strip().upper()
    sex = {"M": "M", "MALE": "M", "F": "F", "FEMALE": "F"}.get(sex_raw)
    if sex is None:
        errors["sex"] = "must be M or F"
    smoking = str(form.get("smoking", "") or "").strip().lower()
    if smoking not in SMOKING:
        errors["smoking"] = f"must be one of {', '.join(SMOKING)}"
    elif smoking == "never" and pack is not None and pack > 0:
        errors["pack_years"] = "must be 0 for a never smoker"

    flags = {s: 0 for s in SYMPTOMS}
    listed = form.get("symptoms")
    if listed is not None and not isinstance(listed, bool):
        items = listed.split(",") if isinstance(listed, str) else list(listed)
        for item in items:
            name = str(item).strip().lower().replace(" ", "_").replace("-", "_")
            if not name:
                continue
            if name == "dyspnea":
                name = "dyspnoea"
            if name not in flags:
                errors["symptoms"] = f"unknown symptom {item!r}; expected {', '.join(SYMPTOMS)}"
                continue
            flags[name] = 1
    for s in SYMPTOMS:
        if s in form:
            t = _truthy(form[s])
            if t is None:
                errors[s] = f"not a yes/no value: {form[s]!r}"
            elif t:
                flags[s] = 1
    if errors:
        raise FormError(errors)
    row = {"age": float(age), "spo2": float(spo2), "pack_years": float(pack), "sex": sex, "smoking": smoking, **flags}
    return pd.DataFrame([row], columns=ROW_COLUMNS)
