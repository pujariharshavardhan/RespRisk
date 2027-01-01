"""Fixed label order (build_plan section 1.5). Owner: WP1. Read only for every other WP.

Index = class id everywhere (targets, softmax columns, confusion matrices, ``predict_proba``).

``FEATURE_NAMES`` (70) is exported by ``resprisk.features.handcrafted`` (WP3) and ``CLINICAL_NAMES`` (13)
by ``resprisk.clinical.encode`` (WP4); both are re-exported here lazily.
"""
from __future__ import annotations

from typing import Any

DISEASE: list[str] = ["asthma", "bronchial", "copd", "healthy", "pneumonia"]
DISEASE_DISPLAY: dict[str, str] = {
    "asthma": "Asthma",
    "bronchial": "Bronchial",
    "copd": "COPD",
    "healthy": "Healthy",
    "pneumonia": "Pneumonia",
}
# Asthma Detection Dataset v2 folder names (never renamed on disk) -> label.
ASTHMA_FOLDER_TO_LABEL: dict[str, str] = {
    "Asthma": "asthma",
    "Bronchial": "bronchial",
    "COPD": "copd",
    "Healthy": "healthy",
    "Pneumonia": "pneumonia",
}
LABEL_TO_ASTHMA_FOLDER: dict[str, str] = {v: k for k, v in ASTHMA_FOLDER_TO_LABEL.items()}

RISK: list[str] = ["low", "moderate", "high"]
RISK_DISPLAY: dict[str, str] = {"low": "Low", "moderate": "Moderate", "high": "High"}

SMOKING: list[str] = ["never", "former", "current"]
SYMPTOMS: list[str] = ["cough", "wheeze", "dyspnoea", "fever", "chest_pain", "sputum"]

NUM_DISEASE: int = 5
NUM_RISK: int = 3
NUM_HAND: int = 70
NUM_CLIN: int = 13

DISPLAY: dict[str, str] = {**DISEASE_DISPLAY, **RISK_DISPLAY}

_DISEASE_LOOKUP = {**{k: i for i, k in enumerate(DISEASE)},
                   **{v.lower(): DISEASE.index(k) for k, v in DISEASE_DISPLAY.items()}}
_RISK_LOOKUP = {**{k: i for i, k in enumerate(RISK)},
                **{v.lower(): RISK.index(k) for k, v in RISK_DISPLAY.items()}}


def label_to_index(label: str) -> int:
    """Disease label (key ``"copd"``, display ``"COPD"`` or folder name) -> class id."""
    try:
        return _DISEASE_LOOKUP[str(label).strip().lower()]
    except KeyError:
        raise ValueError(f"unknown disease label {label!r}; expected one of {DISEASE}") from None


def index_to_label(index: int) -> str:
    return DISEASE[int(index)]


def risk_to_index(tier: str) -> int:
    """Risk tier (``"low"`` / ``"Low"`` ...) -> class id."""
    try:
        return _RISK_LOOKUP[str(tier).strip().lower()]
    except KeyError:
        raise ValueError(f"unknown risk tier {tier!r}; expected one of {RISK}") from None


def index_to_risk(index: int) -> str:
    return RISK[int(index)]


def display(label: str) -> str:
    """Display name for a disease label or risk tier key."""
    return DISPLAY[str(label).strip().lower()]


def __getattr__(name: str) -> Any:  # lazy re-exports owned by WP3 / WP4
    if name == "FEATURE_NAMES":
        from resprisk.features.handcrafted import FEATURE_NAMES
        return FEATURE_NAMES
    if name == "CLINICAL_NAMES":
        from resprisk.clinical.encode import CLINICAL_NAMES
        return CLINICAL_NAMES
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
