"""Configuration loader (spec AC-0.2, build_plan section 1.2). Owner: WP1.

Usage::

    from resprisk import config
    cfg = config.load()                                  # ./config.yaml (falls back to the repo copy)
    cfg = config.load(exp="F", quick=True)               # merge configs/F.yaml, switch to quick paths
    cfg = config.load(overrides={"paths": {"asthma_raw": "tests/fixtures/audio/asthma"}})
    cfg = config.load(overrides={"paths.asthma_raw": "tests/fixtures/audio/asthma"})   # dotted keys work too
    cfg.mel.n_mels, cfg.clinical.age.copd, cfg.exp.heads, cfg.quick_mode

Precedence (lowest first): ``config.yaml`` < ``configs/<exp>.yaml`` < environment
``RESPRISK_<SECTION>__<KEY>[__<SUBKEY>]`` (value parsed as YAML, e.g. ``RESPRISK_CPU__THREADS=8``)
< ``overrides`` < quick path swap.

Quick mode (``quick=True``) replaces ``paths.results``, ``paths.cache`` and ``paths.aug_bank`` with
``quick.results/cache/aug_bank`` unless the caller set that path explicitly (env or overrides), and
sets ``cfg.quick_mode = True``. Paths derived from ``paths.results`` in ``config.yaml``
(``models``, ``preds``, ``runs``, ``eda``) follow the final ``paths.results`` (so ``--quick`` and
``--results DIR`` move them too) unless set explicitly.

Paths stay strings as written (relative to the repo root, POSIX). Use ``cfg.resolve(p)`` to get an
absolute ``Path`` (relative paths are taken from ``cfg.root``, the directory holding config.yaml) and
``cfg.relative(p)`` to get the repo-relative POSIX string used in the split / index tables.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, PrivateAttr

ENV_PREFIX = "RESPRISK_"
REPO_ROOT = Path(__file__).resolve().parent.parent
QUICK_PATH_KEYS = ("results", "cache", "aug_bank")
# Committed data artefacts redirected under <quick.results>/data/ in quick mode (coordinator, wave B).
QUICK_DATA_KEYS = ("split_file", "cv_file", "qc_removed", "clinical", "combined")
CLASS_KEYS = ("healthy", "asthma", "bronchial", "pneumonia", "copd")


class Node(BaseModel):
    """Base for every config section: attribute access, plus ``node["key"]`` and ``node.get``."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def __contains__(self, key: str) -> bool:
        return key in type(self).model_fields

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to_dict(self) -> dict:
        return self.model_dump()


# ---------------------------------------------------------------- sections
class Paths(Node):
    asthma_raw: str
    icbhi: str
    splits: str
    split_file: str
    cv_file: str
    qc_removed: str
    clinical: str
    combined: str
    cache: str
    aug_bank: str
    results: str
    models: str
    preds: str
    runs: str
    eda: str
    app_db: str


class Quick(Node):
    results: str
    cache: str
    aug_bank: str
    max_clips_per_class: int
    epochs: int
    cv_folds: int
    aug_bank_size: int
    shap_max_samples: int
    shap_nsamples: int


class Cpu(Node):
    threads: int
    max_epochs: Optional[int] = None
    steps_per_epoch: Optional[int] = None
    cv_max_epochs: int


class Bandpass(Node):
    enabled: bool
    low_hz: float
    high_hz: float
    order: int


class Audio(Node):
    sample_rate: int
    clip_seconds: float
    n_samples: int
    bandpass: Bandpass
    crop: Literal["center", "start"]


class QC(Node):
    clip_threshold: float
    clip_fraction: float
    rms_floor: float


class Mel(Node):
    n_mels: int
    n_fft: int
    hop_length: int
    window: str
    top_db: float
    n_frames: int


class Handcrafted(Node):
    n_mfcc: int
    n_chroma: int
    dim: int


class SpecAugment(Node):
    p: float
    time_masks: int
    time_max: int
    freq_masks: int
    freq_max: int


class Augment(Node):
    bank_size: int
    p_clean: float
    time_stretch: list[float]
    pitch_semitones: float
    snr_db: list[float]
    specaugment: SpecAugment


class Split(Node):
    train: float
    val: float
    test: float
    cv_folds: int
    inner_val: float
    patient_id_regexes: list[str]
    min_id_coverage: float


class Icbhi(Node):
    window_seconds: float
    class_map: dict[str, Optional[str]]
    approximate: list[str]


class NormalProfile(Node):
    """Per-class [mean, sd] of a normal draw, plus clip range and a source note."""

    healthy: list[float]
    asthma: list[float]
    bronchial: list[float]
    pneumonia: list[float]
    copd: list[float]
    background: list[float]
    clip: list[float]
    source: str = ""


class SmokingProfile(Node):
    """Per-class probabilities of [never, former, current]."""

    healthy: list[float]
    asthma: list[float]
    bronchial: list[float]
    pneumonia: list[float]
    copd: list[float]
    background: list[float]
    source: str = ""


class PackYearsMedian(Node):
    healthy: float
    asthma: float
    bronchial: float
    pneumonia: float
    copd: float
    background: float


class PackYears(Node):
    median: PackYearsMedian
    log_sd: float
    clip: list[float]
    source: str = ""


class SymptomRow(Node):
    healthy: float
    asthma: float
    bronchial: float
    pneumonia: float
    copd: float
    background: float


class Symptoms(Node):
    cough: SymptomRow
    wheeze: SymptomRow
    dyspnoea: SymptomRow
    fever: SymptomRow
    chest_pain: SymptomRow
    sputum: SymptomRow
    source: str = ""


class DiagnosisPoints(Node):
    healthy: int
    bronchial: int
    asthma: int
    pneumonia: int
    copd: int


class SmokingPoints(Node):
    never: int
    former: int
    current: int


class PackYearsBonus(Node):
    threshold: float
    points: int


class SymptomPoints(Node):
    dyspnoea: int
    fever: int
    chest_pain: int
    cap: int


class TierCutoffs(Node):
    moderate_min: int
    high_min: int


class Risk(Node):
    diagnosis_points: DiagnosisPoints
    spo2_points: list[list[float]]
    age_points: list[list[float]]
    smoking_points: SmokingPoints
    pack_years_bonus: PackYearsBonus
    symptom_points: SymptomPoints
    tier_cutoffs: TierCutoffs
    cutoff_search: int


class AppBounds(Node):
    age: list[float]
    spo2: list[float]
    pack_years: list[float]


class Clinical(Node):
    background_share: float
    leakage_max_val_accuracy: float
    min_tier_share: float
    age: NormalProfile
    spo2: NormalProfile
    smoking: SmokingProfile
    pack_years: PackYears
    symptoms: Symptoms
    sex_p_male: float
    risk: Risk
    app_bounds: AppBounds


class Cnn(Node):
    filters: list[int]
    kernel: int
    pool: int
    dropout: float
    l2: float


class Encoder(Node):
    units: list[int]
    dropout: float


class Fusion(Node):
    units: int
    dropout: float
    gated_projection: int
    modality_dropout: float = 0.0   # p of zeroing the clinical projection per sample in training (F_md)


class Heads(Node):
    disease: int
    risk: int


class Model(Node):
    cnn: Cnn
    bilstm_units: int
    attention_units: int
    hand_encoder: Encoder
    clin_encoder: Encoder
    fusion: Fusion
    heads: Heads


class Focal(Node):
    enabled: bool
    gamma: float


class ReduceLR(Node):
    factor: float
    patience: int


class Train(Node):
    optimizer: str
    lr: float
    clipnorm: float
    batch_size: int
    epochs: int
    label_smoothing: float
    class_weights: bool
    focal: Focal
    l2: float
    lambda_risk: float
    reduce_lr: ReduceLR
    early_stopping_patience: int
    monitor: str
    b3_min_val_macro_f1: float


class RF(Node):
    n_estimators: int
    min_samples_leaf: int


class XGB(Node):
    n_estimators: int
    max_depth: int
    learning_rate: float


class Classical(Node):
    rf: RF
    xgb: XGB


class Eval(Node):
    timing_runs: int
    timing_warmup: int
    calibration_bins: int
    temperature_grid: list[float]
    ablation_shares: list[float]
    mcnemar_pairs: list[list[str]]


class Explain(Node):
    gradcam_layer: str
    clips_per_class: int
    shap_background_k: int
    shap_nsamples: int
    shap_max_samples: int
    shap_waterfalls: int
    sanity_clips: int
    sanity_max_corr: float


class App(Node):
    exp: str = "F"
    max_upload_mb: float
    history_rows: int
    shap_nsamples: int
    shap_timeout_s: float


class Exp(Node):
    """One experiment (build_plan section 1.4). Branches: A acoustic, B handcrafted, C clinical."""

    id: str
    kind: Literal["classical", "neural"]
    branches: list[Literal["A", "B", "C"]]
    acoustic: Optional[Literal["full", "cnn_only", "no_attention"]] = None
    fusion: Literal["concat", "gated", "none"]
    heads: list[Literal["disease", "risk"]]
    lambda_risk: Optional[float] = None


class Config(Node):
    seed: int
    paths: Paths
    quick: Quick
    cpu: Cpu
    audio: Audio
    qc: QC
    mel: Mel
    handcrafted: Handcrafted
    augment: Augment
    split: Split
    icbhi: Icbhi
    clinical: Clinical
    model: Model
    train: Train
    classical: Classical
    eval: Eval
    explain: Explain
    app: App
    exp: Optional[Exp] = None
    quick_mode: bool = False

    _root: Path = PrivateAttr(default=REPO_ROOT)
    _config_path: Optional[Path] = PrivateAttr(default=None)

    @property
    def root(self) -> Path:
        """Repo root: the directory that holds the loaded config.yaml."""
        return self._root

    @property
    def config_path(self) -> Optional[Path]:
        return self._config_path

    def resolve(self, p: str | os.PathLike) -> Path:
        """Absolute path; relative paths are taken from ``cfg.root``."""
        path = Path(p)
        return path if path.is_absolute() else (self._root / path)

    def relative(self, p: str | os.PathLike) -> str:
        """POSIX path relative to ``cfg.root`` when inside it, else the absolute POSIX path."""
        path = self.resolve(p).resolve()
        try:
            return path.relative_to(self._root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()


# ---------------------------------------------------------------- helpers
def deep_merge(base: dict, extra: dict) -> dict:
    """Recursive dict merge; ``extra`` wins; lists and scalars are replaced, not merged."""
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _set_dotted(d: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = d
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def _flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    """{"a": {"b": 1}} -> {"a.b": 1}; dotted keys pass through."""
    out: dict[str, Any] = {}
    for key, value in d.items():
        full = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            out.update(_flatten(value, full + "."))
        else:
            out[full] = value
    return out


def _parse_env_value(text: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def env_overrides(environ: Optional[dict] = None, sections: Optional[set] = None) -> dict[str, Any]:
    """Dotted overrides from ``RESPRISK_<SECTION>__<KEY>`` variables (keys lower-cased)."""
    environ = os.environ if environ is None else environ
    out: dict[str, Any] = {}
    for name, value in environ.items():
        if not name.startswith(ENV_PREFIX):
            continue
        parts = [p.lower() for p in name[len(ENV_PREFIX):].split("__") if p]
        if not parts or (sections is not None and parts[0] not in sections):
            continue
        out[".".join(parts)] = _parse_env_value(value)
    return out


def _find_config(path: str | os.PathLike) -> Path:
    p = Path(path)
    if p.is_file():
        return p.resolve()
    if not p.is_absolute() and (REPO_ROOT / p).is_file():
        return (REPO_ROOT / p).resolve()
    raise FileNotFoundError(f"config file not found: {path}")


def experiment_ids(root: Path = REPO_ROOT) -> list[str]:
    return sorted(p.stem for p in (Path(root) / "configs").glob("*.yaml"))


def load(path: str | os.PathLike = "config.yaml", exp: Optional[str] = None, quick: bool = False,
         overrides: Optional[dict] = None) -> Config:
    """Load ``config.yaml`` (+ ``configs/<exp>.yaml``, env, overrides, quick swap) into a ``Config``."""
    cfg_path = _find_config(path)
    root = cfg_path.parent
    with open(cfg_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if exp:
        exp_path = root / "configs" / f"{exp}.yaml"
        if not exp_path.is_file():
            raise ValueError(f"unknown experiment id {exp!r}; known: {experiment_ids(root)}")
        with open(exp_path, encoding="utf-8") as fh:
            raw = deep_merge(raw, yaml.safe_load(fh) or {})

    base_results = str(raw.get("paths", {}).get("results", "results"))

    explicit: dict[str, Any] = {}
    explicit.update(env_overrides(sections=set(raw.keys()) | {"exp"}))
    explicit.update(_flatten(overrides or {}))
    for dotted, value in explicit.items():
        _set_dotted(raw, dotted, value)
    explicit_paths = {k.split(".", 1)[1] for k in explicit if k.startswith("paths.")}

    if quick:
        for key in QUICK_PATH_KEYS:
            if key not in explicit_paths:
                raw["paths"][key] = raw["quick"][key]
        # Data artefacts that a full run commits (split, folds, qc list, clinical, combined)
        # must not be written into the repo by a quick run: move them under <quick.results>/data/.
        quick_data_dir = str(raw["quick"]["results"]).rstrip("/") + "/data"
        for key in QUICK_DATA_KEYS:
            if key not in explicit_paths and isinstance(raw["paths"].get(key), str):
                raw["paths"][key] = quick_data_dir + "/" + os.path.basename(raw["paths"][key])
        if "splits" not in explicit_paths:
            raw["paths"]["splits"] = quick_data_dir
    raw["quick_mode"] = bool(quick)

    final_results = str(raw["paths"]["results"])
    if final_results != base_results:
        prefix = base_results.rstrip("/") + "/"
        for key, value in list(raw["paths"].items()):
            if key in explicit_paths or key == "results" or not isinstance(value, str):
                continue
            if value.startswith(prefix):
                raw["paths"][key] = final_results.rstrip("/") + "/" + value[len(prefix):]

    cfg = Config.model_validate(raw)
    cfg._root = root
    cfg._config_path = cfg_path
    return cfg
