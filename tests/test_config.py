"""Config, experiment configs, seed and CLI registry (spec AC-0.2/0.4/0.5, build_plan 1.2-1.4). Owner: WP1."""
from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from resprisk import cli, config

REPO_ROOT = Path(__file__).resolve().parent.parent

# Literal copy of build_plan section 1.2 (written independently of config.yaml).
EXPECTED = {
    "seed": 42,
    "paths": {"asthma_raw": "data/raw/asthma", "icbhi": "data/icbhi", "splits": "data/splits",
              "split_file": "data/splits/asthma_split.csv", "cv_file": "data/splits/cv_folds.csv",
              "qc_removed": "data/qc_removed.csv", "clinical": "data/clinical.csv",
              "combined": "data/combined.csv", "cache": "data/cache", "aug_bank": "data/aug_bank",
              "results": "results", "models": "results/models", "preds": "results/preds",
              "runs": "results/runs", "eda": "results/eda", "app_db": "app/predictions.db"},
    "quick": {"results": "results_quick", "cache": "data/cache_quick", "aug_bank": "data/aug_bank_quick",
              "max_clips_per_class": 40, "epochs": 2, "cv_folds": 2, "aug_bank_size": 1,
              "shap_max_samples": 8, "shap_nsamples": 32},
    "cpu": {"threads": 2, "max_epochs": None, "steps_per_epoch": None, "cv_max_epochs": 40},
    "audio": {"sample_rate": 16000, "clip_seconds": 4.0, "n_samples": 64000,
              "bandpass": {"enabled": False, "low_hz": 50, "high_hz": 2500, "order": 4}, "crop": "center"},
    "qc": {"clip_threshold": 0.99, "clip_fraction": 0.10, "rms_floor": 0.005},
    "mel": {"n_mels": 128, "n_fft": 1024, "hop_length": 256, "window": "hamming", "top_db": 80, "n_frames": 251},
    "handcrafted": {"n_mfcc": 20, "n_chroma": 12, "dim": 70},
    "augment": {"bank_size": 4, "p_clean": 0.2, "time_stretch": [0.9, 1.1], "pitch_semitones": 2.0,
                "snr_db": [15, 30],
                "specaugment": {"p": 0.5, "time_masks": 2, "time_max": 20, "freq_masks": 2, "freq_max": 16}},
    "split": {"train": 0.70, "val": 0.15, "test": 0.15, "cv_folds": 5, "inner_val": 0.15,
              "patient_id_regexes": [r"^(?P<pid>[^/]+/P\d+)(?=[A-Za-z])", r"^(?P<pid>[A-Za-z]+\d+)[_-]", r"^(?P<pid>\d+)[_-]",
                                     r"^(?P<pid>[A-Za-z]+_\d+)_"],
              "min_id_coverage": 0.5},
    "icbhi": {"window_seconds": 4.0,
              "class_map": {"COPD": "copd", "Pneumonia": "pneumonia", "Asthma": "asthma", "Healthy": "healthy",
                            "Bronchiectasis": "bronchial", "Bronchiolitis": "bronchial", "URTI": None,
                            "LRTI": None},
              "approximate": ["Bronchiectasis", "Bronchiolitis"]},
    "clinical": {
        "background_share": 0.25,
        "leakage_max_val_accuracy": 0.70,
        "min_tier_share": 0.15,
        "age": {"healthy": [35, 12], "asthma": [30, 15], "bronchial": [45, 15], "pneumonia": [55, 20],
                "copd": [65, 9], "background": [45, 20], "clip": [5, 90], "source": ""},
        "spo2": {"healthy": [97.5, 1.0], "asthma": [95.5, 1.8], "bronchial": [95.5, 1.5],
                 "pneumonia": [92.5, 2.8], "copd": [92.0, 2.5], "background": [95, 3], "clip": [82, 100],
                 "source": ""},
        "smoking": {"healthy": [0.70, 0.15, 0.15], "asthma": [0.60, 0.25, 0.15], "bronchial": [0.45, 0.30, 0.25],
                    "pneumonia": [0.50, 0.30, 0.20], "copd": [0.15, 0.45, 0.40],
                    "background": [0.45, 0.30, 0.25], "source": ""},
        "pack_years": {"median": {"healthy": 10, "asthma": 10, "bronchial": 10, "pneumonia": 10, "copd": 30,
                                  "background": 12}, "log_sd": 0.6, "clip": [0, 120], "source": ""},
        "symptoms": {
            "cough": {"healthy": 0.10, "asthma": 0.60, "bronchial": 0.75, "pneumonia": 0.80, "copd": 0.70, "background": 0.45},
            "wheeze": {"healthy": 0.10, "asthma": 0.80, "bronchial": 0.45, "pneumonia": 0.25, "copd": 0.60, "background": 0.35},
            "dyspnoea": {"healthy": 0.05, "asthma": 0.55, "bronchial": 0.40, "pneumonia": 0.60, "copd": 0.75, "background": 0.40},
            "fever": {"healthy": 0.05, "asthma": 0.10, "bronchial": 0.30, "pneumonia": 0.75, "copd": 0.15, "background": 0.25},
            "chest_pain": {"healthy": 0.05, "asthma": 0.20, "bronchial": 0.25, "pneumonia": 0.50, "copd": 0.25, "background": 0.25},
            "sputum": {"healthy": 0.05, "asthma": 0.25, "bronchial": 0.60, "pneumonia": 0.55, "copd": 0.65, "background": 0.35},
            "source": "",
        },
        "sex_p_male": 0.5,
        "risk": {
            "diagnosis_points": {"healthy": 0, "bronchial": 1, "asthma": 2, "pneumonia": 3, "copd": 3},
            "spo2_points": [[96, 0], [94, 1], [92, 2], [-1, 3]],
            "age_points": [[65, 2], [40, 1], [-1, 0]],
            "smoking_points": {"never": 0, "former": 1, "current": 2},
            "pack_years_bonus": {"threshold": 20, "points": 1},
            "symptom_points": {"dyspnoea": 1, "fever": 1, "chest_pain": 1, "cap": 3},
            "tier_cutoffs": {"moderate_min": 4, "high_min": 8},
            "cutoff_search": 2,
        },
        "app_bounds": {"age": [1, 100], "spo2": [70, 100], "pack_years": [0, 150]},
    },
    "model": {"cnn": {"filters": [32, 64, 128, 128], "kernel": 3, "pool": 2, "dropout": 0.2, "l2": 1.0e-4},
              "bilstm_units": 128, "attention_units": 128,
              "hand_encoder": {"units": [128, 128], "dropout": 0.3},
              "clin_encoder": {"units": [64, 64], "dropout": 0.2},
              "fusion": {"units": 256, "dropout": 0.3, "gated_projection": 128, "modality_dropout": 0.0},
              "heads": {"disease": 5, "risk": 3}},
    "train": {"optimizer": "adam", "lr": 3.0e-4, "clipnorm": 5.0, "batch_size": 16, "epochs": 80,
              "label_smoothing": 0.05, "class_weights": True, "focal": {"enabled": False, "gamma": 2.0},
              "l2": 1.0e-4, "lambda_risk": 1.0, "reduce_lr": {"factor": 0.5, "patience": 4},
              "early_stopping_patience": 12, "monitor": "val_macro_f1", "b3_min_val_macro_f1": 0.40},
    "classical": {"rf": {"n_estimators": 300, "min_samples_leaf": 3},
                  "xgb": {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.1}},
    "eval": {"timing_runs": 30, "timing_warmup": 3, "calibration_bins": 15, "temperature_grid": [0.5, 5.0, 0.01],
             "ablation_shares": [0.0, 0.25, 0.5], "mcnemar_pairs": [["F", "B3"], ["F", "A7"], ["F", "A5"]]},
    "explain": {"gradcam_layer": "conv_block4", "clips_per_class": 2, "shap_background_k": 20,
                "shap_nsamples": 256, "shap_max_samples": 182, "shap_waterfalls": 3, "sanity_clips": 10,
                "sanity_max_corr": 0.5},
    "app": {"exp": "F_md", "max_upload_mb": 10, "history_rows": 5, "shap_nsamples": 128, "shap_timeout_s": 8},
}

# build_plan section 1.4: id -> (kind, branches, acoustic, fusion, heads, lambda_risk)
EXPERIMENTS = {
    "B1": ("classical", ["B"], None, "none", ["disease"], None),
    "B2": ("classical", ["C"], None, "none", ["disease", "risk"], None),
    "B3": ("neural", ["A", "B"], "full", "concat", ["disease"], None),
    "A1": ("neural", ["A"], "full", "none", ["disease"], None),
    "A2": ("neural", ["B"], None, "none", ["disease"], None),
    "A3": ("neural", ["A", "B"], "cnn_only", "concat", ["disease"], None),
    "A4": ("neural", ["A", "B"], "no_attention", "concat", ["disease"], None),
    "A5": ("neural", ["A", "B", "C"], "full", "gated", ["disease"], None),
    "A6": ("neural", ["A", "B", "C"], "full", "gated", ["risk"], None),
    "A7": ("neural", ["A", "B", "C"], "full", "concat", ["disease", "risk"], 1.0),
    "F": ("neural", ["A", "B", "C"], "full", "gated", ["disease", "risk"], 1.0),
    "F_l05": ("neural", ["A", "B", "C"], "full", "gated", ["disease", "risk"], 0.5),
    "F_l20": ("neural", ["A", "B", "C"], "full", "gated", ["disease", "risk"], 2.0),
    "F_md": ("neural", ["A", "B", "C"], "full", "gated", ["disease", "risk"], 1.0),
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    import os
    for name in list(os.environ):
        if name.startswith(config.ENV_PREFIX):
            monkeypatch.delenv(name)


def _walk(expected, actual, path=""):
    if isinstance(expected, dict):
        assert set(actual.keys()) == set(expected.keys()), f"{path}: keys differ"
        for k, v in expected.items():
            _walk(v, actual[k], f"{path}.{k}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, (e, a) in enumerate(zip(expected, actual)):
            _walk(e, a, f"{path}[{i}]")
    elif isinstance(expected, float) or isinstance(actual, float):
        assert actual == pytest.approx(expected), path
    else:
        assert actual == expected, path


# ---------------------------------------------------------------- config.yaml values
def test_yaml_matches_build_plan_exactly():
    raw = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    _walk(EXPECTED, raw)


def test_loaded_config_matches_every_value():
    cfg = config.load()
    dumped = cfg.model_dump()
    assert dumped.pop("exp") is None
    assert dumped.pop("quick_mode") is False
    _walk(EXPECTED, dumped)


def test_attribute_access_spot_values():
    cfg = config.load()
    assert cfg.audio.n_samples == cfg.audio.sample_rate * cfg.audio.clip_seconds == 64000
    assert cfg.mel.n_frames == 1 + cfg.audio.n_samples // cfg.mel.hop_length == 251
    assert cfg.handcrafted.dim == 2 * (cfg.handcrafted.n_mfcc + 1 + 1 + 1 + cfg.handcrafted.n_chroma) == 70
    assert cfg.audio.bandpass.enabled is False
    assert cfg.clinical.risk.tier_cutoffs.high_min == 8
    assert cfg.clinical["age"]["copd"] == [65, 9]
    assert cfg.icbhi.class_map["URTI"] is None
    assert cfg.split.train + cfg.split.val + cfg.split.test == pytest.approx(1.0)
    assert cfg.eval.mcnemar_pairs[0] == ["F", "B3"]
    assert cfg.root == REPO_ROOT and cfg.resolve("data").is_absolute()
    assert cfg.relative(REPO_ROOT / "data" / "x.wav") == "data/x.wav"


@pytest.mark.parametrize("cls", ["healthy", "asthma", "bronchial", "pneumonia", "copd", "background"])
def test_profile_rows(cls):
    """The five class profile rows (+ background) of spec section 3.1."""
    c = config.load().clinical
    e = EXPECTED["clinical"]
    assert c.age[cls] == e["age"][cls]
    assert c.spo2[cls] == pytest.approx(e["spo2"][cls])
    assert c.smoking[cls] == pytest.approx(e["smoking"][cls])
    assert sum(c.smoking[cls]) == pytest.approx(1.0)
    assert c.pack_years.median[cls] == e["pack_years"]["median"][cls]
    for sym in ("cough", "wheeze", "dyspnoea", "fever", "chest_pain", "sputum"):
        assert c.symptoms[sym][cls] == pytest.approx(e["symptoms"][sym][cls])


def test_symptom_table_and_risk_points():
    c = config.load().clinical
    assert [s for s in c.symptoms.model_fields if s != "source"] == \
        ["cough", "wheeze", "dyspnoea", "fever", "chest_pain", "sputum"]
    assert c.symptoms.fever.pneumonia == 0.75 and c.symptoms.wheeze.asthma == 0.80
    r = c.risk
    assert r.diagnosis_points.model_dump() == {"healthy": 0, "bronchial": 1, "asthma": 2, "pneumonia": 3, "copd": 3}
    assert r.spo2_points == [[96, 0], [94, 1], [92, 2], [-1, 3]]
    assert r.age_points == [[65, 2], [40, 1], [-1, 0]]
    assert r.smoking_points.model_dump() == {"never": 0, "former": 1, "current": 2}
    assert (r.pack_years_bonus.threshold, r.pack_years_bonus.points) == (20, 1)
    assert r.symptom_points.model_dump() == {"dyspnoea": 1, "fever": 1, "chest_pain": 1, "cap": 3}
    assert (r.tier_cutoffs.moderate_min, r.tier_cutoffs.high_min, r.cutoff_search) == (4, 8, 2)
    # max points: 3 diagnosis + 3 spo2 + 2 age + 2 smoking + 1 bonus + 3 symptoms = 14
    assert 3 + 3 + 2 + 2 + 1 + r.symptom_points.cap == 14


# ---------------------------------------------------------------- experiments
def test_experiment_files_complete():
    assert sorted(config.experiment_ids()) == sorted(EXPERIMENTS)


@pytest.mark.parametrize("exp_id", sorted(EXPERIMENTS))
def test_experiment_config(exp_id):
    kind, branches, acoustic, fusion, heads, lam = EXPERIMENTS[exp_id]
    cfg = config.load(exp=exp_id)
    e = cfg.exp
    assert (e.id, e.kind, e.branches, e.acoustic, e.fusion, e.heads, e.lambda_risk) == \
        (exp_id, kind, branches, acoustic, fusion, heads, lam)
    raw = yaml.safe_load((REPO_ROOT / "configs" / f"{exp_id}.yaml").read_text(encoding="utf-8"))
    if exp_id == "F_md":   # the one experiment file that also overrides a model key (modality dropout)
        assert set(raw) == {"exp", "model"} and raw["model"] == {"fusion": {"modality_dropout": 0.5}}
        assert cfg.model.fusion.modality_dropout == 0.5
        assert cfg.model_dump(exclude={"exp", "model"}) == config.load().model_dump(exclude={"exp", "model"})
        return
    assert set(raw) == {"exp"}  # experiment files only carry the exp block
    # everything else is untouched
    assert cfg.model_dump(exclude={"exp"}) == config.load().model_dump(exclude={"exp"})


def test_unknown_experiment_rejected():
    with pytest.raises(ValueError, match="unknown experiment"):
        config.load(exp="Z9")


# ---------------------------------------------------------------- overrides, env, quick
def test_overrides_nested_and_dotted():
    cfg = config.load(overrides={"paths": {"asthma_raw": "x/asthma"}, "cpu.threads": 8})
    assert cfg.paths.asthma_raw == "x/asthma" and cfg.cpu.threads == 8


def test_env_override(monkeypatch):
    monkeypatch.setenv("RESPRISK_PATHS__ASTHMA_RAW", "tests/fixtures/audio/asthma")
    monkeypatch.setenv("RESPRISK_CPU__THREADS", "8")
    monkeypatch.setenv("RESPRISK_AUDIO__BANDPASS__ENABLED", "true")
    monkeypatch.setenv("RESPRISK_TRAIN__LR", "1e-3")
    monkeypatch.setenv("RESPRISK_SEED", "7")
    monkeypatch.setenv("RESPRISK_UNRELATED", "ignored")
    cfg = config.load()
    assert cfg.paths.asthma_raw == "tests/fixtures/audio/asthma"
    assert cfg.cpu.threads == 8 and cfg.audio.bandpass.enabled is True
    assert cfg.train.lr == pytest.approx(1e-3) and cfg.seed == 7
    # overrides beat env
    assert config.load(overrides={"cpu.threads": 4}).cpu.threads == 4


def test_bad_override_rejected():
    with pytest.raises(Exception):
        config.load(overrides={"cpu.thread": 8})       # typo -> extra key forbidden
    with pytest.raises(Exception):
        config.load(overrides={"cpu.threads": "many"})  # wrong type


def test_quick_mode_swaps_paths():
    cfg = config.load(quick=True)
    assert cfg.quick_mode is True
    assert (cfg.paths.results, cfg.paths.cache, cfg.paths.aug_bank) == \
        ("results_quick", "data/cache_quick", "data/aug_bank_quick")
    assert (cfg.paths.models, cfg.paths.preds, cfg.paths.runs, cfg.paths.eda) == \
        ("results_quick/models", "results_quick/preds", "results_quick/runs", "results_quick/eda")
    # committed data artefacts are redirected so quick runs never dirty the repo
    assert cfg.paths.split_file == "results_quick/data/asthma_split.csv"
    assert cfg.paths.splits == "results_quick/data"
    assert cfg.paths.clinical == "results_quick/data/clinical.csv"
    assert cfg.paths.combined == "results_quick/data/combined.csv"
    assert cfg.paths.cv_file == "results_quick/data/cv_folds.csv"
    assert cfg.paths.qc_removed == "results_quick/data/qc_removed.csv"
    normal = config.load()
    assert normal.quick_mode is False and normal.paths.results == "results"


def test_explicit_paths_beat_quick_and_results_moves_derived(tmp_path):
    cfg = config.load(quick=True, overrides={"paths.results": "out/r", "paths.models": "elsewhere/m"})
    assert cfg.paths.results == "out/r" and cfg.paths.preds == "out/r/preds"
    assert cfg.paths.models == "elsewhere/m"
    assert cfg.paths.cache == "data/cache_quick"


def test_fixture_cfg(fixture_cfg):
    assert fixture_cfg.quick_mode is True
    assert fixture_cfg.resolve(fixture_cfg.paths.asthma_raw).is_dir()
    assert fixture_cfg.resolve(fixture_cfg.paths.icbhi).is_dir()
    for key in ("results", "cache", "aug_bank", "models", "split_file", "combined", "app_db"):
        assert REPO_ROOT not in Path(getattr(fixture_cfg.paths, key)).resolve().parents, key


def test_tmp_repo(tmp_repo):
    cfg = config.load("config.yaml", exp="F")
    assert cfg.root == tmp_repo.resolve() and cfg.exp.id == "F"


# ---------------------------------------------------------------- seed
def test_seed_everything_reproducible():
    import random

    import tensorflow as tf

    from resprisk.seed import seed_everything

    cfg = config.load()
    assert seed_everything(cfg) == 42
    a = (random.random(), np.random.rand(3), tf.random.uniform((3,)).numpy())
    seed_everything(42, threads=2)
    b = (random.random(), np.random.rand(3), tf.random.uniform((3,)).numpy())
    assert a[0] == b[0]
    np.testing.assert_array_equal(a[1], b[1])
    np.testing.assert_array_equal(a[2], b[2])
    assert tf.config.threading.get_intra_op_parallelism_threads() in (0, 2)


# ---------------------------------------------------------------- CLI registry
def test_cli_registry_lists_15_modules():
    assert len(cli.COMMANDS) == 15 and len(set(cli.COMMANDS)) == 15
    assert set(cli.COMMAND_INFO) == set(cli.COMMANDS)
    assert cli.COMMAND_NAMES == ["download", "qc", "build-split", "eda", "build-features", "make-clinical",
                                 "train", "train-all", "evaluate", "cv", "calibrate", "external", "explain",
                                 "run_all", "app"]


def test_help_lists_all_subcommands():
    out = subprocess.run([sys.executable, "-m", "resprisk", "--help"], capture_output=True, text=True,
                         cwd=REPO_ROOT, timeout=120)
    assert out.returncode == 0, out.stderr
    for name in cli.COMMAND_NAMES:
        assert f"    {name} " in out.stdout, name
    for opt in ("--config", "--exp", "--quick", "--results", "--seed"):
        assert opt in out.stdout


def test_dispatch_to_registered_module(monkeypatch, tmp_path):
    """A real module (here a fake one) gets cfg built from the global options plus its own kwargs."""
    from resprisk import __main__ as entry

    calls = {}
    fake = types.ModuleType("resprisk.data.qc")

    def register(subparsers):
        p = subparsers.add_parser("qc", help="fake qc")
        p.add_argument("--force", action="store_true")

    def main(cfg, **kwargs):
        calls["cfg"], calls["kwargs"] = cfg, kwargs
        return 0

    fake.register, fake.main = register, main
    monkeypatch.setitem(sys.modules, "resprisk.data.qc", fake)
    monkeypatch.setattr("resprisk.seed.seed_everything", lambda *a, **k: 42)
    rc = entry.main(["--quick", "qc", "--force", "--exp", "F", "--results", str(tmp_path), "--seed", "3"])
    assert rc == 0
    cfg = calls["cfg"]
    assert cfg.quick_mode and cfg.exp.id == "F" and cfg.seed == 3
    assert cfg.paths.results == str(tmp_path) and cfg.paths.models == f"{tmp_path}/models"
    assert calls["kwargs"] == {"force": True}
    # a stubbed command exits 2 (use a fake stub so the test never starts a real server)
    stub = types.ModuleType("resprisk.app_cli")

    def stub_register(subparsers):
        raise NotImplementedError("WP8")

    def stub_main(cfg, **kwargs):
        raise NotImplementedError("WP8")

    stub.register, stub.main = stub_register, stub_main
    monkeypatch.setitem(sys.modules, "resprisk.app_cli", stub)
    assert entry.main(["app"]) == 2
