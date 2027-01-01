"""Flask demo app (spec FR-7, contract 2.7). Owner: WP8.

::

    from app.app import create_app
    flask_app = create_app(cfg)          # cfg=None -> resprisk.config.load()
    python -m resprisk app --quick       # serves create_app(cfg) with the quick models (resprisk.app_cli)

Routes: ``/`` (GET form, POST predict), ``/terms``, ``/privacy``, ``/health``. A POST returns the rendered
page, or JSON when the request sends ``Accept: application/json`` (the page's script does this to show
skeleton placeholders while it waits; without script the plain HTML form post works the same way).

Request path: the form is validated with ``resprisk.clinical.encode.form_to_row`` (bounds from
``cfg.clinical.app_bounds``) and the upload is checked and decoded from memory with ``soundfile`` before any
model call; problems give a 400 page (or JSON) with plain-language messages and the form filled in again.
The upload stays in memory: ``InMemoryRequest`` keeps multipart file parts in ``BytesIO`` (Werkzeug would
spool parts over 500 KB to a temporary file) and nothing is written to disk. Then
``resprisk.eval.predict.predict_one(cfg, (wave, sr), form, models)`` (temperature scaling applied),
Grad-CAM (``resprisk.explain.gradcam``) on the disease head, per-request SHAP
(``resprisk.explain.shap_tabular.explain_one``, ``cfg.app.shap_nsamples``) in a worker thread capped at
``cfg.app.shap_timeout_s`` (on timeout the rest of the result is kept and a note replaces the list), a row in
the SQLite history (``app.db``) and the last ``cfg.app.history_rows`` rows under the form.

Models are loaded once per models folder by ``get_models(cfg)`` (a lazy, lock-protected singleton);
``create_app`` calls it at startup and prints one log line.
"""
from __future__ import annotations

import concurrent.futures as cf
import io
import logging
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
from flask import Flask, jsonify, render_template, request
from flask.wrappers import Request
from werkzeug.exceptions import RequestEntityTooLarge

from resprisk.data.labels import DISEASE, DISEASE_DISPLAY, RISK, RISK_DISPLAY, SMOKING, SYMPTOMS
from resprisk.eval import predict as predict_mod

from app import db

log = logging.getLogger("resprisk.app")

APP_DIR = Path(__file__).resolve().parent
DISCLAIMER = "Research prototype, not a medical device. Clinical fields were simulated during training."
GATE_NAMES = ("Audio (spectrogram)", "Hand-crafted audio features", "Clinical form")
SYMPTOM_LABELS = {"cough": "Cough", "wheeze": "Wheeze", "dyspnoea": "Shortness of breath", "fever": "Fever",
                  "chest_pain": "Chest pain", "sputum": "Sputum"}
SMOKING_LABELS = {"never": "Never smoked", "former": "Former smoker", "current": "Current smoker"}
SEX_LABELS = {"F": "Female", "M": "Male"}


def served_exp(cfg) -> str:
    """Experiment id the app serves: ``cfg.app.exp`` when its model file exists, else ``F``.

    The real run showed the plain gated model F collapsing onto the clinical branch; F_md (gated fusion
    with modality dropout) is the model that keeps all three branches in use, so it is the default.
    """
    wanted = str(getattr(getattr(cfg, "app", None), "exp", "F") or "F")
    from resprisk.train import run as train_run
    try:
        if train_run.model_path(cfg, wanted).is_file():
            return wanted
    except Exception:  # noqa: BLE001
        pass
    if wanted != "F":
        log.info("app: model for %s not found, serving F", wanted)
    return "F"
FEATURE_LABELS = {
    "age_z": "Age", "spo2_z": "SpO2", "pack_years_z": "Pack-years", "sex_m": "Sex (male)",
    "smoking_never": "Smoking: never", "smoking_former": "Smoking: former", "smoking_current": "Smoking: current",
    "zcr_mean": "Zero-crossing rate, mean", "zcr_sd": "Zero-crossing rate, spread",
    "centroid_mean": "Spectral centroid, mean", "centroid_sd": "Spectral centroid, spread",
    "bandwidth_mean": "Spectral bandwidth, mean", "bandwidth_sd": "Spectral bandwidth, spread",
    **SYMPTOM_LABELS,
}
FORM_FIELDS = ("age", "spo2", "sex", "smoking", "pack_years")

# ---------------------------------------------------------------- model singleton
_MODELS: dict[str, dict] = {}
_MODELS_LOCK = threading.Lock()


def _models_key(cfg: Any) -> str:
    return str(cfg.resolve(cfg.paths.models))


def _load_all(cfg: Any) -> dict:
    """``predict.load_models`` plus the SHAP background rows, so requests never touch the train cache."""
    models = predict_mod.load_models(cfg, exp=served_exp(cfg))
    try:
        from resprisk.explain import shap_tabular

        path = shap_tabular.background_path(cfg)
        if path.is_file():
            shap_tabular.get_background(cfg, models, save=False)
    except Exception as exc:  # noqa: BLE001 - SHAP is optional for the app
        log.warning("SHAP background not loaded (%s); per-request SHAP will build it on first use", exc)
    return models


def get_models(cfg: Any) -> dict:
    """Models for ``cfg``'s models folder, loaded on first use and then reused (one load per process)."""
    key = _models_key(cfg)
    models = _MODELS.get(key)
    if models is not None:
        return models
    with _MODELS_LOCK:
        models = _MODELS.get(key)
        if models is None:
            t0 = time.time()
            models = _load_all(cfg)
            _MODELS[key] = models
            temp = models.get("temperature")
            msg = (f"resprisk app: models loaded from {cfg.relative(key)} in {time.time() - t0:.1f} s "
                   f"(exp {models.get('exp', 'F')}, temperature {'on' if temp else 'off'}"
                   f"{', quick mode' if getattr(cfg, 'quick_mode', False) else ''})")
            print(msg, flush=True)
            log.info(msg)
    return models


def models_loaded(cfg: Any) -> bool:
    return _models_key(cfg) in _MODELS


def reset_models() -> None:
    """Forget loaded models (tests)."""
    with _MODELS_LOCK:
        _MODELS.clear()


# ---------------------------------------------------------------- uploads in memory
class InMemoryRequest(Request):
    """Multipart file parts go to ``BytesIO``: the upload is never written to a temporary file."""

    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        return io.BytesIO()


class UploadError(ValueError):
    pass


def decode_upload(data: bytes, max_bytes: int, max_mb: float) -> tuple[np.ndarray, int]:
    """Bytes -> ``(float32 samples, sample rate)`` with soundfile, from memory."""
    import soundfile as sf

    if not data:
        raise UploadError("The file is empty. Choose a recording of breathing sounds.")
    if len(data) > max_bytes:
        raise UploadError(f"The file is larger than {max_mb:g} MB. Choose a shorter recording.")
    try:
        wave, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    except Exception:  # noqa: BLE001 - soundfile raises several types for unreadable input
        raise UploadError("We could not read this file as audio. Upload a WAV file (MP3, OGG or FLAC also work "
                          "when your system can decode them).") from None
    wave = np.asarray(wave, dtype=np.float32)
    if wave.size == 0 or int(sr) <= 0:
        raise UploadError("The recording has no samples. Choose another file.")
    if not np.all(np.isfinite(wave)):
        raise UploadError("The recording contains invalid samples. Choose another file.")
    return wave, int(sr)


# ---------------------------------------------------------------- form handling
def raw_form(form: Mapping) -> dict:
    """The submitted values as strings (to fill the form in again) plus the ticked symptoms."""
    out = {k: str(form.get(k, "") or "").strip() for k in FORM_FIELDS}
    getlist = getattr(form, "getlist", None)
    ticked = list(getlist("symptoms")) if getlist else list(form.get("symptoms", []) or [])
    for s in SYMPTOMS:
        if s in form and str(form.get(s)).strip().lower() in {"1", "on", "true", "yes"}:
            ticked.append(s)
    out["symptoms"] = [s for s in SYMPTOMS if s in ticked] + [s for s in ticked if s not in SYMPTOMS]
    return out


def plain_messages(errors: Mapping[str, str], cfg: Any) -> dict[str, str]:
    """``FormError.errors`` -> one plain sentence per form field."""
    b = cfg.clinical.app_bounds
    out: dict[str, str] = {}
    for field, err in errors.items():
        err = str(err)
        if field == "age":
            out["age"] = (f"Enter the age in years, from {b.age[0]:g} to {b.age[1]:g}." if err != "required"
                          else "Enter the age in years.")
        elif field == "spo2":
            out["spo2"] = (f"Enter an SpO2 reading from {b.spo2[0]:g} to {b.spo2[1]:g} percent." if err != "required"
                           else "Enter the SpO2 reading in percent.")
        elif field == "pack_years":
            if "never" in err:
                out["pack_years"] = "Pack-years must be 0 for someone who has never smoked."
            else:
                out["pack_years"] = f"Enter pack-years from {b.pack_years[0]:g} to {b.pack_years[1]:g}."
        elif field == "sex":
            out["sex"] = "Choose female or male."
        elif field == "smoking":
            out["smoking"] = "Choose a smoking status."
        else:
            out["symptoms"] = "Tick only the symptoms listed here."
    return out


def validate_form(raw: Mapping, cfg: Any) -> tuple[Optional[dict], dict[str, str]]:
    """``(form dict for predict_one, {})`` or ``(None, {field: message})``; no model is touched."""
    from resprisk.clinical.encode import FormError, form_to_row

    form = {k: raw.get(k, "") for k in FORM_FIELDS}
    form["symptoms"] = list(raw.get("symptoms", []))
    try:
        form_to_row(form, cfg)
    except FormError as exc:
        return None, plain_messages(exc.errors, cfg)
    return form, {}


# ---------------------------------------------------------------- explanation helpers
def feature_label(name: str) -> str:
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    parts = name.split("_")
    if len(parts) == 3 and parts[0] in ("mfcc", "chroma"):
        kind = "MFCC" if parts[0] == "mfcc" else "Chroma"
        stat = "mean" if parts[1] == "mean" else "spread"
        return f"{kind} {int(parts[2]) + (0 if parts[0] == 'mfcc' else 1)}, {stat}"
    return name.replace("_", " ")


def feature_group(name: str) -> str:
    from resprisk.clinical.encode import CLINICAL_NAMES

    return "form" if name in CLINICAL_NAMES else "audio"


def run_shap(cfg: Any, models: dict, out: Mapping, timeout_s: float) -> tuple[Optional[list], str]:
    """Per-request SHAP top-8 under a thread timeout -> ``(top or None, note)``."""
    from resprisk.explain import shap_tabular

    inputs = {"mel": out["mel"], "hand_scaled": out["hand"], "clin_scaled": out["clin"]}
    pool = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="shap")
    fut = pool.submit(shap_tabular.explain_one, cfg, models, inputs, "disease", int(cfg.app.shap_nsamples))
    try:
        res = fut.result(timeout=float(timeout_s))
    except cf.TimeoutError:
        return None, f"Feature explanation skipped: it took longer than {float(timeout_s):g} s"
    except Exception as exc:  # noqa: BLE001
        log.warning("per-request SHAP failed: %s", exc)
        return None, "Feature explanation unavailable for this request."
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    top = [{"name": n, "label": feature_label(n), "group": feature_group(n), "value": float(v)} for n, v in res["top"]]
    note = (f"Contributions to the probability of {res['class_name']} ({res['prob'] * 100:.0f}%), "
            f"from {res['nsamples']} SHAP samples.")
    return top, note


def gradcam_images(models: dict, out: Mapping) -> tuple[str, str]:
    from resprisk.explain import gradcam

    mel = np.asarray(out["mel"], dtype=np.float32)
    mel_b64 = gradcam.mel_png_base64(mel)
    try:
        hm = gradcam.heatmap(models["explain_F"], {"mel": mel, "hand": out["hand"], "clin": out["clin"]},
                             "disease", None)
        cam_b64 = gradcam.to_png_base64(gradcam.overlay(mel, hm, 0.4))
    except Exception as exc:  # noqa: BLE001
        log.warning("Grad-CAM failed: %s", exc)
        cam_b64 = ""
    return cam_b64, mel_b64


# ---------------------------------------------------------------- about this model
def model_facts(cfg: Any) -> dict:
    """Held-out test accuracy of F from ``table_m_main.csv`` and the test split size, when present."""
    facts: dict[str, Any] = {"accuracy": None, "n_test": None, "quick": bool(getattr(cfg, "quick_mode", False))}
    try:
        import pandas as pd

        path = cfg.resolve(cfg.paths.results) / "table_m_main.csv"
        if path.is_file():
            df = pd.read_csv(path)
            row = df[df["exp"].astype(str) == served_exp(cfg)]
            if len(row) and pd.notna(row["d_accuracy"].iloc[0]):
                facts["accuracy"] = float(row["d_accuracy"].iloc[0])
        preds = predict_mod.load_preds(cfg, served_exp(cfg), "test")
        if preds is not None:
            facts["n_test"] = int(len(preds["y_disease"]))
    except Exception as exc:  # noqa: BLE001
        log.warning("model facts unavailable: %s", exc)
    return facts


# ---------------------------------------------------------------- result building
def _history(cfg: Any) -> list[dict]:
    rows = db.recent(cfg.resolve(cfg.paths.app_db), int(cfg.app.history_rows))
    for r in rows:
        r["disease_display"] = DISEASE_DISPLAY.get(r.get("disease") or "", r.get("disease") or "")
        r["risk_display"] = RISK_DISPLAY.get(r.get("risk_tier") or "", r.get("risk_tier") or "")
        r["when"] = (r.get("ts") or "").replace("T", " ")[:16]
    return rows


def build_result(cfg: Any, models: dict, wave: np.ndarray, sr: int, form: dict, filename: str) -> dict:
    out = predict_mod.predict_one(cfg, (wave, sr), form, models=models, apply_temperature=True)
    cam_b64, mel_b64 = gradcam_images(models, out)
    shap_top, shap_note = run_shap(cfg, models, out, float(cfg.app.shap_timeout_s))
    p_d = [float(x) for x in np.asarray(out["p_disease"]).tolist()]
    p_r = [float(x) for x in np.asarray(out["p_risk"]).tolist()]
    gate = None if out.get("gate") is None else [float(x) for x in np.asarray(out["gate"]).tolist()]
    attn = None if out.get("attn") is None else [float(x) for x in np.asarray(out["attn"]).tolist()]
    order = np.argsort(-np.asarray(p_d))
    top3 = [[DISEASE_DISPLAY[DISEASE[i]], round(p_d[i], 6)] for i in order[:3]]
    risk_idx = RISK.index(out["risk"]) if out.get("risk") else None
    db.insert_prediction(cfg.resolve(cfg.paths.app_db), {
        "filename": filename, "age": float(form["age"]), "spo2": float(form["spo2"]),
        "sex": str(form["sex"]).upper()[:1], "smoking": str(form["smoking"]).lower(),
        "pack_years": float(form.get("pack_years") or 0.0), "symptoms": list(form.get("symptoms", [])),
        "disease": out["disease"], "disease_prob": p_d[DISEASE.index(out["disease"])],
        "risk_tier": out.get("risk"), "risk_prob": None if risk_idx is None else p_r[risk_idx], "top3": top3,
    })
    return {
        "disease": out["disease"], "disease_display": out["disease_display"], "p_disease": p_d,
        "risk": out.get("risk"), "risk_display": out.get("risk_display"), "p_risk": p_r,
        "gate": gate, "attn": attn, "gradcam_png_base64": cam_b64, "mel_png_base64": mel_b64,
        "shap_top": shap_top, "shap_note": shap_note, "temperature_applied": bool(out.get("temperature_applied")),
        "filename": filename, "p_top": p_d[DISEASE.index(out["disease"])],
        "classes": [{"key": k, "label": DISEASE_DISPLAY[k], "p": p_d[i]} for i, k in enumerate(DISEASE)],
        "tiers": [{"key": k, "label": RISK_DISPLAY[k], "p": p_r[i]} for i, k in enumerate(RISK)],
        "gates": None if gate is None else [{"label": GATE_NAMES[i], "share": g} for i, g in enumerate(gate)],
    }


# ---------------------------------------------------------------- factory
def create_app(cfg: Any = None, preload: bool = True) -> Flask:
    if cfg is None:
        from resprisk import config

        cfg = config.load()
    flask_app = Flask(__name__, template_folder=str(APP_DIR / "templates"), static_folder=str(APP_DIR / "static"))
    flask_app.request_class = InMemoryRequest
    max_mb = float(cfg.app.max_upload_mb)
    max_bytes = int(max_mb * 1024 * 1024)
    flask_app.config["MAX_CONTENT_LENGTH"] = max_bytes + 256 * 1024     # room for the form fields
    flask_app.config["MAX_FORM_MEMORY_SIZE"] = max_bytes + 256 * 1024
    flask_app.config["RESPRISK_CFG"] = cfg
    flask_app.json.sort_keys = False
    db.init_db(cfg.resolve(cfg.paths.app_db))
    facts = model_facts(cfg)

    import resprisk

    version = getattr(resprisk, "__version__", "0")

    def page(status: int = 200, **ctx: Any):
        base = {"form": {"age": "", "spo2": "", "sex": "", "smoking": "", "pack_years": "", "symptoms": []},
                "errors": {}, "message": None, "result": None, "history": _history(cfg), "facts": facts,
                "disclaimer": DISCLAIMER, "symptom_labels": SYMPTOM_LABELS, "smoking_labels": SMOKING_LABELS,
                "sex_labels": SEX_LABELS, "bounds": cfg.clinical.app_bounds, "max_mb": max_mb,
                "smoking_options": SMOKING, "symptom_options": SYMPTOMS}
        base.update(ctx)
        return render_template("index.html", **base), status

    def wants_json() -> bool:
        return request.accept_mimetypes.best_match(["text/html", "application/json"]) == "application/json"

    def fail(status: int, raw: dict, errors: dict, message: str):
        if wants_json():
            return jsonify({"error": True, "message": message, "errors": errors, "form": raw}), status
        return page(status, form=raw, errors=errors, message=message)

    @flask_app.errorhandler(RequestEntityTooLarge)
    def too_large(_exc):
        msg = f"The file is larger than {max_mb:g} MB. Choose a shorter recording."
        empty = {"age": "", "spo2": "", "sex": "", "smoking": "", "pack_years": "", "symptoms": []}
        return fail(413, empty, {"audio": msg}, msg)

    @flask_app.get("/")
    def index():
        return page()

    @flask_app.post("/")
    def predict():
        raw = raw_form(request.form)
        form, errors = validate_form(raw, cfg)
        upload = request.files.get("audio")
        wave = sr = None
        filename = ""
        if upload is None or not (upload.filename or "").strip():
            errors["audio"] = "Choose a recording to upload (a WAV file up to %g MB)." % max_mb
        else:
            filename = Path(upload.filename).name[:120]
            try:
                wave, sr = decode_upload(upload.stream.read(max_bytes + 1), max_bytes, max_mb)
            except UploadError as exc:
                errors["audio"] = str(exc)
        if errors:
            n = len(errors)
            message = ("Please fix the field marked below." if n == 1 else f"Please fix the {n} fields marked below.")
            return fail(400, raw, errors, message)
        models = get_models(cfg)
        try:
            result = build_result(cfg, models, wave, sr, form, filename)
        except Exception as exc:  # noqa: BLE001
            log.exception("prediction failed")
            return fail(500, raw, {}, f"Something went wrong while analysing the recording ({type(exc).__name__}).")
        history = _history(cfg)
        if wants_json():
            payload = {k: result[k] for k in ("disease", "disease_display", "p_disease", "risk", "risk_display",
                                              "p_risk", "gate", "gradcam_png_base64", "mel_png_base64",
                                              "shap_top", "shap_note", "attn")}
            payload.update({"form": raw, "disclaimer": DISCLAIMER,
                            "history": [{k: h.get(k) for k in ("id", "ts", "filename", "disease_display",
                                                               "disease_prob", "risk_display", "risk_prob")}
                                        for h in history],
                            "classes": result["classes"], "tiers": result["tiers"], "gates": result["gates"],
                            "temperature_applied": result["temperature_applied"], "filename": filename})
            ctx = {"result": result, "disclaimer": DISCLAIMER, "history": history}
            payload["result_html"] = render_template("_result.html", **ctx)
            payload["history_html"] = render_template("_history.html", **ctx)
            return jsonify(payload)
        return page(200, form=raw, result=result, history=history)

    @flask_app.get("/terms")
    def terms():
        return render_template("terms.html", disclaimer=DISCLAIMER)

    @flask_app.get("/privacy")
    def privacy():
        return render_template("privacy.html", disclaimer=DISCLAIMER, history_rows=int(cfg.app.history_rows),
                               db_path=cfg.relative(cfg.resolve(cfg.paths.app_db)))

    @flask_app.get("/health")
    def health():
        return jsonify({"status": "ok", "model_loaded": models_loaded(cfg), "version": version,
                        "exp": served_exp(cfg), "quick_mode": bool(getattr(cfg, "quick_mode", False))})

    if preload:
        get_models(cfg)
    return flask_app


__all__ = ["create_app", "get_models", "reset_models", "models_loaded", "DISCLAIMER", "InMemoryRequest",
           "decode_upload", "validate_form", "plain_messages"]
