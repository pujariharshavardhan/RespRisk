"""WP8: Flask app (spec FR-7, contract 2.7): routes, validation before any model call, in-memory uploads,
SQLite history, JSON contract, models loaded once, SHAP timeout path, CLI.

Models: the quick models under ``results_quick/`` when ``run_all --quick`` has left them, otherwise untrained
F models built on the fixture set with ``tests.wp6_support.prepare_env`` (numbers are never asserted).
"""
from __future__ import annotations

import base64
import io
import sqlite3
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from tests.conftest import FIXTURE_ASTHMA, FIXTURE_ICBHI, REPO_ROOT, make_fixture_cfg

APP_DIR = REPO_ROOT / "app"
CLIP_MONO = REPO_ROOT / FIXTURE_ASTHMA / "Asthma" / "P101_1.wav"          # 16 kHz mono, 128 KB
CLIP_STEREO = REPO_ROOT / FIXTURE_ASTHMA / "Asthma" / "P102_1.wav"        # 44.1 kHz stereo, 705 KB (> 500 KB spool)
FORM = {"age": "52", "spo2": "94.5", "sex": "F", "smoking": "former", "pack_years": "12",
        "symptoms": ["cough", "dyspnoea"]}
JSON = {"Accept": "application/json"}
CONTRACT_KEYS = {"disease", "disease_display", "p_disease", "risk", "risk_display", "p_risk", "gate",
                 "gradcam_png_base64", "mel_png_base64", "shap_top", "shap_note", "attn", "form", "disclaimer",
                 "history"}


def quick_models_present() -> bool:
    """``results_quick/models`` holds F and both scalers (set ``WP8_FIXTURE_MODELS=1`` to force the fallback)."""
    import os

    if os.environ.get("WP8_FIXTURE_MODELS") == "1":
        return False
    models = REPO_ROOT / "results_quick" / "models"
    return all((models / f).is_file() for f in ("F.keras", "hand_scaler.json", "clin_scaler.json"))


def make_env(base: Path):
    """Config for the app tests: quick models if present, else untrained fixture models; DB under ``base``."""
    from resprisk import config

    base = Path(base)
    (base / "app").mkdir(parents=True, exist_ok=True)
    db_path = (base / "app" / "predictions.db").as_posix()
    if quick_models_present():
        return config.load(REPO_ROOT / "config.yaml", quick=True,
                           overrides={"paths": {"asthma_raw": FIXTURE_ASTHMA, "icbhi": FIXTURE_ICBHI,
                                                "app_db": db_path}})
    from tests.wp6_support import prepare_env

    cfg = make_fixture_cfg(base)
    prepare_env(cfg, neural=("F",), external=False)
    return cfg


def post_data(form: dict | None = None, clip: Path | None = CLIP_MONO, filename: str | None = None,
              payload: bytes | None = None) -> dict:
    data = {k: v for k, v in (form or FORM).items()}
    if payload is not None:
        data["audio"] = (io.BytesIO(payload), filename or "clip.wav")
    elif clip is not None:
        data["audio"] = (io.BytesIO(clip.read_bytes()), filename or clip.name)
    return data


def post(client, form=None, clip=CLIP_MONO, as_json=False, **kw):
    return client.post("/", data=post_data(form, clip, **kw), content_type="multipart/form-data",
                       headers=JSON if as_json else {})


@pytest.fixture(scope="module")
def env(fixture_base):
    return make_env(fixture_base)


@pytest.fixture(scope="module")
def flask_app(env):
    from app.app import create_app

    return create_app(env)


@pytest.fixture
def client(flask_app):
    return flask_app.test_client()


def db_count(cfg) -> int:
    from app import db

    return db.count(cfg.resolve(cfg.paths.app_db))


# ---------------------------------------------------------------- simple routes
def test_health_terms_privacy(client):
    r = client.get("/health")
    assert r.status_code == 200
    j = r.get_json()
    assert j["status"] == "ok" and j["model_loaded"] is True and j["version"]
    for path, needle in (("/terms", "Terms of use"), ("/privacy", "never written to disk")):
        r = client.get(path)
        assert r.status_code == 200 and needle in r.get_data(as_text=True)


def test_index_form_about_footer(client):
    html = client.get("/").get_data(as_text=True)
    for name in ('name="audio"', 'name="age"', 'name="spo2"', 'name="sex"', 'name="smoking"', 'name="pack_years"'):
        assert name in html
    assert html.count('name="symptoms"') == 6
    assert 'enctype="multipart/form-data"' in html
    assert "About this model" in html and "Asthma Detection Dataset v2" in html and "five classes" in html
    assert "simulated" in html and "held-out test split" in html and "Research prototype" in html
    assert 'href="/terms"' in html and 'href="/privacy"' in html
    assert "/static/css/app.css" in html and "/static/js/app.js" in html
    assert "http://" not in html and "https://" not in html


# ---------------------------------------------------------------- validation before any model call
def test_out_of_range_spo2_is_400_and_model_not_called(client):
    from resprisk.eval import predict as predict_mod

    with mock.patch.object(predict_mod, "predict_one") as fake:
        r = post(client, {**FORM, "spo2": "55"})
        assert r.status_code == 400
        html = r.get_data(as_text=True)
        assert "Enter an SpO2 reading from 70 to 100 percent." in html
        assert "Try again" in html
        assert 'value="55"' in html and 'value="52"' in html            # the form is filled in again
        assert 'value="cough" checked' in html
        r = post(client, {**FORM, "spo2": "55", "age": "130"}, as_json=True)
        assert r.status_code == 400
        j = r.get_json()
        assert j["error"] is True and set(j["errors"]) == {"spo2", "age"}
        assert "from 1 to 100" in j["errors"]["age"] and j["form"]["spo2"] == "55"
        fake.assert_not_called()


def test_other_form_errors_are_plain(client):
    r = post(client, {"age": "", "spo2": "abc", "sex": "", "smoking": "never", "pack_years": "5"}, as_json=True)
    assert r.status_code == 400
    e = r.get_json()["errors"]
    assert e["age"] == "Enter the age in years."
    assert "SpO2" in e["spo2"] and e["sex"] == "Choose female or male."
    assert e["pack_years"] == "Pack-years must be 0 for someone who has never smoked."
    for msg in e.values():
        assert "{" not in msg and "'" not in msg and "required" not in msg       # no raw FormError text


def test_missing_and_bad_file_400(client, env):
    before = db_count(env)
    r = post(client, clip=None)
    assert r.status_code == 400
    assert "Choose a recording to upload" in r.get_data(as_text=True)
    r = post(client, clip=None, as_json=True)
    assert r.status_code == 400 and set(r.get_json()["errors"]) == {"audio"}
    r = post(client, payload=b"this is not audio at all", filename="notes.wav", as_json=True)
    assert r.status_code == 400 and "could not read this file as audio" in r.get_json()["errors"]["audio"]
    r = post(client, payload=b"", filename="empty.wav", as_json=True)
    assert r.status_code == 400
    assert db_count(env) == before


def test_upload_over_limit_is_rejected(env):
    from app.app import create_app

    cfg = env.model_copy(deep=True)
    cfg.app.max_upload_mb = 0.05                      # 51 KB; the fixture clip is 128 KB
    c = create_app(cfg).test_client()
    r = post(c, as_json=True)
    assert r.status_code in (400, 413)
    assert "larger than 0.05 MB" in r.get_json()["errors"]["audio"]


# ---------------------------------------------------------------- valid predictions
def test_valid_post_html_and_db_row(client, env):
    before = db_count(env)
    r = post(client)
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    for needle in ("Disease probabilities", "Risk tier", "Branch shares", "Spectrogram and Grad-CAM",
                   "Top contributing features", "data:image/png;base64,", 'class="badge"',
                   "Research prototype, not a medical device. Clinical fields were simulated during training.",
                   "Asthma", "Bronchial", "COPD", "Healthy", "Pneumonia", "Low", "Moderate", "High"):
        assert needle in html, needle
    assert db_count(env) == before + 1
    con = sqlite3.connect(env.resolve(env.paths.app_db))
    row = con.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 1").fetchone()
    cols = [d[0] for d in con.execute("SELECT * FROM predictions LIMIT 1").description]
    con.close()
    assert cols == ["id", "ts", "filename", "age", "spo2", "sex", "smoking", "pack_years", "symptoms_json",
                    "disease", "disease_prob", "risk_tier", "risk_prob", "top3_json"]
    rec = dict(zip(cols, row))
    assert rec["filename"] == CLIP_MONO.name and rec["age"] == 52 and rec["spo2"] == 94.5 and rec["sex"] == "F"
    assert rec["smoking"] == "former" and rec["pack_years"] == 12
    assert rec["symptoms_json"] == '["cough", "dyspnoea"]'
    assert rec["disease"] in ("asthma", "bronchial", "copd", "healthy", "pneumonia")
    assert rec["risk_tier"] in ("low", "moderate", "high") and 0 <= rec["disease_prob"] <= 1
    assert "audio" not in cols and "wave" not in cols
    # the history under the form shows it
    assert CLIP_MONO.name in client.get("/").get_data(as_text=True)


def test_valid_post_json_contract(client, env):
    r = post(client, as_json=True)
    assert r.status_code == 200
    j = r.get_json()
    assert CONTRACT_KEYS <= set(j)
    assert len(j["p_disease"]) == 5 and len(j["p_risk"]) == 3 and len(j["gate"]) == 3 and len(j["attn"]) == 15
    assert abs(sum(j["p_disease"]) - 1) < 1e-4 and abs(sum(j["p_risk"]) - 1) < 1e-4 and abs(sum(j["gate"]) - 1) < 1e-4
    assert j["disease_display"] in ("Asthma", "Bronchial", "COPD", "Healthy", "Pneumonia")
    assert j["risk_display"] in ("Low", "Moderate", "High")
    for key in ("gradcam_png_base64", "mel_png_base64"):
        raw = base64.b64decode(j[key])
        assert raw[:8] == b"\x89PNG\r\n\x1a\n" and not j[key].startswith("data:")
    assert j["shap_top"] is None or (len(j["shap_top"]) == 8 and all({"name", "value"} <= set(f) for f in j["shap_top"]))
    assert isinstance(j["shap_note"], str) and j["shap_note"]
    assert j["disclaimer"] == "Research prototype, not a medical device. Clinical fields were simulated during training."
    assert j["form"]["symptoms"] == ["cough", "dyspnoea"]
    assert 1 <= len(j["history"]) <= int(env.app.history_rows) and j["history"][0]["filename"] == CLIP_MONO.name
    assert "result_html" in j and "Disease probabilities" in j["result_html"]


def test_history_capped(client, env):
    for _ in range(int(env.app.history_rows) + 1):
        post(client, {**FORM, "smoking": "never", "pack_years": "0"}, as_json=True)
    from app.app import _history

    assert len(_history(env)) == int(env.app.history_rows)


def test_no_file_written_during_request(client, env, tmp_path, monkeypatch):
    """Uploads stay in memory: no Python-level write-mode open and no temporary file during the request."""
    import tempfile

    import werkzeug.formparser as fp

    spool_dir = tmp_path / "spool"
    spool_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(spool_dir))
    monkeypatch.setenv("TMPDIR", str(spool_dir))
    temp_calls = []

    def boom(*a, **k):
        temp_calls.append((a, k))
        raise AssertionError("temporary file requested during an upload")

    monkeypatch.setattr(fp, "SpooledTemporaryFile", boom)
    for name in ("SpooledTemporaryFile", "TemporaryFile", "NamedTemporaryFile", "mkstemp"):
        monkeypatch.setattr(tempfile, name, boom)

    writes: list = []
    state = {"on": False}

    def hook(event, args):
        if state["on"] and event == "open" and args and isinstance(args[0], (str, bytes, Path)):
            mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
            flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
            import os

            if any(c in mode for c in "wax+") or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                p = str(args[0])
                if not p.startswith(("/proc", "/dev")):
                    writes.append(p)

    sys.addaudithook(hook)

    def snapshot(root: Path) -> set:
        return {p for p in root.rglob("*") if "__pycache__" not in p.parts}

    from werkzeug.test import encode_multipart

    # encode the request body up front: the test client itself spools large bodies to a temporary file
    from werkzeug.datastructures import FileStorage

    values = {**FORM, "audio": FileStorage(io.BytesIO(CLIP_STEREO.read_bytes()), filename=CLIP_STEREO.name)}
    boundary, body = encode_multipart(values)
    app_before = snapshot(APP_DIR)
    state["on"] = True
    try:
        r = client.post("/", data=body, content_type=f"multipart/form-data; boundary={boundary}", headers=JSON)
    finally:
        state["on"] = False
    assert r.status_code == 200, r.get_json()
    assert temp_calls == []
    assert writes == [], writes
    assert list(spool_dir.iterdir()) == []
    assert snapshot(APP_DIR) == app_before


# ---------------------------------------------------------------- models once, SHAP timeout
def test_models_loaded_once(env, capsys):
    import app.app as app_mod
    from resprisk.eval import predict as predict_mod

    real = predict_mod.load_models
    calls = []

    def counting(cfg, *a, **k):
        calls.append(1)
        return real(cfg, *a, **k)

    app_mod.reset_models()
    with mock.patch.object(predict_mod, "load_models", side_effect=counting):
        c = app_mod.create_app(env).test_client()
        assert post(c, as_json=True).status_code == 200
        assert post(c, as_json=True).status_code == 200
        app_mod.create_app(env)                                      # a second factory call reuses them too
    assert len(calls) == 1
    out = capsys.readouterr().out
    assert out.count("resprisk app: models loaded") == 1


def test_shap_timeout_keeps_result(env):
    import app.app as app_mod
    from resprisk.explain import shap_tabular

    cfg = env.model_copy(deep=True)
    cfg.app.shap_timeout_s = 0.05

    def slow(*a, **k):
        time.sleep(0.6)
        raise AssertionError("should have been abandoned")

    c = app_mod.create_app(cfg).test_client()
    with mock.patch.object(shap_tabular, "explain_one", side_effect=slow):
        t0 = time.time()
        r = post(c, as_json=True)
        j = r.get_json()
        assert r.status_code == 200
        assert j["shap_top"] is None
        assert j["shap_note"] == "Feature explanation skipped: it took longer than 0.05 s"
        assert len(j["p_disease"]) == 5 and j["gradcam_png_base64"]
        r = post(c)
        html = r.get_data(as_text=True)
        assert r.status_code == 200 and "Feature explanation skipped: it took longer than 0.05 s" in html
        assert time.time() - t0 < 30


# ---------------------------------------------------------------- db module and CLI
def test_db_module(tmp_path):
    from app import db

    path = tmp_path / "h.db"
    assert db.recent(path, 5) == [] and db.count(path) == 0
    for i in range(7):
        db.insert_prediction(path, {"filename": f"c{i}.wav", "age": 40 + i, "spo2": 95, "sex": "M", "smoking": "never",
                                    "pack_years": 0, "symptoms": ["fever"], "disease": "healthy", "disease_prob": 0.5,
                                    "risk_tier": "low", "risk_prob": 0.6, "top3": [["Healthy", 0.5]]})
    rows = db.recent(path, 5)
    assert [r["filename"] for r in rows] == ["c6.wav", "c5.wav", "c4.wav", "c3.wav", "c2.wav"]
    assert rows[0]["symptoms"] == ["fever"] and rows[0]["top3"] == [["Healthy", 0.5]] and rows[0]["ts"]
    assert db.count(path) == 7


def test_app_cli(env, monkeypatch):
    from resprisk import __main__ as entry
    from resprisk import app_cli

    parser = entry.build_parser(warn=False)
    args = parser.parse_args(["app", "--quick", "--port", "5055", "--no-debug", "--host", "0.0.0.0"])
    assert args._module == "resprisk.app_cli" and args.port == 5055 and args.no_debug and args.host == "0.0.0.0"

    ran = {}

    class Dummy:
        def run(self, **kw):
            ran.update(kw)

    import app.app as app_mod

    monkeypatch.setattr(app_mod, "create_app", lambda cfg: Dummy())
    assert app_cli.main(env, host="127.0.0.1", port=5055, no_debug=True) == 0
    assert ran["port"] == 5055 and ran["debug"] is False and ran["use_reloader"] is False

    def missing(cfg):
        raise FileNotFoundError("model missing: results/models/F.keras")

    monkeypatch.setattr(app_mod, "create_app", missing)
    assert app_cli.main(env, port=5055) == 2


def test_decode_upload_formats():
    import soundfile as sf

    from app.app import UploadError, decode_upload

    buf = io.BytesIO()
    sf.write(buf, np.zeros(8000, np.float32) + 0.1, 8000, format="FLAC")
    wave, sr = decode_upload(buf.getvalue(), 10 ** 6, 1.0)
    assert sr == 8000 and wave.shape == (8000,)
    with pytest.raises(UploadError):
        decode_upload(b"x" * 2000, 1000, 0.001)
