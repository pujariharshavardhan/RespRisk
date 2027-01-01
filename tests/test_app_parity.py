"""WP8: parity of the app with ``resprisk.eval.predict.predict_one`` (spec AC-7.3, O8).

The fixture WAV and form posted to the Flask test client must give the same disease and risk probabilities
(to 1e-6) as ``predict_one`` on the same in-memory ``(array, orig_sr)`` and form, with the same models.
"""
from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from tests.test_app import CLIP_MONO, CLIP_STEREO, FORM, make_env, post


@pytest.fixture(scope="module")
def env(fixture_base):
    return make_env(fixture_base)


@pytest.fixture(scope="module")
def client(env):
    from app.app import create_app

    return create_app(env).test_client()


@pytest.mark.parametrize("clip", [CLIP_MONO, CLIP_STEREO], ids=["16k_mono", "44k_stereo"])
@pytest.mark.parametrize("form", [FORM, {"age": "71", "spo2": "88", "sex": "M", "smoking": "current",
                                         "pack_years": "40", "symptoms": ["wheeze", "fever", "chest_pain", "sputum"]}],
                         ids=["form_a", "form_b"])
def test_json_matches_predict_one(env, client, clip, form):
    from app.app import get_models
    from resprisk.eval import predict as P

    r = post(client, form, clip, as_json=True)
    assert r.status_code == 200, r.get_json()
    j = r.get_json()
    data, sr = sf.read(str(clip), dtype="float32", always_2d=False)
    ref = P.predict_one(env, (data, sr), dict(form), models=get_models(env), apply_temperature=True)
    np.testing.assert_allclose(np.asarray(j["p_disease"]), ref["p_disease"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(np.asarray(j["p_risk"]), ref["p_risk"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(np.asarray(j["gate"]), ref["gate"], atol=1e-6, rtol=0)
    assert j["disease"] == ref["disease"] and j["risk"] == ref["risk"]


def test_html_shows_same_top_class(env, client):
    from app.app import get_models
    from resprisk.eval import predict as P

    data, sr = sf.read(str(CLIP_MONO), dtype="float32", always_2d=False)
    ref = P.predict_one(env, (data, sr), dict(FORM), models=get_models(env))
    html = post(client, FORM, CLIP_MONO).get_data(as_text=True)
    assert f'<span class="disease">{ref["disease_display"]}</span>' in html
    assert f'{ref["p_disease"].max() * 100:.0f}% probability' in html
