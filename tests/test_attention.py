"""WP7: attention-weight plot (AC-6.2)."""
from __future__ import annotations

import numpy as np
import pytest

from resprisk.explain import attention, common
from tests.wp7_support import f_cfg, fresh_f, synthetic_data


@pytest.fixture(scope="module")
def cfg(fixture_base):
    return f_cfg(fixture_base, "F")


def test_frame_times_cover_the_clip(cfg):
    edges, centres = attention.frame_times(cfg, 15)
    assert edges.shape == (16,) and centres.shape == (15,)
    assert edges[0] == 0.0 and 3.5 < edges[-1] <= cfg.audio.clip_seconds
    assert np.all(np.diff(edges) > 0) and np.all((centres > edges[:-1]) & (centres < edges[1:]))


def test_attention_figure_written_with_stats(cfg, tmp_path):
    models = fresh_f(cfg, seed=2)
    data = synthetic_data(cfg, n=10, seed=5)
    preds = common.predict_split(cfg, models, data)
    np.testing.assert_allclose(preds["attn"].sum(axis=1), 1.0, atol=1e-5)
    clips = common.select_clips(data["y"], preds["pred_disease"], cfg.explain.clips_per_class)
    out = attention.attention_figure(cfg, data, preds, clips, tmp_path / "fig_attention.png")
    assert (tmp_path / "fig_attention.png").is_file() and (tmp_path / "fig_attention.png").stat().st_size > 1000
    assert out["n_steps"] == 15 and len(out["peaks_s"]) == len(clips)
    assert all(0.0 <= p <= cfg.audio.clip_seconds for p in out["peaks_s"])
    assert 0.0 <= out["mean_norm_entropy"] <= 1.0 + 1e-6


def test_attention_figure_needs_attn_output(cfg, tmp_path):
    data = synthetic_data(cfg, n=2)
    preds = {"attn": None, "pred_disease": np.zeros(2, int), "p_disease": np.ones((2, 5)) / 5}
    with pytest.raises(ValueError):
        attention.attention_figure(cfg, data, preds, [{"row": 0, "label": 0, "correct": True}], tmp_path / "x.png")
