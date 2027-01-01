"""WP7: Grad-CAM heat maps, overlays, PNG round trip and the grid figure (AC-6.1, contract 2.6)."""
from __future__ import annotations

import numpy as np
import pytest

from resprisk.explain import common, gradcam
from tests.wp7_support import N_FRAMES, N_MELS, f_cfg, fresh_f, synthetic_data, synthetic_mel, toy_cam_model


@pytest.fixture(scope="module")
def cfg(fixture_base):
    return f_cfg(fixture_base, "F")


@pytest.fixture(scope="module")
def models(cfg):
    return fresh_f(cfg, seed=1)


@pytest.fixture(scope="module")
def data(cfg):
    return synthetic_data(cfg, n=10, seed=3)


def test_heatmap_shape_range_and_argmax_default(models, data):
    inputs = common.one_input(data["mel"][0], data["hand"][0], data["clin"][0])
    hm = gradcam.heatmap(models["model_F"], inputs, "disease", None)
    assert hm.shape == (N_MELS, N_FRAMES) and hm.dtype == np.float32
    assert float(hm.min()) >= 0.0 and float(hm.max()) <= 1.0
    assert hm.std() > 0.0, "map must not be constant"
    # same on the explain graph; explicit class; the risk head too; accepts (128,251,1) mel
    hm2 = gradcam.heatmap(models["explain_F"], inputs, "disease", 2)
    assert hm2.shape == hm.shape
    hm3 = gradcam.heatmap(models["model_F"], {**inputs, "mel": inputs["mel"][..., None]}, "risk", 2)
    assert hm3.shape == hm.shape and 0.0 <= hm3.min() and hm3.max() <= 1.0


def test_heatmap_rejects_missing_input_and_unknown_head(models, data):
    with pytest.raises(ValueError):
        gradcam.heatmap(models["model_F"], {"mel": data["mel"][0]}, "disease", None)
    inputs = common.one_input(data["mel"][0], data["hand"][0], data["clin"][0])
    with pytest.raises(ValueError):
        gradcam.heatmap(models["model_F"], inputs, "nope", None)
    with pytest.raises(ValueError):
        gradcam.heatmap(models["model_F"], inputs, "disease", None, layer="no_such_layer")


def test_batched_heatmaps_match_single(models, data):
    rows = [0, 1, 2]
    batch = common.model_inputs(data, rows)
    maps = gradcam.heatmaps(models["model_F"], batch, "disease", class_index=np.array([0, 1, 2]))
    assert maps.shape == (3, N_MELS, N_FRAMES)
    single = gradcam.heatmap(models["model_F"], common.one_input(data["mel"][1], data["hand"][1], data["clin"][1]),
                             "disease", 1)
    np.testing.assert_allclose(maps[1], single, atol=1e-4)


def test_mass_inside_bright_region_exceeds_outside_on_controlled_model():
    """Toy model with all-positive conv weights: the CAM must concentrate on the bright patch."""
    rng = np.random.default_rng(0)
    bins, frames = (40, 70), (90, 160)
    mel = synthetic_mel(rng, bins, frames)
    model = toy_cam_model()
    hm = gradcam.heatmap(model, {"mel": mel}, "disease", 0)
    inside = hm[bins[0]:bins[1], frames[0]:frames[1]]
    mask = np.ones_like(hm, dtype=bool)
    mask[bins[0]:bins[1], frames[0]:frames[1]] = False
    assert inside.mean() > 3 * hm[mask].mean()
    assert float(hm.max()) == pytest.approx(1.0) and inside.max() == pytest.approx(1.0)


def test_normalise_constant_and_scaled():
    assert np.all(gradcam.normalise(np.full((4, 5), 3.0)) == 0.0)
    m = np.arange(12, dtype=np.float32).reshape(3, 4)
    n = gradcam.normalise(m)
    assert n.min() == 0.0 and n.max() == 1.0
    b = gradcam.normalise(np.stack([m, 2 * m]))
    np.testing.assert_allclose(b[0], b[1])


def test_overlay_and_png_round_trip(data):
    mel = data["mel"][0]
    hm = np.zeros((N_MELS, N_FRAMES), np.float32)
    hm[100:110, 20:30] = 1.0                         # hot block at high frequency bins
    rgb = gradcam.overlay(mel, hm, alpha=0.4)
    assert rgb.shape == (N_MELS, N_FRAMES, 3) and rgb.dtype == np.uint8
    grey = gradcam.mel_rgb(mel)
    assert grey.shape == rgb.shape and grey.dtype == np.uint8
    # origin lower: Mel bin 100-110 ends up near the top rows of the image (rows 18-28), cold region unchanged
    hot_rows = slice(N_MELS - 110, N_MELS - 100)
    assert np.abs(rgb[hot_rows, 20:30].astype(int) - grey[hot_rows, 20:30].astype(int)).mean() > 5
    assert np.array_equal(rgb[60:80, 100:200], grey[60:80, 100:200])
    s = gradcam.to_png_base64(rgb)
    assert isinstance(s, str) and s.startswith("iVBOR")           # PNG magic, base64
    back = gradcam.from_png_base64(s)
    assert back.shape == rgb.shape and np.array_equal(back, rgb)
    assert gradcam.mel_png_base64(mel).startswith("iVBOR")
    with pytest.raises(ValueError):
        gradcam.overlay(mel, hm[:50], alpha=0.4)


def test_band_bins_follow_librosa_mel_scale(cfg):
    lo, hi = gradcam.band_bins(cfg)
    assert 0 < lo < hi < N_MELS
    assert common.mel_bin_of_hz(0.0) == pytest.approx(0.0)
    assert common.mel_bin_of_hz(8000.0) == pytest.approx(N_MELS - 1)


def test_gradcam_grid_writes_file_and_selects_clips(cfg, models, data, tmp_path):
    preds = common.predict_split(cfg, models, data)
    assert preds["p_disease"].shape == (10, 5) and preds["gate"].shape == (10, 3) and preds["attn"].shape == (10, 15)
    out = gradcam.gradcam_grid(cfg, models, data, preds, tmp_path / "fig_gradcam_grid.png")
    assert (tmp_path / "fig_gradcam_grid.png").is_file()
    assert len(out["clips"]) == 5 * cfg.explain.clips_per_class
    assert out["maps"].shape == (len(out["clips"]), N_MELS, N_FRAMES)
    labels_seen = [c["label"] for c in out["clips"]]
    assert labels_seen == sorted(labels_seen) and set(labels_seen) == set(range(5))


def test_select_clips_prefers_correct_then_first_rows():
    y = np.array([0, 0, 0, 1, 1, 2])
    pred = np.array([1, 0, 0, 1, 0, 0])
    sel = common.select_clips(y, pred, per_class=2, n_classes=3)
    by_class = {c: [(s["row"], s["correct"]) for s in sel if s["label"] == c] for c in range(3)}
    assert by_class[0] == [(1, True), (2, True)]
    assert by_class[1] == [(3, True), (4, False)]
    assert by_class[2] == [(5, False)]
