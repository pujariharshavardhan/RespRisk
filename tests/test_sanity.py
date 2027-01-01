"""WP7: randomisation sanity check (AC-6.5), figure notes (AC-6.6) and `explain --quick` end to end (slow)."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from resprisk.explain import common, notes, sanity
from tests.conftest import REPO_ROOT, fixture_overrides
from tests.wp7_support import f_cfg, fresh_f, synthetic_data


@pytest.fixture(scope="module")
def cfg(fixture_base):
    return f_cfg(fixture_base, "F")


def test_rank_corr_and_ssim_basics():
    rng = np.random.default_rng(0)
    a = rng.random((32, 40))
    assert sanity.rank_corr(a, a) == pytest.approx(1.0)
    assert sanity.rank_corr(a, 1.0 - a) == pytest.approx(-1.0)
    assert sanity.rank_corr(a, np.full_like(a, 0.5)) == 0.0
    assert sanity.ssim(a, a) == pytest.approx(1.0, abs=1e-6)
    assert sanity.ssim(a, rng.random((32, 40))) < 0.5
    # numpy fallback agrees with skimage on the same window
    assert sanity._ssim_numpy(a, a, 1.0, 7) == pytest.approx(1.0, abs=1e-6)
    b = rng.random((32, 40))
    assert abs(sanity._ssim_numpy(a, b, 1.0, 7) - sanity.ssim(a, b)) < 0.05


def test_random_copy_has_fresh_weights(cfg):
    model = fresh_f(cfg, seed=11)["model_F"]
    clone = sanity.random_copy(model, seed=12)
    assert clone.count_params() == model.count_params()
    w0, w1 = model.get_layer("conv_block4").get_weights()[0], clone.get_layer("conv_block4").get_weights()[0]
    assert w0.shape == w1.shape and not np.allclose(w0, w1)
    assert [l.name for l in clone.layers] == [l.name for l in model.layers]


def test_sanity_run_json_keys_and_figure(cfg, tmp_path):
    models = fresh_f(cfg, seed=13)
    data = synthetic_data(cfg, n=6, seed=14)
    preds = common.predict_split(cfg, models, data)
    res = sanity.run(cfg, models, data, preds, out_dir=tmp_path, n_clips=4)
    for key in ("per_clip", "mean_rank_corr", "mean_ssim", "passed"):
        assert key in res
    assert len(res["per_clip"]) == 4 and {"rank_corr", "ssim", "row", "filepath", "label", "pred"} <= set(res["per_clip"][0])
    assert -1.0 <= res["mean_rank_corr"] <= 1.0 and -1.0 <= res["mean_ssim"] <= 1.0
    assert res["passed"] == (res["mean_rank_corr"] < cfg.explain.sanity_max_corr)
    saved = json.loads((tmp_path / "sanity_check.json").read_text())
    assert set(saved) >= {"per_clip", "mean_rank_corr", "mean_ssim", "passed", "threshold"}
    assert (tmp_path / "fig_sanity_check.png").is_file()


def test_figure_notes_templates_numbers_and_placeholders(cfg, tmp_path):
    out = notes.write_notes(cfg, {"gradcam": None, "attention": None, "gates": None, "shap": None, "sanity": None},
                            tmp_path / "figure_notes.md")
    text = out.read_text()
    assert "Quick mode" in text and "not produced" in text
    res = {"gradcam": {"clips": [{}] * 10, "n_correct": 7, "band_mass_inside": 0.5, "band_mass_outside": 0.2},
           "attention": {"n_steps": 15, "mean_peak_s": 1.5, "max_weight_mean": 0.3, "mean_norm_entropy": 0.7},
           "gates": {"overall": {"audio": 0.5, "hand": 0.3, "clin": 0.2}, "table": None},
           "shap": {"n": 8, "nsamples": 32, "seconds": 3.0, "top": {"disease": [("mfcc_mean_00", 0.1), ("zcr_mean", 0.05), ("centroid_mean", 0.04), ("age_z", 0.01)] * 2,
                                                                   "risk": [("spo2_z", 0.2), ("age_z", 0.1)] * 4}, "waterfalls": [{"tier": "High", "row": 1}]},
           "sanity": {"n_clips": 10, "mean_rank_corr": 0.12, "mean_ssim": 0.3, "threshold": 0.5, "passed": True}}
    text = notes.write_notes(cfg, res, tmp_path / "figure_notes.md").read_text()
    for needle in ("ratio 2.50", "1.50 s", "0.50 to audio", "mfcc_mean_00", "MFCC 1-5", "0.120", "is met", "fig_shap_b2_<head>.png"):
        assert needle in text, needle
    assert text.count("**fig_") >= 7


# ---------------------------------------------------------------- end to end (slow)
@pytest.mark.slow
def test_explain_quick_end_to_end(fixture_base, monkeypatch, request):
    """`explain --quick` after the quick chain (caches -> clinical -> B2 -> F) on the fixture set."""
    from resprisk import __main__ as entry
    from resprisk.train import classical
    from resprisk.train import run as train_run
    from tests.wp3_support import ensure_cache

    for key, value in fixture_overrides(fixture_base)["paths"].items():
        monkeypatch.setenv(f"RESPRISK_PATHS__{key.upper()}", str(value))
    monkeypatch.chdir(REPO_ROOT)
    cfg = f_cfg(fixture_base, "F")
    request.getfixturevalue("fixture_combined")           # make-clinical on the fixture split (WP4)
    ensure_cache(cfg, aug=True)
    if not all(classical.model_path(cfg, n).is_file() for n in ("b2_disease", "b2_risk")):
        assert entry.main(["train", "--exp", "B2", "--quick"]) == 0
    if not train_run.model_path(cfg, "F").is_file():
        assert entry.main(["train", "--exp", "F", "--quick"]) == 0
    assert entry.main(["explain", "--quick"]) == 0
    out = cfg.resolve(cfg.paths.results)
    expected = ["fig_gradcam_grid.png", "fig_attention.png", "table_gates.csv", "fig_gates.png",
                "fig_shap_global_disease.png", "fig_shap_global_risk.png", "shap_top_features.csv",
                "fig_shap_b2_disease.png", "fig_shap_b2_risk.png", "sanity_check.json", "fig_sanity_check.png",
                "figure_notes.md"] + [f"fig_shap_waterfall_{i}.png" for i in range(cfg.explain.shap_waterfalls)]
    missing = [f for f in expected if not (out / f).is_file()]
    assert not missing, missing
    saved = json.loads((out / "sanity_check.json").read_text())
    assert len(saved["per_clip"]) == min(cfg.explain.sanity_clips, 10) and isinstance(saved["passed"], bool)
    text = (out / "figure_notes.md").read_text()
    assert "not produced" not in text and "Quick mode" in text
    assert (cfg.resolve(cfg.paths.models) / "shap_background.npz").is_file()
    # the skip flags are honoured
    os.remove(out / "sanity_check.json")
    assert entry.main(["explain", "--quick", "--skip-shap", "--skip-sanity"]) == 0
    assert not (out / "sanity_check.json").is_file()
    assert "not produced" in (out / "figure_notes.md").read_text()
