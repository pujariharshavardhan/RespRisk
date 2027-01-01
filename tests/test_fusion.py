"""WP5: fusion layers (AC-4.4)."""
from __future__ import annotations

import numpy as np
import pytest
from tensorflow import keras

from resprisk import config
from resprisk.models.fusion import GatedFusion, concat_width, fuse
from tests.conftest import REPO_ROOT


@pytest.fixture(scope="module")
def cfg():
    return config.load(REPO_ROOT / "config.yaml", exp="F", quick=True)


def _inputs(dims: dict) -> dict:
    return {k: keras.Input(shape=(d,), name=k) for k, d in dims.items()}


def _data(dims: dict, n=4) -> dict:
    rng = np.random.default_rng(0)
    return {k: rng.standard_normal((n, d)).astype(np.float32) for k, d in dims.items()}


@pytest.mark.parametrize("dims,width", [({"A": 256, "B": 128}, 384), ({"A": 256, "B": 128, "C": 64}, 448)])
def test_concat_widths(cfg, dims, width):
    inp = _inputs(dims)
    fused, gate = fuse(inp, cfg, "concat")
    assert gate is None
    m = keras.Model(inp, fused)
    assert tuple(m.get_layer("concat").output.shape[1:]) == (width,)
    assert tuple(m(_data(dims), training=False).shape) == (4, 256)
    assert m.get_layer("fusion").__class__.__name__ == "Dropout" and m.get_layer("fusion").rate == pytest.approx(0.3)
    assert concat_width(cfg, list(dims)) == width


def test_gated_fusion_sums_to_one(cfg):
    dims = {"A": 256, "B": 128, "C": 64}
    inp = _inputs(dims)
    fused, gate = fuse(inp, cfg, "gated")
    m = keras.Model(inp, [fused, gate])
    f, g = m(_data(dims), training=False)
    assert tuple(f.shape) == (4, 256) and tuple(g.shape) == (4, 3)
    np.testing.assert_allclose(np.sum(np.asarray(g), axis=1), 1.0, atol=1e-5)
    assert np.all(np.asarray(g) >= 0)
    assert isinstance(m.get_layer("gate"), GatedFusion)
    for b in dims:
        proj = m.get_layer(f"proj_{b}")
        assert proj.units == cfg.model.fusion.gated_projection and proj.activation.__name__ == "tanh"


def test_gated_layer_weighted_sum_and_config():
    layer = GatedFusion(2, name="gate")
    a = np.ones((3, 4), np.float32)
    b = np.zeros((3, 4), np.float32)
    fused, g = layer([a, b])
    np.testing.assert_allclose(np.asarray(fused), np.repeat(np.asarray(g)[:, :1], 4, axis=1), atol=1e-6)
    clone = GatedFusion.from_config(layer.get_config())
    assert clone.n_branches == 2
    with pytest.raises(ValueError):
        layer([a, b, a])


def test_single_branch_none_and_errors(cfg):
    inp = _inputs({"A": 256})
    fused, gate = fuse(inp, cfg, "none")
    m = keras.Model(inp, fused)
    assert gate is None and m.get_layer("fusion") is not None
    assert tuple(m(_data({"A": 256}), training=False).shape) == (4, 256)
    with pytest.raises(ValueError):
        fuse(_inputs({"A": 256}), cfg, "gated")
    with pytest.raises(ValueError):
        fuse(_inputs({"A": 256, "B": 128}), cfg, "none")
    with pytest.raises(ValueError):
        fuse(_inputs({"A": 256}), cfg, "weird")


# ---------------------------------------------------------------- modality dropout (F_md, gate-collapse fix)
def _md_inputs(n=64, d=4, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((n, d)).astype(np.float32) for _ in range(3)]


def test_modality_dropout_training_zeroes_clinical_and_renormalises():
    layer = GatedFusion(3, modality_dropout=0.5, drop_branch=2, seed=1, name="gate")
    xs = _md_inputs()
    f_eval, g_eval = layer(xs, training=False)
    f_tr, g_tr = layer(xs, training=True)
    g_eval, g_tr = np.asarray(g_eval), np.asarray(g_tr)
    dropped = np.isclose(g_tr[:, 2], 0.0)
    assert 0.2 < dropped.mean() < 0.8                                     # about half the samples
    np.testing.assert_allclose(g_tr.sum(axis=1), 1.0, atol=1e-5)          # renormalised over the rest
    np.testing.assert_allclose(g_tr[~dropped], g_eval[~dropped], atol=1e-5)   # kept samples untouched
    # dropped samples: fused = g_A p_A + g_B p_B with g rescaled, no clinical contribution
    expect = (g_tr[dropped, 0:1] * xs[0][dropped] + g_tr[dropped, 1:2] * xs[1][dropped])
    np.testing.assert_allclose(np.asarray(f_tr)[dropped], expect, atol=1e-5)
    assert np.allclose(np.asarray(f_tr)[~dropped], np.asarray(f_eval)[~dropped], atol=1e-5)


def test_modality_dropout_inference_unchanged_and_p0_noop():
    xs = _md_inputs()
    layer = GatedFusion(3, modality_dropout=0.5, drop_branch=2, seed=1, name="gate")
    f1, g1 = layer(xs, training=False)
    f2, g2 = layer(xs, training=False)
    np.testing.assert_allclose(np.asarray(g1), np.asarray(g2))
    assert not np.any(np.isclose(np.asarray(g1)[:, 2], 0.0))              # inference never drops
    plain = GatedFusion(3, modality_dropout=0.0, drop_branch=2, name="gate")
    plain.build([(None, 4)] * 3)
    plain.set_weights(layer.get_weights())
    fa, ga = plain(xs, training=True)
    fb, gb = plain(xs, training=False)
    np.testing.assert_allclose(np.asarray(ga), np.asarray(gb), atol=1e-6)   # p = 0 is a no-op
    np.testing.assert_allclose(np.asarray(fa), np.asarray(fb), atol=1e-6)
    clone = GatedFusion.from_config(layer.get_config())
    assert clone.modality_dropout == 0.5 and clone.drop_branch == 2
    with pytest.raises(ValueError):
        GatedFusion(3, modality_dropout=1.0)


def test_fuse_reads_modality_dropout_from_config():
    cfg_md = config.load(REPO_ROOT / "config.yaml", exp="F_md", quick=True)
    assert cfg_md.model.fusion.modality_dropout == pytest.approx(0.5)
    dims = {"A": 256, "B": 128, "C": 64}
    inp = _inputs(dims)
    fused, gate = fuse(inp, cfg_md, "gated")
    m = keras.Model(inp, [fused, gate])
    layer = m.get_layer("gate")
    assert layer.modality_dropout == pytest.approx(0.5) and layer.drop_branch == 2
    _, g = m(_data(dims, n=200), training=True)
    assert np.isclose(np.asarray(g)[:, 2], 0.0).mean() > 0.2
    _, g0 = m(_data(dims, n=200), training=False)
    assert not np.any(np.isclose(np.asarray(g0)[:, 2], 0.0))
    # F itself stays a no-op gate (default 0.0), and with_exp merges the model section
    from resprisk.train import run as train_run

    cfg_f = config.load(REPO_ROOT / "config.yaml", exp="F", quick=True)
    assert cfg_f.model.fusion.modality_dropout == 0.0
    assert train_run.with_exp(cfg_f, "F_md").model.fusion.modality_dropout == pytest.approx(0.5)
    assert train_run.with_exp(config.load(REPO_ROOT / "config.yaml", quick=True), "F").model.fusion.modality_dropout == 0.0
