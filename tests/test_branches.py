"""WP5: model branches (AC-4.1 to AC-4.3)."""
from __future__ import annotations

import numpy as np
import pytest
from tensorflow import keras

from resprisk import config
from resprisk.models.branches import (AdditiveAttention, acoustic_branch, clinical_branch, embedding_dim,
                                      handcrafted_branch)
from tests.conftest import REPO_ROOT


@pytest.fixture(scope="module")
def cfg():
    return config.load(REPO_ROOT / "config.yaml", exp="F", quick=True)


def _mel(n=2, seed=0):
    return np.random.default_rng(seed).standard_normal((n, 128, 251, 1)).astype(np.float32)


def test_acoustic_full_shapes_and_attention_sums(cfg):
    m = acoustic_branch(cfg, "full")
    ctx, attn = m(_mel(3), training=False)
    assert tuple(ctx.shape) == (3, 256)
    assert tuple(attn.shape) == (3, 15)
    np.testing.assert_allclose(np.sum(np.asarray(attn), axis=1), 1.0, atol=1e-5)
    assert np.all(np.asarray(attn) >= 0)
    for name in ("conv_block1", "conv_block2", "conv_block3", "conv_block4", "seq_reshape", "bilstm", "attn_context"):
        assert m.get_layer(name) is not None
    assert isinstance(m.get_layer("conv_block4"), keras.layers.Conv2D)
    assert isinstance(m.get_layer("attn_context"), AdditiveAttention)


def test_cnn_tensor_reshaped_time_major(cfg):
    m = acoustic_branch(cfg, "full")
    assert tuple(m.get_layer("pool4").output.shape[1:]) == (8, 15, 128)          # (freq, time, channels)
    assert tuple(m.get_layer("seq_reshape").output.shape[1:]) == (15, 1024)      # time steps x freq*channels
    assert tuple(m.get_layer("bilstm").output.shape[1:]) == (15, 256)
    assert tuple(m.get_layer("conv_block4").output.shape[1:]) == (16, 31, 128)
    filters = [m.get_layer(f"conv_block{i}").filters for i in range(1, 5)]
    assert filters == [32, 64, 128, 128]
    conv = m.get_layer("conv_block1")
    assert conv.kernel_size == (3, 3)
    assert conv.kernel_regularizer is not None and conv.kernel_initializer.__class__.__name__ == "HeNormal"


def test_acoustic_variants(cfg):
    cnn = acoustic_branch(cfg, "cnn_only")
    out = cnn(_mel(2), training=False)
    assert tuple(out.shape) == (2, 128)
    assert all(l.name not in ("bilstm", "attn_context", "seq_reshape") for l in cnn.layers)
    noattn = acoustic_branch(cfg, "no_attention")
    out = noattn(_mel(2), training=False)
    assert tuple(out.shape) == (2, 256)
    assert noattn.get_layer("bilstm") is not None
    assert all(l.name != "attn_context" for l in noattn.layers)
    with pytest.raises(ValueError):
        acoustic_branch(cfg, "nope")
    assert embedding_dim(cfg, "A", "full") == 256 and embedding_dim(cfg, "A", "cnn_only") == 128


def test_additive_attention_formula_and_config():
    layer = AdditiveAttention(units=8)
    h = np.random.default_rng(1).standard_normal((2, 5, 6)).astype(np.float32)
    ctx, a = layer(h)
    W, b, v = (np.asarray(w) for w in (layer.W, layer.b, layer.v))
    e = np.tanh(h @ W + b) @ v
    a_ref = np.exp(e[..., 0]) / np.exp(e[..., 0]).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(np.asarray(a), a_ref, atol=1e-5)
    np.testing.assert_allclose(np.asarray(ctx), (h * a_ref[..., None]).sum(axis=1), atol=1e-5)
    clone = AdditiveAttention.from_config(layer.get_config())
    assert clone.units == 8


def test_handcrafted_branch(cfg):
    m = handcrafted_branch(cfg)
    x = np.random.default_rng(0).standard_normal((4, 70)).astype(np.float32)
    assert tuple(m(x, training=False).shape) == (4, 128)
    assert m.layers[-1].name == "hand_embed" and isinstance(m.get_layer("hand_embed"), keras.layers.Dropout)
    assert m.get_layer("hand_embed").rate == pytest.approx(0.3)
    assert [l.__class__.__name__ for l in m.layers[1:]] == [
        "Dense", "BatchNormalization", "ReLU", "Dense", "BatchNormalization", "ReLU", "Dropout"]
    assert m.input.name == "hand"


def test_clinical_branch(cfg):
    m = clinical_branch(cfg)
    x = np.random.default_rng(0).standard_normal((4, 13)).astype(np.float32)
    out = m(x, training=False)
    assert tuple(out.shape) == (4, 64)
    assert np.all(np.asarray(out) >= 0)                      # ends in ReLU
    assert m.layers[-1].name == "clin_embed"
    assert [l.__class__.__name__ for l in m.layers[1:]] == [
        "Dense", "BatchNormalization", "ReLU", "Dropout", "Dense", "ReLU"]
    assert m.get_layer("clin_drop1").rate == pytest.approx(0.2)
    assert m.input.name == "clin"
