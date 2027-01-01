"""Model branches (spec AC-4.1 to AC-4.3, contract 2.4). Owner: WP5.

Three branches, each available as a *tensor function* (applied to an existing input tensor so every
layer sits directly in the top-level functional graph, which Grad-CAM and ``explain_model`` need) and
as a stand-alone ``keras.Model`` for tests::

    from resprisk.models.branches import acoustic_branch, handcrafted_branch, clinical_branch
    m = acoustic_branch(cfg, variant="full")       # Model: mel (128,251,1) -> [context (256,), attn_weights (15,)]
    m = acoustic_branch(cfg, variant="cnn_only")   # Model: mel -> embedding (128,)
    m = acoustic_branch(cfg, variant="no_attention")  # Model: mel -> embedding (256,)
    m = handcrafted_branch(cfg)                    # Model: hand (70,) -> hand_embed (128,)
    m = clinical_branch(cfg)                       # Model: clin (13,) -> clin_embed (64,)

    emb, attn = apply_acoustic(x, cfg, variant)    # tensors; attn is None unless variant == "full"
    emb = apply_handcrafted(x, cfg); emb = apply_clinical(x, cfg)

Acoustic branch (A): 4 x [Conv2D 3x3 (32, 64, 128, 128), He-normal, L2 -> BatchNorm -> ReLU -> MaxPool 2x2
-> Dropout 0.2] -> (8, 15, 128) -> ``seq_reshape`` to (15, 1024): the **time** axis (251 -> 15 after four
pools) becomes the sequence axis and frequency x channels (8 x 128) the feature axis -> BiLSTM 128 each way,
return sequences -> ``AdditiveAttention`` (``e_t = v^T tanh(W h_t + b)``, softmax over time) named
``attn_context`` returning ``(context (256,), weights (15,))``. Variants: ``cnn_only`` = GAP2D after the CNN
(128-d, ablation A3); ``no_attention`` = BiLSTM + GAP1D (256-d, A4). Layer names ``conv_block1..4`` are the
Conv2D layers of each block (Grad-CAM uses ``conv_block4``).

Handcrafted branch (B): Dense 128 -> BN -> ReLU -> Dense 128 -> BN -> ReLU -> Dropout 0.3, output layer
``hand_embed``. Clinical branch (C): Dense 64 -> BN -> ReLU -> Dropout 0.2 -> Dense 64 -> ReLU, output
layer ``clin_embed``. Input names: ``mel``, ``hand``, ``clin``.
"""
from __future__ import annotations

from typing import Any, Optional

from tensorflow import keras

from resprisk.data.labels import NUM_CLIN, NUM_HAND

ACOUSTIC_VARIANTS = ("full", "cnn_only", "no_attention")


@keras.utils.register_keras_serializable(package="resprisk")
class AdditiveAttention(keras.layers.Layer):
    """Additive (Bahdanau-style) temporal attention: ``e_t = v^T tanh(W h_t + b)``, ``a = softmax(e)``.

    Input ``(batch, T, d)``; returns ``(context (batch, d), weights (batch, T))``.
    """

    def __init__(self, units: int = 128, **kwargs: Any):
        super().__init__(**kwargs)
        self.units = int(units)

    def build(self, input_shape):
        d = int(input_shape[-1])
        self.W = self.add_weight(name="W", shape=(d, self.units), initializer="glorot_uniform", trainable=True)
        self.b = self.add_weight(name="b", shape=(self.units,), initializer="zeros", trainable=True)
        self.v = self.add_weight(name="v", shape=(self.units, 1), initializer="glorot_uniform", trainable=True)
        super().build(input_shape)

    def call(self, h):
        ops = keras.ops
        score = ops.tanh(ops.matmul(h, self.W) + self.b)          # (B, T, units)
        e = ops.squeeze(ops.matmul(score, self.v), axis=-1)       # (B, T)
        a = ops.softmax(e, axis=-1)                               # (B, T)
        context = ops.sum(h * ops.expand_dims(a, -1), axis=1)     # (B, d)
        return context, a

    def compute_output_shape(self, input_shape):
        b, t, d = input_shape
        return (b, d), (b, t)

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg.update({"units": self.units})
        return cfg


# ---------------------------------------------------------------- inputs
def mel_input(cfg: Any) -> keras.KerasTensor:
    return keras.Input(shape=(int(cfg.mel.n_mels), int(cfg.mel.n_frames), 1), name="mel")


def hand_input(cfg: Any) -> keras.KerasTensor:
    return keras.Input(shape=(int(getattr(cfg.handcrafted, "dim", NUM_HAND)),), name="hand")


def clin_input(cfg: Any) -> keras.KerasTensor:
    return keras.Input(shape=(NUM_CLIN,), name="clin")


# ---------------------------------------------------------------- tensor functions
def apply_acoustic(x, cfg: Any, variant: str = "full"):
    """CNN (+ BiLSTM (+ attention)) on a ``(128, 251, 1)`` tensor -> ``(embedding, attn_weights | None)``."""
    if variant not in ACOUSTIC_VARIANTS:
        raise ValueError(f"unknown acoustic variant {variant!r}; expected one of {ACOUSTIC_VARIANTS}")
    cnn = cfg.model.cnn
    reg = keras.regularizers.l2(float(cnn.l2)) if float(cnn.l2) > 0 else None
    for i, filters in enumerate(cnn.filters, start=1):
        x = keras.layers.Conv2D(int(filters), int(cnn.kernel), padding="same", kernel_initializer="he_normal",
                                kernel_regularizer=reg, name=f"conv_block{i}")(x)
        x = keras.layers.BatchNormalization(name=f"bn{i}")(x)
        x = keras.layers.ReLU(name=f"relu{i}")(x)
        x = keras.layers.MaxPooling2D(int(cnn.pool), name=f"pool{i}")(x)
        x = keras.layers.Dropout(float(cnn.dropout), name=f"drop{i}")(x)
    if variant == "cnn_only":
        return keras.layers.GlobalAveragePooling2D(name="acoustic_gap")(x), None

    n_freq, n_time, n_ch = (int(s) for s in x.shape[1:])
    x = keras.layers.Permute((2, 1, 3), name="seq_permute")(x)                       # (B, T, F, C)
    x = keras.layers.Reshape((n_time, n_freq * n_ch), name="seq_reshape")(x)        # (B, T, F*C)
    units = int(cfg.model.bilstm_units)
    lstm = keras.layers.LSTM(units, return_sequences=True, kernel_regularizer=reg)
    h = keras.layers.Bidirectional(lstm, name="bilstm")(x)                           # (B, T, 2*units)
    if variant == "no_attention":
        return keras.layers.GlobalAveragePooling1D(name="acoustic_gap")(h), None
    context, weights = AdditiveAttention(int(cfg.model.attention_units), name="attn_context")(h)
    return context, weights


def apply_handcrafted(x, cfg: Any):
    enc = cfg.model.hand_encoder
    reg = keras.regularizers.l2(float(cfg.train.l2)) if float(cfg.train.l2) > 0 else None
    units = [int(u) for u in enc.units]
    for i, u in enumerate(units[:-1], start=1):
        x = keras.layers.Dense(u, kernel_regularizer=reg, name=f"hand_dense{i}")(x)
        x = keras.layers.BatchNormalization(name=f"hand_bn{i}")(x)
        x = keras.layers.ReLU(name=f"hand_relu{i}")(x)
    x = keras.layers.Dense(units[-1], kernel_regularizer=reg, name=f"hand_dense{len(units)}")(x)
    x = keras.layers.BatchNormalization(name=f"hand_bn{len(units)}")(x)
    x = keras.layers.ReLU(name=f"hand_relu{len(units)}")(x)
    return keras.layers.Dropout(float(enc.dropout), name="hand_embed")(x)


def apply_clinical(x, cfg: Any):
    enc = cfg.model.clin_encoder
    reg = keras.regularizers.l2(float(cfg.train.l2)) if float(cfg.train.l2) > 0 else None
    units = [int(u) for u in enc.units]
    x = keras.layers.Dense(units[0], kernel_regularizer=reg, name="clin_dense1")(x)
    x = keras.layers.BatchNormalization(name="clin_bn1")(x)
    x = keras.layers.ReLU(name="clin_relu1")(x)
    x = keras.layers.Dropout(float(enc.dropout), name="clin_drop1")(x)
    x = keras.layers.Dense(units[-1], kernel_regularizer=reg, name="clin_dense2")(x)
    return keras.layers.ReLU(name="clin_embed")(x)


# ---------------------------------------------------------------- stand-alone models
def acoustic_branch(cfg: Any, variant: str = "full") -> keras.Model:
    """``keras.Model``: ``mel`` -> ``[context, attn_weights]`` (full) or ``embedding`` (other variants)."""
    inp = mel_input(cfg)
    emb, attn = apply_acoustic(inp, cfg, variant)
    outputs = [emb, attn] if attn is not None else emb
    return keras.Model(inp, outputs, name=f"acoustic_{variant}")


def handcrafted_branch(cfg: Any) -> keras.Model:
    inp = hand_input(cfg)
    return keras.Model(inp, apply_handcrafted(inp, cfg), name="handcrafted")


def clinical_branch(cfg: Any) -> keras.Model:
    inp = clin_input(cfg)
    return keras.Model(inp, apply_clinical(inp, cfg), name="clinical")


def embedding_dim(cfg: Any, branch: str, variant: Optional[str] = "full") -> int:
    """Width of a branch's embedding: A 256 (full / no_attention) or 128 (cnn_only); B 128; C 64."""
    if branch == "A":
        return int(cfg.model.cnn.filters[-1]) if variant == "cnn_only" else 2 * int(cfg.model.bilstm_units)
    if branch == "B":
        return int(cfg.model.hand_encoder.units[-1])
    if branch == "C":
        return int(cfg.model.clin_encoder.units[-1])
    raise ValueError(f"unknown branch {branch!r}")
