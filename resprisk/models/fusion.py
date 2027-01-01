"""Fusion of branch embeddings (spec AC-4.4, contract 2.4). Owner: WP5.

::

    from resprisk.models.fusion import fuse
    fused, gate = fuse({"A": ctx, "B": hand_embed, "C": clin_embed}, cfg, kind="gated")   # gate (B, 3)
    fused, _    = fuse({"A": ctx, "B": hand_embed}, cfg, kind="concat")                   # gate None
    fused, _    = fuse({"A": ctx}, cfg, kind="none")                                      # single branch

* ``concat``: concatenate the present embeddings (448 for A+B+C, 384 for A+B - Paper Eq. 8) -> Dense 256
  ReLU -> Dropout 0.3; the Dropout layer is named ``fusion``.
* ``gated``: each embedding -> Dense ``model.fusion.gated_projection`` tanh (``proj_<branch>``); the
  ``GatedFusion`` layer named ``gate`` computes a softmax over the branches from the concatenated
  projections (one Dense ``n_branches``) and returns ``(weighted sum, gate weights (n_branches,))``;
  then Dense 256 ReLU -> Dropout 0.3 (``fusion``).
* ``none`` (single-branch experiments A1, A2): the embedding goes straight to Dense 256 ReLU + Dropout,
  still named ``fusion``, so the heads always see the same width.

Branch order in the gate vector is the order of ``embeddings`` (A, B, C in the registry).
"""
from __future__ import annotations

import logging
from typing import Any, Mapping, Optional

from tensorflow import keras

log = logging.getLogger(__name__)

FUSION_KINDS = ("concat", "gated", "none")


@keras.utils.register_keras_serializable(package="resprisk")
class GatedFusion(keras.layers.Layer):
    """Softmax gate over ``n`` equally sized projections: ``g = softmax(Dense_n([p_1 .. p_n]))``,
    ``fused = sum_i g_i p_i``. Input: list of ``n`` tensors ``(batch, d)``; returns ``(fused (batch, d), g (batch, n))``.
    """

    def __init__(self, n_branches: int, l2: float = 0.0, modality_dropout: float = 0.0,
                 drop_branch: Optional[int] = None, seed: Optional[int] = None, **kwargs: Any):
        super().__init__(**kwargs)
        self.n_branches = int(n_branches)
        self.l2 = float(l2)
        self.modality_dropout = float(modality_dropout)
        self.drop_branch = None if drop_branch is None else int(drop_branch)
        self.seed = seed
        if not 0.0 <= self.modality_dropout < 1.0:
            raise ValueError(f"modality_dropout must be in [0, 1), got {self.modality_dropout}")
        if self.drop_branch is not None and not 0 <= self.drop_branch < self.n_branches:
            raise ValueError(f"drop_branch {self.drop_branch} outside 0..{self.n_branches - 1}")
        self._seed_gen = keras.random.SeedGenerator(seed) if self.modality_dropout > 0 else None
        reg = keras.regularizers.l2(self.l2) if self.l2 > 0 else None
        self.gate_dense = keras.layers.Dense(self.n_branches, activation="softmax", kernel_regularizer=reg,
                                             kernel_initializer="glorot_uniform", name="gate_dense")

    def build(self, input_shape):
        d = sum(int(s[-1]) for s in input_shape)
        self.gate_dense.build((None, d))
        super().build(input_shape)

    def call(self, inputs, training=None):
        ops = keras.ops
        if len(inputs) != self.n_branches:
            raise ValueError(f"GatedFusion expects {self.n_branches} inputs, got {len(inputs)}")
        concat = ops.concatenate(list(inputs), axis=-1)
        g = self.gate_dense(concat)                                   # (B, n)
        stacked = ops.stack(list(inputs), axis=1)                     # (B, n, d)
        if training and self.modality_dropout > 0 and self.drop_branch is not None:
            # per-sample keep flag for the dropped branch (1 keep, 0 drop); other branches always kept
            keep = ops.cast(keras.random.uniform((ops.shape(g)[0], 1), seed=self._seed_gen) >= self.modality_dropout,
                            g.dtype)
            cols = ops.cast(ops.arange(self.n_branches) == self.drop_branch, g.dtype)[None, :]   # (1, n)
            mask = 1.0 - cols * (1.0 - keep)                                                    # (B, n)
            g = g * mask
            g = g / ops.maximum(ops.sum(g, axis=-1, keepdims=True), 1e-7)
            stacked = stacked * ops.expand_dims(mask, -1)
        fused = ops.sum(stacked * ops.expand_dims(g, -1), axis=1)     # (B, d)
        return fused, g

    def compute_output_shape(self, input_shape):
        b, d = input_shape[0]
        return (b, d), (b, self.n_branches)

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg.update({"n_branches": self.n_branches, "l2": self.l2, "modality_dropout": self.modality_dropout,
                    "drop_branch": self.drop_branch, "seed": self.seed})
        return cfg


def _dense_block(x, cfg: Any):
    fus = cfg.model.fusion
    reg = keras.regularizers.l2(float(cfg.train.l2)) if float(cfg.train.l2) > 0 else None
    x = keras.layers.Dense(int(fus.units), activation="relu", kernel_regularizer=reg, name="fusion_dense")(x)
    return keras.layers.Dropout(float(fus.dropout), name="fusion")(x)


def fuse(embeddings: Mapping[str, Any], cfg: Any, kind: str = "concat"):
    """Fuse branch embeddings -> ``(fused (256,), gate (n_branches,) | None)``. See the module docstring."""
    if kind not in FUSION_KINDS:
        raise ValueError(f"unknown fusion {kind!r}; expected one of {FUSION_KINDS}")
    names = list(embeddings)
    tensors = [embeddings[n] for n in names]
    if not tensors:
        raise ValueError("fuse() needs at least one embedding")
    if kind == "none" or (kind == "concat" and len(tensors) == 1):
        if len(tensors) != 1:
            raise ValueError(f"fusion 'none' expects exactly one branch, got {names}")
        return _dense_block(tensors[0], cfg), None
    if kind == "concat":
        x = keras.layers.Concatenate(name="concat")(tensors)
        return _dense_block(x, cfg), None
    # gated
    if len(tensors) == 1:
        raise ValueError("gated fusion needs at least two branches")
    fus = cfg.model.fusion
    reg = keras.regularizers.l2(float(cfg.train.l2)) if float(cfg.train.l2) > 0 else None
    proj = [keras.layers.Dense(int(fus.gated_projection), activation="tanh", kernel_regularizer=reg,
                               name=f"proj_{n}")(t) for n, t in zip(names, tensors)]
    p_md = float(getattr(fus, "modality_dropout", 0.0) or 0.0)
    drop_branch = names.index("C") if ("C" in names and p_md > 0) else None
    if p_md > 0 and drop_branch is None:
        log.warning("modality_dropout %.2f set but no clinical branch C among %s; ignored", p_md, names)
    fused, gate = GatedFusion(len(proj), l2=float(cfg.train.l2), modality_dropout=p_md if drop_branch is not None else 0.0,
                              drop_branch=drop_branch, seed=int(getattr(cfg, "seed", 0) or 0), name="gate")(proj)
    return _dense_block(fused, cfg), gate


def concat_width(cfg: Any, branches: list[str], variant: Optional[str] = "full") -> int:
    from resprisk.models.branches import embedding_dim

    return sum(embedding_dim(cfg, b, variant) for b in branches)
