"""Output heads (spec AC-4.5). Owner: WP5.

``disease``: Dense 5 softmax; ``risk``: Dense 3 softmax; Xavier-uniform (``glorot_uniform``) kernels,
L2 from ``train.l2``. ``apply_heads(x, cfg, heads)`` returns a dict ``{name: tensor}`` in the order given.
"""
from __future__ import annotations

from typing import Any, Iterable

from tensorflow import keras

from resprisk.data.labels import NUM_DISEASE, NUM_RISK

HEAD_NAMES = ("disease", "risk")


def head_units(cfg: Any, head: str) -> int:
    if head == "disease":
        return int(getattr(cfg.model.heads, "disease", NUM_DISEASE))
    if head == "risk":
        return int(getattr(cfg.model.heads, "risk", NUM_RISK))
    raise ValueError(f"unknown head {head!r}; expected one of {HEAD_NAMES}")


def head(x, cfg: Any, name: str):
    reg = keras.regularizers.l2(float(cfg.train.l2)) if float(cfg.train.l2) > 0 else None
    return keras.layers.Dense(head_units(cfg, name), activation="softmax", kernel_initializer="glorot_uniform",
                              kernel_regularizer=reg, name=name)(x)


def apply_heads(x, cfg: Any, heads: Iterable[str]) -> dict:
    out = {}
    for name in heads:
        if name in out:
            raise ValueError(f"duplicate head {name!r}")
        out[name] = head(x, cfg, name)
    if not out:
        raise ValueError("a model needs at least one head")
    return out
