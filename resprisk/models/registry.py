"""Experiment registry (spec AC-4.6, contract 2.4). Owner: WP5.

::

    from resprisk.models import registry
    model = registry.build(cfg)                 # from cfg.exp (config.load(exp="F")); outputs = heads only
    xm = registry.explain_model(model)          # same layers + "attn_weights" (15,) and "gate" (n_branches,)
    fh = registry.build_frozen_head(cfg)        # inputs emb (384,), clin (13,) -> clinical branch + fusion + heads
    registry.CUSTOM_OBJECTS                      # for keras.models.load_model
    registry.PARAM_BANDS[exp_id]                 # (lo, hi) expected trainable parameter counts

``build`` reads ``cfg.exp`` (``id, branches, acoustic, fusion, heads, lambda_risk, kind``) and returns a
functional ``keras.Model`` whose inputs are a dict with the keys of the present branches (``mel``
``(128, 251, 1)``, ``hand`` ``(70,)``, ``clin`` ``(13,)``) and whose outputs are a dict with the present
heads (``disease`` ``(5,)`` softmax, ``risk`` ``(3,)`` softmax) - and nothing else, so ``fit`` needs no
dummy losses. ``explain_model`` rebuilds a model on the same graph (no new weights) exposing in addition
``attn_weights`` (``attn_context`` layer, full acoustic variant) and ``gate`` (``gate`` layer, gated fusion)
where they exist; it works on a freshly built and on a loaded model.

Layer names (contract 2.4): ``conv_block1..4``, ``seq_reshape``, ``bilstm``, ``attn_context``,
``hand_embed``, ``clin_embed``, ``gate``, ``fusion``, ``disease``, ``risk``.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from tensorflow import keras

from resprisk.data.labels import NUM_CLIN
from resprisk.models.branches import (AdditiveAttention, apply_acoustic, apply_clinical, apply_handcrafted,
                                      clin_input, embedding_dim, hand_input, mel_input)
from resprisk.models.fusion import GatedFusion, fuse
from resprisk.models.heads import apply_heads

BRANCH_ORDER = ("A", "B", "C")
INPUT_BY_BRANCH = {"A": "mel", "B": "hand", "C": "clin"}
NEURAL_EXPERIMENTS = ("B3", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "F", "F_l05", "F_l20", "F_md")

# Expected trainable parameter counts per experiment (lo, hi), from the architecture of spec FR-4 with
# the default config; a test asserts build(cfg).count_params() falls inside.
PARAM_BANDS: dict[str, tuple[int, int]] = {
    "B3": (1_300_000, 1_700_000),
    "A1": (1_250_000, 1_650_000),
    "A2": (50_000, 80_000),
    "A3": (280_000, 400_000),
    "A4": (1_300_000, 1_700_000),
    "A5": (1_300_000, 1_700_000),
    "A6": (1_300_000, 1_700_000),
    "A7": (1_300_000, 1_700_000),
    "F": (1_300_000, 1_700_000),
    "F_l05": (1_300_000, 1_700_000),
    "F_l20": (1_300_000, 1_700_000),
    "F_md": (1_300_000, 1_700_000),
}


@keras.utils.register_keras_serializable(package="resprisk")
class Slice(keras.layers.Layer):
    """``x[:, start:stop]`` on the last axis (serialisable alternative to a Lambda)."""

    def __init__(self, start: int, stop: int, **kwargs: Any):
        super().__init__(**kwargs)
        self.start, self.stop = int(start), int(stop)

    def call(self, x):
        return x[:, self.start:self.stop]

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.stop - self.start)

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg.update({"start": self.start, "stop": self.stop})
        return cfg


CUSTOM_OBJECTS: dict[str, Any] = {
    "AdditiveAttention": AdditiveAttention,
    "GatedFusion": GatedFusion,
    "Slice": Slice,
    "resprisk>AdditiveAttention": AdditiveAttention,
    "resprisk>GatedFusion": GatedFusion,
    "resprisk>Slice": Slice,
}


def exp_spec(cfg: Any) -> dict:
    """Normalised experiment description from ``cfg.exp``."""
    exp = getattr(cfg, "exp", None)
    if exp is None:
        raise ValueError("cfg.exp is missing: load the config with exp=<id>")
    branches = [str(b) for b in exp.branches]
    for b in branches:
        if b not in BRANCH_ORDER:
            raise ValueError(f"unknown branch {b!r}")
    branches = [b for b in BRANCH_ORDER if b in branches]
    heads = [str(h) for h in exp.heads]
    fusion = str(exp.fusion or "none")
    acoustic = str(exp.acoustic) if exp.acoustic else None
    if "A" in branches and acoustic is None:
        raise ValueError(f"experiment {exp.id}: branch A needs exp.acoustic")
    if len(branches) == 1 and fusion != "none":
        fusion = "none"
    if len(branches) > 1 and fusion == "none":
        raise ValueError(f"experiment {exp.id}: {len(branches)} branches need fusion concat|gated")
    lam = exp.lambda_risk if exp.lambda_risk is not None else float(cfg.train.lambda_risk)
    return {"id": str(exp.id), "kind": str(getattr(exp, "kind", "neural")), "branches": branches,
            "acoustic": acoustic, "fusion": fusion, "heads": heads, "lambda_risk": float(lam)}


def build(cfg: Any) -> keras.Model:
    """Functional model for ``cfg.exp``: inputs dict (present branches) -> outputs dict (present heads)."""
    spec = exp_spec(cfg)
    if spec["kind"] != "neural":
        raise ValueError(f"experiment {spec['id']} is {spec['kind']}; use resprisk.train.classical")
    inputs: dict[str, Any] = {}
    embeddings: dict[str, Any] = {}
    for b in spec["branches"]:
        if b == "A":
            inputs["mel"] = mel_input(cfg)
            embeddings["A"], _ = apply_acoustic(inputs["mel"], cfg, spec["acoustic"])
        elif b == "B":
            inputs["hand"] = hand_input(cfg)
            embeddings["B"] = apply_handcrafted(inputs["hand"], cfg)
        elif b == "C":
            inputs["clin"] = clin_input(cfg)
            embeddings["C"] = apply_clinical(inputs["clin"], cfg)
    fused, _ = fuse(embeddings, cfg, spec["fusion"])
    outputs = apply_heads(fused, cfg, spec["heads"])
    return keras.Model(inputs=inputs, outputs=outputs, name=f"exp_{spec['id']}")


def _layer_or_none(model: keras.Model, name: str):
    try:
        return model.get_layer(name)
    except ValueError:
        return None


def explain_outputs(model: keras.Model) -> dict:
    """``{"attn_weights": tensor, "gate": tensor}`` for the extras present in ``model`` (same graph)."""
    extras = {}
    attn = _layer_or_none(model, "attn_context")
    if attn is not None:
        extras["attn_weights"] = attn.output[1]
    gate = _layer_or_none(model, "gate")
    if gate is not None:
        extras["gate"] = gate.output[1]
    return extras


def explain_model(model: keras.Model) -> keras.Model:
    """Same graph and weights as ``model``, outputs = heads + ``attn_weights`` / ``gate`` where present."""
    outputs = dict(_outputs_dict(model))
    outputs.update(explain_outputs(model))
    return keras.Model(inputs=model.input, outputs=outputs, name=f"{model.name}_explain")


def _outputs_dict(model: keras.Model) -> dict:
    out = model.output
    if isinstance(out, dict):
        return out
    names = list(model.output_names)
    outs = out if isinstance(out, (list, tuple)) else [out]
    return dict(zip(names, outs))


def input_names(model: keras.Model) -> list[str]:
    inp = model.input
    if isinstance(inp, dict):
        return list(inp)
    return [t.name.split(":")[0] for t in (inp if isinstance(inp, (list, tuple)) else [inp])]


def output_names(model: keras.Model) -> list[str]:
    return list(_outputs_dict(model))


def validate_inputs(model: keras.Model, inputs: Mapping[str, Any]) -> dict:
    """Strict input check: the dict must hold exactly the model's input names (Keras itself only warns and
    silently drops an unexpected key, e.g. ``hand`` given to A1). Returns the dict in model order."""
    expected = input_names(model)
    given = list(inputs)
    missing = [k for k in expected if k not in given]
    extra = [k for k in given if k not in expected]
    if missing or extra:
        raise ValueError(f"model {model.name} expects inputs {expected}; missing {missing}, unexpected {extra}")
    return {k: inputs[k] for k in expected}


def embedding_width(cfg: Any) -> int:
    """Width of the frozen embedding ``[attn_context 256 || hand_embed 128]`` (F9)."""
    return embedding_dim(cfg, "A", "full") + embedding_dim(cfg, "B")


def build_frozen_head(cfg: Any, fusion: Optional[str] = None, heads: Optional[list[str]] = None) -> keras.Model:
    """Clinical branch + fusion + heads of F on frozen embeddings (spec AC-5.7 / F9).

    Inputs ``emb`` ``(384,)`` = ``[attn_context 256 || hand_embed 128]`` (from ``export_embeddings``) and
    ``clin`` ``(13,)``; the fusion (gated by default, F's) runs over three "branches": the first 256 of
    ``emb``, the last 128 of ``emb`` and the clinical embedding. Outputs ``disease`` and ``risk``.
    """
    d_a, d_b = embedding_dim(cfg, "A", "full"), embedding_dim(cfg, "B")
    fusion = fusion or "gated"
    heads = list(heads or ["disease", "risk"])
    emb = keras.Input(shape=(d_a + d_b,), name="emb")
    clin = keras.Input(shape=(NUM_CLIN,), name="clin")
    embeddings = {
        "A": Slice(0, d_a, name="emb_acoustic")(emb),
        "B": Slice(d_a, d_a + d_b, name="emb_hand")(emb),
        "C": apply_clinical(clin, cfg),
    }
    fused, _ = fuse(embeddings, cfg, fusion)
    outputs = apply_heads(fused, cfg, heads)
    return keras.Model(inputs={"emb": emb, "clin": clin}, outputs=outputs, name="frozen_head")
