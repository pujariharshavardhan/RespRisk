"""Sub-command ``train``: train one experiment (spec AC-4.7 to AC-4.9, contract 2.4). Owner: WP5.

Usage::

    python -m resprisk train --exp B3 [--quick] [--epochs N] [--no-aug]
    python -m resprisk train --exp B1 --quick        # B1 / B2 dispatch to resprisk.train.classical (WP4)

Python API (used by WP6/7/8)::

    from resprisk.train import run as train_run
    result = train_run.train(cfg)                           # cfg = config.load(exp="F", quick=...)
    model = train_run.load_model(cfg, "F")                  # <models>/F.keras with the custom layers registered
    emb = train_run.export_embeddings(cfg, exp="F", split="train")   # (n, 384) float32: [attn_context || hand_embed]
    cfg_b3 = train_run.with_exp(cfg, "B3")                  # same config, another experiment

``train(cfg, clinical_override=None, risk_override=None, epochs=None, augment=True, verbose=None)``
returns ``{exp, best_epoch, epochs_run, val_metrics: {disease_macro_f1, risk_macro_f1}, test_metrics_preview:
{<head>_accuracy, <head>_macro_f1}, seconds, caps, files, ...}`` and writes ``<models>/<exp>.keras``,
``<runs>/<exp>/curves.csv`` (``epoch,loss,loss_disease,loss_risk,val_loss,val_macro_f1_disease,
val_macro_f1_risk,val_monitor,lr``), ``fig_curves.png`` and ``run.json``.

Training: Adam ``train.lr`` with ``clipnorm``; batch ``train.batch_size``; label-smoothed CE per head on
one-hot targets with balanced class weights applied as per-sample weights (``common.prepare``);
``loss_weights = {disease: 1, risk: exp.lambda_risk}``; epochs = ``quick.epochs`` in quick mode else
``min(train.epochs, cpu.max_epochs or 80)``; ``cpu.steps_per_epoch`` caps the steps (dataset repeated);
callbacks in ``resprisk.train.callbacks`` (macro-F1 monitor first, then EarlyStopping / ReduceLROnPlateau /
ModelCheckpoint on ``val_monitor``); augmentation from the bank when ``build-features --aug`` built it.

Clinical inputs (branch C) and risk labels (risk head) come from WP4's ``resprisk.clinical.table.align_clinical``
(lazy import); tests and the ablation pass ``clinical_override`` / ``risk_override`` as ``{split: array}``
dicts aligned to ``index_<split>.csv`` rows instead.

B3 only (AC-4.8): after training the validation / test numbers are printed next to the Paper's from
``report/number_sources.txt``; a validation macro-F1 below ``train.b3_min_val_macro_f1`` exits with a hint
(skipped in quick mode, where fixture numbers mean nothing).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd
import yaml

from resprisk.data.labels import NUM_CLIN
from resprisk.features import cache as cache_mod
from resprisk.train import common
from resprisk.train.callbacks import MacroF1Monitor, standard_callbacks

log = logging.getLogger(__name__)

NUMBER_SOURCES = Path(__file__).resolve().parent.parent.parent / "report" / "number_sources.txt"
REPRO_METRICS = ("accuracy", "macro_f1", "macro_auc")


# ---------------------------------------------------------------- CLI
def register(subparsers) -> None:
    p = subparsers.add_parser("train", help="train one experiment (--exp B1..F_md)")
    p.add_argument("--epochs", type=int, default=None, help="override the epoch count (after the caps)")
    p.add_argument("--no-aug", action="store_true", help="train on the clean cache only (no bank, no SpecAugment)")


def main(cfg: Any, epochs: Optional[int] = None, no_aug: bool = False, **kwargs: Any) -> int:
    exp = getattr(cfg, "exp", None)
    if exp is None:
        print("train: --exp ID is required (B1, B2, B3, A1..A7, F, F_l05, F_l20, F_md)", file=sys.stderr)
        return 2
    if str(exp.kind) == "classical":
        classical = _classical_module()
        result = classical.main(cfg, exp=str(exp.id))
        return result if isinstance(result, int) else 0
    train(cfg, epochs=epochs, augment=not no_aug)
    return 0


def _classical_module():
    """``resprisk.train.classical`` (WP4), imported lazily with a clear error when it is missing."""
    try:
        classical = importlib.import_module("resprisk.train.classical")
    except ImportError as exc:
        raise ImportError("B1/B2 need resprisk.train.classical (WP4), which is not available yet: "
                          f"{exc}") from exc
    return classical


# ---------------------------------------------------------------- config helpers
def with_exp(cfg: Any, exp_id: str) -> Any:
    """Copy of ``cfg`` with ``cfg.exp`` replaced by ``configs/<exp_id>.yaml`` (paths, caps, quick mode kept).

    Other top-level sections of the experiment file (``model`` for F_md) are deep-merged over the copy, as
    ``config.load(exp=...)`` does; call it on a base config (no experiment loaded) so nothing sticks.
    """
    from resprisk.config import Config, Exp, deep_merge

    path = Path(cfg.root) / "configs" / f"{exp_id}.yaml"
    if not path.is_file():
        raise ValueError(f"unknown experiment id {exp_id!r}: {path} missing")
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    extra = {k: v for k, v in raw.items() if k != "exp" and isinstance(v, dict)}
    if extra:
        new = Config.model_validate(deep_merge(cfg.to_dict(), extra))
    else:
        new = cfg.model_copy(deep=True)
    new.exp = Exp.model_validate(raw["exp"])
    try:
        new._root = cfg.root
        new._config_path = cfg.config_path
    except Exception:  # pragma: no cover - private attrs already copied
        pass
    return new


def config_sha256(cfg: Any) -> str:
    payload = json.dumps(cfg.to_dict(), sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def planned_epochs(cfg: Any, epochs: Optional[int] = None) -> int:
    if epochs is not None:
        return max(1, int(epochs))
    if getattr(cfg, "quick_mode", False):
        return max(1, int(cfg.quick.epochs))
    cap = cfg.cpu.max_epochs if cfg.cpu.max_epochs else 80
    return max(1, min(int(cfg.train.epochs), int(cap)))


def caps_used(cfg: Any, epochs: int, steps: Optional[int]) -> dict:
    return {"threads": int(cfg.cpu.threads), "max_epochs": cfg.cpu.max_epochs,
            "steps_per_epoch": cfg.cpu.steps_per_epoch, "epochs_planned": int(epochs),
            "steps_per_epoch_used": steps, "quick": bool(getattr(cfg, "quick_mode", False)),
            "batch_size": int(cfg.train.batch_size)}


def model_path(cfg: Any, exp: str) -> Path:
    return cfg.resolve(cfg.paths.models) / f"{exp}.keras"


def run_dir(cfg: Any, exp: str) -> Path:
    return cfg.resolve(cfg.paths.runs) / exp


# ---------------------------------------------------------------- clinical arrays
def clinical_arrays(cfg: Any, splits: tuple[str, ...], need_clin: bool, need_risk: bool,
                    clinical_override: Optional[Mapping[str, np.ndarray]] = None,
                    risk_override: Optional[Mapping[str, np.ndarray]] = None) -> dict[str, tuple]:
    """``{split: (clin (n,13) | None, risk (n,) | None)}`` aligned to ``index_<split>.csv``.

    Overrides win; otherwise WP4's ``align_clinical(cfg, index_df)`` is imported lazily.
    """
    out: dict[str, tuple] = {}
    clinical_override = dict(clinical_override or {})
    risk_override = dict(risk_override or {})
    for split in splits:
        if not (need_clin or need_risk):
            out[split] = (None, None)
            continue
        _, _, index = cache_mod.open_cache(cfg, split)
        clin = clinical_override.get(split)
        risk = risk_override.get(split)
        if (need_clin and clin is None) or (need_risk and risk is None):
            try:
                from resprisk.clinical.table import align_clinical
            except ImportError as exc:
                raise ImportError(
                    "this experiment needs clinical inputs / risk labels: resprisk.clinical.table.align_clinical "
                    "(WP4) is not available yet; run `make-clinical` once it lands or pass "
                    f"clinical_override / risk_override ({exc})") from exc
            clin_a, risk_a = align_clinical(cfg, index)
            clin = clin if clin is not None else clin_a
            risk = risk if risk is not None else risk_a
        if clin is not None:
            clin = np.asarray(clin, dtype=np.float32)
            if clin.shape != (len(index), NUM_CLIN):
                raise ValueError(f"clinical[{split}] shape {clin.shape} != ({len(index)}, {NUM_CLIN})")
        if risk is not None:
            risk = np.asarray(risk, dtype=np.int32).reshape(-1)
            if risk.shape != (len(index),):
                raise ValueError(f"risk[{split}] shape {risk.shape} != ({len(index)},)")
        out[split] = (clin if need_clin else None, risk if need_risk else None)
    return out


# ---------------------------------------------------------------- training
def _metrics_preview(ys: Mapping[str, np.ndarray], ps: Mapping[str, np.ndarray]) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score

    out = {}
    for h in ys:
        y, p = ys[h], ps[h].argmax(axis=-1)
        out[f"{h}_accuracy"] = float(accuracy_score(y, p)) if len(y) else float("nan")
        out[f"{h}_macro_f1"] = float(f1_score(y, p, average="macro", labels=list(range(common.N_CLASSES[h])),
                                              zero_division=0)) if len(y) else float("nan")
        if len(y) and len(np.unique(y)) > 1:
            try:
                from sklearn.metrics import roc_auc_score

                out[f"{h}_macro_auc"] = float(roc_auc_score(y, ps[h], multi_class="ovr", average="macro",
                                                            labels=list(range(common.N_CLASSES[h]))))
            except ValueError:
                out[f"{h}_macro_auc"] = float("nan")
    return out


def train(cfg: Any, clinical_override: Optional[Mapping[str, np.ndarray]] = None,
          risk_override: Optional[Mapping[str, np.ndarray]] = None, epochs: Optional[int] = None,
          augment: bool = True, verbose: Optional[int] = None) -> dict:
    """Train ``cfg.exp`` end to end; see the module docstring for the return dict and files."""
    from tensorflow import keras

    from resprisk.data.dataset import make_dataset
    from resprisk.models import registry
    from resprisk.seed import seed_everything

    seed_everything(cfg)
    spec = registry.exp_spec(cfg)
    exp = spec["id"]
    if spec["kind"] != "neural":
        classical = _classical_module()
        return classical.main(cfg, exp=exp)
    heads = spec["heads"]
    t0 = time.time()
    verbose = int(verbose if verbose is not None else (1 if sys.stdout.isatty() else 2))

    need_clin, need_risk = "C" in spec["branches"], "risk" in heads
    arrays = clinical_arrays(cfg, ("train", "val", "test"), need_clin, need_risk, clinical_override, risk_override)

    aug_on = bool(augment) and cache_mod.bank_is_valid(cfg)
    if augment and not aug_on:
        log.warning("augmentation bank missing or stale under %s; training on the clean cache only "
                    "(run `build-features --aug`)", cache_mod.bank_dir(cfg))
    ds_train = make_dataset(cfg, "train", cfg.exp, augment=aug_on, shuffle=True, seed=cfg.seed,
                            clinical=arrays["train"][0], risk=arrays["train"][1])
    ds_val = make_dataset(cfg, "val", cfg.exp, augment=False, shuffle=False, seed=cfg.seed,
                          clinical=arrays["val"][0], risk=arrays["val"][1])
    ds_test = make_dataset(cfg, "test", cfg.exp, augment=False, shuffle=False, seed=cfg.seed,
                           clinical=arrays["test"][0], risk=arrays["test"][1])

    weights = common.head_class_weights(cfg, ds_train.index, arrays["train"][1], heads)
    n_epochs = planned_epochs(cfg, epochs)
    steps = None
    if cfg.cpu.steps_per_epoch:
        steps = max(1, min(int(cfg.cpu.steps_per_epoch), int(ds_train.steps_per_epoch)))
    fit_train = common.prepare(ds_train, heads, weights, repeat=steps is not None)
    fit_val = common.prepare(ds_val, heads, None)

    model = registry.build(cfg)
    optimizer = keras.optimizers.Adam(learning_rate=float(cfg.train.lr), clipnorm=float(cfg.train.clipnorm))
    model.compile(optimizer=optimizer, loss={h: common.make_loss(cfg) for h in heads},
                  loss_weights=common.loss_weights(cfg, heads, spec["lambda_risk"]))

    mpath = model_path(cfg, exp)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    rdir = run_dir(cfg, exp)
    rdir.mkdir(parents=True, exist_ok=True)
    callbacks = standard_callbacks(cfg, fit_val, heads, datasets=[ds_train, fit_train], checkpoint_path=mpath)
    monitor: MacroF1Monitor = callbacks[1]
    early = callbacks[2]

    log.info("train %s: heads=%s branches=%s fusion=%s epochs=%d steps=%s n=%d/%d/%d params=%d aug=%s",
             exp, heads, spec["branches"], spec["fusion"], n_epochs, steps, ds_train.n_rows, ds_val.n_rows,
             ds_test.n_rows, model.count_params(), aug_on)
    history = model.fit(fit_train, validation_data=fit_val, epochs=n_epochs, steps_per_epoch=steps,
                        callbacks=callbacks, verbose=verbose, shuffle=False)   # dataset shuffles itself
    hist = {k: [float(x) for x in v] for k, v in history.history.items()}
    epochs_run = len(hist.get("loss", []))
    monitors = hist.get("val_monitor", [])
    best_epoch = int(np.argmax(monitors)) + 1 if monitors else epochs_run
    best_attr = getattr(early, "best_epoch", None)
    if isinstance(best_attr, (int, np.integer)) and best_attr >= 0 and monitors:
        best_epoch = int(best_attr) + 1

    # Best weights were restored by EarlyStopping; save the graph + weights without the optimizer state
    # (a fresh uncompiled Model over the same layers) so the file stays about a third of the size.
    keras.Model(inputs=model.input, outputs=model.output, name=model.name).save(mpath)
    curves = common.curves_frame(hist, heads)
    common.write_curves(curves, rdir, title=f"{exp}: training curves")

    val_logs = monitor.compute(model)
    val_metrics = {f"{h}_macro_f1": val_logs[f"val_macro_f1_{h}"] for h in heads}
    val_metrics["monitor"] = val_logs["val_monitor"]
    val_ys, val_ps = monitor.collect(model)
    val_metrics.update({k: v for k, v in _metrics_preview(val_ys, val_ps).items() if not k.endswith("macro_f1")})
    test_monitor = MacroF1Monitor(common.prepare(ds_test, heads, None), heads)
    test_ys, test_ps = test_monitor.collect(model)
    test_preview = _metrics_preview(test_ys, test_ps)

    seconds = time.time() - t0
    result = {
        "exp": exp, "kind": "neural", "seed": int(cfg.seed), "config_sha256": config_sha256(cfg),
        "branches": spec["branches"], "acoustic": spec["acoustic"], "fusion": spec["fusion"], "heads": heads,
        "lambda_risk": spec["lambda_risk"] if "risk" in heads else None,
        "best_epoch": int(best_epoch), "epochs_run": int(epochs_run),
        "val_metrics": val_metrics, "test_metrics_preview": test_preview,
        "seconds": float(seconds), "seconds_per_epoch": float(seconds / max(epochs_run, 1)),
        "caps": caps_used(cfg, n_epochs, steps), "augment": aug_on, "params": int(model.count_params()),
        "n": {"train": ds_train.n_rows, "val": ds_val.n_rows, "test": ds_test.n_rows},
        "class_weights": {h: [float(x) for x in w] for h, w in weights.items()},
        "files": {"model": str(mpath), "curves": str(rdir / "curves.csv"), "fig_curves": str(rdir / "fig_curves.png"),
                  "run": str(rdir / "run.json")},
    }
    if exp == "B3":
        result["reported"] = reported_numbers("B3")
        print(reproduction_report(result), flush=True)
    with open(rdir / "run.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, default=_json_default)
    log.info("train %s done in %.1fs: val %s test %s", exp, seconds, val_metrics, test_preview)
    if exp == "B3":
        b3_guard(cfg, val_metrics["disease_macro_f1"])
    return result


def _json_default(o: Any):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ---------------------------------------------------------------- B3 reproduction print-out and guard
def reported_numbers(prefix: str = "B3", path: Path = NUMBER_SOURCES) -> dict[str, dict]:
    """``{metric: {"value": float, "source": str}}`` for lines ``<prefix>.<metric> <value> reported by ...``."""
    out: dict[str, dict] = {}
    if not Path(path).is_file():
        log.warning("number sources file missing: %s", path)
        return out
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=2)
        if len(parts) < 2 or not parts[0].startswith(prefix + "."):
            continue
        try:
            value = float(parts[1])
        except ValueError:
            continue
        out[parts[0][len(prefix) + 1:]] = {"value": value, "source": parts[2] if len(parts) > 2 else ""}
    return out


def reproduction_report(result: Mapping[str, Any]) -> str:
    """Text table: our B3 validation / test numbers next to the Paper's reported ones (never asserted)."""
    rep = result.get("reported") or reported_numbers("B3")
    tol = rep.get("reproduction_tolerance", {}).get("value", 0.02)
    val, test = result.get("val_metrics", {}), result.get("test_metrics_preview", {})
    quick = bool((result.get("caps") or {}).get("quick"))
    lines = ["B3 reproduction check (spec AC-4.8; Plan target: within ~%.0f points of the Paper)" % (tol * 100)]
    if quick:
        lines.append("  NOTE: quick mode on fixture data - these numbers are smoke-test values, not results.")
    lines.append(f"  {'metric':<10} {'ours val':>9} {'ours test':>10} {'reported':>9} {'gap(test)':>10}  source")
    for m in REPRO_METRICS:
        v = val.get(f"disease_{m}", float("nan"))
        t = test.get(f"disease_{m}", float("nan"))
        r = rep.get(m, {})
        rv = r.get("value", float("nan"))
        gap = t - rv if (rv == rv and t == t) else float("nan")
        lines.append(f"  {m:<10} {v:>9.4f} {t:>10.4f} {rv:>9.4f} {gap:>+10.4f}  {r.get('source', '')}")
    return "\n".join(lines)


def b3_guard(cfg: Any, val_macro_f1: float) -> None:
    """AC-4.8: B3 validation macro-F1 below ``train.b3_min_val_macro_f1`` -> ``SystemExit`` (not in quick mode)."""
    if getattr(cfg, "quick_mode", False):
        return
    threshold = float(cfg.train.b3_min_val_macro_f1)
    if val_macro_f1 < threshold:
        raise SystemExit(
            f"train B3: validation macro-F1 {val_macro_f1:.4f} < {threshold:.2f} (train.b3_min_val_macro_f1). "
            "The reproduction is far from the Paper: check the feature caches (build-features --force), the "
            "label order (resprisk.data.labels.DISEASE vs index_<split>.csv), the split table and the hand scaler "
            "before training anything else.")


# ---------------------------------------------------------------- loading and embeddings
def load_model(cfg: Any, exp: str):
    """``<models>/<exp>.keras`` with the custom layers registered (compile=False)."""
    from tensorflow import keras

    from resprisk.models import registry

    path = model_path(cfg, exp)
    if not path.is_file():
        raise FileNotFoundError(f"model missing: {path} (run `python -m resprisk train --exp {exp}`)")
    return keras.models.load_model(path, custom_objects=registry.CUSTOM_OBJECTS, compile=False)


def embedding_model(model):
    """Sub-model ``{mel, hand} -> [attn_context (256) || hand_embed (128)]`` on the trained graph (F9)."""
    from tensorflow import keras

    inputs = model.input
    if not isinstance(inputs, dict) or "mel" not in inputs or "hand" not in inputs:
        raise ValueError("embedding export needs a model with `mel` and `hand` inputs (A+B branches, e.g. F)")
    ctx = model.get_layer("attn_context").output[0]
    hand = model.get_layer("hand_embed").output
    emb = keras.layers.Concatenate(name="emb")([ctx, hand])
    return keras.Model(inputs={"mel": inputs["mel"], "hand": inputs["hand"]}, outputs=emb, name="embedding")


def export_embeddings(cfg: Any, exp: str = "F", split: str = "train", model=None) -> np.ndarray:
    """``(n, 384)`` float32 embeddings for every row of ``index_<split>.csv`` (cache order, no augmentation)."""
    from resprisk.data.dataset import make_dataset

    model = model if model is not None else load_model(cfg, exp)
    emb_model = embedding_model(model)
    ds = make_dataset(cfg, split, {"branches": ["A", "B"], "heads": ["disease"]}, augment=False, shuffle=False,
                      seed=cfg.seed)
    chunks = [np.asarray(emb_model({"mel": x["mel"], "hand": x["hand"]}, training=False)) for x, _ in ds]
    out = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros((0, 384), np.float32)
    return out


def load_run(cfg: Any, exp: str) -> Optional[dict]:
    path = run_dir(cfg, exp) / "run.json"
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_curves(cfg: Any, exp: str) -> pd.DataFrame:
    return pd.read_csv(run_dir(cfg, exp) / "curves.csv")
