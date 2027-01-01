"""Sub-command ``cv``: patient-grouped K-fold cross-validation (spec AC-5.4, F15). Owner: WP6.

Usage::

    python -m resprisk cv --exp B3|F [--quick]

``run(cfg, exp) -> DataFrame`` (``<results>/table_cv.csv``, columns ``exp,fold,head,accuracy,macro_f1,
macro_auc,qwk,high_recall`` + ``n_train,n_val,n_test,epochs_run,best_epoch,seconds``; one row per fold and
head, then ``fold = mean`` and ``fold = sd`` rows per head; rows of other experiments already in the
file are kept):

* **Pool** every Asthma row of the train, val and test caches (``pooled_arrays``: the three memmaps are
  concatenated in memory, 1,211 x 128 x 251 float32 ~ 156 MB; hand vectors unscaled; the index keeps the
  original split as a column).
* **Folds** from ``cfg.paths.cv_file`` (``filepath,fold``, written by ``build-split``) when every pooled row
  is listed there, else computed with ``StratifiedGroupKFold(cfg.split.cv_folds, seed)`` on ``patient_id``
  (the fallback is logged). Quick mode runs only the first ``cfg.quick.cv_folds`` folds.
* **Inner split** of each fold's training part: grouped ``StratifiedGroupKFold(round(1 / split.inner_val))``,
  first fold = the early-stopping validation set (~15 %), never sharing a patient with the training rows.
* **Per fold**: the handcrafted scaler is re-fitted on the fold's training rows (no test row touches the
  statistics); the clinical vectors and risk labels are fixed per patient (``align_clinical`` on the pooled
  index with the saved ``clin_scaler.json``, as in the main run); the model is built with
  ``registry.build`` and trained by ``fit_arrays`` - the same optimiser, losses, class weights, label
  smoothing, loss weights and callbacks as ``train.run.train`` (``train.common`` + ``train.callbacks``),
  on in-memory arrays instead of the cache pipeline, **without the augmentation bank or SpecAugment**
  (a bank exists only for the main train split) and without the ``cpu.steps_per_epoch`` cap; epochs =
  ``cfg.quick.epochs`` in quick mode, else ``min(cfg.cpu.cv_max_epochs, cfg.train.epochs)``.
* Metrics on the fold's test rows: disease ``accuracy, macro_f1, macro_auc``; risk additionally
  ``qwk, high_recall``. Test-split numbers (``evaluate``) remain the headline; CV is the reliability check.

The fold machinery (``pooled_arrays``, ``fold_assignments``, ``inner_split``) is NumPy / sklearn only and
unit-tested without training; ``fit_arrays`` is shared with the ablation (``resprisk.eval.ablation``).
"""
from __future__ import annotations

import logging
import time
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from resprisk.eval import metrics as metrics_mod

log = logging.getLogger(__name__)

COLUMNS = ["exp", "fold", "head", "accuracy", "macro_f1", "macro_auc", "qwk", "high_recall", "n_train", "n_val",
           "n_test", "epochs_run", "best_epoch", "seconds"]
METRIC_COLUMNS = ["accuracy", "macro_f1", "macro_auc", "qwk", "high_recall"]
SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------- CLI
def register(subparsers) -> None:
    subparsers.add_parser("cv", help="patient-grouped 5-fold cross-validation (--exp B3|F)")


def main(cfg: Any, **kwargs: Any) -> int:
    import sys

    from resprisk.data.card import setup_logging

    setup_logging()
    exp = getattr(cfg, "exp", None)
    if exp is None:
        print("cv: --exp ID is required (B3 or F)", file=sys.stderr)
        return 2
    run(cfg, str(exp.id))
    return 0


# ---------------------------------------------------------------- data pooling and folds
def pooled_arrays(cfg: Any) -> dict:
    """``{mel (n,128,251) float32, hand (n,70) unscaled, index}`` over train+val+test, ``index.split`` kept."""
    from resprisk.features import cache as cache_mod

    mels, hands, frames = [], [], []
    for s in SPLITS:
        m, h, idx = cache_mod.open_cache(cfg, s)
        mels.append(np.asarray(m, dtype=np.float32))
        hands.append(np.asarray(h, dtype=np.float32))
        idx = idx.copy()
        idx["split"] = s
        frames.append(idx)
    index = pd.concat(frames, ignore_index=True)
    index["row"] = np.arange(len(index))
    return {"mel": np.concatenate(mels), "hand": np.concatenate(hands), "index": index}


def fold_assignments(cfg: Any, index: pd.DataFrame, n_folds: Optional[int] = None) -> np.ndarray:
    """Fold id per pooled row from ``cfg.paths.cv_file`` when complete, else a fresh grouped split."""
    n_folds = int(n_folds or cfg.split.cv_folds)
    path = cfg.resolve(cfg.paths.cv_file)
    fps = index["filepath"].astype(str)
    if path.is_file():
        table = pd.read_csv(path, dtype={"filepath": str})
        mapping = dict(zip(table["filepath"].astype(str), table["fold"].astype(int)))
        if all(f in mapping for f in fps):
            folds = np.array([mapping[f] for f in fps], dtype=int)
            log.info("cv: folds from %s (%d folds)", cfg.relative(path), len(np.unique(folds)))
            return folds
        log.warning("cv: %s does not list every cached row; recomputing the folds", cfg.relative(path))
    else:
        log.warning("cv: %s missing (run `build-split`); computing folds with StratifiedGroupKFold", cfg.relative(path))
    return grouped_folds(index["label_index"].to_numpy(), index["patient_id"].fillna("").astype(str).to_numpy(),
                         n_folds, int(cfg.seed))


def grouped_folds(labels: np.ndarray, groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    labels = np.asarray(labels)
    groups = np.asarray(groups).astype(str)
    n_folds = max(2, min(int(n_folds), len(np.unique(groups))))
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=int(seed))
    out = np.full(len(labels), -1, dtype=int)
    for k, (_, test_idx) in enumerate(sgkf.split(np.zeros(len(labels)), labels, groups)):
        out[test_idx] = k
    return out


def inner_split(labels: np.ndarray, groups: np.ndarray, inner_val: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``(train_idx, val_idx)`` positions: grouped, ~``inner_val`` of the rows in val, no shared group."""
    labels = np.asarray(labels)
    groups = np.asarray(groups).astype(str)
    n_groups = len(np.unique(groups))
    n_splits = max(2, min(int(round(1.0 / float(inner_val))), n_groups))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    train_idx, val_idx = next(iter(sgkf.split(np.zeros(len(labels)), labels, groups)))
    return np.sort(train_idx), np.sort(val_idx)


def planned_cv_epochs(cfg: Any) -> int:
    if getattr(cfg, "quick_mode", False):
        return max(1, int(cfg.quick.epochs))
    return max(1, min(int(cfg.cpu.cv_max_epochs), int(cfg.train.epochs)))


# ---------------------------------------------------------------- in-memory trainer (shared with the ablation)
def arrays_dataset(inputs: Mapping[str, np.ndarray], targets: Mapping[str, np.ndarray], batch: int,
                   shuffle: bool, seed: int):
    import tensorflow as tf

    n = len(next(iter(targets.values())))
    x = {k: np.ascontiguousarray(np.asarray(v, dtype=np.float32)) for k, v in inputs.items()}
    y = {k: np.asarray(v, dtype=np.int32).reshape(-1) for k, v in targets.items()}
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(max(n, 1), seed=int(seed), reshuffle_each_iteration=True)
    ds = ds.batch(int(batch)).prefetch(tf.data.AUTOTUNE)
    ds.n_rows = int(n)
    ds.target_keys = list(y)
    ds.input_keys = list(x)
    return ds


def fit_arrays(cfg: Any, model, train_inputs: Mapping[str, np.ndarray], train_targets: Mapping[str, np.ndarray],
               val_inputs: Mapping[str, np.ndarray], val_targets: Mapping[str, np.ndarray], heads: list[str],
               epochs: int, lambda_risk: Optional[float] = None, verbose: int = 0) -> dict:
    """WP5's training recipe on in-memory arrays (no bank / SpecAugment, no steps cap); returns history info."""
    from tensorflow import keras

    from resprisk.train import common
    from resprisk.train.callbacks import standard_callbacks

    heads = list(heads)
    batch = int(cfg.train.batch_size)
    ds_train = arrays_dataset(train_inputs, train_targets, batch, shuffle=True, seed=int(cfg.seed))
    ds_val = arrays_dataset(val_inputs, val_targets, batch, shuffle=False, seed=int(cfg.seed))
    weights = {}
    for h in heads:
        y = np.asarray(train_targets[h])
        weights[h] = (common.class_weights(y, common.N_CLASSES[h]) if bool(cfg.train.class_weights)
                      else np.ones(common.N_CLASSES[h], np.float32))
    fit_train = common.prepare(ds_train, heads, weights)
    fit_val = common.prepare(ds_val, heads, None)
    optimizer = keras.optimizers.Adam(learning_rate=float(cfg.train.lr), clipnorm=float(cfg.train.clipnorm))
    model.compile(optimizer=optimizer, loss={h: common.make_loss(cfg) for h in heads},
                  loss_weights=common.loss_weights(cfg, heads, lambda_risk))
    callbacks = standard_callbacks(cfg, fit_val, heads, datasets=[], checkpoint_path=None)
    t0 = time.time()
    history = model.fit(fit_train, validation_data=fit_val, epochs=int(epochs), callbacks=callbacks,
                        verbose=verbose, shuffle=False)
    hist = {k: [float(x) for x in v] for k, v in history.history.items()}
    monitors = hist.get("val_monitor", [])
    best = int(np.argmax(monitors)) + 1 if monitors else len(hist.get("loss", []))
    return {"epochs_run": len(hist.get("loss", [])), "best_epoch": best, "seconds": time.time() - t0,
            "history": hist, "class_weights": {h: w.tolist() for h, w in weights.items()}}


def predict_arrays(model, inputs: Mapping[str, np.ndarray], batch: int = 64) -> dict[str, np.ndarray]:
    """``{head: p}`` for in-memory inputs (eval mode, batched)."""
    n = len(next(iter(inputs.values())))
    outs: dict[str, list] = {}
    for i in range(0, n, int(batch)):
        x = {k: np.asarray(v[i:i + batch], dtype=np.float32) for k, v in inputs.items()}
        out = model(x, training=False)
        if not isinstance(out, dict):
            out = dict(zip(model.output_names, out if isinstance(out, (list, tuple)) else [out]))
        for h, v in out.items():
            outs.setdefault(h, []).append(np.asarray(v.numpy() if hasattr(v, "numpy") else v, dtype=np.float32))
    return {h: np.concatenate(v) for h, v in outs.items()}


# ---------------------------------------------------------------- driver
def _inputs_for(spec: dict, mel: np.ndarray, hand_scaled: np.ndarray, clin: Optional[np.ndarray],
                rows: np.ndarray) -> dict:
    x = {}
    if "A" in spec["branches"]:
        x["mel"] = mel[rows][..., None]
    if "B" in spec["branches"]:
        x["hand"] = hand_scaled[rows]
    if "C" in spec["branches"]:
        x["clin"] = clin[rows]
    return x


def _targets_for(spec: dict, y_d: np.ndarray, y_r: Optional[np.ndarray], rows: np.ndarray) -> dict:
    t = {}
    if "disease" in spec["heads"]:
        t["disease"] = y_d[rows]
    if "risk" in spec["heads"]:
        t["risk"] = y_r[rows]
    return t


def run_fold(cfg: Any, spec: dict, pooled: dict, folds: np.ndarray, k: int, clin: Optional[np.ndarray],
             risk: Optional[np.ndarray], epochs: int) -> list[dict]:
    from resprisk.features.handcrafted import fit_scaler, scale
    from resprisk.models import registry
    from resprisk.seed import seed_everything

    seed_everything(cfg)
    index = pooled["index"]
    y_d = index["label_index"].to_numpy(dtype=np.int32)
    groups = index["patient_id"].fillna("").astype(str).to_numpy()
    test_rows = np.flatnonzero(folds == k)
    rest = np.flatnonzero(folds != k)
    tr_local, va_local = inner_split(y_d[rest], groups[rest], float(cfg.split.inner_val), int(cfg.seed) + k)
    train_rows, val_rows = rest[tr_local], rest[va_local]
    scaler = fit_scaler(pooled["hand"][train_rows])
    hand_scaled = scale(pooled["hand"], scaler)
    xs = {name: _inputs_for(spec, pooled["mel"], hand_scaled, clin, rows)
          for name, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows))}
    ts = {name: _targets_for(spec, y_d, risk, rows)
          for name, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows))}
    cfg_e = cfg
    model = registry.build(cfg_e)
    log.info("cv %s fold %d: train %d / val %d / test %d rows (%d / %d / %d patients), epochs %d", spec["id"], k,
             len(train_rows), len(val_rows), len(test_rows), len(np.unique(groups[train_rows])),
             len(np.unique(groups[val_rows])), len(np.unique(groups[test_rows])), epochs)
    fit = fit_arrays(cfg, model, xs["train"], ts["train"], xs["val"], ts["val"], spec["heads"], epochs,
                     spec["lambda_risk"])
    probs = predict_arrays(model, xs["test"])
    rows_out = []
    for h in spec["heads"]:
        m = metrics_mod.head_metrics(h, ts["test"][h], probs[h])
        rows_out.append({"exp": spec["id"], "fold": k, "head": h, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                         "macro_auc": m["macro_auc"], "qwk": m.get("qwk", np.nan),
                         "high_recall": m.get("high_recall", np.nan), "n_train": len(train_rows),
                         "n_val": len(val_rows), "n_test": len(test_rows), "epochs_run": fit["epochs_run"],
                         "best_epoch": fit["best_epoch"], "seconds": fit["seconds"]})
    return rows_out


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Append ``fold = mean`` / ``sd`` rows per (exp, head) over the numeric fold rows."""
    df = df[df["fold"].astype(str).isin(["mean", "sd"]) == False].copy()  # noqa: E712
    out = [df]
    for (exp, head), g in df.groupby(["exp", "head"], sort=False):
        vals = g[METRIC_COLUMNS].astype(float)
        mean = {"exp": exp, "fold": "mean", "head": head, **vals.mean().to_dict(), "n_train": np.nan, "n_val": np.nan,
                "n_test": np.nan, "epochs_run": g["epochs_run"].astype(float).mean(), "best_epoch": np.nan,
                "seconds": g["seconds"].astype(float).sum()}
        sd = {"exp": exp, "fold": "sd", "head": head, **vals.std(ddof=1).fillna(0.0).to_dict()}
        out.append(pd.DataFrame([mean, sd], columns=COLUMNS))
    return pd.concat(out, ignore_index=True)[COLUMNS]


def run(cfg: Any, exp: str, write: bool = True, folds_to_run: Optional[list[int]] = None) -> pd.DataFrame:
    from resprisk.eval.run import results_dir
    from resprisk.models import registry
    from resprisk.train import run as train_run

    cfg_e = train_run.with_exp(cfg, exp)
    spec = registry.exp_spec(cfg_e)
    if spec["kind"] != "neural":
        raise ValueError(f"cv supports the neural experiments (B3, F), got {exp}")
    pooled = pooled_arrays(cfg_e)
    folds = fold_assignments(cfg_e, pooled["index"])
    clin = risk = None
    if "C" in spec["branches"] or "risk" in spec["heads"]:
        from resprisk.clinical.table import align_clinical

        clin, risk = align_clinical(cfg_e, pooled["index"])
    all_folds = sorted(int(f) for f in np.unique(folds))
    if folds_to_run is None:
        folds_to_run = all_folds[: int(cfg.quick.cv_folds)] if getattr(cfg, "quick_mode", False) else all_folds
    epochs = planned_cv_epochs(cfg)
    rows = []
    for k in folds_to_run:
        rows.extend(run_fold(cfg_e, spec, pooled, folds, int(k), clin, risk, epochs))
    df = summarise(pd.DataFrame(rows, columns=COLUMNS))
    if write:
        path = results_dir(cfg) / "table_cv.csv"
        if path.is_file():
            old = pd.read_csv(path)
            old = old[old["exp"].astype(str) != exp]
            df = pd.concat([old, df], ignore_index=True)[COLUMNS]
        df.round(4).to_csv(path, index=False, lineterminator="\n")
    for _, r in df[(df["exp"] == exp) & (df["fold"].astype(str).isin(["mean", "sd"]))].iterrows():
        log.info("cv %s %s %s: acc %.4f macro-F1 %.4f AUC %.4f", exp, r["head"], r["fold"], r["accuracy"],
                 r["macro_f1"], r["macro_auc"])
    return df


__all__ = ["run", "run_fold", "pooled_arrays", "fold_assignments", "grouped_folds", "inner_split", "fit_arrays",
           "predict_arrays", "arrays_dataset", "summarise", "planned_cv_epochs", "COLUMNS"]
