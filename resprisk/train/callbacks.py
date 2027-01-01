"""Keras callbacks for ``train`` (spec AC-4.7, contract 2.4). Owner: WP5.

* ``EpochSetter(datasets)`` - calls ``ds.set_epoch(epoch)`` on every dataset in ``on_epoch_begin`` (before the
  epoch's iterator exists), which drives the per-epoch augmentation choice of WP3's pipeline.
* ``MacroF1Monitor(val_dataset, heads)`` - per-head validation macro-F1 (``sklearn.metrics.f1_score``,
  ``average="macro"``) at epoch end, written to ``logs["val_macro_f1_<head>"]`` and
  ``logs["val_monitor"]`` (= disease macro-F1 single-task, mean of both heads multi-task, spec F13); also
  ``logs["lr"]``. It must be **first** in the callback list so EarlyStopping / ReduceLROnPlateau /
  ModelCheckpoint (all on ``val_monitor``, mode ``max``) see the values in the same epoch (Keras 3 passes one
  ``logs`` dict through the list in order).
* ``standard_callbacks(cfg, val_dataset, heads, datasets, checkpoint_path)`` - the full ordered list.
"""
from __future__ import annotations

import logging
from typing import Any, Iterable, Optional, Sequence

import numpy as np
from tensorflow import keras

from resprisk.train.common import N_CLASSES, monitor_value

log = logging.getLogger(__name__)

MONITOR = "val_monitor"


class EpochSetter(keras.callbacks.Callback):
    """``ds.set_epoch(epoch)`` for every dataset at ``on_epoch_begin``."""

    def __init__(self, datasets: Sequence[Any]):
        super().__init__()
        self.datasets = [d for d in datasets if d is not None]

    def on_epoch_begin(self, epoch, logs=None):
        for ds in self.datasets:
            setter = getattr(ds, "set_epoch", None)
            if setter is not None:
                setter(int(epoch))


class MacroF1Monitor(keras.callbacks.Callback):
    """Validation macro-F1 per head at epoch end -> ``logs``. ``val_dataset`` yields ``(inputs, targets[, sw])``
    with int or one-hot targets keyed by head name."""

    def __init__(self, val_dataset: Any, heads: Iterable[str], model: Optional[keras.Model] = None):
        super().__init__()
        self.val_dataset = val_dataset
        self.heads = list(heads)
        self.history: list[dict] = []
        if model is not None:
            self.set_model(model)

    @staticmethod
    def _to_int(y) -> np.ndarray:
        y = np.asarray(y)
        return y.argmax(axis=-1) if y.ndim == 2 else y.astype(np.int64).reshape(-1)

    def collect(self, model: Optional[keras.Model] = None) -> tuple[dict, dict]:
        """``({head: y_true}, {head: y_prob})`` over the whole validation dataset (eval mode)."""
        model = model or self.model
        ys = {h: [] for h in self.heads}
        ps = {h: [] for h in self.heads}
        for batch in self.val_dataset:
            x, y = batch[0], batch[1]
            out = model(x, training=False)
            if not isinstance(out, dict):
                out = dict(zip(self.heads, out if isinstance(out, (list, tuple)) else [out]))
            for h in self.heads:
                ys[h].append(self._to_int(y[h]))
                ps[h].append(np.asarray(out[h]))
        return ({h: np.concatenate(v) if v else np.zeros(0, np.int64) for h, v in ys.items()},
                {h: np.concatenate(v) if v else np.zeros((0, N_CLASSES[h]), np.float32) for h, v in ps.items()})

    def compute(self, model: Optional[keras.Model] = None) -> dict[str, float]:
        from sklearn.metrics import f1_score

        ys, ps = self.collect(model)
        logs = {}
        for h in self.heads:
            y_true, y_pred = ys[h], ps[h].argmax(axis=-1)
            logs[f"val_macro_f1_{h}"] = float(f1_score(y_true, y_pred, average="macro",
                                                       labels=list(range(N_CLASSES[h])), zero_division=0))
        logs[MONITOR] = monitor_value(logs, self.heads)
        return logs

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        values = self.compute()
        logs.update(values)
        try:
            lr = self.model.optimizer.learning_rate
            logs["lr"] = float(keras.ops.convert_to_numpy(lr))
        except Exception:  # pragma: no cover - optimizer-less model
            pass
        self.history.append({"epoch": int(epoch), **values})
        log.info("epoch %d: %s", epoch + 1, ", ".join(f"{k}={v:.4f}" for k, v in values.items()))


def standard_callbacks(cfg: Any, val_dataset: Any, heads: Iterable[str], datasets: Sequence[Any] = (),
                       checkpoint_path: Optional[str] = None) -> list[keras.callbacks.Callback]:
    """Ordered list: EpochSetter, MacroF1Monitor, EarlyStopping, ReduceLROnPlateau[, ModelCheckpoint]."""
    heads = list(heads)
    cbs: list[keras.callbacks.Callback] = [
        EpochSetter(datasets),
        MacroF1Monitor(val_dataset, heads),
        keras.callbacks.EarlyStopping(monitor=MONITOR, mode="max", patience=int(cfg.train.early_stopping_patience),
                                      restore_best_weights=True, verbose=0),
        keras.callbacks.ReduceLROnPlateau(monitor=MONITOR, mode="max", factor=float(cfg.train.reduce_lr.factor),
                                          patience=int(cfg.train.reduce_lr.patience), verbose=0),
    ]
    if checkpoint_path:
        cbs.append(keras.callbacks.ModelCheckpoint(str(checkpoint_path), monitor=MONITOR, mode="max",
                                                   save_best_only=True, verbose=0))
    return cbs
