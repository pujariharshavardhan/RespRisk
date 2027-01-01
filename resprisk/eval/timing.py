"""Single-clip inference timing (spec AC-5.8). Owner: WP6.

``run(cfg, exps=("B3", "F")) -> dict`` writes ``<results>/timing.json``::

    {cpu, threads, tf_version, python, runs, warmup, clip,
     features: {mean_ms, sd_ms},                       # load_clip + Mel + handcrafted + scaling
     models: {B3: {mean_ms, sd_ms, inputs}, F: {...}},  # model(x, training=False) on one clip
     total_ms: {B3: ..., F: ...}}                      # features mean + model mean

``cfg.eval.timing_runs`` timed runs after ``cfg.eval.timing_warmup`` warm-ups, on the first clip of the test
cache index (``index_test.csv``), feature extraction and model inference timed separately. A model that is
not trained is skipped with a log line. The clinical vector for F is a fixed example form encoded with the
saved scaler.
"""
from __future__ import annotations

import json
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

log = logging.getLogger(__name__)

FILE = "timing.json"
EXAMPLE_FORM = {"age": 45, "spo2": 96, "sex": "M", "smoking": "former", "pack_years": 10, "cough": 1, "wheeze": 0,
                "dyspnoea": 0, "fever": 0, "chest_pain": 0, "sputum": 0}


def cpu_name() -> str:
    name = platform.processor() or ""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    name = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return name or platform.machine() or "unknown"


def _timed(fn, runs: int, warmup: int) -> dict:
    for _ in range(max(0, warmup)):
        fn()
    times = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times)
    return {"mean_ms": float(arr.mean()), "sd_ms": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "min_ms": float(arr.min()), "max_ms": float(arr.max()), "runs": int(len(arr))}


def first_test_clip(cfg: Any) -> Path:
    from resprisk.features import cache as cache_mod

    _, _, index = cache_mod.open_cache(cfg, "test")
    if index.empty:
        raise ValueError("test cache is empty")
    return cfg.resolve(str(index["filepath"].iloc[0]))


def run(cfg: Any, exps: Iterable[str] = ("B3", "F"), clip: Optional[Path] = None, write: bool = True) -> dict:
    import tensorflow as tf

    from resprisk.clinical import encode as enc
    from resprisk.eval import predict as pred_mod
    from resprisk.features import handcrafted as hc
    from resprisk.train import run as train_run

    runs, warmup = int(cfg.eval.timing_runs), int(cfg.eval.timing_warmup)
    clip = Path(clip) if clip is not None else first_test_clip(cfg)
    hand_scaler = hc.load_scaler(hc.scaler_path(cfg))
    feats = pred_mod.clip_inputs(cfg, clip, hand_scaler)
    out: dict[str, Any] = {
        "cpu": cpu_name(), "threads": int(cfg.cpu.threads), "tf_version": tf.__version__,
        "python": platform.python_version(), "platform": platform.platform(), "runs": runs, "warmup": warmup,
        "clip": cfg.relative(clip), "features": _timed(lambda: pred_mod.clip_inputs(cfg, clip, hand_scaler), runs, warmup),
        "models": {}, "total_ms": {},
    }
    clin_path = enc.scaler_path(cfg)
    clin = (pred_mod.encode_form(cfg, EXAMPLE_FORM, enc.load_scaler(clin_path)) if clin_path.is_file()
            else np.zeros(13, np.float32))
    inputs_all = {"mel": tf.constant(feats["mel"][None, :, :, None].astype(np.float32)),
                  "hand": tf.constant(feats["hand"][None, :].astype(np.float32)),
                  "clin": tf.constant(clin[None, :].astype(np.float32))}
    for exp in exps:
        if not train_run.model_path(cfg, exp).is_file():
            log.info("timing: %s not trained, skipped", exp)
            continue
        model = train_run.load_model(cfg, exp)
        names = list(model.input) if isinstance(model.input, dict) else ["mel", "hand"]
        x = {k: inputs_all[k] for k in names}
        out["models"][exp] = {**_timed(lambda: model(x, training=False), runs, warmup), "inputs": names}
        out["total_ms"][exp] = out["features"]["mean_ms"] + out["models"][exp]["mean_ms"]
        log.info("timing %s: features %.1f ms, model %.1f ms", exp, out["features"]["mean_ms"],
                 out["models"][exp]["mean_ms"])
    if write:
        path = cfg.resolve(cfg.paths.results) / FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":  # pragma: no cover
    from resprisk import config

    print(json.dumps(run(config.load(quick="--quick" in sys.argv)), indent=1))
