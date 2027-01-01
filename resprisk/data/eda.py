"""Sub-command ``eda``: exploratory figures and ``eda_summary.md`` (spec AC-1.6). Owner: WP2.

    python -m resprisk eda [--quick]

Writes to ``cfg.paths.eda`` (``results/eda/``, ``results_quick/eda/`` under ``--quick``), matplotlib
only (Agg backend):

* ``fig_class_counts.png``      clips per class (after QC; split-stacked when the split file exists)
* ``fig_duration_hist.png``     clip durations (s) per class
* ``fig_sample_rate_hist.png``  native sample rates
* ``fig_example_<label>.png``   one waveform + Mel-spectrogram per class (Mel computed here with
  librosa from ``cfg.mel``; the training features live in WP3)
* ``fig_rms_per_class.png``     RMS after peak normalisation, per class (box plot)
* ``eda_summary.md``            the numbers behind the figures (+ ICBHI recording durations)

Uses the same clip selection as ``build-split`` (``--quick`` cap, QC-removed files excluded) and
refreshes the data card. Figures from a ``--quick`` / fixture run are placeholders, never results.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from resprisk.data.labels import DISEASE, DISEASE_DISPLAY

log = logging.getLogger(__name__)

FIGURES = ["fig_class_counts.png", "fig_duration_hist.png", "fig_sample_rate_hist.png", "fig_rms_per_class.png"]
COLORS = {"asthma": "#3b5b7a", "bronchial": "#b07c3b", "copd": "#6b8f5e", "healthy": "#8a8a8a", "pneumonia": "#a3503f"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def mel_db(y: np.ndarray, cfg) -> np.ndarray:
    import librosa
    S = librosa.feature.melspectrogram(y=y, sr=cfg.audio.sample_rate, n_fft=cfg.mel.n_fft,
                                       hop_length=cfg.mel.hop_length, n_mels=cfg.mel.n_mels,
                                       window=cfg.mel.window, power=2.0)
    return librosa.power_to_db(S, ref=np.max, top_db=cfg.mel.top_db)


def collect(cfg) -> pd.DataFrame:
    from resprisk.data import asthma
    from resprisk.data.asthma import load_16k_mono, load_removed, measure

    df = asthma.select(cfg)
    removed = set(load_removed(cfg)["filepath"].astype(str))
    df = df[~df["filepath"].isin(removed)].reset_index(drop=True)
    rows = []
    for fp, label in zip(df["filepath"], df["label"]):
        path = cfg.resolve(fp)
        try:
            info = sf.info(str(path))
            y, _ = load_16k_mono(path, cfg.audio.sample_rate)
        except Exception as exc:
            log.warning("skipping unreadable %s: %s", fp, exc)
            continue
        _, rms = measure(y, cfg.qc.clip_threshold)
        rows.append({"filepath": fp, "label": label, "sample_rate": int(info.samplerate),
                     "channels": int(info.channels), "duration_s": float(info.duration), "rms": rms})
    out = pd.DataFrame(rows, columns=["filepath", "label", "sample_rate", "channels", "duration_s", "rms"])
    split_path = cfg.resolve(cfg.paths.split_file)
    if split_path.is_file():
        sp = pd.read_csv(split_path, dtype=str)[["filepath", "split"]]
        out = out.merge(sp, on="filepath", how="left")
    else:
        out["split"] = np.nan
    return out


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    _plt().close(fig)


def run(cfg) -> dict:
    from resprisk.data.asthma import NoData
    plt = _plt()
    df = collect(cfg)
    if df.empty:
        raise NoData(f"no Asthma clips found under {cfg.paths.asthma_raw} "
                     "(run `python -m resprisk download --asthma`)")
    out = cfg.resolve(cfg.paths.eda)
    out.mkdir(parents=True, exist_ok=True)
    labels = [c for c in DISEASE if (df["label"] == c).any()]
    names = [DISEASE_DISPLAY[c] for c in labels]
    written = []

    # class counts
    fig, ax = plt.subplots(figsize=(6, 3.6))
    if df["split"].notna().any():
        bottom = np.zeros(len(labels))
        for s, shade in (("train", "#3b5b7a"), ("val", "#8aa2b8"), ("test", "#c9d3dc")):
            vals = np.array([((df["label"] == c) & (df["split"] == s)).sum() for c in labels])
            ax.bar(names, vals, bottom=bottom, color=shade, label=s, edgecolor="white", linewidth=0.5)
            bottom += vals
        ax.legend(frameon=False)
    else:
        ax.bar(names, [int((df["label"] == c).sum()) for c in labels], color=[COLORS[c] for c in labels])
    ax.set_ylabel("clips")
    ax.set_title("Clips per class (after QC)")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out / "fig_class_counts.png")
    written.append("fig_class_counts.png")

    # durations
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bins = np.linspace(0, max(1.0, float(df["duration_s"].max())) * 1.05, 30)
    for c in labels:
        ax.hist(df.loc[df["label"] == c, "duration_s"], bins=bins, alpha=0.6, label=DISEASE_DISPLAY[c], color=COLORS[c])
    ax.axvline(cfg.audio.clip_seconds, color="#1d1c1a", lw=1, ls="--")
    ax.set_xlabel("duration (s)")
    ax.set_ylabel("clips")
    ax.set_title(f"Clip duration (dashed: {cfg.audio.clip_seconds:g} s model input)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out / "fig_duration_hist.png")
    written.append("fig_duration_hist.png")

    # sample rates
    fig, ax = plt.subplots(figsize=(6, 3.6))
    rates = sorted(df["sample_rate"].unique())
    width = 0.8 / max(1, len(labels))
    x = np.arange(len(rates))
    for i, c in enumerate(labels):
        vals = [int(((df["label"] == c) & (df["sample_rate"] == r)).sum()) for r in rates]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width=width, label=DISEASE_DISPLAY[c], color=COLORS[c])
    ax.set_xticks(x, [f"{r / 1000:g} kHz" for r in rates])
    ax.set_ylabel("clips")
    ax.set_title("Native sample rate")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out / "fig_sample_rate_hist.png")
    written.append("fig_sample_rate_hist.png")

    # RMS
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.boxplot([df.loc[df["label"] == c, "rms"].to_numpy() for c in labels], tick_labels=names)
    ax.axhline(cfg.qc.rms_floor, color="#a3503f", lw=1, ls="--")
    ax.set_ylabel("RMS after peak normalisation")
    ax.set_title(f"RMS per class (dashed: QC floor {cfg.qc.rms_floor:g})")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out / "fig_rms_per_class.png")
    written.append("fig_rms_per_class.png")

    # examples
    from resprisk.data.asthma import load_16k_mono
    examples = {}
    sr = cfg.audio.sample_rate
    for c in labels:
        fp = sorted(df.loc[df["label"] == c, "filepath"])[0]
        y, _ = load_16k_mono(cfg.resolve(fp), sr)
        M = mel_db(y, cfg)
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 4.6))
        t = np.arange(len(y)) / sr
        a1.plot(t, y, lw=0.5, color=COLORS[c])
        a1.set_xlim(0, t[-1] if len(t) else 1)
        a1.set_ylabel("amplitude")
        a1.set_title(f"{DISEASE_DISPLAY[c]}: {Path(fp).name}")
        a1.spines[["top", "right"]].set_visible(False)
        im = a2.imshow(M, origin="lower", aspect="auto", cmap="magma",
                       extent=[0, len(y) / sr, 0, cfg.mel.n_mels])
        a2.set_xlabel("time (s)")
        a2.set_ylabel("Mel band")
        fig.colorbar(im, ax=a2, label="dB", pad=0.01)
        name = f"fig_example_{c}.png"
        _save(fig, out / name)
        written.append(name)
        examples[c] = fp

    # ICBHI durations (summary only)
    icbhi_lines = []
    try:
        from resprisk.data import icbhi
        ic = icbhi.scan(cfg)
        if not ic.empty:
            d = ic["duration_s"]
            icbhi_lines = [f"- ICBHI 2017 (mapped classes): {len(ic)} recordings, {ic['patient_id'].nunique()} patients; "
                           f"duration min {d.min():.1f} s, median {d.median():.1f} s, max {d.max():.1f} s; "
                           f"per class {ic['label'].value_counts().reindex(DISEASE, fill_value=0).to_dict()}."]
    except Exception as exc:
        log.warning("ICBHI summary skipped: %s", exc)

    # summary markdown
    L = ["# EDA summary", ""]
    if getattr(cfg, "quick_mode", False):
        L += ["> Quick mode / fixture run: placeholder numbers, never quoted as results.", ""]
    L += [f"Asthma Detection Dataset v2: {len(df)} clips after QC, {df['filepath'].nunique()} files.", "",
          "| Class | Clips | Duration median (s) | Duration min–max (s) | Sample rates (Hz) | Stereo clips | RMS median |",
          "|---|---|---|---|---|---|---|"]
    for c in labels:
        s = df[df["label"] == c]
        rates_c = ", ".join(f"{int(r)}: {int(n)}" for r, n in s["sample_rate"].value_counts().sort_index().items())
        L.append(f"| {DISEASE_DISPLAY[c]} | {len(s)} | {s['duration_s'].median():.2f} | {s['duration_s'].min():.2f}–"
                 f"{s['duration_s'].max():.2f} | {rates_c} | {int((s['channels'] > 1).sum())} | {s['rms'].median():.3f} |")
    n_short = int((df["duration_s"] < cfg.audio.clip_seconds).sum())
    n_long = int((df["duration_s"] > cfg.audio.clip_seconds).sum())
    L += ["", f"- Clips shorter than {cfg.audio.clip_seconds:g} s (zero-padded): {n_short}; longer (centre-cropped): {n_long}.",
          f"- Native rates other than {sr} Hz (resampled): {int((df['sample_rate'] != sr).sum())}; "
          f"multi-channel (mono-mixed): {int((df['channels'] > 1).sum())}."]
    L += icbhi_lines
    L += ["", "Figures:", ""] + [f"- `{w}`" for w in written]
    L += ["", "Example clips: " + ", ".join(f"{DISEASE_DISPLAY[c]} `{Path(p).name}`" for c, p in examples.items()), ""]
    (out / "eda_summary.md").write_text("\n".join(L), encoding="utf-8")
    written.append("eda_summary.md")
    log.info("EDA: wrote %d files to %s", len(written), cfg.relative(out))
    return {"dir": out, "files": written, "n_clips": int(len(df))}


def register(subparsers):
    subparsers.add_parser("eda", help="exploratory figures and eda_summary.md")


def main(cfg, **kwargs):
    from resprisk.data.asthma import NoData
    from resprisk.data.card import setup_logging, try_write_card
    setup_logging()
    try:
        run(cfg)
    except NoData as exc:
        log.error("%s", exc)
        return 2
    try_write_card(cfg)
    return 0
