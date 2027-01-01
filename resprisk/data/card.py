"""Data card ``<results>/data_card.md`` (spec AC-1.7) and the ``data_summary.json`` helpers. Owner: WP2.

    python -m resprisk.data.card [--quick]        # (re)write the card from data_summary.json

``write_card(cfg, summary=None) -> Path`` renders both datasets (source URL, version, download date
and licence text as recorded by the person who downloaded: ``DOWNLOAD_INFO.json`` written by
``scripts/download_*.py`` next to the data, and any ``LICENSE*`` file found there), counts per class
and split, QC removals, the patient-id finding, the ICBHI mapping table with ``approximate`` flags,
how the clinical data was made (FR-3), limitations, and the Plan's week-1 checklist (URL, version,
download date per dataset) as a done / not done table. ``qc``, ``build-split`` and ``eda`` refresh it.

``summary_path(cfg)``, ``load_summary(cfg)`` and ``merge_summary(cfg, updates)`` manage
``<results>/data_summary.json``: updates are merged key by key (nested dicts merged), other keys —
e.g. WP4's ``clinical`` block — are never dropped.
"""
from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Optional

from resprisk.data.labels import DISEASE, DISEASE_DISPLAY

log = logging.getLogger(__name__)

ASTHMA_SOURCE = {
    "name": "Asthma Detection Dataset Version 2",
    "citation": "Tawfik et al., 2022 (Kaggle)",
    "url": "https://www.kaggle.com/datasets (search: Asthma Detection Dataset Version 2)",
}
ICBHI_SOURCE = {
    "name": "ICBHI 2017 Respiratory Sound Database",
    "citation": "Rocha et al., 2019",
    "url": "https://bhichallenge.med.auth.gr/ (official) / https://www.kaggle.com/datasets/vbookshelf/respiratory-sound-database (mirror)",
}
DOWNLOAD_INFO = "DOWNLOAD_INFO.json"


def setup_logging() -> None:
    """INFO-level logging for the WP2 sub-commands (library code logs, never prints)."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    elif root.level > logging.INFO:
        root.setLevel(logging.INFO)


# ---------------------------------------------------------------- data_summary.json
def summary_path(cfg) -> Path:
    return cfg.resolve(cfg.paths.results) / "data_summary.json"


def load_summary(cfg) -> dict:
    p = summary_path(cfg)
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        log.warning("%s is not valid JSON; starting a new one", p)
        return {}


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def merge_summary(cfg, updates: dict) -> dict:
    data = _merge(load_summary(cfg), updates)
    p = summary_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")
    return data


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
    except ImportError:  # pragma: no cover
        pass
    return str(o)


# ---------------------------------------------------------------- provenance
def read_download_info(folder: Path) -> dict:
    p = Path(folder) / DOWNLOAD_INFO
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            log.warning("cannot parse %s", p)
    return {}


def read_licence(folder: Path, max_chars: int = 1500) -> Optional[str]:
    folder = Path(folder)
    if not folder.is_dir():
        return None
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.name.lower().startswith(("license", "licence")):
            text = p.read_text(encoding="utf-8", errors="replace").strip()
            return text[:max_chars] + (" [...]" if len(text) > max_chars else "")
    return None


def _cell(v) -> str:
    return "—" if v in (None, "", {}) else str(v)


def _done(v) -> str:
    return "done" if v not in (None, "", "not recorded") else "not done"


# ---------------------------------------------------------------- card
def render(cfg, summary: dict) -> str:
    asthma_dir = cfg.resolve(cfg.paths.asthma_raw)
    icbhi_dir = cfg.resolve(cfg.paths.icbhi)
    prov = {"asthma": read_download_info(asthma_dir), "icbhi": read_download_info(icbhi_dir)}
    lic = {"asthma": read_licence(asthma_dir), "icbhi": read_licence(icbhi_dir)}
    src = {"asthma": ASTHMA_SOURCE, "icbhi": ICBHI_SOURCE}
    quick = summary.get("quick_mode", getattr(cfg, "quick_mode", False))
    L: list[str] = []
    a = L.append

    a("# Data card")
    a("")
    a(f"Generated {date.today().isoformat()} by `resprisk.data.card` from `data_summary.json` (seed {summary.get('seed', cfg.seed)}).")
    if quick:
        a("")
        a("> **Quick mode / fixture run.** Counts below come from a `--quick` run (capped clips per class, "
          "possibly the synthetic fixture set). They are placeholders and are never quoted as results.")
    a("")

    # week-1 checklist
    a("## Week-1 checklist (Plan §9)")
    a("")
    a("| Dataset | Source URL recorded | Version recorded | Download date recorded | Licence text recorded |")
    a("|---|---|---|---|---|")
    for key, title in (("asthma", "Asthma Detection Dataset v2"), ("icbhi", "ICBHI 2017")):
        p = prov[key]
        a(f"| {title} | {_done(p.get('url'))} | {_done(p.get('version'))} | {_done(p.get('downloaded_on'))} "
          f"| {_done(p.get('licence') or lic[key])} |")
    a("")
    a("Filled from `DOWNLOAD_INFO.json` next to each dataset (written by `scripts/download_*.py`; edit it to add "
      "the version / licence as found). **Students / Laptop** complete the missing cells.")
    a("")

    # datasets
    a("## Datasets")
    a("")
    for key in ("asthma", "icbhi"):
        s, p = src[key], prov[key]
        a(f"### {s['name']}")
        a("")
        a(f"- Citation: {s['citation']}")
        a(f"- Source URL: {p.get('url') or s['url']}")
        a(f"- Version: {_cell(p.get('version')) if p.get('version') else 'not recorded'}")
        a(f"- Download date: {p.get('downloaded_on') or 'not recorded'} (recorded by the person who downloaded)")
        a(f"- Download method: {p.get('method') or 'not recorded'}")
        text = p.get("licence") or lic[key]
        if text:
            a("- Licence text as found:")
            a("")
            for line in str(text).splitlines():
                a(f"  > {line}")
        else:
            a("- Licence text as found: not recorded")
        a(f"- Local folder: `{cfg.relative(cfg.resolve(cfg.paths.asthma_raw if key == 'asthma' else cfg.paths.icbhi))}`")
        a("")

    # counts
    a("## Asthma dataset: counts per class and split")
    a("")
    counts_raw = summary.get("counts_per_class", {})
    plan = summary.get("counts_plan", {})
    cps = summary.get("counts_per_class_split", {})
    a("| Class | Files found | Plan | Train | Val | Test | Total after QC |")
    a("|---|---|---|---|---|---|---|")
    tot = {"train": 0, "val": 0, "test": 0}
    for c in DISEASE:
        sp = cps.get(c, {})
        for s in tot:
            tot[s] += int(sp.get(s, 0))
        a(f"| {DISEASE_DISPLAY[c]} | {_cell(counts_raw.get(c))} | {_cell(plan.get(c))} | {_cell(sp.get('train'))} "
          f"| {_cell(sp.get('val'))} | {_cell(sp.get('test'))} | {sum(int(v) for v in sp.values()) if sp else '—'} |")
    a(f"| **Total** | {sum(counts_raw.values()) if counts_raw else '—'} | {sum(plan.values()) if plan else '—'} "
      f"| {tot['train'] if cps else '—'} | {tot['val'] if cps else '—'} | {tot['test'] if cps else '—'} "
      f"| {summary.get('total', '—')} |")
    a("")
    a("Plan counts are 288 / 104 / 401 / 133 / 255 (these sum to 1,181; the Plan's stated total is 1,211); "
      "differences are logged by `qc`, not asserted (F1). "
      "Split: 70/15/15, stratified by class and grouped by patient id (seed 42); every class in every split.")
    af = summary.get("audio_files", {})
    if af:
        a("")
        a(f"Sample rates (Hz: files): {af.get('sample_rates', {})}; channels: {af.get('channels', {})}; "
          f"duration (s): {af.get('duration_s', {})}.")
    a("")

    # QC
    a("## Quality control")
    a("")
    th = summary.get("qc_thresholds", {"clip_threshold": cfg.qc.clip_threshold, "clip_fraction": cfg.qc.clip_fraction,
                                       "rms_floor": cfg.qc.rms_floor})
    a(f"Removed files: **{summary.get('qc_removed', 'not run')}** ({summary.get('qc_removed_reasons', {})}). "
      f"Clipped = more than {th['clip_fraction']:.0%} of samples with |x| ≥ {th['clip_threshold']} on the 16 kHz mono "
      f"waveform before normalisation; silent = RMS < {th['rms_floor']} after peak normalisation. "
      f"List: `{cfg.relative(cfg.resolve(cfg.paths.qc_removed))}`. Removed files are excluded from the split.")
    a("")

    # patient ids
    a("## Patient-id finding (AC-1.2)")
    a("")
    pid = summary.get("patient_id")
    if not pid:
        a("Not run yet (`python -m resprisk qc`).")
    elif pid.get("available"):
        a(f"Patient ids **available**: regex `{pid.get('regex')}` matched {pid.get('n_matched')} of {pid.get('n_files')} "
          f"files (coverage {100 * pid.get('coverage', 0):.1f}%), {pid.get('n_ids')} ids; clips per id "
          f"(clips: ids) {pid.get('clips_per_id_histogram')}. The Asthma split is grouped by these ids "
          "(unmatched files are their own group); ICBHI is patient-level.")
    else:
        a(f"Patient ids **not available** (best coverage {100 * pid.get('coverage', 0):.1f}% ≤ "
          f"{100 * cfg.split.min_id_coverage:.0f}%). Each clip is its own group, so **the Asthma split is clip-level** "
          "and clips of one person may fall in different splits; ICBHI 2017 is patient-level and is the "
          "leakage-free external result.")
    a("")

    # ICBHI mapping
    a("## ICBHI 2017 diagnosis mapping (AC-1.3)")
    a("")
    ic = summary.get("icbhi", {}) or {}
    per_diag = ic.get("counts_per_diagnosis", {})
    a("| ICBHI diagnosis | Our label | Approximate | Recordings |")
    a("|---|---|---|---|")
    approx = set(cfg.icbhi.approximate)
    for diag, target in cfg.icbhi.class_map.items():
        a(f"| {diag} | {DISEASE_DISPLAY.get(target, target) if target else 'dropped'} | "
          f"{'yes' if diag in approx else 'no'} | {per_diag.get(diag, '—') if ic.get('available') else '—'} |")
    a("")
    if ic.get("available"):
        a(f"Kept {ic.get('n_recordings')} recordings of {ic.get('n_patients')} patients "
          f"(per class {ic.get('counts_per_mapped_class')}); dropped {ic.get('dropped', {}).get('n_recordings')} "
          f"recordings of {ic.get('dropped', {}).get('n_patients')} patients ({ic.get('dropped', {}).get('diagnoses')}). "
          f"Recordings are cut into non-overlapping {cfg.icbhi.window_seconds:g} s windows (≈ {ic.get('n_windows_planned')} "
          "windows) and predictions are averaged per recording.")
    else:
        a("ICBHI not found locally yet (`python -m resprisk download --icbhi`).")
    a("")
    a("All ICBHI rows have `split = external`: never used for training, scaling statistics or clinical-profile "
      "fitting. Bronchiectasis and Bronchiolitis → Bronchial is an approximation (different diseases sharing "
      "airway findings); URTI and LRTI have no counterpart and are dropped.")
    a("")

    # clinical
    a("## Clinical data (FR-3)")
    a("")
    a("Neither dataset ships clinical variables for the Asthma set. Age, SpO2, smoking, pack-years and six symptoms are "
      "**simulated** per patient group from class-conditional literature profiles mixed with a non-specific "
      f"background profile (share {cfg.clinical.background_share:g}); ICBHI's real age and sex replace the simulated "
      "values where present. The risk tier is computed from a points table, not observed. A leakage guard "
      "checks that the clinical table alone cannot predict the class too well. See `data/clinical.csv` and "
      "`report/risk_index.md`.")
    cl = summary.get("clinical")
    if cl:
        a("")
        a(f"Recorded by `make-clinical`: {json.dumps(cl, sort_keys=True)}")
    a("")

    # limitations
    a("## Limitations")
    a("")
    a("- Asthma Detection Dataset v2 class sizes are imbalanced (Bronchial and Healthy smallest); class weights are used.")
    a("- If patient ids are unavailable the internal test is clip-level and may be optimistic; ICBHI is the external check.")
    a("- ICBHI label mapping is approximate for Bronchiectasis / Bronchiolitis and covers only overlapping diagnoses; "
      "recording devices and sites differ from the Asthma set (domain shift).")
    a("- Clinical variables and risk tiers are simulated, not measured; risk results show the method, not clinical validity.")
    a("- Licences and download dates must be confirmed by the people who downloaded the data.")
    a("")
    return "\n".join(L)


def write_card(cfg, summary: Optional[dict] = None) -> Path:
    if summary is None:
        summary = load_summary(cfg)
    out = cfg.resolve(cfg.paths.results) / "data_card.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(cfg, summary), encoding="utf-8")
    log.info("wrote %s", cfg.relative(out))
    return out


def try_write_card(cfg) -> Optional[Path]:
    try:
        return write_card(cfg)
    except Exception as exc:  # the card never breaks a pipeline step
        log.warning("data card not written: %s", exc)
        return None


if __name__ == "__main__":  # pragma: no cover
    import argparse
    from resprisk import config

    ap = argparse.ArgumentParser(description="write results/data_card.md")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--results")
    args = ap.parse_args()
    setup_logging()
    write_card(config.load(args.config, quick=args.quick,
                           overrides={"paths.results": args.results} if args.results else None))
