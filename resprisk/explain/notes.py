"""Figure captions for the report (spec AC-6.6): ``results/figure_notes.md``. Owner: WP7.

::

    from resprisk.explain import notes
    notes.write_notes(cfg, {"gradcam": ..., "attention": ..., "gates": ..., "shap": ..., "sanity": ...}, out_path)

Two to three sentences per figure, templated with the real numbers returned by the explain steps (a step
that was skipped or failed gets a placeholder note). The SHAP section compares our top features with the
Paper's finding (mean MFCC 1-5, spectral centroid and ZCR most influential). In quick mode the file is
headed with a warning that the numbers come from the synthetic fixtures and must not be quoted.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Optional

from resprisk.explain import common

log = logging.getLogger(__name__)

# Paper: mean MFCC 1-5 (1-based; our names are 0-based mfcc_mean_00..04), spectral centroid and ZCR.
PAPER_FEATURES = {f"mfcc_mean_{i:02d}" for i in range(5)} | {"centroid_mean", "centroid_sd", "zcr_mean", "zcr_sd"}
PAPER_FINDING = "mean MFCC 1-5 (our mfcc_mean_00-04), spectral centroid and ZCR"


def _paper_like(name: str) -> bool:
    return str(name).lower() in PAPER_FEATURES


def _fmt_top(top: list[tuple[str, float]], k: int = 5) -> str:
    return ", ".join(f"{name} ({value:.3f})" for name, value in top[:k])


def gradcam_note(cfg: Any, res: Optional[Mapping[str, Any]]) -> str:
    if not res:
        return "Grad-CAM grid: not produced in this run."
    n = len(res.get("clips", []))
    per_class = int(cfg.explain.clips_per_class)
    inside, outside = res.get("band_mass_inside", float("nan")), res.get("band_mass_outside", float("nan"))
    ratio = inside / outside if outside and outside == outside and outside > 0 else float("nan")
    return (f"**fig_gradcam_grid.png.** Grad-CAM on the `{cfg.explain.gradcam_layer}` feature map of F's acoustic branch for "
            f"{n} test clips ({per_class} per class; {res.get('n_correct', 0)} of them correctly classified, the rest are the "
            f"first clips of their class), shown as the Mel-spectrogram and the overlay side by side with the 400-2000 Hz band "
            f"(Paper section 3.9.1) marked by dashed lines. The mean normalised activation inside the band is {inside:.3f} against "
            f"{outside:.3f} outside (ratio {ratio:.2f}), so the model {'concentrates' if ratio > 1 else 'does not concentrate'} on the "
            f"wheeze/crackle band the Paper reports; the overlay is the same function the app shows per upload.")


def attention_note(cfg: Any, res: Optional[Mapping[str, Any]]) -> str:
    if not res:
        return "Attention plot: not produced in this run."
    return (f"**fig_attention.png.** Temporal attention weights ({res.get('n_steps', 15)} steps over "
            f"{common.clip_seconds(cfg):.0f} s, summing to 1) of the BiLSTM-attention block for the same clips, drawn under each "
            f"spectrogram. The weight peaks on average at {res.get('mean_peak_s', float('nan')):.2f} s with a mean maximum weight of "
            f"{res.get('max_weight_mean', float('nan')):.2f} (normalised entropy {res.get('mean_norm_entropy', float('nan')):.2f}; 1 would be "
            f"uniform), i.e. the model {'focuses on a few time steps' if res.get('mean_norm_entropy', 1.0) < 0.9 else 'spreads its attention almost uniformly over the clip'}.")


def gates_note(res: Optional[Mapping[str, Any]]) -> str:
    if not res:
        return "Gate-weight table and figure: not produced in this run."
    o = res.get("overall", {})
    table = res.get("table")
    detail = ""
    if table is not None and len(table):
        disease = table[table["kind"] == "true_disease"]
        if len(disease):
            hi = disease.loc[disease["audio"].idxmax()]
            lo = disease.loc[disease["audio"].idxmin()]
            detail = (f" The audio share is highest for {hi['group']} ({hi['audio']:.2f}) and lowest for {lo['group']} "
                      f"({lo['audio']:.2f}).")
        risk = table[table["kind"] == "pred_risk"]
        if len(risk):
            hi = risk.loc[risk["clin"].idxmax()]
            detail += f" By predicted risk tier the clinical share peaks for {hi['group']} ({hi['clin']:.2f})."
    return (f"**table_gates.csv / fig_gates.png.** Mean softmax gate share of the three branches of F over the test split, per true "
            f"disease class and per predicted risk tier (stacked bars). Overall the fusion gives {o.get('audio', float('nan')):.2f} "
            f"to audio, {o.get('hand', float('nan')):.2f} to the handcrafted features and {o.get('clin', float('nan')):.2f} to the "
            f"clinical profile.{detail}")


def shap_note(cfg: Any, res: Optional[Mapping[str, Any]]) -> str:
    if not res:
        return "SHAP figures: not produced in this run (`--skip-shap` or missing prerequisites)."
    top = res.get("top", {})
    td, tr = top.get("disease", []), top.get("risk", [])
    paper_hits = [n for n, _ in td[:8] if _paper_like(n)]
    hand_in_top = sum(1 for n, _ in td[:8] if n in set(common.tabular_names()[:70]))
    clin_in_risk = sum(1 for n, _ in tr[:8] if n in set(common.tabular_names()[70:]))
    lines = [
        (f"**fig_shap_global_disease.png.** KernelExplainer SHAP values of the 83 tabular inputs of F (70 handcrafted || 13 clinical) "
         f"for the probability of the predicted disease class, with each sample's own Mel-spectrogram held fixed (F14); "
         f"{res.get('n', 0)} test samples, nsamples = {res.get('nsamples', 0)}, {int(cfg.explain.shap_background_k)}-means background "
         f"from the train rows ({res.get('seconds', 0.0):.0f} s). Beeswarm on the left, mean |SHAP| bar on the right; "
         f"the top features are {_fmt_top(td)}. The Paper reports {PAPER_FINDING} as most influential: "
         f"{len(paper_hits)} of our top 8 ({', '.join(paper_hits) if paper_hits else 'none'}) fall in that set and "
         f"{hand_in_top} of 8 are handcrafted audio features, "
         f"{'which agrees with' if len(paper_hits) >= 3 else 'which only partly matches'} the Paper's ranking."),
        (f"**fig_shap_global_risk.png.** The same explainer for the probability of the High risk tier. Top features: {_fmt_top(tr)}; "
         f"{clin_in_risk} of the top 8 are clinical fields, consistent with the risk tier being defined from the clinical profile "
         f"(and with the simulated nature of those fields - section 3 of the report)."),
        (f"**fig_shap_waterfall_<i>.png.** Per-patient waterfalls ({len(res.get('waterfalls', []))} test patients: "
         f"{', '.join(f'{w['tier']}-risk row {w['row']}' for w in res.get('waterfalls', []))}) for P(High): each bar moves the "
         f"prediction from the background expectation to the patient's probability, so the clinician sees which form fields and "
         f"audio features pushed the tier up or down. The app draws the same plot per request with nsamples = {int(cfg.app.shap_nsamples)}."),
        ("**fig_shap_b2_<head>.png.** Fast global view from `shap.TreeExplainer` on the clinical-only B2 XGBoost models "
         "(disease and risk): mean |SHAP| in log-odds per clinical feature, stacked by class. It shows which simulated fields the "
         "clinical-only baseline leans on and is the reference for the leakage discussion."),
    ]
    return "\n\n".join(lines)


def sanity_note(cfg: Any, res: Optional[Mapping[str, Any]]) -> str:
    if not res:
        return "Sanity check: not produced in this run (`--skip-sanity`)."
    return (f"**fig_sanity_check.png / sanity_check.json.** Randomisation check (Adebayo et al.): Grad-CAM maps of {res.get('n_clips', 0)} "
            f"test clips from the trained F next to the maps of the same architecture with freshly initialised weights. "
            f"The mean Spearman rank correlation between the pairs is {res.get('mean_rank_corr', float('nan')):.3f} "
            f"(mean SSIM {res.get('mean_ssim', float('nan')):.3f}); the soft target is a correlation below {res.get('threshold', cfg.explain.sanity_max_corr):.2f}, "
            f"which is {'met' if res.get('passed') else 'not met'}, so the maps {'do depend' if res.get('passed') else 'may not depend enough'} "
            f"on the learned weights rather than on the input alone.")


def write_notes(cfg: Any, results: Mapping[str, Any], out_path: Optional[Path] = None) -> Path:
    out_path = Path(out_path) if out_path else common.results_dir(cfg) / "figure_notes.md"
    parts = ["# Figure notes (explainability)", ""]
    if getattr(cfg, "quick_mode", False):
        parts += ["> **Quick mode.** These numbers come from the synthetic fixture set and a 2-epoch model; they are placeholders "
                  "for the report template and must not be quoted.", ""]
    parts += [gradcam_note(cfg, results.get("gradcam")), "", attention_note(cfg, results.get("attention")), "",
              gates_note(results.get("gates")), "", shap_note(cfg, results.get("shap")), "", sanity_note(cfg, results.get("sanity")), ""]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path
