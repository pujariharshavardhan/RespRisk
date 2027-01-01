# resp-risk

A multimodal deep learning framework for respiratory sound screening and personalized pulmonary risk stratification. Capstone project, Batch 2, Section CSE(DS)-3, Department of Data Science, School of Computing, Mohan Babu University (2026-27).

The system reproduces the audio-only lung-sound classifier of Saky et al. (2025) on the Asthma Detection Dataset Version 2, adds a clinical-profile branch and a Low / Moderate / High risk head, evaluates with cross-validation, calibration, McNemar's test and an external test on ICBHI 2017, explains predictions with Grad-CAM, attention, gate shares and SHAP, and serves the model in a small Flask app. Clinical profiles are **simulated** (the datasets have none); the audio-only numbers are the headline diagnosis result and the clinical branch's main value is the risk tier. Research prototype, not a medical device.

- Specification: `openspec/resp-risk/spec.md`; build plan: `openspec/resp-risk/build_plan.md`; tasks: `openspec/resp-risk/tasks.md`.
- Team handover (Windows setup, downloads, review answers): `HANDOVER.md`.
- Module map for maintainers: `docs/architecture.md`.

## Install

Python 3.10 or newer (3.11 recommended on Windows). CPU only.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e .                       # tensorflow-cpu>=2.16 (Keras 3), librosa, xgboost, shap, flask, ...
pip install kaggle                     # optional: download helpers
pip install -r requirements-dev.txt    # optional: playwright (screenshots), pyflakes
python -m resprisk --help
```

If no TensorFlow 2.16+ wheel installs on the laptop, see the TF 2.15 fallback (decision F11) in `HANDOVER.md`. Threads: `RESPRISK_CPU__THREADS=8`. Any `config.yaml` value can be overridden with `RESPRISK_<SECTION>__<KEY>=value`, for example `RESPRISK_PATHS__ASTHMA_RAW=tests/fixtures/audio/asthma`.

## Commands

`python -m resprisk <command>`; every command accepts `--config PATH`, `--exp ID`, `--quick`, `--results DIR` and `--seed INT`. `--quick` uses fixture-sized caps and writes to `results_quick/`; its numbers are never quoted.

| Command | What it does | Main options |
|---|---|---|
| `download` | download the Asthma and ICBHI datasets (Kaggle API or manual steps) | `--asthma`, `--icbhi`, `--wait`, `--icbhi-source auto,kaggle,official` |
| `qc` | quality control: clipped and near-silent files, patient-id discovery | |
| `build-split` | grouped stratified 70/15/15 split and CV folds | `--check`, `--force` |
| `eda` | exploratory figures and `eda_summary.md` | |
| `build-features` | Mel + handcrafted caches and the augmentation bank | `--aug`, `--force` |
| `make-clinical` | simulate clinical profiles, risk index, combined table, leakage guard | `--check`, `--force` |
| `train` | train one experiment | `--exp B1..F_md`, `--epochs N`, `--no-aug` |
| `train-all` | train every experiment, skipping finished ones | |
| `evaluate` | test-set metrics, Tables R and M, McNemar, timing | `--ablation`, `--force`, `--no-timing` |
| `cv` | patient-grouped 5-fold cross-validation | `--exp B3` or `--exp F` |
| `calibrate` | temperature scaling and reliability diagrams | |
| `external` | external validation on ICBHI 2017 | |
| `explain` | Grad-CAM, attention, gates, SHAP, sanity check | `--skip-shap`, `--skip-sanity`, `--split` |
| `run_all` | run the whole pipeline end to end, skipping finished steps | `--skip-cv`, `--skip-external`, `--skip-explain`, `--force` |
| `app` | serve the Flask demo app on http://127.0.0.1:5000/ | `--host`, `--port`, `--no-debug` |

Experiment ids: B1 (random forest and XGBoost on handcrafted features), B2 (XGBoost on clinical fields; leakage check and risk baseline), B3 (reproduction: acoustic + handcrafted, concatenation), A1 to A4 (base-paper ablations), A5 to A7 (three-branch variants), F (proposed: three branches, gated fusion, two heads), F_l05 and F_l20 (risk-loss weight 0.5 and 2.0), F_md (F with modality dropout on the clinical branch, the gate-collapse fix; `configs/F_md.yaml`).

Report:

```bash
python report/build_report.py            # fills report/report.md from results/ (or results_quick/ as a placeholder build)
python report/check_numbers.py           # every number must trace to results/ or report/number_sources.txt
```

Outputs: `report/build/report_filled.md`, `report.docx`, `report.tex` (Overleaf) and `report.pdf` when pdflatex is present.

## Datasets and licences

| Dataset | Use | Source | Licence |
|---|---|---|---|
| Asthma Detection Dataset Version 2 (Tawfik et al., 2022) | training, validation, internal test | Kaggle (search the title; `scripts/download_asthma.py`) | as stated on the Kaggle page; to be recorded in `data/raw/asthma/DOWNLOAD_INFO.json` and the data card by the person who downloads it |
| ICBHI 2017 Respiratory Sound Database (Rocha et al., 2019) | external test only, never trained on | official challenge site or the Kaggle mirror `vbookshelf/respiratory-sound-database` (`scripts/download_icbhi.py`) | commonly stated as CC BY 4.0; to be confirmed and recorded in the data card |

Audio is gitignored (`data/raw/`, `data/icbhi/`, caches). The ICBHI diagnosis mapping (Bronchiectasis and Bronchiolitis to Bronchial, approximate; URTI and LRTI dropped) and the clinical simulation recipe are documented in `results/data_card.md` and in the report. The app's bundled fonts carry their own licence files under `app/static/fonts/`.

## Architecture

```mermaid
flowchart LR
    wav["WAV clip<br/>16 kHz, 4 s"] --> mel["Mel-spectrogram<br/>128 x 251"]
    wav --> hand["Handcrafted features<br/>70 values"]
    form["Clinical form<br/>age, SpO2, sex, smoking,<br/>pack-years, 6 symptoms"] --> clin["Clinical vector<br/>13 values"]
    mel --> A["Branch A<br/>CNN x4, BiLSTM, attention"]
    hand --> B["Branch B<br/>dense encoder"]
    clin --> C["Branch C<br/>dense encoder"]
    A --> G{"Gated fusion<br/>softmax gate over branches"}
    B --> G
    C --> G
    G --> D["Disease head<br/>5 classes"]
    G --> R["Risk head<br/>Low / Moderate / High"]
    A -. "Grad-CAM, attention weights" .-> X["Explanations"]
    G -. "gate shares" .-> X
    B -. "SHAP" .-> X
    C -. "SHAP" .-> X
```

The base-paper reproduction (B3) uses branches A and B with concatenation and the disease head only. The same diagram is drawn as `report/figures/fig_architecture.png` by the report builder.

## CPU runtimes

From `results/run_info.json`, the **full run on the real Asthma Detection Dataset v2** (1,183 clips after QC, up to 80 epochs with early stopping, 5 CV folds, `--skip-external` because ICBHI was not available offline) in the cloud workspace (2 vCPU Intel Xeon, TensorFlow 2.22.0, Python 3.13.18). The data steps (qc, build-split, eda, make-clinical, build-features) had been run before and were skipped:

| Step | Seconds (full run) |
|---|---|
| train-all (13 runs; B3 700 s for 21 epochs, F 1,174 s for 36 epochs) | 2296.3 |
| evaluate | 36.4 |
| cv-B3 (5 folds) | 3541.0 |
| cv-F (5 folds) | 4270.4 |
| calibrate | 5.9 |
| ablation | 41.8 |
| explain | 71.6 |
| **total** | **10263.7** (about 2.9 h) |

A quick run on the synthetic fixture set (`run_all --quick`, 60 clips, 2 epochs, 2 CV folds) takes about three minutes on the same machine and is only a smoke test. The two side experiments outside `run_all` cost about 15 to 25 min each on the same machine: `python scripts/leakage_control.py` (clip-level split control for B3) and `python -m resprisk train --exp F_md` followed by `python -m resprisk evaluate` and `python -m resprisk.explain.gates --exp F_md` (modality-dropout variant and its gate table). One epoch of F is about 30 s on this machine with the cached features and the augmentation bank; the laptop figure in the spec (1 to 2 minutes per epoch) is the pessimistic bound.

## Repository layout

```
config.yaml              every tunable value (spec AC-0.2); configs/<exp>.yaml per-experiment overrides
resprisk/                installable package shared by the scripts, tests and the app
  config.py seed.py cli.py run_all.py app_cli.py
  data/                  labels, Asthma and ICBHI loaders, patient ids, QC, split, EDA, data card, tf.data pipeline
  features/              load_clip, Mel, handcrafted features, caches, augmentation bank, SpecAugment
  clinical/              profile simulation, risk index, encoding, combined table, leakage guard
  models/                branches, fusion (concat, gated), heads, experiment registry
  train/                 training loop, callbacks, classical B1/B2, train-all
  eval/                  metrics, evaluate, predict_one, McNemar, timing, CV, calibration, external, ablation, summary
  explain/               Grad-CAM, attention, gates, SHAP, sanity check, figure notes
app/                     Flask app (templates, static, SQLite history, UI audit, screenshots)
scripts/                 dataset download helpers, fixture generator
data/                    audio (gitignored), splits/, clinical.csv, combined.csv from the full run
results/                 tables, figures, models, predictions, runs (generated; results_quick/ for --quick)
report/                  report.md template, build_report.py, check_numbers.py, number_sources.txt,
                         references.bib, slides and poster outlines
docs/                    architecture.md, demo_script.md, screenshots/
tests/                   pytest suite and the synthetic fixture audio
openspec/resp-risk/      spec, build plan, tasks
```

## Tests

```bash
pytest -q                  # fast suite (slow tests are skipped by default)
pytest -q -m slow          # TF training, run_all --quick and other long tests
pytest -q tests/test_report.py
```

The tests run on the synthetic fixture set in `tests/fixtures/audio/` (regenerate with `python scripts/make_fixtures.py`), never on real data.
