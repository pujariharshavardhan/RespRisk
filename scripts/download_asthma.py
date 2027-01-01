"""Download / check the Asthma Detection Dataset Version 2 (spec AC-1.1). Owner: WP2.

    python scripts/download_asthma.py [--out data/raw/asthma] [--dataset OWNER/SLUG] [--wait]
    python -m resprisk download --asthma          # same, through the CLI

* With Kaggle credentials (``~/.kaggle/kaggle.json``, ``$KAGGLE_CONFIG_DIR/kaggle.json`` or
  ``KAGGLE_USERNAME``/``KAGGLE_KEY``) the Kaggle API downloads and unzips the dataset, and the five class
  folders (``Asthma``, ``Bronchial``, ``COPD``, ``Healthy``, ``Pneumonia``; never renamed) are moved to
  ``--out``.
* Otherwise the manual steps are printed; with ``--wait`` (default when run in a terminal) it waits for
  you to press Enter and re-checks the folders.
* Writes ``<out>/DOWNLOAD_INFO.json`` (url, dataset, method, downloaded_on, version, licence) for the data
  card; fill ``version`` / ``licence`` by hand if the page shows them.

The default Kaggle slug is the commonly used mirror name and **must be confirmed** against the Kaggle
page the team uses (pass ``--dataset`` otherwise). Never run by the tests.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path

CLASSES = ["Asthma", "Bronchial", "COPD", "Healthy", "Pneumonia"]
PLAN_COUNTS = {"Asthma": 288, "Bronchial": 104, "COPD": 401, "Healthy": 133, "Pneumonia": 255}
DEFAULT_DATASET = "mohammedtawfikmusaed/asthma-detection-dataset-version-2"


def kaggle_credentials_present() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    cfg_dir = os.environ.get("KAGGLE_CONFIG_DIR")
    candidates = [Path(cfg_dir) / "kaggle.json"] if cfg_dir else []
    candidates.append(Path.home() / ".kaggle" / "kaggle.json")
    return any(p.is_file() for p in candidates)


def count_files(out: Path) -> dict[str, int]:
    return {c: sum(1 for p in (out / c).rglob("*") if p.suffix.lower() == ".wav") if (out / c).is_dir() else -1
            for c in CLASSES}


def check(out: Path) -> bool:
    counts = count_files(out)
    ok = all(v >= 0 for v in counts.values())
    for c in CLASSES:
        v = counts[c]
        print(f"  {c:<10} {'missing' if v < 0 else f'{v:5d} WAV'}   (Plan {PLAN_COUNTS[c]})")
    print(f"  total {sum(max(v, 0) for v in counts.values())} (Plan per-class sum {sum(PLAN_COUNTS.values())}; Plan states 1211)" + ("" if ok else "  -> class folders missing"))
    return ok


def write_info(out: Path, method: str, dataset: str) -> None:
    p = out / "DOWNLOAD_INFO.json"
    info = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    info.update({"dataset": "Asthma Detection Dataset Version 2", "kaggle_dataset": dataset,
                 "url": info.get("url") or f"https://www.kaggle.com/datasets/{dataset}", "method": method,
                 "downloaded_on": info.get("downloaded_on") or date.today().isoformat()})
    info.setdefault("version", "")
    info.setdefault("licence", "")
    out.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {p} (add version / licence text as shown on the dataset page)")


def manual_steps(out: Path, dataset: str) -> str:
    return f"""No Kaggle credentials found. Manual download:
  1. Open https://www.kaggle.com/datasets/{dataset}
     (or search Kaggle for "Asthma Detection Dataset Version 2", Tawfik et al. 2022) and sign in.
  2. Click Download, unzip the archive.
  3. Copy the five class folders {', '.join(CLASSES)} (names unchanged) into
     {out.resolve()}
  4. Note the dataset version, licence text and today's date; re-run this script to record them
     (or edit {out / 'DOWNLOAD_INFO.json'}).
  Alternatively put kaggle.json in ~/.kaggle/ (never commit it) and re-run."""


def kaggle_download(out: Path, dataset: str) -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi  # imported lazily: it authenticates on import

    api = KaggleApi()
    api.authenticate()
    with tempfile.TemporaryDirectory() as tmp:
        print(f"downloading {dataset} via the Kaggle API ...")
        api.dataset_download_files(dataset, path=tmp, unzip=True, quiet=False)
        out.mkdir(parents=True, exist_ok=True)
        for c in CLASSES:
            hits = sorted((p for p in Path(tmp).rglob(c) if p.is_dir()), key=lambda p: len(p.parts))
            if not hits:
                print(f"  class folder {c} not found in the archive")
                continue
            dest = out / c
            if dest.exists():
                shutil.rmtree(dest)
            shutil.move(str(hits[0]), str(dest))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Download / check the Asthma Detection Dataset v2")
    ap.add_argument("--out", default="data/raw/asthma")
    ap.add_argument("--dataset", default=DEFAULT_DATASET, help="Kaggle OWNER/SLUG")
    ap.add_argument("--wait", action="store_true", default=None, help="wait for a manual download (Enter)")
    ap.add_argument("--no-wait", dest="wait", action="store_false")
    args = ap.parse_args(argv)
    out = Path(args.out)

    if all((out / c).is_dir() for c in CLASSES):
        print(f"{out} already holds the five class folders:")
        ok = check(out)
        if ok and not (out / "DOWNLOAD_INFO.json").is_file():
            write_info(out, "manual (found on disk)", args.dataset)
        return 0 if ok else 1

    if kaggle_credentials_present():
        try:
            kaggle_download(out, args.dataset)
            ok = check(out)
            if ok:
                write_info(out, "kaggle-api", args.dataset)
            return 0 if ok else 1
        except Exception as exc:  # network / slug / auth problems -> manual route
            print(f"Kaggle download failed: {exc}")

    print(manual_steps(out, args.dataset))
    wait = sys.stdin.isatty() if args.wait is None else args.wait
    while wait:
        try:
            input("Press Enter when the folders are in place (Ctrl+C to stop) ... ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if check(out):
            write_info(out, "manual", args.dataset)
            return 0
    return 0 if check(out) else 1


if __name__ == "__main__":
    raise SystemExit(main())
