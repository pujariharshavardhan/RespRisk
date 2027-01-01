"""Download / check the ICBHI 2017 Respiratory Sound Database (spec AC-1.3). Owner: WP2.

    python scripts/download_icbhi.py [--out data/icbhi] [--source kaggle|official] [--wait]
    python -m resprisk download --icbhi           # same, through the CLI

* ``--source kaggle`` (default when Kaggle credentials exist): Kaggle mirror
  ``vbookshelf/respiratory-sound-database`` via the Kaggle API, unzipped into ``--out``.
* ``--source official``: the official ZIP from the ICBHI challenge site (``--url`` to override).
* Otherwise the manual steps are printed (and, with ``--wait``, it waits for Enter and re-checks).
* Verifies 920 WAV + TXT pairs, ``patient_diagnosis.csv`` (or ``ICBHI_Challenge_diagnosis.txt``) and
  ``demographic_info.txt`` (or ``ICBHI_Challenge_demographic_information.txt``) anywhere under ``--out``.
* Writes ``<out>/DOWNLOAD_INFO.json`` for the data card. Never run by the tests.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

KAGGLE_DATASET = "vbookshelf/respiratory-sound-database"
OFFICIAL_URL = "https://bhichallenge.med.auth.gr/sites/default/files/ICBHI_final_database/ICBHI_final_database.zip"
EXPECTED_RECORDINGS = 920
DIAGNOSIS_FILES = ("patient_diagnosis.csv", "ICBHI_Challenge_diagnosis.txt")
DEMOGRAPHIC_FILES = ("demographic_info.txt", "ICBHI_Challenge_demographic_information.txt")


def kaggle_credentials_present() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    cfg_dir = os.environ.get("KAGGLE_CONFIG_DIR")
    candidates = [Path(cfg_dir) / "kaggle.json"] if cfg_dir else []
    candidates.append(Path.home() / ".kaggle" / "kaggle.json")
    return any(p.is_file() for p in candidates)


def verify(out: Path, expected: int = EXPECTED_RECORDINGS) -> dict:
    wavs = {p.stem for p in out.rglob("*.wav")} if out.is_dir() else set()
    txts = {p.stem for p in out.rglob("*.txt")} if out.is_dir() else set()
    pairs = len(wavs & txts)
    has_diag = any(any(out.rglob(n)) for n in DIAGNOSIS_FILES) if out.is_dir() else False
    has_demo = any(any(out.rglob(n)) for n in DEMOGRAPHIC_FILES) if out.is_dir() else False
    res = {"wav": len(wavs), "pairs": pairs, "diagnosis": has_diag, "demographics": has_demo,
           "ok": pairs == expected and has_diag and has_demo}
    print(f"  WAV {len(wavs)}, WAV+TXT pairs {pairs} (expected {expected}); diagnosis file "
          f"{'found' if has_diag else 'MISSING'}; demographics file {'found' if has_demo else 'MISSING'}")
    return res


def write_info(out: Path, method: str, url: str) -> None:
    p = out / "DOWNLOAD_INFO.json"
    info = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    info.update({"dataset": "ICBHI 2017 Respiratory Sound Database", "url": info.get("url") or url,
                 "method": method, "downloaded_on": info.get("downloaded_on") or date.today().isoformat()})
    info.setdefault("version", "")
    info.setdefault("licence", "")
    out.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {p} (add version / licence text as found)")


def kaggle_download(out: Path) -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    out.mkdir(parents=True, exist_ok=True)
    print(f"downloading {KAGGLE_DATASET} via the Kaggle API (about 4 GB) ...")
    api.dataset_download_files(KAGGLE_DATASET, path=str(out), unzip=True, quiet=False)


def official_download(out: Path, url: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "icbhi.zip"
        print(f"downloading {url} ...")
        urllib.request.urlretrieve(url, zpath)
        with zipfile.ZipFile(zpath) as zf:
            for member in zf.namelist():  # refuse path traversal
                target = (out / member).resolve()
                if not str(target).startswith(str(out.resolve())):
                    raise RuntimeError(f"unsafe path in archive: {member}")
            zf.extractall(out)


def manual_steps(out: Path) -> str:
    return f"""No automatic download possible. Manual download:
  1. Kaggle mirror: https://www.kaggle.com/datasets/{KAGGLE_DATASET} -> Download, unzip; or
     official: {OFFICIAL_URL}
     (plus the diagnosis and demographic files from https://bhichallenge.med.auth.gr/).
  2. Put everything under {out.resolve()} (sub-folders are fine; the loader searches recursively).
  3. Re-run this script to verify 920 WAV+TXT pairs and record the download date."""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Download / check ICBHI 2017")
    ap.add_argument("--out", default="data/icbhi")
    ap.add_argument("--source", choices=["kaggle", "official", "auto"], default="auto")
    ap.add_argument("--url", default=OFFICIAL_URL)
    ap.add_argument("--wait", action="store_true", default=None)
    ap.add_argument("--no-wait", dest="wait", action="store_false")
    args = ap.parse_args(argv)
    out = Path(args.out)

    if out.is_dir() and any(out.rglob("*.wav")):
        print(f"{out} already holds ICBHI files:")
        res = verify(out)
        if res["ok"] and not (out / "DOWNLOAD_INFO.json").is_file():
            write_info(out, "manual (found on disk)", f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}")
        return 0 if res["ok"] else 1

    source = args.source
    if source == "auto":
        source = "kaggle" if kaggle_credentials_present() else None
    try:
        if source == "kaggle":
            kaggle_download(out)
            if verify(out)["ok"]:
                write_info(out, "kaggle-api", f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}")
                return 0
        elif source == "official":
            official_download(out, args.url)
            if verify(out)["ok"]:
                write_info(out, "official-zip", args.url)
                return 0
    except Exception as exc:
        print(f"download failed: {exc}")

    print(manual_steps(out))
    wait = sys.stdin.isatty() if args.wait is None else args.wait
    while wait:
        try:
            input("Press Enter when the files are in place (Ctrl+C to stop) ... ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if verify(out)["ok"]:
            write_info(out, "manual", f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}")
            return 0
    return 0 if verify(out)["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
