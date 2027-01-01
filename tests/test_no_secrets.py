"""No Kaggle credentials or .env content in the repository (spec AC-0.6). Owner: WP1."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "data", "results", "results_quick", ".venv", "venv"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".json", ".csv", ".html",
                 ".css", ".js", ".sh", ".env", ".bib", ".tex", ""}
PATTERNS = [
    re.compile(r'"username"\s*:\s*"[^"]+"\s*,\s*"key"\s*:\s*"[0-9a-fA-F]{32}"'),  # kaggle.json content
    re.compile(r'"key"\s*:\s*"[0-9a-fA-F]{32}"'),
    re.compile(r"KAGGLE_KEY\s*[=:]\s*['\"]?[0-9a-fA-F]{32}"),
    re.compile(r"KGAT_[0-9A-Za-z]{16,}"),                                          # newer Kaggle API tokens
]
AC_06 = ["data/raw/", "data/icbhi/", "data/cache/", "data/aug_bank/", "results/models/*.keras",
         "app/predictions.db", ".env", "kaggle.json"]


def _repo_files():
    for p in REPO_ROOT.rglob("*"):
        rel = p.relative_to(REPO_ROOT)
        if not p.is_file() or set(rel.parts[:-1]) & SKIP_DIRS or rel.parts[0] in SKIP_DIRS:
            continue
        if rel.parts[:2] == ("tests", "fixtures") and p.suffix == ".wav":
            continue
        if p.suffix.lower() in TEXT_SUFFIXES and p.stat().st_size < 2_000_000:
            yield p


def test_no_kaggle_tokens_in_text_files():
    me = Path(__file__).resolve()
    hits = []
    for p in _repo_files():
        if p.resolve() == me:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        hits += [f"{p.relative_to(REPO_ROOT)}: {pat.pattern}" for pat in PATTERNS if pat.search(text)]
    assert not hits, hits


def test_no_credential_files_present_outside_gitignore():
    for name in ("kaggle.json", ".env"):
        for p in REPO_ROOT.rglob(name):
            if ".git" in p.parts:
                continue
            res = subprocess.run(["git", "check-ignore", "-q", str(p)], cwd=REPO_ROOT)
            assert res.returncode == 0, f"{p} exists and is not gitignored"


def test_gitignore_covers_ac06():
    lines = {l.strip() for l in (REPO_ROOT / ".gitignore").read_text().splitlines()}
    missing = [e for e in AC_06 if e not in lines]
    assert not missing, missing


def test_git_ignores_ac06_paths():
    if not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    probes = ["data/raw/a.wav", "data/icbhi/a.wav", "data/cache/mel_train.npy", "data/aug_bank/x.npy",
              "results/models/F.keras", "app/predictions.db", ".env", "kaggle.json", "results_quick/x.csv"]
    for probe in probes:
        res = subprocess.run(["git", "check-ignore", "-q", "--no-index", probe], cwd=REPO_ROOT)
        assert res.returncode == 0, probe
    tracked = subprocess.run(["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.split()
    assert not [t for t in tracked if Path(t).name in ("kaggle.json", ".env")]
