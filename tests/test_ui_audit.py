"""WP8: the static UI audit (spec AC-7.4) passes on the real templates and fails on seeded violations;
the Playwright screenshot script skips cleanly when Playwright is missing."""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import REPO_ROOT

APP_DIR = REPO_ROOT / "app"
AUDIT = APP_DIR / "scripts" / "ui_audit.py"
SHOTS = APP_DIR / "scripts" / "screenshots.py"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # dataclasses look the module up by name
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def audit_mod():
    return _load(AUDIT, "wp8_ui_audit")


def _copy_app(tmp_path: Path) -> Path:
    root = tmp_path / "app"
    shutil.copytree(APP_DIR / "templates", root / "templates")
    shutil.copytree(APP_DIR / "static", root / "static")
    shutil.copy2(APP_DIR / "app.py", root / "app.py")
    return root


def test_audit_passes_on_real_app(audit_mod):
    assert audit_mod.audit(APP_DIR) == []
    r = subprocess.run([sys.executable, str(AUDIT)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "passed" in r.stdout


def test_bundled_fonts_and_licences():
    fonts = APP_DIR / "static" / "fonts"
    ttf = sorted(p.name for p in fonts.glob("*.ttf"))
    assert any(n.startswith("Lora") for n in ttf) and any(n.startswith("FiraSans") for n in ttf)
    for family in ("Lora", "FiraSans"):
        text = (fonts / f"{family}-OFL.txt").read_text(encoding="utf-8")
        assert "SIL Open Font License" in text
    css = (APP_DIR / "static" / "css" / "app.css").read_text(encoding="utf-8")
    assert "@font-face" in css and "../fonts/Lora-Regular.ttf" in css and "../fonts/FiraSans-Regular.ttf" in css


SEEDS = [
    ("static/css/app.css", "\n.x { box-shadow: 0 1px 2px #333; }\n", "box-shadow"),
    ("static/css/app.css", "\n.x { background: linear-gradient(#eee, #ddd); }\n", "gradient"),
    ("static/css/app.css", "\n.x { backdrop-filter: blur(4px); }\n", "backdrop-filter"),
    ("static/css/app.css", "\n.x { text-shadow: 0 0 1px #333; }\n", "text-shadow"),
    ("static/css/app.css", "\n.x { border-radius: 8px; }\n", "border-radius > 2px"),
    ("static/css/app.css", "\n.x { border-radius: 50%; }\n", "border-radius > 2px"),
    ("static/css/app.css", "\n.x { background: #ffffff; }\n", "pure white"),
    ("static/css/app.css", "\n.x { background-color: white; }\n", "pure white"),
    ("static/css/app.css", "\n.x { font-family: Inter, sans-serif; }\n", "banned font"),
    ("static/css/app.css", "\n.x { font-family: -apple-system, system-ui; }\n", "banned font"),
    ("static/css/app.css", "\n@import url(\"https://fonts.example.com/css\");\n", "external url"),
    ("static/css/app.css", "\n.glass-card { opacity: 1; }\n", "glass"),
    ("templates/base.html", "\n<link rel=\"stylesheet\" href=\"https://cdn.example.com/x.css\">\n", "external url"),
    ("templates/base.html", "\n<script src=\"//cdn.example.com/x.js\"></script>\n", "external url"),
    ("templates/base.html", "\n<i class=\"fa-solid fa-heart\"></i>\n", "icon font"),
    ("templates/base.html", "\n<p>Fast and simple — try it.</p>\n", "em dash"),
    ("templates/base.html", "\n<p>Results \U0001F680</p>\n", "emoji"),
    ("templates/base.html", "\n<p>It's not a toy, it's a tool.</p>\n", "not-x copy"),
    ("templates/base.html", "\n<p>This is not just a demo.</p>\n", "not-x copy"),
    ("templates/base.html", "\n<h2>Upload Your Recording Here</h2>\n", "sentence case"),
    ("static/js/app.js", "\n// seamless experience\n", "stock copy"),
    ("app.py", "\nX = \"Analysis done — see below\"\n", "em dash"),
]


@pytest.mark.parametrize("rel,snippet,rule", SEEDS, ids=[s[2] + f"_{i}" for i, s in enumerate(SEEDS)])
def test_audit_fails_on_seeded_violation(audit_mod, tmp_path, rel, snippet, rule):
    root = _copy_app(tmp_path)
    target = root / rel
    target.write_text(target.read_text(encoding="utf-8") + snippet, encoding="utf-8")
    hits = audit_mod.audit(root)
    assert hits, f"seeded {rule!r} not detected"
    assert any(h.rule == rule for h in hits), [str(h) for h in hits]


def test_audit_script_exit_code_and_listing(tmp_path):
    root = _copy_app(tmp_path)
    css = root / "static" / "css" / "app.css"
    css.write_text(css.read_text(encoding="utf-8") + "\n.y { box-shadow: none; border-radius: 6px; }\n",
                   encoding="utf-8")
    r = subprocess.run([sys.executable, str(AUDIT), "--root", str(root)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 1
    assert "box-shadow" in r.stdout and "border-radius > 2px" in r.stdout and "app.css:" in r.stdout


def test_screenshots_skip_without_playwright(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    mod = _load(SHOTS, "wp8_screenshots")
    assert mod.playwright_available() is False
    assert mod.main([]) == 0
    assert "playwright is not installed; skipping" in capsys.readouterr().out
