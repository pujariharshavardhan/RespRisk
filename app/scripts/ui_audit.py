"""Static audit of the app's look and copy against the "not AI-made" checklist (spec AC-7.4). Owner: WP8.

::

    python app/scripts/ui_audit.py                 # audits app/templates and app/static; exit 1 on any hit
    python app/scripts/ui_audit.py --root DIR      # audits DIR/templates and DIR/static (tests use a temp copy)

Scans ``*.html``, ``*.css``, ``*.js`` and ``*.svg`` under ``templates/`` and ``static/`` (font binaries and
licence texts are skipped), plus the user-facing strings in ``app.py`` for the copy rules. Each hit is
printed as ``path:line: rule: excerpt``. Rules: gradients, shadows (box, text, drop), backdrop filters and
blur, glass, glow, bento, icon fonts and icon libraries, emoji, em dashes, pure white (``#fff``,
``#ffffff``, ``white``, ``rgb(255,255,255)``) colours, banned font families (Inter, Roboto, system-ui,
-apple-system, Segoe UI, BlinkMacSystemFont), external URLs in ``<link>``, ``<script>``, ``@import`` and
``url()``, ``border-radius`` above 2 px, "not just" / "isn't just" / "it's not" copy, stock marketing words,
and headings that are not in sentence case.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
SCAN_SUFFIXES = {".html", ".css", ".js", ".svg"}

EMOJI = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F900-\U0001F9FF️⭐⭕✅❌]")
I = re.IGNORECASE

# (rule name, pattern, applies to: "style" = CSS/HTML/JS, "copy" = also app.py strings)
RULES: list[tuple[str, re.Pattern, str]] = [
    ("gradient", re.compile(r"gradient", I), "style"),
    ("box-shadow", re.compile(r"box-shadow", I), "style"),
    ("text-shadow", re.compile(r"text-shadow", I), "style"),
    ("drop-shadow", re.compile(r"drop-shadow", I), "style"),
    ("backdrop-filter", re.compile(r"backdrop-filter", I), "style"),
    ("blur", re.compile(r"blur\s*\(", I), "style"),
    ("glass", re.compile(r"glass", I), "style"),
    ("glow", re.compile(r"\bglow", I), "style"),
    ("bento", re.compile(r"bento", I), "style"),
    ("icon font", re.compile(r"font-?awesome|\blucide\b|material-icons|material-symbols|heroicons|bootstrap-icons|"
                             r"feather-icons|ionicons|phosphor-icons|remixicon|class=\"[^\"]*\bfa-[a-z]", I), "style"),
    ("emoji", EMOJI, "copy"),
    ("em dash", re.compile("—|&mdash;|&#8212;|&#x2014;", I), "copy"),
    ("pure white", re.compile(r"#fff\b|#ffffff\b|rgba?\(\s*255\s*,\s*255\s*,\s*255\b|"
                              r"background(?:-color)?\s*:\s*[^;{}]*\bwhite\b", I), "style"),
    ("banned font", re.compile(r"\bInter\b|\bRoboto\b|system-ui|-apple-system|\bSegoe\b|BlinkMacSystemFont"), "style"),
    ("external url", re.compile(r"<link\b[^>]*\bhref\s*=\s*[\"']?(?:https?:)?//|"
                                r"<script\b[^>]*\bsrc\s*=\s*[\"']?(?:https?:)?//|"
                                r"@import\s+(?:url\()?\s*[\"']?(?:https?:)?//|"
                                r"url\(\s*[\"']?(?:https?:)?//", I), "style"),
    ("not-x copy", re.compile(r"\bnot just\b|\bisn['’]t just\b|\bit['’]s not\b|\bnot only\b.{0,40}\bbut\b",
                              I), "copy"),
    ("stock copy", re.compile(r"\bseamless(?:ly)?\b|\bunleash|\bsupercharge|\bcutting-edge\b|\brevolutioni[sz]e|"
                              r"\bdelve\b|\bgame-?changer|\belevate your\b|\bempower", I), "copy"),
]

RADIUS = re.compile(r"border(?:-(?:top|bottom)-(?:left|right))?-radius\s*:\s*([^;}\"]+)", I)
LENGTH = re.compile(r"(-?\d*\.?\d+)\s*(px|rem|em|%|vw|vh)?", I)
HEADING = re.compile(r"<h([1-6])\b[^>]*>(.*?)</h\1>", I | re.S)
TAG = re.compile(r"<[^>]+>|\{\{.*?\}\}|\{%.*?%\}", re.S)
# words allowed to keep a capital inside a sentence-case heading
PROPER = {"SpO2", "COPD", "Grad-CAM", "SHAP", "MFCC", "WAV", "Mel", "Asthma", "Detection", "Dataset", "v2", "I",
          "UTC", "Flask", "ICBHI"}
PY_STRING = re.compile(r"(?:\"[^\"\n]*\"|'[^'\n]*')")


@dataclass
class Hit:
    path: Path
    line: int
    rule: str
    excerpt: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.rule}: {self.excerpt}"


def _radius_too_big(value: str) -> bool:
    for num, unit in LENGTH.findall(value):
        v = float(num)
        unit = (unit or "px").lower()
        if v == 0:
            continue
        if unit != "px" or v > 2.0:
            return True
    return False


def _heading_hits(text: str) -> list[tuple[int, str]]:
    out = []
    for m in HEADING.finditer(text):
        inner = TAG.sub(" ", m.group(2))
        words = [w.strip(".,:;()!?\"'") for w in inner.split()]
        words = [w for w in words if w]
        if len(words) < 2:
            continue
        bad = [w for w in words[1:] if w[:1].isupper() and w not in PROPER and not w.isupper()]
        if bad:
            out.append((text.count("\n", 0, m.start()) + 1, f"heading not in sentence case: {inner.strip()!r}"))
    return out


def audit_text(path: Path, text: str, copy_only: bool = False) -> list[Hit]:
    hits: list[Hit] = []
    lines = text.splitlines()
    for no, line in enumerate(lines, start=1):
        for rule, pat, scope in RULES:
            if copy_only and scope != "copy":
                continue
            m = pat.search(line)
            if m:
                hits.append(Hit(path, no, rule, line.strip()[:120]))
        if not copy_only:
            for m in RADIUS.finditer(line):
                if _radius_too_big(m.group(1)):
                    hits.append(Hit(path, no, "border-radius > 2px", line.strip()[:120]))
    if not copy_only and path.suffix == ".html":
        for no, msg in _heading_hits(text):
            hits.append(Hit(path, no, "sentence case", msg))
    return hits


def python_copy(text: str) -> str:
    """Only the string literals of a Python file, one per line, keeping line numbers."""
    out = []
    for line in text.splitlines():
        out.append(" ".join(PY_STRING.findall(line)))
    return "\n".join(out)


def iter_files(root: Path):
    for sub in ("templates", "static"):
        base = root / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix.lower() in SCAN_SUFFIXES:
                yield p


def audit(root: Path = APP_DIR) -> list[Hit]:
    root = Path(root)
    hits: list[Hit] = []
    for p in iter_files(root):
        hits += audit_text(p, p.read_text(encoding="utf-8", errors="replace"))
    app_py = root / "app.py"
    if app_py.is_file():
        hits += audit_text(app_py, python_copy(app_py.read_text(encoding="utf-8")), copy_only=True)
    fonts = root / "static" / "fonts"
    if fonts.is_dir():
        if not any(fonts.glob("*.ttf")) and not any(fonts.glob("*.woff2")) and not any(fonts.glob("*.otf")):
            hits.append(Hit(fonts, 0, "fonts", "no bundled font files"))
        for f in list(fonts.glob("*.ttf")) + list(fonts.glob("*.otf")) + list(fonts.glob("*.woff2")):
            family = f.stem.split("-")[0]
            if not any(fonts.glob(f"{family}*OFL*.txt")) and not any(fonts.glob(f"{family}*LICENSE*")):
                hits.append(Hit(f, 0, "font licence", f"no licence text next to {f.name}"))
    return hits


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(APP_DIR), help="app folder holding templates/ and static/")
    args = ap.parse_args(argv)
    root = Path(args.root)
    files = list(iter_files(root))
    hits = audit(root)
    for h in hits:
        print(h)
    if hits:
        print(f"ui_audit: {len(hits)} problem(s) in {len(files)} file(s)")
        return 1
    print(f"ui_audit: passed ({len(files)} files checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
