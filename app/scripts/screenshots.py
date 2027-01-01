"""Screenshots of the demo app for the report and slides (spec AC-7.4). Owner: WP8.

::

    pip install -r requirements-dev.txt && python -m playwright install chromium     # once, on the laptop
    python app/scripts/screenshots.py --quick              # quick models (results_quick/)
    python app/scripts/screenshots.py                      # full models (results/)

Starts ``create_app(cfg)`` on a free local port in a background thread, opens it in headless Chromium and
writes ``docs/screenshots/{home,result,terms,privacy,error_400}.png`` (1280 px wide, full page). The result
shot uploads a fixture clip with the demo form values of ``docs/demo_script.md``; the 400 shot sends an
out-of-range SpO2. Without Playwright's own Chromium the installed Google Chrome is used
(``channel="chrome"``). If Playwright is not importable the script prints a skip message and exits 0.
"""
from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "screenshots"
DEFAULT_CLIP = ROOT / "tests" / "fixtures" / "audio" / "asthma" / "Asthma" / "P101_1.wav"
DEMO_FORM = {"age": "58", "spo2": "93", "sex": "M", "smoking": "former", "pack_years": "25",
             "symptoms": ["cough", "wheeze", "dyspnoea"]}
SKIP_MESSAGE = "screenshots: playwright is not installed; skipping (pip install -r requirements-dev.txt)"


def playwright_available() -> bool:
    try:
        import playwright.sync_api  # noqa: F401
    except ImportError:
        return False
    return True


def _fill(page, form: dict, clip: Path) -> None:
    page.set_input_files("#f-audio", str(clip))
    page.fill("#f-age", form["age"])
    page.fill("#f-spo2", form["spo2"])
    page.check(f"input[name=sex][value={form['sex']}]")
    page.select_option("#f-smoking", form["smoking"])
    page.fill("#f-pack_years", form["pack_years"])
    for s in form["symptoms"]:
        page.check(f"input[name=symptoms][value={s}]")


def take(base_url: str, out_dir: Path, clip: Path) -> list[Path]:
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch()
        except Exception:  # noqa: BLE001 - no bundled Chromium: fall back to an installed Chrome
            browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1280, "height": 900})

        def shot(name: str) -> None:
            path = out_dir / f"{name}.png"
            page.screenshot(path=str(path), full_page=True)
            written.append(path)
            print(f"screenshots: wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")

        page.goto(base_url + "/")
        shot("home")
        _fill(page, DEMO_FORM, clip)
        page.click("#submit")
        page.wait_for_selector("#result", timeout=60_000)
        shot("result")
        page.goto(base_url + "/")
        _fill(page, {**DEMO_FORM, "spo2": "55"}, clip)
        page.click("#submit")
        page.wait_for_selector("#form-notice:not([hidden])", timeout=30_000)
        shot("error_400")
        page.goto(base_url + "/terms")
        shot("terms")
        page.goto(base_url + "/privacy")
        shot("privacy")
        browser.close()
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Playwright screenshots of the demo app")
    ap.add_argument("--quick", action="store_true", help="serve the quick models (results_quick/)")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--clip", default=str(DEFAULT_CLIP), help="audio file for the result shot")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    if not playwright_available():
        print(SKIP_MESSAGE)
        return 0

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from werkzeug.serving import make_server

    from app.app import create_app
    from resprisk import config

    cfg = config.load(args.config, quick=args.quick)
    server = make_server("127.0.0.1", 0, create_app(cfg), threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        take(f"http://127.0.0.1:{server.server_port}", Path(args.out), Path(args.clip))
    finally:
        server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
