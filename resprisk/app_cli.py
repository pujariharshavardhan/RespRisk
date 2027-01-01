"""Sub-command ``app``: serve the Flask demo app (spec FR-7). Owner: WP8.

::

    python -m resprisk app [--host 127.0.0.1] [--port 5000] [--no-debug] [--quick]

Builds ``app.app.create_app(cfg)``; with ``--quick`` the config points at ``results_quick/`` so the quick
models of ``run_all --quick`` are served. Models load once at startup (one log line). Debug mode is on
unless ``--no-debug`` is given; the auto-reloader stays off so the models are not loaded twice. Exit code 2
with a plain message when the trained models are missing.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


def register(subparsers) -> None:
    p = subparsers.add_parser("app", help="serve the Flask demo app (WP8)")
    p.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=5000, help="port (default 5000)")
    p.add_argument("--no-debug", action="store_true", help="turn Flask debug mode off")


def main(cfg: Any, host: str = "127.0.0.1", port: int = 5000, no_debug: bool = False, **kwargs: Any) -> int:
    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:      # the ``app`` package lives next to ``resprisk`` in the repo
        sys.path.insert(0, root)
    from app.app import create_app

    try:
        flask_app = create_app(cfg)
    except FileNotFoundError as exc:      # no trained models yet: say what to run instead of a traceback
        print(f"resprisk app: cannot start, {exc}. Run `python -m resprisk run_all"
              f"{' --quick' if getattr(cfg, 'quick_mode', False) else ''}` first.", file=sys.stderr)
        return 2
    print(f"resprisk app: serving on http://{host}:{port}/ (debug {'off' if no_debug else 'on'})", flush=True)
    flask_app.run(host=host, port=int(port), debug=not no_debug, use_reloader=False, threaded=True)
    return 0
