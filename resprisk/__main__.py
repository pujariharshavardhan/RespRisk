"""``python -m resprisk <command>`` entry point. Owner: WP1. See ``resprisk.cli`` for the contract."""
from __future__ import annotations

import argparse
import importlib
import sys
from typing import Any, Optional

from resprisk import cli

DEFAULT_CONFIG = "config.yaml"


def _add_global_options(parser: argparse.ArgumentParser) -> None:
    # SUPPRESS so a value given before the sub-command is not reset by the sub-parser's defaults.
    s = argparse.SUPPRESS
    parser.add_argument("--config", metavar="PATH", default=s, help="config file (default: config.yaml)")
    parser.add_argument("--exp", metavar="ID", default=s, help="experiment id, merges configs/<ID>.yaml")
    parser.add_argument("--quick", action="store_true", default=s,
                        help="quick mode: small caps, outputs under results_quick/ (never quoted)")
    parser.add_argument("--results", metavar="DIR", default=s, help="override paths.results")
    parser.add_argument("--seed", metavar="INT", type=int, default=s, help="override the seed")


class _SubparsersProxy:
    """Wraps argparse's sub-parsers action: every ``add_parser`` gets the global options and dispatch."""

    def __init__(self, action: Any, global_parent: argparse.ArgumentParser):
        self._action = action
        self._parent = global_parent
        self.module: Optional[str] = None

    def add_parser(self, name: str, **kwargs: Any) -> argparse.ArgumentParser:
        kwargs["parents"] = [self._parent, *kwargs.get("parents", [])]
        parser = self._action.add_parser(name, **kwargs)
        parser.set_defaults(_module=self.module, _placeholder=None)
        return parser

    @property
    def choices(self) -> dict:
        return self._action.choices

    def __getattr__(self, item: str) -> Any:
        return getattr(self._action, item)


def build_parser(warn: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m resprisk",
        description="Multimodal respiratory sound screening and pulmonary risk stratification.",
    )
    _add_global_options(parser)
    parent = argparse.ArgumentParser(add_help=False)
    _add_global_options(parent)
    action = parser.add_subparsers(dest="command", metavar="<command>")
    proxy = _SubparsersProxy(action, parent)

    pending: list[str] = []
    for module_path in cli.COMMANDS:
        name, owner, help_text = cli.COMMAND_INFO[module_path]
        proxy.module = module_path
        reason = None
        try:
            module = importlib.import_module(module_path)
            register = getattr(module, "register")
            register(proxy)
        except NotImplementedError as exc:
            reason = f"not implemented yet ({exc or owner})"
        except ModuleNotFoundError as exc:
            if exc.name and module_path.startswith(exc.name):
                reason = f"module missing ({owner})"
            else:
                raise
        except AttributeError:
            reason = f"no register() ({owner})"
        if reason is not None:
            pending.append(f"{name}: {reason}")
            if name not in action.choices:
                p = action.add_parser(name, help=f"[{owner}, pending] {help_text}", parents=[parent])
                p.set_defaults(_module=None, _placeholder=(name, reason))
    if warn and pending:
        print(f"resprisk: warning: {len(pending)} command(s) not available yet: " + "; ".join(pending),
              file=sys.stderr)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser(warn=True)
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    placeholder = getattr(args, "_placeholder", None)
    if placeholder:
        print(f"resprisk: '{placeholder[0]}' is {placeholder[1]}", file=sys.stderr)
        return 2

    from resprisk import config as config_mod
    from resprisk.seed import seed_everything

    overrides: dict = {}
    if getattr(args, "results", None):
        overrides["paths.results"] = args.results
    if getattr(args, "seed", None) is not None:
        overrides["seed"] = args.seed
    cfg = config_mod.load(getattr(args, "config", DEFAULT_CONFIG), exp=getattr(args, "exp", None),
                          quick=bool(getattr(args, "quick", False)), overrides=overrides)
    seed_everything(cfg)

    module = importlib.import_module(args._module)
    skip = set(cli.GLOBAL_OPTIONS) | {"command", "_module", "_placeholder"}
    kwargs = {k: v for k, v in vars(args).items() if k not in skip}
    result = module.main(cfg, **kwargs)
    return result if isinstance(result, int) else 0


if __name__ == "__main__":
    sys.exit(main())
