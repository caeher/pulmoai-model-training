"""Delegate to the explicit local acquisition-plan command."""

from __future__ import annotations

import sys

from pulmoai.cli import main as cli_main


def main() -> int:
    return cli_main(["cxr", "acquire", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
