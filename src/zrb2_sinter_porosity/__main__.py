"""Module entrypoint for `python3 -m zrb2_sinter_porosity`."""

from __future__ import annotations

import sys

from zrb2_sinter_porosity.cli import main


def _run() -> int:
    return main()


if __name__ == "__main__":
    raise SystemExit(_run())
