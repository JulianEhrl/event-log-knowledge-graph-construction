"""Makes ``python -m elkg`` work by handing over to :mod:`elkg.cli`."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
