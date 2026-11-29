"""Does the running Python have the package versions the tool was measured with?

``requirements.txt`` pins exact versions because the documented measurements
depend on them and two of the packages change behaviour between releases. A pin only
helps if the tool runs where it was honoured, though. Example: a GUI
started with the system Python ran pm4py 2.7.22.5 instead of 2.7.23.8 and read
every BPI 2012 timestamp two hours off, with no message anywhere.

Standard library only, so :mod:`elkg.launcher` can use it before any
dependency is installed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Callable, Optional

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements.txt"

_PIN = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*==\s*([^\s#;]+)")


@dataclass(frozen=True)
class Mismatch:
    """One package whose installed version differs from its pin."""

    name: str
    pinned: str
    installed: Optional[str]  # None: not installed at all

    def describe(self) -> str:
        """One line: the package, the installed version and the tested one."""
        found = self.installed or "not installed"
        return f"{self.name} {found} (tested: {self.pinned})"


def pinned_versions(path: Path = REQUIREMENTS) -> dict[str, str]:
    """``name == version`` lines of a requirements file; anything else is skipped."""
    pins = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        match = _PIN.match(line)
        if match:
            pins[match.group(1)] = match.group(2)
    return pins


def _installed_version(name: str) -> Optional[str]:
    """The installed version of a package, or ``None`` if it is not installed."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def version_mismatches(
    path: Path = REQUIREMENTS,
    installed: Callable[[str], Optional[str]] = _installed_version,
) -> list[Mismatch]:
    """Every pinned package whose installed version differs.

    Empty when the requirements file is missing: an installed copy of the
    package has nothing to compare against, and that is not a fault.
    """
    if not Path(path).is_file():
        return []
    mismatches = []
    for name, pinned in pinned_versions(path).items():
        version = installed(name)
        if version != pinned:
            mismatches.append(Mismatch(name, pinned, version))
    return mismatches


def mismatch_message(mismatches: list[Mismatch]) -> Optional[str]:
    """The warning for the user, or ``None`` if everything matches."""
    if not mismatches:
        return None
    listed = ", ".join(m.describe() for m in mismatches)
    return (
        "This Python environment has other package versions than the ones "
        f"the tool is tested with: {listed}. Results can differ without any "
        "error message (measured: an older pm4py version read the timestamps "
        "of BPI 2012 shifted by two hours). Start the tool with start.command "
        "(Mac), start.sh (Linux) or start.bat (Windows), which sets up the "
        "matching environment."
    )
