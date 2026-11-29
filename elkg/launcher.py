"""Set up on first start, then open the GUI: ``python -m elkg.launcher``.

Called by ``start.command`` (macOS), ``start.sh`` (Linux) and ``start.bat``
(Windows) with whatever Python the machine has. The user double-clicks and never sees the virtual
environment. Each start:

1. checks Python, Java 21+ and Node.js, and says what is missing and where
   to get it (the only part a script cannot do for the user);
2. creates ``.venv`` next to the project if there is none;
3. installs ``requirements.txt`` into it, again only when the file changed
   since the last install (its SHA-256 is kept in ``.venv``);
4. installs RMLMapper and yarrrml-parser (``python -m elkg setup``) if the
   tool cannot find them;
5. starts Streamlit from the venv, which opens the browser.

A second start therefore goes straight to step 5. Standard library only, and
nothing else from :mod:`elkg`: at step 1 no dependency is installed yet, and
``python -m elkg`` would import pandas. Steps 4 and 5 run inside the venv.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import venv
from pathlib import Path
from typing import Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
VENV_DIR = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"
APP = ROOT / "app.py"

#: The venv remembers which requirements file it was installed from.
STAMP_NAME = ".elkg-requirements.sha256"

MIN_PYTHON = (3, 10)  # as in pyproject.toml; developed and measured on 3.12
MIN_JAVA = 21  # RMLMapper 8.1.0 is compiled for Java 21 (class file version 65)

JAVA_URL = "https://adoptium.net/"
NODE_URL = "https://nodejs.org/"
PYTHON_URL = "https://www.python.org/downloads/"

_JAVA_VERSION = re.compile(r'version "(\d+)(?:\.(\d+))?')


def say(text: str = "") -> None:
    """Print a line and flush, so it shows at once in the start window."""
    print(text, flush=True)


# ---------------------------------------------------------------------------
# Step 1: what the user has to install themselves
# ---------------------------------------------------------------------------
def java_major(version_output: str) -> Optional[int]:
    """Major version from ``java -version``: ``"23.0.1"`` → 23, ``"1.8.0_292"`` → 8."""
    match = _JAVA_VERSION.search(version_output)
    if not match:
        return None
    major = int(match.group(1))
    if major == 1 and match.group(2):  # the old 1.x scheme
        return int(match.group(2))
    return major


def _java_version(java: str) -> Optional[int]:
    """Major version of the ``java`` executable, ``None`` if it cannot be run or read."""
    try:
        completed = subprocess.run(
            [java, "-version"], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    # java -version writes to stderr, on some builds to stdout
    return java_major(completed.stderr + completed.stdout)


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def prerequisite_problems(
    python_version: tuple[int, ...] = tuple(sys.version_info[:2]),
    which=shutil.which,
    java_version=_java_version,
    has_module=_has_module,
    linux: bool = sys.platform.startswith("linux"),
) -> list[str]:
    """Everything the user has to install, as sentences with a download link.

    On Linux each sentence also names the package, because there the usual
    way is the package manager, and Debian/Ubuntu split two things into
    packages of their own that macOS and Windows installers always bring:
    ``venv``'s pip (``python3.X-venv``) and ``npm``.
    """

    def apt(packages: str) -> str:
        """The ``apt`` hint for Debian/Ubuntu, empty elsewhere."""
        return f" (Debian/Ubuntu: sudo apt install {packages})" if linux else ""

    problems = []
    version = ".".join(map(str, python_version))
    if python_version < MIN_PYTHON:
        needed = ".".join(map(str, MIN_PYTHON))
        problems.append(
            f"Python {version} is too old, the tool needs at least {needed} "
            f"(3.12 recommended): {PYTHON_URL}"
        )
    elif not has_module("ensurepip"):
        problems.append(
            f"Python {version} cannot create an environment of its own, the "
            f"module 'ensurepip' is missing{apt(f'python{version}-venv')}."
        )
    java = os.environ.get("ELKG_JAVA") or which("java")
    if not java:
        problems.append(
            f"Java {MIN_JAVA} or newer is missing: {JAVA_URL}{apt(f'openjdk-{MIN_JAVA}-jre')}"
        )
    else:
        major = java_version(java)
        if major is None:
            problems.append(
                f"The Java version could not be determined ({java}). Java "
                f"{MIN_JAVA} or newer is needed: {JAVA_URL}"
            )
        elif major < MIN_JAVA:
            problems.append(
                f"Java {major} is too old, RMLMapper needs Java {MIN_JAVA} or "
                f"newer: {JAVA_URL}{apt(f'openjdk-{MIN_JAVA}-jre')}"
            )
    if not (os.environ.get("ELKG_NODE") or which("node")):
        problems.append(f"Node.js is missing: {NODE_URL}{apt('nodejs npm')}")
    elif not (os.environ.get("ELKG_YARRRML_PARSER") or which("npm")):
        # npm installs yarrrml-parser; not needed if one is given by path
        problems.append(f"npm is missing, it belongs to Node.js: {NODE_URL}{apt('npm')}")
    return problems


# ---------------------------------------------------------------------------
# Steps 2-4: the environment the tool runs in
# ---------------------------------------------------------------------------
def venv_python(venv_dir: Path = VENV_DIR, windows: bool = os.name == "nt") -> Path:
    """The interpreter inside the venv; Windows puts it somewhere else."""
    if windows:
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def requirements_digest(path: Path = REQUIREMENTS) -> str:
    """SHA-256 of the requirements file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def needs_install(venv_dir: Path = VENV_DIR, requirements: Path = REQUIREMENTS) -> bool:
    """True unless this venv was installed from exactly this requirements file."""
    stamp = venv_dir / STAMP_NAME
    try:
        return stamp.read_text(encoding="utf-8").strip() != requirements_digest(requirements)
    except OSError:
        return True


def _run(command: list, **kwargs) -> int:
    """Run a command in the project folder and return its exit code.

    Its output goes to the start window.
    """
    return subprocess.call([str(part) for part in command], cwd=ROOT, **kwargs)


def ensure_venv() -> Optional[Path]:
    """Create the virtual environment if it is missing; return its Python."""
    python = venv_python(VENV_DIR)
    if not python.is_file():
        say(f"Creating the Python environment ({VENV_DIR.name}) …")
        try:
            venv.EnvBuilder(with_pip=True).create(VENV_DIR)
        except (OSError, subprocess.CalledProcessError) as exc:
            # A half-made venv has its interpreter but no pip; left behind,
            # the next start would take it as done and fail at the install.
            shutil.rmtree(VENV_DIR, ignore_errors=True)
            say(f"The Python environment could not be created: {exc}")
            return None
    return python


def ensure_requirements(python: Path) -> bool:
    """Install the requirements unless the stamp in the venv says this
    ``requirements.txt`` is installed already; ``False`` on failure."""
    if not needs_install():
        return True
    say("Installing the Python packages (a few minutes on the first start) …")
    code = _run(
        [python, "-m", "pip", "install", "--disable-pip-version-check",
         "-r", REQUIREMENTS]
    )
    if code != 0:
        say("Installing the Python packages failed (see above).")
        return False
    (VENV_DIR / STAMP_NAME).write_text(requirements_digest() + "\n", encoding="utf-8")
    return True


def ensure_tools(python: Path) -> bool:
    """Install RMLMapper, yarrrml-parser and Graphviz unless the tool already
    finds them. An installation from before Graphviz gets it this way too."""
    probe = (
        "from elkg.mapping.tools import graphviz_available, tools_available; "
        "raise SystemExit(0 if tools_available() and graphviz_available() else 1)"
    )
    if _run([python, "-c", probe]) == 0:
        return True
    say("Installing RMLMapper, yarrrml-parser and Graphviz (once, about 200 MB) …")
    return _run([python, "-m", "elkg", "setup"]) == 0


# ---------------------------------------------------------------------------
# Step 5
# ---------------------------------------------------------------------------
def start_gui(python: Path) -> int:
    """Start Streamlit on ``app.py`` and return its exit code."""
    say()
    say("The tool starts and opens in the browser.")
    say("Keep this window open while you work. Closing it stops the tool.")
    say()
    try:
        # No file watcher: reloading on save is for development, and without
        # the optional watchdog package Streamlit prints an English hint about it.
        return _run(
            [python, "-m", "streamlit", "run", APP, "--server.fileWatcherType", "none"]
        )
    except KeyboardInterrupt:  # Ctrl+C is the ordinary way to stop it
        return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Check prerequisites, set the tool up, and start the GUI.

    With ``--setup-only`` it stops after the setup. Returns the exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m elkg.launcher",
        description="Sets everything up on the first start, then opens the GUI.",
    )
    parser.add_argument(
        "--setup-only",
        action="store_true",
        help="only set up, do not start the GUI",
    )
    args = parser.parse_args(argv)

    problems = prerequisite_problems()
    if problems:
        say("Before the tool can start, something is still missing:")
        for problem in problems:
            say(f"  - {problem}")
        say("Please start again after installing it.")
        return 1

    python = ensure_venv()
    if python is None or not ensure_requirements(python):
        return 1
    if not ensure_tools(python):
        # The GUI still loads and preprocesses; mapping explains what is missing.
        say(
            "Warning: RMLMapper or yarrrml-parser could not be installed (see "
            "above). Loading and preprocessing work all the same, the mapping "
            "only after a successful 'python -m elkg setup'."
        )
    if args.setup_only:
        say("Set up.")
        return 0
    return start_gui(python)


if __name__ == "__main__":
    raise SystemExit(main())
