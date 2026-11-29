"""Finds and installs the external mapping tools: RMLMapper and yarrrml-parser,
and Graphviz for drawing the preview.

All three are pinned to the versions this tool was verified with. They live in
``tools/`` next to the package unless environment variables point elsewhere:

=========================  ================================================
``ELKG_RMLMAPPER_JAR``     the RMLMapper jar
``ELKG_YARRRML_PARSER``    yarrrml-parser's ``bin/parser.js``
``ELKG_JAVA``              the ``java`` executable (default: from ``PATH``)
``ELKG_NODE``              the ``node`` executable (default: from ``PATH``)
``ELKG_JAVA_OPTS``         extra JVM options, e.g. ``-Xmx6g``
=========================  ================================================
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shlex
import shutil
import ssl
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .model import MappingError

RMLMAPPER_VERSION = "8.1.0"
RMLMAPPER_JAR_NAME = "rmlmapper-8.1.0-r380-all.jar"
RMLMAPPER_URL = (
    "https://github.com/RMLio/rmlmapper-java/releases/download/"
    f"v{RMLMAPPER_VERSION}/{RMLMAPPER_JAR_NAME}"
)
#: SHA-256 of the release asset, as published by GitHub for the release.
RMLMAPPER_SHA256 = "819371d49ca47d8ffddae0f34e95f38e8eaaf588ee023e3c2c7527a14d302f58"

YARRRML_PARSER_VERSION = "1.12.2"
YARRRML_PARSER_PACKAGE = f"@rmlio/yarrrml-parser@{YARRRML_PARSER_VERSION}"

#: Graphviz compiled to WebAssembly, run by Node.js: it lays out the preview on
#: the server, so the browser only shows the finished picture (see
#: :func:`dot_to_svg`). The same Graphviz the browser would use, without it.
GRAPHVIZ_VERSION = "1.6.1"
GRAPHVIZ_PACKAGE = f"@hpcc-js/wasm-graphviz@{GRAPHVIZ_VERSION}"

DEFAULT_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"

_INSTALL_HINT = (
    "Install RMLMapper and yarrrml-parser with 'python -m elkg setup' "
    "(needs Java 21+ and Node.js), or point ELKG_RMLMAPPER_JAR and "
    "ELKG_YARRRML_PARSER at existing installations."
)


@dataclass(frozen=True)
class MappingTools:
    """Everything needed to run a mapping, resolved to concrete paths."""

    java: str
    node: str
    rmlmapper_jar: Path
    yarrrml_parser: Path
    java_options: tuple[str, ...] = ()


def find_tools(tools_dir: Optional[Path] = None) -> MappingTools:
    """Locate Java, Node.js, the RMLMapper jar and yarrrml-parser.

    :raises MappingError: listing everything that is missing, with the command
        that installs it.
    """
    tools_dir = Path(tools_dir or DEFAULT_TOOLS_DIR)
    java = os.environ.get("ELKG_JAVA") or shutil.which("java")
    node = os.environ.get("ELKG_NODE") or shutil.which("node")
    jar = Path(os.environ.get("ELKG_RMLMAPPER_JAR") or tools_dir / RMLMAPPER_JAR_NAME)
    parser = Path(
        os.environ.get("ELKG_YARRRML_PARSER")
        or tools_dir / "node_modules" / "@rmlio" / "yarrrml-parser" / "bin" / "parser.js"
    )
    problems = []
    if not java:
        problems.append("Java is not on the PATH")
    if not node:
        problems.append("Node.js is not on the PATH")
    if not jar.is_file():
        problems.append(f"RMLMapper is missing ({jar})")
    if not parser.is_file():
        problems.append(f"yarrrml-parser is missing ({parser})")
    if problems:
        raise MappingError(
            "The mapping tools are not ready: "
            + "; ".join(problems) + ". " + _INSTALL_HINT
        )
    options = tuple(shlex.split(os.environ.get("ELKG_JAVA_OPTS", "")))
    return MappingTools(java, node, jar, parser, options)


def tools_available(tools_dir: Optional[Path] = None) -> bool:
    """Whether :func:`find_tools` would succeed."""
    try:
        find_tools(tools_dir)
    except MappingError:
        return False
    return True


def graphviz_module(tools_dir: Optional[Path] = None) -> Path:
    """Where setup puts Graphviz for :func:`dot_to_svg`."""
    tools_dir = Path(tools_dir or DEFAULT_TOOLS_DIR)
    return tools_dir / "node_modules" / "@hpcc-js" / "wasm-graphviz" / "dist" / "index.js"


def graphviz_available(tools_dir: Optional[Path] = None) -> bool:
    """Whether :func:`dot_to_svg` can draw: Node.js and Graphviz are there."""
    node = os.environ.get("ELKG_NODE") or shutil.which("node")
    return bool(node) and graphviz_module(tools_dir).is_file()


def dot_to_svg(dot: str, tools_dir: Optional[Path] = None) -> Optional[str]:
    """Lay out ``dot`` with Graphviz and return the ``<svg>`` element, or
    ``None`` when Graphviz is not installed or fails.

    About 0.5 s for a preview of 200 boxes. Streamlit's chart lays out in the
    browser too, but it turns a drawing it has shown into the next one node
    by node, and for that preview this took 13 s, during which the page froze.
    """
    if not graphviz_available(tools_dir):
        return None
    node = os.environ.get("ELKG_NODE") or shutil.which("node")
    script = (
        f"import {{ Graphviz }} from {json.dumps(graphviz_module(tools_dir).as_uri())};"
        "import { readFileSync } from 'node:fs';"
        "const graphviz = await Graphviz.load();"
        "process.stdout.write(graphviz.layout(readFileSync(0, 'utf8'), 'svg', 'dot'));"
    )
    try:
        completed = subprocess.run(
            [node, "--input-type=module", "-e", script],
            input=dot, capture_output=True, text=True, encoding="utf-8", timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    start = completed.stdout.find("<svg")
    if completed.returncode != 0 or start < 0:
        return None
    return completed.stdout[start:]


def install_tools(
    tools_dir: Optional[Path] = None,
    *,
    say: Callable[[str], None] = print,
    download: Callable[[str, Path], None] = None,
) -> MappingTools:
    """Download the pinned RMLMapper jar and install yarrrml-parser and Graphviz
    into ``tools_dir``.

    The jar is only kept if its SHA-256 matches the published release.
    yarrrml-parser and Graphviz come from npm with install scripts disabled.
    ``say`` receives progress messages; ``download`` replaces the function that
    fetches the jar (a URL and a target path), for tests.

    :raises MappingError: on a checksum mismatch or a failed installation.
    """
    tools_dir = Path(tools_dir or DEFAULT_TOOLS_DIR)
    tools_dir.mkdir(parents=True, exist_ok=True)

    jar = tools_dir / RMLMAPPER_JAR_NAME
    if jar.is_file() and _sha256(jar) == RMLMAPPER_SHA256:
        say(f"RMLMapper {RMLMAPPER_VERSION} is already installed")
    else:
        say(f"Downloading RMLMapper {RMLMAPPER_VERSION} (~190 MB) …")
        partial = jar.with_name(jar.name + ".part")
        try:
            (download or _download)(RMLMAPPER_URL, partial)
        except (OSError, http.client.HTTPException) as exc:  # URLError is an OSError
            partial.unlink(missing_ok=True)
            raise MappingError(
                f"RMLMapper could not be downloaded ({getattr(exc, 'reason', exc)}). "
                "Please check the internet connection and try again. "
                f"Address of the jar: {RMLMAPPER_URL}"
            ) from exc
        digest = _sha256(partial)
        if digest != RMLMAPPER_SHA256:
            partial.unlink(missing_ok=True)
            raise MappingError(
                f"The downloaded RMLMapper jar has the wrong checksum "
                f"({digest}, expected {RMLMAPPER_SHA256}). It was deleted. Please "
                "try again."
            )
        os.replace(partial, jar)
        say(f"Installed RMLMapper {RMLMAPPER_VERSION}, the checksum matches")

    npm = shutil.which("npm")
    if not npm:
        raise MappingError(
            "npm is not on the PATH. Install Node.js and run setup again."
        )
    say(f"Installing {YARRRML_PARSER_PACKAGE} and {GRAPHVIZ_PACKAGE} …")
    completed = subprocess.run(
        [npm, "install", "--prefix", str(tools_dir), "--ignore-scripts", "--no-audit",
         "--no-fund", YARRRML_PARSER_PACKAGE, GRAPHVIZ_PACKAGE],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise MappingError(
            "npm could not install yarrrml-parser and Graphviz: "
            f"{completed.stderr.strip()[-500:]}"
        )
    return find_tools(tools_dir)


def _download(url: str, target: Path) -> None:
    """Stream ``url`` into ``target``; the checksum is the caller's job."""
    with urllib.request.urlopen(url, context=_tls_context()) as response, open(
        target, "wb"
    ) as out:
        shutil.copyfileobj(response, out, length=1 << 20)


def _tls_context() -> ssl.SSLContext:
    """The interpreter's own CA certificates plus certifi's.

    Python from python.org on macOS brings an OpenSSL without any certificates
    until someone runs "Install Certificates.command", which few do. pip does
    not notice (it handles certificates itself); urllib fails with
    CERTIFICATE_VERIFY_FAILED, and on a fresh laptop the jar was never
    downloaded. certifi is what that command installs, and it is in the tool's
    environment anyway (streamlit needs requests, requests needs certifi).
    """
    context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:  # outside the tool's environment the defaults may do
        return context
    context.load_verify_locations(cafile=certifi.where())
    return context


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
