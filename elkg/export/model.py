"""The types the export module passes around.

:class:`ExportConfig` holds the knobs (path, format, overwrite policy), the
result classes carry what was written plus an action log for the GUI, and
:class:`ExportError` is the one error type callers have to catch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from elkg.text import byte_size, count, seconds

#: RDF serialisation formats the export module accepts. Turtle is the readable
#: default; N-Triples is the escape hatch for large graphs: one triple per line,
#: no prefix bookkeeping and no whole-graph grouping, so it writes several times
#: faster and streams into line-oriented tooling.
SUPPORTED_FORMATS: tuple[str, ...] = ("turtle", "nt")

#: File extension per serialisation, for callers deriving an output path.
SERIALIZATION_SUFFIXES: dict[str, str] = {"turtle": ".ttl", "nt": ".nt"}


class ExportError(ValueError):
    """Raised when a graph cannot be exported.

    Mirrors :class:`elkg.mapping.MappingError`: always carries an actionable
    message (offending path/format/target plus what would have been valid).
    """


@dataclass
class ExportConfig:
    """All knobs for an export run. Defaults are safe for a GUI-driven run."""

    # Target resolution (see export_graph for the precedence rules)
    path: Optional[Union[str, Path]] = None
    format: Optional[str] = None  # None = not explicitly set -> Turtle
    #: The instance base IRI under which to write short IRIs: prefixes such as
    #: ``case:1001`` and the rest relative to ``@base``. Turtle only; the graph
    #: read back is the same. None = every IRI in full.
    short_iris: Optional[str] = None

    # Filesystem policy (Streamlit re-runs scripts, so re-exports must not fail)
    overwrite: bool = True
    make_parents: bool = True


@dataclass
class ExportResult:
    """Output of :func:`elkg.export.export_graph`."""

    path: Path  # resolved absolute path that was written
    format: str
    n_triples: int
    file_size_bytes: int
    duration_s: float  # wall-clock time of the serialisation step only
    actions_log: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """A short multi-line summary suitable for logging or the GUI."""
        lines = ["Steps performed:"]
        lines += [f"  - {action}" for action in self.actions_log]
        lines.append(
            f"Result: {count(self.n_triples)} triples → {self.path} "
            f"({byte_size(self.file_size_bytes)}, {self.format}) "
            f"in {seconds(self.duration_s)}"
        )
        return "\n".join(lines)


@dataclass
class LogExportResult:
    """Output of :func:`elkg.export.export_log` (the companion event log)."""

    path: Path  # resolved absolute path that was written
    n_events: int
    n_cases: int
    file_size_bytes: int
    duration_s: float  # wall-clock time of the write step only
    actions_log: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """A short multi-line summary suitable for logging or the GUI."""
        lines = ["Steps performed:"]
        lines += [f"  - {action}" for action in self.actions_log]
        lines.append(
            f"Result: {count(self.n_events)} events / {count(self.n_cases)} cases → "
            f"{self.path} ({byte_size(self.file_size_bytes)}) in "
            f"{seconds(self.duration_s)}"
        )
        return "\n".join(lines)
