"""Export module: write the mapped graph to a file.

The target is a local Turtle or N-Triples file, named in the call or in the
:class:`ExportConfig`, where the argument wins. Besides the graph this module
can write the companion CSV, the vocabulary and a structural report, so a run
leaves behind everything needed to understand it. For a graph that does not
fit into memory, :func:`export_streamed` maps and writes in one go, as
N-Triples.
"""

from __future__ import annotations

from .model import (
    SERIALIZATION_SUFFIXES,
    SUPPORTED_FORMATS,
    ExportConfig,
    ExportError,
    ExportResult,
    LogExportResult,
)
from .pipeline import (
    export_graph,
    export_log,
    export_ontology,
    export_report,
    export_streamed,
)
from .report import (
    SchemaCounts,
    case_graph_dot,
    connections_dot,
    file_report,
    forms_dot,
    graph_report,
    preprocessing_report,
    sample_case_turtle,
    schema_dot,
)

__all__ = [
    # pipeline
    "export_graph",
    "export_streamed",
    "export_log",
    "export_report",
    "export_ontology",
    "graph_report",
    "file_report",
    "preprocessing_report",
    "sample_case_turtle",
    "case_graph_dot",
    "schema_dot",
    "forms_dot",
    "connections_dot",
    "SchemaCounts",
    # model
    "ExportConfig",
    "ExportResult",
    "LogExportResult",
    "ExportError",
    "SUPPORTED_FORMATS",
    "SERIALIZATION_SUFFIXES",
]
