"""Automated mapping: event log to RDF via generated YARRRML and RMLMapper.

:func:`generate_default_mapping` reads the frame and writes a complete YARRRML
mapping; :func:`map_log` executes it with yarrrml-parser and RMLMapper and
returns the graph. Nobody has to write or read YARRRML: the settings that shape
the graph are its building blocks (:class:`GraphOptions`, with the presets in
:data:`PRESETS`) and the columns, and :func:`preview_graph` shows their effect
on one example case before the full run. The optional extras estimate a run's
cost and add provenance metadata. For a log whose graph does not fit into
memory, :func:`stream_log` runs the same chain and writes the graph straight
to a sorted N-Triples file.
"""

from __future__ import annotations

from .estimate import BYTES_PER_TRIPLE, MappingEstimate, estimate_triples
from .model import MappingError
from .options import (
    ATTRIBUTE_LEVELS,
    DEFAULT_OPTIONS,
    DEFAULT_VARIANT,
    GRAPH_VARIANTS,
    LEVELS,
    PRESETS,
    GraphOptions,
    Level,
)
from .preview import DEFAULT_PREVIEW_EVENTS, ExampleCase, preview_frame, preview_graph, typical_cases
from .provenance import ELKG_AGENT, add_provenance, source_checksum
from .rml import BLOCK_ADDITIONS, MappingResult, map_log
from .stream import StreamResult, stream_log
from .table import build_table, safe_name
from .tools import MappingTools, find_tools, install_tools, tools_available
from .vocabulary import DEFAULT_BASE, DEFAULT_PREFIXES, DEFAULT_VOCAB, ELKG
from .yarrrml import (
    Document,
    check_document,
    dump_yarrrml,
    generate_default_mapping,
    load_yarrrml,
)

__all__ = [
    # generator
    "generate_default_mapping",
    "GraphOptions",
    "PRESETS",
    "DEFAULT_OPTIONS",
    "LEVELS",
    "ATTRIBUTE_LEVELS",
    "Level",
    "GRAPH_VARIANTS",
    "DEFAULT_VARIANT",
    "Document",
    "dump_yarrrml",
    "load_yarrrml",
    "check_document",
    # table
    "build_table",
    "safe_name",
    # execution
    "map_log",
    "MappingResult",
    "BLOCK_ADDITIONS",
    "stream_log",
    "StreamResult",
    "MappingTools",
    "find_tools",
    "install_tools",
    "tools_available",
    # preview
    "preview_graph",
    "preview_frame",
    "typical_cases",
    "ExampleCase",
    "DEFAULT_PREVIEW_EVENTS",
    # estimate
    "estimate_triples",
    "MappingEstimate",
    "BYTES_PER_TRIPLE",
    # provenance
    "add_provenance",
    "source_checksum",
    "ELKG_AGENT",
    # errors and vocabulary
    "MappingError",
    "ELKG",
    "DEFAULT_BASE",
    "DEFAULT_VOCAB",
    "DEFAULT_PREFIXES",
]
