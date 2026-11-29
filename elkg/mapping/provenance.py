"""Adds a handful of triples saying where a graph came from.

Source file with its hash, the settings used, the tool version and the time of
the run, so a ``.ttl`` on its own says how to reproduce it. Built from PROV-O
and Dublin Core only, so it adds nothing to the ELKG vocabulary, and opt-in, so
output stays byte-identical without it. Nothing here reads the event data. It
runs on the finished graph, between mapping and export.
"""

from __future__ import annotations

import hashlib
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, PROV, RDF, XSD

import elkg

from .tools import RMLMAPPER_VERSION, YARRRML_PARSER_VERSION

#: Bytes hashed per read when fingerprinting the source file.
_HASH_CHUNK = 1024 * 1024

#: Stable identifier of the tool itself (not a resolvable URL by design, because
#: it names the software, it does not point at a download).
ELKG_AGENT = URIRef("https://github.com/elkg/elkg#tool")

_PREFIXES = {"prov": PROV, "dcterms": DCTERMS}


def source_checksum(path: Union[str, Path]) -> Optional[str]:
    """SHA-256 of a file as a ``sha256:<hex>`` string, or ``None`` if unreadable.

    Streamed in chunks: source logs run to hundreds of megabytes and there is
    no reason to hold one in memory just to fingerprint it.
    """
    path = Path(path)
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(_HASH_CHUNK), b""):
                digest.update(chunk)
    except OSError:
        return None
    return f"sha256:{digest.hexdigest()}"


def add_provenance(
    graph: Graph,
    *,
    base: str,
    source: Optional[Union[str, Path]] = None,
    variant: Optional[str] = None,
    settings: Optional[str] = None,
    started_at: Optional[datetime] = None,
    checksum: Optional[str] = None,
) -> int:
    """Describe how ``graph`` was produced; return the number of triples added.

    ``base`` is the namespace for the dataset and run subjects. ``source`` is
    the input log, of which only name and hash are recorded. ``variant`` (the
    preset or option description) is stored as the run's ``dcterms:type``.
    ``settings`` is stored verbatim as a comment: parsing it back is not a
    promise this tool makes. ``started_at`` defaults to the time of the call.
    ``checksum`` skips re-hashing a large file.
    """
    for prefix, namespace in _PREFIXES.items():
        graph.bind(prefix, namespace, override=False)
    ns = Namespace(base)
    dataset = ns["dataset"]
    run = ns["run"]
    ended = datetime.now(timezone.utc)
    started = started_at or ended

    triples: list[tuple] = [
        (dataset, RDF.type, PROV.Entity),
        (dataset, PROV.wasGeneratedBy, run),
        (run, RDF.type, PROV.Activity),
        (run, PROV.startedAtTime, Literal(started.isoformat(), datatype=XSD.dateTime)),
        (run, PROV.endedAtTime, Literal(ended.isoformat(), datatype=XSD.dateTime)),
        (run, PROV.wasAssociatedWith, ELKG_AGENT),
        (ELKG_AGENT, RDF.type, PROV.SoftwareAgent),
        (ELKG_AGENT, DCTERMS.title, Literal("elkg: Event Log Knowledge Graph Construction")),
        (ELKG_AGENT, DCTERMS.hasVersion, Literal(elkg.__version__)),
        (
            ELKG_AGENT,
            DCTERMS.requires,
            Literal(f"Python {platform.python_version()}"),
        ),
        # The graph itself is built by these two, so they belong to the recipe.
        (ELKG_AGENT, DCTERMS.requires, Literal(f"RMLMapper {RMLMAPPER_VERSION}")),
        (ELKG_AGENT, DCTERMS.requires, Literal(f"yarrrml-parser {YARRRML_PARSER_VERSION}")),
    ]

    if source is not None:
        source_path = Path(source)
        entity = ns[f"source/{_slug(source_path.name)}"]
        digest = checksum if checksum is not None else source_checksum(source_path)
        triples += [
            (entity, RDF.type, PROV.Entity),
            (entity, DCTERMS.title, Literal(source_path.name)),
            (run, PROV.used, entity),
            (dataset, PROV.wasDerivedFrom, entity),
        ]
        if digest is not None:
            triples.append((entity, DCTERMS.identifier, Literal(digest)))

    if variant is not None:
        triples.append((run, DCTERMS.type, Literal(variant)))
    if settings is not None:
        triples.append((run, DCTERMS.description, Literal(settings)))

    for triple in triples:
        graph.add(triple)
    return len(triples)


def _slug(name: str) -> str:
    """A conservative IRI path segment for a file name."""
    from .yarrrml import encode_iri_component

    return encode_iri_component(name)
