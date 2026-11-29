"""The functions that actually write to disk, the last step of the export.

The only target type is a local file. There are writers for the graph (Turtle
or N-Triples), the event log (CSV) and plain text (the report and the
vocabulary), plus a check that no two files of a run are the same. All writers
write to a scratch file first and then move it into place, so an interrupted
export leaves the previous file intact instead of a truncated one.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Callable, Optional, Sequence, Union
from urllib.parse import urljoin

import pandas as pd
from rdflib import Graph, URIRef
from rdflib.namespace import RDF
from rdflib.plugin import register
from rdflib.plugins.parsers.notation3 import join as n3_join
from rdflib.plugins.serializers.turtle import VERB, TurtleSerializer
from rdflib.serializer import Serializer

#: Suffix of the scratch file written before the atomic rename.
PARTIAL_SUFFIX = ".part"


class _Turtle(TurtleSerializer):
    """rdflib's Turtle serialiser without the prefix searches that cannot succeed.

    For every subject and object rdflib looks for a prefix. An IRI that ends
    in a name (``…/event/12/3/activity``) makes it record the IRI's namespace,
    and every later IRI is compared with all namespaces recorded so far: with
    a node per event that is one namespace per event, and the Turtle export of
    BPIC12_A with all four forms "Per event" took 544 s. A prefix can only be
    found when a bound namespace starts the IRI, so where none does the search
    is skipped. The output is byte for byte the same (tested). Prefixes rdflib
    binds itself while writing (for predicates) count from then on, as they do
    in rdflib.
    """

    def serialize(self, *args, **kwargs) -> None:
        """Serialise, with the bound namespaces known up front."""
        self._refresh_bound()
        self._generating: set = set()
        super().serialize(*args, **kwargs)

    def _refresh_bound(self) -> None:
        """Remember the store's namespaces: only they can start a prefixed IRI."""
        self._bound = tuple(str(namespace) for _, namespace in self.store.namespaces())

    def get_pname(self, uri, gen_prefix: bool = True):
        """Prefixed name for ``uri``, skipping the prefix search when no
        bound namespace starts the IRI."""
        if not gen_prefix:
            # str's own startswith: rdflib's turns a tuple into text
            if isinstance(uri, URIRef) and not str.startswith(uri, self._bound):
                return None
            return super().get_pname(uri, gen_prefix)
        result = super().get_pname(uri, gen_prefix)
        if uri not in self._generating:  # a new predicate may have bound a prefix
            self._generating.add(uri)
            self._refresh_bound()
        return result


register("elkg-turtle", Serializer, __name__, "_Turtle")


#: The kinds of instance IRI that get a prefix of their own in a file with
#: short IRIs: ``case:1001`` for ``<base>case/1001``. Their names carry no
#: ``/``, so a prefixed name is valid Turtle. Event and attribute-value IRIs
#: (``event/1001/0``, ``value/amount/20000``) do, and are written relative to
#: the base instead.
SHORT_PREFIXES: tuple[str, ...] = ("case", "activity", "resource", "timestamp")

#: The local part of a prefixed name this writer allows: a cautious subset of
#: Turtle's PN_LOCAL. Template values arrive percent-encoded, so letters,
#: digits, ``_ . -`` and ``%XX`` are all a name can hold; anything else keeps
#: the relative form. A prefixed name must not end in a dot.
_LOCAL_NAME = re.compile(r"(?:[A-Za-z0-9_]|%[0-9A-Fa-f]{2})(?:[A-Za-z0-9_.\-]|%[0-9A-Fa-f]{2})*")


class _ShortTurtle(_Turtle):
    """Turtle with short IRIs: prefixes where Turtle allows them, the rest
    relative to the base (``@base``).

    Only the text of the file changes. Every RDF parser expands prefixed
    names and relative IRIs to the full IRIs, so the graph read back is the
    same, triple for triple. Two things rdflib does not do right for this
    are done here: it writes ``@base`` but leaves the IRIs absolute, and its
    own resolver (``notation3.join``) gets a base ending in ``#`` wrong. A
    relative IRI is therefore written only where both rdflib's resolver and
    :func:`urllib.parse.urljoin` turn it back into the IRI; any other stays in
    full. The prefixes are known to this writer only, never bound in the
    graph, whose store would keep them.
    """

    def serialize(self, *args, base: Optional[str] = None, **kwargs) -> None:
        """Serialise with ``base`` as the instance base of the short IRIs."""
        self._instance_base = str(base)
        # A base ending in "#" has fragments as its relative form: @base names
        # the document, "<#event/1/0>" the fragment.
        self._fragments = self._instance_base.endswith("#")
        document = self._instance_base[:-1] if self._fragments else self._instance_base
        self._short = {
            kind: URIRef(self._instance_base + kind + "/") for kind in SHORT_PREFIXES
        }
        super().serialize(*args, base=document, **kwargs)

    def relativize(self, uri):
        """No blind cut: :meth:`label` decides which IRIs are written relative."""
        return uri

    def get_pname(self, uri, gen_prefix: bool = True):
        """``case:1001`` where an instance IRI lies under one of the short
        prefixes and its rest is a valid local name, else as rdflib would."""
        if isinstance(uri, URIRef):
            for prefix, namespace in self._short.items():
                if str.startswith(uri, namespace):
                    local = uri[len(namespace):]
                    if _LOCAL_NAME.fullmatch(local) and not local.endswith("."):
                        return f"{self.addNamespace(prefix, namespace)}:{local}"
                    break
        return super().get_pname(uri, gen_prefix)

    def label(self, node, position: int) -> str:
        """A prefixed name if there is one, else the IRI relative to the base
        where that reads back as the same IRI, else the full IRI."""
        if isinstance(node, URIRef) and node != RDF.nil and not (
            position is VERB and node in self.keywords
        ):
            name = self.get_pname(node, position == VERB)
            if name:
                return name
            relative = self._relative(str(node))
            if relative is not None:
                return f"<{relative}>"
        return super().label(node, position)

    def _relative(self, iri: str) -> Optional[str]:
        """``iri`` relative to the base, or ``None`` where it is not under the
        base or the short form would not resolve back to it."""
        if not iri.startswith(self._instance_base):
            return None
        rest = iri[len(self._instance_base):]
        relative = "#" + rest if self._fragments else rest
        # A first segment with ":" would read as a scheme, "./" and "../" are
        # resolved away: both resolvers must give the IRI back.
        if n3_join(self.base, relative) != iri or urljoin(self.base, relative) != iri:
            return None
        return relative


register("elkg-short-turtle", Serializer, __name__, "_ShortTurtle")


def serialize_to_file(
    graph: Graph, path: Path, *, format: str, short_iris: Optional[str] = None
) -> tuple[int, float]:
    """Serialise ``graph`` to ``path``; return ``(file_size_bytes, duration_s)``.

    ``path`` must be ready to write. rdflib parses ``str`` destinations as URLs,
    so a ``Path`` goes through untouched, and output is always UTF-8. By
    default IRIs are written in full. ``short_iris`` (the instance base, Turtle
    only) writes them short instead, with prefixes and ``@base`` (see
    :class:`_ShortTurtle`): the file is smaller, the graph read back the same.
    Either way the output is deterministic.

    :raises ValueError: ``short_iris`` is given for a format other than Turtle.
    """
    # Turtle deliberately gets no encoding argument: its serialiser ignores the
    # value but the call shape is what the byte-identical baseline was measured
    # with. N-Triples warns when it is None, so it is stated explicitly there.
    extra = {"encoding": "utf-8"} if format == "nt" else {}
    plugin = "elkg-turtle" if format == "turtle" else format
    if short_iris is not None:
        if format != "turtle":
            raise ValueError("Only Turtle can write short IRIs.")
        plugin, extra = "elkg-short-turtle", {"base": short_iris}
    return _write_atomically(
        path,
        lambda destination: graph.serialize(
            destination=destination, format=plugin, **extra
        ),
    )


def write_csv(df: pd.DataFrame, path: Path) -> tuple[int, float]:
    """Write ``df`` to ``path`` as UTF-8 CSV; return ``(file_size_bytes, duration_s)``.

    Used for the companion event log that accompanies an exported graph. The
    frame is written verbatim (same column names, same values, no index
    column), so the CSV documents exactly the table the triples were generated
    from. Adapting the column names to a downstream consumer is the caller's
    job (a ``df.rename(...)`` before the call), not this writer's.
    """
    return _write_atomically(
        path, lambda destination: df.to_csv(destination, index=False, encoding="utf-8")
    )


def write_text(text: str, path: Path) -> tuple[int, float]:
    """Write ``text`` to ``path`` as UTF-8; return ``(file_size_bytes, duration_s)``.

    Used for the Markdown graph report that can accompany an export. Goes
    through the same atomic path as the other writers so a failed run never
    leaves a truncated report next to a good graph.
    """
    return _write_atomically(
        path, lambda destination: destination.write_text(text, encoding="utf-8")
    )


def _write_atomically(path: Path, write: Callable[[Path], None]) -> tuple[int, float]:
    """Run ``write`` against a scratch file, then move it onto ``path``.

    Both writers stream straight into their destination and truncate it on
    open, so writing to ``path`` directly would destroy a previously good
    export the moment anything goes wrong mid-run: an interrupt, a full disk
    or a ``MemoryError`` on a multi-hundred-megabyte graph. Writing to a
    sibling ``.part`` file and moving it with :func:`os.replace` (atomic within
    a filesystem) means either the old file survives untouched or the new one
    is complete; a failed run leaves no half-written output behind.
    """
    start = time.perf_counter()
    partial = path.with_name(path.name + PARTIAL_SUFFIX)
    try:
        write(partial)
        os.replace(partial, path)
    except BaseException:  # includes KeyboardInterrupt/MemoryError, the point
        _discard(partial)
        raise
    duration = time.perf_counter() - start
    return path.stat().st_size, duration


def _discard(path: Path) -> None:
    """Best-effort removal of a scratch file; never masks the original error."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def clashing_files(
    named: Sequence[tuple[str, Optional[Union[str, Path]]]],
) -> list[tuple[str, str, Path]]:
    """Which of the files a run reads or writes would be one and the same.

    ``named`` lists ``(label, path)`` for the log that is read and every file
    that is written; ``None`` paths are skipped. Every writer replaces an
    existing file, so a companion file named like the source CSV replaced the
    log itself (``log.csv`` beside ``log.ttl``), and a graph named
    ``vocab.ttl`` was replaced by the ontology. Returns ``(label, label, path)``
    for each pair that meets; paths are compared resolved and without case,
    because macOS and Windows treat ``Log.csv`` and ``log.csv`` as one file.
    """
    seen: dict[str, tuple[str, Path]] = {}
    clashes = []
    for label, path in named:
        if path is None or str(path) == "":
            continue
        resolved = Path(path).expanduser().resolve()
        key = str(resolved).casefold()
        if key in seen:
            clashes.append((seen[key][0], label, resolved))
        else:
            seen[key] = (label, resolved)
    return clashes
