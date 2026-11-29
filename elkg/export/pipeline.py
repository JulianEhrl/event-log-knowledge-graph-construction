"""End-to-end export: from a graph in memory to a file on disk.

Works out where to write (argument before config), enforces the filesystem
policy, calls the writer, and returns a result with an action log. The sibling
functions do the same for the companion CSV, the vocabulary and the structural
report.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import pandas as pd
from rdflib import Graph

from elkg.mapping.rml import MappingResult
from elkg.mapping.stream import StreamResult, stream_log
from elkg.mapping.vocabulary import VOCAB_PATH
from elkg.preprocessing import PreprocessingResult
from elkg.preprocessing.schema import CASE_COLUMN
from elkg.text import byte_size, count, seconds

from .model import (
    SUPPORTED_FORMATS,
    ExportConfig,
    ExportError,
    ExportResult,
    LogExportResult,
)
from .report import checks_markdown, file_report, graph_report
from .targets import SHORT_PREFIXES, _write_atomically, serialize_to_file, write_csv, write_text

_DEFAULT_FORMAT = "turtle"


def export_graph(
    source: Union[Graph, MappingResult],
    target: Optional[Union[str, Path]] = None,
    *,
    config: Optional[ExportConfig] = None,
) -> ExportResult:
    """Serialise an RDF graph to a local Turtle or N-Triples file.

    ``source`` is a graph or a :class:`MappingResult`. Precedence per field:

    * path:   ``target`` > ``config.path``
    * format: ``config.format`` > ``"turtle"``

    Where the graph goes is a setting of the export, not part of the mapping:
    a YARRRML ``targets`` block would make RMLMapper write the file itself,
    bypassing the report, the provenance and the vocabulary written here.

    :raises ExportError: no target, unsupported format, or a filesystem problem.
    """
    config = config or ExportConfig()
    actions: list[str] = []

    graph = source.graph if isinstance(source, MappingResult) else source

    # 1. Resolve the target path -------------------------------------------
    target_type = "localfile"
    if target is not None:
        raw_path, origin = target, "from the call"
    elif config.path is not None:
        raw_path, origin = config.path, "from ExportConfig"
    else:
        raise ExportError(
            "No output target given. Pass a path "
            "(export_graph(result, 'graph.ttl')) or set ExportConfig(path=...)."
        )

    # 2. Resolve the format ---------------------------------------------------
    format = config.format if config.format is not None else _DEFAULT_FORMAT
    if format not in SUPPORTED_FORMATS:
        raise ExportError(
            f"Unsupported output format {format!r}. Supported: "
            f"{sorted(SUPPORTED_FORMATS)}"
        )

    if config.short_iris is not None and format != "turtle":
        raise ExportError(
            "Short IRIs are a Turtle feature: N-Triples writes every IRI in full. "
            "Write Turtle, or leave short IRIs off."
        )

    path = Path(raw_path).expanduser()
    actions.append(f"Resolved the target '{path}' ({format}, {origin})")

    # 3. Filesystem policy ----------------------------------------------------
    replaced = _prepare_destination(path, config, actions, example="graph.ttl")

    # 4. Write ---------------------------------------------------------------
    if target_type == "localfile":
        size, duration = _guarded_write(
            path,
            lambda: serialize_to_file(graph, path, format=format, short_iris=config.short_iris),
        )
    else:  # future target types (e.g. a SPARQL endpoint) dispatch here
        raise ExportError(
            f"Unsupported target type {target_type!r}. Supported: "
            "['localfile']"
        )
    note = " (replaced the existing file)" if replaced else ""
    actions.append(
        f"Wrote {count(len(graph))} triples to {path} ({format}, "
        f"{byte_size(size)}) in {seconds(duration)}{note}"
    )
    if config.short_iris is not None:
        actions.append(
            "Wrote short IRIs: the prefixes "
            + ", ".join(f"{prefix}:" for prefix in SHORT_PREFIXES)
            + f" and the rest relative to the base {config.short_iris} (@base)"
        )

    return ExportResult(
        path=path.resolve(),
        format=format,
        n_triples=len(graph),
        file_size_bytes=size,
        duration_s=duration,
        actions_log=actions,
    )


def export_streamed(
    df: pd.DataFrame,
    mapping: Union[dict, str, Path],
    target: Optional[Union[str, Path]] = None,
    *,
    config: Optional[ExportConfig] = None,
    **stream_args,
) -> tuple[StreamResult, ExportResult]:
    """Map ``df`` and write the graph straight to an N-Triples file.

    The counterpart of :func:`~elkg.mapping.map_log` plus :func:`export_graph`
    for a log whose graph does not fit into memory: the same chain up to
    RMLMapper, then :func:`~elkg.mapping.stream_log` sorts and merges the
    blocks into the file. The file holds the lines :func:`export_graph` writes
    with format ``nt``, sorted; a target ending in ``.gz`` (``graph.nt.gz``)
    is gzip-compressed. Target resolution, filesystem policy and the atomic
    replace are those of :func:`export_graph`; ``stream_args`` go to
    :func:`~elkg.mapping.stream_log`.

    :raises ExportError: no target, a format other than N-Triples, or a
        filesystem problem (a full disk included).
    :raises MappingError: as :func:`~elkg.mapping.stream_log`.
    """
    config = config or ExportConfig()
    actions: list[str] = []

    if target is not None:
        raw_path, origin = target, "from the call"
    elif config.path is not None:
        raw_path, origin = config.path, "from ExportConfig"
    else:
        raise ExportError(
            "No output target given. Pass a path "
            "(export_streamed(df, mapping, 'graph.nt')) or set "
            "ExportConfig(path=...)."
        )
    format = config.format if config.format is not None else "nt"
    if format != "nt":
        raise ExportError(
            f"Streaming writes N-Triples (nt), not {format!r}: Turtle groups and "
            "abbreviates across the whole graph, which this path never holds in "
            "memory. For Turtle, use map_log and export_graph."
        )

    path = Path(raw_path).expanduser()
    compress = path.name.lower().endswith(".gz")
    kind = "nt, gzip" if compress else "nt"
    actions.append(f"Resolved the target '{path}' ({kind}, {origin})")
    replaced = _prepare_destination(path, config, actions, example="graph.nt")

    # Not through _guarded_write: it reports every ValueError as an invalid
    # path, and a MappingError is a ValueError.
    results: list[StreamResult] = []

    def write(destination: Path) -> None:
        """Stream the graph to ``destination`` and keep the result."""
        results.append(stream_log(df, mapping, destination, compress=compress, **stream_args))

    try:
        size, duration = _write_atomically(path, write)
    except OSError as exc:
        raise ExportError(f"Cannot write {path}: {exc}") from exc
    result = results[0]
    note = " (replaced the existing file)" if replaced else ""
    actions.append(
        f"Wrote {count(result.n_triples)} triples to {path} ({kind}, "
        f"{byte_size(size)}), mapping included, in {seconds(duration)}{note}"
    )
    return result, ExportResult(
        path=path.resolve(),
        format="nt",
        n_triples=result.n_triples,
        file_size_bytes=size,
        duration_s=duration,
        actions_log=actions,
    )


def export_log(
    df: pd.DataFrame,
    target: Optional[Union[str, Path]] = None,
    *,
    config: Optional[ExportConfig] = None,
) -> LogExportResult:
    """Write the preprocessed event log next to its graph as a CSV.

    A ``.ttl`` alone does not say which table produced it, and consumers often
    need the tabular log too (train/test splits, cross-checks). Written
    verbatim, so the pair is self-documenting.

    Headers are not adapted to any consumer; pass a renamed frame instead:
    ``export_log(df.rename(columns={CASE_COLUMN: "caseID"}), "log.csv")``.

    :raises ExportError: no resolvable target, or a filesystem problem.
    """
    config = config or ExportConfig()
    actions: list[str] = []

    if target is not None:
        raw_path, origin = target, "from the call"
    elif config.path is not None:
        raw_path, origin = config.path, "from ExportConfig"
    else:
        raise ExportError(
            "No target given for the event log. Pass a path "
            "(export_log(df, 'log.csv')) or set ExportConfig(path=...)."
        )

    path = Path(raw_path).expanduser()
    actions.append(f"Resolved the target of the event log '{path}' (csv, {origin})")
    replaced = _prepare_destination(path, config, actions, example="log.csv")

    size, duration = _guarded_write(path, lambda: write_csv(df, path))

    n_events = len(df)
    n_cases = int(df[CASE_COLUMN].nunique(dropna=True)) if CASE_COLUMN in df else 0
    note = " (replaced the existing file)" if replaced else ""
    actions.append(
        f"Wrote {count(n_events)} events / {df.shape[1]} columns to {path} "
        f"({byte_size(size)}) in {seconds(duration)}{note}"
    )

    return LogExportResult(
        path=path.resolve(),
        n_events=n_events,
        n_cases=n_cases,
        file_size_bytes=size,
        duration_s=duration,
        actions_log=actions,
    )


def export_report(
    source: Union[Graph, MappingResult, str, Path],
    target: Union[str, Path],
    *,
    config: Optional[ExportConfig] = None,
    title: Optional[str] = None,
    preprocessing: Optional[PreprocessingResult] = None,
    command: Optional[str] = None,
    checks: Sequence = (),
) -> Path:
    """Write a Markdown structural report of ``source`` next to its graph.

    Derived from the graph, so the numbers in a write-up cannot drift from the
    numbers in the file. With ``preprocessing`` it also says what the
    preprocessing did (see :func:`~elkg.export.report.preprocessing_report`).
    ``source`` may also be the path of a file written by
    :func:`export_streamed`, which is then read line by line
    (:func:`~elkg.export.report.file_report`). With ``checks``
    (:func:`~elkg.export.report.graph_checks`) it shows the check of the graph
    against the log. With ``command``, the report ends with it: the command
    line that repeats the run. Returns the resolved path.

    :raises ExportError: on a filesystem problem.
    """
    config = config or ExportConfig()
    path = Path(target).expanduser()
    _prepare_destination(path, config, [], example="graph.md")
    if isinstance(source, (str, Path)):
        try:
            text = file_report(source, title=title, preprocessing=preprocessing)
        except OSError as exc:
            raise ExportError(f"Cannot read {source}: {exc}") from exc
    else:
        graph = source.graph if isinstance(source, MappingResult) else source
        text = graph_report(graph, title=title, preprocessing=preprocessing)
    if checks:
        text = text.rstrip("\n") + "\n\n" + checks_markdown(checks)
    if command:
        text = (
            text.rstrip("\n")
            + "\n\n## Repeat on the command line\n\n"
            + "In the tool's folder, with its Python environment:\n\n"
            + f"```bash\n{command}\n```\n"
        )
    _guarded_write(path, lambda: write_text(text, path))
    return path.resolve()


def export_ontology(
    target: Union[str, Path], *, config: Optional[ExportConfig] = None
) -> Path:
    """Write the ELKG vocabulary (:file:`vocab.ttl`) to ``target``.

    Whoever receives a ``.ttl`` has no other way to look up what
    ``elkg:hasAttributeValue`` means. Beside an export, never merged into one:
    ``owl:Class`` and ``rdfs:domain`` would become nodes with hundreds of
    thousands of incoming edges and skew every random walk.

    :raises ExportError: on a filesystem problem.
    """
    config = config or ExportConfig()
    path = Path(target).expanduser()
    _prepare_destination(path, config, [], example="vocab.ttl")
    text = VOCAB_PATH.read_text(encoding="utf-8")
    _guarded_write(path, lambda: write_text(text, path))
    return path.resolve()


def _prepare_destination(
    path: Path, config: ExportConfig, actions: list[str], *, example: str
) -> bool:
    """Enforce the filesystem policy; return whether an existing file is replaced.

    ``example`` is only used to make the "that is a directory" message concrete.
    """
    if path.is_dir():
        raise ExportError(
            f"{path} is a directory, not a file. Give a file path such as "
            f"{path / example}"
        )
    replaced = path.exists()
    if replaced and not config.overwrite:
        raise ExportError(
            f"The file {path} already exists. Set ExportConfig(overwrite=True) "
            "or choose another path."
        )
    parent = path.parent
    if not parent.exists():
        if not config.make_parents:
            raise ExportError(
                f"The parent directory {parent} does not exist. Create it or set "
                "ExportConfig(make_parents=True)."
            )
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ExportError(
                f"Cannot create the directory {parent}: {exc}"
            ) from exc
        actions.append(f"Created the parent directory {parent}")
    return replaced


def _guarded_write(path: Path, write) -> tuple[int, float]:
    """Run a writer, turning filesystem failures into :class:`ExportError`.

    A read-only directory, a parent that is a file or a full disk only fail at
    write time. Without this the GUI would show a traceback.
    """
    try:
        return write()
    except OSError as exc:
        raise ExportError(f"Cannot write {path}: {exc}") from exc
    except ValueError as exc:  # e.g. embedded null byte in the path
        raise ExportError(f"Invalid output path {path!r}: {exc}") from exc
