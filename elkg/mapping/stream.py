"""Runs the same mapping as :func:`~elkg.mapping.rml.map_log` without holding the graph.

:func:`map_log` reads every RMLMapper block into one rdflib graph, about 1 KB
per triple, so logs like BPI 2017 or 2019 (some 22 million triples each) do
not fit into 8 GB. This path keeps everything up to and including RMLMapper
as it is: the same table, YARRRML, RML, blocks and runs, through the same
functions. Only the way the blocks are joined differs. Each block's output is
read with the same parser and the same ``xsd:string`` restoration as in
:func:`map_log` (:class:`~elkg.mapping.rml._Sink`), turned into N-Triples
lines by the function rdflib's own N-Triples serialiser writes them with,
and sorted. At the end all blocks are merged and every line is kept once.

A graph is a set and the mapping creates no blank nodes, so sorting and
skipping duplicates forms exactly the union the in-memory graph forms. The
file therefore holds, byte for byte, the lines of the main path's N-Triples
export, in the order ``LC_ALL=C sort -u`` puts them in; the tests check that.
Only N-Triples can be written this way: Turtle groups and abbreviates across
the whole graph. The file can be gzip-compressed on the way out, which keeps
it far below the size of the Turtle file (BPI 2012: 18.7 MB against 221.7 MB).
"""

from __future__ import annotations

import gzip
import heapq
import os
import shutil
import tempfile
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Union

import pandas as pd
from rdflib import Graph
from rdflib.plugins.parsers.ntriples import W3CNTriplesParser
from rdflib.plugins.serializers.nt import _nt_row

from . import rml
from elkg.text import count, decimal, plural, seconds

from .rml import BLOCK_ADDITIONS, MISSING_VALUES_NOTE
from .table import build_table, date_notes, safe_name
from .tools import RMLMAPPER_VERSION, YARRRML_PARSER_VERSION, MappingTools, find_tools
from .vocabulary import DEFAULT_BASE
from .yarrrml import (
    BASE_PREFIX,
    TABLE_FILE,
    Document,
    additions_per_row,
    check_document,
    load_yarrrml,
    referenced_columns,
)

#: Steps reported to a progress callback, in order (as in :data:`rml.PHASES`,
#: with merging in place of reading).
PHASES = ("table", "yarrrml-parser", "RMLMapper", "merging")

#: Files merged at once. More sorted blocks are merged in several passes, since
#: a macOS terminal often allows only 256 open files and BPI 2019 needs ~170
#: blocks.
MERGE_FAN_IN = 64

#: gzip level of a compressed file, the default of the ``gzip`` command.
GZIP_LEVEL = 6

_BUFFER = 1 << 20


@dataclass
class StreamResult:
    """Output of :func:`stream_log`; the graph itself is the file it wrote.

    ``n_written`` counts the lines RMLMapper wrote, ``n_triples`` the lines of
    the file, each triple once (the extra triples included).
    """

    n_triples: int
    n_written: int = 0
    #: How many RMLMapper runs the table was split into.
    n_blocks: int = 0
    #: Empty cells per referenced log column: values that produced no triple.
    empty_cells: dict[str, int] = field(default_factory=dict)
    #: Seconds per phase: as in :data:`PHASES`, plus ``sorting``, the reading
    #: and sorting of each block's output right after its RMLMapper run.
    durations: dict[str, float] = field(default_factory=dict)
    #: Size of the sorted block files before merging: the disk this run needs
    #: besides the result.
    intermediate_bytes: int = 0
    actions_log: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """A short multi-line summary suitable for logging."""
        lines = ["Steps performed:"]
        lines += [f"  - {action}" for action in self.actions_log]
        missing = sum(self.empty_cells.values())
        lines.append(
            f"Result: {count(self.n_written)} triples written by RMLMapper → "
            f"{count(self.n_triples)} unique triples in the file "
            f"({count(missing)} missing values gave no triple)"
        )
        return "\n".join(lines)


#: Prefix of the scratch folders in which a streaming run keeps its parts.
SCRATCH_PREFIX = "elkg-stream-"

#: The file in a scratch folder that names the process using it.
OWNER_FILE = "owner.pid"

#: A scratch folder whose owner cannot be checked is kept this long: written by
#: an older version (no owner file), or on Windows, where ``os.kill(pid, 0)``
#: would stop the process instead of looking for it.
LEFTOVER_AGE_S = 24 * 3600


def remove_leftovers(base: Path, *, now: Optional[float] = None) -> tuple[int, int]:
    """Remove the scratch folders that stopped streaming runs left in ``base``.

    A run cleans up after itself, also after an error. Only a hard stop (power,
    ``kill``, a Mac going to sleep for good) leaves its parts behind, and on a
    large log that is gigabytes nobody sees. A folder goes when the process
    named in it no longer runs, or, where that cannot be checked, when it has
    not changed for :data:`LEFTOVER_AGE_S`. A folder of a running process,
    another run in this process included, always stays.

    :returns: ``(folders removed, bytes freed)``.
    """
    now = time.time() if now is None else now
    folders, freed = 0, 0
    try:
        candidates = [p for p in base.glob(f"{SCRATCH_PREFIX}*") if p.is_dir()]
    except OSError:
        return 0, 0
    for folder in candidates:
        try:
            if not _left_behind(folder, now):
                continue
            size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
        except OSError:
            continue
        shutil.rmtree(folder, ignore_errors=True)
        if not folder.exists():
            folders, freed = folders + 1, freed + size
    return folders, freed


def _left_behind(folder: Path, now: float) -> bool:
    """True when no running process uses ``folder`` any more."""
    owner = folder / OWNER_FILE
    if owner.is_file() and os.name != "nt":
        try:
            pid = int(owner.read_text(encoding="utf-8").strip())
        except ValueError:
            pid = None
        if pid is not None:
            return not _running(pid)
    return now - folder.stat().st_mtime > LEFTOVER_AGE_S


def _running(pid: int) -> bool:
    """Whether a process with this id runs (POSIX only, see :data:`LEFTOVER_AGE_S`)."""
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # runs, under another user
    except OSError:
        return True
    return True


def stream_log(
    df: pd.DataFrame,
    mapping: Union[Document, str, Path],
    destination: Union[str, Path],
    *,
    tools: Optional[MappingTools] = None,
    progress: Optional[Callable[[int, int, str], None]] = None,
    block_additions: int = BLOCK_ADDITIONS,
    keep_files: Optional[Path] = None,
    extra: Optional[Callable[[], Graph]] = None,
    compress: bool = False,
) -> StreamResult:
    """Map a preprocessed event log with RMLMapper straight into an N-Triples file.

    Takes the arguments of :func:`~elkg.mapping.rml.map_log` (all but
    ``types_from``), plus:

    :param destination: the file to write, sorted and each triple once. It is
        written directly; :func:`elkg.export.export_streamed` adds the target
        resolution and the atomic replace of an export.
    :param extra: called once after the last RMLMapper block; its triples go
        into the file as they are, without the ``xsd:string`` restoration, as
        the provenance triples :func:`~elkg.mapping.add_provenance` adds to the
        graph of :func:`map_log` after reading.
    :param compress: write the file gzip-compressed (:data:`GZIP_LEVEL`). Only
        the file is; the sorted blocks on the way stay plain. Decompressed, it
        holds the same bytes as without.
    :raises MappingError: if the mapping does not fit the log, a tool is
        missing, or a tool fails.
    """
    document = mapping if isinstance(mapping, dict) else load_yarrrml(mapping)
    check_document(document, df)
    destination = Path(destination)
    actions = [
        f"Checked the mapping ({len(document['mappings'])} mappings) against the "
        f"event log ({count(len(df))} rows, {df.shape[1]} columns)"
    ]
    if df.empty:
        actions.append("The input table is empty, and so is the graph")
        rows = sorted({_nt_row(triple).encode() for triple in extra()}) if extra else []
        _write_lines(rows, destination, compress=compress)
        return StreamResult(n_triples=len(rows), actions_log=actions)
    tools = tools or find_tools()
    durations: dict[str, float] = {}
    total = [len(PHASES)]
    done = [0]

    def step(label: str) -> None:
        """Report progress under ``label``, if a callback was given."""
        if progress is not None:
            progress(done[0], total[0], label)

    step("starting")
    base = Path(tempfile.gettempdir())
    folders, freed = remove_leftovers(base)
    if folders:
        actions.append(
            f"Removed {plural(folders, 'folder')} ({decimal(freed / 1e9)} GB) "
            f"that stopped streaming runs had left in {base}"
        )
    with tempfile.TemporaryDirectory(prefix=SCRATCH_PREFIX) as scratch:
        (Path(scratch) / OWNER_FILE).write_text(str(os.getpid()), encoding="utf-8")
        work = Path(keep_files) if keep_files is not None else Path(scratch)
        work.mkdir(parents=True, exist_ok=True)

        started = time.perf_counter()
        names = referenced_columns(document)
        table = build_table(df, names)
        durations["table"] = time.perf_counter() - started
        derived = [n for n in names if n.startswith("__")]
        actions.append(
            f"Built the table for RMLMapper: {count(len(table))} rows, "
            f"{table.shape[1]} columns ({len(derived)} derived: "
            f"{', '.join(derived) or 'none'}) in {seconds(durations['table'])}"
        )
        actions.extend(date_notes(df, names))
        empty = {n: int(table[n].isna().sum()) for n in names if not n.startswith("__")}
        done[0] += 1
        step("table")

        table_path = work / TABLE_FILE
        started = time.perf_counter()
        rules = rml.convert_rules(document, table_path, work, tools=tools)
        durations["yarrrml-parser"] = time.perf_counter() - started
        actions.append(
            f"yarrrml-parser {YARRRML_PARSER_VERSION} translated the YARRRML into "
            f"RML in {seconds(durations['yarrrml-parser'])}"
        )
        done[0] += 1
        step("yarrrml-parser")

        per_row = additions_per_row(document)
        blocks = rml.plan_blocks(table, max(1, block_additions // max(1, per_row)))
        total[0] = len(PHASES) - 1 + len(blocks)
        base = document.get("prefixes", {}).get(BASE_PREFIX, DEFAULT_BASE)
        chunks: list[Path] = []
        written = restored = 0
        sorting = 0.0
        started = time.perf_counter()
        pending = list(blocks)
        cap = None
        while pending:
            rows, more = rml.take_block(pending, cap)
            total[0] += more
            rml.write_table(table.iloc[rows], table_path)
            output = work / f"output_{len(chunks)}.nq"
            try:
                rml.execute_rules(rules, output, base=base, tools=tools)
            except rml.RMLMapperMemoryError:
                if len(rows) < 2:
                    raise
                cap = rml.halve(rows, pending, actions)
                total[0] += 1
                continue
            sort_started = time.perf_counter()
            chunk = work / f"sorted_{len(chunks)}.nt"
            lines, fixed = sort_block(output, chunk)
            written += lines
            restored += fixed
            if keep_files is None:
                output.unlink()
            chunks.append(chunk)
            sorting += time.perf_counter() - sort_started
            done[0] += 1
            step("RMLMapper" if total[0] == len(PHASES) else f"RMLMapper block {len(chunks)}")
        durations["RMLMapper"] = time.perf_counter() - started - sorting
        durations["sorting"] = sorting
        n_blocks = len(chunks)
        actions.append(
            f"RMLMapper {RMLMAPPER_VERSION} ran the mapping in "
            f"{plural(n_blocks, 'part')} (at most {count(block_additions)} "
            f"triple attempts per part) in {seconds(durations['RMLMapper'])}"
        )
        actions.append(
            f"Read and sorted {count(written)} lines from RMLMapper block by "
            f"block, restored xsd:string on {count(restored)} literals, in "
            f"{seconds(sorting)}"
        )
        if keep_files is not None:
            rml.write_table(table, table_path)
        del table

        if extra is not None:
            graph = extra()
            chunk = work / "sorted_extra.nt"
            _write_lines(sorted(_nt_row(triple).encode() for triple in graph), chunk)
            chunks.append(chunk)
            actions.append(f"Added {count(len(graph))} extra triples (provenance)")

        started = time.perf_counter()
        intermediate = sum(chunk.stat().st_size for chunk in chunks)
        n_triples = merge_sorted(
            chunks, destination, work=work, keep=keep_files is not None, compress=compress
        )
        durations["merging"] = time.perf_counter() - started
        packed = ", compressed with gzip" if compress else ""
        actions.append(
            f"Merged {plural(len(chunks), 'sorted part file')} "
            f"({decimal(intermediate / 1e6)} MB) into {count(n_triples)} unique "
            f"triples{packed} in {seconds(durations['merging'])}"
        )
        done[0] += 1
        step("merging")

    if any(empty.values()):
        column_names = {safe_name(c): str(c) for c in df.columns}
        actions.append(
            MISSING_VALUES_NOTE
            + ", ".join(f"{column_names.get(name, name)}: {count(n)}" for name, n in empty.items() if n)
        )
    return StreamResult(
        n_triples=n_triples,
        n_written=written,
        n_blocks=n_blocks,
        empty_cells=empty,
        durations={k: round(v, 3) for k, v in durations.items()},
        intermediate_bytes=intermediate,
        actions_log=actions,
    )


# ---------------------------------------------------------------------------
# Sorting and merging
# ---------------------------------------------------------------------------
class _Lines:
    """Stands in for the graph that :class:`rml._Sink` fills.

    Keeps every triple as the line rdflib's N-Triples serialiser writes for it
    (``_nt_row(triple).encode()``), so the bytes are those of an export by
    :func:`elkg.export.export_graph` with format ``nt``.
    """

    def __init__(self) -> None:
        self.rows: list[bytes] = []

    def add(self, triple) -> None:
        """Keep one triple as its N-Triples line."""
        self.rows.append(_nt_row(triple).encode())


def sort_block(output: Path, chunk: Path) -> tuple[int, int]:
    """Read one RMLMapper output as :func:`rml.read_output` does, write it sorted.

    :returns: the lines read and how many literals got their declared
        ``xsd:string`` back.
    """
    lines = _Lines()
    sink = rml._Sink(lines)
    with open(output, "rb") as handle:
        W3CNTriplesParser(sink=sink).parse(handle)
    lines.rows.sort()
    _write_lines(lines.rows, chunk)
    return sink.lines, sink.restored


def merge_sorted(
    chunks: list[Path],
    destination: Path,
    *,
    work: Path,
    keep: bool = False,
    fan_in: int = MERGE_FAN_IN,
    compress: bool = False,
) -> int:
    """Merge sorted line files into ``destination``, every line once.

    Byte order is the order of ``LC_ALL=C sort``. More than ``fan_in`` files
    are merged in passes through ``work``; without ``keep``, every file is
    deleted once it is merged, so the disk holds each line at most twice.
    With ``compress``, only ``destination`` is gzip-compressed.

    :returns: the number of lines written.
    """
    pending = list(chunks)
    rounds = 0
    while len(pending) > fan_in:
        merged = []
        for start in range(0, len(pending), fan_in):
            group = pending[start : start + fan_in]
            target = work / f"merged_{rounds}_{start // fan_in}.nt"
            _merge_files(group, target)
            if not keep:
                for path in group:
                    path.unlink()
            merged.append(target)
        pending = merged
        rounds += 1
    n_lines = _merge_files(pending, Path(destination), compress=compress)
    if not keep:
        for path in pending:
            path.unlink()
    return n_lines


def _merge_files(paths: Iterable[Path], destination: Path, *, compress: bool = False) -> int:
    """Merge sorted line files into ``destination``, equal lines once.

    Returns the number of lines written.
    """
    n_lines = 0
    with ExitStack() as stack:
        handles = [stack.enter_context(open(p, "rb", buffering=_BUFFER)) for p in paths]
        with _output(destination, compress) as out:
            previous = None
            for line in heapq.merge(*handles):
                if line != previous:
                    out.write(line)
                    n_lines += 1
                    previous = line
    return n_lines


def _write_lines(rows: Iterable[bytes], path: Path, *, compress: bool = False) -> None:
    """Write byte lines as given, so each must already end in a newline."""
    with _output(path, compress) as out:
        out.writelines(rows)


@contextmanager
def _output(path: Path, compress: bool):
    """Open ``path`` for writing lines, gzip-compressed if asked.

    The gzip header holds neither a file name nor a time, so the same lines
    always give the same bytes, wherever and whenever they are written.
    """
    with open(path, "wb", buffering=_BUFFER) as raw:
        if not compress:
            yield raw
            return
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, compresslevel=GZIP_LEVEL, mtime=0
        ) as packed:
            yield packed
