"""Runs a YARRRML mapping with RMLMapper and returns the graph.

The chain: yarrrml-parser turns the YARRRML into RML, RMLMapper executes it
on the event log table, and the result comes back into rdflib, where export,
report and provenance take over. Python prepares the table and reads the
output; it does not interpret the mapping.

Three RMLMapper behaviours shape this module, all measured on v8.1.0:

* It keeps its entire output in an in-memory RDF4J model, roughly 2 KB per
  unique triple, so BPI 2012 does not fit into a 6 GB heap in one run. The
  table is therefore mapped in blocks. That is sound because every row of the
  table is self-contained (see :mod:`elkg.mapping.table`), and it reproduces
  the graph of a single run exactly. The same in-memory model also means
  RMLMapper never writes a triple twice, so its ``-d`` option would change
  nothing and is not passed.
* Without ``--strict`` it skips an IRI it considers invalid without saying so,
  so it always runs strict (which in turn requires a base IRI).
* It writes a literal declared ``xsd:string`` without the datatype. RDF 1.1
  treats both forms as the same literal, rdflib does not; reading restores the
  declared type, so the exported file says what the mapping declares.
"""

from __future__ import annotations

import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Union

import numpy as np
import pandas as pd
from rdflib import Graph, Literal
from rdflib.namespace import XSD
from rdflib.plugins.parsers.ntriples import W3CNTriplesParser

from elkg.preprocessing.schema import CASE_COLUMN
from elkg.text import count, plural, seconds

from .model import MappingError
from .table import build_table, date_notes, safe_name
from .tools import RMLMAPPER_VERSION, YARRRML_PARSER_VERSION, MappingTools, find_tools
from .vocabulary import DEFAULT_BASE, DEFAULT_PREFIXES
from .yarrrml import (
    BASE_PREFIX,
    TABLE_FILE,
    Document,
    additions_per_row,
    check_document,
    dump_yarrrml,
    load_yarrrml,
    referenced_columns,
)

#: Steps reported to a progress callback, in order.
PHASES = ("table", "yarrrml-parser", "RMLMapper", "reading")

#: File names inside the working directory of a run (the table is named as
#: the generated mapping names its source).
YARRRML_FILE = "mapping.yml"
RML_FILE = "mapping.rml.ttl"

#: Triple additions (rows times predicate-object entries) per RMLMapper run.
#: Measured on BPI 2012 with the JVM's default heap (2 GB on 8 GB of RAM):
#: blocks of up to 1.26 M additions ran through, a single run of 7 M ran out
#: of memory even with 6 GB. One million leaves headroom for logs whose rows
#: repeat less than BPI 2012's.
BLOCK_ADDITIONS = 1_000_000


class RMLMapperMemoryError(MappingError):
    """RMLMapper ran out of memory; a smaller block may still fit."""


@dataclass
class MappingResult:
    """Output of :func:`map_log`.

    ``n_written`` counts the lines RMLMapper wrote, ``n_triples`` the graph
    after reading. A graph is a set, so a triple written by two blocks counts
    once.
    """

    graph: Graph
    n_triples: int
    n_written: int = 0
    #: How many RMLMapper runs the table was split into.
    n_blocks: int = 0
    #: Empty cells per referenced log column: values that produced no triple.
    empty_cells: dict[str, int] = field(default_factory=dict)
    #: Seconds per phase, keyed like :data:`PHASES`.
    durations: dict[str, float] = field(default_factory=dict)
    actions_log: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """A short multi-line summary suitable for logging or the GUI."""
        lines = ["Steps performed:"]
        lines += [f"  - {action}" for action in self.actions_log]
        missing = sum(self.empty_cells.values())
        lines.append(
            f"Result: {count(self.n_written)} triples written by RMLMapper → "
            f"{count(self.n_triples)} unique triples in the graph "
            f"({count(missing)} missing values gave no triple)"
        )
        return "\n".join(lines)


def map_log(
    df: pd.DataFrame,
    mapping: Union[Document, str, Path],
    *,
    tools: Optional[MappingTools] = None,
    progress: Optional[Callable[[int, int, str], None]] = None,
    block_additions: int = BLOCK_ADDITIONS,
    keep_files: Optional[Path] = None,
    types_from: Optional[pd.DataFrame] = None,
    cut_cases: Iterable = (),
) -> MappingResult:
    """Translate a preprocessed event log into an RDF graph with RMLMapper.

    :param df: the normalised event log (output of
        :func:`elkg.preprocessing.preprocess`); it is not mutated.
    :param mapping: a YARRRML document, its text, or a path to a file.
    :param tools: the tools to run; found via :func:`~elkg.mapping.tools.find_tools`
        by default.
    :param progress: optional ``callback(done, total, label)`` after each step:
        the table, yarrrml-parser, every RMLMapper block, and reading.
    :param block_additions: upper bound of triple additions per RMLMapper run.
    :param keep_files: keep the table, the rules and RMLMapper's output in this
        directory (for debugging and evaluation).
    :param types_from: the frame whose columns decide the literal datatypes
        (default: ``df``); the preview passes the whole log with its few rows.
    :param cut_cases: cases of which ``df`` holds only the first events; chains
        across cases stop there (see :func:`~elkg.mapping.table.build_table`).
    :raises MappingError: if the mapping does not fit the log, a tool is
        missing, or a tool fails.
    """
    document = mapping if isinstance(mapping, dict) else load_yarrrml(mapping)
    check_document(document, df)
    actions = [
        f"Checked the mapping ({len(document['mappings'])} mappings) against the "
        f"event log ({count(len(df))} rows, {df.shape[1]} columns)"
    ]
    if df.empty:
        actions.append("The input table is empty, and so is the graph")
        return MappingResult(graph=_new_graph(document), n_triples=0, actions_log=actions)
    tools = tools or find_tools()
    durations: dict[str, float] = {}
    total = [len(PHASES)]
    done = [0]

    def step(label: str) -> None:
        """Report progress under ``label``, if a callback was given."""
        if progress is not None:
            progress(done[0], total[0], label)

    step("starting")
    with tempfile.TemporaryDirectory(prefix="elkg-rml-") as scratch:
        work = Path(keep_files) if keep_files is not None else Path(scratch)
        work.mkdir(parents=True, exist_ok=True)

        started = time.perf_counter()
        names = referenced_columns(document)
        table = build_table(df, names, types_from=types_from, cut_cases=cut_cases)
        durations["table"] = time.perf_counter() - started
        derived = [n for n in names if n.startswith("__")]
        actions.append(
            f"Built the table for RMLMapper: {count(len(table))} rows, "
            f"{table.shape[1]} columns ({len(derived)} derived: "
            f"{', '.join(derived) or 'none'}) in {seconds(durations['table'])}"
        )
        actions.extend(date_notes(df if types_from is None else types_from, names))
        empty = {n: int(table[n].isna().sum()) for n in names if not n.startswith("__")}
        done[0] += 1
        step("table")

        table_path = work / TABLE_FILE
        started = time.perf_counter()
        rules = convert_rules(document, table_path, work, tools=tools)
        durations["yarrrml-parser"] = time.perf_counter() - started
        actions.append(
            f"yarrrml-parser {YARRRML_PARSER_VERSION} translated the YARRRML into "
            f"RML in {seconds(durations['yarrrml-parser'])}"
        )
        done[0] += 1
        step("yarrrml-parser")

        per_row = additions_per_row(document)
        blocks = plan_blocks(table, max(1, block_additions // max(1, per_row)))
        total[0] = len(PHASES) - 1 + len(blocks)
        base = document.get("prefixes", {}).get(BASE_PREFIX, DEFAULT_BASE)
        outputs: list[Path] = []
        started = time.perf_counter()
        pending = list(blocks)
        cap = None
        while pending:
            rows, more = take_block(pending, cap)
            total[0] += more
            write_table(table.iloc[rows], table_path)
            output = work / f"output_{len(outputs)}.nq"
            try:
                execute_rules(rules, output, base=base, tools=tools)
            except RMLMapperMemoryError:
                if len(rows) < 2:
                    raise
                cap = halve(rows, pending, actions)
                total[0] += 1
                continue
            outputs.append(output)
            done[0] += 1
            step("RMLMapper" if total[0] == len(PHASES) else f"RMLMapper block {len(outputs)}")
        durations["RMLMapper"] = time.perf_counter() - started
        actions.append(
            f"RMLMapper {RMLMAPPER_VERSION} ran the mapping in "
            f"{plural(len(outputs), 'part')} (at most {count(block_additions)} "
            f"triple attempts per part) in {seconds(durations['RMLMapper'])}"
        )
        if keep_files is not None:
            write_table(table, table_path)
        del table

        started = time.perf_counter()
        graph, lines, restored = read_output(outputs, document)
        durations["reading"] = time.perf_counter() - started
        actions.append(
            f"Read {count(lines)} lines into {count(len(graph))} unique triples, "
            f"restored xsd:string on {count(restored)} literals, in "
            f"{seconds(durations['reading'])}"
        )
        done[0] += 1
        step("reading")

    if any(empty.values()):
        column_names = {safe_name(c): str(c) for c in df.columns}
        actions.append(
            MISSING_VALUES_NOTE
            + ", ".join(f"{column_names.get(name, name)}: {count(n)}" for name, n in empty.items() if n)
        )
    return MappingResult(
        graph=graph,
        n_triples=len(graph),
        n_written=lines,
        n_blocks=len(outputs),
        empty_cells=empty,
        durations={k: round(v, 3) for k, v in durations.items()},
        actions_log=actions,
    )


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------
def plan_blocks(table: pd.DataFrame, rows_per_block: int) -> list[np.ndarray]:
    """Split the table's rows into blocks of whole cases.

    Any split gives the same graph, since every row is self-contained; keeping
    a case's rows together only saves writing its case triples twice. A case
    larger than a block becomes a block of its own.
    """
    n = len(table)
    if n <= rows_per_block:
        return [np.arange(n)]
    case = safe_name(CASE_COLUMN)
    if case not in table.columns:
        return [np.arange(start, min(start + rows_per_block, n)) for start in range(0, n, rows_per_block)]
    codes = pd.factorize(table[case])[0]  # in order of first appearance, -1 = no case
    order = np.argsort(codes, kind="stable")
    starts = np.flatnonzero(np.diff(codes[order])) + 1
    blocks: list[np.ndarray] = []
    current: list[np.ndarray] = []
    size = 0
    for rows in np.split(order, starts):
        if current and size + len(rows) > rows_per_block:
            blocks.append(np.concatenate(current))
            current, size = [], 0
        current.append(rows)
        size += len(rows)
    blocks.append(np.concatenate(current))
    return blocks


# ---------------------------------------------------------------------------
# The tools
# ---------------------------------------------------------------------------
#: Start of the action-log line naming the missing values per column.
MISSING_VALUES_NOTE = "Missing values, which give no triple for their column: "

#: Start of the action-log line for every halved block; the CLI counts them.
HALVED = "RMLMapper ran out of memory on a block of"


def take_block(pending: list, cap: Optional[int]) -> tuple[np.ndarray, int]:
    """The next block, never longer than ``cap`` rows; also how many extra blocks that made.

    ``cap`` is set by the first halving (:func:`halve`). Without it every block
    started again at the planned size, and a wide log ran out of memory on
    nearly every block, paying one lost RMLMapper run each time (BPI 2015
    Municipality 2 took 424 s instead of 112 s). Rows are self-contained,
    so any split gives the same graph.
    """
    rows = pending.pop(0)
    if cap is None or len(rows) <= cap:
        return rows, 0
    pieces = [rows[start:start + cap] for start in range(0, len(rows), cap)]
    pending[0:0] = pieces[1:]
    return pieces[0], len(pieces) - 1


def halve(rows: np.ndarray, pending: list, actions: list[str]) -> int:
    """Split a block (two rows or more) RMLMapper ran out of memory on; returns the new cap."""
    half = len(rows) // 2
    pending[0:0] = [rows[:half], rows[half:]]
    actions.append(
        f"{HALVED} {count(len(rows))} rows. The block was halved, and every "
        f"further block has at most {count(half)} rows"
    )
    return half


#: Characters that make the CSV writer put a field in quotes (QUOTE_MINIMAL).
_QUOTED = r'[,"\r\n]'


def write_table(table: pd.DataFrame, path: Path) -> Path:
    """Write the table as the CSV RMLMapper reads: UTF-8, a header, no index.

    RMLMapper reads a backslash inside a *quoted* field as an escape: ``\\n``
    became a line break, ``\\'`` and ``\\,`` lost the backslash, silently
    (5,722 values in the Microsoft Business Assignments log). Unquoted fields
    come through as written. So in every field the writer will quote, each
    backslash is doubled, which RMLMapper reads back as one; every other field
    is written byte for byte as before.
    """
    protected = None
    for column in table.columns:
        values = table[column]
        if values.dtype != object:
            continue
        # the table holds text or None (build_table); .str skips the None
        hit = values.str.contains("\\", regex=False, na=False)
        if not hit.any():
            continue
        hit &= values.str.contains(_QUOTED, na=False)
        if hit.any():
            if protected is None:
                protected = table.copy()
            protected.loc[hit, column] = values[hit].str.replace("\\", "\\\\", regex=False)
    (protected if protected is not None else table).to_csv(path, index=False, encoding="utf-8")
    return path


def convert_rules(
    document: Document, table_path: Path, work_dir: Path, *, tools: MappingTools
) -> Path:
    """Turn the YARRRML into RML with yarrrml-parser, reading ``table_path``.

    :returns: the path of the RML rules.
    :raises MappingError: if yarrrml-parser fails or reports an unknown prefix.
    """
    source_name = next(iter(document["sources"]))
    runnable = {
        **document,
        "sources": {
            source_name: {
                **document["sources"][source_name],
                "access": str(Path(table_path).resolve()),
            }
        },
    }
    yarrrml_path = Path(work_dir) / YARRRML_FILE
    yarrrml_path.write_text(dump_yarrrml(runnable), encoding="utf-8")
    rules = Path(work_dir) / RML_FILE
    completed = subprocess.run(
        [tools.node, str(tools.yarrrml_parser), "-i", str(yarrrml_path), "-o", str(rules)],
        capture_output=True,
        text=True,
    )
    messages = (completed.stderr + completed.stdout).strip()
    # yarrrml-parser reports an unknown prefix but still exits with 0 and
    # writes the term unexpanded, which would end up as a broken IRI.
    if completed.returncode != 0 or "was not found" in messages or not rules.is_file():
        raise MappingError(
            f"yarrrml-parser could not translate the mapping: {messages[-800:]}"
        )
    return rules


def execute_rules(rules: Path, output: Path, *, base: str, tools: MappingTools) -> Path:
    """Run RMLMapper on RML rules, strictly, writing N-Quads to ``output``.

    ``base`` is the instance IRI base that strict mode requires.

    :raises RMLMapperMemoryError: if the JVM runs out of memory.
    :raises MappingError: on any other failure.
    """
    command = [
        tools.java,
        *tools.java_options,
        "-jar",
        str(tools.rmlmapper_jar),
        "--strict",
        "-b",
        base,
        "-m",
        str(rules),
        "-o",
        str(output),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    messages = (completed.stderr + completed.stdout).strip()
    if "OutOfMemoryError" in messages:
        raise RMLMapperMemoryError(
            "RMLMapper ran out of memory. Give Java more heap (e.g. "
            "ELKG_JAVA_OPTS=-Xmx4g), turn parts of the graph off (timestamps as "
            "literals save the most) or shorten the log with a lifecycle or "
            "activity filter."
        )
    if completed.returncode != 0 or not output.is_file():
        raise MappingError(f"RMLMapper failed: {_last_lines(messages)}")
    return output


def read_output(paths: Iterable[Path], document: Document) -> tuple[Graph, int, int]:
    """Read RMLMapper outputs into one graph.

    :returns: the graph, the number of lines read, and how many literals got
        their declared ``xsd:string`` back.
    """
    graph = _new_graph(document)
    sink = _Sink(graph)
    for path in paths:
        with open(path, "rb") as handle:
            W3CNTriplesParser(sink=sink).parse(handle)
    return graph, sink.lines, sink.restored


def _new_graph(document: Document) -> Graph:
    """An empty graph that knows the mapping's prefixes, for a readable export.

    The instance base stays unbound: its local names contain slashes, so
    Turtle could not abbreviate them anyway.
    """
    graph = Graph()
    prefixes = {k: v for k, v in document.get("prefixes", {}).items() if k != BASE_PREFIX}
    for prefix, namespace in {**DEFAULT_PREFIXES, **prefixes}.items():
        graph.bind(prefix, namespace, override=True)
    return graph


class _Sink:
    """Collects parsed triples into a graph and restores ``xsd:string``."""

    def __init__(self, graph: Graph) -> None:
        self.graph = graph
        self.lines = 0
        self.restored = 0

    def triple(self, subject, predicate, obj) -> None:
        """Add one triple, restoring the ``xsd:string`` type RMLMapper leaves out."""
        self.lines += 1
        if isinstance(obj, Literal) and obj.datatype is None and obj.language is None:
            obj = Literal(str(obj), datatype=XSD.string)
            self.restored += 1
        self.graph.add((subject, predicate, obj))


def _last_lines(text: str, count: int = 8) -> str:
    """The last ``count`` non-empty lines of a tool's output, without Java stack frames."""
    lines = [
        line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("at ")
    ]
    return "\n".join(lines[-count:])
