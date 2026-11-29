"""Estimates the cost of a mapping run before it starts.

It sits between preprocessing and the run of :func:`elkg.mapping.map_log`:
it reads the preprocessed frame and the generated mapping, nothing is mapped.
rdflib keeps the whole graph in memory, so a large log can cost minutes and
gigabytes, and finding that out after twelve minutes of waiting is the worst
moment. This reads the mapping and the row count, never the data. The result is
an upper bound on triple *additions*, not the final graph size: a graph is a
set, so repeated additions collapse. On BPI 2012 it says 9.2 M against 2.9 M
actual. :func:`expected_triples` estimates the final size instead, from how
many values each column has and how many of them differ (:class:`LogFigures`):
2,923,987 against 2,918,958 on BPI 2012.

:func:`machine_memory` says what the machine can give, so a caller can set the
bound against it.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from elkg.preprocessing.schema import CASE_COLUMN
from elkg.text import about, count, gigabytes, plural

from .rml import BLOCK_ADDITIONS
from .table import (
    CASE_OF_PREFIX,
    LEX_PREFIX,
    NEXT_ACROSS_CASE_OF_PREFIX,
    NEXT_ACROSS_PREFIX,
    NEXT_ACROSS_SEQ_OF_PREFIX,
    NEXT_CASE_COLUMN,
    NEXT_PREFIX,
    NEXT_SEQ_ACROSS_COLUMN,
    NEXT_SEQ_COLUMN,
    NEXT_SEQ_OF_PREFIX,
    SEQ_COLUMN,
    SEQ_OF_PREFIX,
    safe_name,
)
from .yarrrml import _REFERENCE, Document, additions_per_row

#: Peak memory of the main path (graph in rdflib) per triple *addition* of the
#: bound, an upper bound. Measured with the preset full: the Python peak
#: divided by the bound was 155 to 548 bytes over six logs, highest on
#: BPIC12_A, lowest on the BPI 2019 extracts, whose values repeat more. Per triple of the finished graph it is steadier (1.3 to 1.6 KB),
#: but that count is only known after the run.
BYTES_PER_TRIPLE = 550

#: The same for an addition whose subject is a node of one event (or case),
#: the form "Per event": such additions do not collapse, and dropping the
#: chain of a form also drops additions that cost almost nothing. Measured on
#: BPIC12_A in six combinations of the form (Turtle, block size 1 000 000): with the other additions at 550 bytes these needed 399 to
#: 2,504 bytes each, the most with only the resource per event.
BYTES_PER_EVENT_NODE_TRIPLE = 2_600

#: Above this share of the machine's memory the bound is worth a warning: the
#: system and other programs need the rest. On 8 GB this is 5.2 GB; BPI 2012's
#: bound (5.0 GB) stays below and ran with 4.2 GB. Being a bound, it warns
#: early where values repeat a lot: the BPI 2019 extract of 27 500 cases has a
#: bound of 10.3 GB and ran with 3.0 GB, the one of 110 000 cases did not fit.
TIGHT_MEMORY_SHARE = 0.6

#: Bytes per N-Triples line at most, for the disk a streaming run needs. The
#: N-Triples files of 119 public logs have 150 bytes per triple in the
#: median, 164 at the 90th percentile and 255 at most; BPI 2012 has 153.
#: Times the expected triples it bounds the file. The bound on triple attempts
#: was ~7 times too high there (BPI 2016 Clicks: ~257 GB for a file of ~20 GB).
NT_BYTES_PER_TRIPLE_MAX = 260

#: Where a container's memory limit stands (cgroup v2, then v1).
CGROUP_LIMIT_FILES = (
    Path("/sys/fs/cgroup/memory.max"),
    Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
)


@dataclass(frozen=True)
class MappingEstimate:
    """Predicted cost of a :func:`elkg.mapping.map_log` run."""

    n_rows: int
    max_triples: int
    #: Upper bound on the peak memory of the in-memory graph, in bytes.
    approx_bytes: int
    #: RMLMapper runs the table will be split into.
    blocks: int = 1
    #: The triples the finished graph will about have (:func:`expected_triples`).
    expected_triples: Optional[int] = None

    def summary(self) -> str:
        """A one-line human-readable summary."""
        expected = f"about {about(self.expected_triples)} triples, " if self.expected_triples is not None else ""
        return (
            f"{count(self.n_rows)} rows → {expected}at most {count(self.max_triples)} triple "
            f"attempts (memory at most {gigabytes(self.approx_bytes)}, "
            f"{plural(self.blocks, 'RMLMapper block')})"
        )

    def disk_bound(self, compress: bool) -> int:
        """Most disk a streaming run needs, in bytes: the sorted parts and,
        unless gzipped, the file of the same size besides.

        From the expected triples (:data:`NT_BYTES_PER_TRIPLE_MAX` each), or
        from the attempts where no expectation was made.
        """
        triples = self.expected_triples if self.expected_triples is not None else self.max_triples
        lines = triples * NT_BYTES_PER_TRIPLE_MAX
        return lines if compress else 2 * lines

    def tight_for(self, memory: Optional[int]) -> bool:
        """Whether the bound exceeds :data:`TIGHT_MEMORY_SHARE` of ``memory``."""
        return memory is not None and self.approx_bytes > TIGHT_MEMORY_SHARE * memory


def estimate_triples(
    df: pd.DataFrame,
    mapping: Document,
    *,
    block_additions: int = BLOCK_ADDITIONS,
    figures: Optional["LogFigures"] = None,
) -> MappingEstimate:
    """Estimate the cost of mapping ``df`` with ``mapping``.

    RMLMapper tries one triple per row for every predicate-object entry, a
    constant one included. Missing values can only push the real number down,
    which is what makes this a bound. ``expected_triples`` is the estimate of
    the finished graph; ``figures`` (of the same ``df``) spares reading the
    columns again. ``block_additions`` is the largest number of triple
    attempts per RMLMapper run and decides the number of blocks.
    """
    rows = len(df)
    per_row = additions_per_row(mapping)
    per_event = event_node_additions_per_row(mapping)
    max_triples = rows * per_row
    rows_per_block = max(1, block_additions // max(1, per_row))
    return MappingEstimate(
        n_rows=rows,
        max_triples=max_triples,
        approx_bytes=rows * ((per_row - per_event) * BYTES_PER_TRIPLE + per_event * BYTES_PER_EVENT_NODE_TRIPLE),
        blocks=max(1, math.ceil(rows / rows_per_block)),
        expected_triples=expected_triples(df, mapping, figures),
    )


class LogFigures:
    """Counts of a log that :func:`expected_triples` needs.

    That is how many rows and cases the log has and, per column, how many
    values are present, how many of them differ and how many cases have one.
    Each column is read once, on first use; keep one per log to estimate
    several mappings of it.
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df
        self.rows = len(df)
        self.cases = int(df[CASE_COLUMN].nunique()) if CASE_COLUMN in df.columns else self.rows
        self._names = {safe_name(column): column for column in df.columns}
        self._columns: dict[str, tuple[int, int, int]] = {}

    def column(self, name: str) -> tuple[int, int, int]:
        """(present, different, cases with one) for a column by its table name;
        a name the log does not have counts as present in every row."""
        if name not in self._columns:
            column = self._names.get(name)
            if column is None:
                self._columns[name] = (self.rows, self.rows, self.cases)
            else:
                series = self.df[column]
                present = series.notna()
                if series.dtype == object:  # the table leaves "" empty
                    present &= series.astype(str).ne("")
                values = series[present]
                try:
                    different = int(values.nunique())
                except TypeError:  # unhashable cells: their text decides
                    different = int(values.astype(str).nunique())
                with_one = int(self.df.loc[present, CASE_COLUMN].nunique()) if CASE_COLUMN in self.df.columns else 0
                self._columns[name] = (int(present.sum()), different, with_one)
        return self._columns[name]


def expected_triples(df: pd.DataFrame, mapping: Document, figures: Optional[LogFigures] = None) -> int:
    """About how many triples mapping ``df`` with ``mapping`` gives.

    Unlike the bound of :func:`estimate_triples`, this counts what a graph,
    being a set, keeps: a triple's template says which columns it is made of,
    and it exists once per different combination of their values. A node per
    value exists once per different value, a node per event once per event
    with a value, an edge from an event to a value once per such event. A
    chain links each value to the next one of its case, at most once per
    pair of different values. Only these pairs are not known before the run,
    so the estimate is a little high where values repeat in other orders
    (BPI 2012: 576 possible activity pairs, 125 in the graph).
    """
    figures = figures if figures is not None else LogFigures(df)
    case_name = safe_name(CASE_COLUMN)
    total = 0
    for entry in mapping.get("mappings", {}).values():
        if not isinstance(entry, dict):
            continue
        subject = [_reference(name, case_name) for name in _REFERENCE.findall(str(entry.get("s", "")))]
        kind, n_subjects = _subjects(subject, figures)
        for po in entry.get("po", []) or []:
            obj = [_reference(name, case_name) for name in _REFERENCE.findall(str(po[1]))] if len(po) > 1 else []
            total += _triples(subject, obj, kind, n_subjects, figures)
    return total


def _reference(name: str, case_name: str) -> tuple[str, Optional[str]]:
    """What a ``$(...)`` reference of a template stands for: its kind and the
    table column whose values it needs, if any."""
    if name == SEQ_COLUMN:
        return "event", None
    for marker in (NEXT_SEQ_COLUMN, NEXT_SEQ_ACROSS_COLUMN, NEXT_CASE_COLUMN):
        if name == marker:
            return marker, None
    for prefix, kind in (
        (NEXT_SEQ_OF_PREFIX, "next_seq_of"),
        (NEXT_ACROSS_SEQ_OF_PREFIX, "next_across_seq_of"),
        (NEXT_ACROSS_CASE_OF_PREFIX, "next_across_seq_of"),
        (SEQ_OF_PREFIX, "event"),
        (CASE_OF_PREFIX, "case_of"),
        (NEXT_ACROSS_PREFIX, "next_across"),
        (NEXT_PREFIX, "next"),
        (LEX_PREFIX, "value"),
    ):
        if name.startswith(prefix):
            return kind, name[len(prefix):]
    return ("case", None) if name == case_name else ("value", name)


def _subjects(subject: list, figures: LogFigures) -> tuple[str, int]:
    """The kind of subject a template makes and how many different ones."""
    events = [column for kind, column in subject if kind == "event"]
    if events:
        return "event", min(figures.column(c)[0] if c else figures.rows for c in events)
    case_of = [column for kind, column in subject if kind == "case_of"]
    if case_of:
        return "case", min(figures.column(c)[2] for c in case_of)
    values = [column for kind, column in subject if kind == "value"]
    if not values:
        return ("case", figures.cases) if subject else ("constant", 1)
    product = 1
    for column in values:
        product *= figures.column(column)[1]
    return "value", min(figures.rows, product)


def _triples(subject: list, obj: list, kind: str, n_subjects: int, figures: LogFigures) -> int:
    """How many different triples one predicate-object entry gives."""
    kinds = {k for k, _ in obj}
    if NEXT_SEQ_COLUMN in kinds:  # the event chain within cases
        return max(figures.rows - figures.cases, 0)
    if NEXT_SEQ_ACROSS_COLUMN in kinds:  # ... and across them
        return max(figures.rows - 1, 0)
    if NEXT_CASE_COLUMN in kinds:  # the case order
        return max(figures.cases - 1, 0)
    for k, column in obj:
        if k in ("next_seq_of", "next_across_seq_of"):  # a chain between nodes per event
            present, _, cases_with = figures.column(column)
            return max(present - (cases_with if k == "next_seq_of" else 1), 0)
        if k in ("next", "next_across"):  # a value chain: one edge per pair met
            present, different, cases_with = figures.column(column)
            links = present - (cases_with if k == "next" else 1)
            return min(max(links, 0), different * different)
    known = set(subject)
    new = [(k, column) for k, column in obj if (k, column) not in known]
    if not new:
        return n_subjects
    if kind == "event":  # one per event that has the object's values
        return min([n_subjects] + [figures.column(c)[0] if c else figures.rows for _, c in new])
    if kind == "case":
        if any(k == "event" for k, _ in new):  # from a case to its events
            return min(figures.column(c)[0] if c else figures.rows for k, c in new if k == "event")
        return min([n_subjects] + [figures.column(c)[2] for _, c in new if c])
    product = n_subjects
    for _, column in new:
        product *= figures.column(column)[1] if column else figures.rows
    return min(figures.rows, product)


def event_node_additions_per_row(mapping: Document) -> int:
    """Of :func:`additions_per_row`, those whose subject is a node per event or case."""
    return sum(
        len(entry.get("po", []) or [])
        for entry in mapping.get("mappings", {}).values()
        if isinstance(entry, dict)
        and (SEQ_OF_PREFIX in str(entry.get("s")) or CASE_OF_PREFIX in str(entry.get("s")))
    )


def machine_memory(cgroup_files: Iterable[Path] = CGROUP_LIMIT_FILES) -> Optional[int]:
    """The memory this process can count on: the installed RAM, or less if a
    container is limited to less (a hosted copy of the tool runs in one).

    ``None`` where neither can be read (Windows); callers then say nothing.
    """
    try:
        installed: Optional[int] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        installed = None
    limit = _cgroup_limit(cgroup_files)
    if installed is None:
        return limit
    return min(installed, limit) if limit else installed


def _cgroup_limit(files: Iterable[Path]) -> Optional[int]:
    """A container's memory limit in bytes, ``None`` without one.

    cgroup v2 writes ``max`` for no limit, v1 a number near 2**63.
    """
    for path in files:
        try:
            text = path.read_text(encoding="ascii").strip()
        except (OSError, UnicodeDecodeError):
            continue
        if text.isdigit() and int(text) < 1 << 60:
            return int(text)
    return None
