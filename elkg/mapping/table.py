"""The table RMLMapper reads: the event log plus what RML cannot compute itself.

RML maps one row at a time and has no notion of a next row, so everything that
depends on order is computed here, before the mapper runs: the position of an
event in its case, the successor on every chained level and the case that
starts next. Typed literals get their lexical form here as well, because
RMLMapper copies a cell into the graph exactly as it is.

After this step every row is self-contained. No mapping rule has to look at a
second row, which is also what makes the mapping executable block by block.

Column names are simplified to letters, digits and underscores
(``case:concept:name`` becomes ``case_concept_name``). yarrrml-parser reads a
colon inside ``$(...)`` as a prefix: it cuts ``$(case:concept:name)`` off after
``case`` and expands ``$(time:timestamp)`` into the OWL-Time namespace, both
without an error.

Derived columns are only materialised when the mapping references them:

======================  ======================================================
``__seq__``             position of the event within its case
``__next_seq__``        position of the next event of the same case
``__next__<column>``    value of ``<column>`` in the next event of the same
                        case that has one
``__next_seq_across__`` and ``__next_across__<column>``: the same, but after
                        the last event of a case the first event of the case
                        that starts next
``__next_case__``       the case that starts after this row's case
``__lex__<column>``     the literal form of a typed value (ISO 8601, ...)
``__seq_of__<column>``  ``__seq__``, but only where ``<column>`` has a value
``__case_of__<column>`` the case id, but only where ``<column>`` has a value
======================  ======================================================

The last two name a node of one event (or case) alone: its IRI is the event's
own, so without them RMLMapper would mint it on every row, a value there or
not.

A chain between such nodes uses ``__next_seq_of__<column>``, the position of
the next event of the case that has a value in ``<column>``, and, when the
chain crosses cases, ``__next_across_seq_of__<column>`` with
``__next_across_case_of__<column>``, the position and the case of that event.
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from rdflib import Literal, URIRef
from rdflib.namespace import XSD

from elkg.preprocessing.schema import (
    CASE_COLUMN,
    TIMESTAMP_COLUMN,
    date_in_words,
    detect_date_order,
)

from .model import MappingError

SEQ_COLUMN = "__seq__"
NEXT_SEQ_COLUMN = "__next_seq__"
NEXT_CASE_COLUMN = "__next_case__"
NEXT_PREFIX = "__next__"
NEXT_SEQ_ACROSS_COLUMN = "__next_seq_across__"
NEXT_ACROSS_PREFIX = "__next_across__"
LEX_PREFIX = "__lex__"
SEQ_OF_PREFIX = "__seq_of__"
CASE_OF_PREFIX = "__case_of__"
NEXT_SEQ_OF_PREFIX = "__next_seq_of__"
NEXT_ACROSS_SEQ_OF_PREFIX = "__next_across_seq_of__"
NEXT_ACROSS_CASE_OF_PREFIX = "__next_across_case_of__"


def safe_name(column: object) -> str:
    """The name a column gets in the table: letters, digits and underscores.

    Never starts with an underscore, so it cannot collide with a derived
    column.
    """
    return re.sub(r"[^0-9A-Za-z_]+", "_", str(column)).strip("_") or "column"


def next_column(column: object) -> str:
    """Name of the successor column of ``column``."""
    return NEXT_PREFIX + safe_name(column)


def next_across_column(column: object) -> str:
    """Name of the successor column of ``column`` that crosses case boundaries."""
    return NEXT_ACROSS_PREFIX + safe_name(column)


def lex_column(column: object) -> str:
    """Name of the column holding the lexical form of ``column``'s literals."""
    return LEX_PREFIX + safe_name(column)


def seq_of_column(column: object) -> str:
    """Name of the column holding the event position where ``column`` has a value."""
    return SEQ_OF_PREFIX + safe_name(column)


def case_of_column(column: object) -> str:
    """Name of the column holding the case id where ``column`` has a value."""
    return CASE_OF_PREFIX + safe_name(column)


def next_seq_of_column(column: object) -> str:
    """Name of the column holding the position of the next event of the same
    case that has a value in ``column``, for a chain between nodes per event."""
    return NEXT_SEQ_OF_PREFIX + safe_name(column)


def next_across_seq_of_column(column: object) -> str:
    """As :func:`next_seq_of_column`, but after the last such event of a case
    the first one of the case starting next."""
    return NEXT_ACROSS_SEQ_OF_PREFIX + safe_name(column)


def next_across_case_of_column(column: object) -> str:
    """The case of the event :func:`next_across_seq_of_column` points to."""
    return NEXT_ACROSS_CASE_OF_PREFIX + safe_name(column)


def build_table(
    df: pd.DataFrame,
    names: Iterable[str],
    *,
    types_from: Optional[pd.DataFrame] = None,
    cut_cases: Iterable = (),
) -> pd.DataFrame:
    """Materialise the columns ``names`` as text, ready to be written as CSV.

    ``names`` are table names: the simplified name of a log column, or a
    derived column. A missing value stays ``None`` and becomes an empty cell,
    which RMLMapper treats as absent: no triple is generated from it.

    ``types_from`` is the frame whose columns decide the literal datatypes
    (default: ``df``). The preview passes the whole log with its few rows: the
    rows alone may not prove whether a date puts the day or the month first.

    ``cut_cases`` are cases of which ``df`` holds only the first events (the
    preview's rows). A chain across cases does not leave such a case, nor pass
    over one into a later case: its next value may be in an event left out.
    Empty by default, which changes nothing.

    :raises MappingError: if a name matches no column, if two log columns
        simplify to the same name, or if order is needed and the standard
        case or timestamp column is missing.
    """
    resolver = _Resolver(df)
    order = _Order(df, cut_cases)
    data: dict[str, np.ndarray] = {}
    for name in dict.fromkeys(names):
        if name == SEQ_COLUMN:
            data[name] = _ints_as_text(order.seq())
        elif name == NEXT_SEQ_COLUMN:
            data[name] = order.next_seq()
        elif name == NEXT_SEQ_ACROSS_COLUMN:
            data[name] = order.next_seq(across=True)
        elif name == NEXT_CASE_COLUMN:
            data[name] = order.next_case()
        elif name.startswith((NEXT_SEQ_OF_PREFIX, NEXT_ACROSS_SEQ_OF_PREFIX, NEXT_ACROSS_CASE_OF_PREFIX)):
            # A chain between the nodes per event of one column: the same
            # successor as __next__<column>, but its position (and case)
            # instead of its value, since every event has a node of its own.
            prefix = next(p for p in (NEXT_SEQ_OF_PREFIX, NEXT_ACROSS_SEQ_OF_PREFIX,
                                      NEXT_ACROSS_CASE_OF_PREFIX) if name.startswith(p))
            column = resolver.column(name[len(prefix) :], name)
            values = text_values(df[column])
            if prefix == NEXT_ACROSS_CASE_OF_PREFIX:
                own = text_values(df[resolver.column(safe_name(CASE_COLUMN), name)])
            else:
                own = _ints_as_text(order.seq())
            data[name] = order.chain(_where_present(own, values), present=_present(values),
                                     across=prefix != NEXT_SEQ_OF_PREFIX)
        elif name.startswith(NEXT_PREFIX):
            column = resolver.column(name[len(NEXT_PREFIX) :], name)
            data[name] = order.chain(text_values(df[column]))
        elif name.startswith(NEXT_ACROSS_PREFIX):
            column = resolver.column(name[len(NEXT_ACROSS_PREFIX) :], name)
            data[name] = order.chain(text_values(df[column]), across=True)
        elif name.startswith(SEQ_OF_PREFIX):
            column = resolver.column(name[len(SEQ_OF_PREFIX) :], name)
            data[name] = _where_present(_ints_as_text(order.seq()), text_values(df[column]))
        elif name.startswith(CASE_OF_PREFIX):
            column = resolver.column(name[len(CASE_OF_PREFIX) :], name)
            case = text_values(df[resolver.column(safe_name(CASE_COLUMN), name)])
            data[name] = _where_present(case, text_values(df[column]))
        elif name.startswith(LEX_PREFIX):
            column = resolver.column(name[len(LEX_PREFIX) :], name)
            reference = None
            if types_from is not None and column in types_from.columns:
                reference = types_from[column]
            data[name] = lexical_values(df[column], types_from=reference)
        else:
            data[name] = text_values(df[resolver.column(name, name)])
    return pd.DataFrame(data, index=pd.RangeIndex(len(df)))


class _Resolver:
    """Maps table names back to log columns."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.by_name: dict[str, list] = {}
        for column in df.columns:
            self.by_name.setdefault(safe_name(column), []).append(column)

    def column(self, name: str, referenced_as: str):
        """The single column called ``name``; raise if it is missing or ambiguous."""
        columns = self.by_name.get(name, [])
        if len(columns) == 1:
            return columns[0]
        if not columns:
            raise MappingError(
                f"The mapping refers to the column {referenced_as!r}, which the "
                "event log does not have. Columns in the log: "
                f"{', '.join(sorted(self.by_name))}"
            )
        listed = ", ".join(repr(str(c)) for c in columns)
        raise MappingError(
            f"The columns {listed} both become {name!r} in the mapping, which "
            "then cannot tell them apart. Rename one of them in the source data "
            "or leave it out."
        )


# ---------------------------------------------------------------------------
# Cell renderings
# ---------------------------------------------------------------------------
def text_values(series: pd.Series) -> np.ndarray:
    """Every cell as the text an IRI is built from, ``None`` where there is none.

    ``str(value)``, with NA and the empty string both counting as missing: an
    empty identifier cannot mint a meaningful IRI.
    """
    values = series.to_numpy(dtype=object, copy=False)
    missing = pd.isna(series).to_numpy()
    out = np.full(len(values), None, dtype=object)
    for i in np.flatnonzero(~missing):
        value = values[i]
        if isinstance(value, np.generic):
            value = value.item()
        text = value if isinstance(value, str) else str(value)
        out[i] = text or None
    return out


def lexical_values(series: pd.Series, *, types_from: Optional[pd.Series] = None) -> np.ndarray:
    """Every cell as the lexical form of its literal, ``None`` where there is none.

    The datatype follows :func:`literal_datatype`, the rendering is canonical
    (``true``, ISO 8601, no ``.0`` tail) and passes through rdflib, so the text
    is exactly what a parsed graph holds. A value that does not fit the
    datatype yields ``None``: better no triple than an ill-typed literal,
    which RMLMapper would write without complaint.

    ``types_from`` is the column that decides the datatype (default:
    ``series`` itself); see :func:`build_table`.
    """
    datatype_name, dates = _datatype_of(series if types_from is None else types_from)
    datatype = XSD[datatype_name.split(":", 1)[1]]
    if dates is not None:
        series = dates.iso(series)  # the text in ISO 8601 order, as a parser reads it
    values = series.to_numpy(dtype=object, copy=False)
    missing = pd.isna(series).to_numpy()
    out = np.full(len(values), None, dtype=object)
    cache: dict[tuple, Optional[str]] = {}
    for i in np.flatnonzero(~missing):
        value = values[i]
        # The type is part of the key: True == 1 == 1.0 share a dict slot.
        key = (value.__class__, value)
        try:
            out[i] = cache[key]
            continue
        except KeyError:
            pass
        except TypeError:  # unhashable value, rendered without caching
            key = None
        try:
            text: Optional[str] = str(
                Literal(_canonical_lexical(_plain(value), datatype), datatype=datatype)
            )
        except ValueError:
            text = None
        if key is not None:
            cache[key] = text
        out[i] = text
    return out


def _ints_as_text(values: np.ndarray) -> np.ndarray:
    return np.array([str(v) for v in values.tolist()], dtype=object)


def _where_present(values: np.ndarray, condition: np.ndarray) -> np.ndarray:
    """``values`` on the rows where ``condition`` has a value, ``None`` elsewhere."""
    return np.where(_present(condition), values, None)


def _plain(value: object) -> object:
    """Numpy scalars as the Python values rdflib and ``str`` understand."""
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value)
    if isinstance(value, np.timedelta64):
        return pd.Timedelta(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _canonical_lexical(value: object, datatype: URIRef) -> str:
    """Render ``value`` canonically for ``datatype``.

    :raises ValueError: if the value does not fit the datatype.
    """
    if datatype == XSD.boolean:
        if isinstance(value, bool):
            return "true" if value else "false"
        lowered = str(value).strip().lower()
        if lowered in {"true", "1", "1.0"}:
            return "true"
        if lowered in {"false", "0", "0.0"}:
            return "false"
        raise ValueError(f"{value!r} cannot be written as xsd:boolean")

    if datatype == XSD.integer:
        if isinstance(value, bool):
            return "1" if value else "0"
        if isinstance(value, int):
            return str(value)
        # Exact, never through float: a float holds 15–17 digits, and integer
        # identifiers beyond 2**53 (BPI 2018 docid, -18008611495999555) came
        # out with their last digits changed.
        text = str(value).strip()
        try:
            return str(int(text))
        except ValueError:
            pass
        try:
            number = Decimal(text)  # 6000.0, 1e3
        except InvalidOperation:
            raise ValueError(f"{value!r} is not a number") from None
        if not number.is_finite() or number != number.to_integral_value():
            raise ValueError(f"The non-integer value {value!r} does not fit {datatype}")
        return str(int(number))

    if datatype in (XSD.double, XSD.decimal):
        return str(float(str(value).strip()))  # raises ValueError for junk

    if datatype == XSD.dateTime:
        if isinstance(value, datetime.datetime):
            return value.isoformat()
        return _timestamp_of_text(value).isoformat()

    if datatype == XSD.date:
        if isinstance(value, datetime.datetime):
            return value.date().isoformat()
        if isinstance(value, datetime.date):
            return value.isoformat()
        return _timestamp_of_text(value).date().isoformat()

    return str(value)


def _timestamp_of_text(value: object) -> pd.Timestamp:
    """``value`` read as a timestamp; only ever ISO 8601 text, so nothing is guessed.

    :raises ValueError: for junk, and for blank text, which pandas would turn
        into ``NaT`` and rdflib into the literal ``"NaT"``.
    """
    stamp = pd.Timestamp(str(value))  # raises ValueError for junk
    if pd.isna(stamp):
        raise ValueError(f"{value!r} is not a point in time")
    return stamp


# ---------------------------------------------------------------------------
# Datatypes
# ---------------------------------------------------------------------------
#: A whole number, written the way a number is written: optional sign, no
#: leading zeros. ``"007"`` deliberately does not match, because a value that
#: spells its zeros is an identifier (a postcode, a padded case id), and typing
#: it as a number would silently drop them.
_INTEGER_TEXT = re.compile(r"[+-]?(?:0|[1-9][0-9]*)")

#: The same, with a fractional part. Scientific notation stays out: it is rare
#: in event logs and would need xsd:double rather than xsd:decimal.
_DECIMAL_TEXT = re.compile(r"[+-]?(?:0|[1-9][0-9]*)\.[0-9]+")


def literal_datatype(series: pd.Series) -> str:
    """The XSD datatype (as a CURIE) of a column's literals.

    Every literal says its type, plain text included: an undeclared literal
    means ``xsd:string`` in RDF 1.1 anyway, so the graph may as well say so.
    """
    return _datatype_of(series)[0]


def _datatype_of(series: pd.Series) -> tuple[str, Optional[DateText]]:
    """The datatype, and for a text column of dates how to read them."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "xsd:boolean", None
    if pd.api.types.is_integer_dtype(dtype):
        return "xsd:integer", None
    if pd.api.types.is_float_dtype(dtype):
        return "xsd:double", None
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "xsd:dateTime", None
    numeric = _numeric_text_datatype(series)
    if numeric:
        return numeric, None
    dates = date_text(series)
    if dates is not None:
        return dates.datatype, dates
    return "xsd:string", None


def _numeric_text_datatype(series: pd.Series) -> Optional[str]:
    """XSD type for a text column whose values are *all* written as numbers.

    pm4py hands numeric fields over as strings (BPI 2012 carries
    ``case:AMOUNT_REQ`` as ``"6000"``). All-or-nothing on purpose: one value
    that is not a number keeps the whole column text, instead of losing that
    value to a type it does not fit.
    """
    values = series.dropna()
    if values.empty:
        return None
    try:
        text = values.astype(str)
    except (TypeError, ValueError):
        return None
    if text.str.fullmatch(_INTEGER_TEXT).all():
        return "xsd:integer"
    if text.str.fullmatch(_DECIMAL_TEXT).all():
        return "xsd:decimal"
    return None


#: An ISO 8601 date with a time of day, as text: ``2011-09-30 22:38:44.546+00:00``.
#: The year comes first, so the shape fixes the order of the fields.
_ISO_DATE_TIME_TEXT = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"
)

#: An ISO 8601 date without a time: ``2024-03-04``.
_ISO_DATE_TEXT = re.compile(r"\d{4}-\d{2}-\d{2}")

#: A date with a four-digit year last and the same separator twice, optionally
#: with a time: ``30-8-2012 7:00``, ``05/02/2012 13:32:57``, ``25.12.2013``.
#: The shape cannot tell day from month; the column has to.
_YEAR_LAST_TEXT = re.compile(
    r"(\d{1,2})([-./])(\d{1,2})\2(\d{4})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2})(\.\d+)?)?)?"
)


@dataclass(frozen=True)
class DateText:
    """A text column in which every value is a date that reads without guessing.

    A CSV has no types, so a date arrives as text (an XES types it). Only the
    literal gets the date type; the cell, and with it the IRI of a value node,
    stays the text of the file.
    """

    #: ``"xsd:dateTime"`` or ``"xsd:date"``.
    datatype: str
    #: ``None`` when the year comes first (ISO 8601); True or False when it
    #: comes last and the column proves the order of day and month.
    dayfirst: Optional[bool] = None
    #: The value that proves that order.
    proof: Optional[str] = None

    def iso(self, series: pd.Series) -> pd.Series:
        """The values as ISO 8601 text; missing and blank values are missing."""
        text = _stripped(series)
        if self.dayfirst is None:
            return text
        fields = text.str.extract(_YEAR_LAST_TEXT)
        found = fields[0].notna()
        out = pd.Series(None, index=series.index, dtype=object)
        if not found.any():
            return out
        fields = fields[found]
        day, month = (fields[0], fields[2]) if self.dayfirst else (fields[2], fields[0])
        iso = fields[3] + "-" + month.str.zfill(2) + "-" + day.str.zfill(2)
        if self.datatype == "xsd:dateTime":
            seconds = fields[6].fillna("00") + fields[7].fillna("")
            iso = iso + " " + fields[4].str.zfill(2) + ":" + fields[5] + ":" + seconds
        out[found] = iso
        return out


def date_text(series: pd.Series) -> Optional[DateText]:
    """How to read a text column whose *every* value is a date, else ``None``.

    Certain means: the year comes first (ISO 8601), or it comes last with four
    digits and the column itself proves whether the day or the month is first
    (a value above 12 settles it, :func:`~elkg.preprocessing.schema.detect_date_order`).
    All or nothing, as for numbers: one value of another shape, or one that is
    no real date (``2016-02-30``), keeps the column text, because RMLMapper
    drops a triple whose literal does not fit its type. Dates with and without
    a time do not mix either. Blank values count as missing.
    """
    if not pd.api.types.is_string_dtype(series.dtype):
        return None
    present = series.dropna()
    if present.empty:
        return None
    # The common case, a column of names or codes, is decided on one value,
    # before the whole column is turned into text.
    if (first := str(present.iloc[0]).strip()) and not _date_shaped(first):
        return None
    text = _stripped(series).dropna()
    if text.empty or not _date_shaped(text.iloc[0]):
        return None
    values = pd.Series(pd.unique(text), dtype=object)
    if values.str.fullmatch(_ISO_DATE_TIME_TEXT).all():
        dates = DateText("xsd:dateTime")
    elif values.str.fullmatch(_ISO_DATE_TEXT).all():
        dates = DateText("xsd:date")
    elif values.str.fullmatch(_YEAR_LAST_TEXT).all():
        with_time = values.str.extract(_YEAR_LAST_TEXT)[4].notna()
        if with_time.all():
            datatype = "xsd:dateTime"
        elif not with_time.any():
            datatype = "xsd:date"
        else:
            return None
        order = detect_date_order(values)
        if order.dayfirst is None:
            return None  # undecidable or both orders: reading it would be a guess
        proof = order.day_first_example if order.dayfirst else order.month_first_example
        dates = DateText(datatype, order.dayfirst, proof)
    else:
        return None
    iso = dates.iso(values)
    if iso.isna().any():
        return None
    parsed = pd.to_datetime(iso, format="ISO8601", errors="coerce", utc=True)
    return dates if bool(parsed.notna().all()) else None


def date_notes(df: pd.DataFrame, names: Iterable[str]) -> list[str]:
    """One sentence for each referenced literal column whose text is read as dates."""
    resolver = _Resolver(df)
    notes = []
    for name in dict.fromkeys(names):
        if not name.startswith(LEX_PREFIX):
            continue
        column = resolver.column(name[len(LEX_PREFIX) :], name)
        dates = date_text(df[column])
        if dates is None:
            continue
        note = f"Typed the column '{column}' as dates ({dates.datatype}"
        if dates.dayfirst is None:
            notes.append(f"{note}, ISO 8601)")
            continue
        order = "day first" if dates.dayfirst else "month first"
        words = date_in_words(dates.proof, dayfirst=dates.dayfirst)
        notes.append(
            f"{note}), read {order}, recognised by '{dates.proof}'"
            + (f" ({words})" if words else "")
        )
    return notes


def _date_shaped(text: str) -> bool:
    return any(p.fullmatch(text) for p in (_ISO_DATE_TIME_TEXT, _ISO_DATE_TEXT, _YEAR_LAST_TEXT))


def _stripped(series: pd.Series) -> pd.Series:
    """The cells as stripped text, missing where a cell is missing or blank."""
    present = series.notna()
    out = pd.Series(None, index=series.index, dtype=object)
    if present.any():
        try:
            text = series[present].astype(str).str.strip()
        except (TypeError, ValueError):
            return out
        out[present] = text.where(text != "")
    return out


# ---------------------------------------------------------------------------
# Order
# ---------------------------------------------------------------------------
class _Order:
    """The event order all derived columns share.

    Events are ordered by timestamp within their case, ties keeping the input
    order. A row takes part in a chain only if it has a case, a timestamp and a
    value on that level: a missing resource leaves a gap that the chain
    bridges, so the resource before the gap is followed by the one after it.
    """

    def __init__(self, df: pd.DataFrame, cut_cases: Iterable = ()) -> None:
        self.df = df
        self.n = len(df)
        self._seq: Optional[np.ndarray] = None
        self.cut_cases = frozenset(cut_cases)
        self._cut_before: Optional[tuple[dict, np.ndarray]] = None

    def _require_standard_columns(self, what: str) -> None:
        """Raise :class:`MappingError` naming ``what`` if case or timestamp is missing."""
        missing = [c for c in (CASE_COLUMN, TIMESTAMP_COLUMN) if c not in self.df.columns]
        if missing:
            raise MappingError(
                f"{what} needs the standard column(s) {missing}, which the event "
                f"log lacks. Columns in the log: {list(self.df.columns)}"
            )

    def seq(self) -> np.ndarray:
        """Position of every event within its case (stable sort by case, time)."""
        if self._seq is None:
            self._require_standard_columns("The event position (__seq__)")
            frame = self.df[[CASE_COLUMN, TIMESTAMP_COLUMN]].copy()
            frame["__pos__"] = np.arange(self.n)
            frame = frame.sort_values([CASE_COLUMN, TIMESTAMP_COLUMN], kind="stable")
            ranks = frame.groupby(CASE_COLUMN, dropna=False, sort=False).cumcount()
            seq = np.empty(self.n, dtype=np.int64)
            seq[frame["__pos__"].to_numpy()] = ranks.to_numpy()
            self._seq = seq
        return self._seq

    def next_seq(self, across: bool = False) -> np.ndarray:
        """Position of the next event of the same case, for the event chain."""
        self._require_standard_columns("The trace (__next_seq__)")
        return self.chain(
            _ints_as_text(self.seq()),
            present=_present(text_values(self.df[CASE_COLUMN])),
            across=across,
        )

    def chain(
        self, values: np.ndarray, present: Optional[np.ndarray] = None, across: bool = False
    ) -> np.ndarray:
        """For every row in a chain, ``values`` of the next row in the same case.

        ``present`` says which rows have a node on this level; by default the
        rows whose value is not ``None``. With ``across`` the chain does not
        stop at the end of a case: the cases follow one another as in
        :meth:`next_case` (by start, ties by case id), so the last row of a
        case links to the first row of the next case that has one.
        """
        self._require_standard_columns("A directly-follows edge (__next__...)")
        out = np.full(self.n, None, dtype=object)
        case = self.df[CASE_COLUMN]
        timestamp = self.df[TIMESTAMP_COLUMN]
        mask = (
            (_present(values) if present is None else present)
            & case.notna().to_numpy()
            & timestamp.notna().to_numpy()
        )
        positions = np.flatnonzero(mask)
        if len(positions) < 2:
            return out
        case_values = case.to_numpy(dtype=object, copy=False)
        time_values = timestamp.to_numpy(dtype=object, copy=False)
        keys = pd.DataFrame({"part": [case_values[i] for i in positions]})
        keys["time"] = [time_values[i] for i in positions]
        keys["pos"] = positions
        by = ["part", "time"]
        if across:
            starts = self._case_starts()
            keys.insert(0, "start", [starts[i] for i in positions])
            by = ["start", "part", "time"]
        ordered = _sort(keys, by, "the directly-follows edges")
        rows = ordered["pos"].to_numpy()
        parts = ordered["part"].tolist()
        cut = self.cut_cases if across else frozenset()
        for k in range(1, len(rows)):
            if across:
                if not cut or parts[k] == parts[k - 1] or self._may_cross(parts[k - 1], parts[k]):
                    out[rows[k - 1]] = values[rows[k]]
            elif parts[k] == parts[k - 1]:
                out[rows[k - 1]] = values[rows[k]]
        return out

    def _may_cross(self, source: object, target: object) -> bool:
        """Whether a chain may run from case ``source`` into the later case ``target``.

        Not out of a cut case, and not over one: in the whole log the next value
        may lie in an event the rows leave out. Cases between the two count even
        where they have no value on this level here.
        """
        if source in self.cut_cases:
            return False
        if self._cut_before is None:
            # the cases in the order the chain visits them: by start, ties by case
            starts = (
                self.df.loc[self.df[CASE_COLUMN].notna()]
                .groupby(CASE_COLUMN, sort=False)[TIMESTAMP_COLUMN]
                .min()
                .dropna()
            )
            keys = pd.DataFrame({"start": starts.to_numpy(dtype=object), "part": starts.index.to_numpy(dtype=object)})
            cases = _sort(keys, ["start", "part"], "the directly-follows edges")["part"].tolist()
            rank = {case: i for i, case in enumerate(cases)}
            # cut_before[i]: how many cut cases come before position i
            cut_before = np.concatenate(([0], np.cumsum([case in self.cut_cases for case in cases])))
            self._cut_before = (rank, cut_before)
        rank, cut_before = self._cut_before
        first, last = rank[source], rank[target]
        return cut_before[last] - cut_before[first + 1] == 0

    def _case_starts(self) -> np.ndarray:
        """The first timestamp of each row's case, over all rows of the case."""
        return (
            self.df.groupby(CASE_COLUMN, dropna=False, sort=False)[TIMESTAMP_COLUMN]
            .transform("min")
            .to_numpy(dtype=object, copy=False)
        )

    def next_case(self) -> np.ndarray:
        """The case starting after this one, on one row per case.

        Cases are ordered by their first timestamp, ties by case id. The edge
        belongs to the case rather than to its events, so it is written once
        instead of once per event.
        """
        self._require_standard_columns("The case order (__next_case__)")
        out = np.full(self.n, None, dtype=object)
        case = self.df[CASE_COLUMN]
        case_text = text_values(case)
        starts = self.df.groupby(CASE_COLUMN, dropna=False, sort=False)[
            TIMESTAMP_COLUMN
        ].transform("min")
        mask = _present(case_text) & starts.notna().to_numpy()
        positions = np.flatnonzero(mask)
        if len(positions) < 2:
            return out
        start_values = starts.to_numpy(dtype=object, copy=False)
        case_values = case.to_numpy(dtype=object, copy=False)
        keys = pd.DataFrame({"start": [start_values[i] for i in positions]})
        keys["case"] = [case_values[i] for i in positions]
        keys["pos"] = positions
        ordered = _sort(keys, ["start", "case"], "the case order")
        rows = ordered["pos"].to_numpy()
        for k in range(1, len(rows)):
            source, target = case_text[rows[k - 1]], case_text[rows[k]]
            if source != target:
                out[rows[k - 1]] = target
        return out


def _present(values: np.ndarray) -> np.ndarray:
    """A boolean mask: True where a cell is not ``None``."""
    return np.fromiter((v is not None for v in values), dtype=bool, count=len(values))


def _sort(keys: pd.DataFrame, by: list[str], what: str) -> pd.DataFrame:
    """Sort stably by the columns ``by``.

    ``what`` names the step in the error raised for keys that cannot be compared.
    """
    try:
        return keys.sort_values(by, kind="stable")
    except TypeError as exc:
        raise MappingError(
            f"The rows for {what} cannot be ordered: case ids or timestamps "
            f"cannot be compared with each other ({exc})"
        ) from exc
