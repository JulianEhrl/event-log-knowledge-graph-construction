"""Measures what a log looks like, without changing it.

Produces a :class:`DataQualityReport`: event and case counts, missing values,
timestamp problems, and per column how many distinct values it holds and how
long they are, which is what the graph-size warnings are built on. The pipeline
profiles before *and* after preprocessing, so the user sees what changed. Works on
raw and normalised logs alike, hence the defensive timestamp checks.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Mapping, Optional

import pandas as pd

from elkg.text import clock_time, count, decimal, percent, plural

from .schema import (
    ACTIVITY_COLUMN,
    MAX_ACTIVITY_DISTINCT_RATIO,
    MIN_DISTINCT_TO_JUDGE,
    YEAR_FIRST_DATE,
    is_year_first,
    CASE_COLUMN,
    RESOURCE_COLUMN,
    TIMESTAMP_COLUMN,
    hashable_frame,
)

#: A column counts as near-unique once at least this share of its non-missing
#: values are distinct.
NEAR_UNIQUE_RATIO = 0.9

#: ...and it has at least this many distinct values. Below that a column cannot
#: inflate the graph no matter how unique it is, and calling a two-valued column
#: "near-unique" would be technically true but useless.
NEAR_UNIQUE_MIN_DISTINCT = 20

#: An average this close to one event per case means the table has no traces,
#: almost certainly a master-data table rather than an event log.
FLAT_LOG_EVENTS_PER_CASE = 1.05

#: Below this many events per case there is barely a process to mine, even
#: though the table is not literally flat. Measured need: ``Amazon_Sale_Report``
#: sits at 1.071 events/case, slips past the flat check and still produces
#: 2.99 M triples (more than the whole of BPI 2012) out of data that carries
#: almost no process information.
SPARSE_LOG_EVENTS_PER_CASE = 1.5

#: The other end: above this many events per case, a "case" is more likely a
#: person, a system or a department than a process instance. Measured need:
#: BPI 2012 with case id and resource swapped gives 68 "cases" of 3 591 events;
#: the real logs sit at 2.9-20 (BPI 2012, BPI 2013), BPI 2011 with its notably
#: long hospital traces at about 131.
LONG_LOG_EVENTS_PER_CASE = 1000

#: A resource column needs at least this many distinct values before
#: "more resources than cases" means anything; below it, tiny test logs with a
#: handful of cases would trip it.
SWAPPED_ROLES_MIN_RESOURCES = 20

#: Distinct unparsable values inspected when telling "out of representable
#: range" apart from "not a date at all". Sentinel dates repeat, so the distinct
#: values are few; the cap stops a column of pure garbage from costing a
#: per-value parse each.
OUT_OF_RANGE_SAMPLE = 1000

#: Values inspected per column when measuring value length (a size diagnostic,
#: not a census, because rendering every cell of a 260k-row log costs seconds).
VALUE_LENGTH_SAMPLE = 1000

#: Distinct ambiguous date strings named in the day/month warning. They repeat
#: heavily (a log covers few distinct days), so a handful names the pattern.
AMBIGUOUS_DATE_SAMPLE = 4

#: Distinct timestamps :func:`timestamp_precision` reads at most. Text is
#: parsed value by value, and the finest value shows up long before this.
PRECISION_SAMPLE = 10_000

#: :func:`timestamp_precision` in words, completing "The timestamps …".
PRECISION_WORDS = {
    "day": "carry only a date, no time of day",
    "minute": "are only precise to the minute",
    "second": "are precise to the second",
    "subsecond": "are precise to fractions of a second",
}

#: :func:`timestamp_precision` as a value in the report table.
PRECISION_LABELS = {
    "day": "day (date only)",
    "minute": "minute",
    "second": "second",
    "subsecond": "fraction of a second",
}


class ColumnKind(str, Enum):
    """How a column behaves value-wise, the basis for graph-size warnings.

    Both extremes cost triples without process information: ``CONSTANT`` gives
    one node plus a self-loop per case, ``NEAR_UNIQUE`` a node per event and a
    chain of degree-one edges. ``CATEGORICAL`` is the useful middle.
    """

    EMPTY = "empty"  # no non-missing values at all
    CONSTANT = "constant"  # exactly one distinct value
    CATEGORICAL = "categorical"  # a manageable set of repeating values
    NEAR_UNIQUE = "near_unique"  # (almost) one distinct value per event


@dataclass
class DataQualityReport:
    """Summary statistics describing the quality/shape of an event log."""

    n_events: int
    n_cases: int
    n_activities: int
    n_resources: int
    n_variants: int
    timespan_start: Optional[pd.Timestamp]
    timespan_end: Optional[pd.Timestamp]
    avg_events_per_case: float
    missing_per_column: dict[str, int]
    duplicate_events: int
    unparsable_timestamps: int
    naive_timestamps: int
    #: Events sharing case *and* timestamp with another event. Their mutual order is
    #: arbitrary, which is a warning sign for directly-follows edges (coarse timestamps).
    timestamp_ties: int
    #: Distinct non-missing values per column. Related to ``missing_per_column`` and
    #: ``n_events`` this says how many nodes a column would contribute to the graph;
    #: :func:`classify_columns` turns the raw numbers into a verdict.
    column_cardinality: dict[str, int]
    #: Longest string rendering per column, over a sample. Cardinality says how
    #: *many* nodes a column contributes, this says how *big* each one gets: a
    #: free-text column with few distinct values passes the cardinality check
    #: and still mints multi-kilobyte IRIs.
    column_max_length: dict[str, int] = field(default_factory=dict)
    #: Cases holding the ``timestamp_ties``: whether a few cases or nearly all.
    timestamp_tie_cases: int = 0
    #: How finely the timestamps record time (:func:`timestamp_precision`).
    #: Coarse timestamps are the usual reason for ties.
    timestamp_precision: Optional[str] = None

    def column_kinds(self) -> dict[str, ColumnKind]:
        """Classify every column (see :func:`classify_columns`)."""
        return classify_columns(self)

    def is_flat(self) -> bool:
        """True if the table has essentially one event per case.

        Such a table has no traces to mine: every case would become an isolated
        two-node fragment with no directly-follows edge. Usually it means a
        master-data table was loaded, or that the wrong column was picked as
        the case id.
        """
        return self.n_cases > 0 and self.avg_events_per_case < FLAT_LOG_EVENTS_PER_CASE

    def is_sparse(self) -> bool:
        """True if there are very few events per case without being flat.

        The weaker sibling of :meth:`is_flat`: such a log *does* produce
        directly-follows edges, just very few relative to its size, so the graph
        grows without the process model getting richer. Worth a hint, not an
        alarm.
        """
        return (
            self.n_cases > 0
            and not self.is_flat()
            and self.avg_events_per_case < SPARSE_LOG_EVENTS_PER_CASE
        )

    def is_long(self) -> bool:
        """True if the average case is implausibly long for a process instance.

        Usually the case column groups many instances together (a person, a
        system, a site). Checked against the real logs at hand, it only catches
        the grossest cases; :meth:`resources_outnumber_cases` is the sharper
        test for the most common mistake, swapping case id and resource.
        """
        return self.n_cases > 0 and self.avg_events_per_case >= LONG_LOG_EVENTS_PER_CASE

    def resources_outnumber_cases(self) -> bool:
        """True if there are more distinct resources than cases.

        In a process the relation runs the other way: few people handle many
        cases. Measured on BPI 2012 and the three BPI 2013 logs: with the roles
        as intended, resources are 19-39 % of the cases (0.5 % for BPI 2012);
        with case id and resource swapped, every one of the four trips this.
        The length test catches only BPI 2012 of those, the swapped BPI 2013
        logs have 10-46 events per case, as ordinary as any real log.
        """
        return (
            self.n_resources >= SWAPPED_ROLES_MIN_RESOURCES
            and self.n_resources > self.n_cases
        )

    def activities_look_like_ids(self) -> bool:
        """True if nearly every event has an activity of its own.

        Then the activity column holds a number or an id, not what was done:
        each "activity" becomes a node of its own, and the directly-follows
        edges between activities describe no process. Role detection does not
        propose such a column (:data:`MAX_ACTIVITY_DISTINCT_RATIO`), this
        catches it when a user picks one. Real logs stay far below the share:
        JUnit 4.12 has 182 activities on 938 events, BPI 2015 398 on 52 217.
        """
        return (
            self.n_activities >= MIN_DISTINCT_TO_JUDGE
            and self.n_activities >= MAX_ACTIVITY_DISTINCT_RATIO * self.n_events
        )

    def to_dict(self) -> dict:
        """Return a plain-dict representation (timestamps rendered as ISO strings)."""
        data = asdict(self)
        for key in ("timespan_start", "timespan_end"):
            value = data[key]
            data[key] = value.isoformat() if isinstance(value, pd.Timestamp) else None
        return data

    def rows(self, names: Optional[Mapping[str, str]] = None) -> list[tuple[str, object]]:
        """The report as ``(label, raw value)`` pairs, in display order.

        Values stay raw (ints, timestamps, the per-column missing counts as a
        dict) so each caller formats them for its medium: Markdown here, a
        table in the GUI. The missing-values row only appears when
        the report has per-column counts at all. ``names`` maps a column to
        the name a reader knows it by (the name in the file, where the
        preprocessing renamed it to a standard name).
        """
        names = names or {}
        rows: list[tuple[str, object]] = [
            ("Events", self.n_events),
            ("Cases", self.n_cases),
            ("Activities", self.n_activities),
            ("Resources", self.n_resources),
            ("Variants", self.n_variants),
            ("Events per case (mean)", self.avg_events_per_case),
            ("Time span from", self.timespan_start),
            ("Time span to", self.timespan_end),
            ("Duplicate events", self.duplicate_events),
            ("Unreadable timestamps", self.unparsable_timestamps),
            ("Timestamps without time zone", self.naive_timestamps),
            (
                "Timestamp precision",
                PRECISION_LABELS.get(self.timestamp_precision or ""),
            ),
            ("Events with the same case and timestamp", self.timestamp_ties),
        ]
        if self.missing_per_column:
            rows.append(
                (
                    "Missing values",
                    {names.get(col, col): n for col, n in self.missing_per_column.items() if n},
                )
            )
        return rows

    def to_markdown(self) -> str:
        """Render a compact Markdown table (for the CLI and reports)."""
        lines = ["| Figure | Value |", "| --- | --- |"]
        for label, value in self.rows():
            lines.append(f"| {label} | {_markdown_cell(value)} |")
        return "\n".join(lines)


def _markdown_cell(value: object) -> str:
    """One report value as a Markdown table cell, written like the GUI writes it:
    ``262,200``, ``20.0``, ``2011-09-30 22:38:44 UTC``."""
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return count(value)
    if isinstance(value, float):
        return decimal(value)
    if isinstance(value, pd.Timestamp):
        return clock_time(value)
    if isinstance(value, dict):
        return ", ".join(f"{col}: {_markdown_cell(n)}" for col, n in value.items()) or "none"
    return str(value)


def compare_markdown(
    before: DataQualityReport,
    after: DataQualityReport,
    names: Optional[Mapping[str, str]] = None,
) -> str:
    """Both reports as one Markdown table: Figure | Before | After preprocessing.

    For the report written beside the graph; the GUI shows the same pairs in
    its expander "All figures, before and after preprocessing". ``names`` as
    in :meth:`DataQualityReport.rows`.
    """
    after_rows = dict(after.rows(names))
    lines = [
        "| Figure | Before preprocessing | After preprocessing |",
        "| --- | --- | --- |",
    ]
    for label, value in before.rows(names):
        lines.append(
            f"| {label} | {_markdown_cell(value)} | {_markdown_cell(after_rows.get(label))} |"
        )
    return "\n".join(lines)


def tie_note(report: DataQualityReport) -> Optional[str]:
    """Say how many events share case and timestamp, and what that means.

    Their order in a case is not in the data: the pipeline keeps the order of
    the file, and so do the directly-follows edges between them. Bose et al.
    list such coarse timestamps as an imprecision, Suriadi et al. describe the
    groups as "form-based event capture". Measured on real logs: BPI 2011
    97.9 % (dates only), BPI 2015 Municipality 1 58.3 %, Sepsis 49.5 %,
    BPI 2012 9.7 %, BPI 2013 incidents none. A fact, not a warning: there is
    nothing to choose, and the clean BPI 2012 must stay free of warnings.
    ``None`` when no two events share case and timestamp.
    """
    if not report.timestamp_ties or not report.n_events:
        return None
    share = report.timestamp_ties / report.n_events
    shown = "less than 0.1%" if share < 0.001 else percent(share)
    cases = report.timestamp_tie_cases
    detail = count(report.timestamp_ties)
    if cases:
        detail += f" in {plural(cases, 'case')}"
    note = (
        f"{shown} of the events ({detail}) share case and timestamp with "
        "another event. Their order, and with it the directly-follows edges "
        "between them, follows the order in the file, not time."
    )
    if report.timestamp_precision == "day":
        note = f"The timestamps {PRECISION_WORDS['day']}. {note}"
    return note


def count_unparsable_timestamps(series: pd.Series) -> int:
    """Count non-missing values that cannot be parsed into a timestamp.

    On a parsed column that means counting ``NaT`` (missing and failed are no
    longer distinguishable); on a raw one, parse a copy and count the failures.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return int(series.isna().sum())
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    failed = parsed.isna() & series.notna()
    return int(failed.sum())


def out_of_range_timestamps(series: pd.Series) -> dict[str, int]:
    """Find timestamps that read fine but do not fit ``datetime64[ns]`` (1677-2262).

    The ``9999-12-31`` "still open" sentinel of ERP exports is coerced to
    ``NaT`` and then looks like a value that was never a date. The two need
    opposite advice: an unreadable value is a parsing problem (column,
    day-first, epoch unit), this one a range problem no option can fix.

    Only already-failed values are re-examined, and only their distinct forms,
    so a clean column costs one vector parse.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return {}  # already parsed: the raw values are gone
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "could not infer format"
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
    failed = series[parsed.isna() & series.notna()]
    if failed.empty:
        return {}

    counts = failed.astype(str).value_counts()
    out: dict[str, int] = {}
    for value, n in counts.head(OUT_OF_RANGE_SAMPLE).items():
        try:
            pd.to_datetime([value], errors="raise")
        except pd.errors.OutOfBoundsDatetime:
            out[str(value)] = int(n)
        except Exception:
            pass  # genuinely unparsable, not this function's business
    return out


@dataclass(frozen=True)
class AmbiguousDates:
    """Timestamps the current ``dayfirst`` setting is likely to read wrongly."""

    #: How many values are affected.
    n: int
    #: The distinct raw strings behind them, most frequent first (a sample).
    samples: dict[str, int] = field(default_factory=dict)
    #: How many distinct strings there are in total, to tell a capped sample
    #: from a complete one.
    n_distinct: int = 0

    def __bool__(self) -> bool:
        return self.n > 0


def ambiguous_dates(series: pd.Series, *, dayfirst: bool) -> AmbiguousDates:
    """Find text dates the current ``dayfirst`` setting is likely to misread.

    Day/month ambiguity is the one reading error that leaves no trace: every
    value parses, the log looks clean, and the dates are simply wrong. The test
    is empirical rather than format-guessing -- parse the column both ways and
    look at where the two disagree -- and the shape of the value then decides
    which setting is the risky one:

    * ``05.01.2024`` (year last) is genuinely ambiguous. Read month-first,
      5 Jan becomes 1 May, so it is reported while ``dayfirst`` is **off**.
    * ``2006-01-11`` (year first) is unambiguous by shape, yet pandas applies
      ``dayfirst`` to ISO dates too and turns 11 Jan into 1 Nov. A column that
      is *entirely* year-first is handled by the parser itself, which drops the
      flag there; what remains -- and is reported while ``dayfirst`` is **on**
      -- is a column that mixes both shapes, where no single setting is right.

    Values that only one setting can read at all (``25.01.2024`` month-first
    is ``NaT``) count as a disagreement too: there the damage is silent data
    loss rather than a shifted date.

    A column that is already parsed returns an empty result -- the raw text is
    gone and the reading decision has already been made -- and so does a log
    whose dates the setting cannot affect.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return AmbiguousDates(0)
    if dayfirst and is_year_first(series):
        # The parser drops the flag for such a column (see schema.parse_timestamps),
        # so nothing is misread and a warning here would contradict the result.
        return AmbiguousDates(0)
    with warnings.catch_warnings():
        # pandas warns that one of the two readings ignores the order it
        # inferred, and reading the column both ways is the point here.
        warnings.simplefilter("ignore")
        here = pd.to_datetime(series, errors="coerce", utc=True, dayfirst=dayfirst)
        there = pd.to_datetime(series, errors="coerce", utc=True, dayfirst=not dayfirst)
    # NaT != NaT, so a value neither setting can read must not count as a
    # disagreement: that is the "unparsable" diagnosis, not this one.
    differs = (here != there) & ~(here.isna() & there.isna()) & series.notna()
    if not differs.any():
        return AmbiguousDates(0)

    affected = series[differs].astype(str)
    # Only one shape is at risk per setting, and the other one is being read
    # correctly right now -- reporting it would cry wolf on every clean log.
    shaped_year_first = affected.str.match(YEAR_FIRST_DATE)
    affected = affected[shaped_year_first if dayfirst else ~shaped_year_first]
    if affected.empty:
        return AmbiguousDates(0)

    counts = affected.value_counts()
    samples = {str(v): int(c) for v, c in counts.head(AMBIGUOUS_DATE_SAMPLE).items()}
    return AmbiguousDates(len(affected), samples, len(counts))


def count_naive_timestamps(series: pd.Series, read: Optional[pd.Series] = None) -> int:
    """Count timestamps without timezone information.

    A parsed column is wholly aware or wholly naive, so the answer is 0 or all.
    Raw strings are parsed defensively, per value when offsets are mixed.

    ``read`` marks, row for row, the values the pipeline read as dates. Whether
    a value carries a zone does not depend on the order of day and month, but
    pandas' defaults cannot read ``25-01-2013`` after ``07-01-2013``, and
    without ``read`` such a value would not count. With ``read``, numbers count
    as aware: they are offsets from 1970 in UTC.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        tz = getattr(series.dtype, "tz", None)
        return int(series.notna().sum()) if tz is None else 0
    if read is not None and pd.api.types.is_numeric_dtype(series):
        return 0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "dayfirst=False was specified"
            parsed = pd.to_datetime(series, errors="coerce", utc=False)
        if pd.api.types.is_datetime64_any_dtype(parsed):
            tz = getattr(parsed.dtype, "tz", None)
            if tz is not None:
                return 0
            return int((read if read is not None else parsed.notna()).sum())
    except (ValueError, TypeError):
        pass  # mixed offsets, so fall back to per-value inspection below

    def is_naive(value) -> bool:
        """Whether one cell is a datetime without a timezone."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed_value = pd.to_datetime(value, utc=False)
        except (ValueError, TypeError):
            return False
        return pd.notna(parsed_value) and getattr(parsed_value, "tzinfo", None) is None

    return int(series.map(is_naive).sum())


def timestamp_precision(series: pd.Series) -> Optional[str]:
    """How finely ``series`` records time: ``day``, ``minute``, ``second`` or ``subsecond``.

    The finest value decides. A date without a time of day reads as midnight,
    and local midnight turns into 23:00 or 22:00 in UTC (pm4py delivers XES in
    UTC). So values without minutes and seconds count as dates when all of
    them are at 00:00, or when they cover at least three days on at most two
    different hours; one value at 10:00 proves nothing and counts as minutes.
    Text is parsed value by value; the order of day and month does not matter
    for the time of day. ``None`` for numbers and for a column that mostly
    does not read as dates.

    Tells repeated events apart from double records where the data cannot:
    two lab tests on the same day look identical in a log that keeps only the
    date, two clicks in the same millisecond hardly happened twice.
    """
    values = series.dropna()
    if values.empty:
        return None
    if pd.api.types.is_datetime64_any_dtype(values):
        parsed = values.drop_duplicates().head(PRECISION_SAMPLE)
    elif pd.api.types.is_numeric_dtype(values):
        return None  # epoch numbers carry no time of day to look at
    else:
        text = values.astype(str).drop_duplicates().head(PRECISION_SAMPLE)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "could not infer format"
            parsed = pd.to_datetime(text, errors="coerce", utc=True, format="mixed")
        if parsed.notna().sum() < 0.5 * len(text):
            return None
        parsed = parsed.dropna()
    times = parsed.dt
    if ((times.microsecond != 0) | (times.nanosecond != 0)).any():
        return "subsecond"
    if (times.second != 0).any():
        return "second"
    if (times.minute != 0).any():
        return "minute"
    hours = set(times.hour)
    if hours == {0} or (len(hours) <= 2 and times.normalize().nunique() >= 3):
        return "day"
    return "minute"


def _count_variants(
    df: pd.DataFrame, case_col: str, activity_col: str, parsed: Optional[pd.Series]
) -> int:
    """Count distinct trace variants (ordered activity sequences per case).

    ``parsed`` holds the timestamps that order the events, ``None`` when the
    log has none.
    """
    if case_col not in df.columns or activity_col not in df.columns:
        return 0
    frame = df[[case_col, activity_col]].copy()
    if parsed is not None:
        frame["_ts"] = parsed.to_numpy()
        frame = frame.sort_values([case_col, "_ts"], kind="stable")
    sequences = frame.groupby(case_col, sort=False)[activity_col].apply(tuple)
    return int(sequences.nunique())


def _missing_per_column(df: pd.DataFrame) -> dict[str, int]:
    """Missing-value count per column (robust to duplicate labels)."""
    result: dict[str, int] = {}
    for column, n in df.isna().sum().items():
        result[str(column)] = result.get(str(column), 0) + int(n)
    return result


def _column_cardinality(df: pd.DataFrame) -> dict[str, int]:
    """Distinct non-missing values per column, robust to duplicate labels.

    Unhashable cells (lists in some XES logs) are counted on their string
    rendering, which is exact enough for a size diagnostic.
    """
    result: dict[str, int] = {}
    for position in range(df.shape[1]):
        series = df.iloc[:, position]
        try:
            distinct = int(series.nunique(dropna=True))
        except TypeError:  # unhashable values (e.g. lists)
            distinct = int(series.dropna().astype(str).nunique())
        label = str(df.columns[position])
        result[label] = max(result.get(label, 0), distinct)
    return result


def _column_max_lengths(
    df: pd.DataFrame, sample: int = VALUE_LENGTH_SAMPLE
) -> dict[str, int]:
    """Longest string rendering per column, measured on the first ``sample`` values.

    Only a diagnostic: a column whose values are long makes long IRIs, whether
    or not it has many of them. Sampling keeps the cost negligible on large
    logs; duplicate column labels keep the larger value.
    """
    result: dict[str, int] = {}
    for position in range(df.shape[1]):
        series = df.iloc[:, position].dropna()
        if sample:
            series = series.head(sample)
        longest = int(series.astype(str).str.len().max()) if len(series) else 0
        label = str(df.columns[position])
        result[label] = max(result.get(label, 0), longest)
    return result


def _duplicate_events(df: pd.DataFrame) -> int:
    """Count fully duplicated rows, tolerating unhashable cell values.

    ``DataFrame.duplicated`` hashes every cell, which raises ``TypeError`` for
    the nested XES attributes pm4py maps to ``dict``/``list`` (the five CoSeLoG
    logs of the Zenodo collection crash exactly here). Note that
    ``Series.duplicated`` does *not* raise on such a column, so the offending
    columns have to be found by probing rather than by catching.

    Only those columns are compared on their string rendering, and only when
    one exists; the normal path is a plain ``duplicated()``.
    """
    return int(hashable_frame(df).duplicated().sum())


def classify_column(
    n_distinct: int,
    n_present: int,
    *,
    near_unique_ratio: float = NEAR_UNIQUE_RATIO,
    near_unique_min_distinct: int = NEAR_UNIQUE_MIN_DISTINCT,
) -> ColumnKind:
    """Classify one column from its distinct-value and non-missing counts."""
    if n_present <= 0 or n_distinct <= 0:
        return ColumnKind.EMPTY
    if n_distinct == 1:
        return ColumnKind.CONSTANT
    if (
        n_distinct >= near_unique_min_distinct
        and n_distinct / n_present >= near_unique_ratio
    ):
        return ColumnKind.NEAR_UNIQUE
    return ColumnKind.CATEGORICAL


def classify_columns(
    report: DataQualityReport,
    *,
    near_unique_ratio: float = NEAR_UNIQUE_RATIO,
    near_unique_min_distinct: int = NEAR_UNIQUE_MIN_DISTINCT,
) -> dict[str, ColumnKind]:
    """Classify every column of a profiled log.

    Kept separate from :func:`profile` on purpose: the report stays purely
    factual (counts straight from the data), and the interpretation, which
    involves thresholds and therefore judgement, is an explicit second step
    that callers can re-run with their own cut-offs.
    """
    return {
        column: classify_column(
            distinct,
            report.n_events - report.missing_per_column.get(column, 0),
            near_unique_ratio=near_unique_ratio,
            near_unique_min_distinct=near_unique_min_distinct,
        )
        for column, distinct in report.column_cardinality.items()
    }


def profile(
    df: pd.DataFrame,
    *,
    case_col: str = CASE_COLUMN,
    activity_col: str = ACTIVITY_COLUMN,
    timestamp_col: str = TIMESTAMP_COLUMN,
    resource_col: str = RESOURCE_COLUMN,
    timestamps: Optional[pd.Series] = None,
) -> DataQualityReport:
    """Compute a :class:`DataQualityReport` for ``df``.

    ``timestamps`` is the timestamp column as the pipeline read it, row for
    row with ``df``, for a ``df`` whose timestamps are still raw text or
    numbers. Every figure that depends on reading them (time span, unreadable
    values, ties, variants, precision) then uses that reading. Without it, raw
    text is parsed with pandas' defaults, which read ``07-01-2013`` month
    first and cannot read ``25-01-2013`` at all. The count of timestamps
    without a time zone always looks at the raw column, since it describes the
    file.
    """
    n_events = len(df)
    n_cases = int(df[case_col].nunique(dropna=True)) if case_col in df.columns else 0
    n_activities = (
        int(df[activity_col].nunique(dropna=True)) if activity_col in df.columns else 0
    )
    n_resources = (
        int(df[resource_col].nunique(dropna=True)) if resource_col in df.columns else 0
    )
    timespan_start: Optional[pd.Timestamp] = None
    timespan_end: Optional[pd.Timestamp] = None
    unparsable = 0
    naive = 0
    ties = 0
    tie_cases = 0
    precision: Optional[str] = None
    parsed: Optional[pd.Series] = None
    if timestamp_col in df.columns:
        ts = df[timestamp_col]
        if timestamps is not None:
            parsed = timestamps
            unparsable = int((parsed.isna().to_numpy() & ts.notna().to_numpy()).sum())
        elif pd.api.types.is_datetime64_any_dtype(ts):
            parsed = ts
            unparsable = count_unparsable_timestamps(ts)
        else:
            parsed = pd.to_datetime(ts, errors="coerce", utc=True)
            unparsable = count_unparsable_timestamps(ts)
        valid = parsed.dropna()
        if len(valid):
            timespan_start = valid.min()
            timespan_end = valid.max()
        naive = count_naive_timestamps(
            ts, read=parsed.notna() if timestamps is not None else None
        )
        # Raw numbers read as nanoseconds, which would pass for sub-second
        # precision. Without the epoch unit they have none to show.
        if timestamps is not None or not pd.api.types.is_numeric_dtype(ts):
            precision = timestamp_precision(valid)
        if case_col in df.columns:
            pairs = pd.DataFrame(
                {"case": df[case_col].to_numpy(), "ts": parsed.to_numpy()}
            ).dropna()
            tied = pairs.duplicated(keep=False)
            ties = int(tied.sum())
            tie_cases = int(pairs.loc[tied, "case"].nunique())
    n_variants = _count_variants(df, case_col, activity_col, parsed)

    avg_events_per_case = n_events / n_cases if n_cases else 0.0

    return DataQualityReport(
        n_events=n_events,
        n_cases=n_cases,
        n_activities=n_activities,
        n_resources=n_resources,
        n_variants=n_variants,
        timespan_start=timespan_start,
        timespan_end=timespan_end,
        avg_events_per_case=avg_events_per_case,
        missing_per_column=_missing_per_column(df),
        duplicate_events=_duplicate_events(df),
        unparsable_timestamps=unparsable,
        naive_timestamps=naive,
        timestamp_ties=ties,
        column_cardinality=_column_cardinality(df),
        column_max_length=_column_max_lengths(df),
        timestamp_tie_cases=tie_cases,
        timestamp_precision=precision,
    )
