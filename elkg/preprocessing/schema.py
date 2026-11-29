"""Turns an arbitrary table into a log with the pm4py standard column names.

Renames the columns the user assigned to a role, converts them to their
canonical types, and normalises timestamps to a single timezone, so everything
downstream can rely on one predictable schema.

Defensive about three things real logs get wrong: duplicate column labels,
where pandas keeps both and ``df["col"]`` then returns a frame; identifiers
read as floats (``123.0``, or worse, rounded); and timestamps whose format or
timezone is ambiguous, which would make the event order unsound. Also guesses
the column roles, as a proposal in the GUI and as the choice in the CLI.

Sits between :mod:`elkg.preprocessing.loader` and
:mod:`elkg.preprocessing.cleaning` in the preprocessing chain.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from pandas.errors import OutOfBoundsDatetime

from elkg.text import date_words, listing, plural

# ---------------------------------------------------------------------------
# Standard (pm4py / XES) column names. Keeping these central means the whole
# pipeline speaks one vocabulary and downstream pm4py calls "just work".
# ---------------------------------------------------------------------------
CASE_COLUMN = "case:concept:name"
ACTIVITY_COLUMN = "concept:name"
TIMESTAMP_COLUMN = "time:timestamp"
RESOURCE_COLUMN = "org:resource"

DEFAULT_REQUIRED_ROLES = (CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN)


class SchemaError(ValueError):
    """Raised when a log's schema cannot be normalised: a missing role, a mapped
    column that does not exist, or duplicates that cannot be resolved."""


@dataclass
class ColumnMapping:
    """Maps source column names to standard event-log roles. Only roles that are
    given get renamed; XES files usually need none."""

    case: Optional[str] = None
    activity: Optional[str] = None
    timestamp: Optional[str] = None
    resource: Optional[str] = None

    def role_items(self) -> list[tuple[str, str]]:
        """Return ``(source_column, standard_column)`` pairs for every set role."""
        roles = [
            (self.case, CASE_COLUMN),
            (self.activity, ACTIVITY_COLUMN),
            (self.timestamp, TIMESTAMP_COLUMN),
            (self.resource, RESOURCE_COLUMN),
        ]
        return [(src, std) for src, std in roles if src is not None]


# ---------------------------------------------------------------------------
# Column hygiene
# ---------------------------------------------------------------------------
def strip_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with surrounding whitespace stripped from labels."""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def find_duplicate_columns(df: pd.DataFrame) -> dict[str, int]:
    """Return ``{label: count}`` for every column label that appears more than once."""
    counts: dict[str, int] = {}
    for col in df.columns:
        counts[col] = counts.get(col, 0) + 1
    return {label: n for label, n in counts.items() if n > 1}


def dedupe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Resolve duplicate column labels by suffixing (``_2``, ``_3``, …).

    Early, because otherwise ``df["col"]`` quietly returns a frame later.
    """
    duplicates = find_duplicate_columns(df)
    if not duplicates:
        return df.copy()

    out = df.copy()
    original = {str(c) for c in df.columns}
    seen: dict[str, int] = {}
    used: set[str] = set()
    new_columns: list[str] = []
    for col in out.columns:
        if col not in duplicates:
            new_columns.append(col)
            used.add(str(col))
            continue
        seen[col] = seen.get(col, 0) + 1
        if seen[col] == 1:
            candidate = col
        else:
            # Count up until the name is free: a plain ``_2`` suffix can collide
            # with a column that already carries it (['foo','foo','foo_2']),
            # which would leave the frame with duplicates after de-duplication.
            n = seen[col]
            candidate = f"{col}_{n}"
            while candidate in original or candidate in used:
                n += 1
                candidate = f"{col}_{n}"
        new_columns.append(candidate)
        used.add(str(candidate))
    out.columns = new_columns
    return out


# ---------------------------------------------------------------------------
# Role mapping and validation
# ---------------------------------------------------------------------------
#: Appended to a column that already carries a standard name when another
#: column is assigned that role: ``time:timestamp`` becomes
#: ``time:timestamp (original)``. Readable in every report, and ``safe_name``
#: turns it into ``time_timestamp_original`` for the mapping.
DISPLACED_SUFFIX = " (original)"


def plan_renames(df: pd.DataFrame, mapping: ColumnMapping) -> dict[str, str]:
    """Every column the role mapping renames, as ``{old: new}``.

    Besides the role columns this includes the ones they displace. A CSV
    exported by this tool, or any XES log, already has a ``time:timestamp``;
    picking ``case:REG_DATE`` as the timestamp instead would leave two
    columns of that name, and pandas fails much later with "cannot assemble
    with duplicate keys". The displaced column keeps its data under
    ``<name> (original)`` and becomes an ordinary attribute. A swap (case and
    activity exchanged) displaces nothing, because both sides are renamed.
    Columns assigned to their own role are left out: nothing changes.

    :raises SchemaError: on a missing column, or one column in two roles.
        ``rename`` would keep only the last, and the other role would be
        reported as missing, pointing at the wrong problem.
    """
    rename: dict[str, str] = {}
    for source, standard in mapping.role_items():
        if source not in df.columns:
            raise SchemaError(
                f"The column {source!r} assigned to the role {standard!r} does "
                f"not exist. Columns in the log: {list(df.columns)}"
            )
        if source in rename:
            raise SchemaError(
                f"The column {source!r} is assigned to two roles "
                f"({rename[source]!r} and {standard!r}). Every role needs a "
                "column of its own."
            )
        rename[source] = standard

    taken = {str(c) for c in df.columns if c not in rename} | set(rename.values())
    for standard in list(rename.values()):
        if standard not in df.columns or standard in rename:
            continue
        candidate, n = f"{standard}{DISPLACED_SUFFIX}", 1
        while candidate in taken:
            n += 1
            candidate = f"{standard}{DISPLACED_SUFFIX[:-1]} {n})"
        rename[standard] = candidate
        taken.add(candidate)
    return {old: new for old, new in rename.items() if old != new}


def validate_required_roles(
    df: pd.DataFrame, required: tuple[str, ...] = DEFAULT_REQUIRED_ROLES
) -> None:
    """Raise :class:`SchemaError` if any required standard column is missing.

    The error keeps the missing roles in ``missing_roles``, so the command line
    can name its options for them.
    """
    missing = [role for role in required if role not in df.columns]
    if missing:
        words = listing([_REQUIRED_ROLE_WORDS.get(role, f"'{role}'") for role in missing])
        error = SchemaError(
            f"No column was found or chosen for the {words}. "
            f"Columns in the log: {list(df.columns)}."
        )
        error.missing_roles = tuple(missing)
        raise error


#: The required roles as a message names them.
_REQUIRED_ROLE_WORDS = {
    CASE_COLUMN: "case ID",
    ACTIVITY_COLUMN: "activity",
    TIMESTAMP_COLUMN: "timestamp",
}


# ---------------------------------------------------------------------------
# Type coercion
# ---------------------------------------------------------------------------
#: Largest integer a float64 represents exactly (2**53). Beyond it, distinct
#: ids round to the same float, and pandas silently picks float64 for any
#: integer column that has a gap.
MAX_EXACT_FLOAT_INT = 2**53


def unhashable_columns(df: pd.DataFrame) -> list[int]:
    """Positions of columns holding values pandas cannot hash.

    pm4py maps nested XES attributes to ``dict``, which makes ``duplicated`` and
    friends raise. ``Series.duplicated`` does *not* raise on one, so the columns
    must be found by probing rather than by catching.
    """
    positions = []
    for position in range(df.shape[1]):
        series = df.iloc[:, position]
        if not pd.api.types.is_object_dtype(series):
            continue
        for value in series.to_numpy():
            try:
                hash(value)
            except TypeError:
                positions.append(position)
                break
    return positions


def hashable_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` unchanged, or a copy with unhashable columns stringified.
    The common case costs one dtype check per column and no copy."""
    positions = unhashable_columns(df)
    if not positions:
        return df
    out = df.copy()
    for position in positions:
        out.isetitem(position, out.iloc[:, position].astype(str))
    return out


def imprecise_numeric_ids(series: pd.Series) -> int:
    """Count values in a float column that float64 cannot represent exactly.

    pandas picks float64 for an id column as soon as one value is missing, and
    then rounds everything beyond 2**53: two distinct ids collapse into one
    case with no error anywhere. Hits document, ticket and account numbers.
    """
    if not pd.api.types.is_float_dtype(series):
        return 0
    values = series.dropna()
    if values.empty:
        return 0
    return int((values.abs() >= MAX_EXACT_FLOAT_INT).sum())


def _to_clean_string(series: pd.Series) -> pd.Series:
    """Cast identifiers to stripped strings, keeping NA. Integral floats lose the
    decimal tail (``123.0`` → ``"123"``), an artefact of gappy id columns."""

    def convert(value):
        """Turn one cell into a clean string (or NA), without float artefacts."""
        try:
            if pd.isna(value):
                return pd.NA
        except (TypeError, ValueError):
            pass  # array-like / unhashable cell, so fall through and stringify
        if isinstance(value, float) and float(value).is_integer():
            value = int(value)
        return str(value).strip()

    if isinstance(series.dtype, pd.Int64Dtype):
        # ``map`` hands nullable integers over as floats, so 9007199254740993
        # would come back as ...992. Their text is exact, and NA stays NA.
        return series.astype("string").astype(object)
    return series.map(convert)


#: Epoch units offered/detected for numeric timestamp columns, coarsest first.
EPOCH_UNITS: tuple[str, ...] = ("s", "ms", "us", "ns")

#: The units as the messages name them.
EPOCH_UNIT_WORDS: dict[str, str] = {
    "s": "seconds",
    "ms": "milliseconds",
    "us": "microseconds",
    "ns": "nanoseconds",
}

#: A guessed epoch unit is only accepted if it puts the data in this year range.
_PLAUSIBLE_YEARS = (1990, 2100)


#: Share of a text column that must parse as a number before it is considered
#: an epoch column written as strings.
_EPOCH_TEXT_RATIO = 0.99


def _as_epoch_numbers(series: pd.Series) -> Optional[pd.Series]:
    """Return the column as numbers if it plausibly holds epoch offsets.

    Digit strings count too (``"1700000000000"``): left alone they parse to
    ``NaT`` and every event is dropped. Only an all-numeric column qualifies, so
    one stray number in a date column cannot flip the interpretation.
    """
    if pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_bool_dtype(series):
        return None
    values = series.dropna()
    if values.empty:
        return None
    if pd.api.types.is_numeric_dtype(series):
        return values
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return None
    numbers = pd.to_numeric(values, errors="coerce")
    if numbers.notna().sum() < _EPOCH_TEXT_RATIO * len(values):
        return None
    return numbers.dropna()


def detect_epoch_unit(series: pd.Series) -> Optional[str]:
    """Guess the unit of an epoch timestamp column, or ``None``.

    ``pd.to_datetime`` reads a bare number as *nanoseconds*, so the ordinary
    Unix timestamp ``1700000000`` (Nov 2023) becomes ``1970-01-01 00:00:01.7``.
    Order survives, but every timespan and ``xsd:dateTime`` literal is wrong and
    nothing complains. Picks the unit that puts the median inside
    :data:`_PLAUSIBLE_YEARS`; ``None`` when none is plausible, rather than
    guessing.
    """
    values = _as_epoch_numbers(series)
    if values is None or values.empty:
        return None
    median = float(values.median())
    low, high = _PLAUSIBLE_YEARS
    for unit in EPOCH_UNITS:
        try:
            moment = pd.to_datetime(median, unit=unit)
        except (ValueError, OverflowError, OutOfBoundsDatetime):
            continue
        if low <= moment.year <= high:
            return unit
    return None


#: A value whose first field is a four-digit year: ``2024-01-05``. ISO 8601
#: fixes the field order, so such a date is unambiguous by shape.
YEAR_FIRST_DATE = re.compile(r"^\s*\d{4}[-/.]")


def is_year_first(series: pd.Series) -> bool:
    """True when every non-missing value starts with a four-digit year.

    Those values are unambiguous, so ``dayfirst`` has nothing to decide about
    them -- but pandas applies it regardless and swaps the last two fields,
    turning 11 January into 1 November and dropping anything above the 12th
    outright. The whole column has to qualify: one day-first value means this
    is not an ISO column and the caller's setting has to stand.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return False
    values = series.dropna()
    if values.empty:
        return False
    return bool(values.astype(str).str.match(YEAR_FIRST_DATE).all())


#: An ISO 8601 date, with or without time, fraction and offset: ``2016-01-15``,
#: ``2015-09-15 10:11:36``, ``2011-10-01T00:38:44.546+02:00``.
ISO_DATE = re.compile(r"^\s*\d{4}-\d{2}-\d{2}")


def is_iso(series: pd.Series) -> bool:
    """True when every non-blank value starts with an ISO 8601 date."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return False
    values = series.dropna().astype(str)
    values = values[values.str.strip() != ""]
    return bool(len(values)) and bool(values.str.match(ISO_DATE).all())


#: A date with the year last and day and month in some order: ``05.01.2024``,
#: ``9-3-10``, ``04/30/22``. The two captured fields decide the order.
YEAR_LAST_DATE = re.compile(r"^\s*(\d{1,2})[-./](\d{1,2})[-./]\d{2,4}(?!\d)")


@dataclass(frozen=True)
class DateOrder:
    """What a text timestamp column says about the order of day and month.

    Only a field above 12 decides: ``25.03.2010`` can only be day first,
    ``03/25/2010`` only month first. A column in which every value keeps both
    fields at 12 or below (``05.01.2024``) cannot tell, and no rule can.
    """

    #: The first value with the year last; ``None`` when the question does not
    #: arise (ISO dates, epoch numbers, an already parsed column).
    example: Optional[str] = None
    #: A value only day first can read (first field 13 to 31).
    day_first_example: Optional[str] = None
    #: A value only month first can read (second field 13 to 31).
    month_first_example: Optional[str] = None

    @property
    def dayfirst(self) -> Optional[bool]:
        """True or False when the column proves the order, else ``None``."""
        if (self.day_first_example is None) == (self.month_first_example is None):
            return None
        return self.day_first_example is not None

    @property
    def conflicting(self) -> bool:
        """Both orders occur, so no single setting reads every value."""
        return self.day_first_example is not None and self.month_first_example is not None

    @property
    def undecidable(self) -> bool:
        """Day/month values that read either way, with nothing to tell them apart."""
        return (
            self.example is not None
            and self.day_first_example is None
            and self.month_first_example is None
        )


def detect_date_order(series: pd.Series) -> DateOrder:
    """Find out from the values whether a date column puts the day or the month first.

    pandas takes the order from ``dayfirst`` alone and fixes the format on the
    first value. A German column that starts with ``07-01-2013`` is then read
    month first throughout: 7 January becomes 1 July, and ``25-01-2013`` is
    unreadable. In BPI 2014 that was 282 913 of 466 737 events. One value with
    a day above 12 settles the question for the whole column, so it is decided
    here rather than asked. Looks at the distinct values only.
    """
    if pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return DateOrder()
    values = pd.Series(series.dropna().unique()).astype(str).str.strip()
    fields = values.str.extract(YEAR_LAST_DATE)
    shaped = fields[0].notna()
    if not shaped.any():
        return DateOrder()
    first = pd.to_numeric(fields[0])
    second = pd.to_numeric(fields[1])

    def first_of(mask: pd.Series) -> Optional[str]:
        """The first value selected by ``mask``, or None."""
        hits = values[mask]
        return str(hits.iloc[0]) if len(hits) else None

    return DateOrder(
        example=first_of(shaped),
        day_first_example=first_of((first > 12) & (first <= 31) & (second <= 12)),
        month_first_example=first_of((second > 12) & (second <= 31) & (first <= 12)),
    )


def date_in_words(value: str, *, dayfirst: bool) -> Optional[str]:
    """``value`` read with the given order, as a date in words: ``5 January 2024``.

    For messages that have to show what a setting does to a concrete value.
    ``None`` when the value does not read as a date.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "could not infer format"
        moment = pd.to_datetime(value, dayfirst=dayfirst, errors="coerce")
    if pd.isna(moment):
        return None
    return date_words(moment)


def _to_datetime(
    series: pd.Series,
    kwargs: dict,
    assume_tz: str = "UTC",
    notes: Optional[list[str]] = None,
) -> pd.Series:
    """``pd.to_datetime`` that survives mixed offsets.

    A column with one offset or none parses as it is. Mixed offsets come back
    as objects and are read again as UTC. Values without an offset among them
    are clock times like those of a column without any, so they are read in
    ``assume_tz`` as well, not as UTC: read as UTC they would shift against
    the values with an offset, and their events would change order without a
    word.
    Such a mix is appended to ``notes``.
    """
    with warnings.catch_warnings():
        # The mix is handled below; pandas only announces that it will refuse it.
        warnings.filterwarnings("ignore", ".*mixed time zones", FutureWarning)
        try:
            parsed = pd.to_datetime(series, utc=False, **kwargs)
        except (ValueError, TypeError):
            parsed = None
    if parsed is not None and pd.api.types.is_datetime64_any_dtype(parsed):
        return parsed
    aware = pd.to_datetime(series, utc=True, **kwargs)
    if parsed is None:
        # Newer pandas refuses the mix instead of returning objects: read each
        # distinct value on its own to learn which ones carry an offset.
        lookup = {v: pd.to_datetime(v, **kwargs) for v in series.dropna().unique()}
        parsed = series.map(lookup)
    naive = parsed.map(lambda v: pd.notna(v) and getattr(v, "tzinfo", None) is None)
    naive = naive.astype(bool)
    if not naive.any():
        return aware
    local = ensure_timezone(
        pd.to_datetime(parsed[naive]), assume_tz, target_tz="UTC", notes=notes
    )
    out = aware.copy()
    out.loc[naive] = local
    if notes is not None:
        with_offset = parsed[~naive & aware.notna()]
        notes.append(
            f"The timestamp column mixes {plural(int(naive.sum()), 'value')} "
            f"without a time zone (e.g. '{series[naive].iloc[0]}') with "
            f"{plural(len(with_offset), 'value')} with one"
            + (f" (e.g. '{series[with_offset.index[0]]}')" if len(with_offset) else "")
            + f". The ones without were read as {assume_tz}. If they were "
            "recorded elsewhere, choose that time zone, or the order of the "
            "events can be wrong."
        )
    return out


def parse_timestamps(
    series: pd.Series,
    *,
    dayfirst: bool = False,
    fmt: Optional[str] = None,
    unit: Optional[str] = None,
    assume_tz: str = "UTC",
    notes: Optional[list[str]] = None,
) -> pd.Series:
    """Parse a column into datetime, tolerating mixed timezone offsets.

    ``dayfirst`` reads ambiguous dates day-first (``05.01.2024`` → 5 Jan);
    without it pandas assumes month-first and misreads them silently. ``fmt``
    wins over ``dayfirst``, and ``unit`` reads a numeric column as an epoch
    offset (``None`` = detect).

    Unparsable values become ``NaT``, never a silent drop. Plain parse first; on
    object dtype (the sign of mixed offsets) retry with ``utc=True``. A value in
    a different format than the rest also becomes ``NaT``: guessing per value
    could misread ambiguous dates, so counting them is the honest option. The
    one exception is ISO 8601, where a strict parser exists: pandas fixes the
    format on the first value, so ``2015-09-15 10:11:36`` failed beside
    ``2016-01-15 07:51:40.967`` (BPI 2016 Clicks, 49 443 events). A column of
    ISO dates that lost values is read again with that parser.

    ``assume_tz`` and ``notes`` only matter for a column that mixes values with
    and without an offset: the ones without are read in ``assume_tz``, and the
    mix is appended to ``notes`` (see :func:`_to_datetime`).
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    if fmt is None:
        epoch_unit = unit if unit is not None else detect_epoch_unit(series)
        if epoch_unit is not None:
            # to_datetime(unit=...) needs numbers, not digit strings.
            numbers = pd.to_numeric(series, errors="coerce")
            return pd.to_datetime(numbers, unit=epoch_unit, errors="coerce", utc=True)
    kwargs: dict = {"errors": "coerce"}
    if fmt is not None:
        kwargs["format"] = fmt
    else:
        # An ISO column has no day/month to swap, yet pandas swaps it anyway.
        # Short-circuits, so the scan only costs anything when dayfirst is set.
        kwargs["dayfirst"] = dayfirst and not is_year_first(series)
    found: list[str] = []
    parsed = _to_datetime(series, kwargs, assume_tz, found)
    if fmt is None and (parsed.isna() & series.notna()).any():
        if is_iso(series):
            found = []  # the second reading replaces the first, and so do its notes
            parsed = _to_datetime(
                series, {"errors": "coerce", "format": "ISO8601"}, assume_tz, found
            )
        else:
            parsed = _reread_year_last(series, parsed, dayfirst=kwargs["dayfirst"])
    if notes is not None:
        notes.extend(found)
    return parsed


def _reread_year_last(series: pd.Series, parsed: pd.Series, *, dayfirst: bool) -> pd.Series:
    """Read the failed year-last values one by one, in the order already chosen.

    pandas fixes one format on the first value, so ``04-30-22`` fails beside
    ``04-12-2022`` (Amazon Sale Report: 57 % of the events, depending only on
    which row comes first). Per-value parsing guesses nothing here: the order
    of day and month is the one the whole column is read with, and ISO values,
    where dateutil would swap fields, are not touched.
    """
    failed = series[parsed.isna() & series.notna()].astype(str).str.strip()
    shaped = failed[failed.str.match(YEAR_LAST_DATE)]
    if shaped.empty:
        return parsed
    distinct = pd.Series(shaped.unique())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "could not infer format"
        again = pd.to_datetime(distinct, format="mixed", dayfirst=dayfirst, errors="coerce")
    tz = getattr(parsed.dtype, "tz", None)
    if not pd.api.types.is_datetime64_any_dtype(again) or getattr(again.dtype, "tz", None) != tz:
        return parsed  # offsets among them: leave the values unread rather than shift them
    lookup = dict(zip(distinct, again))
    out = parsed.copy()
    out.loc[shaped.index] = shaped.map(lookup).to_numpy()
    return out


def ensure_timezone(
    series: pd.Series,
    assume_tz: str = "UTC",
    target_tz: str = "UTC",
    notes: Optional[list[str]] = None,
) -> pd.Series:
    """Return a timezone-aware series in ``target_tz``. Naive values are localised
    to ``assume_tz``.

    Twice a year a local clock is ambiguous: at the switch to summer time an
    hour does not exist, at the switch back one hour exists twice. The value
    alone cannot say which instant is meant, and turning such values into
    ``NaT`` would drop their events (a date whose midnight is skipped, as in
    America/Sao_Paulo). Both are resolved so the order
    of the naive values survives: a value in the missing hour moves to its end,
    a value in the doubled hour counts as standard time. Their clock time can
    be off by up to an hour, which is appended to ``notes``.
    """
    if not pd.api.types.is_datetime64_any_dtype(series):
        raise SchemaError("ensure_timezone() expects a datetime column")
    tz = getattr(series.dtype, "tz", None)
    if tz is None:
        standard_time = np.zeros(len(series), dtype=bool)
        localized = series.dt.tz_localize(
            assume_tz, ambiguous=standard_time, nonexistent="shift_forward"
        )
        if notes is not None and assume_tz != "UTC":
            notes.extend(_clock_change_notes(series, assume_tz, standard_time))
        series = localized
    if target_tz is not None:
        series = series.dt.tz_convert(target_tz)
    return series


def _clock_change_notes(series: pd.Series, tz: str, standard_time: np.ndarray) -> list[str]:
    """Say which naive values fell into a skipped or a doubled hour of ``tz``."""
    present = series.notna()
    doubled = series[present & series.dt.tz_localize(
        tz, ambiguous="NaT", nonexistent="shift_forward"
    ).isna()]
    skipped = series[present & series.dt.tz_localize(
        tz, ambiguous=standard_time, nonexistent="NaT"
    ).isna()]
    def lies(values: pd.Series) -> tuple[str, str]:
        """The verb and pronoun that agree with the number of timestamps."""
        one = len(values) == 1
        return (
            f"{plural(len(values), 'timestamp')} {'falls' if one else 'fall'}",
            "it was" if one else "they were",
        )

    parts = []
    if len(skipped):
        subject, moved = lies(skipped)
        parts.append(
            f"{subject} into the hour that {tz} skips when the clocks go "
            f"forward (e.g. '{skipped.iloc[0]}'); {moved} moved to the end of "
            "that hour."
        )
    if len(doubled):
        subject, read = lies(doubled)
        parts.append(
            f"{subject} into the hour that {tz} has twice when the clocks go "
            f"back (e.g. '{doubled.iloc[0]}'); {read} read as standard time."
        )
    if not parts:
        return []
    return [
        " ".join(parts)
        + " The order of the events is kept, but the clock time of these "
        "values can be off by up to an hour."
    ]


def coerce_types(
    df: pd.DataFrame,
    assume_tz: str = "UTC",
    target_tz: str = "UTC",
    *,
    dayfirst: bool = False,
    timestamp_format: Optional[str] = None,
    timestamp_unit: Optional[str] = None,
    notes: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Coerce the standard columns: identifiers to clean strings, the timestamp to
    tz-aware datetime. Attribute columns are left exactly as they are. ``notes``
    collects what :func:`ensure_timezone` has to report."""
    out = df.copy()
    for col in (CASE_COLUMN, ACTIVITY_COLUMN, RESOURCE_COLUMN):
        if col in out.columns:
            out[col] = _to_clean_string(out[col])
    if TIMESTAMP_COLUMN in out.columns:
        out[TIMESTAMP_COLUMN] = ensure_timezone(
            parse_timestamps(
                out[TIMESTAMP_COLUMN],
                dayfirst=dayfirst,
                fmt=timestamp_format,
                unit=timestamp_unit,
                assume_tz=assume_tz,
                notes=notes,
            ),
            assume_tz=assume_tz,
            target_tz=target_tz,
            notes=notes,
        )
    return out


# ---------------------------------------------------------------------------
# Auto-detection (proposes the role columns for the GUI and the CLI)
#
# Hints are matched on *word boundaries*, not raw substrings, so ``"downtime"``
# does not match the timestamp hint ``"time"``. German column names are included
# because logs from the DACH region frequently use them (Fall, Vorgang, …).
# ---------------------------------------------------------------------------
_CASE_HINTS = [
    "case:concept:name", "case_id", "caseid", "case", "case id",
    "trace_id", "traceid", "trace",
    # Domain-specific case identifiers. Measured need: in the Zenodo collection
    # ("A Collection of Publicly Available Event Logs") 10 of 12 CSV logs had a
    # case column no generic hint matched, so every one of them needed manual
    # assignment.
    "order id", "incident id", "interaction id", "service component id",
    "request id", "recording id", "lawsuit", "dossier", "complaint",
    "patient", "ticket", "claim",
    # BPI 2016 keys clicks, questions and messages by customer or web session.
    # Customer first: one customer's case spans several sessions.
    "customer id", "session id",
    # German
    "fallnummer", "fall_id", "fallid", "fall-id", "fall",
    "vorgangsnummer", "vorgangsid", "aktennummer", "geschäftsfall", "geschaeftsfall",
    "belegnummer", "auftragsnummer", "kundennummer", "antragsnummer",
]
_ACTIVITY_HINTS = [
    "concept:name", "activity_name", "activityname", "activity",
    "action", "event", "task", "operation",
    # From the same collection: activity columns called Status, movement,
    # Message or "Step Name". Deliberately last, so a column literally named
    # "Activity" must keep winning over a "Status" column in the same log.
    "step name", "step", "movement", "message", "status",
    # Click logs name the visited page (BPI 2016: PAGE_NAME).
    "page name",
    # German
    "aktivität", "aktivitaet", "aktion", "vorgang", "schritt", "arbeitsschritt",
    "prozessschritt", "ereignis", "tätigkeit", "taetigkeit",
]
# Completion-flavoured names come first: interval logs carry both a start and a
# complete timestamp, and one event per *completed* activity is the usual
# convention. Without this ordering the generic "timestamp" hint would match
# whichever of the two columns happens to come first in the file, and the
# choice silently decides the event order and therefore every DF edge.
_TIMESTAMP_HINTS = [
    "time:timestamp",
    "complete_timestamp", "completetime", "end_timestamp", "endtime",
    "timestamp", "event_time", "eventtime", "datetime",
    "start_timestamp", "time", "date",
    # German
    "zeitstempel", "zeitpunkt", "endzeit", "zeit", "uhrzeit", "datum",
    "startzeit", "erstellungsdatum", "buchungsdatum",
]
_RESOURCE_HINTS = [
    "org:resource", "resource", "user", "employee", "agent",
    # German
    "ressource", "bearbeiter", "sachbearbeiter", "benutzer", "mitarbeiter",
    "anwender", "nutzer",
]


def _tokenize(label: str) -> list[str]:
    """Split a column label into lowercased tokens, on punctuation, underscores and
    camelCase, so ``completeTimestamp`` yields ``["complete", "timestamp"]``.

    Keeps umlauts, and keeps ``"downtime"`` a single token, so it cannot match
    the hint ``"time"`` the way a substring check would.
    """
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(label))
    return re.findall(r"[^\W_]+", spaced.lower(), flags=re.UNICODE)


def _contains_subsequence(tokens: list[str], sub: list[str]) -> bool:
    """True if ``sub`` appears as a contiguous run inside ``tokens``."""
    if not sub:
        return False
    n = len(sub)
    return any(tokens[i : i + n] == sub for i in range(len(tokens) - n + 1))


def _match_hints_all(
    columns: list[str], hints: list[str], *, allow_id_columns: bool = True
) -> list[str]:
    """All columns plausible for a role, best match first.

    Two tiers, hints tried in priority order:

    1. **Exact**: the (stripped, lower-cased) label equals a hint.
    2. **Token**: a single-token hint occurs as a whole token in the label, or a
       multi-token hint occurs as a contiguous token run. This is what makes matching
       word-boundary aware.

    With ``allow_id_columns=False`` any column carrying an ``id`` token is skipped in
    the token tier, because an ``event_id`` column is an identifier, not an activity name or a
    timestamp. Case detection keeps ``allow_id_columns=True`` because a case *is* an id.

    Returning the whole ranking rather than just the winner lets callers tell
    "one obvious column" from "several equally plausible ones". Without it the
    column order alone would decide, silently.
    """
    tokenized = [(orig, str(orig).strip().lower(), _tokenize(orig)) for orig in columns]
    hint_tokens = [(h, _tokenize(h)) for h in hints]
    ranked: list[str] = []

    def remember(column: str) -> None:
        """Add a column to the ranking unless it is already there."""
        if column not in ranked:
            ranked.append(column)

    for hint, _ in hint_tokens:  # tier 1: exact label
        for orig, label, _tok in tokenized:
            if label == hint:
                remember(orig)

    for hint, htok in hint_tokens:  # tier 2: whole-token / token-run
        for orig, _label, tok in tokenized:
            if not allow_id_columns and "id" in tok:
                continue
            if len(htok) == 1:
                if htok[0] in tok:
                    remember(orig)
            elif _contains_subsequence(tok, htok):
                remember(orig)
    return ranked


#: Role name → (hint list, whether id-like columns may match).
_ROLE_HINTS: dict[str, tuple[list[str], bool]] = {
    "case": (_CASE_HINTS, True),
    "activity": (_ACTIVITY_HINTS, False),
    "timestamp": (_TIMESTAMP_HINTS, False),
    "resource": (_RESOURCE_HINTS, True),
}


def role_candidates(df: pd.DataFrame) -> dict[str, list[str]]:
    """All plausible columns per role, best guess first.

    :func:`auto_detect_columns` only reports the winner, which hides the case
    that matters: a log carrying both ``Start Timestamp`` and ``Complete
    Timestamp`` has two equally plausible timestamp columns, and picking the
    wrong one reverses nothing less than the event order. The GUI uses this to
    say "there are others" instead of quietly deciding.

    The names propose, the values veto. Mostly empty columns are left out of
    the mandatory roles (:data:`MIN_ROLE_FILL_RATIO`). A column of dates or
    times of day is a candidate for the timestamp only, and a column of bare
    times of day not even for that (:data:`TIME_VALUE_RATIO`). A column of
    almost only different values is no activity
    (:data:`MAX_ACTIVITY_DISTINCT_RATIO`).
    """
    columns = [str(c) for c in df.columns]
    ranked = {
        role: _match_hints_all(columns, hints, allow_id_columns=allow_ids)
        for role, (hints, allow_ids) in _ROLE_HINTS.items()
    }
    for role in _MANDATORY_ROLES:
        ranked[role] = [c for c in ranked[role] if not _mostly_empty(df, c)]
    shares = {c: time_shares(_column(df, c)) for c in set().union(*ranked.values())}
    for role in ("case", "activity", "resource"):
        ranked[role] = [c for c in ranked[role] if sum(shares[c]) < TIME_VALUE_RATIO]
    ranked["timestamp"] = [c for c in ranked["timestamp"] if shares[c][1] < TIME_VALUE_RATIO]
    ranked["activity"] = [c for c in ranked["activity"] if not _mostly_distinct(df, c)]
    return ranked


#: A column filled in fewer rows than this cannot carry a mandatory role:
#: preprocessing drops every event without a case, activity or timestamp, so
#: proposing it would throw most of the log away. Example: BPI 2016 Clicks,
#: where the hint "action" matched ``page_action_detail``, empty in every row
#: of a 300 000-row sample. The optional resource may be sparse.
MIN_ROLE_FILL_RATIO = 0.5
_MANDATORY_ROLES = ("case", "activity", "timestamp")


def _column(df: pd.DataFrame, column: str) -> pd.Series:
    """The column labelled ``column``, by position: labels may repeat or not be text."""
    return df.iloc[:, [str(c) for c in df.columns].index(column)]


def _mostly_empty(df: pd.DataFrame, column: str) -> bool:
    """True if ``column`` has values in fewer than half of the rows.

    Blank strings count as empty. A frame without rows is never judged, so
    detection from the column names alone keeps working.
    """
    if len(df) == 0:
        return False
    values = _column(df, column)
    filled = values.notna()
    try:
        filled &= ~values.str.strip().eq("")
    except AttributeError:  # not a text column
        pass
    return filled.mean() < MIN_ROLE_FILL_RATIO


_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_MONTH = r"(?:0?[1-9]|1[0-2])"
_CLOCK = r"(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:[.,]\d+)?)?(?:\s*[AaPp]\.?[Mm]\.?)?"

#: A value that is a date and nothing else, optionally with a time of day and
#: an offset: ``2015-11-02 01:36:53.0000000``, ``2022-02-21T02:54:47+00:00``,
#: ``30-8-2012 7:00``, ``9.3.10 8:05``, ``04-30-22``. Matched in full and with
#: day and month in range, so an identifier like ``2015-000123`` or a numbered
#: step like ``1.2.10 Prüfung`` is not one. Bare digits (``20240105``) are not
#: either: they could as well be an id.
DATE_VALUE = re.compile(
    rf"\s*(?:\d{{4}}[-/.]{_MONTH}[-/.]{_DAY}"
    rf"|(?:{_DAY}[-/.]{_MONTH}|{_MONTH}[-/.]{_DAY})[-/.](?:\d{{4}}|\d{{2}}))"
    rf"(?:(?:T|\s+){_CLOCK})?"
    r"(?:\s*(?:Z|[+-]\d{2}(?::?\d{2})?))?\s*"
)

#: A time of day without a date: ``14:00:34.0000000``, ``9:05``, ``2:30 PM``.
TIME_OF_DAY = re.compile(rf"\s*{_CLOCK}\s*")

#: Values inspected per column when telling dates from other values: a check
#: of their shape, not a census, and the GUI detects on every rerun.
ROLE_VALUE_SAMPLE = 1000

#: A column whose sampled values are at least this often a date or a time of
#: day holds points in time, and only the timestamp may. Example: BPI 2016
#: Werkmap Messages, where ``EventDateTime`` matched the activity hint
#: "event". A column holding this often a bare time of day is no timestamp
#: either: pandas dates such a value to the day it reads it, and the
#: pipeline then orders every case by the time of day alone (BPI 2016
#: Questions, ``ContactTimeStart``; the day is in ``ContactDate``).
TIME_VALUE_RATIO = 0.5


#: A column whose sampled values are at least this often all different is no
#: activity: every event would be an activity of its own, and the process map
#: of the graph (directlyFollows between activities) would say nothing. The
#: imperfection Suriadi et al. call a polluted label, at its extreme. Example:
#: BPI 2014's activity log, where the hint "activity" matched
#: ``IncidentActivity_Number`` (1 000 of the first 1 000 values different)
#: ahead of ``IncidentActivity_Type`` (21). In 20 public CSV logs no
#: activity column comes near: at most 109 of 1 000 (Microsoft
#: ``label_EventName``, Brazilian Court ``movement`` 107); in the 99 XES files
#: at most 182 of 938 (JUnit 4.12).
MAX_ACTIVITY_DISTINCT_RATIO = 0.5

#: Different values a column needs before :data:`MAX_ACTIVITY_DISTINCT_RATIO`
#: judges it: in a table of a dozen rows every activity may well occur once.
MIN_DISTINCT_TO_JUDGE = 20


def _mostly_distinct(df: pd.DataFrame, column: str) -> bool:
    """True if the first non-blank values of ``column`` are nearly all different.

    Samples like :func:`time_shares`, so it costs the same on a log of any
    size. Values are compared as text, which also covers list cells from XES.
    """
    values = _column(df, column).dropna().head(ROLE_VALUE_SAMPLE).astype(str).str.strip()
    values = values[values != ""]
    distinct = values.nunique()
    return (
        distinct >= MIN_DISTINCT_TO_JUDGE
        and distinct >= MAX_ACTIVITY_DISTINCT_RATIO * len(values)
    )


def time_shares(series: pd.Series) -> tuple[float, float]:
    """Shares of the first non-blank values that are a date and a bare time of day.

    A parsed column (XES) is all dates. Numbers count as neither: an epoch
    column looks like a numeric id, and ids must stay case candidates. A
    column without values is not judged, like in :func:`_mostly_empty`. The
    pipeline judges a chosen timestamp column by the same measure, so it
    refuses exactly the columns detection would never propose.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return 1.0, 0.0
    values = series.dropna().head(ROLE_VALUE_SAMPLE).astype(str).str.strip()
    values = values[values != ""]
    if values.empty:
        return 0.0, 0.0
    return (
        float(values.str.fullmatch(DATE_VALUE).mean()),
        float(values.str.fullmatch(TIME_OF_DAY).mean()),
    )


#: The order in which detection hands out the roles, each taking its best
#: candidate no earlier role took. The timestamp goes first, its column is the
#: one the values confirm; the optional resource goes last, so it never takes
#: a column a mandatory role needs.
DETECTION_ORDER = ("timestamp", "case", "activity", "resource")


def auto_detect_columns(df: pd.DataFrame) -> ColumnMapping:
    """Best-effort guess of case/activity/timestamp/resource columns by name.

    Returns a :class:`ColumnMapping` of suggestions; a role is ``None`` when nothing
    plausible is found. The GUI uses it as a pre-fill the user can confirm or
    override, the CLI as the choice. Prefers returning ``None`` over a
    confidently-wrong guess (e.g. an id column). See :func:`role_candidates`
    for the runners-up.

    A column gets at most one role (:data:`DETECTION_ORDER`), also where the
    values cannot tell, in a frame without rows. Taking every role's winner on
    its own would give a column such as ``EventDateTime`` both the activity and
    the timestamp role.
    """
    ranked = role_candidates(df)
    chosen: dict[str, Optional[str]] = {}
    for role in DETECTION_ORDER:
        taken = set(chosen.values())
        chosen[role] = next((c for c in ranked[role] if c not in taken), None)
    return ColumnMapping(**chosen)
