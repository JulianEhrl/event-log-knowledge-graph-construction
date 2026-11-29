"""Cleaning: missing values, duplicates, noise and event order.

Works on a frame that already carries the standard column names, after
:mod:`elkg.preprocessing.schema` and before the quality report of
:mod:`elkg.preprocessing.quality`; :func:`elkg.preprocessing.pipeline.preprocess`
calls the steps in order. The functions that change the frame return
``(new_df, count)`` so the pipeline can report what each step removed, which
is what makes the preprocessing auditable rather than a black box. The
``*_details``, ``*_variants`` and ``prefix_groups`` functions only describe the
data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from .quality import timestamp_precision
from .schema import (
    ACTIVITY_COLUMN,
    CASE_COLUMN,
    RESOURCE_COLUMN,
    TIMESTAMP_COLUMN,
    hashable_frame,
)

MANDATORY_COLUMNS = (CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN)

#: The role columns that hold names. An empty or whitespace-only value there
#: names nothing and is certainly missing.
NAMED_ROLE_COLUMNS = (CASE_COLUMN, ACTIVITY_COLUMN, RESOURCE_COLUMN)

#: XES standard column carrying the event lifecycle state (schedule/start/complete).
LIFECYCLE_COLUMN = "lifecycle:transition"

#: Words that stand for "no resource" ("disguised missing values"), matched
#: case-insensitively after stripping. Searched in the resource column only.
#: Measured on the public logs: in the resource column
#: every hit was a placeholder ('NONE' for a quarter of BPI 2019, '-' in BPI
#: 2013); in the case and activity columns every hit was a real value (the
#: Sepsis case 'NA', Hospital Billing's cases 'NAN' and 'NONE', activities
#: 'unknown' with a real activity code), and treating those as missing
#: deleted whole cases.
RESOURCE_PLACEHOLDERS = ("-", "?", "n/a", "na", "null", "none", "nan", "unknown")


def _is_stringy(series: pd.Series) -> bool:
    """True for columns that can hold placeholder/label strings."""
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def _blank_mask(series: pd.Series) -> pd.Series:
    """Cells holding an empty or whitespace-only string."""
    return series.notna() & series.astype(str).str.strip().eq("")


def blank_details(
    df: pd.DataFrame, columns: tuple[str, ...] = NAMED_ROLE_COLUMNS
) -> dict[str, int]:
    """Empty or whitespace-only values per role column: ``{column: n}``.

    An XES attribute written as ``value=""`` reaches the frame as a string (the
    resource of every event in the 15 LOGGEN logs), so does a CSV cell of
    blanks. Neither names anything.
    """
    details: dict[str, int] = {}
    for col in (c for c in columns if c in df.columns):
        if not _is_stringy(df[col]):
            continue
        n = int(_blank_mask(df[col]).sum())
        if n:
            details[col] = n
    return details


def replace_blank_values(
    df: pd.DataFrame, columns: tuple[str, ...] = NAMED_ROLE_COLUMNS
) -> tuple[pd.DataFrame, int]:
    """Turn empty and whitespace-only values in the role columns into NA.

    Certain, unlike the placeholder words, so there is no switch for it.
    """
    out = df.copy()
    total = 0
    for col in (c for c in columns if c in out.columns):
        if not _is_stringy(out[col]):
            continue
        mask = _blank_mask(out[col])
        total += int(mask.sum())
        out.loc[mask, col] = pd.NA
    return out, total


def _placeholder_mask(series: pd.Series, lowered: set[str]) -> pd.Series:
    """Boolean mask of the cells whose value is a disguised missing value."""
    return series.notna() & series.astype(str).str.strip().str.lower().isin(lowered)


def placeholder_details(
    df: pd.DataFrame,
    placeholders: tuple[str, ...] = RESOURCE_PLACEHOLDERS,
    columns: tuple[str, ...] = (RESOURCE_COLUMN,),
) -> dict[str, dict[str, int]]:
    """Which placeholder values occur where: ``{column: {value: count}}``.

    A total alone is transparent but not checkable: ``'none'`` or ``'NA'``
    could be a real name. Naming column and value lets the user decide whether
    to keep them. Reports the original spelling, not the match key.
    """
    lowered = {str(p).strip().lower() for p in placeholders}
    details: dict[str, dict[str, int]] = {}
    if not lowered:
        return details
    for col in (c for c in columns if c in df.columns):
        values = df[col]
        if not _is_stringy(values):
            continue
        hits = values[_placeholder_mask(values, lowered)]
        if hits.empty:
            continue
        counts = hits.astype(str).value_counts()
        details[col] = {str(value): int(n) for value, n in counts.items()}
    return details


def replace_missing_placeholders(
    df: pd.DataFrame,
    placeholders: tuple[str, ...] = RESOURCE_PLACEHOLDERS,
    columns: tuple[str, ...] = (RESOURCE_COLUMN,),
) -> tuple[pd.DataFrame, int]:
    """Turn placeholders (``'NONE'``, ``'-'``, ``'N/A'``) in the resource column into NA.

    Kept, ``'NONE'`` would become one resource node that every event without a
    resource hangs on, a hub joining unrelated cases. Attribute columns stay
    untouched, where a ``'-'`` may be real data (and ``'NIL'`` is a real
    dismissal code in the Road Traffic Fines log).
    """
    lowered = {str(p).strip().lower() for p in placeholders}
    out = df.copy()
    total = 0
    for col in (c for c in columns if c in out.columns):
        values = out[col]
        if not _is_stringy(values) or not lowered:
            continue
        mask = _placeholder_mask(values, lowered)
        total += int(mask.sum())
        out.loc[mask, col] = pd.NA
    return out, total


@dataclass(frozen=True)
class LabelVariant:
    """Spellings of one activity that differ only in blanks, or only in case."""

    #: The spelling all of them become.
    canonical: str
    #: ``(spelling, events)``, most frequent first; may include ``canonical``.
    spellings: tuple[tuple[str, int], ...]


def _collapse(label: str) -> str:
    """``"Loan  application received"`` -> ``"Loan application received"``."""
    return " ".join(label.split())


def visible_blanks(label: str) -> str:
    """Show runs of blanks, which HTML and most fonts squeeze to one: ``Loan␣␣application``."""
    return re.sub(r"\s{2,}", lambda run: "␣" * len(run.group()), label)


def _label_counts(labels: pd.Series) -> pd.Series:
    """Events per label, stripped as the pipeline strips every role column."""
    values = labels.dropna().astype(str).str.strip()
    return values[values != ""].value_counts()


def whitespace_variants(labels: pd.Series) -> list[LabelVariant]:
    """Activities written with different runs of blanks, one group per activity.

    Merging them is safe: nobody tells two activities apart by the number of
    spaces. This occurs in three of the LOGGEN drift logs, where two versions of one
    process model alternate every 500 cases and one writes
    ``Loan␣␣application received``. A label whose blanks have no twin is no
    variant and is left alone: the fixed-width codes of the hospital log
    (``190205 klasse 3b        a205``) keep their spelling. The canonical
    spelling has single blanks.
    """
    groups: dict[str, list[tuple[str, int]]] = {}
    for label, n in _label_counts(labels).items():
        groups.setdefault(_collapse(label), []).append((label, int(n)))
    return [
        LabelVariant(canonical, tuple(sorted(spellings, key=lambda s: (-s[1], s[0]))))
        for canonical, spellings in sorted(groups.items())
        if len(spellings) > 1
    ]


def case_variants(labels: pd.Series) -> list[LabelVariant]:
    """Activities written in different case, one group per activity.

    Unlike blanks, case can carry meaning (an abbreviation against a word), so
    whether these are one activity is for the user to say. Example: the page
    names of BPI 2016 Clicks, such as ``overheid`` beside ``Overheid``. Blanks
    are ignored here, so a label is not asked about twice. The canonical
    spelling is the most frequent one.
    """
    counts = _label_counts(labels)
    merged = counts.groupby(counts.index.map(_collapse)).sum()
    groups: dict[str, list[tuple[str, int]]] = {}
    for label, n in merged.items():
        groups.setdefault(label.lower(), []).append((label, int(n)))
    variants = []
    for _, spellings in sorted(groups.items()):
        if len(spellings) > 1:
            ordered = tuple(sorted(spellings, key=lambda s: (-s[1], s[0])))
            variants.append(LabelVariant(ordered[0][0], ordered))
    return variants


def merge_label_variants(
    df: pd.DataFrame,
    variants: list[LabelVariant],
    column: str = ACTIVITY_COLUMN,
) -> tuple[pd.DataFrame, int]:
    """Give every spelling in ``variants`` its canonical form; count the events changed.

    Labels are matched as written and with their blanks collapsed, because
    :func:`case_variants` lists collapsed spellings. Every other label stays
    exactly as in the file.
    """
    if column not in df.columns or not variants:
        return df.copy(), 0
    mapping = {spelling: v.canonical for v in variants for spelling, _ in v.spellings}
    target: dict = {}
    for label in df[column].dropna().unique():
        text = str(label)
        new = mapping.get(text, mapping.get(_collapse(text)))
        if new is not None and new != text:
            target[label] = new
    if not target:
        return df.copy(), 0
    out = df.copy()
    changed = out[column].isin(list(target))
    out.loc[changed, column] = out.loc[changed, column].map(target)
    return out, int(changed.sum())


def filter_lifecycle(
    df: pd.DataFrame,
    keep: tuple[str, ...] = ("complete",),
    column: str = LIFECYCLE_COLUMN,
) -> tuple[pd.DataFrame, int]:
    """Keep only events whose lifecycle transition is in ``keep``, case-insensitively.

    BPI 2012 records SCHEDULE, START and COMPLETE per execution; keeping
    ``complete`` is the usual way to get one event per activity. Rows without a
    lifecycle value stay, and a missing column makes this a no-op.
    """
    if column not in df.columns or not keep:
        return df.copy(), 0
    keep_lower = {str(k).strip().lower() for k in keep}
    values = df[column]
    mask = values.isna() | values.astype(str).str.strip().str.lower().isin(keep_lower)
    return df.loc[mask].copy(), int((~mask).sum())


#: A subprocess prefix: up to 12 characters without blanks before the first
#: underscore, as in ``A_SUBMITTED`` (BPI 2012) or ``01_HOOFD_010`` (BPI 2015).
_ACTIVITY_PREFIX = re.compile(r"^([^_\s]{1,12})_")

#: Share of events whose label must carry a prefix for the log to count as
#: split into subprocesses. BPI 2012/2017 and BPI 2015 reach 100 %; the page
#: names of BPI 2016 Clicks (``mijn_cv`` beside ``home``) only 51 %.
PREFIX_MIN_EVENT_SHARE = 0.95


@dataclass(frozen=True)
class PrefixGroup:
    """The activities of one subprocess: those whose label starts with ``prefix``."""

    prefix: str  # with the underscore, "A_", so "AB_x" is not an "A_" activity
    activities: int
    events: int


def prefix_groups(labels: pd.Series) -> list[PrefixGroup]:
    """The subprocess prefixes of an activity column, or ``[]`` if it has none.

    A log counts as split into subprocesses when nearly every event carries a
    prefix (:data:`PREFIX_MIN_EVENT_SHARE`) and at least two prefixes group two
    or more activities each. That holds for BPI 2012 and 2017 (``A_``, ``O_``,
    ``W_``) and for the numbered phases of BPI 2015 and the WABO logs; it rules
    out a single accidental underscore (``ZDBC_BEHAN`` in Hospital Billing, one
    event) and page names that merely contain one (BPI 2016 Clicks). Sorted by
    prefix, which puts numbered phases in order.
    """
    counts = labels.dropna().astype(str).value_counts()
    if counts.empty:
        return []
    prefixes = counts.index.to_series().str.extract(_ACTIVITY_PREFIX)[0]
    prefixed = prefixes.notna().to_numpy()
    if counts[prefixed].sum() < PREFIX_MIN_EVENT_SHARE * counts.sum():
        return []
    frame = pd.DataFrame({"prefix": prefixes[prefixed].to_numpy(), "events": counts[prefixed].to_numpy()})
    grouped = frame.groupby("prefix")["events"].agg(["count", "sum"])
    if int((grouped["count"] >= 2).sum()) < 2:
        return []
    return [
        PrefixGroup(f"{prefix}_", int(row["count"]), int(row["sum"]))
        for prefix, row in grouped.sort_index().iterrows()
    ]


def filter_activities(
    df: pd.DataFrame,
    prefixes: tuple[str, ...],
    column: str = ACTIVITY_COLUMN,
) -> tuple[pd.DataFrame, int]:
    """Keep only events whose activity label starts with one of ``prefixes``.

    Many published logs hold several processes in one file (BPI 2012 mixes
    ``A_*``, ``O_*`` and ``W_*``), and analysing them together creates DF edges
    between unrelated processes.

    Case-sensitive, unlike :func:`filter_lifecycle`: activity labels are free
    text, where ``a`` and ``A`` may be different activities. Events without a
    label go, and cases left empty go with them.
    """
    if column not in df.columns or not prefixes:
        return df.copy(), 0
    labels = df[column].astype("string")
    mask = labels.str.startswith(tuple(prefixes)).fillna(False).to_numpy(dtype=bool)
    return df.loc[mask].copy(), int((~mask).sum())


def activity_pattern_problem(pattern: Optional[str]) -> Optional[str]:
    """Why ``pattern`` cannot select activities, in one sentence, or ``None``.

    The one check behind the interface, the command line and the pipeline, so
    all three refuse the same patterns with the same words.
    """
    if pattern is None or not pattern.strip():
        return "The activity pattern is empty. Leave it out to keep every activity."
    try:
        re.compile(pattern)
    except re.error as exc:
        return f"'{pattern}' is not a valid regular expression: {exc}."
    return None


def activity_matches(pattern: re.Pattern, label: str) -> bool:
    """Whether ``pattern`` matches the whole of ``label``.

    The whole name, so that ``W_`` does not also keep ``NEW_X``. Runs of
    blanks count as one and the ends are stripped: the filter runs before
    blank variants are merged, and both spellings of an activity must go
    the same way.
    """
    return pattern.fullmatch(_collapse(str(label))) is not None


def filter_activity_pattern(
    df: pd.DataFrame,
    pattern: str,
    column: str = ACTIVITY_COLUMN,
) -> tuple[pd.DataFrame, int]:
    """Keep only events whose activity name matches ``pattern`` (see
    :func:`activity_matches`).

    The other way to choose a sub-log besides :func:`filter_activities`, for
    names a prefix cannot describe. Python syntax; case counts as in the
    prefix filter, ``(?i)`` at the start ignores it. The pattern is tried once
    per different name, not per event. Events without a name go, and cases
    left empty go with them.
    """
    if column not in df.columns:
        return df.copy(), 0
    compiled = re.compile(pattern)
    labels = df[column].astype("string")
    kept = [label for label in labels.dropna().unique() if activity_matches(compiled, label)]
    mask = labels.isin(kept).fillna(False).to_numpy(dtype=bool)
    return df.loc[mask].copy(), int((~mask).sum())


def drop_empty_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop rows without a value in any column.

    They are not events: a CSV saved from a spreadsheet can end in lines of
    bare separators, 203 of them in BPI 2014's ``Detail_Incident.csv``.
    Counted as events without case, activity and timestamp, they would look
    like a problem of the data.
    """
    empty = df.isna().all(axis=1)
    n = int(empty.sum())
    if not n:
        return df, 0
    return df.loc[~empty].copy(), n


def missing_mandatory_details(
    df: pd.DataFrame, columns: tuple[str, ...] = MANDATORY_COLUMNS
) -> dict[str, int]:
    """How many events lack each mandatory field: ``{column: n}``.

    One total would cover three problems needing opposite fixes: an empty case
    id, a placeholder activity, or a timestamp that failed to parse. A row
    missing several fields counts once per field, so the sum can exceed the
    number of dropped rows.
    """
    return {
        column: int(df[column].isna().sum())
        for column in columns
        if column in df.columns and int(df[column].isna().sum())
    }


def drop_missing_mandatory(
    df: pd.DataFrame, columns: tuple[str, ...] = MANDATORY_COLUMNS
) -> tuple[pd.DataFrame, int]:
    """Drop events lacking a case id, activity or (valid) timestamp.

    A ``NaT`` timestamp (for example one that failed to parse) counts as missing, so this
    also removes events with unparsable timestamps.
    """
    present = [c for c in columns if c in df.columns]
    if not present:
        return df.copy(), 0
    missing_mask = df[present].isna().any(axis=1)
    return df.loc[~missing_mask].copy(), int(missing_mask.sum())


@dataclass(frozen=True)
class DuplicateEvents:
    """Events equal in every column to an earlier event, and so of the same case."""

    #: How many: what removing duplicates would remove.
    n: int = 0
    #: ``(activity, repeats)`` among them, most frequent first.
    activities: tuple[tuple[str, int], ...] = ()
    #: One of them: ``(case, activity, how often the row occurs)``.
    example: Optional[tuple[str, str, int]] = None
    #: How finely their timestamps record time, see
    #: :func:`~elkg.preprocessing.quality.timestamp_precision`.
    precision: Optional[str] = None


def duplicate_events(
    df: pd.DataFrame,
    *,
    case: str = CASE_COLUMN,
    activity: str = ACTIVITY_COLUMN,
    timestamp: str = TIMESTAMP_COLUMN,
    limit: int = 3,
) -> DuplicateEvents:
    """Describe the events that repeat an earlier event exactly; removes nothing.

    Whether such an event was recorded twice or happened twice is not in the
    data. What hints at it is how finely its timestamp is recorded, so that is
    measured on the repeats themselves. On the public BPI Challenge logs nearly
    all repeats were real events behind coarse timestamps: 'Record Service Entry
    Sheet' twice in one minute in BPI 2019, a lab test twice on one day in BPI
    2011; clicks equal to the millisecond (BPI 2016) or lines copied with
    their row number (Amazon) were the double records. The column names are
    parameters because the GUI asks before the roles are renamed.
    """
    hashed = hashable_frame(df)
    repeats = hashed.duplicated().to_numpy()
    n = int(repeats.sum())
    if not n:
        return DuplicateEvents()
    rows = df.loc[repeats]
    activities: tuple[tuple[str, int], ...] = ()
    if activity in df.columns:
        counts = rows[activity].astype(str).value_counts().head(limit)
        activities = tuple((str(value), int(count)) for value, count in counts.items())
    example = None
    if case in df.columns and activity in df.columns:
        compared = hashed.loc[repeats]
        same = _rows_like_first(compared)
        example = (str(rows[case].iloc[0]), str(rows[activity].iloc[0]), 1 + int(same.sum()))
    precision = timestamp_precision(rows[timestamp]) if timestamp in df.columns else None
    return DuplicateEvents(n, activities, example, precision)


def _rows_like_first(frame: pd.DataFrame) -> pd.Series:
    """Which rows equal the first one in every column, a missing value equal
    to a missing value.

    Column by column: ``frame.eq(row)`` raises on a nullable integer column
    whose first value is missing ("boolean value of NA is ambiguous").
    """
    same = pd.Series(True, index=frame.index)
    first = frame.iloc[0]
    for position in range(frame.shape[1]):
        column = frame.iloc[:, position]
        value = first.iloc[position]
        if pd.isna(value):
            same &= column.isna()
        else:
            same &= column.eq(value).fillna(False).astype(bool)
    return same


def drop_duplicate_events(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove duplicate events: rows equal to an earlier one in every column.

    Compares via :func:`~elkg.preprocessing.schema.hashable_frame`, so nested
    XES attributes are compared on their string rendering instead of crashing.
    The surviving rows are always the originals; only the comparison adapts.
    """
    before = len(df)
    mask = hashable_frame(df).duplicated()
    out = df.loc[~mask].copy()
    return out, before - len(out)


def sort_events(
    df: pd.DataFrame,
    case_col: str = CASE_COLUMN,
    timestamp_col: str = TIMESTAMP_COLUMN,
) -> pd.DataFrame:
    """Sort events by case then timestamp, the basis for later directly-follows edges.

    A stable sort preserves the original order of events that share a timestamp.
    """
    order = [c for c in (case_col, timestamp_col) if c in df.columns]
    if not order:
        return df.copy()
    return df.sort_values(by=order, kind="stable").reset_index(drop=True)


def _case_variants(
    df: pd.DataFrame,
    case_col: str = CASE_COLUMN,
    activity_col: str = ACTIVITY_COLUMN,
    timestamp_col: str = TIMESTAMP_COLUMN,
) -> pd.Series:
    """Return a Series mapping each case id to its activity-sequence (variant) tuple."""
    ordered = df
    if timestamp_col in df.columns:
        ordered = df.sort_values(by=[case_col, timestamp_col], kind="stable")
    return ordered.groupby(case_col, sort=False)[activity_col].apply(tuple)


def filter_infrequent_variants(
    df: pd.DataFrame,
    *,
    min_cases: Optional[int] = None,
    top_k: Optional[int] = None,
    case_col: str = CASE_COLUMN,
    activity_col: str = ACTIVITY_COLUMN,
    timestamp_col: str = TIMESTAMP_COLUMN,
) -> tuple[pd.DataFrame, int]:
    """Filter out infrequent trace variants, the ordered activity sequence of a
    case (noise reduction). With both set, a variant has to meet both.

    Returns the filtered frame and the number of *cases* removed (not events).

    Python API only (not offered in the GUI or CLI): on most real logs nearly
    every case has a variant of its own (BPI 2015: 94-99.5 %, Brazilian Court:
    96 %), so the filter removes most of the log instead of its noise.
    """
    if min_cases is None and top_k is None:
        return df.copy(), 0
    if case_col not in df.columns or activity_col not in df.columns:
        return df.copy(), 0

    variants = _case_variants(df, case_col, activity_col, timestamp_col)
    freq = variants.value_counts()  # variant tuple -> number of cases

    keep_variants = set(freq.index)
    if top_k is not None:
        keep_variants &= set(freq.head(top_k).index)
    if min_cases is not None:
        keep_variants &= set(freq[freq >= min_cases].index)

    # Membership via map() rather than Series.isin(): isin() is unreliable when the
    # values are tuples (variants), whereas `in` against a set is unambiguous.
    keep_mask = variants.map(lambda variant: variant in keep_variants)
    keep_cases = set(variants[keep_mask].index)
    n_removed = variants.index.nunique() - len(keep_cases)
    filtered = df.loc[df[case_col].isin(keep_cases)].copy()
    return filtered, int(n_removed)
