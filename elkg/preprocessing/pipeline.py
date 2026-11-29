"""Ties loading, schema, cleaning and profiling into one ``preprocess`` call.

Takes a path or a DataFrame and returns the cleaned log, quality reports from
before and after, and a log of every action taken. Also raises the warnings:
the run produced a usable log, but at this point it may have read the data
wrongly, for instance dates that read either way or a sentinel date.
"""

from __future__ import annotations

import warnings as warnings_module
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from elkg.text import count, percent, plural

from . import cleaning, schema
from .loader import load_event_log_with_notes
from . import quality
from .quality import DataQualityReport, profile
from .schema import ColumnMapping

#: Timestamps outside this year range are almost certainly sentinels
#: ("open end" = 9999-12-31, "never" = 1900-01-01) rather than real events.
PLAUSIBLE_YEARS = (1970, 2100)

#: What pandas can store in a ``datetime64[ns]`` column. Legible dates outside
#: this range cannot be kept at all. See :func:`_out_of_range_timestamp_warnings`.
REPRESENTABLE_YEARS = (1677, 2262)

#: Share of events lost to missing mandatory fields above which the cause is
#: almost certainly a wrong setting rather than genuinely incomplete data.
DROP_WARN_RATIO = 0.2

#: Share of non-empty timestamp values that must read as a date. Below it the
#: column is not a timestamp column at all, and a graph built from the few
#: values that happen to parse (an amount of 2000 reads as the year 2000)
#: would be nonsense. See :func:`_check_timestamp_column`.
MIN_READABLE_TIMESTAMP_RATIO = 0.5

#: Distinct unreadable values re-read one by one to tell "another date format"
#: from "not a date". Caps the cost of a column of pure garbage.
_FAILED_TIMESTAMP_SAMPLE = 1000

#: Role names for messages about the role columns.
_ROLE_LABELS = {
    schema.CASE_COLUMN: "case ID",
    schema.ACTIVITY_COLUMN: "activity",
    schema.TIMESTAMP_COLUMN: "timestamp",
    schema.RESOURCE_COLUMN: "resource",
}


@dataclass
class PreprocessingConfig:
    """All knobs for a preprocessing run. Defaults are safe for a first pass."""

    # Column handling
    mapping: Optional[ColumnMapping] = None
    #: Fill unset roles in ``mapping`` by guessing from the column names.
    #: Off by default: a missing role is normally worth a hard SchemaError, and
    #: the GUI does its own detection so the user can confirm the guess. The
    #: CLI turns it on, because there is nobody to confirm anything there, and every
    #: guess is written to the action log.
    auto_detect_roles: bool = False

    # Timestamps & timezones
    assume_tz: str = "UTC"
    target_tz: str = "UTC"
    #: Order of day and month in dates with the year last. None = decide from
    #: the values (``25.03.2010`` proves day first); True = day first
    #: (``05.01.2024`` = 5 Jan); False = month first. Where the values cannot
    #: tell, None reads day first and warns.
    dayfirst: Optional[bool] = None
    timestamp_format: Optional[str] = None  # explicit strptime format, beats dayfirst
    #: Epoch unit of a *numeric* timestamp column ("s"/"ms"/"us"/"ns").
    #: None = detect it (pandas would otherwise read every bare number as
    #: nanoseconds and silently move the whole log to 1970).
    timestamp_unit: Optional[str] = None

    # Cleaning
    #: Placeholders for "no resource" ('NONE', '-', see
    #: cleaning.RESOURCE_PLACEHOLDERS) in the resource column: True treats
    #: them as missing, False keeps them as resources, None treats them as
    #: missing and warns with the values found. The GUI shows the values and
    #: asks, so it passes True or False. Empty values are missing in every
    #: role column regardless, and case and activity have no placeholders.
    resource_placeholders_as_missing: Optional[bool] = None
    drop_missing_mandatory: bool = True
    lifecycle_keep: Optional[tuple[str, ...]] = None  # e.g. ("complete",); None = off
    #: Sub-log selection: keep only events whose activity starts with one of these
    #: prefixes, e.g. ("A_",) for the application process of BPI 2012. None = off.
    activity_keep_prefixes: Optional[tuple[str, ...]] = None
    #: Sub-log selection by a regular expression instead of prefixes: keep only
    #: events whose whole activity name matches, e.g. "(A_|W_).*" (Python
    #: syntax, case counts, runs of blanks count as one; see
    #: cleaning.activity_matches). Not together with the prefixes. None = off.
    activity_keep_pattern: Optional[str] = None
    #: Activities that differ only in runs of blanks are one activity and are
    #: merged (certain; see cleaning.whitespace_variants). Off keeps every spelling.
    merge_whitespace_variants: bool = True
    #: Activities that differ only in case: True merges them into the most
    #: frequent spelling, False keeps them apart, None keeps them apart and
    #: warns, because only the user can say whether they are one activity.
    #: A tuple of activity names merges only the spellings of those
    #: activities (any spelling, in any case) and keeps the others apart,
    #: so each activity is a decision of its own.
    merge_case_variants: Union[bool, tuple[str, ...], None] = None
    #: Events equal in every column to an earlier one: True removes them,
    #: False keeps each as an event of its own, None keeps them and warns.
    #: Kept by default because in the public BPI Challenge logs nearly all were real
    #: repetitions that coarse timestamps cannot tell apart (8 % of BPI 2019,
    #: 15 % of BPI 2011); whether an event was recorded twice is not in the data.
    drop_duplicate_events: Optional[bool] = None
    variant_min_cases: Optional[int] = None
    variant_top_k: Optional[int] = None
    sort: bool = True

    # CSV parsing. None = detect from the file (see loader.sniff_csv_format)
    csv_sep: Optional[str] = None


@dataclass(frozen=True)
class Removal:
    """A step of the run that removed events, so a page can say why the
    number of events went down.

    ``step`` names it: ``"missing"`` (no case ID, activity or timestamp),
    ``"lifecycle"``, ``"prefix"``, ``"pattern"``, ``"duplicates"`` or
    ``"variants"``. For ``"missing"``, ``causes`` holds ``(column, events)``
    for each role column with gaps, by its standard name; an event can lack
    several, so the counts may add up to more than ``events``.
    """

    step: str
    events: int
    causes: tuple[tuple[str, int], ...] = ()


@dataclass
class PreprocessingResult:
    """Output of :func:`preprocess`."""

    df: pd.DataFrame
    report_before: DataQualityReport
    report_after: DataQualityReport
    actions_log: list[str] = field(default_factory=list)
    #: Things that went through but deserve a second look: numbers no epoch
    #: unit fits, identifiers that lost precision, activities that may be one
    #: in two spellings, and, unless the caller decided, duplicates kept and
    #: resource placeholders treated as missing. Distinct from ``actions_log`` (what was done) and from an
    #: exception (the run still produced a usable log); the GUI renders these
    #: prominently because every one of them can be a silent misreading.
    warnings: list[str] = field(default_factory=list)
    #: Columns renamed by the role assignment, ``{name in the file: name in the
    #: graph}``: the role columns, plus any column displaced from a standard
    #: name (``time:timestamp`` -> ``time:timestamp (original)``). Empty when
    #: the file already used the standard names.
    renamed_columns: dict[str, str] = field(default_factory=dict)
    #: The steps that removed events, in the order they ran. Empty rows are
    #: not among them: they are skipped before the "before" report.
    removals: list[Removal] = field(default_factory=list)
    #: The spellings merged into one activity (blanks or upper and lower case).
    merged_activities: list[cleaning.LabelVariant] = field(default_factory=list)

    @property
    def names_in_file(self) -> dict[str, str]:
        """``{name in the graph: name in the file}``, the reverse of
        :attr:`renamed_columns`: how a page or report names a column so the
        user recognises it."""
        return {new: old for old, new in self.renamed_columns.items()}

    def summary(self) -> str:
        """A short multi-line summary suitable for logging or the GUI."""
        lines = ["Steps performed:"]
        lines += [f"  - {action}" for action in self.actions_log]
        if self.warnings:
            lines.append("Warnings:")
            lines += [f"  ! {warning}" for warning in self.warnings]
        before, after = self.report_before, self.report_after
        lines.append(
            f"Result: {count(before.n_events)} → {count(after.n_events)} events, "
            f"{count(before.n_cases)} → {count(after.n_cases)} cases"
        )
        return "\n".join(lines)


def preprocess(
    source: Union[str, Path, pd.DataFrame],
    config: Optional[PreprocessingConfig] = None,
) -> PreprocessingResult:
    """Run the full preprocessing pipeline.

    ``source`` may be a path to an ``.xes``/``.csv`` file (optionally gzipped) or an
    already-loaded DataFrame. Steps: load → column hygiene → role mapping → validate →
    (profile *before*) → type coercion → cleaning → (profile *after*).
    """
    config = config or PreprocessingConfig()
    _check_activity_selection(config)
    actions: list[str] = []
    warnings: list[str] = []
    removals: list[Removal] = []
    merged: list[cleaning.LabelVariant] = []

    # 1. Load ---------------------------------------------------------------
    if isinstance(source, pd.DataFrame):
        raw = source.copy()
        actions.append(f"Read the log: {count(len(raw))} rows, {raw.shape[1]} columns")
    else:
        raw, notes = load_event_log_with_notes(source, csv_sep=config.csv_sep)
        actions.extend(notes)
        actions.append(f"Loaded {source} ({count(len(raw))} rows, {raw.shape[1]} columns)")
    raw, n = cleaning.drop_empty_rows(raw)
    if n:
        actions.append(f"Skipped {plural(n, 'empty row')} (no value in any column)")

    # 2. Column hygiene -----------------------------------------------------
    df = schema.strip_column_names(raw)
    duplicates = schema.find_duplicate_columns(df)
    df = schema.dedupe_columns(df)
    if duplicates:
        actions.append(
            f"Resolved the duplicate column names {sorted(duplicates)} "
            "with a number at the end (_2, _3, …)"
        )

    # 3. Role mapping + validation -----------------------------------------
    mapping = config.mapping
    if config.auto_detect_roles:
        mapping, detected = _detect_missing_roles(df, mapping)
        if detected:
            actions.append(
                "Detected column roles automatically: "
                + ", ".join(f"{role} '{column}'" for role, column in detected)
            )
    renamed: dict[str, str] = {}
    if mapping is not None and mapping.role_items():
        renamed = schema.plan_renames(df, mapping)
        df = df.rename(columns=renamed)
        actions.extend(rename_notes(renamed))
    schema.validate_required_roles(df)

    # 4. The frame BEFORE, with its raw types. Its quality report is taken
    # after the timestamps are read (step 5), so that figures such as
    # unreadable values and ties count what the tool reads, not what pandas
    # reads without day-first, format or epoch unit.
    raw_frame = df
    warnings.extend(_identifier_precision_warnings(df))
    out_of_range_at = len(warnings)

    # 5. Type coercion ------------------------------------------------------
    timestamp_unit = _resolve_timestamp_unit(df, config, actions, warnings)
    raw_timestamps = df[schema.TIMESTAMP_COLUMN]
    # Also measured on the raw column, and before coercion for the same reason:
    # afterwards a wrongly read date is an ordinary timestamp, indistinguishable
    # from a right one.
    dayfirst = _resolve_dayfirst(df, config, timestamp_unit, actions, warnings)
    warnings.extend(_ambiguous_date_warnings(df, config, timestamp_unit, dayfirst))
    clock_notes: list[str] = []
    df = schema.coerce_types(
        df,
        assume_tz=config.assume_tz,
        target_tz=config.target_tz,
        dayfirst=dayfirst,
        timestamp_format=config.timestamp_format,
        timestamp_unit=timestamp_unit,
        notes=clock_notes,
    )
    warnings.extend(clock_notes)
    typed = (
        "Read case IDs, activities and resources as text and the timestamps as "
        f"dates with time zone ({config.target_tz})"
    )
    if config.assume_tz != config.target_tz:
        typed += f". Clock times without a time zone read as {config.assume_tz}"
    actions.append(typed)
    _check_timestamp_column(raw_timestamps, df, renamed, dayfirst)
    warnings.extend(_timestamp_range_warnings(df))
    report_before = profile(raw_frame, timestamps=df[schema.TIMESTAMP_COLUMN])
    # Looked up in the raw values: once read, an out-of-range date is a NaT
    # like any other. Only the values the tool could not read are examined,
    # so a clean log costs nothing. The warning keeps its place before the
    # warnings about reading the dates.
    out_of_range: dict[str, int] = {}
    failed = df[schema.TIMESTAMP_COLUMN].isna().to_numpy() & raw_timestamps.notna().to_numpy()
    if failed.any():
        out_of_range = quality.out_of_range_timestamps(raw_timestamps[failed])
    warnings[out_of_range_at:out_of_range_at] = _out_of_range_timestamp_warnings(out_of_range)

    # 6. Cleaning -----------------------------------------------------------
    blanks = cleaning.blank_details(df)
    df, n = cleaning.replace_blank_values(df)
    if n:
        actions.append(f"Treated empty values as missing: {_format_role_counts(blanks)}")
    if config.resource_placeholders_as_missing is not False:
        found = cleaning.placeholder_details(df).get(schema.RESOURCE_COLUMN, {})
        df, n = cleaning.replace_missing_placeholders(df)
        if n:
            actions.append(
                "Treated placeholders in the resource as missing: "
                f"{_format_values(found)}"
            )
            if config.resource_placeholders_as_missing is None:
                warnings.append(_resource_placeholder_warning(n, found))

    if config.drop_missing_mandatory:
        before_drop = len(df)
        causes = cleaning.missing_mandatory_details(df)
        in_file = {new: old for old, new in renamed.items()}
        df, n = cleaning.drop_missing_mandatory(df)
        if n:
            removals.append(Removal("missing", n, tuple(causes.items())))
            actions.append(
                f"Removed {_events(n)} without case, activity or timestamp "
                f"({_format_causes(causes, in_file)})"
            )
            warnings.extend(
                _drop_rate_warnings(
                    n, before_drop, causes, report_before, sum(out_of_range.values()), in_file
                )
            )

    if config.lifecycle_keep is not None:
        df, n = cleaning.filter_lifecycle(df, keep=config.lifecycle_keep)
        if n:
            removals.append(Removal("lifecycle", n))
            actions.append(
                f"Kept only the lifecycle {', '.join(config.lifecycle_keep)}: "
                f"removed {_events(n)}"
            )

    if config.activity_keep_prefixes is not None:
        before_cases = df[schema.CASE_COLUMN].nunique() if schema.CASE_COLUMN in df else 0
        df, n = cleaning.filter_activities(df, config.activity_keep_prefixes)
        if n:
            removals.append(Removal("prefix", n))
            after_cases = df[schema.CASE_COLUMN].nunique() if schema.CASE_COLUMN in df else 0
            actions.append(
                f"Kept only activities with the prefix "
                f"{', '.join(config.activity_keep_prefixes)}: removed {_events(n)}, "
                f"which left {plural(before_cases - after_cases, 'case')} empty"
            )

    if config.activity_keep_pattern is not None:
        before_cases = df[schema.CASE_COLUMN].nunique() if schema.CASE_COLUMN in df else 0
        df, n = cleaning.filter_activity_pattern(df, config.activity_keep_pattern)
        if n:
            removals.append(Removal("pattern", n))
            after_cases = df[schema.CASE_COLUMN].nunique() if schema.CASE_COLUMN in df else 0
            actions.append(
                f"Kept only activities whose name matches '{config.activity_keep_pattern}': "
                f"removed {_events(n)}, "
                f"which left {plural(before_cases - after_cases, 'case')} empty"
            )

    if config.merge_whitespace_variants:
        variants = cleaning.whitespace_variants(df[schema.ACTIVITY_COLUMN])
        df, n = cleaning.merge_label_variants(df, variants)
        if n:
            merged.extend(variants)
            actions.append(
                f"Merged activities that differed only in spaces "
                f"({_events(n)}): {_format_variants(variants)}"
            )
    case = cleaning.case_variants(df[schema.ACTIVITY_COLUMN])
    if isinstance(config.merge_case_variants, tuple):
        chosen, unknown = _chosen_variants(case, config.merge_case_variants)
        if chosen:
            df, n = cleaning.merge_label_variants(df, chosen)
            merged.extend(chosen)
            actions.append(
                f"Merged activities that differed only in upper and lower case "
                f"({_events(n)}): {_format_variants(chosen)}"
            )
        for name in unknown:
            warnings.append(
                f"No activity in the log is spelled '{name}' in another upper and "
                "lower case, so nothing was merged for it."
            )
    elif case and config.merge_case_variants:
        df, n = cleaning.merge_label_variants(df, case)
        merged.extend(case)
        actions.append(
            f"Merged activities that differed only in upper and lower case "
            f"({_events(n)}): {_format_variants(case)}"
        )
    elif case and config.merge_case_variants is None:
        first = case[0].spellings
        verb = "is" if len(case) == 1 else "are"
        warnings.append(
            f"{plural(len(case), 'activity', 'activities')} {verb} spelled in ways "
            f"that differ only in upper and lower case, e.g. '{first[0][0]}' and "
            f"'{first[1][0]}'. Every spelling stays an activity of its own, with a "
            "node of its own. If they mean the same, merge them: in the interface "
            "under “Activity names”, on the command line with "
            "--merge-case-variants, or --merge-case-variant <activity> for one of them."
        )

    if config.drop_duplicate_events:
        df, n = cleaning.drop_duplicate_events(df)
        if n:
            removals.append(Removal("duplicates", n))
            actions.append(f"Removed {_duplicates(n)}")
    elif config.drop_duplicate_events is None:
        found_duplicates = cleaning.duplicate_events(df)
        if found_duplicates.n:
            warnings.append(_kept_duplicates_warning(found_duplicates, len(df)))

    if config.variant_top_k is not None or config.variant_min_cases is not None:
        before_variants = len(df)
        df, n = cleaning.filter_infrequent_variants(
            df, min_cases=config.variant_min_cases, top_k=config.variant_top_k
        )
        if n:
            removals.append(Removal("variants", before_variants - len(df)))
            actions.append(f"Filtered out {plural(n, 'case')} by variant frequency")

    if config.sort:
        df = cleaning.sort_events(df)
        actions.append("Sorted the events by case ID and timestamp")

    # 7. Quality snapshot AFTER --------------------------------------------
    report_after = profile(df)
    if not config.drop_duplicate_events and report_after.duplicate_events:
        # Measured by the profile anyway, so keeping them costs nothing extra.
        n = report_after.duplicate_events
        actions.append(
            "Kept 1 duplicate event as an event of its own" if n == 1
            else f"Kept {count(n)} duplicate events as events of their own"
        )

    return PreprocessingResult(
        df=df,
        report_before=report_before,
        report_after=report_after,
        actions_log=actions,
        warnings=warnings,
        renamed_columns=renamed,
        removals=removals,
        merged_activities=merged,
    )


def rename_notes(renamed: dict[str, str]) -> list[str]:
    """One action-log line per renamed column, naming the role it now plays."""
    notes = []
    for old, new in renamed.items():
        if new in _ROLE_LABELS:
            notes.append(
                f"Column '{old}' is used as the {_ROLE_LABELS[new]}, under the standard "
                f"name '{new}' in the preprocessed log and its CSV"
            )
        else:
            notes.append(
                f"The former column '{old}' stays as the attribute '{new}', "
                "because another column takes over its role"
            )
    return notes


def _check_timestamp_column(
    raw: pd.Series, df: pd.DataFrame, renamed: dict[str, str], dayfirst: bool
) -> None:
    """Stop with a plain message when the timestamp column holds no dates.

    Measured after coercion, with the user's day-first, format and epoch
    settings applied: judged on a plain parse, a correct day-first or Unix column
    would be rejected. A column that mixes date formats is not rejected either:
    its failed values do read as dates one by one, and the ambiguous-date
    warning already explains that case. The message names the column as it is
    called in the file, because that is the name the user picked.

    :raises schema.SchemaError: when fewer than :data:`MIN_READABLE_TIMESTAMP_RATIO`
        of the non-empty values read as a date, or when the column holds times
        of day without a date (:func:`_refuse_bare_times`).
    """
    original = next(
        (old for old, new in renamed.items() if new == schema.TIMESTAMP_COLUMN),
        schema.TIMESTAMP_COLUMN,
    )
    _refuse_bare_times(raw, original)
    parsed = df[schema.TIMESTAMP_COLUMN]
    present = raw.notna() & (raw.astype(str).str.strip() != "")
    total = int(present.sum())
    readable = int((parsed.notna() & present).sum())
    if not total or readable >= MIN_READABLE_TIMESTAMP_RATIO * total:
        return
    failed = raw[present & parsed.isna()].astype(str).drop_duplicates()
    sample = failed.head(_FAILED_TIMESTAMP_SAMPLE)
    with warnings_module.catch_warnings():
        warnings_module.simplefilter("ignore")  # "could not infer format"
        one_by_one = pd.to_datetime(
            sample, format="mixed", errors="coerce", utc=True, dayfirst=dayfirst
        )
    if one_by_one.notna().mean() >= MIN_READABLE_TIMESTAMP_RATIO:
        return
    examples = ", ".join(repr(value) for value in failed.head(3))
    raise schema.SchemaError(
        f"The column '{original}' chosen as the timestamp hardly reads as a "
        f"date: only {count(readable)} of {count(total)} values do. Examples of "
        f"values that cannot be read: {examples}. Please choose another column "
        "as the timestamp. If it does hold times, they are written in a way the "
        "tool cannot read. Readable are e.g. '2024-01-05 10:00', "
        "'05.01.2024 10:00' or Unix time as a number."
    )


def _refuse_bare_times(raw: pd.Series, original: str) -> None:
    """Stop when the timestamp column holds times of day without a date.

    pandas reads ``14:00:34`` as that time *today*, so the readability check
    lets such a column pass: every event lands on the day the log is read, and
    each case is ordered by the time of day alone, without a single warning.
    Example: BPI 2016 Questions, day in ``ContactDate``, time of day in
    ``ContactTimeStart``. Judged like role detection judges it
    (:func:`schema.time_shares`).
    """
    if schema.time_shares(raw)[1] < schema.TIME_VALUE_RATIO:
        return
    sample = raw.dropna().head(schema.ROLE_VALUE_SAMPLE).astype(str).str.strip()
    example = sample[sample.str.fullmatch(schema.TIME_OF_DAY)].iloc[0]
    raise schema.SchemaError(
        f"The column '{original}' chosen as the timestamp holds times of day "
        f"without a date, e.g. '{example}'. Every event would get today's date, "
        "and the order would follow the time of day alone. Please choose a "
        "column with dates as the timestamp. If the date is in a column of its "
        "own, choose that one. The time of day stays as an attribute, since the "
        "tool cannot combine the two columns."
    )


def _detect_missing_roles(
    df: pd.DataFrame, mapping: Optional[ColumnMapping]
) -> tuple[ColumnMapping, list[tuple[str, str]]]:
    """Fill unset roles by name, keeping every role the caller set explicitly.

    Returns the merged mapping plus the ``(role, column)`` pairs that were
    guessed, so the caller can report them. A role whose standard column is
    already present needs no guess.
    """
    mapping = mapping or ColumnMapping()
    guess = schema.auto_detect_columns(df)
    roles = (
        ("case", schema.CASE_COLUMN),
        ("activity", schema.ACTIVITY_COLUMN),
        ("timestamp", schema.TIMESTAMP_COLUMN),
        ("resource", schema.RESOURCE_COLUMN),
    )
    # A column the caller assigned explicitly is off limits for every other
    # role: two roles renaming the same source column would leave only one of
    # them standing, and the loser would surface as a confusing "missing
    # column" error about a column the user had just named.
    claimed = {getattr(mapping, role) for role, _ in roles if getattr(mapping, role)}
    detected: list[tuple[str, str]] = []
    merged = {}
    for role, standard in roles:
        chosen = getattr(mapping, role)
        if chosen is None and standard not in df.columns:
            candidate = getattr(guess, role)
            if candidate is not None and candidate not in claimed:
                chosen = candidate
                claimed.add(candidate)
                detected.append((role, candidate))
        merged[role] = chosen
    return ColumnMapping(**merged), detected


# ---------------------------------------------------------------------------
# Warning detectors. Each answers "did we just read this data wrong?"
# ---------------------------------------------------------------------------
def _identifier_precision_warnings(df: pd.DataFrame) -> list[str]:
    """Warn about identifier columns that float64 cannot represent exactly."""
    messages = []
    for column in (schema.CASE_COLUMN, schema.ACTIVITY_COLUMN, schema.RESOURCE_COLUMN):
        if column not in df.columns:
            continue
        n = schema.imprecise_numeric_ids(df[column])
        if n:
            messages.append(
                f"Column '{column}' holds {count(n)} numeric identifiers above "
                f"{count(schema.MAX_EXACT_FLOAT_INT)}, which were read as "
                "floating-point numbers. Neighbouring ids therefore round to the "
                "same value, and different objects merge unnoticed. This happens "
                "when a numeric id column has gaps. Export the column as text or "
                "put it in quotes in the CSV, then load the log again."
            )
    return messages


def _resolve_timestamp_unit(
    df: pd.DataFrame, config: PreprocessingConfig, actions: list[str], warnings: list[str]
) -> Optional[str]:
    """Decide how to read a numeric timestamp column, and say how.

    The units lie a factor 1000 apart, so at most one of them puts the values
    between 1990 and 2100: a unit found that way is certain and only noted.
    Numbers no unit fits are read as pandas reads them (nanoseconds, which
    lands in January 1970), and that is worth a warning.
    """
    if config.timestamp_unit is not None:
        return config.timestamp_unit
    if config.timestamp_format is not None or schema.TIMESTAMP_COLUMN not in df.columns:
        return None
    column = df[schema.TIMESTAMP_COLUMN]
    unit = schema.detect_epoch_unit(column)
    if unit is not None:
        actions.append(
            f"The timestamps are numbers, read as Unix time in "
            f"{schema.EPOCH_UNIT_WORDS[unit]} (no other unit gives dates between "
            "1990 and 2100)"
        )
    elif pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
        warnings.append(
            "The timestamps are numbers, but no unit gives points in time "
            "between 1990 and 2100. They were read as nanoseconds since 1970, so "
            "nearly all of them fall on 1 January 1970. If they are points in "
            "time, set the unit (interface: section “Timestamps”, command line: "
            "--epoch-unit). Otherwise it is probably the wrong column."
        )
    return unit


#: How each order reads in messages.
_ORDER_WORDS = {True: "day first", False: "month first"}


def _resolve_dayfirst(
    df: pd.DataFrame,
    config: PreprocessingConfig,
    timestamp_unit: Optional[str],
    actions: list[str],
    warnings: list[str],
) -> bool:
    """Decide whether dates are read day or month first, and say why.

    Unset, the values decide (:func:`schema.detect_date_order`): one day above
    12 proves the order for the whole column. Where the values cannot tell,
    the day comes first and a warning names what the other reading would be.
    An explicit setting always wins, but not silently when the values
    contradict it.
    """
    column = schema.TIMESTAMP_COLUMN
    if (
        column not in df.columns
        or timestamp_unit is not None
        or config.timestamp_format is not None
    ):
        return bool(config.dayfirst)  # epoch numbers and explicit formats have no order
    order = schema.detect_date_order(df[column])
    if order.example is None:
        return bool(config.dayfirst)  # ISO, parsed or no dates at all: nothing to decide
    chosen = config.dayfirst
    if chosen is None:
        chosen = True if order.dayfirst is None else order.dayfirst
        if order.dayfirst is not None:
            proof = order.day_first_example if chosen else order.month_first_example
            actions.append(
                f"Read the dates {_ORDER_WORDS[chosen]}, recognised by "
                f"'{proof}' ({schema.date_in_words(proof, dayfirst=chosen)})"
            )
    if order.conflicting:
        warnings.append(
            "The timestamps mix two ways of writing dates: "
            f"'{order.day_first_example}' only reads day first, "
            f"'{order.month_first_example}' only month first. They were read "
            f"{_ORDER_WORDS[chosen]}, so values written the other way are wrong "
            "or unreadable. Make the column uniform before loading it."
        )
    elif order.dayfirst is not None and order.dayfirst != chosen:
        proof = order.day_first_example or order.month_first_example
        warnings.append(
            f"The setting reads dates {_ORDER_WORDS[chosen]}, but '{proof}' only "
            f"reads {_ORDER_WORDS[order.dayfirst]}. Such values are now unreadable "
            "and the others have day and month swapped. Let the tool detect the "
            "order."
        )
    elif order.undecidable and config.dayfirst is None:
        example = order.example
        warnings.append(
            "Day and month cannot be told apart in the timestamps, because no "
            f"value is above 12 in these places. '{example}' can be "
            f"{schema.date_in_words(example, dayfirst=True)} or "
            f"{schema.date_in_words(example, dayfirst=False)}. They were read day "
            "first. If the month comes first, set that: in the interface under "
            "“Timestamps”, on the command line with --monthfirst."
        )
    return chosen


def _ambiguous_date_warnings(
    df: pd.DataFrame,
    config: PreprocessingConfig,
    timestamp_unit: Optional[str],
    dayfirst: bool,
) -> list[str]:
    """Warn when reading day first is about to turn ISO dates over.

    A column that mixes ISO values with day-first ones: the day-first setting
    the latter need swaps the last two fields of the former. The order of day
    and month itself is :func:`_resolve_dayfirst`'s business, see
    :func:`quality.ambiguous_dates` for the measurement.
    """
    column = schema.TIMESTAMP_COLUMN
    if column not in df.columns or timestamp_unit is not None or not dayfirst:
        return []  # a numeric epoch column has no day/month to swap
    if config.timestamp_format is not None:
        return []  # an explicit format is unambiguous and beats dayfirst
    found = quality.ambiguous_dates(df[column], dayfirst=True)
    if not found:
        return []
    shown = ", ".join(f"'{value}' ({n})" for value, n in found.samples.items())
    rest = found.n_distinct - len(found.samples)
    more = f" and {rest} more" if rest > 0 else ""
    return [
        f"The dates are read day first, but {count(found.n)} timestamps start "
        f"with the year and others do not: {shown}{more}. For the values with "
        "the year first this swaps the last two fields: '2024-01-05' "
        "(5 January) becomes 1 May, and '2024-02-26' cannot be read at all. A "
        "column with the year first throughout would be safe, because the "
        "setting does not apply there. This one mixes the formats, though, and "
        "no setting reads both correctly. Make the column uniform before "
        "loading it."
    ]


def _timestamp_range_warnings(df: pd.DataFrame) -> list[str]:
    """Warn about timestamps far outside any plausible business time range."""
    column = schema.TIMESTAMP_COLUMN
    if column not in df.columns:
        return []
    valid = df[column].dropna()
    if valid.empty:
        return []
    low, high = PLAUSIBLE_YEARS
    outside = int(((valid.dt.year < low) | (valid.dt.year > high)).sum())
    if not outside:
        return []
    return [
        f"{plural(outside, 'event')} {'carries' if outside == 1 else 'carry'} a "
        f"timestamp outside {low} to {high} ({valid.min().date()} … "
        f"{valid.max().date()}). Substitute dates such as 9999-12-31 ('still "
        "open') are common in exports. They become the last event of their "
        "case and distort the time span shown."
    ]


def _out_of_range_timestamp_warnings(out_of_range: dict[str, int]) -> list[str]:
    """Name the timestamps that are legible but outside the datetime range.

    These events are dropped, since pandas cannot represent them. Worth saying
    explicitly: the generic drop message would blame a reading problem and
    suggest parsing options that cannot help here.
    """
    if not out_of_range:
        return []
    total = sum(out_of_range.values())
    shown = ", ".join(
        f"'{value}' ({n})" for value, n in list(out_of_range.items())[:4]
    )
    more = "" if len(out_of_range) <= 4 else f" and {len(out_of_range) - 4} more"
    verb = "lies" if total == 1 else "lie"
    return [
        f"{plural(total, 'timestamp')} {verb} outside the range that can be "
        f"stored, {REPRESENTABLE_YEARS[0]} to {REPRESENTABLE_YEARS[1]}: "
        f"{shown}{more}. Dates such as '9999-12-31' ('still open') are common "
        "in ERP exports. They are readable but cannot be stored as timestamps, "
        "so these events are dropped. No reading setting changes that. To keep "
        "them, replace the substitute value in the source file with a real date "
        "(or an empty value)."
    ]


def _events(n: int) -> str:
    return plural(n, "event")


def _check_activity_selection(config: PreprocessingConfig) -> None:
    """Refuse an activity pattern that cannot work, before the log is read.

    :raises schema.SchemaError: the pattern is empty or not a valid regular
        expression, or it comes together with prefixes.
    """
    if config.activity_keep_pattern is None:
        return
    if config.activity_keep_prefixes:
        raise schema.SchemaError(
            "Give either activity prefixes or an activity pattern, not both. The "
            "pattern can name the prefixes itself, such as (A_|W_).*"
        )
    problem = cleaning.activity_pattern_problem(config.activity_keep_pattern)
    if problem:
        raise schema.SchemaError(problem)


def _chosen_variants(
    variants: list[cleaning.LabelVariant], names: tuple[str, ...]
) -> tuple[list[cleaning.LabelVariant], list[str]]:
    """The case variants named in ``names`` and the names that match none.

    A name picks the variant of its activity in any of its spellings and in
    any case (``overheid`` picks ``overheid``/``Overheid``); runs of blanks
    count as one, as in :func:`cleaning.case_variants`.
    """
    by_key = {variant.canonical.lower(): variant for variant in variants}
    chosen: dict[str, cleaning.LabelVariant] = {}
    unknown = []
    for name in names:
        key = " ".join(str(name).split()).lower()
        if key in by_key:
            chosen.setdefault(key, by_key[key])
        else:
            unknown.append(name)
    return [variant for key, variant in by_key.items() if key in chosen], unknown


def _format_variants(variants: list[cleaning.LabelVariant], limit: int = 3) -> str:
    """``'Loan␣␣application received' → 'Loan application received', …``"""
    shown = []
    for variant in variants[:limit]:
        others = [s for s, _ in variant.spellings if s != variant.canonical]
        sources = ", ".join(f"'{cleaning.visible_blanks(s)}'" for s in others)
        shown.append(f"{sources} → '{variant.canonical}'")
    rest = len(variants) - limit
    return "; ".join(shown) + (f" and {rest} more" if rest > 0 else "")


def _format_causes(causes: dict[str, int], names: Optional[dict[str, str]] = None) -> str:
    """Render ``{column: n}`` as ``time:timestamp: 5,099, concept:name: 12``,
    each column by its name in ``names`` (the file) where it has one."""
    if not causes:
        return "no single field dominates"
    names = names or {}
    return ", ".join(f"{names.get(column, column)}: {count(n)}" for column, n in causes.items())


def _drop_rate_warnings(
    dropped: int,
    total: int,
    causes: dict[str, int],
    report_before: DataQualityReport,
    out_of_range: int = 0,
    names: Optional[dict[str, str]] = None,
) -> list[str]:
    """Warn when the mandatory-field filter removed a large share of the log.

    A few events lost to real gaps is normal; a fifth of them usually means a
    wrong setting: the wrong timestamp column, a day-first date read
    month-first. The message
    names the dominant column and the fix that fits it.
    """
    if not total or dropped / total < DROP_WARN_RATIO:
        return []
    head = (
        f"Removed {count(dropped)} of {count(total)} events "
        f"({percent(dropped / total, 0)}), because the case ID, activity or "
        f"timestamp was missing ({_format_causes(causes, names)})."
    )
    column = max(causes, key=causes.get) if causes else None
    if column == schema.TIMESTAMP_COLUMN:
        # Values that are legible but out of range are already explained by
        # their own warning, and none of the parsing advice below applies to
        # them, so they must not be counted as a reading problem here.
        unreadable = max(report_before.unparsable_timestamps - out_of_range, 0)
        if unreadable:
            tail = (
                f" For {count(unreadable)} of them the value did not read as a "
                "date at all. That is a reading problem, not a gap in the data, so "
                "check that the right column is chosen as the timestamp. The "
                "section “Timestamps” shows how its values are read."
            )
        elif out_of_range:
            tail = (
                " All of them carry a timestamp outside the range that can be "
                "stored (see the warning above). The values are readable but "
                "cannot be stored."
            )
        else:
            # Neither unreadable nor out of range: the cells were empty. A
            # clock change does not empty a value (ensure_timezone shifts
            # it), so there is no reading to blame here.
            tail = (
                " Their timestamp is empty in the file, so they have no place "
                "in their case. If another column holds the times, choose it "
                "as the timestamp."
            )
    elif column is not None:
        tail = (
            f" Most of them lack '{column}'. If this column is filled in your "
            "file, the wrong column is probably assigned to this role."
        )
    else:
        tail = ""
    return [head + tail]


def _duplicates(n: int) -> str:
    return "1 duplicate event" if n == 1 else f"{count(n)} duplicate events"


def _format_role_counts(counts: dict[str, int]) -> str:
    """``{'org:resource': 3}`` as ``resource (3)``."""
    return ", ".join(f"{_ROLE_LABELS.get(column, column)} ({n})" for column, n in counts.items())


def _format_values(values: dict[str, int], limit: int = 4) -> str:
    """``{'-': 1, 'NONE': 3}`` as ``'NONE' (3), '-' (1)``, the most frequent first."""
    ordered = sorted(values.items(), key=lambda item: -item[1])
    shown = ", ".join(f"'{value}' ({n})" for value, n in ordered[:limit])
    rest = len(ordered) - limit
    return shown + (f" and {rest} more" if rest > 0 else "")


def _resource_placeholder_warning(n: int, found: dict[str, int]) -> str:
    """Name the placeholders treated as missing, for a caller that did not decide."""
    carry, have = ("carries", "has") if n == 1 else ("carry", "have")
    first = max(found, key=found.get)
    return (
        f"{plural(n, 'event')} {carry} a placeholder as the resource "
        f"({_format_values(found)}) and therefore {have} no resource in the "
        f"graph. If '{first}' is the name of a resource after all, keep the "
        "value: in the interface under “Duplicates & missing values”, on the "
        "command line with --no-resource-placeholders-as-missing."
    )


def duplicate_activities(found: cleaning.DuplicateEvents, number=count) -> str:
    """``, most often at 'A' (3), 'B' (1)``, or the one activity they all share.

    Shared with the GUI, which passes its own number format.
    """
    if not found.activities:
        return ""
    if len(found.activities) == 1:
        (activity, _), = found.activities
        return f", {'all ' if found.n > 1 else ''}at the activity '{activity}'"
    return ", most often at " + ", ".join(
        f"'{activity}' ({number(n)})" for activity, n in found.activities
    )


def _kept_duplicates_warning(found: cleaning.DuplicateEvents, total: int) -> str:
    """Say that exact repeats were kept, with what hints at their nature."""
    verb = "equals" if found.n == 1 else "equal"
    share = percent(found.n / total) if total else "0%"
    text = (
        f"{plural(found.n, 'event')} {verb} another event of the same case in "
        f"every column ({share} of the log){duplicate_activities(found)}."
    )
    if found.precision is not None:
        text += f" The timestamps {quality.PRECISION_WORDS[found.precision]}."
    return text + (
        " Whether such events were recorded twice or really happened more than "
        "once is not in the data, so they stay as events of their own. If they "
        "are double recordings, remove them: in the interface under "
        "“Duplicates & missing values”, on the command line with "
        "--drop-duplicates."
    )
