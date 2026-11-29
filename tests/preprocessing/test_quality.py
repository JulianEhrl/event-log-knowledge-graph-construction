"""Tests for data-quality profiling."""

from __future__ import annotations

import pandas as pd

from dataclasses import replace

from elkg.preprocessing import (
    ColumnKind,
    DataQualityReport,
    compare_markdown,
    profile,
    tie_note,
)
from elkg.preprocessing.quality import (
    AMBIGUOUS_DATE_SAMPLE,
    NEAR_UNIQUE_MIN_DISTINCT,
    _column_cardinality,
    ambiguous_dates,
    classify_column,
    count_naive_timestamps,
    count_unparsable_timestamps,
    out_of_range_timestamps,
    timestamp_precision,
)
from elkg.preprocessing.schema import (
    ACTIVITY_COLUMN,
    CASE_COLUMN,
    TIMESTAMP_COLUMN,
    coerce_types,
)


def test_profile_basic_counts(standard_log_df):
    report = profile(standard_log_df)
    assert report.n_events == 5
    assert report.n_cases == 2
    assert report.n_activities == 3
    assert report.n_resources == 2
    assert report.n_variants == 2  # (A,B,C) and (A,C)
    assert report.avg_events_per_case == 2.5


def test_profile_detects_unparsable_and_naive_on_raw(raw_csv_df):
    # raw_csv_df has one unparsable timestamp and naive (tz-less) strings.
    report = profile(
        raw_csv_df,
        case_col="case_id",
        activity_col="activity",
        timestamp_col="timestamp",
        resource_col="resource",
    )
    assert report.unparsable_timestamps == 1
    assert report.naive_timestamps == 4  # the 4 parsable ones are all tz-naive


def test_profile_after_normalisation_has_no_naive(raw_csv_df):
    df = raw_csv_df.rename(
        columns={
            "case_id": CASE_COLUMN,
            "activity": ACTIVITY_COLUMN,
            "timestamp": TIMESTAMP_COLUMN,
        }
    )
    normalised = coerce_types(df, assume_tz="UTC", target_tz="UTC")
    report = profile(normalised)
    assert report.naive_timestamps == 0  # everything is tz-aware now


def test_count_helpers_standalone():
    series = pd.Series(["2012-01-01 10:00", "bad", None])
    assert count_unparsable_timestamps(series) == 1
    assert count_naive_timestamps(series) == 1


def test_timestamp_ties_counted(standard_log_df):
    # Clean log: every event has a distinct (case, timestamp) pair.
    assert profile(standard_log_df).timestamp_ties == 0
    # Give case 1 two events at the same instant -> both count as tied.
    tied = standard_log_df.copy()
    tied.loc[1, TIMESTAMP_COLUMN] = tied.loc[0, TIMESTAMP_COLUMN]
    assert profile(tied).timestamp_ties == 2


def test_report_to_dict_and_markdown(standard_log_df):
    report = profile(standard_log_df)
    as_dict = report.to_dict()
    assert as_dict["n_events"] == 5
    assert isinstance(as_dict["timespan_start"], str)  # rendered as ISO string
    md = report.to_markdown()
    assert "| Events | 5 |" in md


# --- column cardinality & classification ----------------------------------------
def test_column_cardinality_counts_distinct_non_missing(standard_log_df):
    card = profile(standard_log_df).column_cardinality
    assert card[CASE_COLUMN] == 2
    assert card[ACTIVITY_COLUMN] == 3  # A, B, C


def test_column_cardinality_ignores_missing_values():
    df = pd.DataFrame({CASE_COLUMN: ["1", "2", "3"], "attr": ["x", None, "x"]})
    assert profile(df).column_cardinality["attr"] == 1


def test_column_cardinality_survives_unhashable_values():
    # Some XES logs carry lists in an attribute; nunique() raises on those, so the
    # helper falls back to the string rendering. Exercised directly because
    # profile() itself cannot handle such frames yet (df.duplicated() raises).
    df = pd.DataFrame({CASE_COLUMN: ["1", "2"], "tags": [["a", "b"], ["a", "b"]]})
    assert _column_cardinality(df)["tags"] == 1


def test_classify_column_covers_the_four_kinds():
    assert classify_column(0, 0) is ColumnKind.EMPTY
    assert classify_column(1, 100) is ColumnKind.CONSTANT
    assert classify_column(5, 100) is ColumnKind.CATEGORICAL
    assert classify_column(100, 100) is ColumnKind.NEAR_UNIQUE


def test_classify_column_needs_enough_distinct_values_to_be_near_unique():
    # Unique, but far too small to inflate any graph -> not worth a warning.
    below = NEAR_UNIQUE_MIN_DISTINCT - 1
    assert classify_column(below, below) is ColumnKind.CATEGORICAL
    at_threshold = NEAR_UNIQUE_MIN_DISTINCT
    assert classify_column(at_threshold, at_threshold) is ColumnKind.NEAR_UNIQUE


def test_column_kinds_flags_a_surrogate_key_column():
    n = 200
    df = pd.DataFrame(
        {
            CASE_COLUMN: [str(i % 20) for i in range(n)],
            ACTIVITY_COLUMN: ["A", "B"] * (n // 2),
            "record_id": [f"id-{i}" for i in range(n)],  # one value per event
            "system": ["ERP"] * n,  # never varies
        }
    )
    kinds = profile(df).column_kinds()
    assert kinds["record_id"] is ColumnKind.NEAR_UNIQUE
    assert kinds["system"] is ColumnKind.CONSTANT
    assert kinds[ACTIVITY_COLUMN] is ColumnKind.CATEGORICAL


def test_is_flat_detects_a_table_without_traces():
    events = pd.DataFrame(
        {CASE_COLUMN: ["1", "1", "2"], ACTIVITY_COLUMN: ["A", "B", "A"]}
    )
    assert profile(events).is_flat() is False
    master_data = pd.DataFrame(
        {CASE_COLUMN: ["1", "2", "3"], ACTIVITY_COLUMN: ["A", "B", "C"]}
    )
    assert profile(master_data).is_flat() is True


def test_is_flat_is_false_for_an_empty_frame():
    empty = pd.DataFrame({CASE_COLUMN: [], ACTIVITY_COLUMN: []})
    assert profile(empty).is_flat() is False


# ---------------------------------------------------------------------------
# Unhashable cell values (nested XES attributes → dict/list)
# ---------------------------------------------------------------------------
def test_profile_survives_dict_cells():
    """pm4py maps nested XES attributes to dicts; df.duplicated() used to crash."""
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["c1", "c1"],
            ACTIVITY_COLUMN: ["a", "b"],
            TIMESTAMP_COLUMN: pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True),
            "question": [{"value": "x"}, {"value": "y"}],
        }
    )
    report = profile(df)
    assert report.n_events == 2
    assert report.duplicate_events == 0


def test_profile_counts_duplicates_among_unhashable_rows():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["c1", "c1"],
            ACTIVITY_COLUMN: ["a", "a"],
            TIMESTAMP_COLUMN: pd.to_datetime(["2024-01-01", "2024-01-01"], utc=True),
            "nested": [{"value": "x"}, {"value": "x"}],
        }
    )
    assert profile(df).duplicate_events == 1


def test_profile_survives_list_cells():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["c1", "c1"],
            ACTIVITY_COLUMN: ["a", "b"],
            TIMESTAMP_COLUMN: pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True),
            "tags": [["x", "y"], ["z"]],
        }
    )
    assert profile(df).n_events == 2


# ---------------------------------------------------------------------------
# Value length (cardinality's blind spot: free text)
# ---------------------------------------------------------------------------
def test_column_max_length_reports_the_longest_rendering():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["c1", "c1"],
            ACTIVITY_COLUMN: ["a", "b"],
            TIMESTAMP_COLUMN: pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True),
            "comment": ["short", "x" * 300],
        }
    )
    assert profile(df).column_max_length["comment"] == 300


def test_column_max_length_ignores_missing_values():
    df = pd.DataFrame({CASE_COLUMN: ["c1"], ACTIVITY_COLUMN: [None]})
    assert profile(df).column_max_length[ACTIVITY_COLUMN] == 0


# ---------------------------------------------------------------------------
# Sparse (not quite flat) logs
# ---------------------------------------------------------------------------
def _report_with_ratio(
    n_events: int, n_cases: int, n_resources: int = 0
) -> DataQualityReport:
    return DataQualityReport(
        n_events=n_events,
        n_cases=n_cases,
        n_activities=1,
        n_resources=n_resources,
        n_variants=1,
        timespan_start=None,
        timespan_end=None,
        avg_events_per_case=n_events / n_cases,
        missing_per_column={},
        duplicate_events=0,
        unparsable_timestamps=0,
        naive_timestamps=0,
        timestamp_ties=0,
        column_cardinality={},
    )


def test_is_sparse_catches_what_is_flat_misses():
    """Amazon_Sale_Report sits at 1.071 events/case: past is_flat, still barely a process."""
    report = _report_with_ratio(128_808, 120_229)
    assert not report.is_flat()
    assert report.is_sparse()


def test_is_flat_and_is_sparse_are_mutually_exclusive():
    flat = _report_with_ratio(100, 100)
    assert flat.is_flat() and not flat.is_sparse()


def test_a_normal_log_is_neither_flat_nor_sparse():
    normal = _report_with_ratio(262_200, 13_087)  # BPI 2012
    assert not normal.is_flat() and not normal.is_sparse()


# ---------------------------------------------------------------------------
# The other end: implausibly long cases, swapped case id and resource
# ---------------------------------------------------------------------------
def test_swapped_case_and_resource_is_caught():
    """BPI 2012 with the two roles swapped: 68 "cases", 13 087 "resources"."""
    swapped = _report_with_ratio(244_190, 68, n_resources=13_087)
    assert swapped.resources_outnumber_cases()
    assert swapped.is_long()


def test_swapped_roles_are_caught_where_the_length_looks_ordinary():
    """BPI 2013 incidents swapped: 45.5 events per case, only the ratio tells."""
    swapped = _report_with_ratio(65_533, 1_439, n_resources=7_554)
    assert swapped.resources_outnumber_cases()
    assert not swapped.is_long()


def test_real_logs_trip_neither_check():
    # BPI 2012 and BPI 2013 incidents / closed / open problems, roles as intended
    for events, cases, resources in [
        (262_200, 13_087, 68),
        (65_533, 7_554, 1_439),
        (6_660, 1_487, 584),
        (2_351, 819, 239),
    ]:
        report = _report_with_ratio(events, cases, n_resources=resources)
        assert not report.resources_outnumber_cases()
        assert not report.is_long()


def test_a_tiny_log_with_more_resources_than_cases_is_left_alone():
    """Three cases handled by five people is a test fixture, not a mistake."""
    assert not _report_with_ratio(12, 3, n_resources=5).resources_outnumber_cases()


def test_a_log_without_cases_is_not_long():
    assert not _report_with_ratio(0, 1).is_long()


# ---------------------------------------------------------------------------
# out_of_range_timestamps: "readable but unstorable" vs. "not a date"
# ---------------------------------------------------------------------------
def test_out_of_range_finds_sentinel_dates_with_counts():
    series = pd.Series(["2024-01-01", "9999-12-31", "9999-12-31"])
    assert out_of_range_timestamps(series) == {"9999-12-31": 2}


def test_out_of_range_ignores_values_that_are_simply_unparsable():
    """A reading problem needs different advice, so it must not be reported here."""
    assert out_of_range_timestamps(pd.Series(["2024-01-01", "not a date"])) == {}


def test_out_of_range_ignores_dates_that_fit():
    """1900 is far outside the *plausible* range but well inside the storable one."""
    assert out_of_range_timestamps(pd.Series(["2024-01-01", "1900-01-01"])) == {}


def test_out_of_range_separates_sentinels_from_garbage_in_one_column():
    series = pd.Series(["2024-01-01", "kaputt", "1900-01-01", "9999-12-31"])
    assert out_of_range_timestamps(series) == {"9999-12-31": 1}


def test_out_of_range_is_empty_on_an_already_parsed_column():
    """After coercion the raw values are gone, leaving nothing to diagnose."""
    parsed = pd.to_datetime(pd.Series(["2024-01-01", "2024-01-02"]), utc=True)
    assert out_of_range_timestamps(parsed) == {}


def test_out_of_range_is_empty_on_a_clean_column():
    series = pd.Series(["2024-01-01", "2024-01-02", "2024-01-03"])
    assert out_of_range_timestamps(series) == {}


def test_ambiguous_dates_is_empty_on_an_already_parsed_column():
    """After coercion the raw text is gone and the reading is already decided."""
    parsed = pd.to_datetime(pd.Series(["2024-01-05"]), utc=True)
    assert not ambiguous_dates(parsed, dayfirst=False)
    assert not ambiguous_dates(parsed, dayfirst=True)


def test_ambiguous_dates_reports_only_the_shape_the_setting_endangers():
    """Each setting misreads one shape and reads the other correctly.

    Reporting both would cry wolf on every clean ISO log, which is most of them.
    """
    day_month = pd.Series(["05.01.2024", "06.02.2024"])
    assert ambiguous_dates(day_month, dayfirst=False).n == 2
    assert not ambiguous_dates(day_month, dayfirst=True)
    assert not ambiguous_dates(pd.Series(["2024-01-05", "2024-02-06"]), dayfirst=False)


def test_a_wholly_year_first_column_is_not_reported():
    """The parser drops ``dayfirst`` there, so nothing is misread to report."""
    assert not ambiguous_dates(pd.Series(["2024-01-05", "2024-02-06"]), dayfirst=True)


def test_a_column_mixing_shapes_reports_the_year_first_values():
    """Mixed formats are the case no setting handles, so they stay reportable."""
    mixed = pd.Series(["2024-01-05", "06.02.2024"])
    assert ambiguous_dates(mixed, dayfirst=True).n == 1


def test_ambiguous_dates_samples_the_distinct_values_and_counts_the_rest():
    """Few distinct days repeat across many events, so a sample names the pattern."""
    # Day 1 of month 1 is skipped on purpose: see the test below.
    values = [f"{day:02d}.01.2024" for day in range(2, AMBIGUOUS_DATE_SAMPLE + 4)]
    found = ambiguous_dates(pd.Series(values * 2), dayfirst=False)
    assert found.n == len(values) * 2  # every value is affected
    assert len(found.samples) == AMBIGUOUS_DATE_SAMPLE  # ...but few are named
    assert found.n_distinct == len(values)
    assert all(count == 2 for count in found.samples.values())


def test_a_date_whose_day_equals_its_month_is_not_ambiguous():
    """``05.05.2024`` reads the same either way, so it is not worth a warning."""
    assert not ambiguous_dates(pd.Series(["05.05.2024", "06.06.2024"]), dayfirst=False)


# ---------------------------------------------------------------------------
# How finely timestamps record time: the hint on duplicates
# ---------------------------------------------------------------------------
def test_dates_without_a_time_read_as_days_also_in_utc():
    """pm4py turns local midnight into 23:00 or 22:00 UTC (BPI 2011, WABO)."""
    local_midnights = pd.Series(
        pd.to_datetime(
            ["2005-01-02 23:00", "2005-01-03 23:00", "2005-06-10 22:00"], utc=True
        )
    )
    assert timestamp_precision(local_midnights) == "day"
    assert timestamp_precision(pd.Series(["04-29-22", "04-30-22"])) == "day"


def test_one_value_without_seconds_proves_no_date():
    assert timestamp_precision(pd.Series(["2024-01-01 10:00"])) == "minute"


def test_the_finest_value_decides():
    assert timestamp_precision(pd.Series(["2018-06-29 05:19:00", "2018-06-29 05:20:00"])) == "minute"
    assert timestamp_precision(pd.Series(["2015-10-01 10:00:00", "2015-10-01 10:00:07"])) == "second"
    assert timestamp_precision(pd.Series(["2015-07-05 09:29:07.957000000"])) == "subsecond"


def test_numbers_and_non_dates_have_no_precision():
    assert timestamp_precision(pd.Series([1700000000, 1700000060])) is None
    assert timestamp_precision(pd.Series(["open", "closed", "open"])) is None
    assert timestamp_precision(pd.Series([None, None])) is None


# ---------------------------------------------------------------------------
# Events sharing case and timestamp, the precision, the before/after table
# ---------------------------------------------------------------------------
def _tied(df: pd.DataFrame) -> pd.DataFrame:
    """Give case 1's second event the time of its first."""
    tied = df.copy()
    tied.loc[1, TIMESTAMP_COLUMN] = tied.loc[0, TIMESTAMP_COLUMN]
    return tied


def test_profile_counts_the_cases_holding_ties_and_the_precision(standard_log_df):
    report = profile(_tied(standard_log_df))
    assert (report.timestamp_ties, report.timestamp_tie_cases) == (2, 1)
    assert report.timestamp_precision == "minute"


def test_the_precision_is_not_guessed_from_raw_numbers():
    """Read as nanoseconds, 1700000000 would pass for sub-second precision."""
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1", "1"],
            ACTIVITY_COLUMN: ["A", "B"],
            TIMESTAMP_COLUMN: [1_700_000_000, 1_700_000_060],
        }
    )
    assert profile(df).timestamp_precision is None


def test_tie_note_gives_share_count_and_what_it_means(standard_log_df):
    assert tie_note(profile(standard_log_df)) is None
    note = tie_note(profile(_tied(standard_log_df)))
    assert note.startswith("40.0% of the events (2 in 1 case) share case and timestamp")
    assert "follows the order in the file, not time" in note


def test_tie_note_names_timestamps_without_a_time_of_day():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1", "1", "1", "2"],
            ACTIVITY_COLUMN: ["A", "B", "C", "A"],
            TIMESTAMP_COLUMN: pd.to_datetime(
                ["2024-03-04", "2024-03-04", "2024-03-05", "2024-03-09"]
            ),
        }
    )
    note = tie_note(profile(df))
    assert note.startswith("The timestamps carry only a date, no time of day. 50.0% of the events")


def test_compare_markdown_puts_both_reports_side_by_side(standard_log_df):
    table = compare_markdown(profile(standard_log_df), profile(standard_log_df.iloc[:3]))
    assert table.splitlines()[0] == "| Figure | Before preprocessing | After preprocessing |"
    assert "| Events | 5 | 3 |" in table
    assert "| Timestamp precision | minute | minute |" in table


def test_activities_look_like_ids_when_nearly_every_event_has_its_own():
    base = _report_with_ratio(60, 10)
    assert replace(base, n_activities=60).activities_look_like_ids()
    # JUnit 4.12: many activities, but they repeat
    assert not replace(_report_with_ratio(938, 1), n_activities=182).activities_look_like_ids()
    # too few to judge
    assert not replace(_report_with_ratio(12, 2), n_activities=12).activities_look_like_ids()
