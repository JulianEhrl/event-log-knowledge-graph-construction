"""Tests for robust column handling: duplicates, mapping, types and timezones."""

from __future__ import annotations

import pandas as pd
import pytest

from elkg.preprocessing import schema
from elkg.preprocessing.schema import (
    ACTIVITY_COLUMN,
    CASE_COLUMN,
    TIMESTAMP_COLUMN,
    ColumnMapping,
    SchemaError,
    auto_detect_columns,
    coerce_types,
    dedupe_columns,
    ensure_timezone,
    is_year_first,
    parse_timestamps,
    validate_required_roles,
)


# --- duplicate columns -----------------------------------------------------
def _frame_with_duplicate_columns() -> pd.DataFrame:
    return pd.DataFrame(
        [["1", "A", "r1", "extra"]],
        columns=["case", "activity", "resource", "resource"],
    )


def test_find_duplicate_columns_detects_repeat():
    df = _frame_with_duplicate_columns()
    assert schema.find_duplicate_columns(df) == {"resource": 2}


def test_dedupe_columns_suffixes_duplicates():
    df = dedupe_columns(_frame_with_duplicate_columns())
    assert list(df.columns) == ["case", "activity", "resource", "resource_2"]


def test_strip_column_names_trims_whitespace():
    df = pd.DataFrame({"  case ": [1], "activity\t": ["A"]})
    stripped = schema.strip_column_names(df)
    assert list(stripped.columns) == ["case", "activity"]


# --- role mapping + validation --------------------------------------------
def _renamed(df: pd.DataFrame, mapping: ColumnMapping) -> pd.DataFrame:
    """The frame with its columns under their standard names, as the pipeline renames them."""
    return df.rename(columns=schema.plan_renames(df, mapping))


def test_role_mapping_renames_to_standard():
    df = pd.DataFrame({"cid": ["1"], "act": ["A"], "ts": ["2012-01-01"]})
    mapping = ColumnMapping(case="cid", activity="act", timestamp="ts")
    out = _renamed(df, mapping)
    assert {CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN} <= set(out.columns)


def test_role_mapping_missing_source_raises():
    df = pd.DataFrame({"cid": ["1"]})
    with pytest.raises(SchemaError):
        _renamed(df, ColumnMapping(case="does_not_exist"))


def test_validate_required_roles_raises_on_missing():
    df = pd.DataFrame({CASE_COLUMN: ["1"], ACTIVITY_COLUMN: ["A"]})  # no timestamp
    with pytest.raises(SchemaError):
        validate_required_roles(df)


# --- type coercion ---------------------------------------------------------
def test_case_id_float_coerced_to_clean_string():
    df = pd.DataFrame(
        {
            CASE_COLUMN: [1.0, 2.0],
            ACTIVITY_COLUMN: ["A", "B"],
            TIMESTAMP_COLUMN: ["2012-01-01", "2012-01-02"],
        }
    )
    out = coerce_types(df)
    # 1.0 must become "1", never "1.0"
    assert out[CASE_COLUMN].tolist() == ["1", "2"]


def test_missing_case_id_preserved_as_na():
    df = pd.DataFrame(
        {
            CASE_COLUMN: [None, "2"],
            ACTIVITY_COLUMN: ["A", "B"],
            TIMESTAMP_COLUMN: ["2012-01-01", "2012-01-02"],
        }
    )
    out = coerce_types(df)
    assert pd.isna(out[CASE_COLUMN].iloc[0])
    assert out[CASE_COLUMN].iloc[1] == "2"


# --- timezones -------------------------------------------------------------
def test_naive_timestamp_localised_then_converted():
    # Naive Berlin winter time (UTC+1) -> UTC should shift back one hour.
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1"],
            ACTIVITY_COLUMN: ["A"],
            TIMESTAMP_COLUMN: ["2012-01-01 10:00:00"],
        }
    )
    out = coerce_types(df, assume_tz="Europe/Berlin", target_tz="UTC")
    ts = out[TIMESTAMP_COLUMN].iloc[0]
    assert str(ts.tz) == "UTC"
    assert ts == pd.Timestamp("2012-01-01 09:00:00", tz="UTC")


def test_aware_timestamp_converted_to_target():
    series = pd.Series(pd.to_datetime(["2012-01-01T12:00:00+02:00"]))
    out = ensure_timezone(series, target_tz="UTC")
    assert out.iloc[0] == pd.Timestamp("2012-01-01 10:00:00", tz="UTC")


def test_mixed_offset_timestamps_normalised_to_utc():
    series = pd.Series(["2012-01-01T10:00:00+02:00", "2012-01-01T10:00:00+00:00"])
    parsed = parse_timestamps(series)
    out = ensure_timezone(parsed, target_tz="UTC")
    assert out.tolist() == [
        pd.Timestamp("2012-01-01 08:00:00", tz="UTC"),
        pd.Timestamp("2012-01-01 10:00:00", tz="UTC"),
    ]


def test_values_without_an_offset_beside_ones_with_it_follow_the_assumed_zone():
    """Read as UTC, the naive 10:00 (Berlin) landed after 10:30+02:00, and the
    two events changed order without a word."""
    series = pd.Series(["2024-06-01 10:00:00", "2024-06-01 10:30:00+02:00"])
    notes: list[str] = []
    parsed = parse_timestamps(series, assume_tz="Europe/Berlin", notes=notes)
    assert parsed.tolist() == [
        pd.Timestamp("2024-06-01 08:00:00", tz="UTC"),
        pd.Timestamp("2024-06-01 08:30:00", tz="UTC"),
    ]
    assert len(notes) == 1
    assert "1 value without a time zone (e.g. '2024-06-01 10:00:00')" in notes[0]
    assert "read as Europe/Berlin" in notes[0]


def test_the_mix_is_reported_also_when_the_zone_is_utc():
    series = pd.Series(["2024-06-01 10:00:00", "2024-06-01 10:30:00+02:00", None])
    notes: list[str] = []
    parsed = parse_timestamps(series, notes=notes)
    assert parsed.tolist()[:2] == [
        pd.Timestamp("2024-06-01 10:00:00", tz="UTC"),
        pd.Timestamp("2024-06-01 08:30:00", tz="UTC"),
    ]
    assert pd.isna(parsed.iloc[2])
    assert len(notes) == 1 and "read as UTC" in notes[0]


def test_offsets_only_are_no_mix():
    notes: list[str] = []
    parse_timestamps(
        pd.Series(["2012-01-01T10:00:00+02:00", "2012-01-01T10:00:00+00:00"]),
        assume_tz="Europe/Berlin",
        notes=notes,
    )
    assert notes == []


def test_a_naive_value_in_a_skipped_hour_beside_offsets_keeps_its_order():
    series = pd.Series(["2024-03-31 02:30:00", "2024-03-31 03:30:00+02:00"])
    notes: list[str] = []
    parsed = parse_timestamps(series, assume_tz="Europe/Berlin", notes=notes)
    assert parsed.iloc[0] < parsed.iloc[1]
    assert any("skips when the clocks go forward" in note for note in notes)


def test_the_pipeline_orders_a_mixed_column_by_the_assumed_zone():
    from elkg.preprocessing import PreprocessingConfig, preprocess

    df = pd.DataFrame({
        "case:concept:name": ["1", "1"],
        "concept:name": ["a", "b"],
        "time:timestamp": ["2024-06-01 10:00:00", "2024-06-01 10:30:00+02:00"],
    })
    result = preprocess(df, PreprocessingConfig(assume_tz="Europe/Berlin"))
    assert result.df["concept:name"].tolist() == ["a", "b"]
    assert any("mixes 1 value without a time zone" in w for w in result.warnings)


def test_dayfirst_parses_german_dates_correctly():
    # Without dayfirst pandas reads '05.01.2024' month-first (1 May!) and turns
    # '13.01.2024' into NaT, which is silent corruption. dayfirst=True fixes both.
    series = pd.Series(["05.01.2024 10:00", "13.01.2024 11:00"])
    parsed = parse_timestamps(series, dayfirst=True)
    assert parsed.tolist() == [
        pd.Timestamp("2024-01-05 10:00:00"),
        pd.Timestamp("2024-01-13 11:00:00"),
    ]


def test_explicit_timestamp_format_is_strict():
    series = pd.Series(["05.01.2024 10:00", "2024-01-06 09:00"])
    parsed = parse_timestamps(series, fmt="%d.%m.%Y %H:%M")
    assert parsed.iloc[0] == pd.Timestamp("2024-01-05 10:00:00")
    assert pd.isna(parsed.iloc[1])  # off-format value -> NaT, counted downstream


def test_coerce_types_forwards_dayfirst():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1"],
            ACTIVITY_COLUMN: ["A"],
            TIMESTAMP_COLUMN: ["05.01.2024 10:00"],
        }
    )
    out = coerce_types(df, dayfirst=True)
    assert out[TIMESTAMP_COLUMN].iloc[0] == pd.Timestamp("2024-01-05 10:00", tz="UTC")


def test_unparsable_timestamp_becomes_nat():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1", "2"],
            ACTIVITY_COLUMN: ["A", "B"],
            TIMESTAMP_COLUMN: ["2012-01-01 10:00:00", "definitely not a date"],
        }
    )
    out = coerce_types(df)
    assert pd.isna(out[TIMESTAMP_COLUMN].iloc[1])
    assert not pd.isna(out[TIMESTAMP_COLUMN].iloc[0])


# --- auto detection --------------------------------------------------------
def test_auto_detect_columns_guesses_roles():
    df = pd.DataFrame(
        columns=["Case ID", "Activity", "Complete Timestamp", "Resource", "Amount"]
    )
    mapping = auto_detect_columns(df)
    assert mapping.case == "Case ID"
    assert mapping.activity == "Activity"
    assert mapping.timestamp == "Complete Timestamp"
    assert mapping.resource == "Resource"


def test_auto_detect_columns_german_headers():
    # DACH event logs frequently use German column names, so they must be detected.
    df = pd.DataFrame(
        columns=["Fallnummer", "Vorgang", "Zeitstempel", "Bearbeiter", "Betrag"]
    )
    mapping = auto_detect_columns(df)
    assert mapping.case == "Fallnummer"
    assert mapping.activity == "Vorgang"
    assert mapping.timestamp == "Zeitstempel"
    assert mapping.resource == "Bearbeiter"


def test_auto_detect_ignores_id_lookalike_for_activity():
    # 'event_id' contains the activity hint 'event' but is an identifier, not an
    # activity label, so it must not be picked as the activity role.
    df = pd.DataFrame(columns=["trace", "event_id", "task", "complete_timestamp"])
    mapping = auto_detect_columns(df)
    assert mapping.case == "trace"
    assert mapping.activity == "task"  # not 'event_id'
    assert mapping.timestamp == "complete_timestamp"


def test_auto_detect_matches_on_word_boundaries_not_substrings():
    # 'downtime' embeds 'time' but is a single word, so a substring matcher would wrongly
    # map it to the timestamp role. Word-boundary matching must leave it unassigned.
    df = pd.DataFrame(columns=["case", "activity", "downtime"])
    mapping = auto_detect_columns(df)
    assert mapping.timestamp is None
    assert mapping.case == "case"
    assert mapping.activity == "activity"


def test_auto_detect_prefers_complete_over_start_timestamp():
    # With both lifecycle timestamps present, 'complete' wins (event completion time).
    df = pd.DataFrame(columns=["case", "task", "start_timestamp", "complete_timestamp"])
    mapping = auto_detect_columns(df)
    assert mapping.timestamp == "complete_timestamp"
# ---------------------------------------------------------------------------
# Regression: duplicate resolution must actually leave unique labels
# ---------------------------------------------------------------------------
def test_dedupe_columns_avoids_colliding_with_an_existing_suffix():
    """['foo','foo','foo_2'] used to become ['foo','foo_2','foo_2'], still duplicated."""
    df = pd.DataFrame([[1, 2, 3]], columns=["foo", "foo", "foo_2"])
    out = schema.dedupe_columns(df)
    assert len(set(out.columns)) == len(out.columns)
    assert list(out.columns) == ["foo", "foo_3", "foo_2"]


def test_dedupe_columns_still_uses_plain_suffixes_when_free():
    df = pd.DataFrame([[1, 2]], columns=["foo", "foo"])
    assert list(schema.dedupe_columns(df).columns) == ["foo", "foo_2"]


# ---------------------------------------------------------------------------
# Identifier precision (float64 cannot hold ids beyond 2**53)
# ---------------------------------------------------------------------------
def test_imprecise_numeric_ids_counts_values_beyond_the_exact_range():
    series = pd.Series([9007199254740993.0, 9007199254740992.0, None, 1.0])
    assert schema.imprecise_numeric_ids(series) == 2


def test_imprecise_numeric_ids_ignores_safe_and_non_float_columns():
    assert schema.imprecise_numeric_ids(pd.Series([1.0, 2.0, None])) == 0
    assert schema.imprecise_numeric_ids(pd.Series(["9007199254740993"])) == 0
    assert schema.imprecise_numeric_ids(pd.Series([9007199254740993])) == 0  # int64 is exact


def test_large_float_ids_do_collapse_so_the_warning_is_the_only_defence():
    """Documents *why* we warn: the value is already lost by coercion time."""
    series = pd.Series([9007199254740993.0, 9007199254740992.0])
    assert schema._to_clean_string(series).nunique() == 1


# ---------------------------------------------------------------------------
# Epoch timestamps
# ---------------------------------------------------------------------------
def test_detect_epoch_unit_recognises_seconds_and_milliseconds():
    assert schema.detect_epoch_unit(pd.Series([1700000000, 1700003600])) == "s"
    assert schema.detect_epoch_unit(pd.Series([1700000000000, 1700003600000])) == "ms"


def test_detect_epoch_unit_handles_digit_strings():
    assert schema.detect_epoch_unit(pd.Series(["1700000000000", "1700003600000"])) == "ms"


def test_detect_epoch_unit_leaves_ordinary_columns_alone():
    assert schema.detect_epoch_unit(pd.Series(["2024-01-01", "2024-01-02"])) is None
    assert schema.detect_epoch_unit(pd.to_datetime(pd.Series(["2024-01-01"]))) is None
    assert schema.detect_epoch_unit(pd.Series([True, False])) is None
    assert schema.detect_epoch_unit(pd.Series([1, 2, 3])) is None  # implausible as any unit


def test_parse_timestamps_reads_epoch_seconds_instead_of_nanoseconds():
    parsed = schema.parse_timestamps(pd.Series([1700000000]))
    assert parsed.iloc[0].year == 2023


def test_parse_timestamps_honours_an_explicit_unit():
    parsed = schema.parse_timestamps(pd.Series([1700000000]), unit="ms")
    assert parsed.iloc[0].year == 1970


# ---------------------------------------------------------------------------
# Role candidates (several plausible columns for one role)
# ---------------------------------------------------------------------------
def test_role_candidates_lists_every_plausible_timestamp_column():
    df = pd.DataFrame(columns=["Case ID", "Activity", "Start Timestamp", "Complete Timestamp"])
    assert schema.role_candidates(df)["timestamp"] == [
        "Complete Timestamp",
        "Start Timestamp",
    ]


def test_auto_detect_prefers_completion_regardless_of_column_order():
    """Used to pick whichever of the two came first, silently reversing event order."""
    forward = pd.DataFrame(columns=["Case ID", "Act", "Start Timestamp", "Complete Timestamp"])
    reverse = pd.DataFrame(columns=["Case ID", "Act", "Complete Timestamp", "Start Timestamp"])
    assert auto_detect_columns(forward).timestamp == "Complete Timestamp"
    assert auto_detect_columns(reverse).timestamp == "Complete Timestamp"


def test_role_candidates_is_empty_for_roles_without_a_match():
    df = pd.DataFrame(columns=["a", "b"])
    assert schema.role_candidates(df)["timestamp"] == []


def _clicks(rows: int = 4, detail=None) -> pd.DataFrame:
    """The shape of BPI 2016 Clicks: no standard hint for case or activity, and
    a ``page_action_detail`` column that matches the hint "action" but is empty."""
    return pd.DataFrame(
        {
            "CustomerID": ["2025826"] * rows,
            "SessionID": [str(i) for i in range(rows)],
            "TIMESTAMP": ["2015-10-05 10:12:56.880000000"] * rows,
            "PAGE_NAME": ["50plus"] * rows,
            "page_action_detail": detail if detail is not None else [None] * rows,
        }
    )


def test_auto_detect_reads_the_bpi_2016_click_log():
    mapping = auto_detect_columns(_clicks())
    assert mapping.case == "CustomerID"
    assert mapping.activity == "PAGE_NAME"
    assert mapping.timestamp == "TIMESTAMP"
    assert mapping.resource is None


def test_a_mostly_empty_column_is_never_proposed_for_a_mandatory_role():
    """Proposing it would make preprocessing drop most events."""
    blank = _clicks(detail=["  ", "", None, "Zoeken"])  # 1 of 4 filled
    assert "page_action_detail" not in schema.role_candidates(blank)["activity"]
    half = _clicks(detail=["Zoeken", "Zoeken", None, None])  # 2 of 4 filled
    assert "page_action_detail" in schema.role_candidates(half)["activity"]


def test_the_optional_resource_may_be_sparse():
    df = pd.DataFrame(
        {"case": ["1"] * 4, "activity": ["A"] * 4, "resource": ["r1", None, None, None]}
    )
    assert auto_detect_columns(df).resource == "resource"


def test_the_fill_check_skips_frames_without_rows():
    """Callers that only know the header keep getting the name-based guess."""
    assert auto_detect_columns(_clicks(rows=0)).activity == "page_action_detail"
    assert schema.role_candidates(_clicks(rows=0))["activity"] == [
        "page_action_detail",
        "PAGE_NAME",
    ]


def test_a_specific_case_hint_still_beats_customer_id():
    """BPI 2016 Complaints: the dossier is the case, the customer an attribute."""
    df = pd.DataFrame(columns=["CustomerID", "ComplaintDossierID", "ContactDate"])
    assert auto_detect_columns(df).case == "ComplaintDossierID"


# --- a column of almost only different values is no activity ----------------
def _incidents(rows: int = 60) -> pd.DataFrame:
    """The shape of BPI 2014's activity log: ``IncidentActivity_Number`` holds
    one value per event and matches the activity hint just like the real
    ``IncidentActivity_Type``."""
    return pd.DataFrame(
        {
            "Incident ID": [f"IM{i // 6:07d}" for i in range(rows)],
            "DateStamp": [f"07-01-2013 08:{i % 60:02d}:00" for i in range(rows)],
            "IncidentActivity_Number": [f"{1_000_000 + i:011d}" for i in range(rows)],
            "IncidentActivity_Type": [("Open", "Assignment", "Closed")[i % 3] for i in range(rows)],
            "Assignment Group": ["TEAM0001"] * rows,
        }
    )


def test_a_column_of_nearly_unique_values_is_no_activity():
    df = _incidents()
    assert "IncidentActivity_Number" not in schema.role_candidates(df)["activity"]
    assert auto_detect_columns(df).activity == "IncidentActivity_Type"


def test_a_small_table_is_not_judged_by_its_distinct_values():
    """A dozen rows may well hold a dozen different activities."""
    assert "IncidentActivity_Number" in schema.role_candidates(_incidents(rows=12))["activity"]


def test_many_activities_on_many_events_stay_a_candidate():
    """BPI 2015 has 398 activities: many, but they repeat."""
    rows = 1000
    df = pd.DataFrame(
        {
            "case": [str(i // 10) for i in range(rows)],
            "activity": [f"01_HOOFD_{i % 150:03d}" for i in range(rows)],
        }
    )
    assert schema.role_candidates(df)["activity"] == ["activity"]


# --- one column, one role; the values veto what the names propose ----------
def _werkmap(rows: int = 3) -> pd.DataFrame:
    """The columns of BPI 2016 Werkmap Messages. ``EventDateTime`` matches the
    activity hint "event" as well as the timestamp hint "time"."""
    return pd.DataFrame(
        {
            "CustomerID": ["2032131"] * rows,
            "AgeCategory": ["18-29"] * rows,
            "Gender": ["M"] * rows,
            "Office_U": [271] * rows,
            "Office_W": [271] * rows,
            "EventDateTime": [f"2015-11-0{i + 1} 01:36:53.0000000" for i in range(rows)],
            "EventType": ["Werkmap message"] * rows,
            "HandlingChannelID": [1] * rows,
        }
    )


def test_auto_detect_gives_a_column_at_most_one_role():
    """Used to propose EventDateTime as activity and timestamp: the GUI refused
    to run, the CLI stopped with a missing timestamp."""
    assert auto_detect_columns(_werkmap()) == ColumnMapping(
        case="CustomerID", activity="EventType", timestamp="EventDateTime"
    )


def test_without_rows_the_detection_order_decides():
    """No values to look at, so the name makes EventDateTime a candidate for
    both roles. The timestamp takes its pick first."""
    assert schema.role_candidates(_werkmap(rows=0))["activity"] == [
        "EventDateTime",
        "EventType",
    ]
    mapping = auto_detect_columns(_werkmap(rows=0))
    assert (mapping.timestamp, mapping.activity) == ("EventDateTime", "EventType")


def test_a_date_column_is_a_candidate_for_the_timestamp_only():
    """Taking turns is not enough: once a better named column holds the
    timestamp, EventDateTime would be free for the activity."""
    df = _werkmap().assign(Timestamp=["2015-11-02 01:36:53"] * 3)
    assert schema.role_candidates(df)["activity"] == ["EventType"]
    mapping = auto_detect_columns(df)
    assert (mapping.timestamp, mapping.activity) == ("Timestamp", "EventType")


def test_a_date_column_is_no_case_or_resource_either():
    df = pd.DataFrame(
        {
            "Ticket Date": ["05.01.2024", "06.01.2024"],
            "Ticket Number": ["T-1", "T-2"],
            "Activity": ["Open", "Close"],
            "Timestamp": ["2024-01-05 10:00", "2024-01-06 11:00"],
            "User Last Login": ["2024-01-04 08:00", "2024-01-05 09:00"],
            "User Name": ["anna", "ben"],
        }
    )
    mapping = auto_detect_columns(df)
    assert (mapping.case, mapping.resource) == ("Ticket Number", "User Name")


def test_a_parsed_date_attribute_is_no_case_candidate():
    """XES: ``case:REG_DATE`` carries the token "case", but it holds dates."""
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["173688"],
            ACTIVITY_COLUMN: ["A_SUBMITTED"],
            TIMESTAMP_COLUMN: pd.to_datetime(["2011-10-01 00:38:44"], utc=True),
            "case:REG_DATE": pd.to_datetime(["2011-10-01 00:38:44"], utc=True),
        }
    )
    candidates = schema.role_candidates(df)
    assert candidates["case"] == [CASE_COLUMN]
    assert "case:REG_DATE" in candidates["timestamp"]


def test_a_few_dates_among_labels_keep_a_column_a_candidate():
    """Only a column that mostly holds dates is vetoed."""
    df = pd.DataFrame(
        {
            "case": ["1"] * 4,
            "event": ["Start", "2015-01-01", "Review", "End"],
            "timestamp": ["2015-01-01 10:00"] * 4,
        }
    )
    assert auto_detect_columns(df).activity == "event"


def _questions() -> pd.DataFrame:
    """The columns of BPI 2016 Questions: the day in ``ContactDate``, the time
    of day in two more columns, and no column named like an activity."""
    return pd.DataFrame(
        {
            "CustomerID": ["1876596", "722160"],
            "AgeCategory": ["18-29", "18-29"],
            "Gender": ["M", "M"],
            "Office_U": [257, 305],
            "Office_W": [261, 305],
            "ContactDate": ["2015-08-24", "2015-08-27"],
            "ContactTimeStart": ["14:00:34.0000000", "11:50:08.0000000"],
            "ContactTimeEnd": ["14:05:23.0000000", "11:55:34.0000000"],
            "QuestionThemeID": [41, 41],
            "QuestionSubthemeID": [28861, 15159],
            "QuestionTopicID": [28896, 11672],
            "QuestionTheme": ["WN WW", "WN WW"],
            "QuestionSubtheme": ["Sollicitatie", "Betaling"],
            "QuestionTopic": ["Sollicitatieplicht", "Uitkering"],
            "QuestionTheme_EN": ["WN WW", "WN WW"],
            "QuestionSubtheme_EN": ["Application", "Payment"],
            "QuestionTopic_EN": ["Job duty", "Benefits"],
        }
    )


def test_a_time_of_day_without_a_date_is_no_timestamp():
    assert schema.role_candidates(_questions())["timestamp"] == ["ContactDate"]
    mapping = auto_detect_columns(_questions())
    assert (mapping.case, mapping.timestamp) == ("CustomerID", "ContactDate")
    # Theme, subtheme or topic: which one is the activity is the user's
    # choice, so the GUI asks instead of guessing.
    assert mapping.activity is None


def test_pandas_would_date_a_bare_time_of_day_today():
    """Why a bare time of day cannot be the timestamp: every event would land on
    the day the log is read, and each case be ordered by the time of day."""
    before = pd.Timestamp.now().date()
    parsed = parse_timestamps(pd.Series(["14:00:34.0000000"]))
    after = pd.Timestamp.now().date()
    assert parsed.iloc[0].date() in {before, after}


def test_a_detail_table_gets_no_case_and_no_activity():
    """BPI 2014 Detail_Change: one row per change and affected item, nine date
    columns, no events. No column is named like a case or an activity, and
    None is right: the GUI asks instead of guessing."""
    df = pd.DataFrame(
        {
            "CI Name (aff)": ["HMD000002"],
            "CI Type (aff)": ["hardware"],
            "CI Subtype (aff)": ["MigratieDummy"],
            "Service Component WBS (aff)": ["WBS000195"],
            "Change ID": ["C00000003"],
            "Change Type": ["Release Type 11"],
            "Risk Assessment": ["Minor Change"],
            "Emergency Change": ["N"],
            "CAB-approval needed": ["N"],
            "Planned Start": ["30-8-2012 7:00"],
            "Planned End": ["26-12-2013 0:00"],
            "Scheduled Downtime Start": [None],
            "Scheduled Downtime End": [None],
            "Actual Start": ["18-12-2013 14:00"],
            "Actual End": ["18-12-2013 16:15"],
            "Requested End Date": ["1-6-2012 0:00"],
            "Change record Open Time": ["1-9-2011 9:13"],
            "Change record Close Time": ["18-12-2013 16:16"],
            "Originated from": ["Problem"],
            "# Related Interactions": [None],
            "# Related Incidents": [None],
        }
    )
    mapping = auto_detect_columns(df)
    assert (mapping.case, mapping.activity) == (None, None)


@pytest.mark.parametrize(
    "value",
    [
        "2015-11-02 01:36:53.0000000",  # BPI 2016
        "2022-02-21T02:54:47+00:00",  # Microsoft Business Assignments
        "2011-10-01 00:38:44.546000+00:00",  # the tool's own companion CSV
        "2015-08-24",
        "30-8-2012 7:00",  # BPI 2014
        "05/02/2012 13:32:57",
        "9.3.10 8:05",  # Regensburg Call Center, two-digit year
        "04-30-22",  # Amazon, month first
        "5/1/2024 10:00 AM",
    ],
)
def test_date_value_matches_the_dates_logs_write(value):
    assert schema.DATE_VALUE.fullmatch(value)


@pytest.mark.parametrize(
    "value",
    [
        "1.2.10 Prüfung",  # a numbered step
        "2015-000123",  # an id with the year in front
        "20240105",  # bare digits could as well be an id
        "12-34-56",  # no month 34
        "173688",
        "A_SUBMITTED",
        "14:00:34.0000000",  # a time of day, no date
    ],
)
def test_date_value_leaves_ids_and_labels_alone(value):
    assert not schema.DATE_VALUE.fullmatch(value)


@pytest.mark.parametrize(
    "value, expected",
    [
        ("14:00:34.0000000", True),
        ("9:05", True),
        ("2:30 PM", True),
        ("2015-08-24", False),
        ("25:00", False),
        ("9:5", False),
    ],
)
def test_time_of_day(value, expected):
    assert bool(schema.TIME_OF_DAY.fullmatch(value)) is expected


def test_role_mapping_rejects_one_column_in_two_roles():
    """rename() would keep only one, and the other role would look 'missing'."""
    df = pd.DataFrame({"id": ["1"], "act": ["A"], "ts": ["2024-01-01"]})
    mapping = ColumnMapping(case="id", activity="act", timestamp="ts", resource="id")
    with pytest.raises(SchemaError, match="two roles"):
        _renamed(df, mapping)


# --- a role column displacing one that already has the standard name -------
def _standard_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            CASE_COLUMN: ["1"],
            ACTIVITY_COLUMN: ["A"],
            TIMESTAMP_COLUMN: ["2024-01-01"],
            schema.RESOURCE_COLUMN: ["r1"],
            "other": ["x"],
        }
    )


@pytest.mark.parametrize(
    "role, standard",
    [
        ("case", CASE_COLUMN),
        ("activity", ACTIVITY_COLUMN),
        ("timestamp", TIMESTAMP_COLUMN),
        ("resource", schema.RESOURCE_COLUMN),
    ],
)
def test_the_displaced_column_keeps_its_data_under_a_readable_name(role, standard):
    df = _standard_frame()
    out = _renamed(df, ColumnMapping(**{role: "other"}))
    assert list(out.columns).count(standard) == 1
    assert out[standard].iloc[0] == "x"
    displaced = f"{standard} (original)"
    assert out[displaced].iloc[0] == df[standard].iloc[0]


def test_a_taken_original_name_counts_up():
    df = _standard_frame()
    df[f"{TIMESTAMP_COLUMN} (original)"] = ["kept"]
    renames = schema.plan_renames(df, ColumnMapping(timestamp="other"))
    assert renames[TIMESTAMP_COLUMN] == f"{TIMESTAMP_COLUMN} (original 2)"


def test_a_swap_displaces_nothing():
    df = _standard_frame()
    mapping = ColumnMapping(case=ACTIVITY_COLUMN, activity=CASE_COLUMN)
    assert schema.plan_renames(df, mapping) == {
        ACTIVITY_COLUMN: CASE_COLUMN,
        CASE_COLUMN: ACTIVITY_COLUMN,
    }
    out = _renamed(df, mapping)
    assert out[CASE_COLUMN].iloc[0] == "A"
    assert not any("(original)" in c for c in out.columns)


def test_a_column_in_its_own_role_is_no_rename():
    df = _standard_frame()
    assert schema.plan_renames(df, ColumnMapping(timestamp=TIMESTAMP_COLUMN)) == {}


# ---------------------------------------------------------------------------
# Unhashable cells (nested XES attributes)
# ---------------------------------------------------------------------------
def test_unhashable_columns_finds_dict_and_list_columns():
    df = pd.DataFrame(
        {
            "plain": ["a", "b"],
            "numbers": [1, 2],
            "nested": [{"v": 1}, {"v": 2}],
            "tags": [["x"], ["y"]],
        }
    )
    assert schema.unhashable_columns(df) == [2, 3]


def test_hashable_frame_returns_the_original_when_nothing_is_wrong():
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    assert schema.hashable_frame(df) is df


def test_hashable_frame_stringifies_only_the_offending_columns():
    df = pd.DataFrame({"a": [1, 2], "nested": [{"v": 1}, {"v": 2}]})
    out = schema.hashable_frame(df)
    assert out is not df
    assert out["a"].tolist() == [1, 2]
    assert out["nested"].tolist() == ["{'v': 1}", "{'v': 2}"]
    assert df["nested"].tolist() == [{"v": 1}, {"v": 2}]  # original untouched


def test_hashable_frame_keeps_the_column_labels():
    """Callers pass a `subset` of column names, so labels must survive."""
    df = pd.DataFrame({"a": [1], "nested": [{"v": 1}]})
    assert list(schema.hashable_frame(df).columns) == ["a", "nested"]


def test_is_year_first_needs_the_whole_column():
    """One day-first value means the column is not ISO and the flag must stand."""
    assert is_year_first(pd.Series(["2024-01-05", "2024-02-06"]))
    assert not is_year_first(pd.Series(["2024-01-05", "06.02.2024"]))
    assert not is_year_first(pd.Series(["05.01.2024"]))
    assert not is_year_first(pd.Series([], dtype=object))


def test_parse_timestamps_ignores_dayfirst_on_an_iso_column():
    values = pd.Series(["2024-01-05", "2024-02-26"])
    parsed = parse_timestamps(values, dayfirst=True)
    assert list(parsed.dt.month) == [1, 2]  # not swapped, and nothing is NaT
    assert parsed.notna().all()


def test_parse_timestamps_still_honours_dayfirst_where_it_matters():
    parsed = parse_timestamps(pd.Series(["05.01.2024"]), dayfirst=True)
    assert parsed.iloc[0].month == 1 and parsed.iloc[0].day == 5


# ---------------------------------------------------------------------------
# Day or month first, decided by the values
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "values, dayfirst",
    [
        (["07-01-2013 08:17:17", "25-09-2013 08:27:40"], True),  # BPI 2014
        (["01/06/2020", "26/05/2020"], True),  # Brazilian Court
        (["9.3.10 8:05", "25.3.10 9:32"], True),  # Regensburg, two-digit year
        (["04-12-2022", "04-30-22"], False),  # Amazon, US order
    ],
)
def test_detect_date_order_finds_the_value_that_proves_it(values, dayfirst):
    order = schema.detect_date_order(pd.Series(values))
    assert order.dayfirst is dayfirst
    assert not order.undecidable and not order.conflicting
    assert order.example == values[0]


def test_detect_date_order_cannot_tell_when_every_field_is_twelve_or_less():
    order = schema.detect_date_order(pd.Series(["05.01.2024", "06.02.2024"]))
    assert order.dayfirst is None
    assert order.undecidable
    assert order.example == "05.01.2024"


def test_detect_date_order_reports_a_column_that_mixes_both():
    order = schema.detect_date_order(pd.Series(["25.03.2010", "03/26/2010"]))
    assert order.conflicting
    assert order.dayfirst is None
    assert (order.day_first_example, order.month_first_example) == ("25.03.2010", "03/26/2010")


@pytest.mark.parametrize(
    "series",
    [
        pd.Series(["2016-01-15 07:51:40", "2015-09-15"]),  # ISO: nothing to decide
        pd.Series([1700000000, 1700003600]),  # epoch numbers
        pd.to_datetime(pd.Series(["2024-01-05"])),  # already parsed (XES)
        pd.Series(["45.13.2024"]),  # neither a day nor a month above 12 fits
    ],
)
def test_detect_date_order_leaves_other_columns_alone(series):
    order = schema.detect_date_order(series)
    assert order.dayfirst is None and not order.conflicting
    assert order.day_first_example is None and order.month_first_example is None


def test_date_in_words_reads_a_value_both_ways():
    assert schema.date_in_words("05.01.2024", dayfirst=True) == "5 January 2024"
    assert schema.date_in_words("05.01.2024", dayfirst=False) == "1 May 2024"
    assert schema.date_in_words("no date", dayfirst=True) is None


def test_parse_timestamps_keeps_iso_values_of_every_precision():
    """pandas fixes the format on the first value; the ISO parser does not."""
    values = pd.Series(["2016-01-15 07:51:40.967000000", "2015-09-15 10:11:36", "2015-09-16", None])
    parsed = parse_timestamps(values)
    assert parsed.iloc[:3].notna().all()
    assert parsed.iloc[1] == pd.Timestamp("2015-09-15 10:11:36")
    assert pd.isna(parsed.iloc[3])


def test_the_iso_reread_does_not_guess_invalid_dates():
    parsed = parse_timestamps(pd.Series(["2016-01-15 07:51", "2016-02-30 10:00"]))
    assert parsed.iloc[0] == pd.Timestamp("2016-01-15 07:51")
    assert pd.isna(parsed.iloc[1])


# ---------------------------------------------------------------------------
# Clock changes: no event lost, order kept, reported
# ---------------------------------------------------------------------------
def test_a_skipped_hour_moves_to_its_end_instead_of_nat():
    """02:30 on 31 March 2024 did not exist in Germany."""
    series = pd.Series(pd.to_datetime(["2024-03-31 01:30", "2024-03-31 02:30", "2024-03-31 03:10"]))
    notes: list[str] = []
    out = ensure_timezone(series, assume_tz="Europe/Berlin", notes=notes)
    assert out.notna().all()
    assert out.iloc[1] == pd.Timestamp("2024-03-31 01:00", tz="UTC")  # 03:00 local
    assert out.is_monotonic_increasing
    assert "1 timestamp falls into the hour that Europe/Berlin skips" in notes[0]


def test_a_doubled_hour_is_read_as_standard_time_and_keeps_its_order():
    """02:30 on 27 October 2024 existed twice in Germany."""
    series = pd.Series(pd.to_datetime(["2024-10-27 01:30", "2024-10-27 02:30", "2024-10-27 03:10"]))
    notes: list[str] = []
    out = ensure_timezone(series, assume_tz="Europe/Berlin", notes=notes)
    assert out.iloc[1] == pd.Timestamp("2024-10-27 01:30", tz="UTC")  # UTC+1
    assert out.is_monotonic_increasing
    assert "has twice" in notes[0] and "standard time" in notes[0]


def test_utc_has_no_clock_changes_to_report():
    notes: list[str] = []
    ensure_timezone(pd.Series(pd.to_datetime(["2024-03-31 02:30"])), notes=notes)
    assert notes == []
