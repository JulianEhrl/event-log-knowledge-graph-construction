"""End-to-end tests for the preprocessing pipeline."""

from __future__ import annotations

import pandas as pd
import pytest

from elkg.preprocessing import (
    ACTIVITY_COLUMN,
    CASE_COLUMN,
    LIFECYCLE_COLUMN,
    RESOURCE_COLUMN,
    TIMESTAMP_COLUMN,
    ColumnMapping,
    PreprocessingConfig,
    SchemaError,
    preprocess,
)


def test_preprocess_dataframe_end_to_end(messy_log_df):
    result = preprocess(messy_log_df)
    # 7 raw rows -> drop missing-case + unparsable-ts = 5 events; the duplicate stays.
    assert result.report_before.n_events == 7
    assert result.report_after.n_events == 5
    assert result.report_after.n_cases == 2
    # Output is sorted and timezone-aware.
    assert str(result.df[TIMESTAMP_COLUMN].dtype.tz) == "UTC"
    assert result.df[CASE_COLUMN].tolist() == ["1", "1", "1", "2", "2"]
    removed = preprocess(messy_log_df, PreprocessingConfig(drop_duplicate_events=True))
    assert removed.report_after.n_events == 4


def test_preprocess_records_actions(messy_log_df):
    result = preprocess(messy_log_df)
    joined = "\n".join(result.actions_log)
    assert "duplicate" in joined.lower()
    assert "Sorted" in joined


def test_preprocess_csv_file(mini_csv_path):
    config = PreprocessingConfig(
        mapping=ColumnMapping(
            case="case_id",
            activity="activity",
            timestamp="timestamp",
            resource="resource",
        )
    )
    result = preprocess(mini_csv_path, config)
    # The 'not-a-date' row becomes NaT and is dropped as a missing mandatory field.
    assert result.report_before.n_events == 5
    assert result.report_after.n_events == 4
    assert {CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN} <= set(result.df.columns)


def test_preprocess_missing_required_column_raises():
    df = pd.DataFrame({CASE_COLUMN: ["1"], ACTIVITY_COLUMN: ["A"]})  # no timestamp
    with pytest.raises(SchemaError):
        preprocess(df)


def test_preprocess_variant_filter():
    rows = []
    for case, acts in {"1": "AB", "2": "AB", "3": "AC"}.items():
        for i, act in enumerate(acts):
            rows.append(
                [case, act, f"2012-01-0{int(case)}T1{i}:00:00+00:00"]
            )
    df = pd.DataFrame(rows, columns=[CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN])
    config = PreprocessingConfig(variant_min_cases=2)
    result = preprocess(df, config)
    assert set(result.df[CASE_COLUMN]) == {"1", "2"}
    assert any("variant" in a.lower() for a in result.actions_log)


def test_preprocess_german_dates_with_dayfirst():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1", "1"],
            ACTIVITY_COLUMN: ["A", "B"],
            TIMESTAMP_COLUMN: ["05.01.2024 10:00", "13.01.2024 11:00"],
        }
    )
    result = preprocess(df, PreprocessingConfig(dayfirst=True))
    # Both rows survive (nothing becomes NaT) and 05.01. means January 5th.
    assert result.report_after.n_events == 2
    assert result.df[TIMESTAMP_COLUMN].tolist() == [
        pd.Timestamp("2024-01-05 10:00", tz="UTC"),
        pd.Timestamp("2024-01-13 11:00", tz="UTC"),
    ]


def test_case_ids_and_activities_that_look_like_placeholders_stay():
    """Sepsis has a case 'NA', Hospital Billing cases 'NAN' and 'NONE', the
    hospital log activities 'unknown' with a real activity code. Treated as
    missing, whole cases were deleted."""
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["NA", "NA", "NAN", "NONE"],
            ACTIVITY_COLUMN: ["A", "unknown", "B", "C"],
            TIMESTAMP_COLUMN: ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
        }
    )
    result = preprocess(df)
    assert result.report_after.n_events == 4
    assert sorted(set(result.df[CASE_COLUMN])) == ["NA", "NAN", "NONE"]
    assert "unknown" in set(result.df[ACTIVITY_COLUMN])
    assert result.warnings == []


def test_blank_role_values_are_missing_without_a_warning():
    """All 15 LOGGEN logs write value="" as the resource of every event."""
    df = _minimal_log(**{RESOURCE_COLUMN: ["", "  "]})
    result = preprocess(df)
    assert result.df[RESOURCE_COLUMN].isna().all()
    assert "Treated empty values as missing: resource (2)" in result.actions_log
    assert result.warnings == []


def test_empty_rows_are_skipped_before_anything_is_counted():
    df = _minimal_log()
    df.loc[len(df)] = [None] * df.shape[1]
    result = preprocess(df)
    assert result.report_before.n_events == 2
    assert "Skipped 1 empty row (no value in any column)" in result.actions_log
    assert not any("ohne Case" in a for a in result.actions_log)


def test_preprocess_lifecycle_filter():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1", "1", "1"],
            ACTIVITY_COLUMN: ["A", "A", "B"],
            TIMESTAMP_COLUMN: [
                "2012-01-01T10:00:00+00:00",
                "2012-01-01T11:00:00+00:00",
                "2012-01-01T12:00:00+00:00",
            ],
            LIFECYCLE_COLUMN: ["START", "COMPLETE", "COMPLETE"],
        }
    )
    result = preprocess(df, PreprocessingConfig(lifecycle_keep=("complete",)))
    assert result.report_after.n_events == 2  # the START event is filtered out
    assert any("lifecycle" in a.lower() for a in result.actions_log)


def _two_spellings(first: str, second: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            CASE_COLUMN: ["1", "2", "3"],
            ACTIVITY_COLUMN: [first, first, second],
            TIMESTAMP_COLUMN: ["2012-01-01T10:00:00+00:00"] * 3,
        }
    )


def test_blank_variants_are_merged_without_asking():
    result = preprocess(_two_spellings("Send Invoice", "Send  Invoice"))
    assert set(result.df[ACTIVITY_COLUMN]) == {"Send Invoice"}
    assert any("'Send␣␣Invoice' → 'Send Invoice'" in a for a in result.actions_log)
    assert result.warnings == []


def test_blank_variants_can_be_kept_apart():
    config = PreprocessingConfig(merge_whitespace_variants=False)
    result = preprocess(_two_spellings("Send Invoice", "Send  Invoice"), config)
    assert result.report_after.n_activities == 2


def test_case_variants_are_named_but_kept_apart_unless_asked():
    result = preprocess(_two_spellings("Send Invoice", "send invoice"))
    assert result.report_after.n_activities == 2
    assert any("differ only in upper and lower case" in w for w in result.warnings)


def test_case_variants_merge_into_the_more_frequent_spelling():
    config = PreprocessingConfig(merge_case_variants=True)
    result = preprocess(_two_spellings("Send Invoice", "send invoice"), config)
    assert set(result.df[ACTIVITY_COLUMN]) == {"Send Invoice"}
    assert result.warnings == []


def test_keeping_case_variants_apart_on_purpose_is_silent():
    config = PreprocessingConfig(merge_case_variants=False)
    result = preprocess(_two_spellings("Send Invoice", "send invoice"), config)
    assert result.report_after.n_activities == 2
    assert result.warnings == []


def _two_variants() -> pd.DataFrame:
    """Two activities, each in two spellings that differ only in case."""
    return pd.DataFrame(
        {
            CASE_COLUMN: ["1", "1", "1", "2", "2", "2"],
            ACTIVITY_COLUMN: ["Send Invoice", "send invoice", "Pay", "Send Invoice", "PAY", "Pay"],
            TIMESTAMP_COLUMN: [f"2012-01-01T1{i}:00:00+00:00" for i in range(6)],
        }
    )


def test_case_variants_can_be_merged_one_activity_at_a_time():
    # named in another spelling and case than the one it becomes
    result = preprocess(_two_variants(), PreprocessingConfig(merge_case_variants=("SEND  invoice",)))
    assert set(result.df[ACTIVITY_COLUMN]) == {"Send Invoice", "Pay", "PAY"}
    assert result.warnings == []
    assert any("'send invoice' → 'Send Invoice'" in a for a in result.actions_log)
    assert not any("'PAY'" in a for a in result.actions_log)


def test_each_named_case_variant_is_merged_and_an_unknown_name_is_reported():
    config = PreprocessingConfig(merge_case_variants=("pay", "Send Invoice", "Approve"))
    result = preprocess(_two_variants(), config)
    assert set(result.df[ACTIVITY_COLUMN]) == {"Send Invoice", "Pay"}
    assert result.warnings == [
        "No activity in the log is spelled 'Approve' in another upper and lower "
        "case, so nothing was merged for it."
    ]


def test_no_named_case_variant_keeps_them_apart_without_a_warning():
    result = preprocess(_two_variants(), PreprocessingConfig(merge_case_variants=()))
    assert result.report_after.n_activities == 4
    assert result.warnings == []


def test_summary_is_readable(messy_log_df):
    result = preprocess(messy_log_df)
    summary = result.summary()
    assert "Steps performed" in summary
    assert "7 → 5 events" in summary


def _semicolon_csv(tmp_path, encoding="utf-8"):
    """A semicolon-separated log, as shipped by the BPI 2014/2016 challenges."""
    path = tmp_path / "log.csv"
    path.write_text(
        "case;activity;timestamp\n"
        "1;A;2024-01-01T08:00:00\n"
        "1;B;2024-01-01T09:00:00\n"
        "2;A;2024-01-02T08:00:00\n",
        encoding=encoding,
    )
    return path


def test_preprocess_autodetects_csv_format_and_logs_it(tmp_path):
    result = preprocess(
        _semicolon_csv(tmp_path),
        PreprocessingConfig(
            mapping=ColumnMapping(
                case="case", activity="activity", timestamp="timestamp"
            )
        ),
    )
    assert result.report_after.n_events == 3
    assert result.report_after.n_cases == 2
    joined = "\n".join(result.actions_log)
    assert "Detected CSV format" in joined and "';'" in joined


def test_preprocess_explicit_csv_sep_skips_detection(tmp_path):
    """An explicit separator wins and is not reported as detected."""
    with pytest.raises(SchemaError):
        # sep="," collapses the file into a single column, so the role columns
        # are missing and validation fails instead of silently mis-parsing.
        preprocess(
            _semicolon_csv(tmp_path),
            PreprocessingConfig(
                csv_sep=",",
                mapping=ColumnMapping(
                    case="case", activity="activity", timestamp="timestamp"
                ),
            ),
        )


def test_preprocess_activity_prefix_filter_builds_a_sub_log():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1", "1", "1", "2", "2"],
            ACTIVITY_COLUMN: ["A_SUBMITTED", "W_Review", "A_ACCEPTED", "W_Call", "W_Fix"],
            TIMESTAMP_COLUMN: pd.to_datetime(
                [
                    "2012-01-01 10:00",
                    "2012-01-01 11:00",
                    "2012-01-01 12:00",
                    "2012-01-02 09:00",
                    "2012-01-02 10:00",
                ]
            ),
        }
    )
    result = preprocess(df, PreprocessingConfig(activity_keep_prefixes=("A_",)))
    assert result.report_after.n_events == 2
    assert result.report_after.n_cases == 1  # case 2 has no A_ event and disappears
    action = next(a for a in result.actions_log if "prefix" in a)
    assert "removed 3 events, which left 1 case empty" in action


def test_preprocess_without_activity_prefixes_is_unchanged(standard_log_df):
    baseline = preprocess(standard_log_df, PreprocessingConfig())
    filtered = preprocess(standard_log_df, PreprocessingConfig(activity_keep_prefixes=None))
    assert filtered.report_after.n_events == baseline.report_after.n_events
    assert not any("prefix" in a for a in filtered.actions_log)


# ---------------------------------------------------------------------------
# Warnings: things that went through but may be a misreading
# ---------------------------------------------------------------------------
def _minimal_log(**columns) -> pd.DataFrame:
    base = {
        CASE_COLUMN: ["c1", "c1"],
        ACTIVITY_COLUMN: ["a", "b"],
        TIMESTAMP_COLUMN: ["2024-01-01", "2024-01-02"],
    }
    base.update(columns)
    return pd.DataFrame(base)


def test_a_clean_log_produces_no_warnings(standard_log_df):
    assert preprocess(standard_log_df).warnings == []


def test_warns_about_identifiers_that_lost_precision():
    df = pd.DataFrame(
        {
            "cid": [9007199254740993, 9007199254740992, None, 9007199254740993],
            "act": ["a", "b", "c", "d"],
            "ts": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
        }
    )
    result = preprocess(
        df,
        PreprocessingConfig(
            mapping=ColumnMapping(case="cid", activity="act", timestamp="ts")
        ),
    )
    assert any("merge unnoticed" in w for w in result.warnings)
    # The damage itself is unavoidable at this point, hence the warning.
    assert result.report_after.n_cases == 1


def test_epoch_timestamps_are_read_as_seconds_and_reported():
    """Only one unit puts 1700000000 between 1990 and 2100: certain, so no warning."""
    result = preprocess(_minimal_log(**{TIMESTAMP_COLUMN: [1700000000, 1700003600]}))
    assert result.df[TIMESTAMP_COLUMN].iloc[0].year == 2023
    assert any("Unix time in seconds" in a for a in result.actions_log)
    assert result.warnings == []


def test_numbers_no_unit_fits_are_warned_about():
    """Read as nanoseconds they all land on 1 January 1970, inside the
    plausible range, so without this nothing would say so."""
    result = preprocess(_minimal_log(**{TIMESTAMP_COLUMN: [20240105, 20240106]}))
    assert any("no unit gives points in time" in w for w in result.warnings)


def test_a_chosen_time_zone_moves_clock_times_to_utc():
    result = preprocess(
        _minimal_log(**{TIMESTAMP_COLUMN: ["2024-01-05 10:00", "2024-07-05 10:00"]}),
        PreprocessingConfig(assume_tz="Europe/Berlin"),
    )
    assert result.df[TIMESTAMP_COLUMN].tolist() == [
        pd.Timestamp("2024-01-05 09:00", tz="UTC"),  # winter: UTC+1
        pd.Timestamp("2024-07-05 08:00", tz="UTC"),  # summer: UTC+2
    ]
    assert any("read as Europe/Berlin" in a for a in result.actions_log)
    assert result.warnings == []


def test_clock_change_hours_keep_their_events_and_are_named():
    """02:30 on 31 March 2024 did not exist in Germany, 02:30 on 27 October
    existed twice. Both events used to become NaT and be dropped."""
    values = ["2024-03-31 01:30", "2024-03-31 02:30", "2024-10-27 02:30", "2024-10-27 03:30"]
    result = preprocess(
        _minimal_log(
            **{CASE_COLUMN: ["c1"] * 4, ACTIVITY_COLUMN: list("abcd"), TIMESTAMP_COLUMN: values}
        ),
        PreprocessingConfig(assume_tz="Europe/Berlin"),
    )
    assert len(result.df) == 4
    assert result.df[TIMESTAMP_COLUMN].is_monotonic_increasing  # the order survives
    warning = next(w for w in result.warnings if "when the clocks go forward" in w)
    assert "has twice" in warning


def test_epoch_unit_can_be_forced():
    result = preprocess(
        _minimal_log(**{TIMESTAMP_COLUMN: [1700000000, 1700003600]}),
        PreprocessingConfig(timestamp_unit="ms"),
    )
    assert result.df[TIMESTAMP_COLUMN].iloc[0].year == 1970
    assert not any("Unix time" in w for w in result.warnings)


def test_epoch_strings_no_longer_drop_every_event():
    result = preprocess(
        _minimal_log(**{TIMESTAMP_COLUMN: ["1700000000000", "1700003600000"]})
    )
    assert result.report_after.n_events == 2
    assert result.df[TIMESTAMP_COLUMN].iloc[0].year == 2023


def test_warns_about_sentinel_timestamps():
    """A sentinel pandas can represent is kept; flagging it is the user's call."""
    result = preprocess(
        _minimal_log(**{TIMESTAMP_COLUMN: ["2024-01-01", "1900-01-01"]})
    )
    assert result.report_after.n_events == 2  # not dropped, just flagged
    assert any("outside 1970" in w for w in result.warnings)


def test_out_of_range_timestamps_are_named_and_explained():
    """A sentinel outside datetime64's range cannot be kept, but must be named.

    ``9999-12-31`` reads perfectly well and is dropped anyway, because pandas
    cannot store it. Without its own warning the generic drop message blames a
    reading problem and suggests day-first, an explicit format and an epoch
    unit: three fixes that cannot possibly apply.
    """
    result = preprocess(
        _minimal_log(**{TIMESTAMP_COLUMN: ["2024-01-01", "9999-12-31"]})
    )
    assert result.report_after.n_events == 1  # unrepresentable, so unavoidable

    named = [w for w in result.warnings if "'9999-12-31' (1)" in w]
    assert len(named) == 1, "the offending value must be named exactly once"
    # The drop message points back at it instead of guessing a cause.
    assert any(
        "outside the range that can be stored (see the warning above)" in w
        for w in result.warnings
    )

    # The misdiagnosis this warning exists to prevent.
    assert not any("did not read as a date at all" in w for w in result.warnings)


def test_unreadable_timestamps_still_report_a_reading_problem():
    """The out-of-range branch must not swallow genuine parse failures."""
    result = preprocess(
        _minimal_log(**{TIMESTAMP_COLUMN: ["2024-01-01", "not a date"]})
    )
    assert result.report_after.n_events == 1
    assert any("did not read as a date at all" in w for w in result.warnings)
    assert not any("darstellbaren Bereichs" in w for w in result.warnings)


def test_resource_placeholders_are_missing_and_named_unless_decided():
    """BPI 2019 records 'NONE' as the resource of a quarter of its events."""
    df = _minimal_log(**{RESOURCE_COLUMN: ["NONE", "Ann"]})
    result = preprocess(df)
    assert result.df[RESOURCE_COLUMN].isna().tolist() == [True, False]
    assert "Treated placeholders in the resource as missing: 'NONE' (1)" in result.actions_log
    assert any(
        "'NONE' (1)" in w and "--no-resource-placeholders-as-missing" in w
        for w in result.warnings
    )

    decided = preprocess(df, PreprocessingConfig(resource_placeholders_as_missing=True))
    assert decided.df[RESOURCE_COLUMN].isna().tolist() == [True, False]
    assert decided.warnings == []

    kept = preprocess(df, PreprocessingConfig(resource_placeholders_as_missing=False))
    assert kept.df[RESOURCE_COLUMN].tolist() == ["NONE", "Ann"]
    assert kept.warnings == []


def _repeated_log() -> pd.DataFrame:
    """'Record Service Entry Sheet' twice in the same minute, as in BPI 2019."""
    rows = [
        ["c1", "Record Service Entry Sheet", "2018-06-29 05:19"],
        ["c1", "Record Service Entry Sheet", "2018-06-29 05:19"],
        ["c1", "Clear Invoice", "2018-07-05 12:13"],
    ]
    return pd.DataFrame(rows, columns=[CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN])


def test_duplicates_are_kept_and_named_unless_decided():
    result = preprocess(_repeated_log())
    assert result.report_after.n_events == 3
    assert "Kept 1 duplicate event as an event of its own" in result.actions_log
    (warning,) = result.warnings
    assert warning.startswith(
        "1 event equals another event of the same case in every column "
        "(33.3% of the log), at the activity 'Record Service Entry Sheet'."
    )
    assert "The timestamps are only precise to the minute." in warning
    assert "--drop-duplicates" in warning


def test_a_decision_on_duplicates_silences_the_warning():
    kept = preprocess(_repeated_log(), PreprocessingConfig(drop_duplicate_events=False))
    assert kept.report_after.n_events == 3 and kept.warnings == []
    dropped = preprocess(_repeated_log(), PreprocessingConfig(drop_duplicate_events=True))
    assert dropped.report_after.n_events == 2 and dropped.warnings == []
    assert "Removed 1 duplicate event" in dropped.actions_log


def test_summary_lists_the_warnings():
    result = preprocess(_minimal_log(**{TIMESTAMP_COLUMN: ["05.01.2024", "06.02.2024"]}))
    assert "Warnings:" in result.summary()


def test_drop_reasons_are_named_per_column():
    df = _minimal_log(**{TIMESTAMP_COLUMN: ["2024-01-01", "not-a-date"]})
    result = preprocess(df)
    assert any(f"{TIMESTAMP_COLUMN}: 1" in a for a in result.actions_log)


def test_a_high_drop_rate_warns_about_reading_the_dates():
    # 3 of 10 unreadable: enough to warn, too few to reject the column
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["c%d" % i for i in range(10)],
            ACTIVITY_COLUMN: ["a"] * 10,
            TIMESTAMP_COLUMN: ["?"] * 3 + ["2024-01-01"] * 7,
        }
    )
    result = preprocess(df)
    assert result.report_after.n_events == 7
    joined = " ".join(result.warnings)
    assert "did not read as a date" in joined
    assert "section “Timestamps”" in joined


def test_a_high_drop_rate_from_empty_timestamps_names_the_empty_cells():
    # 3 of 10 timestamps empty: nothing unreadable, nothing out of range, and
    # no clock change can empty a value, so the warning names the empty cells.
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["c%d" % i for i in range(10)],
            ACTIVITY_COLUMN: ["a"] * 10,
            TIMESTAMP_COLUMN: [None] * 3 + ["2024-01-01 10:00"] * 7,
        }
    )
    result = preprocess(df, PreprocessingConfig(assume_tz="Europe/Berlin"))
    assert result.report_after.n_events == 7
    joined = " ".join(result.warnings)
    assert "timestamp is empty in the file" in joined
    assert "clock change" not in joined and "time zone" not in joined


def test_a_high_drop_rate_from_a_missing_case_id_says_so():
    rows = [[None, "a", "2024-01-01"] for _ in range(9)] + [["c1", "a", "2024-01-02"]]
    df = pd.DataFrame(rows, columns=[CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN])
    result = preprocess(df)
    assert any(f"lack '{CASE_COLUMN}'" in w for w in result.warnings)


def test_a_few_dropped_events_stay_below_the_warning_threshold():
    rows = [["c%d" % i, "a", "2024-01-01"] for i in range(20)]
    rows.append(["c99", "a", "not-a-date"])
    df = pd.DataFrame(rows, columns=[CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN])
    result = preprocess(df)
    assert not any("because the case ID" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# Opt-in role detection (used by the CLI, which has nobody to ask)
# ---------------------------------------------------------------------------
def test_auto_detect_roles_is_off_by_default():
    df = pd.DataFrame({"case_id": ["1"], "activity": ["A"], "timestamp": ["2024-01-01"]})
    with pytest.raises(SchemaError):
        preprocess(df)


def test_auto_detect_roles_fills_the_missing_roles():
    df = pd.DataFrame(
        {
            "case_id": ["1", "1"],
            "activity": ["A", "B"],
            "timestamp": ["2024-01-01", "2024-01-02"],
        }
    )
    result = preprocess(df, PreprocessingConfig(auto_detect_roles=True))
    assert result.report_after.n_events == 2
    assert any("Detected column roles automatically" in a for a in result.actions_log)


def test_auto_detection_never_steals_an_explicitly_assigned_column():
    """--case resource must not leave 'resource' claimed by the resource role."""
    df = pd.DataFrame(
        {
            "case_id": ["1", "1"],
            "activity": ["A", "B"],
            "timestamp": ["2024-01-01", "2024-01-02"],
            "resource": ["r1", "r2"],
        }
    )
    result = preprocess(
        df,
        PreprocessingConfig(
            mapping=ColumnMapping(case="resource"), auto_detect_roles=True
        ),
    )
    assert set(result.df[CASE_COLUMN]) == {"r1", "r2"}


def test_auto_detection_reads_a_log_whose_date_column_names_an_event():
    """BPI 2016 Werkmap Messages: 'EventDateTime' also matches the activity
    hint "event". The CLI used to take it for the activity and then stop with
    a missing timestamp."""
    df = pd.DataFrame(
        {
            "CustomerID": ["2032131", "2032131"],
            "EventDateTime": ["2015-11-02 01:36:53.0000000", "2015-11-05 21:35:43.0000000"],
            "EventType": ["Werkmap message", "Werkmap message"],
        }
    )
    result = preprocess(df, PreprocessingConfig(auto_detect_roles=True))
    assert result.df[ACTIVITY_COLUMN].tolist() == ["Werkmap message"] * 2
    assert result.df[TIMESTAMP_COLUMN].iloc[0] == pd.Timestamp("2015-11-02 01:36:53", tz="UTC")


def test_a_column_of_bare_times_is_refused_as_the_timestamp():
    """BPI 2016 Questions: pandas reads '14:00:34' as that time today, so every
    event landed on the day the log was read, without a warning. The date
    column is fine, and the times stay as an attribute."""
    df = pd.DataFrame(
        {
            "CustomerID": ["1876596", "1876596"],
            "QuestionTheme_EN": ["WN WW", "Payment"],
            "ContactDate": ["2015-08-24", "2015-08-27"],
            "ContactTimeStart": ["14:00:34.0000000", "11:50:08.0000000"],
        }
    )
    roles = {"case": "CustomerID", "activity": "QuestionTheme_EN"}
    times = PreprocessingConfig(mapping=ColumnMapping(**roles, timestamp="ContactTimeStart"))
    with pytest.raises(SchemaError, match="'ContactTimeStart' chosen as the timestamp holds times of day without a date"):
        preprocess(df, times)
    dates = PreprocessingConfig(mapping=ColumnMapping(**roles, timestamp="ContactDate"))
    result = preprocess(df, dates)
    assert result.df["ContactTimeStart"].tolist() == ["14:00:34.0000000", "11:50:08.0000000"]


def test_explicit_roles_are_never_overwritten_by_detection():
    df = pd.DataFrame(
        {
            "case_id": ["1", "1"],
            "other_id": ["x", "y"],
            "activity": ["A", "B"],
            "timestamp": ["2024-01-01", "2024-01-02"],
        }
    )
    result = preprocess(
        df,
        PreprocessingConfig(
            mapping=ColumnMapping(case="other_id"), auto_detect_roles=True
        ),
    )
    assert set(result.df[CASE_COLUMN]) == {"x", "y"}


def test_the_whole_pipeline_survives_unhashable_cells():
    """Nested XES attributes crash *every* row-hashing step, not just profile().

    The first fix only covered ``profile()``; ``drop_duplicate_events`` is a
    second call site and still crashed on the real CoSeLoG logs. Exercising the
    full pipeline, rather than one function, is what catches that.
    """
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["c1", "c1", "c2"],
            ACTIVITY_COLUMN: ["a", "b", "a"],
            TIMESTAMP_COLUMN: ["2024-01-01", "2024-01-02", "2024-01-03"],
            "question": [
                {"value": "x", "children": {}},
                {"value": "y", "children": {}},
                ["a", "b"],
            ],
        }
    )
    result = preprocess(df)
    assert result.report_after.n_events == 3
    assert result.report_after.n_cases == 2


def test_duplicate_detection_still_works_with_unhashable_cells():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["c1", "c1"],
            ACTIVITY_COLUMN: ["a", "a"],
            TIMESTAMP_COLUMN: ["2024-01-01", "2024-01-01"],
            "nested": [{"v": 1}, {"v": 1}],
        }
    )
    result = preprocess(df, PreprocessingConfig(drop_duplicate_events=True))
    assert result.report_after.n_events == 1  # the identical row is removed
    assert preprocess(df).warnings  # and without a decision it is named


def test_undecidable_dates_are_read_day_first_with_a_warning():
    """The one reading error that leaves no other trace.

    ``05.01.2024`` parses perfectly well as 5 January and as 1 May, and no value
    of this column tells which is meant. The tool reads the day first (as in six
    of the seven such logs in data/) and says what the other reading would be.
    """
    result = preprocess(
        _minimal_log(**{TIMESTAMP_COLUMN: ["05.01.2024", "06.02.2024"]})
    )
    assert result.df[TIMESTAMP_COLUMN].iloc[0].month == 1  # 5 January
    warning = next(w for w in result.warnings if "cannot be told apart" in w)
    assert "'05.01.2024' can be 5 January 2024 or 1 May 2024" in warning
    assert "--monthfirst" in warning


def test_an_explicit_order_silences_the_ambiguity_warning():
    """Whoever set the order has answered the question the warning asks."""
    for dayfirst, month in ((True, 1), (False, 5)):
        result = preprocess(
            _minimal_log(**{TIMESTAMP_COLUMN: ["05.01.2024", "06.02.2024"]}),
            PreprocessingConfig(dayfirst=dayfirst),
        )
        assert result.df[TIMESTAMP_COLUMN].iloc[0].month == month
        assert result.warnings == []


def test_dayfirst_cannot_damage_a_year_first_column():
    """The direction that is decidable, so it is fixed rather than warned about.

    pandas applies ``dayfirst`` to ISO dates too, which turned 11 January into
    1 November and dropped anything past the 12th -- the setting that rescues a
    German log used to corrupt the companion CSV this tool writes itself. ISO
    fixes the field order, so there is nothing for the flag to decide and the
    parser now ignores it there.
    """
    values = ["2024-01-05", "2024-02-06", "2024-02-26"]
    rows = {
        CASE_COLUMN: ["c1", "c1", "c1"],
        ACTIVITY_COLUMN: ["a", "b", "c"],
        TIMESTAMP_COLUMN: values,
    }
    on = preprocess(_minimal_log(**rows), PreprocessingConfig(dayfirst=True))
    off = preprocess(_minimal_log(**rows))
    assert on.df[TIMESTAMP_COLUMN].iloc[0].month == 1  # 5 January, as written
    assert len(on.df) == len(values)  # the 26th survives
    assert on.df[TIMESTAMP_COLUMN].equals(off.df[TIMESTAMP_COLUMN])
    assert not any("Jahr" in w for w in on.warnings)  # nothing was misread


def test_a_column_mixing_both_shapes_still_warns():
    """Here no single setting is right, so the user has to know."""
    result = preprocess(
        _minimal_log(
            **{
                CASE_COLUMN: ["c1", "c1", "c1"],
                ACTIVITY_COLUMN: ["a", "b", "c"],
                TIMESTAMP_COLUMN: ["2024-01-05", "06.02.2024", "07.03.2024"],
            }
        ),
        PreprocessingConfig(dayfirst=True),
    )
    assert any("start with the year and others do not" in w for w in result.warnings)


def test_year_first_dates_are_silent_without_dayfirst():
    """The common case: ISO data, default settings, nothing to report."""
    result = preprocess(
        _minimal_log(**{TIMESTAMP_COLUMN: ["2024-01-05", "2024-02-06"]})
    )
    assert result.df[TIMESTAMP_COLUMN].iloc[0].month == 1
    assert not any("with the year" in w or "month first" in w for w in result.warnings)


def test_an_explicit_timestamp_format_beats_the_ambiguity_warning():
    """An explicit format is unambiguous, so the warning would be noise."""
    result = preprocess(
        _minimal_log(**{TIMESTAMP_COLUMN: ["05.01.2024", "06.02.2024"]}),
        PreprocessingConfig(timestamp_format="%d.%m.%Y"),
    )
    assert result.df[TIMESTAMP_COLUMN].iloc[0].month == 1
    assert result.warnings == []


def test_a_column_pandas_reads_day_first_by_itself_is_not_flagged():
    """``25.01.`` cannot be a month, so pandas reads the whole column day first.

    The dates are then right and a warning would be crying wolf. It depends on
    the first value: a leading ambiguous value makes pandas guess month-first
    and drop the 25th, which the previous test covers.
    """
    result = preprocess(
        _minimal_log(**{TIMESTAMP_COLUMN: ["25.01.2024", "05.01.2024"]})
    )
    assert result.df[TIMESTAMP_COLUMN].iloc[1].month == 1  # 5 January, correct
    assert result.warnings == []


def test_one_day_above_twelve_decides_the_whole_column():
    """BPI 2014 starts with ``07-01-2013``, and pandas fixed month first on it.

    7 January became 1 July and every day above 12 was unreadable: 282 913 of
    466 737 events lost. A later ``25-09-2013`` proves the order, silently.
    """
    values = ["07-01-2013 08:17:17", "08-01-2013 09:00:00", "25-09-2013 08:27:40"]
    result = preprocess(
        _minimal_log(
            **{CASE_COLUMN: ["c1"] * 3, ACTIVITY_COLUMN: ["a", "b", "c"], TIMESTAMP_COLUMN: values}
        )
    )
    assert len(result.df) == 3
    assert result.df[TIMESTAMP_COLUMN].iloc[0] == pd.Timestamp("2013-01-07 08:17:17", tz="UTC")
    assert result.warnings == []
    assert any(
        "Read the dates day first, recognised by '25-09-2013 08:27:40' (25 September 2013)" in a
        for a in result.actions_log
    )


def test_one_month_above_twelve_decides_month_first():
    """Amazon Sale Report: US dates, with two- and four-digit years mixed."""
    result = preprocess(_minimal_log(**{TIMESTAMP_COLUMN: ["04-12-2022", "04-30-22"]}))
    assert result.df[TIMESTAMP_COLUMN].tolist() == [
        pd.Timestamp("2022-04-12", tz="UTC"),
        pd.Timestamp("2022-04-30", tz="UTC"),
    ]
    assert result.warnings == []
    assert any("Read the dates month first" in a for a in result.actions_log)


def test_an_explicit_order_the_values_contradict_is_kept_but_named():
    result = preprocess(
        _minimal_log(**{TIMESTAMP_COLUMN: ["05.01.2024", "25.01.2024"]}),
        PreprocessingConfig(dayfirst=False),
    )
    assert any("'25.01.2024' only reads day first" in w for w in result.warnings)


def test_a_column_mixing_both_orders_warns():
    """No single setting reads both, so the user has to know."""
    result = preprocess(_minimal_log(**{TIMESTAMP_COLUMN: ["25.03.2010", "03/26/2010"]}))
    assert any("mix two ways of writing dates" in w for w in result.warnings)


def test_iso_timestamps_of_varying_precision_all_survive():
    """BPI 2016 Clicks: pandas fixed the fraction on the first value and lost
    every timestamp written without one (49 443 events in the two full logs)."""
    values = ["2016-01-15 07:51:40.967000000", "2015-09-15 10:11:36", "2015-09-16"]
    result = preprocess(
        _minimal_log(
            **{CASE_COLUMN: ["c1"] * 3, ACTIVITY_COLUMN: ["a", "b", "c"], TIMESTAMP_COLUMN: values}
        )
    )
    assert len(result.df) == 3
    assert pd.Timestamp("2015-09-15 10:11:36", tz="UTC") in set(result.df[TIMESTAMP_COLUMN])


# ---------------------------------------------------------------------------
# Choosing another column for a role the log already has a column for
# ---------------------------------------------------------------------------
def _bpi_like() -> pd.DataFrame:
    """The BPI 2012 shape: a standard timestamp plus two case attributes."""
    return pd.DataFrame(
        {
            CASE_COLUMN: ["1", "1", "2"],
            ACTIVITY_COLUMN: ["a", "b", "a"],
            TIMESTAMP_COLUMN: pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-03"], utc=True
            ),
            "case:REG_DATE": pd.to_datetime(
                ["2023-01-01", "2023-01-01", "2023-02-01"], utc=True
            ),
            "case:AMOUNT_REQ": ["5000", "5000", "20000"],
        }
    )


def test_another_timestamp_column_keeps_the_old_one_as_an_attribute():
    """Used to crash with pandas' 'cannot assemble with duplicate keys'."""
    config = PreprocessingConfig(mapping=ColumnMapping(timestamp="case:REG_DATE"))
    result = preprocess(_bpi_like(), config)
    assert result.renamed_columns == {
        "case:REG_DATE": TIMESTAMP_COLUMN,
        TIMESTAMP_COLUMN: f"{TIMESTAMP_COLUMN} (original)",
    }
    assert result.df[TIMESTAMP_COLUMN].dt.year.tolist() == [2023, 2023, 2023]
    assert f"{TIMESTAMP_COLUMN} (original)" in result.df.columns
    log = " ".join(result.actions_log)
    assert "'case:REG_DATE' is used as the timestamp" in log
    assert "stays as the attribute 'time:timestamp (original)'" in log
    # The graph knows the role by its edges, the standard name lives in the table.
    assert "standard name 'time:timestamp' in the preprocessed log" in log
    assert "in the graph" not in log


def test_the_same_works_from_a_csv_file(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text(
        "case:concept:name,concept:name,time:timestamp,Zeitpunkt\n"
        "1,a,2024-01-01,2024-03-01 10:00\n"
        "1,b,2024-01-02,2024-03-01 11:00\n",
        encoding="utf-8",
    )
    config = PreprocessingConfig(mapping=ColumnMapping(timestamp="Zeitpunkt"))
    result = preprocess(path, config)
    assert result.renamed_columns["Zeitpunkt"] == TIMESTAMP_COLUMN
    assert result.df[TIMESTAMP_COLUMN].dt.month.tolist() == [3, 3]
    assert result.df[f"{TIMESTAMP_COLUMN} (original)"].tolist() == [
        "2024-01-01",
        "2024-01-02",
    ]


def test_a_log_with_standard_names_renames_nothing(standard_log_df):
    assert preprocess(standard_log_df).renamed_columns == {}


def test_a_column_without_dates_is_rejected_by_its_own_name():
    config = PreprocessingConfig(mapping=ColumnMapping(timestamp="case:AMOUNT_REQ"))
    with pytest.raises(SchemaError) as info:
        preprocess(_bpi_like(), config)
    message = str(info.value)
    assert "'case:AMOUNT_REQ'" in message
    assert "only 0 of 3 values" in message
    assert "'5000', '20000'" in message


def test_a_german_column_read_day_first_is_not_rejected():
    """Judged after parsing with the user's settings, not on a plain parse."""
    df = _minimal_log(**{TIMESTAMP_COLUMN: ["13.01.2024", "14.01.2024"]})
    result = preprocess(df, PreprocessingConfig(dayfirst=True))
    assert result.report_after.n_events == 2


def test_the_time_span_before_is_read_like_the_column():
    """The demo CSV showed 5 January to 6 October before and 3 January to
    10 June after: the profile before read the raw text month first."""
    values = ["05-01-2024 08:00:00", "10-06-2024 09:00:00", "25-03-2024 10:00:00"]
    result = preprocess(
        _minimal_log(
            **{CASE_COLUMN: ["c1"] * 3, ACTIVITY_COLUMN: ["a", "b", "c"], TIMESTAMP_COLUMN: values}
        )
    )
    for report in (result.report_before, result.report_after):
        assert report.timespan_start == pd.Timestamp("2024-01-05 08:00:00", tz="UTC")
        assert report.timespan_end == pd.Timestamp("2024-06-10 09:00:00", tz="UTC")


def test_the_figures_before_count_what_the_tool_reads(recwarn):
    """The report before preprocessing showed '4 unreadable timestamps → 0' for
    a day-first log the tool reads completely: pandas fixed the format month
    first on '07-01-2013' and could not read '25-01-2013'. The ties behind
    those values were lost with them, and pandas warned on stderr."""
    values = [
        "07-01-2013 08:00", "25-01-2013 09:00", "25-01-2013 09:00",
        "13-02-2013 10:00", "14-02-2013 11:00",
    ]
    result = preprocess(_minimal_log(**{
        CASE_COLUMN: ["c1", "c1", "c1", "c2", "c2"],
        ACTIVITY_COLUMN: ["a", "b", "c", "a", "b"],
        TIMESTAMP_COLUMN: values,
    }))
    before, after = result.report_before, result.report_after
    assert before.unparsable_timestamps == after.unparsable_timestamps == 0
    assert before.timestamp_ties == after.timestamp_ties == 2
    assert before.n_variants == after.n_variants == 2
    assert before.timestamp_precision == after.timestamp_precision == "minute"
    assert before.naive_timestamps == 5
    assert result.warnings == []
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_a_value_the_tool_cannot_read_still_counts_before():
    result = preprocess(_minimal_log(**{
        CASE_COLUMN: ["c1"] * 3,
        ACTIVITY_COLUMN: ["a", "b", "c"],
        TIMESTAMP_COLUMN: ["2024-01-01", "not a date", "2024-01-03"],
    }))
    assert result.report_before.unparsable_timestamps == 1
    assert result.report_after.unparsable_timestamps == 0
    assert result.report_after.n_events == 2


def test_unix_seconds_before_have_their_precision_and_no_missing_zone():
    """Read as nanoseconds, raw numbers had no precision to show, and Unix time,
    counted from midnight UTC, was listed as timestamps without a time zone."""
    result = preprocess(_minimal_log(**{TIMESTAMP_COLUMN: [1700000000, 1700000061]}))
    before = result.report_before
    assert before.naive_timestamps == 0
    assert before.timestamp_precision == result.report_after.timestamp_precision == "second"


def test_columns_keep_their_names_from_the_file_in_figures_and_actions():
    """'Removed 3 events (concept:name: 3)' for a column the user knows as Activity."""
    frame = pd.DataFrame({
        "Case": ["c1", "c1", "c1"],
        "Activity": ["a", None, "c"],
        "When": ["2024-01-01 08:00", "2024-01-01 09:00", "2024-01-01 10:00"],
    })
    result = preprocess(frame, PreprocessingConfig(
        mapping=ColumnMapping(case="Case", activity="Activity", timestamp="When")
    ))
    assert result.names_in_file[ACTIVITY_COLUMN] == "Activity"
    assert any("(Activity: 1)" in a for a in result.actions_log)
    missing = dict(result.report_before.rows(result.names_in_file))["Missing values"]
    assert missing == {"Activity": 1}


def test_the_result_names_each_step_that_removed_events_or_merged_activities():
    """A page explains the drop in the figures from these, not from the log text."""
    df = pd.DataFrame(
        {
            "case": ["1", "1", "1", "2", "2"],
            "act": ["A", "B  C", None, "B C", "A"],
            "ts": ["2024-01-01 10:00", "2024-01-01 11:00", "2024-01-01 12:00",
                   "2024-01-02 10:00", "2024-01-02 11:00"],
            LIFECYCLE_COLUMN: ["complete", "complete", "complete", "complete", "start"],
        }
    )
    result = preprocess(
        df,
        PreprocessingConfig(
            mapping=ColumnMapping(case="case", activity="act", timestamp="ts"),
            lifecycle_keep=("complete",),
        ),
    )
    assert [(r.step, r.events) for r in result.removals] == [("missing", 1), ("lifecycle", 1)]
    assert result.removals[0].causes == ((ACTIVITY_COLUMN, 1),)
    assert [v.canonical for v in result.merged_activities] == ["B C"]
    assert preprocess(df, PreprocessingConfig(
        mapping=ColumnMapping(case="case", activity="act", timestamp="ts")
    )).removals[0].step == "missing"
