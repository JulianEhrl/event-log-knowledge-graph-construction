"""Tests for cleaning: missing values, duplicates, variant filtering and sorting."""

from __future__ import annotations

import pandas as pd
import pytest

from elkg.preprocessing import (
    ACTIVITY_COLUMN,
    CASE_COLUMN,
    LIFECYCLE_COLUMN,
    RESOURCE_COLUMN,
    TIMESTAMP_COLUMN,
    blank_details,
    drop_duplicate_events,
    drop_empty_rows,
    drop_missing_mandatory,
    duplicate_events,
    filter_activities,
    filter_infrequent_variants,
    filter_lifecycle,
    case_variants,
    merge_label_variants,
    missing_mandatory_details,
    placeholder_details,
    prefix_groups,
    replace_blank_values,
    replace_missing_placeholders,
    sort_events,
    whitespace_variants,
)
from elkg.preprocessing.cleaning import visible_blanks


def test_drop_missing_mandatory_removes_na_case_and_nat():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1", None, "2", "3"],
            ACTIVITY_COLUMN: ["A", "B", "C", "D"],
            TIMESTAMP_COLUMN: pd.to_datetime(
                ["2012-01-01", "2012-01-02", None, "2012-01-03"]
            ),
        }
    )
    out, n = drop_missing_mandatory(df)
    assert n == 2  # one row missing the case id, another with a NaT timestamp
    assert out[CASE_COLUMN].tolist() == ["1", "3"]


def test_drop_duplicate_events_full_row():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1", "1", "2"],
            ACTIVITY_COLUMN: ["A", "A", "B"],
            TIMESTAMP_COLUMN: pd.to_datetime(["2012-01-01", "2012-01-01", "2012-01-02"]),
        }
    )
    out, n = drop_duplicate_events(df)
    assert n == 1
    assert len(out) == 2


def test_sort_events_orders_by_case_then_time():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["2", "1", "1"],
            ACTIVITY_COLUMN: ["A", "B", "A"],
            TIMESTAMP_COLUMN: pd.to_datetime(
                ["2012-01-02 09:00", "2012-01-01 11:00", "2012-01-01 10:00"]
            ),
        }
    )
    out = sort_events(df)
    assert out[CASE_COLUMN].tolist() == ["1", "1", "2"]
    assert out[ACTIVITY_COLUMN].tolist() == ["A", "B", "A"]


def _variant_frame() -> pd.DataFrame:
    # variant (A,B) occurs in cases 1,2,3; variant (A,C) only in case 4.
    rows = []
    for case, acts in {"1": "AB", "2": "AB", "3": "AB", "4": "AC"}.items():
        for i, act in enumerate(acts):
            rows.append([case, act, pd.Timestamp("2012-01-01") + pd.Timedelta(hours=i)])
    return pd.DataFrame(rows, columns=[CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN])


def test_filter_infrequent_variants_min_cases():
    out, removed = filter_infrequent_variants(_variant_frame(), min_cases=2)
    assert removed == 1  # the single (A,C) case is dropped
    assert set(out[CASE_COLUMN]) == {"1", "2", "3"}


def test_filter_infrequent_variants_top_k():
    out, removed = filter_infrequent_variants(_variant_frame(), top_k=1)
    assert removed == 1
    assert set(out[CASE_COLUMN]) == {"1", "2", "3"}


def test_filter_infrequent_variants_noop_without_args():
    frame = _variant_frame()
    out, removed = filter_infrequent_variants(frame)
    assert removed == 0
    assert len(out) == len(frame)


# --- placeholder ("disguised") missing values --------------------------------
def test_placeholders_are_replaced_in_the_resource_only():
    """On data/, case and activity hits were real values: the Sepsis case 'NA'."""
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1", "NA", "NONE", "unknown"],
            ACTIVITY_COLUMN: ["A", "N/A", "unknown", "C"],
            RESOURCE_COLUMN: ["r1", "NONE", "?", "-"],
        }
    )
    out, n = replace_missing_placeholders(df)
    assert n == 3
    assert out[CASE_COLUMN].tolist() == ["1", "NA", "NONE", "unknown"]
    assert out[ACTIVITY_COLUMN].tolist() == ["A", "N/A", "unknown", "C"]
    assert out[RESOURCE_COLUMN].isna().tolist() == [False, True, True, True]


def test_blank_values_are_missing_in_every_role_column():
    """An XES value="" names nothing, the resource of every LOGGEN event."""
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1", "  ", "2"],
            ACTIVITY_COLUMN: ["A", "B", ""],
            RESOURCE_COLUMN: ["", "r2", "r3"],
            "comment": ["", " ", "x"],
        }
    )
    assert blank_details(df) == {CASE_COLUMN: 1, ACTIVITY_COLUMN: 1, RESOURCE_COLUMN: 1}
    out, n = replace_blank_values(df)
    assert n == 3
    assert out[[CASE_COLUMN, ACTIVITY_COLUMN, RESOURCE_COLUMN]].isna().sum().tolist() == [1, 1, 1]
    assert out["comment"].tolist() == ["", " ", "x"]  # attributes stay as they are


def test_empty_rows_are_dropped_and_counted():
    """BPI 2014's Detail_Incident.csv ends in 203 lines of bare separators."""
    df = pd.DataFrame({CASE_COLUMN: ["1", None, None], ACTIVITY_COLUMN: ["A", "B", None]})
    out, n = drop_empty_rows(df)
    assert n == 1
    assert out[ACTIVITY_COLUMN].tolist() == ["A", "B"]
    assert drop_empty_rows(out)[1] == 0


def test_duplicate_events_are_described_not_removed():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["c1", "c1", "c1", "c1", "c2"],
            ACTIVITY_COLUMN: ["Check", "Check", "Check", "Visit", "Check"],
            TIMESTAMP_COLUMN: pd.to_datetime(
                ["2024-01-01 10:16", "2024-01-01 10:16", "2024-01-01 10:16",
                 "2024-01-01 10:40", "2024-01-01 10:16"], utc=True
            ),
            "nurse": [None, None, None, "Joe", None],
        }
    )
    found = duplicate_events(df)
    assert (found.n, found.activities, found.example, found.precision) == (
        2, (("Check", 2),), ("c1", "Check", 3), "minute"
    )
    assert duplicate_events(df.drop_duplicates()).n == 0


def test_duplicate_events_with_a_missing_integer_are_described():
    """The loader reads whole numbers with gaps as Int64; a missing one in the
    first repeat once raised 'boolean value of NA is ambiguous' (BPI 2011)."""
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["c1", "c1", "c1", "c1"],
            ACTIVITY_COLUMN: ["Lab", "Lab", "Lab", "Lab"],
            TIMESTAMP_COLUMN: pd.to_datetime(["2024-01-01"] * 4, utc=True),
            "count": pd.array([None, None, None, 2], dtype="Int64"),
        }
    )
    found = duplicate_events(df)
    assert (found.n, found.example) == (2, ("c1", "Lab", 3))


def test_replace_missing_placeholders_leaves_attributes_untouched():
    # '-' may be legitimate data in an attribute column, so only role columns are cleaned.
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1"],
            ACTIVITY_COLUMN: ["A"],
            "amount": ["-"],
        }
    )
    out, n = replace_missing_placeholders(df)
    assert n == 0
    assert out["amount"].tolist() == ["-"]


# --- spelling variants of one activity -----------------------------------------
def _activity_frame(labels: list) -> pd.DataFrame:
    return pd.DataFrame({CASE_COLUMN: ["1"] * len(labels), ACTIVITY_COLUMN: labels})


def test_whitespace_variants_find_the_drift_log_spellings():
    """LOGGEN drift logs: two model versions, one writes double blanks."""
    labels = pd.Series(["Loan  application received"] * 3 + ["Loan application received"] * 2 + ["Approve"])
    [variant] = whitespace_variants(labels)
    assert variant.canonical == "Loan application received"
    assert variant.spellings == (("Loan  application received", 3), ("Loan application received", 2))


def test_blanks_without_a_twin_are_no_variant():
    """The hospital log's fixed-width codes keep their spelling."""
    assert whitespace_variants(pd.Series(["190205 klasse 3b        a205", "ordertarief"])) == []


def test_case_variants_take_the_most_frequent_spelling():
    labels = pd.Series(["WerkgeversServicepunt"] * 5 + ["werkgeversservicepunt"] * 2 + ["home"])
    [variant] = case_variants(labels)
    assert variant.canonical == "WerkgeversServicepunt"
    assert variant.spellings == (("WerkgeversServicepunt", 5), ("werkgeversservicepunt", 2))


def test_case_variants_ignore_blanks_so_nothing_is_asked_twice():
    [variant] = case_variants(pd.Series(["Send  Invoice", "send invoice", "send invoice"]))
    assert variant.spellings == (("send invoice", 2), ("Send Invoice", 1))


def test_merge_label_variants_changes_only_the_variants():
    df = _activity_frame(["Send  Invoice", "Send Invoice", "Pay  now", None])
    out, n = merge_label_variants(df, whitespace_variants(df[ACTIVITY_COLUMN]))
    assert n == 1
    assert out[ACTIVITY_COLUMN].tolist()[:3] == ["Send Invoice", "Send Invoice", "Pay  now"]
    assert pd.isna(out[ACTIVITY_COLUMN].iloc[3])


def test_merge_label_variants_matches_case_groups_with_their_blanks():
    """case_variants lists collapsed spellings; a label with a double blank
    and no blank twin still has to find its group."""
    df = _activity_frame(["send  invoice", "Send Invoice", "Send Invoice"])
    out, n = merge_label_variants(df, case_variants(df[ACTIVITY_COLUMN]))
    assert n == 1
    assert set(out[ACTIVITY_COLUMN]) == {"Send Invoice"}


def test_visible_blanks_marks_runs_only():
    assert visible_blanks("Loan  application received") == "Loan␣␣application received"


# --- lifecycle filtering -------------------------------------------------------
def _lifecycle_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            CASE_COLUMN: ["1", "1", "1", "2"],
            ACTIVITY_COLUMN: ["A", "A", "B", "A"],
            LIFECYCLE_COLUMN: ["START", "COMPLETE", "complete", None],
        }
    )


def test_filter_lifecycle_keeps_complete_case_insensitively():
    out, removed = filter_lifecycle(_lifecycle_frame(), keep=("complete",))
    assert removed == 1  # only the START event goes
    # Rows without a lifecycle value are kept (missing metadata is not punished).
    assert len(out) == 3


def test_filter_lifecycle_noop_without_column():
    df = pd.DataFrame({CASE_COLUMN: ["1"], ACTIVITY_COLUMN: ["A"]})
    out, removed = filter_lifecycle(df, keep=("complete",))
    assert removed == 0
    assert len(out) == 1


# --- sub-log selection by activity prefix --------------------------------------
def _multi_process_frame() -> pd.DataFrame:
    """Three processes in one file, the way BPI 2012 ships them."""
    return pd.DataFrame(
        {
            CASE_COLUMN: ["1", "1", "1", "2", "2"],
            ACTIVITY_COLUMN: ["A_SUBMITTED", "W_Review", "A_ACCEPTED", "O_SENT", "W_Call"],
        }
    )


def test_filter_activities_keeps_only_matching_prefix():
    out, removed = filter_activities(_multi_process_frame(), ("A_",))
    assert removed == 3
    assert out[ACTIVITY_COLUMN].tolist() == ["A_SUBMITTED", "A_ACCEPTED"]


def test_filter_activities_accepts_several_prefixes():
    out, removed = filter_activities(_multi_process_frame(), ("A_", "O_"))
    assert removed == 2  # both W_ events
    assert set(out[ACTIVITY_COLUMN]) == {"A_SUBMITTED", "A_ACCEPTED", "O_SENT"}


def test_filter_activities_drops_cases_left_without_events():
    out, _ = filter_activities(_multi_process_frame(), ("O_",))
    assert out[CASE_COLUMN].tolist() == ["2"]  # case 1 has no O_ event at all


def test_filter_activities_is_case_sensitive():
    _, removed = filter_activities(_multi_process_frame(), ("a_",))
    assert removed == 5  # activity labels are free text, not a controlled vocabulary


def test_filter_activities_removes_rows_with_missing_label():
    df = pd.DataFrame(
        {CASE_COLUMN: ["1", "2"], ACTIVITY_COLUMN: ["A_SUBMITTED", None]}
    )
    out, removed = filter_activities(df, ("A_",))
    assert removed == 1
    assert len(out) == 1


def test_filter_activities_noop_without_prefixes():
    df = _multi_process_frame()
    out, removed = filter_activities(df, ())
    assert removed == 0
    assert len(out) == len(df)


# ---------------------------------------------------------------------------
# Placeholder transparency: *which* value in *which* column was dropped
# ---------------------------------------------------------------------------
def test_placeholder_details_names_column_and_value():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["c1", "c2", "c3"],
            ACTIVITY_COLUMN: ["Start", "Unknown", "Unknown"],
            RESOURCE_COLUMN: ["Meier", "NA", "-"],
        }
    )
    assert placeholder_details(df) == {RESOURCE_COLUMN: {"NA": 1, "-": 1}}


def test_placeholder_details_reports_the_original_spelling():
    df = pd.DataFrame({RESOURCE_COLUMN: ["N/A", "n/a"]})
    assert placeholder_details(df)[RESOURCE_COLUMN] == {"N/A": 1, "n/a": 1}


def test_placeholder_details_agrees_with_the_replacement_count():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["c1", "-", "c3"],
            ACTIVITY_COLUMN: ["A", "unknown", "B"],
            RESOURCE_COLUMN: ["NONE", None, "unknown"],
        }
    )
    details = placeholder_details(df)
    total = sum(n for values in details.values() for n in values.values())
    _, replaced = replace_missing_placeholders(df)
    assert total == replaced == 2


def test_placeholder_details_is_empty_without_placeholders():
    df = pd.DataFrame({ACTIVITY_COLUMN: ["A", "B"]})
    assert placeholder_details(df) == {}
    assert placeholder_details(df, placeholders=()) == {}


# ---------------------------------------------------------------------------
# Drop causes and dtype-preserving fill
# ---------------------------------------------------------------------------
def test_missing_mandatory_details_names_the_column():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1", None, "3"],
            ACTIVITY_COLUMN: ["A", "B", "C"],
            TIMESTAMP_COLUMN: [pd.NaT, pd.NaT, pd.Timestamp("2024-01-01", tz="UTC")],
        }
    )
    details = missing_mandatory_details(df)
    assert details == {CASE_COLUMN: 1, TIMESTAMP_COLUMN: 2}
    assert ACTIVITY_COLUMN not in details  # only non-zero causes are reported


def test_missing_mandatory_details_is_empty_for_a_complete_log(standard_log_df):
    assert missing_mandatory_details(standard_log_df) == {}


def test_both_variant_conditions_apply_together():
    """Setting both used to ignore min_cases without a word."""
    frame = _variant_frame()
    out, removed = filter_infrequent_variants(frame, min_cases=4, top_k=1)
    assert removed == 4  # (A,B) is the top variant but has only 3 cases
    assert out.empty


# ---------------------------------------------------------------------------
# prefix_groups: the subprocess structure of an activity column
# ---------------------------------------------------------------------------
def _labels(counts: dict[str, int]) -> pd.Series:
    return pd.Series([label for label, n in counts.items() for _ in range(n)])


def test_prefix_groups_finds_the_subprocesses_of_bpi_2012():
    groups = prefix_groups(
        _labels({"A_SUBMITTED": 5, "A_ACCEPTED": 3, "O_CREATED": 2, "O_SENT": 2, "W_Fix": 4, "W_Call": 1})
    )
    assert [(g.prefix, g.activities, g.events) for g in groups] == [
        ("A_", 2, 8), ("O_", 2, 4), ("W_", 2, 5)
    ]


@pytest.mark.parametrize(
    "counts",
    [
        {"NEW": 50, "FIN": 40, "ZDBC_BEHAN": 1},  # Hospital Billing: one stray underscore
        {"mijn_cv": 30, "mijn_werkmap": 20, "vacatures_zoeken": 5, "home": 50},  # Clicks: half the events
        {"O_Create Offer": 5, "O_Created": 5, "O_Sent": 5},  # Offer log: one prefix, nothing to split
        {"Create Fine": 10, "Send Fine": 10},  # no underscores at all
    ],
)
def test_prefix_groups_ignores_what_is_no_subprocess_structure(counts):
    assert prefix_groups(_labels(counts)) == []


def test_filter_activities_keeps_the_chosen_prefixes_only():
    frame = pd.DataFrame(
        {CASE_COLUMN: ["1", "1", "2"], ACTIVITY_COLUMN: ["A_x", "AB_y", "W_z"], TIMESTAMP_COLUMN: [1, 2, 3]}
    )
    out, removed = filter_activities(frame, ("A_",))
    assert out[ACTIVITY_COLUMN].tolist() == ["A_x"]  # the underscore keeps AB_ out
    assert removed == 2
