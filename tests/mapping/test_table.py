"""Tests for the table RMLMapper reads: names, renderings and the derived columns."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from elkg.mapping.model import MappingError
from elkg.mapping.table import (
    NEXT_CASE_COLUMN,
    NEXT_SEQ_COLUMN,
    SEQ_COLUMN,
    build_table,
    date_notes,
    date_text,
    lex_column,
    lexical_values,
    literal_datatype,
    next_column,
    safe_name,
    text_values,
)
from elkg.preprocessing import (
    ACTIVITY_COLUMN,
    CASE_COLUMN,
    RESOURCE_COLUMN,
    TIMESTAMP_COLUMN,
)


def _log(cases, activities, times, resources=None) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            CASE_COLUMN: cases,
            ACTIVITY_COLUMN: activities,
            TIMESTAMP_COLUMN: pd.to_datetime(times, utc=True),
        }
    )
    if resources is not None:
        df[RESOURCE_COLUMN] = resources
    return df


def _column(df: pd.DataFrame, name: str) -> list:
    return build_table(df, [name])[name].tolist()


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("column", "expected"),
    [
        ("case:concept:name", "case_concept_name"),
        ("time:timestamp", "time_timestamp"),
        ("Betrag (EUR)", "Betrag_EUR"),
        ("__seq__", "seq"),
        (":::", "column"),
    ],
)
def test_column_names_are_reduced_to_letters_digits_and_underscores(column, expected):
    assert safe_name(column) == expected


def test_derived_names_build_on_the_simplified_name():
    assert next_column("org:resource") == "__next__org_resource"
    assert lex_column("time:timestamp") == "__lex__time_timestamp"


def test_two_columns_simplifying_to_one_name_are_rejected_by_name():
    df = pd.DataFrame({"a:b": ["x"], "a_b": ["y"]})
    with pytest.raises(MappingError, match="'a:b', 'a_b'"):
        build_table(df, ["a_b"])


def test_an_unknown_column_names_the_available_ones(standard_log_df):
    with pytest.raises(MappingError, match="'amount'.*concept_name"):
        build_table(standard_log_df, ["amount"])


def test_only_the_requested_columns_are_materialised(standard_log_df):
    table = build_table(standard_log_df, ["concept_name", SEQ_COLUMN, "concept_name"])
    assert list(table.columns) == ["concept_name", SEQ_COLUMN]


def test_order_needs_the_standard_columns():
    df = pd.DataFrame({"x": ["a"]})
    with pytest.raises(MappingError, match="standard column"):
        build_table(df, [SEQ_COLUMN])


# ---------------------------------------------------------------------------
# Cell renderings
# ---------------------------------------------------------------------------
def test_text_treats_na_and_empty_strings_as_missing():
    series = pd.Series(["a", "", None, np.nan, " b "], dtype=object)
    assert text_values(series).tolist() == ["a", None, None, None, " b "]


def test_numpy_scalars_render_like_python_values():
    assert text_values(pd.Series([1, 2], dtype="int64")).tolist() == ["1", "2"]
    assert text_values(pd.Series([1.5, None])).tolist() == ["1.5", None]


def test_integers_with_gaps_render_without_a_decimal_tail():
    """The loader reads whole numbers with gaps as Int64: '5' in IRI and literal."""
    series = pd.Series([5, None, 9007199254740993], dtype="Int64")
    assert literal_datatype(series) == "xsd:integer"
    assert text_values(series).tolist() == ["5", None, "9007199254740993"]
    assert lexical_values(series).tolist() == ["5", None, "9007199254740993"]


def test_timestamps_keep_their_iri_form_in_text_and_iso_form_as_literal():
    series = pd.Series(pd.to_datetime(["2011-10-01 00:38:44.546", None], utc=True))
    assert text_values(series).tolist() == ["2011-10-01 00:38:44.546000+00:00", None]
    assert lexical_values(series).tolist() == ["2011-10-01T00:38:44.546000+00:00", None]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (pd.to_datetime(["2012-01-01 10:00:00"], utc=True), ["2012-01-01T10:00:00+00:00"]),
        # an offset that is not UTC survives into the literal
        (pd.to_datetime(["2012-01-01 10:00:00+02:00"]), ["2012-01-01T10:00:00+02:00"]),
        # rdflib keeps microseconds, so nanoseconds are cut like in a parsed graph
        (pd.to_datetime(["2012-01-01 10:00:00.123456789"], utc=True), ["2012-01-01T10:00:00.123456+00:00"]),
        ([1.5, 1e-05, 1e20], ["1.5", "1e-05", "1e+20"]),
        ([True, False], ["true", "false"]),
        ([7, -3], ["7", "-3"]),
        (["6000", "-5"], ["6000", "-5"]),
        (["12.50", "3.0"], ["12.5", "3.0"]),
        (["Antrag", "007"], ["Antrag", "007"]),
        # dates kept as text: the offset stays, a value without one gets none
        (["2011-10-01 00:38:44.546000+00:00"], ["2011-10-01T00:38:44.546000+00:00"]),
        (["2024-03-04 08:00", "2024-03-04T09:30:15"], ["2024-03-04T08:00:00", "2024-03-04T09:30:15"]),
        (["2024-03-04", None, " "], ["2024-03-04", None, None]),
        # the year last: 30 proves day first, so 5-8 is the 5th of August
        (["30-8-2012 7:00", "5-8-2012 9:00:05.5"], ["2012-08-30T07:00:00", "2012-08-05T09:00:05.500000"]),
        (["25.12.2013", "05.01.2014"], ["2013-12-25", "2014-01-05"]),
        (["04/30/2022 10:00", "04/05/2022 11:00"], ["2022-04-30T10:00:00", "2022-04-05T11:00:00"]),
    ],
)
def test_literal_forms_are_canonical(values, expected):
    assert lexical_values(pd.Series(values)).tolist() == expected


@pytest.mark.parametrize(
    ("values", "datatype"),
    [
        ([True, False], "xsd:boolean"),
        ([1, 2], "xsd:integer"),
        ([1.5, None], "xsd:double"),
        (pd.to_datetime(["2012-01-01"], utc=True), "xsd:dateTime"),
        (["6000", "-5", None], "xsd:integer"),
        (["12.50", "0.5"], "xsd:decimal"),
        (["007", "12"], "xsd:string"),  # a spelled-out zero is an identifier
        (["12", "twelve"], "xsd:string"),  # all or nothing
        (["Antrag"], "xsd:string"),
        # dates kept as text, as every CSV keeps them
        (["2011-10-01 00:38:44.546000+00:00", "2011-10-01T06:08:58Z"], "xsd:dateTime"),
        (["2024-03-04 08:00", None], "xsd:dateTime"),
        (["2024-03-04", "2024-03-05"], "xsd:date"),
        (["30-8-2012 7:00", "5-8-2012 9:00"], "xsd:dateTime"),
        (["25.12.2013", "05.01.2014"], "xsd:date"),
        (["05.01.2024 08:00", "03.02.2024 09:00"], "xsd:string"),  # day or month first? undecidable
        (["25.03.2024", "03/25/2024"], "xsd:string"),  # both orders occur
        (["9.3.10 8:05", "25.3.10 9:00"], "xsd:string"),  # a two-digit year leaves the century open
        (["2024-03-04", "unbekannt"], "xsd:string"),  # all or nothing
        (["2016-02-28", "2016-02-30"], "xsd:string"),  # shaped like a date, but none
        (["2024-03-04", "2024-03-04 08:00"], "xsd:string"),  # with and without a time
        (["2024-03-04", "25.12.2013"], "xsd:string"),  # year first and year last
        (["14:00:34", "15:01:00"], "xsd:string"),  # a time of day is no date
        (["20240304"], "xsd:integer"),  # no separators: a number, not a date
    ],
)
def test_literal_datatypes_follow_the_values(values, datatype):
    assert literal_datatype(pd.Series(values)) == datatype


def test_a_date_kept_as_text_gives_the_literal_of_the_parsed_date():
    """The CSV the tool writes beside a graph holds every date as text. Read
    back, its literals have to be those of the parsed dates (BPI 2012:
    case:REG_DATE was xsd:string from the CSV and xsd:dateTime from the XES)."""
    parsed = pd.Series(
        pd.to_datetime(["2011-09-30 22:38:44.546+00:00", "2011-10-01 00:00:00+02:00", None], format="ISO8601", utc=True)
    )
    as_text = pd.Series(text_values(parsed), dtype=object)
    assert literal_datatype(as_text) == literal_datatype(parsed) == "xsd:dateTime"
    assert lexical_values(as_text).tolist() == lexical_values(parsed).tolist()


def test_a_few_rows_get_the_date_order_of_the_whole_column():
    """Only 30-8 proves that the day comes first; 5-8 alone could be either.
    The preview maps a few rows, so it decides on the whole log."""
    whole = pd.DataFrame({"geplant": ["30-8-2012 7:00", "5-8-2012 9:00"]})
    few = whole.iloc[[1]]
    assert literal_datatype(few["geplant"]) == "xsd:string"
    table = build_table(few, [lex_column("geplant")], types_from=whole)
    assert table[lex_column("geplant")].tolist() == ["2012-08-05T09:00:00"]


def test_dates_as_text_are_named_in_a_note():
    df = pd.DataFrame(
        {
            "Planned Start": ["30-8-2012 7:00", "5-8-2012 9:00"],
            "case:REG_DATE": ["2011-10-01 00:38:44+00:00", "2011-10-02 00:00:00+00:00"],
            "status": ["offen", "zu"],
        }
    )
    names = [lex_column(c) for c in df.columns] + ["status"]
    assert date_notes(df, names) == [
        "Typed the column 'Planned Start' as dates (xsd:dateTime), read day first, "
        "recognised by '30-8-2012 7:00' (30 August 2012)",
        "Typed the column 'case:REG_DATE' as dates (xsd:dateTime, ISO 8601)",
    ]
    assert date_text(df["status"]) is None


# ---------------------------------------------------------------------------
# Order
# ---------------------------------------------------------------------------
def test_positions_follow_time_within_the_case_and_ties_keep_input_order():
    df = _log(
        ["1", "2", "1", "2", "1", "1"],
        ["C", "C", "A", "A", "B", "B2"],
        [
            "2012-01-01 12:00",
            "2012-01-02 10:00",
            "2012-01-01 10:00",
            "2012-01-02 09:00",
            "2012-01-01 11:00",
            "2012-01-01 11:00",  # tie with B: input order decides
        ],
    )
    assert _column(df, SEQ_COLUMN) == ["3", "1", "0", "0", "1", "2"]


def test_duplicate_events_get_distinct_positions():
    """Two identical rows are two events, so they need two IRIs."""
    df = _log(["1", "1"], ["A", "A"], ["2012-01-01 10:00", "2012-01-01 10:00"])
    table = build_table(df, [SEQ_COLUMN, NEXT_SEQ_COLUMN])
    assert table[SEQ_COLUMN].tolist() == ["0", "1"]
    assert table[NEXT_SEQ_COLUMN].tolist() == ["1", None]


def test_the_event_chain_links_consecutive_positions(standard_log_df):
    # case 1 = (A, B, C), case 2 = (A, C)
    assert _column(standard_log_df, NEXT_SEQ_COLUMN) == ["1", "2", None, "1", None]


def test_a_single_event_case_has_no_successor():
    df = _log(["solo"], ["A"], ["2012-01-01 10:00"])
    assert _column(df, NEXT_SEQ_COLUMN) == [None]
    assert _column(df, next_column(ACTIVITY_COLUMN)) == [None]


def test_chains_never_cross_a_case_boundary():
    df = _log(["1", "1", "2"], ["A", "B", "C"], ["2012-01-01", "2012-01-02", "2012-01-03"])
    assert _column(df, next_column(ACTIVITY_COLUMN)) == ["B", None, None]


def test_a_missing_value_is_bridged_by_the_chain():
    df = _log(
        ["1", "1", "1"],
        ["A", "B", "C"],
        ["2012-01-01 10:00", "2012-01-01 11:00", "2012-01-01 12:00"],
        resources=["r1", None, "r2"],
    )
    # The resource before the gap is followed by the one after it.
    assert _column(df, next_column(RESOURCE_COLUMN)) == ["r2", None, None]


def test_rows_without_timestamp_take_part_in_no_chain(standard_log_df):
    df = standard_log_df.copy()
    df.loc[1, TIMESTAMP_COLUMN] = pd.NaT  # event B of case 1
    table = build_table(df, [SEQ_COLUMN, NEXT_SEQ_COLUMN, next_column(ACTIVITY_COLUMN)])
    # NaT sorts last, so B becomes position 2 and is linked from nowhere.
    assert table[SEQ_COLUMN].tolist() == ["0", "2", "1", "0", "1"]
    assert table[NEXT_SEQ_COLUMN].tolist() == ["1", None, None, "1", None]
    assert table[next_column(ACTIVITY_COLUMN)].tolist() == ["C", None, None, "C", None]


def test_the_case_chain_follows_start_time_once_per_case(stress_log_df):
    table = build_table(stress_log_df, [safe_name(CASE_COLUMN), NEXT_CASE_COLUMN])
    table = table.rename(columns={safe_name(CASE_COLUMN): "case"})
    edges = table.dropna(subset=[NEXT_CASE_COLUMN])
    # Cases 9 and 10 start together: the case id breaks the tie ("10" < "9").
    assert set(zip(edges["case"], edges[NEXT_CASE_COLUMN])) == {
        ("1", "2"),
        ("2", "3"),
        ("3", "4"),
        ("4", "10"),
        ("10", "9"),
        ("9", "5"),
    }
    assert edges["case"].is_unique  # one row per case, not one per event


def test_integer_text_keeps_every_digit():
    """Beyond 2**53 a float loses digits; the literal must not (BPI 2018 docid)."""
    series = pd.Series(["-18008611495999555", "-54037444591460875", "6000", None])
    assert literal_datatype(series) == "xsd:integer"
    assert lexical_values(series).tolist() == [
        "-18008611495999555",
        "-54037444591460875",
        "6000",
        None,
    ]


def test_a_node_of_its_own_exists_only_where_the_event_has_the_value():
    """The IRI of a node per event names only case and position, so RMLMapper
    would mint it on every row; these columns are empty where the value is."""
    df = _log(["1", "1", "2"], ["A", "B", "A"],
              ["2024-01-01 10:00", "2024-01-01 11:00", "2024-01-02 10:00"],
              resources=["r1", None, ""])
    table = build_table(df, ["__seq_of__org_resource", "__case_of__org_resource", SEQ_COLUMN])
    assert table[SEQ_COLUMN].tolist() == ["0", "1", "0"]
    assert table["__seq_of__org_resource"].tolist() == ["0", None, None]
    assert table["__case_of__org_resource"].tolist() == ["1", None, None]


def test_chains_across_cases_go_on_into_the_case_that_starts_next(stress_log_df):
    """Cases in the order of caseFollows (1, 2, 3, 4, 10, 9, 5); the event chain
    gets events − 1 edges, and case 4, without any resource, is bridged."""
    names = [SEQ_COLUMN, "__next_seq_across__", "__next_across__case_concept_name",
             "org_resource", "__next__org_resource", "__next_across__org_resource"]
    table = build_table(stress_log_df, names).assign(case=stress_log_df[CASE_COLUMN])
    linked = table.dropna(subset=["__next_seq_across__"])
    assert len(linked) == len(stress_log_df) - 1
    last_of_1 = table[(table["case"] == "1")].sort_values(SEQ_COLUMN, key=lambda s: s.astype(int)).iloc[-1]
    assert (last_of_1["__next_across__case_concept_name"], last_of_1["__next_seq_across__"]) == ("2", "0")
    # within a case the two chains agree
    both = table.dropna(subset=["__next__org_resource"])
    assert (both["__next__org_resource"] == both["__next_across__org_resource"]).all()
    # case 3's resource goes on to case 10's, past case 4, which has none
    case_3 = table[(table["case"] == "3")]
    assert case_3["__next_across__org_resource"].dropna().tolist() == [
        table[(table["case"] == "10")]["org_resource"].dropna().iloc[0]
    ]
