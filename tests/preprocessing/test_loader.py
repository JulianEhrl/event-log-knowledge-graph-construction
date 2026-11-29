"""Tests for the loader: file-type dispatch, XES/CSV reading, CSV sniffing."""

from __future__ import annotations

import gzip
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from elkg.preprocessing import load_event_log, load_event_log_with_notes
from elkg.preprocessing.loader import (
    LoaderError,
    is_csv,
    is_xes,
    load_csv,
    load_csv_with_format,
    load_xes,
    sniff_csv_format,
)
from elkg.preprocessing.schema import (
    ACTIVITY_COLUMN,
    CASE_COLUMN,
    TIMESTAMP_COLUMN,
)


def test_load_csv_reads_all_rows(mini_csv_path):
    df = load_csv(mini_csv_path)
    assert len(df) == 5
    assert "case_id" in df.columns


def test_load_event_log_dispatches_csv(mini_csv_path):
    df = load_event_log(mini_csv_path)
    assert len(df) == 5


def test_load_event_log_dispatches_xes(mini_xes_path):
    df = load_event_log(mini_xes_path)
    # XES round-trips to standard column names.
    assert {CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN} <= set(df.columns)
    assert len(df) == 3


def test_load_xes_directly(mini_xes_path):
    df = load_xes(mini_xes_path)
    assert df[ACTIVITY_COLUMN].tolist() == ["A", "B", "A"]


def test_unsupported_extension_raises(tmp_path):
    bogus = tmp_path / "log.txt"
    bogus.write_text("nope")
    with pytest.raises(LoaderError):
        load_event_log(str(bogus))


def test_missing_file_raises(tmp_path):
    with pytest.raises(LoaderError):
        load_csv(str(tmp_path / "does_not_exist.csv"))


# --- CSV format sniffing ---------------------------------------------------
# Motivated by the BPI 2014/2016 logs: semicolon-separated, partly cp1252.

SEMICOLON = "case;activity;timestamp\n1;A;2024-01-01\n1;B;2024-01-02\n"


def _write(tmp_path, name, text, encoding="utf-8"):
    path = tmp_path / name
    path.write_text(text, encoding=encoding)
    return path


@pytest.mark.parametrize(
    "separator", [",", ";", "\t", "|"], ids=["comma", "semicolon", "tab", "pipe"]
)
def test_sniff_detects_each_separator(tmp_path, separator):
    text = SEMICOLON.replace(";", separator)
    assert sniff_csv_format(_write(tmp_path, "log.csv", text))[0] == separator


def test_sniff_detects_non_utf8_encoding(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text("case;resource\n1;Jörg\n2;Renée\n", encoding="cp1252")
    separator, encoding = sniff_csv_format(path)
    assert (separator, encoding) == (";", "cp1252")


def test_sniff_falls_back_to_comma_for_single_column(tmp_path):
    path = _write(tmp_path, "log.csv", "case\n1\n2\n")
    assert sniff_csv_format(path)[0] == ","


def test_sniff_ignores_separator_with_inconsistent_row_widths(tmp_path):
    # Commas appear inside a quoted field only; the real separator is ';'.
    text = 'case;note\n1;"a,b,c"\n2;"d"\n'
    assert sniff_csv_format(_write(tmp_path, "log.csv", text))[0] == ";"


def test_sniff_handles_gzipped_csv(tmp_path):
    path = tmp_path / "log.csv.gz"
    path.write_bytes(gzip.compress(SEMICOLON.encode("utf-8")))
    assert sniff_csv_format(path)[0] == ";"


def test_load_csv_autodetects_semicolon(tmp_path):
    """Regression: with sep=',' pandas silently returns ONE column, no error."""
    df = load_csv(_write(tmp_path, "log.csv", SEMICOLON))
    assert list(df.columns) == ["case", "activity", "timestamp"]
    assert len(df) == 2


def test_load_csv_explicit_separator_overrides_detection(tmp_path):
    df = load_csv(_write(tmp_path, "log.csv", SEMICOLON), sep=",")
    assert df.shape[1] == 1  # caller asked for it, caller gets it


def test_load_event_log_autodetects_semicolon(tmp_path):
    df = load_event_log(_write(tmp_path, "log.csv", SEMICOLON))
    assert df.shape[1] == 3


@pytest.mark.parametrize(
    "name, expected",
    [("a.csv", True), ("a.CSV", True), ("a.csv.gz", True),
     ("a.xes", False), ("a.xes.gz", False), ("a.txt", False)],
)
def test_is_csv(name, expected):
    assert is_csv(name) is expected


# ---------------------------------------------------------------------------
# Additional input formats (.xml alias, zip archives)
# ---------------------------------------------------------------------------
_NO_TRACE_ID_XES = """<?xml version="1.0" encoding="UTF-8" ?>
<log xes.version="1.0" xmlns="http://www.xes-standard.org/">
  <trace>
    <event>
      <string key="concept:name" value="A"/>
      <date key="time:timestamp" value="2024-01-01T10:00:00.000+00:00"/>
    </event>
    <event>
      <string key="concept:name" value="B"/>
      <date key="time:timestamp" value="2024-01-01T11:00:00.000+00:00"/>
    </event>
  </trace>
</log>
"""


def test_is_xes_accepts_the_xml_alias():
    assert is_xes("log.xes") and is_xes("log.xes.gz") and is_xes("DATA.xml")
    assert not is_xes("log.csv")


def test_load_event_log_reads_an_xes_file_named_xml(mini_xes_path, tmp_path):
    """The 4TU library ships several logs as .xml, which used to be rejected."""
    alias = tmp_path / "DATA.xml"
    alias.write_bytes(Path(mini_xes_path).read_bytes())
    assert len(load_event_log(alias)) == 3


def test_load_event_log_reads_a_zipped_log(mini_csv_path, tmp_path):
    archive = tmp_path / "log.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(mini_csv_path, arcname="mini_log.csv")
    df, notes = load_event_log_with_notes(archive)
    assert len(df) == 5
    assert any("Unpacked 'mini_log.csv' from the archive" in note for note in notes)


def test_zip_archive_ignores_macos_packaging_noise(mini_csv_path, tmp_path):
    archive = tmp_path / "log.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(mini_csv_path, arcname="mini_log.csv")
        zf.writestr("__MACOSX/._mini_log.csv", "junk")
    assert len(load_event_log(archive)) == 5


def test_zip_archive_with_several_logs_is_rejected(mini_csv_path, tmp_path):
    archive = tmp_path / "many.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(mini_csv_path, arcname="a.csv")
        zf.write(mini_csv_path, arcname="b.csv")
    with pytest.raises(LoaderError, match="several event logs"):
        load_event_log(archive)


def test_zip_archive_without_a_log_is_rejected(tmp_path):
    archive = tmp_path / "empty.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("readme.txt", "nothing to see")
    with pytest.raises(LoaderError, match="no .xes or .csv file"):
        load_event_log(archive)


def test_still_unsupported_types_name_the_accepted_ones(tmp_path):
    path = tmp_path / "log.parquet"
    path.write_bytes(b"")
    with pytest.raises(LoaderError, match="Unsupported file type"):
        load_event_log(path)


# ---------------------------------------------------------------------------
# Encoding fallback beyond the sniffing window
# ---------------------------------------------------------------------------
def test_load_csv_falls_back_when_a_late_byte_is_not_utf8(tmp_path):
    """The sniffer only sees 64 KB; a cp1252 byte after it used to raise raw."""
    path = tmp_path / "late.csv"
    filler = "".join(f"c{i},act,2024-01-01\n" for i in range(6000))  # > 64 KB
    with open(path, "wb") as handle:
        handle.write(b"case,act,ts\n")
        handle.write(filler.encode("utf-8"))
        handle.write("c9,M\xfcller,2024-01-02\n".encode("latin-1"))

    assert sniff_csv_format(path)[1] == "utf-8"  # the wrong guess is still made
    df, _, encoding = load_csv_with_format(path)
    assert len(df) == 6001
    assert encoding != "utf-8"


def test_explicit_encoding_is_not_second_guessed(tmp_path):
    path = tmp_path / "broken.csv"
    with open(path, "wb") as handle:
        handle.write(b"case,act\nc1,M\xfcller\n")
    with pytest.raises(LoaderError, match="any of the encodings"):
        load_csv(path, encoding="utf-8")


# ---------------------------------------------------------------------------
# XES traces without a concept:name (Zenodo collection: JUnit_4.12_Software)
# ---------------------------------------------------------------------------
def test_xes_without_trace_ids_falls_back_to_the_trace_position(tmp_path):
    path = tmp_path / "noname.xes"
    path.write_text(_NO_TRACE_ID_XES, encoding="utf-8")
    df, notes = load_event_log_with_notes(path)
    assert CASE_COLUMN in df.columns
    assert list(df[CASE_COLUMN]) == ["0", "0"]
    assert any("position of each trace" in note for note in notes)


def test_xes_with_trace_ids_is_untouched(mini_xes_path):
    df, notes = load_event_log_with_notes(mini_xes_path)
    assert set(df[CASE_COLUMN]) == {"1", "2"}
    assert not any("position of each trace" in note for note in notes)


def test_load_event_log_with_notes_reports_the_csv_format(mini_csv_path):
    _, notes = load_event_log_with_notes(mini_csv_path)
    assert any("Detected CSV format" in note for note in notes)


# ---------------------------------------------------------------------------
# A CSV that was not split at all (sniffing fell back to the comma default)
# ---------------------------------------------------------------------------
def test_unsplit_csv_is_rejected_instead_of_silently_imported(tmp_path):
    """One ragged line sends sniffing back to ',', and the file then loads as garbage."""
    path = tmp_path / "semicolon.csv"
    path.write_text(
        "case;activity;timestamp\n"
        "1;A;2024-01-01\n"
        "ragged;line;with;an;extra;field\n"
        "1;B;2024-01-02\n",
        encoding="utf-8",
    )
    assert sniff_csv_format(path)[0] == ","  # the sniffer really does give up here
    with pytest.raises(LoaderError, match="single column"):
        load_event_log(path)


def test_an_explicit_separator_still_reads_that_file(tmp_path):
    path = tmp_path / "semicolon.csv"
    path.write_text(
        "case;activity;timestamp\n1;A;2024-01-01\n1;B;2024-01-02\n", encoding="utf-8"
    )
    df = load_csv(path, sep=";")
    assert list(df.columns) == ["case", "activity", "timestamp"]


def test_an_explicit_separator_is_never_second_guessed(tmp_path):
    """"Explicit wins" is the loader's contract, even when it is a bad choice."""
    path = tmp_path / "semicolon.csv"
    path.write_text(
        "case;activity;timestamp\n1;A;2024-01-01\n1;B;2024-01-02\n", encoding="utf-8"
    )
    df = load_csv(path, sep=",")
    assert list(df.columns) == ["case;activity;timestamp"]


def test_a_genuine_single_column_csv_is_accepted(tmp_path):
    path = tmp_path / "one.csv"
    path.write_text("case\n1\n2\n", encoding="utf-8")
    assert list(load_csv(path).columns) == ["case"]


def test_a_4tu_metadata_xml_says_what_it_is(tmp_path):
    """Every 4TU download ships a DATA.xml of metadata beside the log.

    ``.xml`` is a XES alias here, so loading the wrong one is a single click.
    pm4py fails on it somewhere deep inside its parser ("object of type
    'NoneType' has no len()"), which sends the user looking in the wrong place.
    """
    path = tmp_path / "DATA.xml"
    path.write_text(
        "<metadata><name>BPI Challenge 2013.xes.gz</name>"
        "<number_of_traces>1487</number_of_traces></metadata>",
        encoding="utf-8",
    )
    with pytest.raises(LoaderError) as excinfo:
        load_xes(path)
    message = str(excinfo.value)
    assert "<metadata>" in message and "not <log>" in message
    assert ".xes" in message  # points at the file they actually want


def test_broken_xml_keeps_the_parser_error(tmp_path):
    """Only a readable non-log XML gets the friendlier message."""
    path = tmp_path / "broken.xml"
    path.write_text("<log><trace>unclosed", encoding="utf-8")
    with pytest.raises(LoaderError) as excinfo:
        load_xes(path)
    assert "statt <log>" not in str(excinfo.value)


# ---------------------------------------------------------------------------
# pandas' missing-value words: missing only among numbers
# ---------------------------------------------------------------------------
def test_na_words_stay_text_in_a_text_column(tmp_path):
    """Sepsis has a case 'NA'; pandas' default would make it missing, case and all."""
    path = _write(
        tmp_path,
        "log.csv",
        "case,activity,resource\nNA,A,None\nNB,unknown,NULL\nNB,B,Ann\n",
    )
    df = load_csv(path)
    assert df["case"].tolist() == ["NA", "NB", "NB"]
    assert df["resource"].tolist() == ["None", "NULL", "Ann"]


def test_na_words_are_missing_among_numbers(tmp_path):
    """An R export writes NA for a missing amount."""
    df = load_csv(_write(tmp_path, "log.csv", "case,amount\n1,12.5\n2,NA\n3,7\n"))
    assert pd.api.types.is_float_dtype(df["amount"])
    assert df["amount"].isna().tolist() == [False, True, False]


def test_a_column_of_nothing_but_na_words_is_missing(tmp_path):
    df = load_csv(_write(tmp_path, "log.csv", "case,note\n1,NA\n2,NULL\n"))
    assert df["note"].isna().all()


def test_empty_cells_are_missing_as_before(tmp_path):
    df = load_csv(_write(tmp_path, "log.csv", "case,note\n1,\n2,x\n"))
    assert df["note"].isna().tolist() == [True, False]


# ---------------------------------------------------------------------------
# Numbers as the file writes them: leading zeros, whole numbers with gaps
# ---------------------------------------------------------------------------
def test_leading_zeros_keep_a_csv_column_text(tmp_path):
    """'01067' is a postcode, '007' an id. As numbers they would lose the zero."""
    path = _write(tmp_path, "log.csv", "case,zip\n007,01067\n12,80331\n")
    notes: list[str] = []
    df, _, _ = load_csv_with_format(path, notes=notes)
    assert df["case"].tolist() == ["007", "12"]
    assert df["zip"].tolist() == ["01067", "80331"]
    assert any("'case'" in n and "leading zeros" in n and "'007'" in n for n in notes)


def test_a_leading_zero_case_id_stays_its_own_case(tmp_path):
    from elkg.preprocessing import ColumnMapping, PreprocessingConfig, preprocess

    path = _write(
        tmp_path,
        "log.csv",
        "case,activity,timestamp\n007,A,2024-01-01\n7,A,2024-01-02\n7,B,2024-01-03\n",
    )
    result = preprocess(
        path,
        PreprocessingConfig(
            mapping=ColumnMapping(case="case", activity="activity", timestamp="timestamp")
        ),
    )
    assert sorted(result.df[CASE_COLUMN].unique()) == ["007", "7"]
    assert any("leading zeros" in line for line in result.actions_log)


def test_plain_zeros_and_decimals_below_one_stay_numbers(tmp_path):
    df = load_csv(_write(tmp_path, "log.csv", "case,n,x\n1,0,0.5\n2,10,-0.25\n"))
    assert pd.api.types.is_integer_dtype(df["n"])
    assert pd.api.types.is_float_dtype(df["x"])


def test_whole_numbers_with_gaps_are_read_as_integers(tmp_path):
    path = _write(tmp_path, "log.csv", "case,priority,amount\n1,2,5.0\n2,,\n3,4,7.5\n")
    notes: list[str] = []
    df, _, _ = load_csv_with_format(path, notes=notes)
    assert str(df["priority"].dtype) == "Int64"
    assert df["priority"].tolist()[0] == 2 and pd.isna(df["priority"].tolist()[1])
    # The file writes 5.0 and 7.5: a decimal column stays one.
    assert pd.api.types.is_float_dtype(df["amount"])
    assert any("whole numbers with gaps" in n and "'priority'" in n for n in notes)


def test_na_words_among_whole_numbers_give_integers(tmp_path):
    df = load_csv(_write(tmp_path, "log.csv", "case,count\n1,3\n2,NA\n3,7\n"))
    assert str(df["count"].dtype) == "Int64"
    assert df["count"].isna().tolist() == [False, True, False]


def test_large_whole_numbers_with_gaps_keep_every_digit(tmp_path):
    from elkg.preprocessing import ColumnMapping, PreprocessingConfig, preprocess

    path = _write(
        tmp_path,
        "log.csv",
        "case,activity,timestamp\n9007199254740993,A,2024-01-01\n"
        "9007199254740992,B,2024-01-02\n,C,2024-01-03\n",
    )
    result = preprocess(
        path,
        PreprocessingConfig(
            mapping=ColumnMapping(case="case", activity="activity", timestamp="timestamp")
        ),
    )
    assert sorted(result.df[CASE_COLUMN]) == ["9007199254740992", "9007199254740993"]
    assert not any("merge unnoticed" in w for w in result.warnings)


def test_numbers_beyond_int64_stay_as_pandas_reads_them(tmp_path):
    path = _write(tmp_path, "log.csv", "case,big\n1,99999999999999999999\n2,\n")
    plain = pd.read_csv(path, keep_default_na=False, na_values=[""])
    assert load_csv(path)["big"].tolist() == plain["big"].tolist()


def test_a_csv_without_affected_columns_reads_as_before(tmp_path):
    """No note and the very same frame as a plain read."""
    text = "case,n,x,label\n1,2,0.5,a\n2,3,1.5,b\n"
    path = _write(tmp_path, "log.csv", text)
    notes: list[str] = []
    df, _, _ = load_csv_with_format(path, notes=notes)
    pd.testing.assert_frame_equal(df, pd.read_csv(path))
    assert notes == []


_NUMBERS_XES = """<?xml version="1.0" encoding="UTF-8" ?>
<log xes.version="1.0" xmlns="http://www.xes-standard.org/">
  <global scope="event"><int key="declared" value="0"/></global>
  <trace>
    <string key="concept:name" value="1"/>
    <int key="age" value="40"/>
    <event>
      <string key="concept:name" value="A"/>
      <date key="time:timestamp" value="2024-01-01T00:00:00+00:00"/>
      <int key="terms" value="12"/>
      <float key="amount" value="5000.0"/>
    </event>
    <event>
      <string key="concept:name" value="B"/>
      <date key="time:timestamp" value="2024-01-02T00:00:00+00:00"/>
      <int key="declared" value="3"/>
    </event>
  </trace>
  <trace>
    <string key="concept:name" value="2"/>
    <event>
      <string key="concept:name" value="A"/>
      <date key="time:timestamp" value="2024-01-03T00:00:00+00:00"/>
      <int key="terms" value="24"/>
      <float key="amount" value="300.0"/>
    </event>
  </trace>
</log>
"""


@pytest.mark.parametrize("name", ["log.xes", "log.xes.gz"])
def test_xes_integers_with_gaps_are_integers_and_floats_stay_floats(tmp_path, name):
    path = tmp_path / name
    data = _NUMBERS_XES.encode("utf-8")
    path.write_bytes(gzip.compress(data) if name.endswith(".gz") else data)
    notes: list[str] = []
    df = load_xes(path, notes)
    # Declared <int> on events, on traces (case: prefix) and in a <global>.
    for column in ("terms", "case:age", "declared"):
        assert str(df[column].dtype) == "Int64", column
    assert df["terms"].tolist()[0] == 12 and pd.isna(df["terms"].tolist()[1])
    # Declared <float>, even with whole values only: stays a float.
    assert pd.api.types.is_float_dtype(df["amount"])
    assert any("whole numbers with gaps" in n and "'terms'" in n for n in notes)


def test_xes_without_candidates_is_not_read_twice(mini_xes_path, monkeypatch):
    import xml.etree.ElementTree as ET

    def fail(*args, **kwargs):
        raise AssertionError("the file was opened a second time")

    monkeypatch.setattr(ET, "iterparse", fail)
    df = load_xes(mini_xes_path)
    assert len(df) == 3


@pytest.mark.parametrize("trace_ids", [True, False])
def test_reading_an_xes_writes_nothing_to_the_console(trace_ids, mini_xes_path, tmp_path, capfd, monkeypatch):
    """pm4py's progress bar and its hint about a faster backend say nothing
    about the log; they used to land between the tool's own warnings."""
    import warnings

    import pm4py.utils

    # pm4py warns once per process; make sure it would warn here.
    monkeypatch.setattr(pm4py.utils.Shared, "RUSTXES_WARNING_SHOWN", False)
    path = mini_xes_path
    if not trace_ids:  # the second, legacy read
        path = tmp_path / "noname.xes"
        path.write_text(_NO_TRACE_ID_XES, encoding="utf-8")
    capfd.readouterr()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df = load_xes(path)
    assert len(df) > 0
    err = capfd.readouterr().err
    assert "r4pm" not in err and "parsing log" not in err
    assert not [w for w in caught if "r4pm" in str(w.message) or "backend" in str(w.message)]
