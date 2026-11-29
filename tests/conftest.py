"""Shared pytest fixtures.

All fixtures build *tiny* synthetic event logs in code (or write them to ``tmp_path``),
so the test suite never depends on the large BPI 2012 dataset.
"""

from __future__ import annotations

import hashlib

import pandas as pd
import pytest

from elkg.mapping.tools import tools_available
from elkg.preprocessing import (
    ACTIVITY_COLUMN,
    CASE_COLUMN,
    RESOURCE_COLUMN,
    TIMESTAMP_COLUMN,
)


def pytest_collection_modifyitems(config, items):
    """Skip the RMLMapper tests when the tools are not installed."""
    if tools_available():
        return
    skip = pytest.mark.skip(reason="mapping tools not installed (python -m elkg setup)")
    for item in items:
        if "rml" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def mapped():
    """``mapped(df, document)``: run RMLMapper once per distinct input.

    Every run starts a JVM, so identical runs share one result. The graph is
    shared as well: a test that changes it must copy it first.
    """
    from elkg.mapping.rml import map_log
    from elkg.mapping.yarrrml import dump_yarrrml

    cache = {}

    def run(df: pd.DataFrame, document: dict):
        key = hashlib.sha256(
            pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()
            + repr([str(c) for c in df.columns]).encode()
            + dump_yarrrml(document).encode()
        ).hexdigest()
        if key not in cache:
            cache[key] = map_log(df, document)
        return cache[key]

    return run


@pytest.fixture
def standard_log_df() -> pd.DataFrame:
    """A small, clean log already using the standard columns (tz-naive datetimes).

    Two cases → two variants: case 1 = (A, B, C), case 2 = (A, C).
    """
    return pd.DataFrame(
        {
            CASE_COLUMN: ["1", "1", "1", "2", "2"],
            ACTIVITY_COLUMN: ["A", "B", "C", "A", "C"],
            TIMESTAMP_COLUMN: pd.to_datetime(
                [
                    "2012-01-01 10:00",
                    "2012-01-01 11:00",
                    "2012-01-01 12:00",
                    "2012-01-02 09:00",
                    "2012-01-02 10:00",
                ]
            ),
            RESOURCE_COLUMN: ["r1", "r2", "r1", "r2", "r2"],
        }
    )


@pytest.fixture
def raw_csv_df() -> pd.DataFrame:
    """A raw, CSV-style frame with *source* column names and typical quality issues.

    Contains: integer case ids, string timestamps (one unparsable) and a missing
    resource value.
    """
    return pd.DataFrame(
        {
            "case_id": [1, 1, 2, 2, 3],
            "activity": ["A", "B", "A", "C", "A"],
            "timestamp": [
                "2012-01-01 10:00:00",
                "2012-01-01 11:00:00",
                "2012-01-02 09:00:00",
                "2012-01-02 10:00:00",
                "not-a-date",
            ],
            "resource": ["r1", "r2", "r1", None, "r3"],
        }
    )


@pytest.fixture
def messy_log_df() -> pd.DataFrame:
    """Standard columns but deliberately messy: a duplicate row, a missing case id and
    an unparsable timestamp. Used for the end-to-end pipeline test.

    Default preprocessing should reduce 7 raw rows → 4 clean events / 2 cases.
    """
    rows = [
        ["1", "A", "2012-01-01T10:00:00+00:00", "r1"],
        ["1", "A", "2012-01-01T10:00:00+00:00", "r1"],  # exact duplicate row
        ["1", "B", "2012-01-01T11:00:00+00:00", "r2"],
        ["2", "A", "2012-01-02T09:00:00+00:00", "r1"],
        ["2", "C", "2012-01-02T10:00:00+00:00", None],
        [None, "A", "2012-01-03T09:00:00+00:00", "r1"],  # missing case -> dropped
        ["3", "A", "not-a-date", "r1"],  # unparsable timestamp -> dropped
    ]
    return pd.DataFrame(
        rows, columns=[CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN, RESOURCE_COLUMN]
    )


def make_stress_log() -> pd.DataFrame:
    """A preprocessed-looking log built to trip up a mapping.

    The column profile of BPI 2012 (a categorical event attribute, a datetime
    and a numeric-text trace attribute) plus a float, a boolean and a
    decimal-text column, and inside it everything that has broken or could
    break the order and the IRIs:

    * timestamp ties, and timestamps with and without fractions of a second
    * a missing resource in the middle of a case, and a case without resources
    * a missing lifecycle value, and a case with a single event
    * cases ``9`` and ``10`` starting at the same moment (tie-break by case id)
    * labels with spaces, ``% / : ? ~ & "``, commas, umlauts, an emoji and a
      leading space, plus the pair ``a b`` / ``a%20b`` that only an injective
      encoding keeps apart
    """
    rows = [
        # case, activity, timestamp, resource, lifecycle, dauer_min, ok
        ["1", "A_SUBMITTED", "2012-01-01 10:00:00", "112", "complete", 1.5, True],
        ["1", "A_PARTLYSUBMITTED", "2012-01-01 10:00:00", "112", "complete", 2.0, False],
        ["1", "W_Completeren aanvraag", "2012-01-01 10:05:00.123456", None, "schedule", None, True],
        ["1", "W_Completeren aanvraag", "2012-01-01 10:06:00", "10609", "start", 0.25, True],
        ["1", "Prüfung & Freigabe", "2012-01-01 10:07:00.5", "10609", None, 3.0, False],
        ["1", "A_APPROVED", "2012-01-01 10:08:00", "user~1", "complete", 1e-05, True],
        ["2", "Status: 50% / fertig?", "2012-01-02 09:00:00", "r 2", "a/b", 4.0, True],
        ["2", "Tilde~Wert", "2012-01-02 09:01:00", "r 2", " schedule", 5.5, False],
        ["2", "Emoji 😀", "2012-01-02 09:02:00", None, "complete", 6.0, True],
        ["2", 'Quote "x", Komma', "2012-01-02 09:03:00", "r+3", "complete", 7.0, True],
        ["2", "a b", "2012-01-02 09:04:00", "r%203", "Prüfung", 8.0, False],
        ["2", "a%20b", "2012-01-02 09:05:00", "r 2", "complete", 9.0, True],
        ["3", "A_SUBMITTED", "2012-01-03 08:00:00", "112", "complete", 1.0, True],
        ["4", "A", "2012-01-04 08:00:00", None, "start", 1.0, True],
        ["4", "B", "2012-01-04 08:30:00", None, "complete", 1.0, True],
        ["4", "C", "2012-01-04 09:00:00", None, "complete", 1.0, False],
        ["9", "A", "2012-01-05 07:00:00", "112", "complete", 1.0, True],
        ["9", "B", "2012-01-05 07:10:00", "113", "complete", 1.0, True],
        ["10", "A", "2012-01-05 07:00:00", "113", "complete", 1.0, True],
        ["10", "C", "2012-01-05 07:20:00", "112", "complete", 1.0, True],
        ["5", "A", "2012-01-06 06:00:00.000001", "112", "start", 2.0, True],
        ["5", "A", "2012-01-06 06:00:01", "112", "complete", 2.0, True],
        ["5", "B", "2012-01-06 06:00:01.999999", "113", "complete", 2.0, False],
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            CASE_COLUMN,
            ACTIVITY_COLUMN,
            TIMESTAMP_COLUMN,
            RESOURCE_COLUMN,
            "lifecycle:transition",
            "dauer_min",
            "ok",
        ],
    )
    df[TIMESTAMP_COLUMN] = pd.to_datetime(df[TIMESTAMP_COLUMN], utc=True, format="ISO8601")
    per_case = {
        # case: (REG_DATE, AMOUNT_REQ, score)
        "1": ("2011-12-31 23:59:59", "6000", "12.50"),
        "2": ("2012-01-01 00:00:00", "15000", "0.5"),
        "3": ("2012-01-02 12:00:00", "-5", "3.0"),
        "4": ("2012-01-03 12:00:00", "0", "7.25"),
        "9": ("2012-01-04 12:00:00", "250", "1.0"),
        "10": ("2012-01-04 12:00:00", "99999", "100.125"),
        "5": ("2012-01-05 12:00:00", "1", "2.0"),
    }
    df["case:REG_DATE"] = pd.to_datetime(
        df[CASE_COLUMN].map(lambda c: per_case[c][0]), utc=True
    )
    df["case:AMOUNT_REQ"] = df[CASE_COLUMN].map(lambda c: per_case[c][1])
    df["case:score"] = df[CASE_COLUMN].map(lambda c: per_case[c][2])
    return df


@pytest.fixture
def stress_log_df() -> pd.DataFrame:
    return make_stress_log()


@pytest.fixture
def mini_csv_path(raw_csv_df, tmp_path) -> str:
    """Write ``raw_csv_df`` to a temporary ``.csv`` file and return its path."""
    path = tmp_path / "mini_log.csv"
    raw_csv_df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def mini_xes_path(tmp_path) -> str:
    """Write a tiny standard log to a temporary ``.xes`` file and return its path."""
    import pm4py

    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1", "1", "2"],
            ACTIVITY_COLUMN: ["A", "B", "A"],
            TIMESTAMP_COLUMN: pd.to_datetime(
                [
                    "2012-01-01T10:00:00Z",
                    "2012-01-01T11:00:00Z",
                    "2012-01-02T09:00:00Z",
                ]
            ),
        }
    )
    path = tmp_path / "mini_log.xes"
    pm4py.write_xes(df, str(path))
    return str(path)
