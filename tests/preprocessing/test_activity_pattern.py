"""Keeping activities by a regular expression: the whole name must match,
blanks are compared as single blanks, case counts unless ``(?i)`` says not."""

from __future__ import annotations

import re

import pandas as pd
import pytest

from elkg.preprocessing import (
    ACTIVITY_COLUMN,
    CASE_COLUMN,
    TIMESTAMP_COLUMN,
    PreprocessingConfig,
    SchemaError,
    activity_matches,
    activity_pattern_problem,
    filter_activity_pattern,
    preprocess,
)


def _frame(activities) -> pd.DataFrame:
    return pd.DataFrame({ACTIVITY_COLUMN: pd.Series(activities, dtype="object")})


def _kept(activities, pattern) -> list:
    kept, _ = filter_activity_pattern(_frame(activities), pattern)
    return list(kept[ACTIVITY_COLUMN])


def test_the_whole_name_must_match():
    activities = ["W_A", "NEW_X", "W_", "A_W_B"]
    assert _kept(activities, "W_") == ["W_"]
    assert _kept(activities, "W_.*") == ["W_A", "W_"]


def test_blank_variants_stay_together():
    """The filter runs before blank variants are merged: both spellings must
    go the same way, or events would vanish unnoticed."""
    activities = ["Loan  application received", "Loan application received", " Loan application sent "]
    assert _kept(activities, "Loan application .*") == activities


def test_case_counts_unless_the_pattern_says_otherwise():
    assert _kept(["A_SUBMITTED"], "a_.*") == []
    assert _kept(["A_SUBMITTED"], "(?i)a_.*") == ["A_SUBMITTED"]


def test_events_without_a_name_go_and_are_counted():
    kept, removed = filter_activity_pattern(_frame(["A_X", None, "W_Y", "A_Z"]), "A_.*")
    assert list(kept[ACTIVITY_COLUMN]) == ["A_X", "A_Z"]
    assert removed == 2


def test_alternatives_and_numbered_phases():
    activities = ["01_HOOFD_010", "02_DRZ_010", "03_GBH_005", "11_AH_I_010"]
    assert _kept(activities, r"0[12]_.*") == ["01_HOOFD_010", "02_DRZ_010"]
    assert _kept(activities, r"(01|11)_.*") == ["01_HOOFD_010", "11_AH_I_010"]


def test_activity_matches_is_the_rule_the_filter_applies():
    pattern = re.compile("Loan application .*")
    assert activity_matches(pattern, "Loan   application received")
    assert not activity_matches(pattern, "The Loan application received")


@pytest.mark.parametrize(
    "pattern, expected",
    [("A_.*", None), ("(A_", "not a valid regular expression"), ("", "empty"), ("   ", "empty")],
)
def test_a_problem_is_named_in_one_sentence(pattern, expected):
    problem = activity_pattern_problem(pattern)
    if expected is None:
        assert problem is None
    else:
        assert expected in problem


def _log() -> pd.DataFrame:
    return pd.DataFrame(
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


def test_a_pattern_keeps_what_the_same_prefix_keeps():
    by_prefix = preprocess(_log(), PreprocessingConfig(activity_keep_prefixes=("A_",)))
    by_pattern = preprocess(_log(), PreprocessingConfig(activity_keep_pattern="A_.*"))
    pd.testing.assert_frame_equal(by_pattern.df, by_prefix.df)
    action = next(a for a in by_pattern.actions_log if "matches" in a)
    assert "Kept only activities whose name matches 'A_.*'" in action
    assert "removed 3 events, which left 1 case empty" in action


def test_prefixes_and_a_pattern_at_once_are_refused():
    with pytest.raises(SchemaError, match="not both"):
        preprocess(_log(), PreprocessingConfig(activity_keep_prefixes=("A_",), activity_keep_pattern="A_.*"))


def test_an_invalid_pattern_is_refused_before_the_log_is_read(tmp_path):
    with pytest.raises(SchemaError, match="not a valid regular expression"):
        preprocess(tmp_path / "missing.csv", PreprocessingConfig(activity_keep_pattern="(A_"))


def test_without_a_pattern_nothing_changes():
    baseline = preprocess(_log(), PreprocessingConfig())
    assert not any("matches" in a for a in baseline.actions_log)
    assert baseline.report_after.n_events == 5
