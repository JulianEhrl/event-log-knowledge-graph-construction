"""Tests for the pure wizard state machine (plain dict instead of session_state)."""

from __future__ import annotations

import pytest

from elkg.gui import state as state_mod
from elkg.mapping import GraphOptions
from elkg.gui.state import (
    STEP_EXPORT,
    STEP_MAPPING,
    STEP_PREPROCESSING,
    STEP_UPLOAD,
    allowed_steps,
    go_to_step,
    init_state,
    invalidate_from,
    invalidate_results_from,
    set_source,
    step_status,
)


@pytest.fixture
def fresh() -> dict:
    state: dict = {}
    init_state(state)
    return state


def _fill_pipeline(state: dict) -> None:
    """Simulate a completed run: source + all three results present."""
    set_source(
        state,
        path="/tmp/log.xes",
        name="log.xes",
        csv_format=None,
        token="tok-1",
        raw_df=object(),
    )
    state["elkg_prep_fp"] = "fp-prep"
    state["elkg_prep_result"] = object()
    state["elkg_preview_cases"] = ("fp-prep", [object()])
    state["elkg_preview_graphs"] = {"fp-preview": ("dot", "digraph case {}")}
    state["elkg_map_fp"] = "fp-map"
    state["elkg_map_result"] = object()
    state["elkg_map_options"] = GraphOptions.preset("full")
    state["elkg_export_fp"] = "fp-export"
    state["elkg_export_result"] = object()
    state["elkg_step"] = STEP_EXPORT


class TestInitState:
    def test_populates_all_defaults(self, fresh):
        assert fresh["elkg_step"] == STEP_UPLOAD
        assert fresh["elkg_raw_df"] is None
        assert fresh["elkg_preview_graphs"] is None

    def test_keeps_no_mapping_document_to_edit(self, fresh):
        # The mapping is generated from the widgets and never edited, so the
        # state has nothing that could hold a user's version; it only caches
        # generated documents by the settings they come from.
        assert not [key for key in fresh if "yaml" in key or "mapping_" in key]
        assert "elkg_generated_docs" in fresh

    def test_idempotent_keeps_existing_values(self, fresh):
        fresh["elkg_step"] = STEP_MAPPING
        fresh["elkg_upload_token"] = "tok"
        init_state(fresh)
        assert fresh["elkg_step"] == STEP_MAPPING
        assert fresh["elkg_upload_token"] == "tok"


class TestAllowedSteps:
    def test_progression(self, fresh):
        assert allowed_steps(fresh) == [STEP_UPLOAD]
        fresh["elkg_raw_df"] = object()
        assert allowed_steps(fresh) == [STEP_UPLOAD, STEP_PREPROCESSING]
        fresh["elkg_prep_result"] = object()
        assert allowed_steps(fresh) == [STEP_UPLOAD, STEP_PREPROCESSING, STEP_MAPPING]
        fresh["elkg_map_result"] = object()
        assert allowed_steps(fresh) == [
            STEP_UPLOAD,
            STEP_PREPROCESSING,
            STEP_MAPPING,
            STEP_EXPORT,
        ]

    def test_gap_in_artifacts_stops_unlocking(self, fresh):
        # A stray downstream artifact without its upstream input unlocks nothing.
        fresh["elkg_map_result"] = object()
        assert allowed_steps(fresh) == [STEP_UPLOAD]


class TestStepStatus:
    def test_fresh_session_has_only_upload_open(self, fresh):
        assert step_status(fresh) == {
            STEP_UPLOAD: "open",
            STEP_PREPROCESSING: "locked",
            STEP_MAPPING: "locked",
            STEP_EXPORT: "locked",
        }

    def test_the_step_after_the_last_result_is_open(self, fresh):
        _fill_pipeline(fresh)
        fresh["elkg_export_result"] = None
        assert step_status(fresh) == {
            STEP_UPLOAD: "done",
            STEP_PREPROCESSING: "done",
            STEP_MAPPING: "done",
            STEP_EXPORT: "open",
        }

    def test_a_stray_result_without_its_input_stays_locked(self, fresh):
        # Same rule as allowed_steps: a result is not reachable without its input.
        fresh["elkg_map_result"] = object()
        assert step_status(fresh)[STEP_MAPPING] == "locked"


class TestGoToStep:
    def test_jumps_back_over_several_steps_and_keeps_every_result(self, fresh):
        _fill_pipeline(fresh)
        before = dict(fresh)
        go_to_step(fresh, STEP_UPLOAD)
        assert fresh["elkg_step"] == STEP_UPLOAD
        assert {k: v for k, v in fresh.items() if k != "elkg_step"} == {
            k: v for k, v in before.items() if k != "elkg_step"
        }
        go_to_step(fresh, STEP_EXPORT)
        assert fresh["elkg_step"] == STEP_EXPORT

    def test_a_locked_step_is_ignored(self, fresh):
        fresh["elkg_raw_df"] = object()
        fresh["elkg_step"] = STEP_PREPROCESSING
        go_to_step(fresh, STEP_EXPORT)
        assert fresh["elkg_step"] == STEP_PREPROCESSING


class TestInvalidateFrom:
    def test_from_preprocessing_clears_everything_but_source(self, fresh):
        _fill_pipeline(fresh)
        invalidate_from(fresh, STEP_PREPROCESSING)
        assert fresh["elkg_prep_result"] is None
        assert fresh["elkg_map_result"] is None
        assert fresh["elkg_export_result"] is None
        assert fresh["elkg_prep_fp"] is None
        assert fresh["elkg_preview_cases"] is None
        assert fresh["elkg_preview_graphs"] is None
        # Source keys survive
        assert fresh["elkg_source_name"] == "log.xes"
        assert fresh["elkg_raw_df"] is not None
        assert fresh["elkg_upload_token"] == "tok-1"

    def test_from_mapping_keeps_preprocessing(self, fresh):
        _fill_pipeline(fresh)
        invalidate_from(fresh, STEP_MAPPING)
        assert fresh["elkg_prep_result"] is not None
        assert fresh["elkg_prep_fp"] == "fp-prep"
        assert fresh["elkg_map_result"] is None
        assert fresh["elkg_export_result"] is None
        # The preview belongs to the preprocessing result it was drawn from.
        assert fresh["elkg_preview_graphs"] is None

    def test_from_export_keeps_mapping(self, fresh):
        _fill_pipeline(fresh)
        invalidate_from(fresh, STEP_EXPORT)
        assert fresh["elkg_map_result"] is not None
        assert fresh["elkg_map_options"] == GraphOptions.preset("full")
        assert fresh["elkg_preview_graphs"] is not None
        assert fresh["elkg_export_result"] is None

    def test_from_mapping_clears_the_recorded_options(self, fresh):
        # The options describe elkg_map_result; they must never outlive it, or
        # the sidebar would describe a graph that no longer exists.
        _fill_pipeline(fresh)
        invalidate_results_from(fresh, STEP_MAPPING)
        assert fresh["elkg_map_result"] is None
        assert fresh["elkg_map_options"] is None

    def test_from_mapping_forgets_the_file_of_file_mode(self, fresh):
        # The file belongs to the run that wrote it; step 4 would otherwise
        # offer a file of an earlier mapping as the export.
        _fill_pipeline(fresh)
        fresh["elkg_map_file"] = object()
        invalidate_from(fresh, STEP_EXPORT)
        assert fresh["elkg_map_file"] is not None
        invalidate_results_from(fresh, STEP_MAPPING)
        assert fresh["elkg_map_file"] is None

    def test_clamps_current_step(self, fresh):
        _fill_pipeline(fresh)
        assert fresh["elkg_step"] == STEP_EXPORT
        invalidate_from(fresh, STEP_MAPPING)
        # map result gone -> export locked -> user lands on mapping
        assert fresh["elkg_step"] == STEP_MAPPING

    def test_results_only_variant_leaves_the_step_alone(self, fresh):
        _fill_pipeline(fresh)
        invalidate_results_from(fresh, STEP_MAPPING)
        assert fresh["elkg_map_result"] is None
        assert fresh["elkg_export_result"] is None
        assert fresh["elkg_step"] == STEP_EXPORT


class TestSetSource:
    def test_sets_source_and_invalidates_downstream(self, fresh):
        _fill_pipeline(fresh)
        df = object()
        set_source(
            fresh,
            path="/tmp/other.csv",
            name="other.csv",
            csv_format="format",
            token="tok-2",
            raw_df=df,
        )
        assert fresh["elkg_source_path"] == "/tmp/other.csv"
        assert fresh["elkg_csv_format"] == "format"
        assert fresh["elkg_upload_token"] == "tok-2"
        assert fresh["elkg_raw_df"] is df
        assert fresh["elkg_prep_result"] is None
        assert fresh["elkg_map_result"] is None
        assert fresh["elkg_export_result"] is None
        # New raw_df keeps step 2 reachable; step clamped from 4 to 2
        assert fresh["elkg_step"] == STEP_PREPROCESSING
        assert allowed_steps(fresh) == [STEP_UPLOAD, STEP_PREPROCESSING]


# ---------------------------------------------------------------------------
# Restart
# ---------------------------------------------------------------------------
def test_reset_state_clears_artifacts_and_widgets():
    state = {}
    state_mod.init_state(state)
    state["elkg_raw_df"] = "frame"
    state["elkg_prep_result"] = "prep"
    state["elkg_step"] = state_mod.STEP_EXPORT
    state["w_prep_case"] = "some_column"
    state["w_export_path"] = "exports/old.ttl"

    state_mod.reset_state(state)

    assert state["elkg_step"] == state_mod.STEP_UPLOAD
    assert state["elkg_raw_df"] is None
    assert state["elkg_prep_result"] is None
    assert "w_prep_case" not in state
    assert "w_export_path" not in state


def test_reset_state_leaves_foreign_keys_alone():
    state = {"unrelated": 1}
    state_mod.init_state(state)
    state_mod.reset_state(state)
    assert state["unrelated"] == 1


def test_reset_state_returns_to_the_upload_step_only():
    state = {}
    state_mod.init_state(state)
    state["elkg_raw_df"] = "frame"
    state["elkg_prep_result"] = "prep"
    state_mod.reset_state(state)
    assert state_mod.allowed_steps(state) == [state_mod.STEP_UPLOAD]


def test_a_step_is_stale_when_its_settings_changed_after_the_run(fresh):
    assert state_mod.stale_steps(fresh) == []  # nothing run, nothing stale
    fresh.update(elkg_prep_result=object(), elkg_prep_fp="p1", elkg_prep_seen_fp="p1")
    fresh.update(elkg_map_result=object(), elkg_map_fp="m1", elkg_map_seen_fp="m1")
    assert state_mod.stale_steps(fresh) == []
    fresh["elkg_map_seen_fp"] = "m2"  # a building block changed, no new run
    assert state_mod.stale_steps(fresh) == [STEP_MAPPING]
    fresh["elkg_prep_seen_fp"] = "p2"
    assert state_mod.stale_steps(fresh) == [STEP_PREPROCESSING, STEP_MAPPING]
    fresh["elkg_map_seen_fp"] = "m1"  # changed back: the result fits again
    assert state_mod.stale_steps(fresh) == [STEP_PREPROCESSING]
    invalidate_results_from(fresh, STEP_PREPROCESSING)  # no result, nothing to warn about
    assert state_mod.stale_steps(fresh) == []
