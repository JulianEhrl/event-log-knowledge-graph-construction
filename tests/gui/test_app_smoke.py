"""Streamlit AppTest smoke tests.

Every test that needs RMLMapper's output (pressing "Run the mapping", or
looking at the preview drawing) is marked ``rml``, so it is skipped where the
mapping tools are not installed. The other tests may still reach the mapping
step: its preview then runs RMLMapper if it is there, and otherwise explains
how to install it.

Deliberately minimal: the boot test catches import/wiring regressions, the
end-to-end test walks all four wizard steps on a five-row CSV, loaded through
the path field. Widget-level behaviour is
covered by the pure tests in ``test_state.py`` / ``test_logic.py``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest
from rdflib import Graph
from streamlit.testing.v1 import AppTest

from elkg.gui import logic
from elkg.gui import state as state_mod
from elkg.mapping import GraphOptions
from elkg.mapping.tools import graphviz_available

# Absolute, so a test may change the working directory (the log list reads data/).
APP = str(Path(__file__).resolve().parents[2] / "app.py")
TIMEOUT = 60  # first run imports pm4py, which is slow


@pytest.fixture
def app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=TIMEOUT)


def _glance(app) -> str:
    """The table of the log at a glance after the preprocessing, as HTML."""
    (body,) = [h.proto.body for h in app.main.get("html") if h.proto.body.startswith('<table class="elkg-table"><tbody>')]
    return body


def _html_bodies(app, expander: str) -> list[str]:
    """The HTML (st.html) in the expanders labelled ``expander``."""
    return [h.proto.body for e in app.expander if e.label == expander for h in e.get("html")]


def _settle_preview(app, timeout: float = 60.0) -> None:
    """Wait for the preview drawn in the background, then rerun to show it."""
    import time

    end = time.monotonic() + timeout
    while True:
        try:
            jobs = app.session_state["elkg_preview_jobs"]
        except KeyError:
            jobs = None
        if not jobs:
            return
        if all(job.done() for job in jobs.values()):
            app.run()
            continue
        assert time.monotonic() < end, "the preview did not finish"
        time.sleep(0.05)


def _chart(app, name: str) -> str:
    """The DOT text of the drawing called ``name`` (schema, case, forms, connections).

    The preview of a case is shown as the picture Graphviz drew on the server,
    so its DOT text comes from the drawing kept in the state."""
    if name == "case":
        _settle_preview(app)
        assert _preview_shown(app)
        return app.session_state["elkg_preview_last"][1]
    (spec,) = [c.proto.spec for c in app.get("graphviz_chart") if c.proto.spec.startswith(f"digraph {name} ")]
    return spec


def _preview_shown(app) -> bool:
    """Whether the page shows the preview of a case: as Graphviz's picture, or
    as Streamlit's chart where Graphviz is not installed."""
    return any(i.proto.imgs[0].url.startswith("data:image/svg+xml") for i in app.get("imgs")) or any(
        c.proto.spec.startswith("digraph case ") for c in app.get("graphviz_chart")
    )


def test_boot_shows_upload_step(app):
    app.run()
    assert not app.exception
    assert app.session_state["elkg_step"] == 1
    # A path field and a load button, no browser upload and no mode radio.
    assert app.text_input(key="w_upload_path").value == ""
    assert app.button(key="btn_load").label == "Load"
    assert not app.radio


def test_the_example_log_loads_in_one_click_and_needs_no_answer(app):
    app.run()
    app.button(key="btn_example").click().run()
    assert not app.exception
    assert app.session_state["elkg_source_name"] == "loan_applications.csv"
    # nothing to ask once a log is loaded (one more run: after st.rerun the
    # element tree still holds the button of the run before)
    app.run()
    assert not [b for b in app.button if b.key == "btn_example"]

    app.button(key="btn_next").click().run()
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    prep = app.session_state["elkg_prep_result"]
    assert (prep.report_after.n_events, prep.report_after.n_cases) == (127, 20)
    assert prep.warnings == []


@pytest.mark.rml
def test_end_to_end_via_path_mode(app, mini_csv_path, tmp_path):
    app.run()

    # Step 1: load via local path
    app.text_input(key="w_upload_path").set_value(mini_csv_path)
    app.button(key="btn_load").click().run()
    assert not app.exception
    assert app.session_state["elkg_raw_df"] is not None

    # Step 2: roles auto-detected from case_id/activity/timestamp/resource
    app.button(key="btn_next").click().run()
    assert app.session_state["elkg_step"] == 2
    assert app.selectbox(key="w_prep_case").value == "case_id"
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    prep = app.session_state["elkg_prep_result"]
    assert prep is not None
    # raw_csv_df contains one unparsable timestamp -> one event dropped
    assert prep.report_after.n_events == 4

    # Step 3: generated mapping, drawn twice (schema and example case), then run as-is
    app.button(key="btn_next").click().run()
    assert app.session_state["elkg_step"] == 3
    assert not app.exception
    _settle_preview(app)  # drawn in the background
    # Two pictures and the schema. Without Graphviz as WebAssembly the
    # preview is drawn as a chart too, and there are four.
    assert len(app.get("graphviz_chart")) == (3 if graphviz_available() else 4)
    assert _preview_shown(app)
    app.button(key="btn_map_run").click().run()
    assert not app.exception
    assert app.session_state["elkg_map_result"] is not None
    assert app.session_state["elkg_map_result"].n_triples > 0

    # Step 4: export into tmp_path
    target = tmp_path / "out" / "mini.ttl"
    app.button(key="btn_next").click().run()
    assert app.session_state["elkg_step"] == 4
    app.text_input(key="w_export_path").set_value(str(target))
    app.button(key="btn_export_run").click().run()
    assert not app.exception
    result = app.session_state["elkg_export_result"]
    assert result.path.name == "mini.ttl" and target.is_file()
    assert result.n_triples == app.session_state["elkg_map_result"].n_triples


def _walk_to_export(app, mini_csv_path, preset):
    """Run steps 1-3 with ``preset`` and land on the export step."""
    app.run()
    app.text_input(key="w_upload_path").set_value(mini_csv_path)
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    app.button(key="btn_prep_run").click().run()
    app.button(key="btn_next").click().run()
    app.radio(key="w_map_preset").set_value(preset).run()
    app.button(key="btn_map_run").click().run()
    assert not app.exception
    assert app.session_state["elkg_map_options"] == GraphOptions.preset(preset)
    app.button(key="btn_next").click().run()


@pytest.mark.rml
def test_the_export_writes_the_mapped_graph_to_the_typed_path(app, mini_csv_path, tmp_path):
    _walk_to_export(app, mini_csv_path, "minimal")
    target = tmp_path / "out" / "mini.ttl"
    app.text_input(key="w_export_path").set_value(str(target))
    app.button(key="btn_export_run").click().run()
    assert not app.exception

    result = app.session_state["elkg_export_result"]
    assert result.path.name == "mini.ttl" and target.is_file()
    assert result.n_triples == app.session_state["elkg_map_result"].n_triples
    # the graph is the one the mapping step built: minimal has no back edge
    assert "elkg:hasCase" not in target.read_text(encoding="utf-8")


@pytest.mark.rml
def test_a_deleted_export_is_written_again(app, mini_csv_path, tmp_path):
    _walk_to_export(app, mini_csv_path, "minimal")
    target = tmp_path / "out" / "mini.ttl"
    app.text_input(key="w_export_path").set_value(str(target))
    app.checkbox(key="w_export_vocab").check().run()
    app.button(key="btn_export_run").click().run()
    vocab = app.session_state["elkg_vocab_export_path"]
    assert target.is_file() and Path(vocab).is_file()

    app.button(key="btn_export_run").click().run()  # same settings, files there
    assert any("up to date" in i.value for i in app.info)

    Path(vocab).unlink()  # one file gone: the click writes it again
    app.button(key="btn_export_run").click().run()
    assert not app.exception
    assert not any("up to date" in i.value for i in app.info)
    assert Path(vocab).is_file() and target.is_file()


@pytest.mark.rml
def test_short_iris_are_set_beside_the_base_and_need_no_new_mapping(app, mini_csv_path, tmp_path):
    _walk_to_export(app, mini_csv_path, "standard")
    full = tmp_path / "out" / "full.ttl"
    app.text_input(key="w_export_path").set_value(str(full))
    app.button(key="btn_export_run").click().run()
    mapped = app.session_state["elkg_map_fp"]

    app.button(key="btn_step_3").click().run()
    app.checkbox(key="w_map_short_iris").check().run()
    assert not app.exception
    assert app.session_state["elkg_map_fp"] == mapped
    assert not any("Settings changed" in w.value for w in app.warning)  # the mapping holds

    app.button(key="btn_step_4").click().run()
    assert any("Settings changed" in w.value for w in app.warning)  # the export does not
    assert any("short IRIs" in c.value for c in app.caption)
    short = tmp_path / "out" / "short.ttl"
    app.text_input(key="w_export_path").set_value(str(short))
    app.button(key="btn_export_run").click().run()
    assert not app.exception
    text = short.read_text(encoding="utf-8")
    assert "@base <http://example.org/elkg/> ." in text and "\n@prefix case:" in text
    assert set(Graph().parse(short, format="turtle")) == set(Graph().parse(full, format="turtle"))


def _stale_notes(app) -> list[str]:
    return [w.value for w in app.warning if "changed after its last run" in w.value]


def _stale_badge(app) -> bool:
    return any("settings changed" in m.value for m in app.sidebar.markdown)


@pytest.mark.rml
def test_the_export_says_when_the_mapping_changed_without_a_new_run(app, mini_csv_path):
    # The case from the review: Minimal run, back to step 3, Full chosen but
    # not run. Step 4 would export the Minimal graph without a word.
    _walk_to_export(app, mini_csv_path, "minimal")
    assert _stale_notes(app) == [] and not _stale_badge(app)
    app.button(key="btn_step_3").click().run()
    app.radio(key="w_map_preset").set_value("full").run()
    assert _stale_badge(app)  # the sidebar says it at once
    app.button(key="btn_step_4").click().run()
    assert _stale_notes(app) == [logic.stale_note(state_mod.STEP_MAPPING)]
    # Back to the settings of the run: the graph fits them again.
    app.button(key="btn_step_3").click().run()
    app.radio(key="w_map_preset").set_value("minimal").run()
    app.button(key="btn_step_4").click().run()
    assert _stale_notes(app) == [] and not _stale_badge(app)


def test_the_mapping_step_says_when_the_preprocessing_changed_without_a_new_run(app, mini_csv_path):
    _walk_to_mapping(app, mini_csv_path)
    assert _stale_notes(app) == []
    app.button(key="btn_step_2").click().run()
    app.selectbox(key="w_prep_assume_tz").set_value("Europe/Berlin").run()
    assert any("Settings changed" in w.value for w in app.warning)  # its own warning
    app.button(key="btn_step_3").click().run()
    assert not app.exception
    assert _stale_notes(app) == [logic.stale_note(state_mod.STEP_PREPROCESSING)]
    assert _stale_badge(app)
    # A new run of step 2 drops the mapping result, and the note goes with it.
    app.button(key="btn_step_2").click().run()
    app.button(key="btn_prep_run").click().run()
    app.button(key="btn_step_3").click().run()
    assert _stale_notes(app) == [] and not _stale_badge(app)


def test_short_iris_are_turtle_only(app, mini_csv_path):
    _walk_to_mapping(app, mini_csv_path)
    assert app.checkbox(key="w_map_short_iris").disabled is False
    app.radio(key="w_map_output").set_value(logic.OUTPUT_FILE).run()
    assert app.checkbox(key="w_map_short_iris").disabled is True
    assert "N-Triples, which writes every IRI in full" in _caption_texts(app)


def _download_labels(app) -> list[str]:
    return [button.proto.label for button in app.get("download_button")]


@pytest.mark.rml
def test_every_written_file_can_be_downloaded(app, mini_csv_path, tmp_path):
    """Hosted, the files sit on the server; only the buttons bring them to the user."""
    _walk_to_export(app, mini_csv_path, "minimal")
    app.text_input(key="w_export_path").set_value(str(tmp_path / "mini.ttl")).run()
    app.checkbox(key="w_export_log").check().run()
    app.checkbox(key="w_export_vocab").check().run()
    app.checkbox(key="w_export_report").check().run()
    app.button(key="btn_export_run").click().run()
    assert not app.exception
    assert _download_labels(app) == [
        "Download mini.ttl",
        "Download mini.csv",
        "Download mini.md",
        "Download vocab.ttl",
    ]


@pytest.mark.rml
def test_only_the_graph_is_offered_without_companions(app, mini_csv_path, tmp_path):
    # Nothing beside the graph unless ticked.
    _walk_to_export(app, mini_csv_path, "minimal")
    app.text_input(key="w_export_path").set_value(str(tmp_path / "mini.ttl")).run()
    app.button(key="btn_export_run").click().run()
    assert not app.exception
    assert _download_labels(app) == ["Download mini.ttl"]


@pytest.mark.rml
def test_companion_log_is_written_next_to_the_graph(app, mini_csv_path, tmp_path):
    _walk_to_export(app, mini_csv_path, "standard")
    target = tmp_path / "out" / "mini.ttl"
    app.text_input(key="w_export_path").set_value(str(target))
    app.checkbox(key="w_export_log").set_value(True)
    app.button(key="btn_export_run").click().run()
    assert not app.exception

    companion = tmp_path / "out" / "mini.csv"
    assert companion.is_file()
    log_result = app.session_state["elkg_log_export_result"]
    assert log_result.path == companion.resolve()
    assert log_result.n_events == app.session_state["elkg_prep_result"].report_after.n_events


@pytest.mark.rml
def test_ontology_is_written_next_to_the_graph(app, mini_csv_path, tmp_path):
    _walk_to_export(app, mini_csv_path, "standard")
    target = tmp_path / "out" / "mini.ttl"
    app.text_input(key="w_export_path").set_value(str(target))
    app.checkbox(key="w_export_vocab").set_value(True)
    app.button(key="btn_export_run").click().run()
    assert not app.exception

    vocab = tmp_path / "out" / "vocab.ttl"
    assert vocab.is_file()
    assert app.session_state["elkg_vocab_export_path"] == vocab.resolve()
    # Beside the graph, never merged into it.
    assert "owl:Class" not in target.read_text(encoding="utf-8")


@pytest.mark.rml
def test_no_companion_is_written_unless_ticked(app, mini_csv_path, tmp_path):
    # The user decides what goes beside the graph: nothing is ticked from
    # the start, not even the ontology or the report.
    _walk_to_export(app, mini_csv_path, "standard")
    for key in ("w_export_log", "w_export_vocab", "w_export_report"):
        assert app.checkbox(key=key).value is False, key
    app.text_input(key="w_export_path").set_value(str(tmp_path / "mini.ttl"))
    app.button(key="btn_export_run").click().run()
    assert not app.exception
    assert app.session_state["elkg_vocab_export_path"] is None
    assert not (tmp_path / "vocab.ttl").exists()


@pytest.mark.rml
def test_companion_log_is_optional(app, mini_csv_path, tmp_path):
    _walk_to_export(app, mini_csv_path, "standard")
    target = tmp_path / "mini.ttl"
    app.text_input(key="w_export_path").set_value(str(target))
    app.button(key="btn_export_run").click().run()
    assert not app.exception
    assert app.session_state["elkg_log_export_result"] is None
    assert not (tmp_path / "mini.csv").exists()


def _write_log(path, attribute):
    """A three-event CSV whose only attribute column is named ``attribute``."""
    path.write_text(
        f"case_id,activity,timestamp,{attribute}\n"
        "1,A,2024-01-01 10:00:00,x\n"
        "1,B,2024-01-01 11:00:00,y\n"
        "2,A,2024-01-02 10:00:00,x\n",
        encoding="utf-8",
    )
    return str(path)


def _load_and_map(app, csv_path):
    """Walk steps 1-3 for ``csv_path``, leaving the app on the mapping step."""
    app.text_input(key="w_upload_path").set_value(csv_path)
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    app.button(key="btn_prep_run").click().run()
    app.button(key="btn_next").click().run()
    assert not app.exception


def test_second_log_restores_the_attribute_selection(app, tmp_path):
    """A stale selection must not silently exclude every attribute column."""
    app.run()

    _load_and_map(app, _write_log(tmp_path / "first.csv", "abteilung"))
    assert app.session_state["w_map_attrs"] == ["abteilung"]

    # Back to the start and load a log whose attribute column has another name.
    while app.session_state["elkg_step"] > 1:
        app.button(key="btn_back").click().run()
    _load_and_map(app, _write_log(tmp_path / "second.csv", "sachgebiet"))

    # Before the fix the stale entry was merely dropped, leaving an empty widget
    # that silently excluded the new log's only attribute column.
    assert app.session_state["w_map_attrs"] == ["sachgebiet"]


def test_deselecting_a_column_survives_a_rerun(app, tmp_path):
    """The re-seed must not undo a deliberate choice by the user."""
    app.run()
    _load_and_map(app, _write_log(tmp_path / "log.csv", "abteilung"))

    app.button_group(key="pick_attrs_values").set_value([]).run()
    assert app.session_state["w_map_attrs"] == []
    app.run()  # a plain rerun with unchanged options
    assert app.session_state["w_map_attrs"] == []


def test_every_attribute_column_stays_in_view_and_can_come_back(app, tmp_path):
    """Each column is a button that is on or off, grouped by what it adds: an
    empty one starts off, one left out by mistake comes back with a click,
    and a group of columns that add little goes out or in as a whole."""
    path = tmp_path / "log.csv"
    path.write_text(
        "case_id,activity,timestamp,notes,branch,region,dept\n"
        "1,A,2024-01-01 10:00:00,,north,eu,sales\n"
        "1,B,2024-01-01 11:00:00,,north,eu,legal\n"
        "2,A,2024-01-02 10:00:00,,north,eu,sales\n",
        encoding="utf-8",
    )
    app.run()
    _load_and_map(app, str(path))

    assert app.session_state["w_map_attrs"] == ["branch", "region", "dept"]
    # ordinary columns first, without a heading; those that add little in one
    # group, each with its reason
    values = app.button_group(key="pick_attrs_values")
    little = app.button_group(key="pick_attrs_little")
    assert [o.content for o in values.options] == ["dept (2 values)"]
    assert [o.content for o in little.options] == [
        "branch (always the same)", "region (always the same)", "notes (empty)",
    ]
    assert values.value == ["dept"] and little.value == ["branch", "region"]
    headings = [m.value for m in app.markdown]
    assert "**Add little to the graph** (3)  \nThey cost triples but say nothing about the process." in headings
    assert any(c.value.endswith("3 of 4 columns go into the graph.") for c in app.caption)

    # a click leaves a column out, a second one brings it back
    app.button_group(key="pick_attrs_little").unselect("branch").run()
    assert app.session_state["w_map_attrs"] == ["region", "dept"]
    app.button_group(key="pick_attrs_little").select("branch").run()
    assert app.session_state["w_map_attrs"] == ["branch", "region", "dept"]
    app.button_group(key="pick_attrs_little").select("notes").run()
    assert app.session_state["w_map_attrs"] == ["notes", "branch", "region", "dept"]

    # the group as a whole
    assert app.button(key="btn_attrs_little").label == "Leave all 3 out"
    app.button(key="btn_attrs_little").click().run()
    assert app.session_state["w_map_attrs"] == ["dept"]
    assert app.button(key="btn_attrs_little").label == "Take all 3 in"
    app.button(key="btn_attrs_little").click().run()
    assert app.session_state["w_map_attrs"] == ["notes", "branch", "region", "dept"]


@pytest.mark.rml
def test_the_export_path_follows_the_loaded_log(app, tmp_path):
    """A second log gets its own default path; a typed one stays with its log."""
    app.run()
    _load_and_map(app, _write_log(tmp_path / "first.csv", "abteilung"))
    app.button(key="btn_map_run").click().run()
    app.button(key="btn_next").click().run()
    assert app.text_input(key="w_export_path").value == "exports/first.ttl"

    typed = str(tmp_path / "out" / "mine.ttl")
    app.text_input(key="w_export_path").set_value(typed).run()
    app.button(key="btn_back").click().run()
    app.button(key="btn_next").click().run()
    assert app.text_input(key="w_export_path").value == typed

    # Seeded once per session, the field kept the first log's path, and the
    # second log's graph was written over the first one.
    while app.session_state["elkg_step"] > 1:
        app.button(key="btn_back").click().run()
    _load_and_map(app, _write_log(tmp_path / "second.csv", "sachgebiet"))
    app.button(key="btn_map_run").click().run()
    app.button(key="btn_next").click().run()
    assert not app.exception
    assert app.text_input(key="w_export_path").value == "exports/second.ttl"


# ---------------------------------------------------------------------------
# Preprocessing warnings reach the UI
# ---------------------------------------------------------------------------
def _warning_texts(app) -> str:
    return "\n".join(w.value for w in app.warning)


def test_epoch_timestamps_are_read_without_asking(app, tmp_path):
    """Only seconds put these numbers between 1990 and 2100: certain, so the
    section says so, asks nothing, and the run does not warn."""
    path = tmp_path / "epoch.csv"
    path.write_text(
        "case_id,activity,timestamp\n"
        "1,A,1700000000\n"
        "1,B,1700003600\n"
        "2,A,1700100000\n",
        encoding="utf-8",
    )
    app.run()
    app.text_input(key="w_upload_path").set_value(str(path))
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    assert "Read as Unix time in seconds" in _check_text(app, "Timestamps")
    assert not [box for box in app.selectbox if box.key == "w_prep_epoch_unit"]
    assert not [box for box in app.selectbox if box.key == "w_prep_assume_tz"]  # Unix time is UTC
    app.button(key="btn_prep_run").click().run()
    assert not app.exception

    prep = app.session_state["elkg_prep_result"]
    assert prep.df["time:timestamp"].iloc[0].year == 2023
    assert _warning_texts(app) == ""


def test_the_unit_is_asked_when_no_unit_fits(app, tmp_path):
    """Unix seconds from 1982: before 1990, so no unit is plausible."""
    path = tmp_path / "epoch.csv"
    path.write_text(
        "case_id,activity,timestamp\n1,A,400000000\n1,B,400003600\n",
        encoding="utf-8",
    )
    app.run()
    app.text_input(key="w_upload_path").set_value(str(path))
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    unit = app.selectbox(key="w_prep_epoch_unit")
    assert unit.value == "s"
    unit.set_value("s").run()
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    assert app.session_state["elkg_prep_result"].df["time:timestamp"].iloc[0].year == 1982


def _open_preprocessing(app, path) -> None:
    app.run()
    app.text_input(key="w_upload_path").set_value(str(path))
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()


#: The checks of step 2: their name in the code, and their tab.
_CHECKS = {
    "timestamp": "Timestamps",
    "filter": "Filters",
    "labels": "Activity names",
    "cleaning": "Duplicates & missing values",
}

#: What a check asks of the user, by the icon its tab starts with.
_KINDS = {":material/help:": "answer", ":material/tune:": "choice", ":material/check_circle:": "note"}


def _check_tab(app, name: str):
    """The tab of a check in step 2, by its name (``Filters``)."""
    return next(t for t in app.tabs if re.sub(r"^:material/[a-z_]+: ", "", t.label) == name)


def _check_text(app, name: str) -> str:
    """What the tab of a check says: its sentences and captions."""
    tab = _check_tab(app, name)
    return "\n".join([m.value for m in tab.markdown] + [c.value for c in tab.caption])


def _row_kind(app, name: str) -> str:
    """``answer``, ``choice`` or ``note``: what the check ``name`` asks, by its icon."""
    return _KINDS[_check_tab(app, _CHECKS[name]).label.split(" ", 1)[0]]


def _first_tab(app) -> int:
    """The tab of the checks the page opens with (``default=`` of ``st.tabs``)."""
    found = []

    def walk(node):
        for child in getattr(node, "children", {}).values():
            proto = getattr(child, "proto", None)
            try:  # only a block proto has the field
                tabs = proto.HasField("tab_container")
            except (AttributeError, ValueError):
                tabs = False
            if tabs:
                found.append(proto.tab_container.default_tab_index)
            walk(child)

    walk(app._tree)
    (index,) = found
    return index


def test_a_decided_date_order_is_shown_not_asked(app, tmp_path):
    """BPI 2014's shape: the first date is ambiguous, a later one is not."""
    path = tmp_path / "german.csv"
    path.write_text(
        "case_id,activity,timestamp\n1,A,07-01-2013 08:17\n1,B,25-01-2013 09:00\n",
        encoding="utf-8",
    )
    _open_preprocessing(app, path)
    assert "so all dates are read day first" in _check_text(app, "Timestamps")
    assert not app.radio  # nothing to decide, so nothing to click
    assert not [box for box in app.checkbox if "Datumsformat" in box.label]
    # The one question the values never answer: where the clock times are from.
    # UTC is a sound default, so it is offered quietly, in a grey row.
    assert app.selectbox(key="w_prep_assume_tz").value == "UTC"
    assert _row_kind(app, "timestamp") == "note"
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    timestamps = app.session_state["elkg_prep_result"].df["time:timestamp"]
    assert timestamps.iloc[0].day == 7 and timestamps.iloc[0].month == 1


def test_an_undecidable_date_order_is_asked(app, tmp_path):
    path = tmp_path / "ambiguous.csv"
    path.write_text(
        "case_id,activity,timestamp\n1,A,05.01.2024 10:00\n1,B,06.02.2024 11:00\n",
        encoding="utf-8",
    )
    _open_preprocessing(app, path)
    assert _row_kind(app, "timestamp") == "answer"  # a question, in amber
    choice = app.radio(key="w_prep_dayfirst")
    assert choice.value is True  # day first unless the user says otherwise
    choice.set_value(False).run()
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    result = app.session_state["elkg_prep_result"]
    assert result.df["time:timestamp"].iloc[0].month == 5  # 1 May, as chosen
    assert result.warnings == []  # the user answered, no need to warn


def test_a_time_zone_is_asked_only_for_clock_times_without_one(app, tmp_path):
    naive = tmp_path / "naive.csv"
    naive.write_text(
        "case_id,activity,timestamp\n1,A,2024-01-05 10:00\n1,B,2024-01-05 11:00\n",
        encoding="utf-8",
    )
    _open_preprocessing(app, naive)
    app.selectbox(key="w_prep_assume_tz").set_value("Europe/Berlin").run()
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    first = app.session_state["elkg_prep_result"].df["time:timestamp"].iloc[0]
    assert first == pd.Timestamp("2024-01-05 09:00", tz="UTC")


def test_clock_times_with_a_time_zone_ask_nothing(app, tmp_path):
    aware = tmp_path / "aware.csv"
    aware.write_text(
        "case_id,activity,timestamp\n"
        "1,A,2024-01-05T10:00:00+01:00\n1,B,2024-01-05T11:00:00+01:00\n",
        encoding="utf-8",
    )
    _open_preprocessing(app, aware)
    assert "They start with the year" in _check_text(app, "Timestamps")
    assert not [box for box in app.selectbox if box.key == "w_prep_assume_tz"]


def _filter_log(path, activities, lifecycle=None):
    """Two cases over the given activities, optionally with a lifecycle column."""
    header = "case_id,activity,timestamp" + (",lifecycle:transition" if lifecycle else "")
    rows = [header]
    for case in (1, 2):
        for i, activity in enumerate(activities):
            row = f"{case},{activity},2024-01-0{case} 1{i}:00"
            if lifecycle:
                row += f",{lifecycle[i]}"
            rows.append(row)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_a_log_without_anything_to_filter_says_so(app, tmp_path):
    _open_preprocessing(app, _filter_log(tmp_path / "plain.csv", ["A", "B", "C"]))
    section = _check_tab(app, "Filters")
    assert "so all events stay" in _check_text(app, "Filters")
    assert not section.checkbox and not section.multiselect and not section.number_input


def test_the_lifecycle_filter_keeps_one_event_per_execution(app, tmp_path):
    path = _filter_log(
        tmp_path / "lifecycle.csv", ["A", "A", "B", "B"], ["start", "complete", "start", "complete"]
    )
    _open_preprocessing(app, path)
    assert _row_kind(app, "filter") == "choice"
    app.checkbox(key="w_prep_lifecycle_complete").check().run()
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    result = app.session_state["elkg_prep_result"]
    assert result.report_after.n_events == 4  # of 8
    assert any("Kept only the lifecycle complete" in a for a in result.actions_log)


def test_the_column_roles_carry_the_icons_of_the_checks(app, tmp_path):
    """A role the tool could not fill asks, the empty resource is optional."""
    path = tmp_path / "unnamed_case.csv"
    path.write_text(
        "Application No,Activity,Time\nA-1,Submit,2024-02-06 09:30\nA-1,Accept,2024-02-06 10:30\n",
        encoding="utf-8",
    )
    _open_preprocessing(app, path)

    def icon(name: str) -> str:
        (line,) = [m.value for m in app.markdown if m.value.endswith(f" {name}")]
        return _KINDS[line.split(" ", 1)[0]]

    assert icon("Case ID column") == "answer"
    assert icon("Activity column") == icon("Timestamp column") == "note"
    assert icon("Resource column (optional)") == "choice"
    app.selectbox(key="w_prep_case").set_value("Application No").run()
    assert icon("Case ID column") == "note"
    # The icon stands above the box: the box's label, which is also its
    # accessible name, stays plain.
    assert app.selectbox(key="w_prep_case").label == "Case ID column"


def test_each_check_is_a_tab_with_its_icon_and_the_first_choice_is_shown(app, tmp_path):
    path = _filter_log(
        tmp_path / "lifecycle.csv", ["A", "A", "B"], ["start", "complete", "complete"]
    )
    _open_preprocessing(app, path)
    tabs = {re.sub(r"^:material/[a-z_]+: ", "", t.label): t for t in app.tabs}
    assert list(tabs) == list(_CHECKS.values())
    icons = {name: t.label.split(" ", 1)[0] for name, t in tabs.items()}
    assert icons["Filters"] == ":material/tune:"
    assert icons["Timestamps"] == icons["Activity names"] == ":material/check_circle:"
    assert _first_tab(app) == 1  # no question, so the first choice: Filters
    assert "please answer" in "\n".join(m.value for m in app.markdown)
    # One sentence per check, or per finding under its icon and title; what a
    # setting means sits in the tooltip of its control.
    for name, tab in tabs.items():
        sentences = [m.value for m in tab.markdown if not m.value.startswith(":material/")]
        assert len(sentences) == 1, name
        # Every finding stands under its icon and title, so a statement does
        # not read like a choice.
        assert any(m.value.startswith(":material/") for m in tab.markdown), name
        assert "**" not in sentences[0], name
    assert tabs["Filters"].markdown[0].value.startswith("Optional: keep only part of the log.")
    lifecycle = tabs["Filters"].checkbox[0]
    assert lifecycle.label == "Keep only complete events (4 of 6 events)"
    assert "one event per execution" in lifecycle.help


def test_a_subprocess_can_be_chosen_from_the_prefixes_found(app, tmp_path):
    path = _filter_log(tmp_path / "subprocesses.csv", ["A_Submit", "A_Accept", "W_Fix", "W_Call"])
    _open_preprocessing(app, path)
    assert _row_kind(app, "filter") == "choice"
    prefixes = app.multiselect(key="w_prep_prefixes")
    assert prefixes.options == ["A_ (2 activities, 4 events)", "W_ (2 activities, 4 events)"]
    prefixes.set_value(["W_"]).run()
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    kept = app.session_state["elkg_prep_result"].df["concept:name"]
    assert set(kept) == {"W_Fix", "W_Call"}


def _pattern_expander(app):
    return next(e for e in _check_tab(app, "Filters").expander if "regular expression" in e.label)


def test_a_regular_expression_is_offered_quietly_for_every_log(app, tmp_path):
    """Folded away, optional, and the tab still says there is nothing to do."""
    _open_preprocessing(app, _filter_log(tmp_path / "plain.csv", ["A", "B", "C"]))
    assert _row_kind(app, "filter") == "note"
    expander = _pattern_expander(app)
    assert expander.label == "Choose activities by a regular expression (optional)"
    assert expander.proto.expanded is False
    assert app.text_input(key="w_prep_act_pattern").value == ""


def test_a_regular_expression_replaces_the_subprocesses(app, tmp_path):
    path = _filter_log(tmp_path / "subprocesses.csv", ["A_Submit", "A_Accept", "W_Fix", "W_Call"])
    _open_preprocessing(app, path)
    assert _pattern_expander(app).label.startswith("Or choose activities")
    app.text_input(key="w_prep_act_pattern").set_value("(A_|W_F).*").run()
    assert app.multiselect(key="w_prep_prefixes").disabled is True
    assert _row_kind(app, "filter") == "choice"
    assert r"Keeps 3 of 4 activities (6 of 8 events): A\_Submit, A\_Accept, W\_Fix." in _check_text(
        app, "Filters"
    )
    assert r"Leaves out: W\_Call." in _check_text(app, "Filters")
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    result = app.session_state["elkg_prep_result"]
    assert set(result.df["concept:name"]) == {"A_Submit", "A_Accept", "W_Fix"}
    assert any("whose name matches '(A_|W_F).*'" in a for a in result.actions_log)


def test_an_invalid_regular_expression_stops_the_run(app, tmp_path):
    _open_preprocessing(app, _filter_log(tmp_path / "plain.csv", ["A", "B", "C"]))
    app.text_input(key="w_prep_act_pattern").set_value("(A").run()
    assert any("not a valid regular expression" in e.value for e in app.error)
    assert app.button(key="btn_prep_run").disabled is True
    assert "Please correct the regular expression under Filters first." in [c.value for c in app.caption]
    app.text_input(key="w_prep_act_pattern").set_value("Z.*").run()
    assert any("No activity matches" in w.value for w in app.warning)
    assert app.button(key="btn_prep_run").disabled is False


def test_the_regular_expression_does_not_carry_over_to_the_next_log(app, tmp_path):
    _open_preprocessing(app, _filter_log(tmp_path / "first.csv", ["A", "B"]))
    app.text_input(key="w_prep_act_pattern").set_value("A").run()
    app.button(key="btn_step_1").click().run()
    app.text_input(key="w_upload_path").set_value(str(_filter_log(tmp_path / "second.csv", ["C", "D"])))
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    assert app.text_input(key="w_prep_act_pattern").value == ""


def test_answers_do_not_carry_over_to_the_next_log(app, tmp_path):
    """A choice made in a closed section must not quietly apply to another log."""
    first = _filter_log(tmp_path / "first.csv", ["A", "A"], ["start", "complete"])
    _open_preprocessing(app, first)
    app.checkbox(key="w_prep_lifecycle_complete").check().run()
    app.selectbox(key="w_prep_assume_tz").set_value("Europe/Berlin").run()

    second = _filter_log(tmp_path / "second.csv", ["B", "B"], ["start", "complete"])
    app.button(key="btn_step_1").click().run()
    app.text_input(key="w_upload_path").set_value(str(second))
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    assert app.checkbox(key="w_prep_lifecycle_complete").value is False
    assert app.selectbox(key="w_prep_assume_tz").value == "UTC"


def test_one_spelling_per_activity_needs_nothing(app, tmp_path):
    _open_preprocessing(app, _filter_log(tmp_path / "plain.csv", ["A", "B"]))
    section = _check_tab(app, "Activity names")
    assert "Every activity is written one way only." in _check_text(app, "Activity names")
    assert not section.checkbox


def test_blank_variants_are_merged_and_shown(app, tmp_path):
    path = _filter_log(tmp_path / "blanks.csv", ["Loan  received", "Loan received", "Approve"])
    _open_preprocessing(app, path)
    section = _check_tab(app, "Activity names")
    assert "1 activity written with extra spaces, merged" in _check_text(app, "Activity names")
    assert not section.checkbox  # certain, so nothing to decide
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    assert set(app.session_state["elkg_prep_result"].df["concept:name"]) == {"Loan received", "Approve"}


def test_case_variants_are_merged_only_when_asked(app, tmp_path):
    path = _filter_log(tmp_path / "case.csv", ["overheid", "overheid", "Overheid"])
    _open_preprocessing(app, path)
    assert "written in upper and lower case, which the data cannot decide. Tick each that is one activity:" in _check_text(app, "Activity names")
    app.button(key="btn_prep_run").click().run()
    result = app.session_state["elkg_prep_result"]
    assert set(result.df["concept:name"]) == {"overheid", "Overheid"}
    assert result.warnings == []  # the user saw the question and left it

    app.checkbox(key="w_prep_merge_case__0").check().run()
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    assert set(app.session_state["elkg_prep_result"].df["concept:name"]) == {"overheid"}


def test_each_case_variant_is_a_decision_of_its_own(app, tmp_path):
    path = _filter_log(tmp_path / "case.csv", ["overheid", "overheid", "Overheid", "Zorg", "zorg"])
    _open_preprocessing(app, path)
    boxes = _check_tab(app, "Activity names").checkbox
    assert [b.label for b in boxes] == [
        "'overheid' (4), 'Overheid' (2) → 'overheid'",
        "'Zorg' (2), 'zorg' (2) → 'Zorg'",
    ]
    app.checkbox(key="w_prep_merge_case__1").check().run()
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    result = app.session_state["elkg_prep_result"]
    assert set(result.df["concept:name"]) == {"overheid", "Overheid", "Zorg"}
    assert result.warnings == []
    assert app.session_state["elkg_prep_config"].merge_case_variants == ("Zorg",)

    # another log forgets the ticks
    other = _filter_log(tmp_path / "other.csv", ["Zorg", "zorg"])
    app.button(key="btn_step_1").click().run()
    app.text_input(key="w_upload_path").set_value(str(other))
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    assert not app.exception
    assert "w_prep_merge_case__1" not in app.session_state
    assert app.checkbox(key="w_prep_merge_case__0").value is False


def _cleaning_log(path, rows):
    """``case,activity,timestamp,resource`` rows written as CSV."""
    lines = ["case_id,activity,timestamp,resource"] + [",".join(row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


_REPEATED = [
    ["1", "Record Service Entry Sheet", "2018-06-29 05:19", "user_1"],
    ["1", "Record Service Entry Sheet", "2018-06-29 05:19", "user_1"],
    ["1", "Clear Invoice", "2018-07-05 12:13", "user_2"],
    ["2", "Clear Invoice", "2018-07-06 09:00", "user_2"],
]


def test_a_log_without_duplicates_or_gaps_says_so(app, tmp_path):
    _open_preprocessing(app, _filter_log(tmp_path / "plain.csv", ["A", "B", "C"]))
    section = _check_tab(app, "Duplicates & missing values")
    assert "No duplicates and no placeholders" in _check_text(
        app, "Duplicates & missing values"
    )
    assert not section.checkbox


def test_duplicates_are_kept_unless_asked(app, tmp_path):
    """BPI 2019: repeats in one minute are, as a rule, events of their own."""
    _open_preprocessing(app, _cleaning_log(tmp_path / "repeated.csv", _REPEATED))
    assert _row_kind(app, "cleaning") == "choice"
    assert "equals another event of the same case in every column" in _check_text(
        app, "Duplicates & missing values"
    )
    # The precision hint sits in the tooltip of the checkbox, not in the sentence.
    assert "only precise to the minute" in app.checkbox(key="w_prep_dropdups").help
    assert app.checkbox(key="w_prep_dropdups").value is False
    app.button(key="btn_prep_run").click().run()
    result = app.session_state["elkg_prep_result"]
    assert result.report_after.n_events == 4
    assert result.warnings == []  # the user saw the finding and left it

    app.checkbox(key="w_prep_dropdups").check().run()
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    assert app.session_state["elkg_prep_result"].report_after.n_events == 3


def test_the_result_says_why_the_events_went_down(app, tmp_path):
    """An event without an activity is removed without asking: the tab says so
    in a block of its own, and the result names it under the figures."""
    rows = [
        ["1", "A", "2024-01-01 10:00", "Ann"],
        ["1", "", "2024-01-01 11:00", "Ann"],
        ["1", "B", "2024-01-01 12:00", "Ann"],
        ["2", "A", "2024-01-02 10:00", "Ben"],
    ]
    _open_preprocessing(app, _cleaning_log(tmp_path / "gap.csv", rows))
    assert "Removed without asking" in _check_text(app, "Duplicates & missing values")
    app.button(key="btn_prep_run").click().run()
    texts = [m.value for m in app.markdown]
    assert "**Why the figures changed**" in texts
    assert any("1 event without an activity was removed" in t for t in texts)


def test_resource_placeholders_are_missing_unless_kept(app, tmp_path):
    """BPI 2019 writes 'NONE' where no user was involved."""
    rows = [
        ["1", "A", "2024-01-01 10:00", "NONE"],
        ["1", "B", "2024-01-01 11:00", "Ann"],
        ["2", "A", "2024-01-02 10:00", "NONE"],
    ]
    _open_preprocessing(app, _cleaning_log(tmp_path / "none.csv", rows))
    assert "the resource is a placeholder: 'NONE' (2)" in _check_text(app, "Duplicates & missing values")
    app.button(key="btn_prep_run").click().run()
    result = app.session_state["elkg_prep_result"]
    assert result.df["org:resource"].isna().sum() == 2
    assert result.warnings == []

    app.checkbox(key="w_prep_resource_placeholders").uncheck().run()
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    assert set(app.session_state["elkg_prep_result"].df["org:resource"]) == {"NONE", "Ann"}


def test_the_duplicate_answer_does_not_carry_over_to_the_next_log(app, tmp_path):
    _open_preprocessing(app, _cleaning_log(tmp_path / "first.csv", _REPEATED))
    app.checkbox(key="w_prep_dropdups").check().run()

    second = _cleaning_log(tmp_path / "second.csv", _REPEATED[::-1])
    app.button(key="btn_step_1").click().run()
    app.text_input(key="w_upload_path").set_value(str(second))
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    assert app.checkbox(key="w_prep_dropdups").value is False


def test_several_timestamp_columns_are_pointed_out(app, tmp_path):
    path = tmp_path / "interval.csv"
    path.write_text(
        "case_id,activity,Start Timestamp,Complete Timestamp\n"
        "1,A,2024-01-01 10:00:00,2024-01-01 10:30:00\n"
        "1,B,2024-01-01 11:00:00,2024-01-01 11:30:00\n",
        encoding="utf-8",
    )
    app.run()
    app.text_input(key="w_upload_path").set_value(str(path))
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    assert not app.exception

    assert app.selectbox(key="w_prep_timestamp").value == "Complete Timestamp"
    infos = "\n".join(i.value for i in app.info)
    assert "several timestamp columns" in infos
    assert "Start Timestamp" in infos


def test_a_clean_log_shows_no_preprocessing_warnings(app, tmp_path):
    # Deliberately spotless: mini_csv_path carries an unparsable timestamp and
    # therefore *should* warn about the drop rate.
    path = tmp_path / "clean.csv"
    path.write_text(
        "case_id,activity,timestamp\n"
        "1,A,2024-01-01 10:00:00\n"
        "1,B,2024-01-01 11:00:00\n"
        "2,A,2024-01-02 10:00:00\n"
        "2,B,2024-01-02 11:00:00\n",
        encoding="utf-8",
    )
    app.run()
    app.text_input(key="w_upload_path").set_value(str(path))
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    assert app.session_state["elkg_prep_result"].warnings == []
    assert _warning_texts(app) == ""


def test_swapped_case_id_and_resource_are_pointed_out(app, tmp_path):
    """The mistake from the GUI test: case id and resource assigned the wrong way."""
    rows = ["case_id,activity,timestamp,resource"]
    for case in range(30):
        rows.append(f"{case},A,2024-01-01 10:{case:02d}:00,{'ab'[case % 2]}")
        rows.append(f"{case},B,2024-01-01 11:{case:02d}:00,{'ab'[case % 2]}")
    path = tmp_path / "swapped.csv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    app.run()
    app.text_input(key="w_upload_path").set_value(str(path))
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    app.selectbox(key="w_prep_case").set_value("resource")
    app.selectbox(key="w_prep_resource").set_value("case_id").run()
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    assert "Case ID and resource are probably swapped" in _warning_texts(app)


def test_an_activity_column_of_numbers_is_pointed_out(app, tmp_path):
    """Detection skips such a column; picked by hand, the result says what is wrong."""
    rows = ["case_id,step_no,activity,timestamp"]
    for event in range(60):
        rows.append(f"{event // 6},{100000 + event},{'AB'[event % 2]},2024-01-01 10:{event:02d}:00")
    path = tmp_path / "numbers.csv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    app.run()
    app.text_input(key="w_upload_path").set_value(str(path))
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    assert app.selectbox(key="w_prep_activity").value == "activity"
    app.selectbox(key="w_prep_activity").set_value("step_no").run()
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    assert "60 different activities in 60 events" in _warning_texts(app)


def test_events_sharing_a_timestamp_are_named_below_the_figures(app, tmp_path):
    """A fact about the order, not a warning: nothing to choose."""
    path = tmp_path / "ties.csv"
    path.write_text(
        "case_id,activity,timestamp\n"
        "1,A,2024-01-01 10:00:00\n1,B,2024-01-01 10:00:00\n1,C,2024-01-01 11:00:00\n"
        "2,A,2024-01-02 09:00:00\n2,C,2024-01-02 09:30:00\n",
        encoding="utf-8",
    )
    _load_and_preprocess(app, str(path))
    glance = _glance(app)
    assert "<th>Events with the same case and timestamp</th><td>40.0% of the events (2 in 1 case) share case" in glance
    assert _warning_texts(app) == ""


# ---------------------------------------------------------------------------
# Estimate, Turtle preview, restart
# ---------------------------------------------------------------------------
def test_a_run_that_fits_states_no_estimate(app, mini_csv_path):
    """A small log runs without a word about its cost: the preset bar names the
    size, and a warning comes only when the log is large for the computer."""
    app.run()
    app.text_input(key="w_upload_path").set_value(mini_csv_path)
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    app.button(key="btn_prep_run").click().run()
    app.button(key="btn_next").click().run()
    assert app.session_state["elkg_map_result"] is None  # nothing has run yet

    captions = "\n".join(c.value for c in app.caption)
    assert "Estimate" not in captions and "memory at most" not in captions
    # (the tiny log has a warning of its own, about its data)
    assert not any("memory" in w.value or "several minutes" in w.value for w in app.warning)


@pytest.mark.rml
def test_the_mapping_result_has_no_second_turtle_excerpt(app, mini_csv_path):
    """The case as Turtle stands under the preview; the result does not repeat it."""
    app.run()
    app.text_input(key="w_upload_path").set_value(mini_csv_path)
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    app.button(key="btn_prep_run").click().run()
    app.button(key="btn_next").click().run()
    app.button(key="btn_map_run").click().run()
    assert not app.exception

    assert app.session_state["elkg_map_result"] is not None
    assert not [e for e in app.expander if e.label == "Example: one case as Turtle"]


# ---------------------------------------------------------------------------
# The mapping is shown, never edited; its effect is previewed on one case
# ---------------------------------------------------------------------------
def _to_mapping_step(app, csv_path):
    app.run()
    app.text_input(key="w_upload_path").set_value(csv_path)
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    app.button(key="btn_prep_run").click().run()
    app.button(key="btn_next").click().run()
    assert not app.exception
    assert app.session_state["elkg_step"] == 3


def test_the_yarrrml_can_be_read_but_not_edited(app, mini_csv_path, monkeypatch):
    # Without tools, so this holds wherever the tests run.
    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    _to_mapping_step(app, mini_csv_path)

    assert len(app.text_area) == 0
    yarrrml = [block.value for block in app.code if block.proto.language == "yaml"]
    assert yarrrml and "mappings:" in yarrrml[0]


def test_without_tools_the_preview_says_how_to_install_them(app, mini_csv_path, monkeypatch):
    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    _to_mapping_step(app, mini_csv_path)

    # The schema drawing needs no tools; only the example case does.
    assert len(app.get("graphviz_chart")) == 3  # no preview
    assert "digraph schema" in _chart(app, "schema")
    hint = "\n".join(info.value for info in app.info)
    # Started by double-click, there is no `python` with the tool's packages:
    # the way that works is starting again, which installs them.
    assert "start.command" in hint and "start again" in hint
    assert "python -m elkg setup" in hint


def test_a_failure_of_the_run_reaches_the_page(app, mini_csv_path, monkeypatch):
    # The run has a thread of its own (so the bar can count down); what it
    # raises must still end up on the page, not in the thread.
    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    _to_mapping_step(app, mini_csv_path)
    app.button(key="btn_map_run").click().run()
    assert not app.exception
    assert any("The mapping failed" in error.value for error in app.error)
    assert app.session_state["elkg_map_result"] is None
    # The run ended by itself: its thread is done, the stop button gone, and
    # nothing says it was stopped.
    assert not app.session_state["elkg_map_worker"].is_alive()
    assert not app.session_state["elkg_map_stopped"]
    assert "btn_map_stop" not in [button.key for button in app.button]


def test_a_stopped_run_is_stopped_and_said_until_the_next_run(app, mini_csv_path, monkeypatch):
    # A click during a run (on its stop button or anywhere else) gives a new
    # page while the run is still registered: that page stops it and says so.
    import threading

    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    _to_mapping_step(app, mini_csv_path)
    stop = threading.Event()
    app.session_state["elkg_map_run"] = (threading.Thread(target=lambda: None), stop)
    app.run()
    assert stop.is_set()
    assert app.session_state["elkg_map_run"] is None
    note = (
        "The run was stopped, nothing was kept. For a large log, “Straight into "
        "a file” under “Where the graph goes” needs far less memory and is a "
        "little faster."
    )
    assert [info.value for info in app.info if "stopped" in info.value] == [note]
    app.run()  # still true on the next page
    assert [info.value for info in app.info if "stopped" in info.value] == [note]
    app.button(key="btn_map_run").click().run()  # a new run ends the note
    assert not [info for info in app.info if "stopped" in info.value]


def test_the_attribute_list_says_when_there_is_nothing_in_it(app, mini_csv_path, raw_csv_df, tmp_path, monkeypatch):
    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    _to_mapping_step(app, mini_csv_path)  # only the four role columns
    assert "The log has no further columns." in [c.value for c in app.caption]
    assert not app.button_group

    with_attribute = tmp_path / "with_attribute.csv"
    raw_csv_df.assign(department=["x", "y", "x", "y", "x"]).to_csv(with_attribute, index=False)
    second = AppTest.from_file(APP, default_timeout=TIMEOUT)
    _to_mapping_step(second, str(with_attribute))
    # only ordinary columns: no heading and no second group
    assert not [m.value for m in second.markdown if m.value.startswith("**Add little")]
    assert [g.key for g in second.button_group] == ["pick_attrs_values"]
    second.button_group(key="pick_attrs_values").set_value([]).run()
    assert not second.exception
    assert any(c.value.endswith("0 of 1 column go into the graph.") for c in second.caption)


def test_a_preset_sets_every_switch_and_a_switch_makes_it_custom(app, mini_csv_path, monkeypatch):
    # Without tools, so this holds wherever the tests run.
    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    _to_mapping_step(app, mini_csv_path)
    assert app.radio(key="w_map_preset").value == "full"
    assert app.session_state["w_map_back_edge"] is True
    # under the bar: what the preset holds, and how much it adds on this log
    assert [m for m in app.markdown if m.value.startswith("Full: Standard, plus each timestamp")]

    app.radio(key="w_map_preset").set_value("minimal").run()
    assert not app.exception
    assert app.session_state["w_map_back_edge"] is False
    assert app.session_state["w_map_timestamp"] == "literal"
    assert app.radio(key="w_map_timestamp").value == "literal"
    # the schema drawing follows: a literal timestamp, the back edge left out
    schema = _chart(app, "schema")
    assert "elkg:timestampValue" in schema and "elkg:hasCase" not in schema
    assert [c for c in app.caption if c.value.startswith("Not in this graph:") and "elkg:hasCase" in c.value]

    assert [m for m in app.markdown if m.value.startswith("Minimal: cases and their events")]

    app.checkbox(key="w_map_back_edge").set_value(True).run()
    assert not app.exception
    assert app.radio(key="w_map_preset").value == "custom"
    assert [m for m in app.markdown if m.value.startswith("Custom: your own mix")]
    assert "elkg:hasCase" in _chart(app, "schema")

    # switches that equal a preset again show that preset
    app.checkbox(key="w_map_back_edge").set_value(False).run()
    assert app.radio(key="w_map_preset").value == "minimal"


def test_a_node_per_event_can_be_chosen_for_each_value(app, mini_csv_path, monkeypatch):
    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    _to_mapping_step(app, mini_csv_path)
    for kind in ("activity", "resource", "timestamp", "attributes"):
        assert app.radio(key=f"w_map_{kind}").options == ["Literal", "Per value", "Per event"]
    app.radio(key="w_map_resource").set_value("event").run()
    assert not app.exception
    assert app.radio(key="w_map_preset").value == "custom"
    schema = _chart(app, "schema")
    (box,) = [line for line in schema.splitlines() if line.startswith("  resource [")]
    assert "one per event" in box and "filled" in box


def test_a_chain_needs_a_node_and_comes_back_with_it(app, mini_csv_path, monkeypatch):
    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    _to_mapping_step(app, mini_csv_path)
    assert app.session_state["w_map_resource_chain"] is True
    app.radio(key="w_map_resource").set_value("literal").run()
    assert not app.exception
    # the switch is replaced by a disabled, empty one; the choice is kept
    off = app.checkbox(key="off_w_map_resource_chain")
    assert off.disabled and off.value is False
    assert app.session_state["w_map_resource_chain"] is True
    # why, in the label itself rather than only in the tooltip
    assert "Not available with “Literal”" in off.label and "cannot be linked" in off.label
    # the tooltip says how to unlock it, then what the chain would add
    assert off.help.startswith("Locked while resources are stored as “Literal”")
    assert "choose “Per value” or “Per event”" in off.help and "who worked after whom" in off.help
    # per event the switch stays, on, and says what it links there
    app.radio(key="w_map_resource").set_value("event").run()
    switch = app.checkbox(key="w_map_resource_chain")
    assert not switch.disabled and switch.value is True
    assert "resource → resource of the next event" in switch.label
    assert app.radio(key="w_map_preset").value == "custom"
    app.radio(key="w_map_resource").set_value("node").run()
    assert not app.checkbox(key="w_map_resource_chain").disabled
    assert app.checkbox(key="w_map_resource_chain").value is True
    assert app.radio(key="w_map_preset").value == "full"


def test_chains_across_cases_colour_the_pictures(app, mini_csv_path, monkeypatch):
    from elkg.export.report import _ACROSS_COLOUR

    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    _to_mapping_step(app, mini_csv_path)
    assert app.checkbox(key="w_map_across_cases").value is False
    assert _ACROSS_COLOUR not in _chart(app, "schema")
    assert _ACROSS_COLOUR not in _chart(app, "connections")
    app.checkbox(key="w_map_across_cases").set_value(True).run()
    assert not app.exception
    assert app.radio(key="w_map_preset").value == "custom"
    assert _ACROSS_COLOUR in _chart(app, "schema") and _ACROSS_COLOUR in _chart(app, "connections")
    assert "also across cases" in _chart(app, "schema")


@pytest.mark.rml
def test_the_preview_follows_the_building_blocks(app, mini_csv_path):
    _to_mapping_step(app, mini_csv_path)
    full = _chart(app, "case")
    assert "elkg:hasTimestamp" in full

    app.radio(key="w_map_preset").set_value("minimal").run()
    assert not app.exception
    minimal = _chart(app, "case")
    # The same timestamp, as a literal instead of a node of its own.
    assert "elkg:timestampValue" in minimal and "elkg:hasTimestamp" not in minimal

    # One switch back up: the timestamp node returns, and the mix is custom.
    app.radio(key="w_map_timestamp").set_value("node").run()
    app.checkbox(key="w_map_timestamp_chain").check().run()
    assert not app.exception
    assert "elkg:hasTimestamp" in _chart(app, "case")
    assert app.radio(key="w_map_preset").value == "custom"
    # Nothing was mapped for real: the preview runs on its own.
    assert app.session_state["elkg_map_result"] is None


@pytest.mark.rml
def test_the_preview_case_can_be_chosen(app, mini_csv_path):
    _to_mapping_step(app, mini_csv_path)
    options = app.selectbox(key="w_map_preview_case").options
    assert len(options) == 2  # case 1 (A, B) and case 2 (A, C) are two variants

    app.selectbox(key="w_map_preview_case").set_value(2).run()
    assert not app.exception
    assert "case/2" in _chart(app, "case")


# ---------------------------------------------------------------------------
# Earlier steps stay in reach: the step bar jumps, the sidebar summarises
# ---------------------------------------------------------------------------
def _load_and_preprocess(app, csv_path):
    app.run()
    app.text_input(key="w_upload_path").set_value(csv_path)
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    app.button(key="btn_prep_run").click().run()
    assert not app.exception


def test_the_preprocessing_result_leads_with_what_changed(app, mini_csv_path):
    """Key figures and the log at a glance in view, marked as information;
    what was done, the full before/after report and the data folded."""
    _load_and_preprocess(app, mini_csv_path)
    texts = "\n".join(m.value for m in app.markdown)
    assert "Result" in texts and "for information" not in texts
    assert "The log at a glance" in texts
    assert "<th>Cases start with</th>" in _glance(app)
    (done,) = [e for e in app.expander if e.label.startswith("What the preprocessing did (")]
    assert "without case, activity or timestamp" in "\n".join(m.value for m in done.markdown)
    labels = [expander.label for expander in app.expander]
    assert "All figures, before and after preprocessing" in labels
    assert "Preview: the first 50 rows" in labels


def test_the_step_bar_locks_only_steps_without_input(app, mini_csv_path):
    app.run()
    assert [app.button(key=f"btn_step_{step}").disabled for step in (1, 2, 3, 4)] == [
        False,
        True,
        True,
        True,
    ]
    _load_and_preprocess(app, mini_csv_path)
    assert [app.button(key=f"btn_step_{step}").disabled for step in (1, 2, 3, 4)] == [
        False,
        False,
        False,
        True,
    ]


def test_the_step_bar_jumps_back_and_forth_without_losing_results(app, mini_csv_path):
    _load_and_preprocess(app, mini_csv_path)
    app.button(key="btn_next").click().run()
    assert app.session_state["elkg_step"] == 3
    prep = app.session_state["elkg_prep_result"]

    app.button(key="btn_step_1").click().run()
    assert not app.exception
    assert app.session_state["elkg_step"] == 1
    assert app.session_state["elkg_prep_result"] is prep

    app.button(key="btn_step_3").click().run()
    assert app.session_state["elkg_step"] == 3
    assert app.session_state["elkg_prep_result"] is prep


def _sidebar_captions(app) -> list[str]:
    """The line under each step in the sidebar list, without break opportunities."""
    return [c.value.replace(logic.BREAK_OPPORTUNITY, "") for c in app.sidebar.caption]


def test_the_sidebar_keeps_the_preprocessing_result_in_reach(app, mini_csv_path):
    _load_and_preprocess(app, mini_csv_path)
    app.button(key="btn_step_1").click().run()

    captions = _sidebar_captions(app)
    assert captions[0].startswith("mini_log.csv")
    # mini_log.csv has one unparsable timestamp: 4 events left, one warning.
    assert captions[1].startswith("4 events, ")
    assert captions[2:] == ["not run yet", "after step 3, Mapping"]
    assert any("1 warning" in m.value for m in app.sidebar.markdown)
    [details] = app.sidebar.expander
    assert details.label == "Details of the runs"
    assert len(details.warning) == 1
    # each step a small table, what the preprocessing did as a list
    tables = "".join(h.proto.body for h in details.get("html")).replace(logic.BREAK_OPPORTUNITY, "")
    assert "<th>File</th><td>mini_log.csv</td>" in tables
    assert "<th>Events</th><td>5 → 4</td>" in tables
    assert any(m.value.startswith("What the preprocessing did:\n\n- Read the log") for m in details.markdown)
    assert not details.code


@pytest.mark.rml
def test_the_sidebar_summarises_every_finished_step(app, mini_csv_path, tmp_path):
    _walk_to_export(app, mini_csv_path, "standard")
    app.text_input(key="w_export_path").set_value(str(tmp_path / "mini.ttl"))
    app.button(key="btn_export_run").click().run()
    assert not app.exception

    app.button(key="btn_step_2").click().run()
    assert app.session_state["elkg_step"] == 2
    assert app.session_state["elkg_export_result"] is not None
    n_triples = app.session_state["elkg_map_result"].n_triples
    captions = _sidebar_captions(app)
    assert captions[2] == f"{n_triples:,} triples"
    # nothing beside the graph by default: just its name and size
    assert captions[3].startswith("mini.ttl") and "more file" not in captions[3]
    tables = "".join(h.proto.body for h in app.sidebar.expander[0].get("html"))
    assert "<th>Preset</th><td>Standard</td>" in tables
    assert "<th>Timestamp</th><td>Literal</td>" in tables


@pytest.mark.rml
def test_the_sidebar_counts_the_companion_files(app, mini_csv_path, tmp_path):
    """The details list the CSV, the ontology and the report, so the export line has to add up."""
    _walk_to_export(app, mini_csv_path, "standard")
    app.text_input(key="w_export_path").set_value(str(tmp_path / "mini.ttl"))
    app.checkbox(key="w_export_log").set_value(True)
    app.checkbox(key="w_export_vocab").set_value(True)
    app.checkbox(key="w_export_report").set_value(True)
    app.button(key="btn_export_run").click().run()
    assert not app.exception

    assert _sidebar_captions(app)[3].endswith(", 3 more files")


@pytest.mark.rml
def test_the_export_writes_a_report_of_the_run_when_ticked(app, mini_csv_path, tmp_path):
    """What the preprocessing did stays with the graph once the page is closed."""
    _walk_to_export(app, mini_csv_path, "standard")
    app.text_input(key="w_export_path").set_value(str(tmp_path / "mini.ttl"))
    app.checkbox(key="w_export_report").set_value(True)
    app.button(key="btn_export_run").click().run()
    assert not app.exception
    report = tmp_path / "mini.md"
    text = report.read_text(encoding="utf-8")
    assert "## Preprocessing" in text and "## Graph" in text
    assert app.session_state["elkg_report_export_path"] == report.resolve()

    app.checkbox(key="w_export_report").set_value(False)
    app.button(key="btn_export_run").click().run()
    assert not app.exception
    assert app.session_state["elkg_report_export_path"] is None


def test_restart_clears_the_session(app, mini_csv_path):
    app.run()
    app.text_input(key="w_upload_path").set_value(mini_csv_path)
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    app.button(key="btn_prep_run").click().run()
    assert app.session_state["elkg_prep_result"] is not None

    app.button(key="btn_restart").click().run()
    assert not app.exception
    assert app.session_state["elkg_raw_df"] is None
    assert app.session_state["elkg_prep_result"] is None
    assert app.session_state["elkg_step"] == 1


def test_restart_forgets_the_previous_column_choice(app, tmp_path):
    """A second log must not inherit the first log's role assignment."""
    app.run()
    _load_and_map(app, _write_log(tmp_path / "first.csv", "abteilung"))
    app.session_state["w_prep_case"] = "case_id"

    app.button(key="btn_restart").click().run()
    assert "w_prep_case" not in app.session_state


def _load_and_open_preprocessing(app, path):
    app.run()
    app.text_input(key="w_upload_path").set_value(path)
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()


def test_a_role_without_a_column_is_asked_not_shown_as_an_error(app, tmp_path):
    """Step 2 opens without a red box when the tool found no case column: the
    locked run button says what is missing. A column in two roles is an error."""
    path = tmp_path / "unknown_case.csv"
    path.write_text(
        "Application No,Activity,Time\nA1,x,2024-01-01 08:00\nA1,y,2024-01-01 09:00\n"
        "A2,x,2024-01-02 08:00\n",
        encoding="utf-8",
    )
    _load_and_open_preprocessing(app, str(path))
    assert not app.exception
    assert app.session_state["w_prep_case"] != "Application No"  # nothing recognised
    assert not app.error
    assert app.button(key="btn_prep_run").disabled
    assert "Choose a column for the case ID to continue." in [c.value for c in app.caption]
    app.selectbox(key="w_prep_case").set_value("Activity").run()
    assert any("assigned to more than one role" in e.value for e in app.error)


def test_a_displaced_column_is_named_and_the_roles_need_no_table(app, raw_csv_df, tmp_path):
    """Choosing another column as the timestamp, where the log already has a
    time:timestamp, renames the old one: that is said in a line. Giving the
    roles their standard names is not, the graph never shows those names."""
    path = tmp_path / "two_times.csv"
    log = raw_csv_df.assign(**{"time:timestamp": raw_csv_df["timestamp"]})
    log.rename(columns={"timestamp": "when"}).to_csv(path, index=False)
    _load_and_open_preprocessing(app, str(path))
    app.selectbox(key="w_prep_timestamp").set_value("when").run()
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    assert "Column names in the graph" not in {e.label for e in app.expander}
    (line,) = [m.value for m in app.markdown if "is kept as the attribute" in m.value]
    assert "'time:timestamp (original)'" in line and "'when' is now the timestamp" in line


def test_without_a_displaced_column_there_is_no_line(app, raw_csv_df, tmp_path):
    path = tmp_path / "plain.csv"
    raw_csv_df.to_csv(path, index=False)
    _load_and_open_preprocessing(app, str(path))
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    assert app.session_state["elkg_prep_result"].renamed_columns  # the roles were renamed
    assert not [m for m in app.markdown if "is kept as the attribute" in m.value]


def test_a_timestamp_column_without_dates_is_explained_not_traced(app, mini_csv_path):
    _load_and_open_preprocessing(app, mini_csv_path)
    app.selectbox(key="w_prep_resource").set_value("(none)").run()
    app.selectbox(key="w_prep_timestamp").set_value("resource").run()
    app.button(key="btn_prep_run").click().run()
    assert not app.exception
    assert any("'resource' chosen as the timestamp hardly reads as a date" in e.value for e in app.error)
    assert app.session_state["elkg_prep_result"] is None


def test_picking_a_log_from_data_loads_it(app, raw_csv_df, tmp_path, monkeypatch):
    (tmp_path / "data" / "Mein Log").mkdir(parents=True)
    log = tmp_path / "data" / "Mein Log" / "log.csv"
    raw_csv_df.to_csv(log, index=False)
    (tmp_path / "data" / "DATA.xml").write_text("<metadata><log_type/></metadata>")
    monkeypatch.chdir(tmp_path)
    app.run()
    found = app.selectbox(key="w_upload_found")
    size = log.stat().st_size
    assert found.options == ["(please choose)", f"Mein Log / log.csv ({size} B)"]
    found.set_value(found.options[1]).run()
    assert not app.exception
    assert app.session_state["elkg_source_name"] == "log.csv"
    assert app.text_input(key="w_upload_path").value.endswith("Mein Log/log.csv")


def test_without_logs_in_data_the_step_says_so(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app.run()
    assert not app.selectbox
    assert any("no event logs" in c.value for c in app.caption)


# ---------------------------------------------------------------------------
# CSV format: said after loading, asked only where detection gave up
# ---------------------------------------------------------------------------
#: The second line lacks its resource, so ';' does not split every line alike.
_SHORT_LINE_CSV = (
    "case_id;activity;timestamp;resource\n"
    "1;A;2024-03-04 08:00:00;Anna\n"
    "1;B;2024-03-04 09:00:00\n"
    "2;A;2024-03-05 08:00:00;Ben\n"
)


def test_a_loaded_csv_says_how_it_was_read_and_step_2_asks_nothing(app, mini_csv_path):
    app.run()
    app.text_input(key="w_upload_path").set_value(mini_csv_path)
    app.button(key="btn_load").click().run()
    assert not app.exception
    captions = "\n".join(c.value for c in app.caption)
    assert "Read with comma (,) as the separator (detected), encoding UTF-8." in captions
    assert not app.radio

    app.button(key="btn_next").click().run()
    assert not any("CSV" in expander.label for expander in app.expander)
    assert not any(key.startswith("w_csv") for key in app.session_state.filtered_state)


def test_a_csv_detection_gives_up_on_asks_for_the_separator(app, tmp_path):
    log = tmp_path / "kurz.csv"
    log.write_text(_SHORT_LINE_CSV, encoding="utf-8")
    app.run()
    app.text_input(key="w_upload_path").set_value(str(log))
    app.button(key="btn_load").click().run()
    assert not app.exception
    assert app.session_state["elkg_raw_df"] is None
    # Asked, not failed: a warning that names the odd line, no error.
    assert not app.error
    assert "line 3 has only 3 fields, the header 4." in app.warning[0].value
    choice = app.radio(key="w_upload_sep")
    assert choice.value == ";"
    assert choice.options == ["Semicolon (;), 4 columns: case_id, activity, timestamp, resource"]

    app.button(key="btn_upload_sep").click().run()
    assert not app.exception
    # The load reruns the script from within (st.rerun). AppTest keeps the
    # interrupted run's question inside the section's container, where the
    # browser drops it once the run ends (checked); one more run shows that.
    app.run()
    assert not app.error and not app.warning and not app.radio
    df = app.session_state["elkg_raw_df"]
    assert df.shape == (3, 4) and df["resource"].isna().sum() == 1
    assert app.session_state["elkg_csv_format"].chosen
    assert any("your choice" in c.value for c in app.caption)


def test_the_separator_question_goes_with_the_next_file(app, tmp_path, mini_csv_path):
    log = tmp_path / "kurz.csv"
    log.write_text(_SHORT_LINE_CSV, encoding="utf-8")
    app.run()
    app.text_input(key="w_upload_path").set_value(str(log))
    app.button(key="btn_load").click().run()
    assert app.radio

    app.text_input(key="w_upload_path").set_value(mini_csv_path)
    app.button(key="btn_load").click().run()
    assert not app.exception
    assert not app.radio and not app.error
    assert app.session_state["elkg_source_name"] == Path(mini_csv_path).name


# ---------------------------------------------------------------------------
# Wrong Python environment
# ---------------------------------------------------------------------------
def test_a_foreign_python_environment_is_pointed_out(app, monkeypatch):
    """Started with a Python whose pm4py differs from the pin: say so on top."""
    from elkg import environment

    monkeypatch.setattr(
        environment,
        "version_mismatches",
        lambda: [environment.Mismatch("pm4py", "2.7.23.8", "2.7.22.5")],
    )
    app.run()
    assert not app.exception
    assert "pm4py 2.7.22.5 (tested: 2.7.23.8)" in _warning_texts(app)


# ---------------------------------------------------------------------------
# File mode: the mapping step writes the graph straight into an N-Triples file
# ---------------------------------------------------------------------------
def _walk_to_mapping(app, mini_csv_path):
    app.run()
    app.text_input(key="w_upload_path").set_value(mini_csv_path)
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    app.button(key="btn_prep_run").click().run()
    app.button(key="btn_next").click().run()
    assert app.session_state["elkg_step"] == 3


def _caption_texts(app) -> str:
    return "\n".join(caption.value for caption in app.caption)


def test_file_mode_names_the_file_and_packs_it_on_request(app, mini_csv_path):
    _walk_to_mapping(app, mini_csv_path)
    # Memory stays the default; nothing switches by itself.
    assert app.radio(key="w_map_output").value == logic.OUTPUT_MEMORY
    assert app.button(key="btn_map_run").label == "Run the mapping"

    app.radio(key="w_map_output").set_value(logic.OUTPUT_FILE).run()
    assert not app.exception
    default = logic.default_stream_path(Path(mini_csv_path).name)
    assert app.text_input(key="w_map_file_path").value == default
    assert app.button(key="btn_map_run").label == "Run the mapping and write the file"
    # Shown where it lands: a relative path lies in the tool's folder.
    assert f"`{logic.written_to(default)}`" in _caption_texts(app)
    assert "on disk" not in _caption_texts(app)  # the disk only in a warning, when short

    app.checkbox(key="w_map_gzip").check().run()
    assert f"`{logic.written_to(default)}.gz`" in _caption_texts(app)

    app.text_input(key="w_map_file_path").set_value("graph.ttl").run()
    assert any("must end in .nt" in error.value for error in app.error)
    assert app.button(key="btn_map_run").disabled


@pytest.mark.rml
def test_file_mode_writes_the_graph_while_mapping(app, mini_csv_path, tmp_path):
    import gzip

    from rdflib.plugins.serializers.nt import _nt_row

    _walk_to_mapping(app, mini_csv_path)
    app.button(key="btn_map_run").click().run()  # in memory, for comparison
    in_memory = app.session_state["elkg_map_result"]
    lines = sorted({_nt_row(triple).encode() for triple in in_memory.graph})

    target = tmp_path / "out" / "mini.nt"
    app.radio(key="w_map_output").set_value(logic.OUTPUT_FILE).run()
    app.text_input(key="w_map_file_path").set_value(str(target)).run()
    app.checkbox(key="w_map_gzip").check().run()
    # Another output is another run: the in-memory result is now stale.
    assert any("out of date" in warning.value for warning in app.warning)
    app.button(key="btn_map_run").click().run()
    assert not app.exception

    packed = Path(f"{target}.gz")
    assert gzip.decompress(packed.read_bytes()) == b"".join(lines)
    assert app.session_state["elkg_map_result"].n_triples == in_memory.n_triples
    assert app.session_state["elkg_map_file"].path == packed.resolve()

    # Step 4 has no path of its own; it writes the companions that are ticked.
    app.button(key="btn_next").click().run()
    assert app.session_state["elkg_step"] == 4
    assert not [field for field in app.text_input if field.key == "w_export_path"]
    app.checkbox(key="w_export_report").check().run()
    assert app.button(key="btn_export_run").label == "Write the additional files"
    app.button(key="btn_export_run").click().run()
    assert not app.exception
    assert app.session_state["elkg_export_result"].path == packed.resolve()
    assert (target.parent / "mini.md").is_file()
    assert "| Triples |" in (target.parent / "mini.md").read_text(encoding="utf-8")
    assert {"Download mini.nt.gz", "Download mini.md"} <= set(_download_labels(app))


def test_a_tight_bound_points_to_the_file_mode(app, mini_csv_path, monkeypatch):
    from elkg.gui.steps import mapping

    monkeypatch.setattr(mapping, "machine_memory", lambda: 1_000)
    _walk_to_mapping(app, mini_csv_path)
    assert any("Straight into a file" in warning.value for warning in app.warning)


def test_a_cut_case_says_how_to_see_its_chains_cross():
    from elkg.gui.steps.mapping import _cut_case_note

    assert "Show all 6 events" in _cut_case_note("4", 6, 10)
    assert "more than the preview shows" in _cut_case_note("4", 26, 10)
    # several cases: the note names the cut one, the others keep their edge
    note = _cut_case_note("4", 6, 10, several=True)
    assert note.startswith("Case 4 is cut short") and "shown in full link into the next case" in note
    assert "shown in full" not in _cut_case_note("4", 6, 10)


@pytest.mark.rml
def test_nodes_per_event_and_chains_across_cases_run_through_to_the_export(app, mini_csv_path, tmp_path):
    """The new forms end to end: the GUI maps what the API maps with the same
    options, writes the same triples to a file, and names the blocks."""
    import gzip

    from rdflib.namespace import RDF
    from rdflib.plugins.serializers.nt import _nt_row

    from elkg.mapping import ELKG, generate_default_mapping, map_log

    _walk_to_mapping(app, mini_csv_path)
    for key in ("w_map_activity", "w_map_resource", "w_map_timestamp", "w_map_attributes"):
        app.radio(key=key).set_value("event").run()
    app.checkbox(key="w_map_across_cases").check().run()
    assert not app.exception
    # the directly-follows switches keep their state: per event they stay on,
    # except for the attributes, which have none in this form
    options = GraphOptions(
        activity="event_chain", resource="event_chain", timestamp="event_chain", attributes="event",
        chains_across_cases=True,
    )
    app.button(key="btn_map_run").click().run()
    assert not app.exception
    assert app.session_state["elkg_map_options"] == options
    in_memory = app.session_state["elkg_map_result"]
    df = app.session_state["elkg_prep_result"].df
    direct = map_log(df, generate_default_mapping(df, options=options))
    assert set(in_memory.graph) == set(direct.graph)
    events = len(df)
    follows = list(in_memory.graph.subject_objects(ELKG.directlyFollows))
    for cls in (ELKG.Event, ELKG.Activity, ELKG.Timestamp):
        nodes = set(in_memory.graph.subjects(RDF.type, cls))
        assert len(nodes) == events
        # one chain through all events on each of these levels
        assert len([s for s, _ in follows if s in nodes]) == events - 1
    values = set(in_memory.graph.subjects(RDF.type, ELKG.AttributeValue))
    assert not [s for s, _ in follows if s in values]
    sidebar = "".join(h.proto.body for h in app.sidebar.get("html")).replace(logic.BREAK_OPPORTUNITY, "")
    assert "<th>Activity</th><td>Per event + directly-follows</td>" in sidebar
    assert "<th>Across cases</th><td>on</td>" in sidebar

    # the same graph as a packed file, and the report next to it
    target = tmp_path / "out" / "mini.nt"
    app.radio(key="w_map_output").set_value(logic.OUTPUT_FILE).run()
    app.text_input(key="w_map_file_path").set_value(str(target)).run()
    app.checkbox(key="w_map_gzip").check().run()
    app.button(key="btn_map_run").click().run()
    assert not app.exception
    lines = sorted({_nt_row(triple).encode() for triple in in_memory.graph})
    assert gzip.decompress(Path(f"{target}.gz").read_bytes()) == b"".join(lines)
    app.button(key="btn_next").click().run()
    app.checkbox(key="w_export_report").check().run()
    app.button(key="btn_export_run").click().run()
    assert not app.exception
    report = (tmp_path / "out" / "mini.md").read_text(encoding="utf-8")
    assert f"| elkg:Activity | {events} |" in report


def test_the_presets_name_the_expected_size(app, mini_csv_path, monkeypatch):
    """The preset bar names the expected size of the graph, not the bound of
    attempts."""
    from elkg.mapping import GraphOptions, generate_default_mapping
    from elkg.mapping.estimate import expected_triples
    from elkg.text import about_short

    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    _walk_to_mapping(app, mini_csv_path)
    df = app.session_state["elkg_prep_result"].df
    full = expected_triples(df, generate_default_mapping(df, options=GraphOptions()))
    labels = app.radio(key="w_map_preset").options  # as shown, formatted
    assert f"Full ({about_short(full)})" in labels and "Custom" in labels


def test_the_graph_schema_marks_the_last_change_without_a_sentence(app, mini_csv_path, monkeypatch):
    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    _walk_to_mapping(app, mini_csv_path)
    assert "changed" not in _chart(app, "schema")  # nothing changed yet

    app.radio(key="w_map_timestamp").set_value("event").run()
    assert not app.exception
    schema = _chart(app, "schema")
    (box,) = [line for line in schema.splitlines() if line.startswith("  timestamp [")]
    assert "changed flash-1" in box  # faded in, by CSS
    # the same part changed again: the other flash class, so it lights up again
    app.radio(key="w_map_timestamp").set_value("literal").run()
    (box,) = [line for line in _chart(app, "schema").splitlines() if line.startswith("  timestamp [")]
    assert "changed flash-0" in box
    assert not [line for line in schema.splitlines() if line.startswith("  activity [") and "changed" in line]
    assert not [m for m in app.markdown if m.value.startswith("**Last change:**")]  # no sentence any more

    # another preprocessing result (another log, other settings) starts over
    app.session_state["elkg_prep_fp"] = "another result"
    app.run()
    assert "changed" not in _chart(app, "schema")

def test_the_preview_shows_its_case_as_turtle(app, mini_csv_path):
    _walk_to_mapping(app, mini_csv_path)
    _settle_preview(app)

    def turtle() -> list[str]:
        return [body for body in _html_bodies(app, "What the Turtle file looks like") if "elkg:Event" in body]

    assert turtle() and "elkg:hasTimestamp" in turtle()[0] and 'class="elkg-turtle"' in turtle()[0]
    app.radio(key="w_map_timestamp").set_value("literal").run()
    _settle_preview(app)
    assert "elkg:timestampValue" in turtle()[0] and "elkg:hasTimestamp" not in turtle()[0]


def test_the_preview_turtle_follows_the_short_iris_checkbox(app, mini_csv_path):
    _walk_to_mapping(app, mini_csv_path)
    _settle_preview(app)

    def turtle() -> str:
        return next(body for body in _html_bodies(app, "What the Turtle file looks like") if "elkg:Event" in body)

    assert "@base" not in turtle()
    app.checkbox(key="w_map_short_iris").check().run()
    _settle_preview(app)
    assert "@base" in turtle() and "@prefix case:" in turtle()



@pytest.mark.rml
def test_a_setting_redraws_the_page_at_once_and_the_preview_follows(app, mini_csv_path):
    """RMLMapper runs in the background: right after a click the blueprint is
    new, the old preview stands faded with a note, and the new one follows."""
    _walk_to_mapping(app, mini_csv_path)
    _settle_preview(app)
    app.radio(key="w_map_timestamp").set_value("event").run()
    assert not app.exception
    assert "one per event" in _chart(app, "schema")
    pending = app.session_state["elkg_preview_jobs"]
    if pending and not all(job.done() for job in pending.values()):
        assert any("Updating the preview" in c.value for c in app.caption)
    assert "event/" in _chart(app, "case") and "/timestamp" in _chart(app, "case")


def test_each_choice_shows_the_turtle_lines_it_writes(app, mini_csv_path, monkeypatch):
    """Without RMLMapper even: the lines come from the mapping and the table;
    folded under each choice, in the colours of the blueprint."""
    import html
    import re

    from elkg.export.report import _CONTROL_FLOW_COLOUR, _KIND_COLOURS

    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    _walk_to_mapping(app, mini_csv_path)
    folded = [e for e in app.expander if e.label == "In the Turtle file"]
    assert len(folded) == 3  # activity, resource, timestamp; the log has no attribute column

    def timestamp_block() -> str:
        (block,) = [
            body for body in _html_bodies(app, "In the Turtle file")
            if "elkg:hasTimestamp" in body or "elkg:timestampValue" in body
        ]
        return block

    def text(block: str) -> str:
        return html.unescape(re.sub(r"<[^>]+>", "", block))

    block = timestamp_block()
    assert "<timestamp/" in text(block) and "elkg:directlyFollows" in text(block)
    # the event in blue, the timestamp node and its edge in the timestamp's colour
    assert f'<span style="color:{_CONTROL_FLOW_COLOUR}">&lt;event/' in block
    assert f'<span style="color:{_KIND_COLOURS["timestamp"]}">elkg:hasTimestamp</span>' in block
    app.radio(key="w_map_timestamp").set_value("literal").run()
    assert "elkg:timestampValue" in text(timestamp_block()) and "<timestamp/" not in text(timestamp_block())
    app.radio(key="w_map_timestamp").set_value("event").run()
    assert "/timestamp> a elkg:Timestamp" in text(timestamp_block())


def test_the_activity_can_be_a_literal_like_the_other_values(app, mini_csv_path, monkeypatch):
    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    _walk_to_mapping(app, mini_csv_path)
    assert app.number_input(key="w_map_preview_cases").value == 1
    app.radio(key="w_map_activity").set_value("literal").run()
    assert not app.exception
    assert app.radio(key="w_map_preset").value == "custom"
    # the chain is locked, for the same reason as for any literal
    off = app.checkbox(key="off_w_map_activity_chain")
    assert off.disabled and "Not available with “Literal”" in off.label
    assert app.session_state["w_map_activity_chain"] is True
    # the schema draws the literal, dashed, with its predicate
    schema = _chart(app, "schema")
    (box,) = [line for line in schema.splitlines() if line.startswith("  activity [")]
    assert "literal on the event" in box and "dashed" in box
    assert "elkg:activityValue" in schema and "elkg:hasActivity" not in schema
    app.radio(key="w_map_activity").set_value("node").run()
    assert app.radio(key="w_map_preset").value == "full"


@pytest.mark.rml
def test_the_preview_shows_one_case_by_default_and_more_on_request(app, mini_csv_path):
    _walk_to_mapping(app, mini_csv_path)
    _settle_preview(app)
    assert [c for c in app.caption if c.value.startswith("The first events of case ")]
    app.number_input(key="w_map_preview_cases").set_value(2).run()
    _settle_preview(app)
    preview = _chart(app, "case")
    assert preview.count('label="elkg:Case\\n') >= 2
    assert [c for c in app.caption if c.value.startswith("The first events of 2 cases")]


def test_case_attributes_say_what_the_form_does_to_them(app, tmp_path, monkeypatch):
    """A case attribute follows the attributes' form, without a chain and with
    one node per case for "Per event"; the page says so and shows its lines
    beside an event attribute's."""
    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    path = tmp_path / "case_attributes.csv"
    path.write_text(
        "case_id,activity,timestamp,resource,state,case:amount\n"
        "1,A,2012-01-01 10:00:00,x,open,500\n"
        "1,B,2012-01-01 11:00:00,y,closed,500\n"
        "2,A,2012-01-02 09:00:00,x,open,700\n"
    )
    _walk_to_mapping(app, str(path))

    def sentence() -> str:
        return next(c.value for c in app.caption if c.value.startswith("Case attributes (1 column)"))

    assert "never get directly-follows" in sentence()
    turtle = _html_bodies(app, "In the Turtle file")
    assert any("&lt;case/1&gt;" in body and "elkg:hasAttributeValue" in body for body in turtle)
    assert {"On the event", "On the case"} <= {c.value for c in app.caption}
    app.radio(key="w_map_attributes").set_value("event").run()
    assert "one node per case" in sentence()
    assert any("&lt;case/1/value/" in body for body in _html_bodies(app, "In the Turtle file"))
    app.radio(key="w_map_attributes").set_value("literal").run()
    assert "attr:<column>" in sentence()


def test_the_explanation_of_the_forms_shows_bens_turtle(app, mini_csv_path, monkeypatch):
    """Folded and the same for every log: each form with the Turtle it writes
    for two events done by Ben; the boxes under the choices say which event
    they show instead of a paragraph above them."""
    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    _walk_to_mapping(app, mini_csv_path)
    (explained,) = [e for e in app.expander if e.label == "What Literal, Per value and Per event mean"]
    turtle = [h.proto.body for h in explained.get("html")]
    assert len(turtle) == 3 and "resourceValue" in turtle[0]
    assert "&lt;resource/Ben&gt;" in turtle[1] and "&lt;event/1/1/resource&gt;" in turtle[2]
    assert any("instance-based" in m.value for m in explained.markdown)
    assert not any("under each choice opens the lines" in c.value for c in app.caption)
    notes = [c.value for e in app.expander if e.label == "In the Turtle file" for c in e.caption]
    assert notes and all(n.startswith("The first event of case ") for n in notes)


def test_the_counts_and_switch_lines_follow_one_scheme(app, mini_csv_path, monkeypatch):
    """Each form says how many different values there are in how many events
    (the nodes of Per value and of Per event); each switch says what it links
    and how many edges, in the same words."""
    import re

    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    _walk_to_mapping(app, mini_csv_path)
    for key in ("w_map_activity", "w_map_resource", "w_map_timestamp"):
        assert re.search(r"\([\d,]+ different values? in [\d,]+ events?\)\]", app.radio(key=key).label), key
    switches = [
        "w_map_event_chain", "w_map_activity_chain", "w_map_resource_chain", "w_map_timestamp_chain",
        "w_map_across_cases", "w_map_back_edge", "w_map_case_order",
    ]
    for key in switches:
        detail = app.checkbox(key=key).label.split(":gray[", 1)[1]
        assert re.search(r" → .*, (up to )?[\d,]+ (more )?edges?", detail), (key, detail)


def test_a_case_attribute_is_no_alternative_to_the_timestamp(app, tmp_path):
    """BPI 2012 named case:REG_DATE as another timestamp: a date the same for
    every event of a case cannot order them. A column that varies can."""
    path = tmp_path / "dates.csv"
    path.write_text(
        "case_id,activity,timestamp,case:REG_DATE,start_date\n"
        "1,A,2024-01-01 10:00:00,2024-01-01,2024-01-01 09:00:00\n"
        "1,B,2024-01-01 11:00:00,2024-01-01,2024-01-01 10:30:00\n"
        "2,A,2024-01-02 09:00:00,2024-01-02,2024-01-02 08:00:00\n"
    )
    app.run()
    app.text_input(key="w_upload_path").set_value(str(path))
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    assert not app.exception
    (hint,) = [i.value for i in app.info if "several timestamp columns" in i.value]
    assert "start_date" in hint and "REG_DATE" not in hint


def test_the_log_loaded_by_path_is_named_in_the_list_too(app, raw_csv_df, tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    log = tmp_path / "data" / "log.csv"
    raw_csv_df.to_csv(log, index=False)
    monkeypatch.chdir(tmp_path)
    app.run()
    app.text_input(key="w_upload_path").set_value(str(log))
    app.button(key="btn_load").click().run()
    assert app.selectbox(key="w_upload_found").value.startswith("log.csv")


@pytest.mark.rml
def test_the_result_is_checked_against_the_log_and_the_last_step_offers_another_log(app, mini_csv_path):
    _walk_to_export(app, mini_csv_path, "full")
    checks = app.session_state["elkg_map_checks"]
    assert checks and all(check.ok for check in checks)
    app.button(key="btn_step_3").click().run()
    # one line says it holds, the figures are folded below it
    assert any(m.value.endswith(f"all {len(checks)} figures agree.") for m in app.markdown)
    (folded,) = [e for e in app.expander if e.label == f"Check against the log: the {len(checks)} figures"]
    (table,) = [h.proto.body for h in folded.get("html")]
    assert "<th>✓ Events (elkg:Event)</th>" in table and "✗" not in table
    assert '<td class="num">' in table
    app.button(key="btn_step_4").click().run()
    assert not [b for b in app.button if b.key == "btn_next"]  # nothing comes after the export
    app.button(key="btn_another_log").click().run()
    assert app.session_state["elkg_step"] == 1 and app.session_state["elkg_raw_df"] is None


@pytest.mark.rml
def test_package_a_explains_folds_and_introduces(app, mini_csv_path):
    """Both drawings are explained in the same folded style, the base IRI sits
    under "Advanced", and step 1 says what the tool does."""
    app.run()
    (intro,) = [m.value for m in app.markdown if m.value.startswith("The tool turns an event log")]
    assert "It is for anyone who needs an event log as a graph" in intro
    # The four steps in one sentence of it, in the order of the step bar.
    places = [intro.index(f"**{name}") for name in ("load", "preprocess", "map", "export")]
    assert places == sorted(places)
    assert not [e for e in app.expander if e.label == "What the four steps do"]
    _walk_to_mapping(app, mini_csv_path)
    _settle_preview(app)  # the preview's explanation comes with its drawing
    explained = {e.label for e in app.expander}
    assert {"How to read the graph schema", "How to read the preview"} <= explained
    # And a line under each drawing says what its shapes mean, unfolded.
    legends = [h.proto.body for h in app.get("html") if h.proto.body.startswith('<p class="elkg-legend">')]
    assert len(legends) == 2
    assert "one node per value" in legends[0] and "one case, with what exists only for it" in legends[1]
    (advanced,) = [e for e in app.expander if e.label == "Advanced: base IRI for the instances"]
    assert advanced.text_input(key="w_map_base").value.endswith("/")


def _run_reported_command(command: str) -> None:
    """Run the command line the report ends with, as a shell would split it
    (a backslash at the end of a line continues it)."""
    import shlex

    from elkg.cli import main

    tokens = shlex.split(command.replace("\\\n", " "))
    assert tokens[:3] == ["python", "-m", "elkg"]
    assert main(tokens[3:]) == 0


@pytest.mark.rml
@pytest.mark.parametrize("mode", [logic.OUTPUT_MEMORY, logic.OUTPUT_FILE])
def test_the_reported_command_writes_the_same_files(app, tmp_path, mode):
    """A regular expression for the activities, settings away from every
    preset, a column left out, all companions (and short IRIs in Turtle):
    the command the report ends with writes the same files, byte for byte.
    The export page does not show it: there it confused more than it
    helped."""
    import shutil

    log = tmp_path / "log.csv"
    log.write_text(
        "case_id,activity,timestamp,resource,status,note\n"
        "1,A,2024-01-01 10:00:00,r1,open,x\n"
        "1,B,2024-01-01 11:00:00,r2,open,y\n"
        "1,C,2024-01-01 12:00:00,r1,done,z\n"
        "2,A,2024-01-02 09:00:00,r2,open,x\n"
        "2,C,2024-01-02 10:00:00,r2,done,y\n",
        encoding="utf-8",
    )
    app.run()
    app.text_input(key="w_upload_path").set_value(str(log))
    app.button(key="btn_load").click().run()
    app.button(key="btn_next").click().run()
    app.text_input(key="w_prep_act_pattern").set_value("[AC]").run()
    app.button(key="btn_prep_run").click().run()
    app.button(key="btn_next").click().run()
    assert not app.exception
    app.button_group(key="pick_attrs_values").set_value(["status"]).run()
    app.radio(key="w_map_timestamp").set_value("event").run()
    app.checkbox(key="w_map_case_order").uncheck().run()
    out = tmp_path / "gui" / ("graph.nt" if mode == logic.OUTPUT_FILE else "graph.ttl")
    if mode == logic.OUTPUT_FILE:
        app.radio(key="w_map_output").set_value(mode).run()
        app.text_input(key="w_map_file_path").set_value(str(out)).run()
        app.checkbox(key="w_map_gzip").check().run()
        out = out.with_name("graph.nt.gz")
    else:
        app.checkbox(key="w_map_short_iris").check().run()
    app.button(key="btn_map_run").click().run()
    assert not app.exception
    app.button(key="btn_next").click().run()
    if mode == logic.OUTPUT_MEMORY:
        app.text_input(key="w_export_path").set_value(str(out))
    app.checkbox(key="w_export_log").check()
    app.checkbox(key="w_export_vocab").check()
    app.checkbox(key="w_export_report").check()
    app.button(key="btn_export_run").click().run()
    assert not app.exception

    report = (tmp_path / "gui" / "graph.md").read_text(encoding="utf-8")
    assert report.rstrip().endswith("```")
    command = report.rstrip().rsplit("```bash\n", 1)[1].removesuffix("\n```")
    assert command.startswith("python -m elkg run") and "--drop-column note" in command
    assert not any("python -m elkg" in block.value for block in app.code)
    assert ("--stream" in command) == (mode == logic.OUTPUT_FILE)
    assert ("--short-iris" in command) == (mode == logic.OUTPUT_MEMORY)
    assert "'--activity-pattern=[AC]'" in command

    first = tmp_path / "first"
    shutil.move(tmp_path / "gui", first)
    _run_reported_command(command)
    for name in (out.name, "graph.csv", "vocab.ttl"):
        assert (tmp_path / "gui" / name).read_bytes() == (first / name).read_bytes(), name
    again = (tmp_path / "gui" / "graph.md").read_text(encoding="utf-8")
    assert again.rstrip().endswith(f"```bash\n{command}\n```")


def test_the_events_field_stops_at_the_longest_case_shown(app, tmp_path, monkeypatch):
    """Beyond the longest case shown, the counter went up and the drawing stayed
    the same; now the field stops there and says why."""
    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/rmlmapper.jar")
    log = tmp_path / "log.csv"
    log.write_text(
        "case_id,activity,timestamp\n"
        "1,A,2024-01-01 10:00:00\n1,B,2024-01-01 11:00:00\n"
        "2,A,2024-01-02 10:00:00\n2,B,2024-01-02 11:00:00\n2,C,2024-01-02 12:00:00\n"
        "2,D,2024-01-02 13:00:00\n2,E,2024-01-02 14:00:00\n",
        encoding="utf-8",
    )
    app.run()
    _load_and_map(app, str(log))
    # Variant 1 is case 1 (two events); alone, the field stops at 2.
    events = app.number_input(key="w_map_preview_events")
    assert events.max == 2 and events.value == 2
    # Shown with case 2 (five events), it goes up to 5.
    app.number_input(key="w_map_preview_cases").set_value(2).run()
    events = app.number_input(key="w_map_preview_events")
    assert events.max == 5
    assert any("longest of these 2 cases has 5 events" in c.value for c in app.caption)
    app.number_input(key="w_map_preview_cases").set_value(1).run()
    events = app.number_input(key="w_map_preview_events")
    assert events.max == 2 and events.value == 2  # lowered with the field
    assert any(c.value.startswith("Case 1 has 2 events, so the preview shows no more") for c in app.caption)


@pytest.mark.rml
def test_on_this_computer_the_export_goes_straight_to_the_downloads_folder(
    app, mini_csv_path, tmp_path, monkeypatch
):
    """Locally, “Export” writes into the user's Downloads folder, with no path
    to type and no second step called download."""
    from elkg.gui.steps import export as export_step

    monkeypatch.setattr(export_step, "_on_this_computer", lambda: True)
    monkeypatch.setenv("HOME", str(tmp_path))
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    _walk_to_mapping(app, mini_csv_path)
    app.button(key="btn_map_run").click().run()
    app.button(key="btn_next").click().run()
    assert app.radio(key="w_export_where").value == "downloads"
    assert not [field for field in app.text_input if field.key == "w_export_path"]
    assert app.text_input(key="w_export_name").value == "mini_log.ttl"
    assert f"`{downloads / 'mini_log.ttl'}`" in _caption_texts(app)
    app.text_input(key="w_export_name").set_value("renamed.ttl").run()
    graph = downloads / "renamed.ttl"
    assert f"`{graph}`" in _caption_texts(app)
    for key in ("w_export_log", "w_export_vocab", "w_export_report"):
        app.checkbox(key=key).check().run()

    app.button(key="btn_export_run").click().run()
    assert not app.exception
    # Every file goes where the graph goes.
    assert sorted(p.name for p in downloads.iterdir()) == [
        "renamed.csv", "renamed.md", "renamed.ttl", "vocab.ttl"
    ]
    assert not [b for b in app.get("download_button")]  # nothing to download, it is there

    # Only a name: a folder belongs under “Another folder”.
    app.text_input(key="w_export_name").set_value("sub/x.ttl").run()
    assert any("Only a file name" in error.value for error in app.error)
    assert app.button(key="btn_export_run").disabled
    # And a Turtle name: a wrong ending would hide what the file is.
    app.text_input(key="w_export_name").set_value("renamed.tt").run()
    assert any("must end in .ttl" in error.value for error in app.error)
    assert app.button(key="btn_export_run").disabled

    # Another folder brings the path field back.
    app.radio(key="w_export_where").set_value("folder").run()
    assert app.text_input(key="w_export_path").value == "exports/mini_log.ttl"


@pytest.mark.rml
def test_the_export_does_not_write_over_a_log_in_the_downloads_folder(
    app, mini_csv_path, tmp_path, monkeypatch
):
    """A log downloaded to ~/Downloads, the graph exported there: with the CSV
    ticked, ``mini_log.csv`` would have replaced the loaded log."""
    import shutil

    from elkg.gui.steps import export as export_step

    monkeypatch.setattr(export_step, "_on_this_computer", lambda: True)
    monkeypatch.setenv("HOME", str(tmp_path))
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    source = downloads / "mini_log.csv"
    shutil.copy(mini_csv_path, source)
    before = source.read_bytes()
    _walk_to_mapping(app, str(source))
    app.button(key="btn_map_run").click().run()
    app.button(key="btn_next").click().run()
    assert app.text_input(key="w_export_name").value == "mini_log.ttl"
    assert not app.error and not app.button(key="btn_export_run").disabled

    app.checkbox(key="w_export_log").check().run()
    assert any("The log you loaded and the event log CSV" in e.value for e in app.error)
    assert app.button(key="btn_export_run").disabled

    app.text_input(key="w_export_name").set_value("mini_graph.ttl").run()
    assert not app.error
    app.button(key="btn_export_run").click().run()
    assert not app.exception
    assert source.read_bytes() == before
    assert sorted(p.name for p in downloads.iterdir()) == [
        "mini_graph.csv", "mini_graph.ttl", "mini_log.csv"
    ]


@pytest.mark.rml
def test_hosted_the_export_has_no_downloads_choice(app, mini_csv_path, tmp_path):
    # Unknown or remote browser (a server, these tests): a path on the server,
    # and the result's buttons bring the files to the user.
    _walk_to_mapping(app, mini_csv_path)
    app.button(key="btn_map_run").click().run()
    app.button(key="btn_next").click().run()
    assert not [radio for radio in app.radio if radio.key == "w_export_where"]
    app.text_input(key="w_export_path").set_value(str(tmp_path / "out" / "mini.tt")).run()
    assert any("must end in .ttl" in error.value for error in app.error)
    assert app.button(key="btn_export_run").disabled
    app.text_input(key="w_export_path").set_value(str(tmp_path / "out" / "mini.ttl"))
    app.checkbox(key="w_export_vocab").check()
    app.checkbox(key="w_export_report").check()
    app.button(key="btn_export_run").click().run()
    assert not app.exception
    assert "on your computer" in _caption_texts(app)
    assert len(app.get("download_button")) == 3  # graph, report, vocabulary
    # Each step shows its own log; step 4 repeats none of them.
    assert not [e for e in app.expander if e.label.startswith("Full log")]
