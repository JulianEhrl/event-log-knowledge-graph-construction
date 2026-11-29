"""Tests for the pure GUI helpers (no Streamlit runtime)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from elkg.gui import logic
from elkg.gui.logic import NO_RESOURCE_OPTION
from elkg.mapping import GRAPH_VARIANTS, GraphOptions, MappingError, dump_yarrrml
from elkg.mapping.yarrrml import referenced_columns
from elkg.preprocessing import (
    ACTIVITY_COLUMN,
    CASE_COLUMN,
    LIFECYCLE_COLUMN,
    RESOURCE_COLUMN,
    TIMESTAMP_COLUMN,
    ColumnMapping,
    PreprocessingConfig,
    preprocess,
)


# ---------------------------------------------------------------------------
# fingerprint
# ---------------------------------------------------------------------------
class TestFingerprint:
    def test_deterministic(self):
        assert logic.fingerprint("a", "b") == logic.fingerprint("a", "b")

    def test_any_part_change_changes_fingerprint(self):
        base = logic.fingerprint("token", "config")
        assert logic.fingerprint("token", "config2") != base
        assert logic.fingerprint("token2", "config") != base

    def test_parts_are_not_ambiguous(self):
        # ("ab", "c") must differ from ("a", "bc")
        assert logic.fingerprint("ab", "c") != logic.fingerprint("a", "bc")

    def test_none_parts_allowed(self):
        assert logic.fingerprint(None, "x") == logic.fingerprint(None, "x")
        assert logic.fingerprint(None, "x") != logic.fingerprint("", "y")


# ---------------------------------------------------------------------------
# find_logs (the list of step 1)
# ---------------------------------------------------------------------------
def _touch(path: Path, content: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


class TestFindLogs:
    def test_every_loader_format_is_listed_sorted_with_folder_and_size(self, tmp_path):
        _touch(tmp_path / "b.csv", b"a,b\n")
        _touch(tmp_path / "BPI 2012" / "log.xes.gz")
        _touch(tmp_path / "a.zip")
        _touch(tmp_path / "notes.txt")
        labels = [log.label for log in logic.find_logs(tmp_path)]
        assert labels == ["a.zip (1 B)", "b.csv (4 B)", "BPI 2012 / log.xes.gz (1 B)"]

    def test_4tu_metadata_is_not_a_log(self, tmp_path):
        """DATA.xml even contains '<log_type>', so the root element decides."""
        _touch(
            tmp_path / "DATA.xml",
            b"<?xml version='1.0'?>\n<metadata><log_type>Real-life</log_type></metadata>",
        )
        _touch(
            tmp_path / "log.xml",
            b"<?xml version='1.0'?>\n<!-- OpenXES -->\n<log xes.version='1.0'></log>",
        )
        assert [log.path.name for log in logic.find_logs(tmp_path)] == ["log.xml"]

    def test_hidden_folders_and_macos_noise_are_skipped(self, tmp_path):
        _touch(tmp_path / ".cache" / "old.csv")
        _touch(tmp_path / "__MACOSX" / "log.xes")
        assert logic.find_logs(tmp_path) == []

    def test_a_missing_folder_lists_nothing(self, tmp_path):
        assert logic.find_logs(tmp_path / "data") == []


def test_default_log_dir_is_data(tmp_path):
    assert logic.default_log_dir(tmp_path) == tmp_path / "data"


# ---------------------------------------------------------------------------
# mapping_errors
# ---------------------------------------------------------------------------
class TestMappingErrors:
    def test_valid_selection_has_no_errors(self):
        assert logic.mapping_errors("case_id", "activity", "timestamp", "resource") == []

    def test_no_resource_sentinel_is_valid(self):
        assert logic.mapping_errors("c", "a", "t", NO_RESOURCE_OPTION) == []

    def test_missing_mandatory_role(self):
        errors = logic.mapping_errors("case_id", None, "timestamp", None)
        assert len(errors) == 1
        assert "activity" in errors[0]

    def test_duplicate_column(self):
        errors = logic.mapping_errors("col", "col", "timestamp", None)
        assert any("'col'" in e for e in errors)

    def test_resource_counts_for_duplicates(self):
        errors = logic.mapping_errors("c", "a", "t", "c")
        assert any("'c'" in e for e in errors)

    def test_a_missing_role_is_no_conflict(self):
        """Step 2 shows only a conflict as an error; a missing role is a line
        at the locked run button."""
        assert logic.role_conflicts(None, "a", "t", None) == []
        assert logic.missing_roles(None, "a", None) == ["case ID", "timestamp"]
        assert logic.missing_roles_note(["case ID"]) == "Choose a column for the case ID to continue."
        assert logic.missing_roles_note(["case ID", "timestamp"]) == (
            "Choose columns for the case ID and timestamp to continue."
        )


# ---------------------------------------------------------------------------
# build_preprocessing_config
# ---------------------------------------------------------------------------
class TestBuildPreprocessingConfig:
    def test_defaults_match_backend_defaults(self):
        assert logic.build_preprocessing_config() == PreprocessingConfig()

    def test_role_mapping_built_from_source_columns(self):
        config = logic.build_preprocessing_config(
            case="case_id", activity="activity", timestamp="ts", resource="who"
        )
        assert config.mapping is not None
        assert config.mapping.case == "case_id"
        assert config.mapping.resource == "who"

    def test_identity_roles_produce_no_mapping(self):
        config = logic.build_preprocessing_config(
            case=CASE_COLUMN,
            activity=ACTIVITY_COLUMN,
            timestamp=TIMESTAMP_COLUMN,
            resource=RESOURCE_COLUMN,
        )
        assert config.mapping is None

    def test_no_resource_option_means_no_resource_role(self):
        config = logic.build_preprocessing_config(
            case="c", activity="a", timestamp="t", resource=NO_RESOURCE_OPTION
        )
        assert config.mapping.resource is None

    def test_no_explicit_format_and_everything_stored_as_utc(self):
        """No log under data/ needed an explicit format."""
        config = logic.build_preprocessing_config()
        assert config.timestamp_format is None
        assert (config.assume_tz, config.target_tz) == ("UTC", "UTC")

    def test_the_gui_sets_no_variant_filter(self):
        """On most real logs nearly every case is a variant of its own."""
        config = logic.build_preprocessing_config()
        assert config.variant_min_cases is None and config.variant_top_k is None

    def test_empty_lifecycle_means_off(self):
        assert logic.build_preprocessing_config(lifecycle_keep=[]).lifecycle_keep is None
        config = logic.build_preprocessing_config(lifecycle_keep=["complete"])
        assert config.lifecycle_keep == ("complete",)

    def test_the_answers_on_duplicates_and_placeholders_pass_through(self):
        config = logic.build_preprocessing_config(
            drop_duplicate_events=True, resource_placeholders_as_missing=False
        )
        assert config.drop_duplicate_events is True
        assert config.resource_placeholders_as_missing is False

    def test_dayfirst_passthrough(self):
        assert logic.build_preprocessing_config(dayfirst=True).dayfirst is True

    def test_dayfirst_is_decided_from_the_values_unless_asked(self):
        assert logic.build_preprocessing_config().dayfirst is None

    def test_case_variants_are_left_to_the_user(self):
        assert logic.build_preprocessing_config().merge_case_variants is None
        assert logic.build_preprocessing_config(merge_case_variants=True).merge_case_variants

    def test_repr_is_a_usable_fingerprint_part(self):
        a = repr(logic.build_preprocessing_config(dayfirst=True))
        b = repr(logic.build_preprocessing_config(dayfirst=False))
        assert a != b


# ---------------------------------------------------------------------------
# build_auto_mapping / yarrrml_file_name
# ---------------------------------------------------------------------------
@pytest.fixture
def prep_df(standard_log_df):
    """A preprocessed-looking frame: standard roles + one attribute column."""
    df = standard_log_df.copy()
    df["case:AMOUNT"] = ["100", "100", "100", "200", "200"]
    return df


def _references(document) -> str:
    return " ".join(referenced_columns(document))


class TestBuildAutoMapping:
    def test_excluded_column_absent_from_the_mapping(self, prep_df):
        document = logic.build_auto_mapping(prep_df, "http://x.org/kg/", ["case:AMOUNT"])
        assert "case_AMOUNT" not in _references(document)
        assert "AMOUNT" not in dump_yarrrml(document)

    def test_included_by_default(self, prep_df):
        document = logic.build_auto_mapping(prep_df, "http://x.org/kg/")
        assert "case_AMOUNT" in _references(document)

    def test_role_columns_survive_exclusion(self, prep_df):
        document = logic.build_auto_mapping(prep_df, "http://x.org/kg/", ["case:AMOUNT"])
        assert "case_concept_name" in referenced_columns(document)
        assert "concept_name" in referenced_columns(document)

    def test_invalid_base_raises_mapping_error(self, prep_df):
        with pytest.raises(MappingError):
            logic.build_auto_mapping(prep_df, "http://x.org/kg")

    def test_defaults_to_the_full_preset(self, prep_df):
        assert logic.build_auto_mapping(prep_df, "http://x.org/kg/") == logic.build_auto_mapping(
            prep_df, "http://x.org/kg/", (), GraphOptions.preset("full")
        )

    def test_options_reach_the_generator(self, prep_df):
        document = logic.build_auto_mapping(
            prep_df, "http://x.org/kg/", (), GraphOptions.preset("minimal")
        )
        chains = [name for name in document["mappings"] if name.endswith("follows")]
        assert chains == ["directly_follows", "activity_directly_follows"]

    def test_options_combine_with_exclusion(self, prep_df):
        document = logic.build_auto_mapping(
            prep_df, "http://x.org/kg/", ["case:AMOUNT"], GraphOptions(timestamp="literal")
        )
        assert "case_AMOUNT" not in _references(document)
        assert "timestamp" not in document["mappings"]


@pytest.mark.parametrize(
    ("name", "options", "expected"),
    [
        ("log.xes", GraphOptions.preset("standard"), "log_standard.yml"),
        ("BPI_Challenge_2012.xes.gz", GraphOptions.preset("full"), "BPI_Challenge_2012_full.yml"),
        (None, GraphOptions.preset("minimal"), "event_log_minimal.yml"),
        ("log.xes", GraphOptions(resource="node"), "log_custom.yml"),
    ],
)
def test_yarrrml_file_name_names_log_and_preset(name, options, expected):
    assert logic.yarrrml_file_name(name, options) == expected


# ---------------------------------------------------------------------------
# switches <-> options
# ---------------------------------------------------------------------------
class TestOptionsWidgets:
    def test_widget_values_round_trip(self):
        for name in GRAPH_VARIANTS:
            options = GraphOptions.preset(name)
            assert logic.options_from_widgets(logic.widget_values(options)) == options
        custom = GraphOptions(event_chain=False, resource="node", attributes="literal")
        assert logic.options_from_widgets(logic.widget_values(custom)) == custom

    def test_every_switch_has_a_widget_key(self):
        covered = set(logic.MAP_SWITCH_KEYS.values()) | set(logic.MAP_FORM_KEYS)
        assert covered == set(GraphOptions.__dataclass_fields__)
        assert all(key.startswith("w_map_") for key in logic.MAP_SWITCH_KEYS)

    def test_a_chain_counts_where_the_form_can_have_one(self):
        values = logic.widget_values(GraphOptions())
        assert values["w_map_resource"] == "node" and values["w_map_resource_chain"] is True
        values["w_map_resource"] = "event"  # the chain switch keeps its value and counts
        assert logic.options_from_widgets(values).resource == "event_chain"
        values["w_map_resource"] = "literal"  # a literal has none
        assert logic.options_from_widgets(values).resource == "literal"
        values["w_map_resource"] = "node"
        assert logic.options_from_widgets(values).resource == "chain"
        values["w_map_resource_chain"] = False
        assert logic.options_from_widgets(values).resource == "node"
        values["w_map_resource"] = "event"
        assert logic.options_from_widgets(values).resource == "event"
        # attributes per event never get one: an edge per event and column
        values["w_map_attributes"] = "event"
        assert values["w_map_attributes_chain"] is True
        assert logic.options_from_widgets(values).attributes == "event"

    def test_the_forms_with_a_chain_round_trip(self):
        options = GraphOptions(activity="event_chain", resource="event_chain", timestamp="event")
        values = logic.widget_values(options)
        assert values["w_map_activity"] == "event" and values["w_map_activity_chain"] is True
        assert values["w_map_timestamp_chain"] is False
        assert logic.options_from_widgets(values) == options

    def test_missing_switches_keep_their_default(self):
        assert logic.options_from_widgets({}) == GraphOptions.preset("full")
        assert logic.options_from_widgets({"w_map_timestamp": "literal"}) == GraphOptions(timestamp="literal")

    def test_preset_for_widgets_names_the_preset_or_custom(self):
        values = logic.widget_values(GraphOptions.preset("standard"))
        assert logic.preset_for_widgets(values) == "standard"
        values["w_map_case_order"] = False
        assert logic.preset_for_widgets(values) == logic.CUSTOM_PRESET


class TestSchemaCounts:
    def test_from_a_quality_report(self, prep_df):
        from elkg.preprocessing import profile

        counts = logic.schema_counts(profile(prep_df), ["case:AMOUNT"])
        assert (counts.cases, counts.events, counts.activities) == (2, 5, 3)
        assert counts.resources == 2  # r1, r2
        assert counts.timestamps == 5
        assert (counts.event_attribute_columns, counts.case_attribute_columns) == (0, 1)
        assert counts.attribute_values == 2  # "100", "200"
        assert counts.chain_bound == 3

    def test_the_resource_chain_counts_only_events_with_a_resource(self, prep_df):
        """BPI 2012 test log: 18,595 events with a resource in 1,000 cases give
        at most 17,595 resource steps, not the 18,927 of the trace."""
        from elkg.preprocessing import profile

        df = prep_df.copy()
        df.loc[df.index[0], RESOURCE_COLUMN] = None
        counts = logic.schema_counts(profile(df), [], resource_cases=2)
        assert counts.resource_events == 4 and counts.chain_bound == 3
        assert counts.bound_for("resource") == 2  # 4 events with one, in 2 cases
        assert counts.bound_for("resource", across=True) == 3
        assert counts.bound_for("activity") == 3 and counts.bound_for("activity", across=True) == 4
        # not counted: the trace's bound, still an upper bound
        assert logic.schema_counts(profile(df), []).bound_for("resource") == 3

    def test_without_a_resource_column(self, prep_df):
        from elkg.preprocessing import profile

        report = profile(prep_df.drop(columns=[RESOURCE_COLUMN]))
        counts = logic.schema_counts(report, [])
        assert counts.resources is None
        assert counts.attribute_columns == 0 and counts.attribute_values == 0


# ---------------------------------------------------------------------------
# export helpers
# ---------------------------------------------------------------------------
class TestExportHelpers:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("log.xes", "exports/log.ttl"),
            ("log.csv.gz", "exports/log.ttl"),
            ("BPI_Challenge_2012.xes", "exports/BPI_Challenge_2012.ttl"),
            ("Log.XES", "exports/Log.ttl"),
            (None, "exports/event_log.ttl"),
        ],
    )
    def test_default_export_path(self, name, expected):
        assert logic.default_export_path(name) == expected

    @pytest.mark.parametrize(
        ("path", "expected"),
        [
            ("exports/log.ttl", "exports/vocab.ttl"),
            ("/abs/out/BPI_2012.ttl", "/abs/out/vocab.ttl"),
            ("log.ttl", "vocab.ttl"),
        ],
    )
    def test_ontology_path_is_the_same_file_beside_any_graph(self, path, expected):
        # Deliberately not named after the log: the T-Box describes the
        # vocabulary, not one dataset, and is identical for every export.
        assert logic.ontology_path(path) == expected

    def test_download_gate_boundary(self):
        assert logic.should_offer_download(logic.DOWNLOAD_LIMIT_BYTES) is True
        assert logic.should_offer_download(logic.DOWNLOAD_LIMIT_BYTES + 1) is False
        # BPI 2012 Full as Turtle (221.7 MB) gets its button.
        assert logic.should_offer_download(221_680_612) is True

    @pytest.mark.parametrize(
        "url, local",
        [("http://localhost:8501/", True), ("http://127.0.0.1:8501", True),
         ("http://[::1]:8501/", True), ("https://example.org/", False),
         ("http://192.168.1.20:8501/", False), (None, False), ("", False)],
    )
    def test_only_a_browser_on_this_computer_counts_as_local(self, url, local):
        assert logic.is_local_url(url) is local

    def test_the_downloads_folder_is_the_home_one_if_it_exists(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        assert logic.downloads_folder() is None
        (tmp_path / "Downloads").mkdir()
        assert logic.downloads_folder() == tmp_path / "Downloads"
        assert logic.default_export_name("log.xes.gz") == "log.ttl"

    @pytest.mark.parametrize(
        "name, problem",
        [("graph.ttl", None), ("  graph.ttl ", None), ("graph.TTL", None), ("", "Please give"),
         ("sub/x.ttl", "Only a file name"), ("a\\b.ttl", "Only a file name"),
         ("graph.tt", "The graph is written as Turtle"), ("graph.nt", "The graph is written as Turtle"),
         ("graph", "The graph is written as Turtle")],
    )
    def test_the_downloads_folder_takes_a_file_name_only(self, name, problem):
        found = logic.file_name_problem(name)
        assert (found is None) if problem is None else found.startswith(problem)

    @pytest.mark.parametrize(
        "path, problem",
        [("exports/x.ttl", None), ("~/Downloads/X.TTL", None), ("", "Please give"),
         ("exports/x.tt", "The graph is written as Turtle"), ("x.nt", "The graph is written as Turtle")],
    )
    def test_the_target_path_must_end_in_ttl(self, path, problem):
        found = logic.export_path_problem(path)
        assert (found is None) if problem is None else found.startswith(problem)

    def test_a_typed_path_is_shown_where_it_lands(self, tmp_path, monkeypatch):
        # "Downloads/x.ttl" is not the Downloads folder but one in the tool's.
        monkeypatch.chdir(tmp_path)
        assert logic.written_to(" Downloads/x.ttl ") == str(tmp_path / "Downloads" / "x.ttl")
        assert logic.written_to("~/Downloads/x.ttl") == str(Path.home() / "Downloads" / "x.ttl")
        assert logic.written_to("/abs/x.ttl") == "/abs/x.ttl"

    def test_human_size(self):
        assert logic.human_size(512) == "512 B"
        assert logic.human_size(111_344_661) == "111.3 MB"

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("BPI_Challenge_2019.xes", "BPI_|Challenge_|2019.xes"),
            ("Hospital Billing - Event Log.xes.gz", "Hospital Billing -| Event Log.xes.gz"),
            ("log.csv", "log.csv"),
        ],
    )
    def test_wrappable_name_breaks_only_after_separators(self, name, expected):
        wrappable = logic.wrappable_name(name)
        assert wrappable.replace(logic.BREAK_OPPORTUNITY, "|") == expected
        assert wrappable.replace(logic.BREAK_OPPORTUNITY, "") == name


class TestCsvReading:
    """Step 1 says how a CSV was read and asks for the separator only on failure."""

    def test_the_format_names_separator_encoding_and_who_chose(self, tmp_path):
        log = tmp_path / "log.csv"
        log.write_bytes("case;act;ts\n1;prüfen;2024-01-01\n".encode("cp1252"))
        df, csv_format = logic.load_log(log)
        assert df.shape == (1, 3)
        assert csv_format.note == (
            "Read with semicolon (;) as the separator (detected), encoding Windows-1252."
        )
        _, chosen = logic.load_log(log, ";")
        assert "your choice" in chosen.note

    def test_a_xes_log_has_no_csv_format(self, tmp_path, monkeypatch):
        monkeypatch.setattr(logic, "load_event_log", lambda path: "frame")
        assert logic.load_log(tmp_path / "log.xes") == ("frame", None)

    def test_choices_are_the_separators_that_split_the_header(self, tmp_path):
        log = tmp_path / "log.csv"
        log.write_text("\ncase;act|x;ts;res\n1;a;b\n", encoding="utf-8")
        choices = logic.separator_choices(log)
        assert [c.separator for c in choices] == [";", "|"]
        assert choices[0].label == "Semicolon (;), 4 columns: case, act|x, ts, res"

    def test_long_headers_are_cut_after_four_columns(self):
        choice = logic.SeparatorChoice(",", ("a", "b", "c", "d", "e"))
        assert choice.label == "Comma (,), 5 columns: a, b, c, d, …"

    def test_no_choices_for_a_header_nothing_splits_or_a_missing_file(self, tmp_path):
        log = tmp_path / "log.csv"
        log.write_text("case:activity:timestamp\n", encoding="utf-8")
        assert logic.separator_choices(log) == []
        assert logic.separator_choices(tmp_path / "missing.csv") == []


class TestSeparatorDoubt:
    """The message names the lines that made detection give up."""

    def test_one_short_line(self, tmp_path):
        log = tmp_path / "log.csv"
        log.write_text("a;b;c;d\n\n1;2;3;4\n5;6;7\n", encoding="utf-8")
        assert logic.odd_lines(log, ";") == (4, [logic.OddLine(4, 3)])
        assert logic.separator_doubt(log) == (
            "The separator could not be detected for certain. With semicolon (;) as "
            "the separator, line 4 has only 3 fields, the header 4. The tool only "
            "takes a separator, though, if it splits each of the first 20 lines "
            "alike. Please choose below what separates the columns."
        )

    def test_several_lines_of_both_kinds(self, tmp_path):
        log = tmp_path / "log.csv"
        log.write_text("a,b,c\n1,2,3,4\n5,6\n7,8,9\n1,2,3,4,5\n6\n", encoding="utf-8")
        assert "lines 2 (4 fields), 3 (2 fields) and 5 (5 fields) have another " \
            "number of fields than the header (3)." in logic.separator_doubt(log)

    def test_a_chosen_separator_is_blamed_only_on_long_lines(self, tmp_path):
        # pandas fills a short line with empty cells; only a long one stops it.
        short = tmp_path / "short.csv"
        short.write_text("a;b;c\n1;2\n", encoding="utf-8")
        assert logic.separator_doubt(short, ";") is None
        long = tmp_path / "long.csv"
        long.write_text("a;b;c\n1;2\n1;2;3;4\n", encoding="utf-8")
        assert logic.separator_doubt(long, ";") == (
            "With semicolon (;) the file could not be read: Line 3 has 4 fields, "
            "the header only 3."
        )

    def test_no_doubt_where_the_lines_do_not_tell(self, tmp_path):
        log = tmp_path / "log.csv"
        log.write_text("a;b\n1;2\n", encoding="utf-8")
        assert logic.separator_doubt(log) is None
        assert logic.separator_doubt(tmp_path / "missing.csv") is None


def _log(activities, lifecycle=None) -> pd.DataFrame:
    frame = pd.DataFrame({"case": ["1"] * len(activities), "act": activities})
    if lifecycle is not None:
        frame["lifecycle:transition"] = lifecycle
    return frame


class TestFilterFinding:
    """One case per situation found under data/."""

    def test_start_and_complete_offer_the_lifecycle_filter(self):
        """BPI 2012 in small: SCHEDULE, START and COMPLETE."""
        finding = logic.read_filter_options(
            _log(["a", "a", "a", "b"], ["SCHEDULE", "START", "COMPLETE", "COMPLETE"]), "act"
        )
        choice = finding.lifecycle
        assert (choice.complete_value, choice.complete_events, choice.total_events) == (
            "COMPLETE", 2, 4
        )
        assert logic.lifecycle_label(choice) == "Keep only COMPLETE events (2 of 4 events)"
        assert logic.lifecycle_help(choice) == (
            "Besides COMPLETE the log records SCHEDULE (1) and START (1), each as an "
            "event of its own. Keeping only COMPLETE events leaves one event per execution."
        )
        assert logic.filter_note(finding) == (
            "Optional: keep only part of the log. Leave it as it is to keep all 4 events."
        )

    def test_an_empty_row_is_no_event_to_keep(self):
        """The demo log: "keep all 338 events" beside "287 of 337 events"."""
        frame = _log(["a", "a", "b"], ["START", "COMPLETE", "COMPLETE"])
        frame.loc[3] = [None, None, None]
        finding = logic.read_filter_options(frame, "act")
        assert finding.events == finding.lifecycle.total_events == 3

    def test_only_complete_offers_nothing(self):
        """Most logs: one lifecycle value, nothing to choose."""
        finding = logic.read_filter_options(_log(["a", "b"], ["complete", "complete"]), "act")
        assert finding.empty
        assert logic.filter_note(finding) == (
            "No lifecycle besides COMPLETE and no subprocesses, so all events stay."
        )

    def test_ticket_states_are_no_lifecycle(self):
        """BPI 2013 keeps ticket states in the lifecycle column, without complete."""
        finding = logic.read_filter_options(
            _log(["Accepted", "Queued"], ["In Progress", "Awaiting Assignment"]), "act"
        )
        assert finding.lifecycle is None

    def test_subprocess_prefixes_are_offered_with_their_size(self):
        finding = logic.read_filter_options(
            _log(["A_SUBMITTED", "A_ACCEPTED", "O_CREATED", "O_SENT", "W_Fix", "W_Call"]), "act"
        )
        assert [group.prefix for group in finding.prefixes] == ["A_", "O_", "W_"]
        assert logic.prefix_option_label(finding.prefixes[0]) == "A_ (2 activities, 2 events)"

    def test_many_prefixes_are_all_offered(self):
        """BPI 2015 has 16 to 17 numbered phases."""
        labels = [f"{n:02d}_HOOFD_{k}" for n in range(1, 7) for k in range(2)]
        finding = logic.read_filter_options(_log(labels), "act")
        assert len(finding.prefixes) == 6

    def test_both_filters_are_offered_together(self):
        finding = logic.read_filter_options(
            _log(["A_x", "A_y", "W_x", "W_y"], ["complete", "complete", "start", "complete"]), "act"
        )
        assert finding.lifecycle.complete_value == "complete"
        assert [group.prefix for group in finding.prefixes] == ["A_", "W_"]


class TestLabelFinding:
    def test_one_spelling_each_needs_nothing(self):
        finding = logic.read_label_variants(_log(["A", "B", "A"]), "act")
        assert finding.empty
        assert logic.NO_LABEL_VARIANTS == "Every activity is written one way only."

    def test_blank_variants_are_reported_as_merged(self):
        finding = logic.read_label_variants(_log(["Loan  received", "Loan received"]), "act")
        assert logic.variant_lines(finding.whitespace) == [
            "'Loan␣␣received' (1), 'Loan received' (1) → 'Loan received'"
        ]
        assert logic.whitespace_note(finding) == (
            "1 activity written with extra spaces, merged as the same activity "
            "(␣␣ stands for two spaces):\n- 'Loan␣␣received' (1), 'Loan received' (1) → 'Loan received'"
        )

    def test_case_variants_are_listed_for_the_user(self):
        finding = logic.read_label_variants(_log(["overheid", "overheid", "Overheid", "zorg", "Zorg"]), "act")
        assert logic.variant_lines(finding.case)[0] == "'overheid' (2), 'Overheid' (1) → 'overheid'"
        assert logic.case_note(finding) == (
            "2 activities written in upper and lower case, which the data cannot "
            "decide. Tick each that is one activity: its spellings then become the "
            "more frequent one. Without a tick, every spelling stays an activity of its own."
        )
        assert logic.case_merge_label(finding.case[0]) == "'overheid' (2), 'Overheid' (1) → 'overheid'"

    def test_the_ticks_say_which_case_variants_to_merge(self):
        finding = logic.read_label_variants(_log(["overheid", "overheid", "Overheid", "Zorg", "zorg"]), "act")
        assert [v.canonical for v in finding.case] == ["overheid", "Zorg"]
        assert logic.case_merge_choice(finding.case, [True, True]) is True
        assert logic.case_merge_choice(finding.case, [False, False]) is False
        assert logic.case_merge_choice(finding.case, [False, True]) == ("Zorg",)

    def test_long_lists_are_cut(self):
        labels = [f"a{i}" for i in range(10)] + [f"A{i}" for i in range(10)]
        lines = logic.variant_lines(logic.read_label_variants(_log(labels), "act").case, limit=3)
        assert lines[-1] == "and 7 more"


def _events(rows, *, resource=True) -> pd.DataFrame:
    """``(case, activity, timestamp, resource)`` rows under raw column names."""
    columns = ["case", "act", "ts", "res"]
    frame = pd.DataFrame(rows, columns=columns)
    return frame if resource else frame.drop(columns="res")


def _finding(frame: pd.DataFrame) -> logic.CleaningFinding:
    resource = "res" if "res" in frame.columns else None
    return logic.read_cleaning_findings(
        frame, case="case", activity="act", timestamp="ts", resource=resource
    )


class TestCleaningFinding:
    """One case per situation found under data/."""

    def test_a_clean_log_has_nothing_to_show(self):
        finding = _finding(_events([
            ["1", "A", "2024-01-01 10:00:00", "Ann"],
            ["1", "B", "2024-01-01 11:00:00", "Bob"],
        ]))
        assert finding.empty
        assert logic.cleaning_note(finding) == (
            "No duplicates and no placeholders, and every event has a case, an "
            "activity and a timestamp, so nothing is removed."
        )

    def test_a_missing_resource_is_not_called_no_missing_values(self):
        """BPI 2012: 1,332 of 19,927 events without a resource. Nothing is
        removed, but the mapping step counts them as missing values, so the
        sentence must not say there are none."""
        finding = _finding(_events([
            ["1", "A", "2024-01-01 10:00:00", None],
            ["1", "B", "2024-01-01 11:00:00", "Bob"],
        ]))
        assert finding.empty
        assert "missing values" not in logic.cleaning_note(finding)

    def test_repeats_in_one_minute_are_explained_not_judged(self):
        """BPI 2019: 'Record Service Entry Sheet' twice in the same minute."""
        finding = _finding(_events([
            ["c1", "Record Service Entry Sheet", "2018-06-29 05:19:00", "user_1"],
            ["c1", "Record Service Entry Sheet", "2018-06-29 05:19:00", "user_1"],
            ["c1", "Clear Invoice", "2018-07-05 12:13:00", "user_2"],
        ]))
        dup = finding.duplicates
        assert (dup.n, dup.activities, dup.example, dup.precision) == (
            1, (("Record Service Entry Sheet", 1),), ("c1", "Record Service Entry Sheet", 2), "minute"
        )
        assert logic.cleaning_note(finding) is None
        assert logic.duplicates_note(finding) == (
            "1 event (33.3%) equals another event of the same case in "
            "every column, at the activity 'Record Service Entry Sheet'."
        )
        help_text = logic.duplicates_help(finding)
        assert "in the case 'c1', 'Record Service Entry Sheet' occurs twice" in help_text
        assert "only precise to the minute" in help_text
        assert help_text.endswith("Without the tick, each stays an event of its own.")

    def test_repeats_in_one_millisecond_look_recorded_twice(self):
        """BPI 2016 Clicks: equal to the millisecond."""
        finding = _finding(_events([
            ["s1", "werkmap", "2015-07-05 09:29:07.957", "x"],
            ["s1", "werkmap", "2015-07-05 09:29:07.957", "x"],
            ["s1", "home", "2015-07-05 09:30:01.100", "x"],
        ]))
        assert finding.duplicates.precision == "subsecond"
        assert "more likely recorded twice" in logic.duplicates_help(finding)

    def test_placeholders_are_looked_for_in_the_resource_only(self):
        """Sepsis has a case 'NA', the hospital log an activity 'unknown'."""
        finding = _finding(_events([
            ["NA", "unknown", "2024-01-01 10:00:00", "NONE"],
            ["NA", "B", "2024-01-01 11:00:00", "NONE"],
            ["NB", "B", "2024-01-02 11:00:00", "-"],
            ["NB", "C", "2024-01-02 12:00:00", "Ann"],
        ]))
        assert finding.placeholders == (("NONE", 2), ("-", 1))
        assert not finding.missing
        assert logic.placeholder_note(finding) == (
            "For 3 events (75.0%) the resource is a placeholder: 'NONE' (2), '-' (1)."
        )
        assert "each of these values becomes a resource node" in logic.placeholder_help(finding)

    def test_one_event_without_an_activity_is_named_in_the_singular(self):
        finding = _finding(_events([
            ["1", "A", "2024-01-01 10:00:00", "Ann"],
            ["1", None, "2024-01-01 11:00:00", "Ann"],
        ]))
        assert logic.cleaning_note(finding) == (
            "1 event without activity is removed: it cannot be placed in the sequence."
        )

    def test_without_a_resource_there_are_no_placeholders(self):
        finding = _finding(_events([["1", "A", "2024-01-01 10:00:00", "-"]], resource=False))
        assert finding.placeholders == () and finding.empty

    def test_repeats_of_events_that_are_removed_anyway_are_not_asked(self):
        """WABO 4: the events without concept:name also repeat each other."""
        finding = _finding(_events([
            ["1", "A", "2024-01-01 00:00:00", "Ann"],
            ["1", None, "2024-01-01 00:00:00", "Ann"],
            ["1", None, "2024-01-01 00:00:00", "Ann"],
        ]))
        assert finding.duplicates.n == 0
        assert finding.missing == (("activity", 2),)

    def test_several_activities_are_listed_by_frequency(self):
        finding = _finding(_events([
            ["1", "Check", "2024-01-01 10:16:00", "x"],
            ["1", "Check", "2024-01-01 10:16:00", "x"],
            ["1", "Check", "2024-01-01 10:16:00", "x"],
            ["2", "Visit", "2024-01-02 10:16:00", "x"],
            ["2", "Visit", "2024-01-02 10:16:00", "x"],
        ]))
        assert "most often at 'Check' (2), 'Visit' (1)." in logic.duplicates_note(finding)
        assert "'Check' occurs three times" in logic.duplicates_help(finding)

    def test_gaps_are_removed_and_empty_rows_skipped(self):
        """WABO: events without concept:name; BPI 2014: lines of bare separators."""
        finding = _finding(_events([
            ["1", "A", "2024-01-01 10:00:00", "Ann"],
            ["1", None, "2024-01-01 11:00:00", "Ann"],
            ["1", "  ", "2024-01-01 12:00:00", "Ann"],
            [None, None, None, None],
        ]))
        assert finding.missing == (("activity", 2),)
        assert finding.empty_rows == 1 and finding.n_events == 3
        assert logic.cleaning_note(finding) == (
            "2 events without activity are removed: they cannot be placed in the "
            "sequence. 1 empty row is skipped."
        )

    def test_everything_at_once_names_each_part(self):
        finding = _finding(_events([
            ["1", "A", "2024-01-01 10:00:00", "NONE"],
            ["1", "A", "2024-01-01 10:00:00", "NONE"],
            [None, "B", "2024-01-01 11:00:00", "Ann"],
            ["2", None, None, "Ann"],
        ]))
        assert finding.duplicates.n == 1
        assert finding.placeholders == (("NONE", 2),)
        assert sum(n for _, n in finding.missing) == 3
        assert logic.cleaning_note(finding).endswith("cannot be placed in the sequence.")


def test_the_filter_choices_reach_the_config():
    config = logic.build_preprocessing_config(lifecycle_keep=["COMPLETE"], activity_prefixes=["W_"])
    assert config.lifecycle_keep == ("COMPLETE",)
    assert config.activity_keep_prefixes == ("W_",)
    empty = logic.build_preprocessing_config(lifecycle_keep=[], activity_prefixes=[])
    assert empty.lifecycle_keep is None and empty.activity_keep_prefixes is None


class TestReseedMultiselect:
    OPTIONS = ["org:role", "lifecycle:transition"]

    def test_first_run_takes_the_default(self):
        assert logic.reseed_multiselect(None, None, self.OPTIONS, self.OPTIONS) == self.OPTIONS

    def test_deliberate_deselection_survives_a_rerun(self):
        result = logic.reseed_multiselect(
            ["org:role"], tuple(self.OPTIONS), self.OPTIONS, self.OPTIONS
        )
        assert result == ["org:role"]

    def test_empty_selection_survives_a_rerun(self):
        result = logic.reseed_multiselect([], tuple(self.OPTIONS), self.OPTIONS, self.OPTIONS)
        assert result == []

    def test_new_options_restore_the_default(self):
        """Loading a second log must not leave the widget empty."""
        new_options = ["Incident ID", "Priority"]
        result = logic.reseed_multiselect(
            ["org:role"], tuple(self.OPTIONS), new_options, new_options
        )
        assert result == new_options

    def test_externally_set_value_is_respected(self):
        """A value written into the session state before the widget was ever
        seeded counts as the user's choice, not as a stale default."""
        result = logic.reseed_multiselect(["standard"], None, ["minimal", "standard"], ["minimal"])
        assert result == ["standard"]

    def test_values_outside_the_options_are_dropped(self):
        result = logic.reseed_multiselect(
            ["org:role", "gone"], tuple(self.OPTIONS), self.OPTIONS, self.OPTIONS
        )
        assert result == ["org:role"]


class TestCompanionClash:
    """No file of the export may replace the loaded log or another one."""

    def test_the_csv_beside_a_graph_named_like_the_log_is_the_log(self, tmp_path):
        source = tmp_path / "mylog.csv"
        problem = logic.companion_clash(
            str(source), str(tmp_path / "mylog.ttl"),
            with_log=True, with_vocab=False, with_report=False,
        )
        assert problem.startswith("The log you loaded and the event log CSV would be the same file")
        assert problem.endswith("Please give the graph another file name, or leave out the event log CSV.")
        # Without the CSV, nothing meets.
        assert logic.companion_clash(
            str(source), str(tmp_path / "mylog.ttl"),
            with_log=False, with_vocab=True, with_report=True,
        ) is None

    def test_a_graph_named_vocab_would_be_replaced_by_the_ontology(self, tmp_path):
        problem = logic.companion_clash(
            str(tmp_path / "log.xes"), str(tmp_path / "Vocab.ttl"),
            with_log=True, with_vocab=True, with_report=True,
        )
        assert problem.startswith("The graph and the ontology would be the same file")

    def test_no_path_no_problem(self):
        assert logic.companion_clash(
            "log.csv", " ", with_log=True, with_vocab=True, with_report=True
        ) is None


class TestCompanionLogPath:
    @pytest.mark.parametrize(
        "graph_path, expected",
        [
            ("exports/log.ttl", "exports/log.csv"),
            ("/abs/BPI_Challenge_2012.ttl", "/abs/BPI_Challenge_2012.csv"),
            ("a.b.ttl", "a.b.csv"),  # only the last suffix is replaced
            ("out", "out.csv"),  # no suffix to replace -> append one
        ],
    )
    def test_companion_log_path(self, graph_path, expected):
        assert logic.companion_log_path(graph_path) == expected

    def test_one_csv_serves_every_structure(self):
        """The table is the same whatever blocks the graph has, so no suffix."""
        assert logic.companion_log_path("exports/log.ttl") == "exports/log.csv"

    def test_a_packed_graph_keeps_its_companions_plain(self):
        """``log.nt.gz`` gets ``log.csv`` and ``log.md``, not ``log.nt.csv``."""
        assert logic.companion_log_path("exports/log.nt.gz") == "exports/log.csv"
        assert logic.report_path("exports/log.nt.gz") == "exports/log.md"
        assert logic.report_path("exports/log.nt") == "exports/log.md"


class TestFileMode:
    def test_the_default_file_is_named_after_the_log(self):
        assert logic.default_stream_path("BPI_Challenge_2019.xes") == (
            "exports/BPI_Challenge_2019.nt"
        )

    @pytest.mark.parametrize(
        "path_text, compress, expected",
        [
            ("exports/log.nt", False, "exports/log.nt"),
            ("exports/log.nt", True, "exports/log.nt.gz"),
            ("exports/log.nt.gz", False, "exports/log.nt"),  # the box decides
            ("exports/log.nt.gz", True, "exports/log.nt.gz"),  # never .gz.gz
            ("  exports/log.nt ", False, "exports/log.nt"),
            ("", True, ""),
        ],
    )
    def test_the_checkbox_decides_the_packing(self, path_text, compress, expected):
        assert logic.stream_target(path_text, compress) == expected

    @pytest.mark.parametrize("path_text", ["exports/log.nt", "log.NT", "exports/log.nt.gz"])
    def test_an_n_triples_name_is_fine(self, path_text):
        assert logic.stream_path_problem(path_text) is None

    @pytest.mark.parametrize("path_text", ["", "   ", "exports/log.ttl", "exports/log"])
    def test_anything_else_is_named_as_the_problem(self, path_text):
        assert logic.stream_path_problem(path_text)


# ---------------------------------------------------------------------------
# Progress of a mapping run
# ---------------------------------------------------------------------------
#: The callback of a run in four RMLMapper blocks of 10 s each, as map_log
#: calls it: (step that just ended, done, total, seconds since the start).
_FOUR_BLOCKS = [
    ("starting", 0, 4, 0.0),
    ("table", 1, 4, 2.0),
    ("yarrrml-parser", 2, 4, 2.5),  # the blocks are planned after this call
    ("RMLMapper block 1", 3, 7, 12.5),
    ("RMLMapper block 2", 4, 7, 22.5),
    ("RMLMapper block 3", 5, 7, 32.5),
    ("RMLMapper block 4", 6, 7, 42.5),
    ("reading", 7, 7, 80.0),
]


class TestRunProgress:
    @pytest.mark.parametrize(
        "seconds, expected",
        [(0, ""), (-3, ""), (4, "a few seconds left"), (34, "about 30 s left"),
         (56, "about 1 min left"), (95, "about 1 min 30 s left"), (130, "about 2 min left"),
         (420, "about 7 min left"), (3_900, "about 1 h 5 min left")],
    )
    def test_the_time_left_is_rounded(self, seconds, expected):
        assert logic.time_left(seconds) == expected

    def test_the_phases_are_named_in_words_without_tool_names(self):
        texts = [logic.run_progress(_FOUR_BLOCKS[:n], _FOUR_BLOCKS[n - 1][3])[1]
                 for n in range(1, len(_FOUR_BLOCKS) + 1)]
        assert texts[0] == texts[1] == "Preparing the log"
        assert texts[2] == "Creating the triples"  # how many parts, the first one tells
        assert texts[3].startswith("Creating the triples, part 2 of 4, about")
        assert texts[6].startswith("Loading the graph, about")
        assert texts[7] == "Checking the graph against the log"
        assert not any(word in " ".join(texts) for word in ("RMLMapper", "parser", "block"))

    def test_the_time_left_follows_the_pace_of_the_blocks(self):
        # After the first block: three more at 10 s, then reading at the
        # measured share of the blocks' time.
        after = logic.AFTER_BLOCKS_SHARE[logic.OUTPUT_MEMORY] * 4 * 10
        _, text = logic.run_progress(_FOUR_BLOCKS[:4], 12.5)
        assert text.endswith(logic.time_left(30 + after))
        # Five seconds into the second block, five seconds less.
        _, later = logic.run_progress(_FOUR_BLOCKS[:4], 17.5)
        assert later.endswith(logic.time_left(25 + after))

    def test_the_bar_fills_with_the_time_and_never_shows_full(self):
        fractions = [logic.run_progress(_FOUR_BLOCKS[:4], now)[0] for now in (12.5, 15.0, 20.0)]
        assert fractions == sorted(fractions)
        # Reading longer than expected: no time is promised, the bar stays short of full.
        fraction, text = logic.run_progress(_FOUR_BLOCKS[:7], 500.0)
        assert text == "Loading the graph"
        assert fraction < 1

    def test_one_block_has_no_parts(self):
        marks = [("starting", 0, 4, 0.0), ("table", 1, 4, 0.1), ("yarrrml-parser", 2, 4, 0.4)]
        assert logic.run_progress(marks, 1.0)[1] == "Creating the triples"

    def test_file_mode_ends_with_writing_the_file(self):
        marks = [(label.replace("reading", "merging"), *rest) for label, *rest in _FOUR_BLOCKS]
        assert logic.run_progress(marks[:7], 43.0, logic.OUTPUT_FILE)[1].startswith("Writing the file")
        assert logic.run_progress(marks, 50.0, logic.OUTPUT_FILE)[1] == "Writing the file"


# ---------------------------------------------------------------------------
# Epoch unit widget → config
# ---------------------------------------------------------------------------
def test_auto_epoch_unit_means_detect():
    config = logic.build_preprocessing_config(epoch_unit=logic.AUTO_EPOCH_UNIT)
    assert config.timestamp_unit is None


def test_explicit_epoch_unit_is_passed_through():
    config = logic.build_preprocessing_config(epoch_unit="ms")
    assert config.timestamp_unit == "ms"


def test_epoch_unit_defaults_to_auto():
    assert logic.build_preprocessing_config().timestamp_unit is None


# ---------------------------------------------------------------------------
# The timestamp section: what the column is, and whether anything is asked
# ---------------------------------------------------------------------------
class TestReadTimestampColumn:
    """One case per shape found in data/ (XES, ISO CSV, German, US, epoch)."""

    def test_a_parsed_column_needs_nothing(self):
        series = pd.to_datetime(pd.Series(["2011-10-01T00:38:44+02:00"]))
        reading = logic.read_timestamp_column(series)
        assert reading.kind == "parsed"
        assert not reading.naive and not reading.needs_answer
        assert logic.timestamp_note(reading) == "The file stores them as dates, e.g. '2011-10-01 00:38:44+02:00'."
        assert logic.timestamp_help(reading) is None

    def test_a_column_read_in_utc_says_so(self):
        """pm4py reads BPI 2012's 12:08:46.663+02:00 as 10:08:46.663 UTC: the
        example is not the text in the file, so the sentence names UTC."""
        series = pd.to_datetime(pd.Series(["2011-10-01T12:08:46.663+02:00"]), utc=True)
        reading = logic.read_timestamp_column(series)
        assert logic.timestamp_note(reading) == (
            "The file stores them as dates. The tool reads them in UTC, "
            "e.g. '2011-10-01 10:08:46.663000+00:00'."
        )

    def test_a_parsed_column_without_time_zone_leaves_the_zone_open(self):
        """The 15 LOGGEN logs: XES dates without an offset."""
        reading = logic.read_timestamp_column(pd.to_datetime(pd.Series(["1970-04-26T14:46:40"])))
        assert reading.naive
        # The zone is a choice with its own tooltip, not part of the sentence.
        assert "UTC" not in logic.timestamp_note(reading)

    def test_iso_text_with_a_time_zone_needs_nothing(self):
        reading = logic.read_timestamp_column(pd.Series(["2016-01-15T07:51:40+01:00"]))
        assert reading.kind == "iso" and not reading.naive
        assert logic.timestamp_note(reading) == (
            "They start with the year, e.g. '2016-01-15T07:51:40+01:00', so they are read as they are."
        )

    def test_a_value_without_a_zone_beside_offsets_leaves_the_zone_open(self):
        """The first value has an offset, a later one has none: the zone of
        that one is still open, so the choice has to be there."""
        reading = logic.read_timestamp_column(
            pd.Series(["2024-06-01 10:30:00+02:00", "2024-06-01 10:00:00"])
        )
        assert reading.naive

    def test_a_year_at_the_end_is_no_offset(self):
        """Amazon Sale Report: ``04-12-2022`` ends in ``-2022``, not in a zone."""
        assert logic.read_timestamp_column(pd.Series(["04-12-2022", "04-13-2022"])).naive

    def test_iso_text_without_a_time_zone_says_so(self):
        reading = logic.read_timestamp_column(pd.Series(["2016-01-15 07:51:40", "2015-09-15"]))
        assert reading.kind == "iso" and reading.naive
        # UTC is a sound default: the zone is a quiet choice, not a question.
        assert not reading.needs_answer
        assert "count as UTC" in logic.TIMEZONE_HELP

    def test_a_day_above_twelve_decides_day_first(self):
        """BPI 2014: the first value is ambiguous, a later one is not."""
        reading = logic.read_timestamp_column(pd.Series(["07-01-2013 08:17", "25-09-2013 08:27"]))
        assert reading.kind == "order" and not reading.needs_answer
        assert logic.timestamp_note(reading) == (
            "'25-09-2013 08:27' can only be 25 September 2013, so all dates are read day first."
        )

    def test_a_month_above_twelve_decides_month_first(self):
        """Amazon Sale Report: US dates, two- and four-digit years mixed."""
        reading = logic.read_timestamp_column(pd.Series(["04-12-2022", "04-30-22"]))
        assert reading.kind == "order"
        assert reading.order.dayfirst is False
        assert logic.timestamp_note(reading).endswith("so all dates are read month first.")

    def test_undecidable_values_ask_with_both_readings(self):
        reading = logic.read_timestamp_column(pd.Series(["05.01.2024", "06.02.2024"]))
        assert reading.kind == "ask" and reading.needs_answer
        assert logic.timestamp_note(reading) == "'05.01.2024' can be read both ways."
        assert "cannot tell" in logic.timestamp_help(reading)
        assert logic.order_choice_label(reading, True) == (
            "Day first: '05.01.2024' is 5 January 2024"
        )
        assert logic.order_choice_label(reading, False) == (
            "Month first: '05.01.2024' is 1 May 2024"
        )

    def test_conflicting_values_ask_and_say_why(self):
        reading = logic.read_timestamp_column(pd.Series(["25.03.2010", "03/26/2010"]))
        assert reading.kind == "ask"
        assert logic.timestamp_note(reading) == (
            "The column writes some dates day first and others month first. Choose how to read it."
        )
        assert "make the column uniform" in logic.timestamp_help(reading)
        assert logic.order_choice_label(reading, False) == (
            "Month first: '03/26/2010' is 26 March 2010"
        )

    def test_epoch_numbers_name_the_unit_and_the_date(self):
        reading = logic.read_timestamp_column(pd.Series([1700000000, 1700003600]))
        assert reading.kind == "epoch"
        assert reading.epoch_unit == "s"
        assert not reading.needs_answer and not reading.naive  # Unix time is UTC
        assert logic.timestamp_note(reading) == (
            "Read as Unix time in seconds: '1700000000' is 14 November 2023, 22:13 UTC."
        )

    def test_numbers_no_unit_fits_are_asked(self):
        reading = logic.read_timestamp_column(pd.Series([400000000, 400003600]))  # 1982
        assert reading.kind == "epoch" and reading.epoch_unit is None
        assert reading.needs_answer
        assert logic.timestamp_note(reading).endswith("If they are points in time, choose the unit.")
        assert "wrong column" in logic.timestamp_help(reading)

    def test_the_first_tab_is_the_first_question_else_the_first_choice(self):
        assert logic.first_open_check(["done", "choice", "done", "answer"]) == 3
        assert logic.first_open_check([None, "done", "choice", "choice"]) == 2
        assert logic.first_open_check(["done", "done", "done", "done"]) == 0


def test_time_zones_start_with_utc_and_german_time():
    zones = logic.timezone_options()
    assert zones[:2] == ("UTC", "Europe/Berlin")
    assert "Europe/Amsterdam" in zones and len(set(zones)) == len(zones)


def test_the_time_zone_note_names_the_default_briefly():
    note = logic.TIMEZONE_HELP
    assert "count as UTC" in note and "order" in note
    assert note.count(".") == 3  # the default, the choice, what it leaves alone


def test_the_chosen_time_zone_reaches_the_config():
    assert logic.build_preprocessing_config().assume_tz == "UTC"
    assert logic.build_preprocessing_config(assume_tz="Europe/Berlin").assume_tz == "Europe/Berlin"


def test_only_a_displaced_column_gets_a_line():
    renamed = {
        "Case": "case:concept:name",
        "Zeitpunkt": "time:timestamp",
        "time:timestamp": "time:timestamp (original)",
    }
    assert logic.displaced_lines(renamed) == [
        "The column 'time:timestamp' is kept as the attribute 'time:timestamp (original)', "
        "because 'Zeitpunkt' is now the timestamp."
    ]
    # Giving the roles their standard names is internal: nothing to say.
    assert logic.displaced_lines({"Case": "case:concept:name", "Act": "concept:name"}) == []


# ---------------------------------------------------------------------------
# Preprocessing result view
# ---------------------------------------------------------------------------
def _two_case_log() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "case_id": ["1", "1", "2", None],
            "activity": ["A", "B", "A", "B"],
            "timestamp": [
                "2024-01-01 10:00",
                "2024-01-01 11:00",
                "2024-01-02 10:00",
                "2024-01-02 11:00",
            ],
        }
    )


def test_format_value_writes_numbers_and_dates_the_german_way():
    assert logic.format_value(262_200) == "262,200"
    assert logic.format_value(3591.03) == "3,591.0"
    # The zone is named: the XES writes 02:38:44+02:00 for the same moment.
    assert logic.format_value(pd.Timestamp("2011-10-01 00:38:44.546", tz="UTC")) == (
        "2011-10-01 00:38:44 UTC"
    )
    assert logic.format_value(pd.Timestamp("2011-10-01 00:38:44")) == "2011-10-01 00:38:44"
    assert logic.format_value({"case:concept:name": 18_010}) == "case:concept:name: 18,010"
    assert logic.format_value({}) == "none"
    assert logic.format_value(None) == "–"


def test_report_table_puts_before_and_after_on_one_row():
    result = preprocess(
        _two_case_log(),
        PreprocessingConfig(
            mapping=ColumnMapping(case="case_id", activity="activity", timestamp="timestamp")
        ),
    )
    rows = {row["Figure"]: row for row in logic.report_table(
        result.report_before, result.report_after
    )}
    assert rows["Events"]["Before preprocessing"] == "4"
    assert rows["Events"]["After preprocessing"] == "3"
    assert rows["Missing values"]["Before preprocessing"] == "case:concept:name: 1"
    assert rows["Missing values"]["After preprocessing"] == "none"


def test_log_glance_names_what_the_metrics_leave_out():
    report = preprocess(
        _two_case_log(),
        PreprocessingConfig(
            mapping=ColumnMapping(case="case_id", activity="activity", timestamp="timestamp")
        ),
    ).report_after
    assert logic.log_glance(report) == [
        ("Resources", "none"),
        ("Events per case", "1.5 on average"),
        ("Time span", "1 January 2024 to 2 January 2024"),
    ]


def _shaped_log() -> pd.DataFrame:
    """Three cases. Case 1 lists its events out of time order, case 2 has
    two events at the same time (file order decides), case 3 one event."""
    t = pd.Timestamp
    return pd.DataFrame(
        {
            CASE_COLUMN: ["1", "1", "1", "2", "2", "3"],
            ACTIVITY_COLUMN: ["C", "A", "B", "A", "D", "A"],
            TIMESTAMP_COLUMN: [
                t("2024-01-01 12:00", tz="UTC"),
                t("2024-01-01 10:00", tz="UTC"),
                t("2024-01-01 11:00", tz="UTC"),
                t("2024-01-02 09:00", tz="UTC"),
                t("2024-01-02 09:00", tz="UTC"),
                t("2024-01-03 08:00", tz="UTC"),
            ],
        }
    )


def test_case_shape_takes_first_and_last_activity_in_time_order():
    shape = logic.case_shape(_shaped_log())
    assert shape.starts == (("A", 3),)
    # Case 1 ends with C (latest), case 2 with D (same time, later in the
    # file), case 3 with its only event; ties in the count go by name.
    assert shape.ends == (("A", 1), ("C", 1), ("D", 1))
    assert shape.events == (1, 2.0, 3)
    assert shape.seconds == (0.0, 0.0, 7200.0)


def test_duration_words_takes_the_largest_unit_it_fills():
    assert logic.duration_words(0) == "0 seconds"
    assert logic.duration_words(1) == "1 second"
    assert logic.duration_words(59) == "59 seconds"
    assert logic.duration_words(12 * 60) == "12 minutes"
    assert logic.duration_words(5 * 3600 + 600) == "5 hours"
    assert logic.duration_words(9 * 86_400 + 3600) == "9 days"


def test_log_glance_with_the_case_shape_gives_ranges_medians_and_ends():
    report = preprocess(
        _two_case_log(),
        PreprocessingConfig(
            mapping=ColumnMapping(case="case_id", activity="activity", timestamp="timestamp")
        ),
    ).report_after
    shape = logic.CaseShape(
        starts=(("A", 9),),
        ends=(("E", 5), ("F", 2), ("G", 1), ("H", 1), ("I", 1)),
        events=(1, 2.5, 175),
        seconds=(1, 9 * 86_400, 137 * 86_400),
    )
    rows = dict(logic.log_glance(report, shape, "Ties."))
    assert rows["Events per case"] == "1 to 175, median 2.5"
    assert rows["Case duration"] == "1 second to 137 days, median 9 days"
    assert rows["Cases start with"] == "A (9)"
    # three activities by name, the rest counted
    assert rows["Cases end with"] == "E (5), F (2), G (1) and 2 other activities"
    assert rows["Events with the same case and timestamp"] == "Ties."
    same = logic.CaseShape(starts=(), ends=(), events=(3, 3.0, 3), seconds=(0, 0, 0))
    rows = dict(logic.log_glance(report, same))
    assert rows["Events per case"] == "3" and rows["Case duration"] == "0 seconds"
    assert "Cases start with" not in rows and "Events with the same case and timestamp" not in rows
    assert logic.case_shape(pd.DataFrame()) is None


def _lifecycle_log(timestamps) -> pd.DataFrame:
    """Case 1: A started and completed, then B completed twice in a row.
    Case 2: A completed. The rows of case 1 are not in time order."""
    return pd.DataFrame(
        {
            "case": ["1", "1", "1", "1", "2"],
            "act": ["A", "A", "B", "B", "A"],
            "ts": timestamps,
            LIFECYCLE_COLUMN: ["COMPLETE", "START", "COMPLETE", "COMPLETE", "COMPLETE"],
        }
    )


def test_lifecycle_loops_count_with_and_without_the_filter():
    t = pd.Timestamp
    df = _lifecycle_log(
        [t("2024-01-01 11:00"), t("2024-01-01 10:00"), t("2024-01-01 12:00"),
         t("2024-01-01 13:00"), t("2024-01-02 10:00")]
    )
    loops = logic.lifecycle_loops(df, "case", "act", "ts", "COMPLETE")
    # In time order case 1 is A START, A COMPLETE, B, B: three transitions,
    # two of them loops. Without START, only B to B is left.
    assert loops == logic.LifecycleLoops(transitions=3, loops=2, loops_complete_only=1)
    finding = logic.read_filter_options(df, "act")
    assert logic.lifecycle_help(finding.lifecycle, loops).endswith(
        "Now 2 of the 3 directly-follows steps (66.7%) lead from an activity back "
        "to itself. With the filter, 1 remains, activities carried out again."
    )


def test_lifecycle_loops_need_timestamps_that_are_already_dates():
    df = _lifecycle_log(["11:00", "10:00", "12:00", "13:00", "10:00"])
    assert logic.lifecycle_loops(df, "case", "act", "ts", "COMPLETE") is None
    assert logic.lifecycle_loops(df, None, "act", "ts", "COMPLETE") is None
    finding = logic.read_filter_options(df, "act")
    without = logic.lifecycle_help(finding.lifecycle, None)
    assert without == logic.lifecycle_help(finding.lifecycle, logic.LifecycleLoops(4, 0, 0))
    assert "back to itself" not in without


def test_action_lines_leave_out_the_renames():
    result = preprocess(
        _two_case_log(),
        PreprocessingConfig(
            mapping=ColumnMapping(case="case_id", activity="activity", timestamp="timestamp")
        ),
    )
    lines = logic.action_lines(result.actions_log, result.renamed_columns)
    assert result.renamed_columns
    assert not any("in the graph" in line for line in lines)
    assert any("1 event without case" in line for line in lines)
    assert len(lines) == len(result.actions_log) - len(result.renamed_columns)


def test_markdown_escape_keeps_column_names_literal():
    assert logic.markdown_escape("Spalte '__seq__' $x") == r"Spalte '\_\_seq\_\_' \$x"


def test_only_a_column_that_varies_within_a_case_can_order_its_events():
    df = pd.DataFrame({
        "case": ["1", "1", "2", "2"],
        "registered": ["2024-01-01", "2024-01-01", "2024-02-01", "2024-02-01"],  # one per case
        "start": ["2024-01-01 10:00", "2024-01-01 11:00", "2024-02-01 09:00", "2024-02-01 09:30"],
    })
    assert not logic.varies_within_cases(df, "case", "registered")
    assert logic.varies_within_cases(df, "case", "start")


def test_a_column_label_says_its_values_or_why_it_adds_little():
    from elkg.gui.steps.widgets import _column_option_label

    counts = {"org:role": 6, "id": 1_000, "flag": 1, "notes": 0, "note": 12, "__seq__": 3}
    assert _column_option_label("org:role", "values", counts) == "org:role (6 values)"
    assert _column_option_label("flag", "constant", counts) == "flag (always the same)"
    assert _column_option_label("id", "unique", counts) == "id (almost one value per event)"
    assert _column_option_label("notes", "empty", counts) == "notes (empty)"
    assert _column_option_label("note", "values", counts, {"note": 340}) == (
        "note (12 values, up to 340 characters)"
    )
    assert _column_option_label("__seq__", "values", counts) == r"\_\_seq\_\_ (3 values)"


def test_missing_rows_show_the_name_in_the_file_but_judge_by_the_role():
    rows = logic.missing_rows(
        {"org_resource": 2}, {"org_resource": "org:resource"}, GraphOptions(),
        {"org:resource": "resource"},
    )
    assert rows == [("resource", "2", logic.missing_effect("org:resource", GraphOptions()))]
    assert rows[0][2].startswith("No edge to a resource")


def test_missing_rows_say_what_the_graph_lacks_for_each_column():
    empty = {"org_resource": 18_010, "org_role": 0, "dauer_min": 4, "case_REG_DATE": 2}
    names = {"org_resource": "org:resource", "dauer_min": "dauer min", "case_REG_DATE": "case:REG_DATE"}
    rows = logic.missing_rows(empty, names, GraphOptions())
    # columns without a gap are left out, names as in the file
    assert [(name, n) for name, n, _ in rows] == [
        ("org:resource", "18,010"), ("dauer min", "4"), ("case:REG_DATE", "2"),
    ]
    effects = {name: effect for name, _, effect in rows}
    assert effects["org:resource"] == (
        "No edge to a resource (elkg:hasResource). "
        "Directly-follows between resources passes over these events."
    )
    assert effects["dauer min"].startswith("No value of this column (elkg:hasAttributeValue).")
    assert effects["case:REG_DATE"] == "Their case has no value of this column."
    literal = GraphOptions(resource="literal", attributes="literal")
    assert logic.missing_effect("org:resource", literal) == "No resource literal (elkg:resourceValue)."
    assert logic.missing_effect("dauer min", literal) == "No value of this column (attr: literal)."
    # without directly-follows nothing passes over the events
    assert "passes over" not in logic.missing_effect("org:resource", GraphOptions(resource="event"))


# ---------------------------------------------------------------------------
# The legends under the drawings
# ---------------------------------------------------------------------------
def _shapes(items) -> list[str]:
    return [item.shape for item in items]


def test_the_schema_legend_names_only_the_shapes_the_schema_draws():
    full = GraphOptions.preset("full")
    assert _shapes(logic.schema_legend(full)) == ["filled", "outlined", "loop"]
    # The minimal preset stores resource and timestamp as literals.
    assert "dashed" in _shapes(logic.schema_legend(GraphOptions.preset("minimal")))
    across = full.override(chains_across_cases=True)
    assert _shapes(logic.schema_legend(across))[-1] == "across"
    every_event = full.override(
        activity="event", resource="event", timestamp="event", attributes="event", event_chain=False
    )
    assert _shapes(logic.schema_legend(every_event)) == ["filled"]


def test_a_legend_leaves_out_a_kind_the_log_has_no_column_for():
    only_resource_literal = GraphOptions.preset("full").override(resource="literal")
    counts = logic.SchemaCounts(
        cases=2, events=4, activities=2, resources=None, timestamps=4,
        event_attribute_columns=0, case_attribute_columns=0, attribute_values=0,
    )
    assert "dashed" in _shapes(logic.schema_legend(only_resource_literal))
    assert "dashed" not in _shapes(logic.schema_legend(only_resource_literal, counts))
    assert "dashed" not in _shapes(logic.preview_legend(only_resource_literal, counts))


def test_the_preview_legend_starts_with_the_frame_of_a_case():
    items = logic.preview_legend(GraphOptions.preset("full"))
    assert _shapes(items) == ["frame", "filled", "outlined"]
    assert items[0].meaning == "one case, with what exists only for it"


def test_the_preview_legend_names_violet_only_where_the_trace_crosses():
    """Across cases the preview draws only the trace, so without it no violet."""
    across = GraphOptions(chains_across_cases=True)
    assert "across" in _shapes(logic.preview_legend(across))
    assert "across" not in _shapes(logic.preview_legend(across.override(event_chain=False)))


def test_role_statuses_mark_what_is_open():
    assert logic.role_statuses("c", "a", "t", "r") == {
        "case": "done", "activity": "done", "timestamp": "done", "resource": "done",
    }
    missing_case = logic.role_statuses(None, "a", "t", NO_RESOURCE_OPTION)
    assert missing_case["case"] == "answer"
    assert missing_case["resource"] == "choice"  # optional, may stay empty
    twice = logic.role_statuses("x", "x", "t", "r")
    assert twice["case"] == twice["activity"] == "answer"
    assert logic.role_statuses("c", "a", "t", "r", timestamp_alternatives=True)["timestamp"] == "choice"


class TestPresetNote:
    SIZES = {"minimal": 1_000, "standard": 1_150, "full": 1_465}

    def test_each_preset_says_what_it_adds_and_how_much_larger_the_graph_gets(self):
        assert logic.preset_note("minimal", self.SIZES).startswith("Minimal: cases and their events")
        assert logic.preset_note("standard", self.SIZES).endswith(
            "Estimated for this log: about 15% more triples than Minimal."
        )
        full = logic.preset_note("full", self.SIZES)
        assert full.startswith("Full: Standard, plus each timestamp as a node")
        # +27 % rounds to the nearest 5 %: the sizes are estimates
        assert full.endswith("Estimated for this log: about 25% more triples than Standard.")

    def test_without_figures_or_for_a_custom_mix(self):
        assert "more triples" not in logic.preset_note("full", {})
        assert logic.preset_note("standard", {"minimal": 1_000, "standard": 1_001}).endswith(
            "about as many triples as Minimal."
        )
        assert logic.preset_note(logic.CUSTOM_PRESET, self.SIZES).startswith("Custom: your own mix")

    def test_every_preset_has_a_text(self):
        from elkg.mapping import GRAPH_VARIANTS

        assert list(logic.PRESET_CONTENTS) == list(GRAPH_VARIANTS)


def test_the_pattern_note_says_what_the_run_keeps():
    activities = [("A_Submit", 5), ("Loan  offer", 3), ("Loan offer", 1)] + [
        (f"W_{i}", 1) for i in range(10)
    ]
    kind, text = logic.pattern_note(activities, "Loan offer|W_.*")
    assert kind == "ok"
    # both blank spellings count, as in the run; eight names, then the rest
    assert text.startswith("Keeps 12 of 13 activities (14 of 19 events): Loan␣␣offer, Loan offer,")
    assert "and 4 more. Leaves out: A\\_Submit." in text
    assert logic.pattern_note(activities, "Z")[0] == "warning"
    kind, text = logic.pattern_note(activities, "(A")
    assert kind == "error" and "not a valid regular expression" in text


class TestFigureChanges:
    """The lines under the figures of step 2: why each one went down."""

    @staticmethod
    def _report(events, cases, activities, variants):
        from types import SimpleNamespace

        return SimpleNamespace(
            n_events=events, n_cases=cases, n_activities=activities, n_variants=variants
        )

    def test_nothing_changed_says_nothing(self):
        report = self._report(10, 2, 3, 2)
        assert logic.figure_changes(report, report, [], []) == []

    def test_events_without_an_activity_and_a_blank_variant(self):
        from elkg.preprocessing.cleaning import LabelVariant
        from elkg.preprocessing.pipeline import Removal

        lines = logic.figure_changes(
            self._report(337, 40, 15, 11),
            self._report(334, 40, 14, 10),
            [Removal("missing", 3, (("concept:name", 3),))],
            [LabelVariant("W_Call after offers", (("W_Call after offers", 36), ("W_Call  after offers", 6)))],
        )
        assert lines == [
            "3 events without an activity were removed (tab “Duplicates & missing values”).",
            "1 activity fewer: 'W_Call after offers' was also written with extra spaces, "
            "and the spellings were merged (tab “Activity names”).",
            "1 variant fewer, as a result of the changes above.",
        ]

    def test_a_filter_that_empties_cases_and_activities(self):
        from elkg.preprocessing.cleaning import LabelVariant
        from elkg.preprocessing.pipeline import Removal

        lines = logic.figure_changes(
            self._report(100, 10, 8, 5),
            self._report(60, 7, 4, 5),
            [Removal("prefix", 40)],
            [LabelVariant("overheid", (("overheid", 2), ("Overheid", 1)))],
        )
        assert lines == [
            "40 events were removed because their activity is outside the chosen "
            "subprocesses (tab “Filters”).",
            "1 activity fewer: 'overheid' was also written as 'Overheid', and the spellings "
            "were merged (tab “Activity names”).",
            "3 activities fewer: all their events were removed.",
            "3 cases fewer: all their events were removed.",
        ]

