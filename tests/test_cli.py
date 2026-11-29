"""Tests for the command-line interface.

Driven through :func:`elkg.cli.main` with an explicit argv, so no subprocess is
needed and failures surface as ordinary tracebacks. Every test that maps runs
RMLMapper and is marked ``rml``.
"""

from __future__ import annotations

import gzip
import re

import pytest
from rdflib import Graph

from elkg.cli import main

CSV = (
    "case_id,activity,timestamp,resource,status\n"
    "1,A,2024-01-01 10:00,r1,open\n"
    "1,B,2024-01-01 11:00,r2,open\n"
    "1,C,2024-01-01 12:00,r1,done\n"
    "2,A,2024-01-02 09:00,r2,open\n"
    "2,C,2024-01-02 10:00,r2,done\n"
)


@pytest.fixture
def log(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text(CSV, encoding="utf-8")
    return str(path)


@pytest.mark.rml
def test_run_writes_a_parseable_graph(log, tmp_path, capsys):
    out = tmp_path / "graph.ttl"
    assert main(["run", log, "--out", str(out)]) == 0
    assert out.is_file()
    assert len(Graph().parse(out, format="turtle")) > 0
    assert "Preprocessed: 5 events / 2 cases" in capsys.readouterr().out


@pytest.mark.rml
def test_run_auto_detects_the_column_roles(log, tmp_path):
    """No --case/--activity/--timestamp given: the CLI has nobody to ask."""
    out = tmp_path / "graph.ttl"
    assert main(["run", log, "--out", str(out)]) == 0
    assert out.is_file()


@pytest.mark.rml
def test_explicit_roles_win_over_detection(log, tmp_path):
    out = tmp_path / "graph.ttl"
    assert main(["run", log, "--out", str(out), "--case", "resource"]) == 0
    graph = Graph().parse(out, format="turtle")
    # cases are now the two resources, not the two case ids
    assert any("case/r1" in str(s) for s in graph.subjects())


@pytest.mark.rml
def test_variant_changes_the_graph_size(log, tmp_path):
    sizes = {}
    for variant in ("minimal", "full"):
        out = tmp_path / f"{variant}.ttl"
        assert main(["run", log, "--out", str(out), "--variant", variant]) == 0
        sizes[variant] = len(Graph().parse(out, format="turtle"))
    assert sizes["minimal"] < sizes["full"]


def _dumped(log, tmp_path, *options) -> str:
    spec = tmp_path / "mapping.yaml"
    assert main(["run", log, "--dump-mapping", str(spec), *options]) == 0
    return spec.read_text(encoding="utf-8")


def test_block_options_override_the_preset(log, tmp_path):
    text = _dumped(log, tmp_path, "--variant", "minimal", "--timestamp-level", "chain", "--no-event-chain")
    assert "timestamp_directly_follows:" in text  # switched on over the preset
    assert "  directly_follows:" not in text  # switched off over the preset
    assert "case_follows:" not in text  # as in the preset


def test_unset_block_options_leave_the_preset_alone(log, tmp_path):
    assert _dumped(log, tmp_path, "--variant", "standard") == _dumped(
        log, tmp_path, "--variant", "standard", "--resource-level", "chain", "--case-order"
    )


def test_nodes_per_event_can_be_asked_for(log, tmp_path):
    text = _dumped(log, tmp_path, "--activity-level", "event", "--resource-level", "event")
    assert "base:event/$(case_concept_name)/$(__seq_of__concept_name)/activity" in text
    assert "base:event/$(case_concept_name)/$(__seq_of__org_resource)/resource" in text
    assert "activity_directly_follows:" not in text and "resource_directly_follows:" not in text
    assert "activity_directly_follows:" in _dumped(log, tmp_path, "--activity-level", "chain")


def test_the_activity_can_be_a_literal(log, tmp_path):
    text = _dumped(log, tmp_path, "--activity-level", "literal")
    assert "elkg:activityValue" in text
    assert "elkg:hasActivity" not in text and "elkg:Activity" not in text
    assert "activity_directly_follows:" not in text


def test_an_invalid_level_is_an_argparse_error(log, tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["run", log, "--dump-mapping", str(tmp_path / "m.yaml"), "--resource-level", "nodes"])
    assert exit_info.value.code == 2
    assert "--resource-level" in capsys.readouterr().err


@pytest.mark.rml
def test_provenance_names_the_building_blocks(log, tmp_path):
    out = tmp_path / "graph.ttl"
    assert main(["run", log, "--out", str(out), "--provenance", "--no-back-edge"]) == 0
    text = out.read_text(encoding="utf-8")
    assert "custom(event_chain=on, case_back_edge=off" in text


def test_dry_run_estimates_without_writing(log, tmp_path, capsys):
    out = tmp_path / "graph.ttl"
    assert main(["run", log, "--out", str(out), "--dry-run"]) == 0
    assert not out.exists()
    assert "Estimate:" in capsys.readouterr().out


@pytest.mark.rml
def test_the_estimate_is_an_upper_bound(log, tmp_path, capsys):
    out = tmp_path / "graph.ttl"
    main(["run", log, "--out", str(out)])
    text = capsys.readouterr().out
    estimated = int(text.split("at most ")[1].split(" triple")[0].replace(",", ""))
    produced = int(text.split("Mapped: ")[1].split(" triples")[0].replace(",", ""))
    assert produced <= estimated


@pytest.mark.rml
def test_format_follows_the_output_suffix(log, tmp_path):
    out = tmp_path / "graph.nt"
    assert main(["run", log, "--out", str(out)]) == 0
    assert "@prefix" not in out.read_text(encoding="utf-8")


@pytest.mark.rml
def test_explicit_format_wins_over_the_suffix(log, tmp_path):
    out = tmp_path / "graph.ttl"
    assert main(["run", log, "--out", str(out), "--format", "nt"]) == 0
    assert "@prefix" not in out.read_text(encoding="utf-8")


@pytest.mark.rml
def test_extra_outputs_land_next_to_the_graph(log, tmp_path):
    out = tmp_path / "out" / "graph.ttl"
    assert main(["run", log, "--out", str(out), "--log-csv", "--report"]) == 0
    assert (tmp_path / "out" / "graph.csv").is_file()
    report = (tmp_path / "out" / "graph.md").read_text(encoding="utf-8")
    # what the preprocessing did, then the graph
    assert "## Preprocessing" in report and "### What the preprocessing did" in report
    assert report.index("## Preprocessing") < report.index("## Graph")


@pytest.mark.rml
def test_provenance_is_opt_in(log, tmp_path):
    plain, traced = tmp_path / "a.ttl", tmp_path / "b.ttl"
    main(["run", log, "--out", str(plain)])
    main(["run", log, "--out", str(traced), "--provenance"])
    # wasGeneratedBy only ever comes from add_provenance. (Checking the bare
    # "prov:" prefix would have been wrong while resources were typed prov:Agent;
    # the check stays on the class rather than on the namespace.)
    assert "prov:wasGeneratedBy" not in plain.read_text(encoding="utf-8")
    assert "prov:wasGeneratedBy" in traced.read_text(encoding="utf-8")


@pytest.mark.rml
def test_ontology_is_opt_in_and_lands_beside_the_graph(log, tmp_path):
    out = tmp_path / "out" / "graph.ttl"
    main(["run", log, "--out", str(out)])
    assert not (out.parent / "vocab.ttl").exists()

    main(["run", log, "--out", str(out), "--ontology"])
    vocab = out.parent / "vocab.ttl"
    assert vocab.is_file()
    # It travels *beside* the graph, never inside it. Schema nodes in the data
    # would collect hundreds of thousands of edges and skew any graph analysis.
    assert "owl:Class" not in out.read_text(encoding="utf-8")
    assert "owl:Class" in vocab.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "args, message",
    [
        (["--out", "{dir}/log.ttl", "--log-csv"],
         "the log being read and the event log CSV (--log-csv) would be the same file"),
        (["--out", "{dir}/vocab.ttl", "--ontology"],
         "the graph (--out) and the ontology (--ontology) would be the same file"),
        (["--out", "{dir}/g.ttl", "--report", "{dir}/g.csv", "--log-csv"],
         "the event log CSV (--log-csv) and the report (--report) would be the same file"),
        (["--dump-mapping", "{dir}/log.csv"],
         "the log being read and the mapping (--dump-mapping) would be the same file"),
    ],
)
def test_no_file_of_a_run_replaces_the_log_or_another_one(log, tmp_path, capsys, args, message):
    """``--log-csv`` beside ``log.ttl`` is ``log.csv``: it replaced the log it
    was made from. Refused before anything is read or written."""
    before = (tmp_path / "log.csv").read_bytes()
    argv = ["run", log] + [a.format(dir=tmp_path) for a in args]
    assert main(argv) == 1
    assert message in capsys.readouterr().err
    assert (tmp_path / "log.csv").read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["log.csv"]


def test_dump_mapping_writes_yarrrml_and_stops(log, tmp_path):
    out, spec = tmp_path / "graph.ttl", tmp_path / "mapping.yaml"
    assert main(["run", log, "--out", str(out), "--dump-mapping", str(spec)]) == 0
    assert not out.exists()
    text = spec.read_text(encoding="utf-8")
    assert "mappings:" in text
    assert "referenceFormulation: csv" in text


def test_missing_mapping_tools_are_a_clean_error(log, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", str(tmp_path / "nope.jar"))
    assert main(["run", log, "--out", str(tmp_path / "g.ttl")]) == 1
    assert "python -m elkg setup" in capsys.readouterr().err


def test_setup_is_a_subcommand():
    from elkg.cli import build_parser

    args = build_parser().parse_args(["setup", "--tools-dir", "somewhere"])
    assert args.command == "setup"
    assert args.tools_dir == "somewhere"


def test_a_mapping_of_ones_own_cannot_be_passed_in(log, tmp_path, capsys):
    # The tool generates the mapping; writing YARRRML by hand is not what it
    # is for. --dump-mapping still shows what it generates.
    with pytest.raises(SystemExit) as exit_info:
        main(["run", log, "--out", str(tmp_path / "g.ttl"), "--mapping", "own.yml"])
    assert exit_info.value.code == 2
    assert "--mapping" in capsys.readouterr().err


@pytest.mark.rml
def test_activity_prefix_filter(log, tmp_path, capsys):
    out = tmp_path / "graph.ttl"
    assert main(["run", log, "--out", str(out), "--activity-prefix", "A"]) == 0
    assert "Preprocessed: 2 events" in capsys.readouterr().out


@pytest.mark.rml
def test_max_value_cardinality_shrinks_the_graph(log, tmp_path):
    big, lean = tmp_path / "big.ttl", tmp_path / "lean.ttl"
    main(["run", log, "--out", str(big)])
    main(["run", log, "--out", str(lean), "--max-value-cardinality", "1"])
    assert len(Graph().parse(lean, format="turtle")) < len(
        Graph().parse(big, format="turtle")
    )


def test_inspect_prints_the_quality_table(log, capsys):
    assert main(["inspect", log]) == 0
    out = capsys.readouterr().out
    assert "| Events | 5 |" in out
    assert "| Cases | 2 |" in out


def test_a_missing_file_is_a_clean_error(tmp_path, capsys):
    assert main(["run", str(tmp_path / "nope.csv")]) == 1
    assert "Error:" in capsys.readouterr().err


def test_an_unreadable_role_choice_is_a_clean_error(log, tmp_path, capsys):
    assert main(["run", log, "--out", str(tmp_path / "g.ttl"), "--case", "nope"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_a_log_with_no_events_left_fails_loudly(log, tmp_path, capsys):
    code = main(["run", log, "--out", str(tmp_path / "g.ttl"), "--activity-prefix", "ZZZ"])
    assert code == 1
    assert "left not a single event" in capsys.readouterr().err


@pytest.mark.rml
def test_quiet_prints_only_the_path(log, tmp_path, capsys):
    out = tmp_path / "graph.ttl"
    assert main(["run", log, "--out", str(out), "--quiet"]) == 0
    assert capsys.readouterr().out.strip() == str(out.resolve())


@pytest.mark.rml
def test_warnings_go_to_stderr(tmp_path, capsys):
    path = _undecidable_dates(tmp_path)
    assert main(["run", str(path), "--out", str(tmp_path / "g.ttl")]) == 0
    captured = capsys.readouterr()
    assert "cannot be told apart" in captured.err
    assert "cannot be told apart" not in captured.out


FLAT_CSV = (
    "case_id,activity,timestamp\n"
    "1,A,2024-01-01 10:00\n"
    "2,B,2024-01-02 10:00\n"
    "3,C,2024-01-03 10:00\n"
)


def test_inspect_says_when_a_table_has_no_traces(tmp_path, capsys):
    """One event per case is a finding, and the table alone does not show it."""
    path = tmp_path / "flat.csv"
    path.write_text(FLAT_CSV, encoding="utf-8")
    assert main(["inspect", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Events per case" in out
    assert "holds no sequences" in out


def test_run_warns_about_a_flat_log_on_stderr(tmp_path, capsys):
    path = tmp_path / "flat.csv"
    path.write_text(FLAT_CSV, encoding="utf-8")
    assert main(["run", str(path), "--dry-run"]) == 0
    assert "holds no sequences" in capsys.readouterr().err


def test_an_ordinary_log_gets_no_shape_warning(log, capsys):
    assert main(["inspect", log]) == 0
    out = capsys.readouterr().out
    assert "holds no sequences" not in out and "stays thin" not in out
    assert "swapped" not in out and "Sequences that long" not in out


def test_run_warns_when_case_id_and_resource_look_swapped(tmp_path, capsys):
    """Two people handling 30 cases, read with the roles the wrong way round."""
    rows = ["case_id,activity,timestamp,resource"]
    for case in range(30):
        rows.append(f"{case},A,2024-01-01 10:{case:02d},{'ab'[case % 2]}")
        rows.append(f"{case},B,2024-01-01 11:{case:02d},{'ab'[case % 2]}")
    path = tmp_path / "swapped.csv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    argv = ["run", str(path), "--dry-run", "--case", "resource", "--resource", "case_id"]
    assert main(argv) == 0
    err = capsys.readouterr().err
    assert "30 different resources, but only 2 cases" in err


def test_run_warns_when_the_activity_column_looks_like_an_id(tmp_path, capsys):
    """A number per event picked as the activity, as it happened with BPI 2014."""
    rows = ["case_id,step_no,activity,timestamp"]
    for event in range(60):
        rows.append(f"{event // 6},{100000 + event},{'AB'[event % 2]},2024-01-01 10:{event:02d}")
    path = tmp_path / "numbers.csv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert main(["run", str(path), "--dry-run", "--activity", "step_no"]) == 0
    err = capsys.readouterr().err
    assert "60 different activities in 60 events" in err
    assert "--activity" in err


def _undecidable_dates(tmp_path):
    path = tmp_path / "german.csv"
    path.write_text(
        "case_id,activity,timestamp\n1,A,05.01.2024 10:00\n1,B,06.02.2024 11:00\n",
        encoding="utf-8",
    )
    return path


def test_run_warns_about_ambiguous_dates(tmp_path, capsys):
    """The date warning has to reach the command line too, on stderr."""
    assert main(["run", str(_undecidable_dates(tmp_path)), "--dry-run"]) == 0
    err = capsys.readouterr().err
    assert "cannot be told apart" in err
    assert "--monthfirst" in err


@pytest.mark.parametrize("flag", ["--dayfirst", "--monthfirst"])
def test_an_explicit_order_silences_it(tmp_path, capsys, flag):
    assert main(["run", str(_undecidable_dates(tmp_path)), "--dry-run", flag]) == 0
    assert "cannot be told apart" not in capsys.readouterr().err


def test_dayfirst_and_monthfirst_exclude_each_other(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["run", str(_undecidable_dates(tmp_path)), "--dayfirst", "--monthfirst"])
    assert exc.value.code == 2


def test_case_variants_are_warned_about_and_merged_on_request(tmp_path, capsys):
    path = tmp_path / "case.csv"
    path.write_text(
        "case_id,activity,timestamp\n"
        "1,Overheid,2024-01-01 10:00\n1,overheid,2024-01-01 11:00\n2,overheid,2024-01-02 10:00\n",
        encoding="utf-8",
    )
    assert main(["run", str(path), "--dry-run"]) == 0
    captured = capsys.readouterr()
    assert "differ only in upper and lower case" in captured.err
    assert "--merge-case-variants" in captured.err
    assert main(["run", str(path), "--dry-run", "--merge-case-variants"]) == 0
    captured = capsys.readouterr()
    assert "differ only in upper and lower case" not in captured.err


def test_case_variants_can_be_merged_one_activity_at_a_time(tmp_path, capsys):
    from elkg.cli import build_parser, command_tokens
    from elkg.mapping import GraphOptions
    from elkg.preprocessing import PreprocessingConfig

    path = tmp_path / "case.csv"
    path.write_text(
        "case_id,activity,timestamp\n"
        "1,Overheid,2024-01-01 10:00\n1,overheid,2024-01-01 11:00\n"
        "2,Zorg,2024-01-02 10:00\n2,zorg,2024-01-02 11:00\n",
        encoding="utf-8",
    )
    assert main(["run", str(path), "--dry-run", "--merge-case-variant", "OVERHEID"]) == 0
    captured = capsys.readouterr()
    assert "differ only in upper and lower case" not in captured.err
    with pytest.raises(SystemExit) as exc:
        main(["run", str(path), "--merge-case-variants", "--merge-case-variant", "zorg"])
    assert exc.value.code == 2

    config = PreprocessingConfig(merge_case_variants=("overheid", "Zorg"))
    tokens = command_tokens("log.csv", config, GraphOptions(), out="g.ttl")
    assert tokens[tokens.index("--merge-case-variant") + 1] == "overheid"
    assert build_parser().parse_args(tokens).merge_case_variant == ["overheid", "Zorg"]


def test_a_timestamp_column_beside_a_standard_one(tmp_path, capsys):
    """--timestamp on a log that already has time:timestamp used to crash."""
    path = tmp_path / "log.csv"
    path.write_text(
        "case:concept:name,concept:name,time:timestamp,finished\n"
        "1,A,2024-01-01,2024-02-01 10:00\n"
        "1,B,2024-01-02,2024-02-01 11:00\n",
        encoding="utf-8",
    )
    spec = tmp_path / "m.yaml"
    assert main(["run", str(path), "--timestamp", "finished", "--dump-mapping", str(spec)]) == 0
    assert "time_timestamp_original" in spec.read_text(encoding="utf-8")


def test_a_timestamp_column_without_dates_fails_in_plain_words(log, tmp_path, capsys):
    out = tmp_path / "graph.ttl"
    assert main(["run", log, "--out", str(out), "--timestamp", "status"]) == 1
    err = capsys.readouterr().err
    assert "'status' chosen as the timestamp hardly reads as a date" in err


DUPLICATE_CSV = (
    "case_id,activity,timestamp,resource\n"
    "1,Check,2024-01-01 10:16,NONE\n"
    "1,Check,2024-01-01 10:16,NONE\n"
    "1,Visit,2024-01-01 10:40,Ann\n"
    "2,Check,2024-01-02 09:00,Ann\n"
)


def test_duplicates_and_placeholders_are_named_until_decided(tmp_path, capsys):
    """Without a flag both are handled the safe way and named on stderr."""
    path = tmp_path / "dups.csv"
    path.write_text(DUPLICATE_CSV, encoding="utf-8")
    assert main(["run", str(path), "--dry-run"]) == 0
    captured = capsys.readouterr()
    assert "Preprocessed: 4 events" in captured.out
    assert "--drop-duplicates" in captured.err
    assert "--no-resource-placeholders-as-missing" in captured.err

    decided = ["--drop-duplicates", "--resource-placeholders-as-missing"]
    assert main(["run", str(path), "--dry-run", *decided]) == 0
    captured = capsys.readouterr()
    assert "Preprocessed: 3 events" in captured.out
    assert "Warning" not in captured.err

    kept = ["--no-drop-duplicates", "--no-resource-placeholders-as-missing"]
    assert main(["run", str(path), "--dry-run", *kept]) == 0
    captured = capsys.readouterr()
    assert "Preprocessed: 4 events" in captured.out
    assert "Warning" not in captured.err


# ---------------------------------------------------------------------------
# --stream: the same graph, merged on disk
# ---------------------------------------------------------------------------
@pytest.mark.rml
def test_stream_writes_the_sorted_lines_of_the_n_triples_export(log, tmp_path, capsys):
    plain, streamed = tmp_path / "main.nt", tmp_path / "stream.nt"
    assert main(["run", log, "--out", str(plain)]) == 0
    assert main(["run", log, "--stream", "--out", str(streamed)]) == 0
    expected = sorted(set(plain.read_bytes().splitlines(keepends=True)))
    assert streamed.read_bytes() == b"".join(expected)
    text = capsys.readouterr().out
    counts = [
        int(part.split(" triples")[0].replace(",", "")) for part in text.split("Mapped: ")[1:]
    ]
    assert counts == [len(expected), len(expected)]


@pytest.mark.rml
def test_stream_compresses_a_target_ending_in_gz(log, tmp_path):
    plain, packed = tmp_path / "graph.nt", tmp_path / "packed" / "graph.nt.gz"
    assert main(["run", log, "--stream", "--out", str(plain)]) == 0
    assert main(["run", log, "--stream", "--out", str(packed), "--report", "--log-csv"]) == 0
    assert gzip.decompress(packed.read_bytes()) == plain.read_bytes()
    assert sorted(p.name for p in packed.parent.iterdir()) == [
        "graph.csv",
        "graph.md",
        "graph.nt.gz",
    ]
    assert "| Triples |" in (packed.parent / "graph.md").read_text(encoding="utf-8")


def test_only_the_stream_writes_a_compressed_file(log, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["run", log, "--out", "graph.nt.gz"]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("Error: ") and "--stream" in captured.err
    assert "Preprocessed" not in captured.out


def test_the_block_size_sets_the_blocks_of_the_estimate(log, capsys):
    assert main(["run", log, "--dry-run"]) == 0
    assert "1 RMLMapper block)" in capsys.readouterr().out
    assert main(["run", log, "--dry-run", "--block-size", "1"]) == 0
    assert "5 RMLMapper blocks)" in capsys.readouterr().out


@pytest.mark.parametrize("value", ["0", "-5", "viele"])
def test_the_block_size_is_a_whole_number_above_zero(log, value):
    with pytest.raises(SystemExit) as exit_info:
        main(["run", log, "--block-size", value])
    assert exit_info.value.code == 2


@pytest.mark.rml
def test_the_block_size_leaves_the_graph_alone(log, tmp_path, capsys):
    for path in ("main", "stream"):
        default, small = tmp_path / f"{path}.nt", tmp_path / f"{path}_small.nt"
        stream = ["--stream"] if path == "stream" else []
        assert main(["run", log, *stream, "--out", str(default)]) == 0
        assert main(["run", log, *stream, "--out", str(small), "--block-size", "1"]) == 0
        assert sorted(small.read_bytes().splitlines()) == sorted(default.read_bytes().splitlines())
    text = capsys.readouterr().out
    assert text.count("(RMLMapper, 1 block") == 2
    assert text.count("(RMLMapper, 2 blocks") == 2  # one block per case


@pytest.mark.rml
def test_stream_defaults_to_n_triples(log, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["run", log, "--stream"]) == 0
    assert (tmp_path / "exports" / "log.nt").is_file()


@pytest.mark.parametrize("extra", [["--format", "turtle"], ["--out", "graph.ttl"]])
def test_stream_refuses_what_it_cannot_write_before_preprocessing(
    log, tmp_path, monkeypatch, capsys, extra
):
    monkeypatch.chdir(tmp_path)
    assert main(["run", log, "--stream", *extra]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("Error: ")
    assert "Preprocessed" not in captured.out
    assert not (tmp_path / "exports").exists() and not (tmp_path / "graph.ttl").exists()


def test_stream_dry_run_names_the_disk_it_needs(log, tmp_path, capsys):
    out = tmp_path / "graph.nt"
    assert main(["run", log, "--stream", "--out", str(out), "--dry-run"]) == 0
    assert not out.exists()
    # Written like the GUI's figure: small logs in kB or MB, not "~0.0 GB".
    assert re.search(r"up to ~[0-9.,]+ [KMG]?B on disk", capsys.readouterr().out)


@pytest.mark.rml
def test_stream_keeps_the_other_outputs(log, tmp_path, capsys):
    out = tmp_path / "out" / "graph.nt"
    options = ["--provenance", "--log-csv", "--ontology", "--quiet"]
    assert main(["run", log, "--stream", "--out", str(out), *options]) == 0
    assert (out.parent / "graph.csv").is_file()
    assert (out.parent / "vocab.ttl").is_file()
    assert "http://www.w3.org/ns/prov#wasGeneratedBy" in out.read_text(encoding="utf-8")
    assert capsys.readouterr().out.strip() == str(out.resolve())


@pytest.mark.rml
def test_stream_writes_the_report_of_the_main_path(log, tmp_path):
    """Read back from the file; rows with equal counts may come in another order."""
    plain, streamed = tmp_path / "main" / "graph.nt", tmp_path / "stream" / "graph.nt"
    assert main(["run", log, "--out", str(plain), "--report"]) == 0
    assert main(["run", log, "--stream", "--out", str(streamed), "--report"]) == 0
    expected, plain_command = (plain.parent / "graph.md").read_text(encoding="utf-8").split(
        "## Repeat on the command line"
    )
    report, command = (streamed.parent / "graph.md").read_text(encoding="utf-8").split(
        "## Repeat on the command line"
    )
    # Only the main path has the graph in memory to check against the log.
    expected, check = expected.split("## Check against the log")
    assert "14 of 14 figures agree." in check and "| ✗" not in check
    assert "## Check against the log" not in report
    assert "## Preprocessing" in report and "| Triples |" in report
    assert sorted(report.splitlines()) == sorted(expected.splitlines())
    # Each report ends with the command that made it.
    assert "--stream" in command and "--stream" not in plain_command


def test_a_tight_bound_points_to_the_stream(log, monkeypatch, capsys):
    import elkg.cli

    monkeypatch.setattr(elkg.cli, "machine_memory", lambda: 1_000)
    assert main(["run", log, "--dry-run"]) == 0
    assert "--stream" in capsys.readouterr().err
    monkeypatch.setattr(elkg.cli, "machine_memory", lambda: 10**15)
    assert main(["run", log, "--dry-run"]) == 0
    assert "Warning" not in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Options the GUI's command line needs, and the command itself
# ---------------------------------------------------------------------------
def test_a_dropped_column_is_left_out_of_the_graph(log, tmp_path):
    assert "status" in _dumped(log, tmp_path)
    assert "status" not in _dumped(log, tmp_path, "--drop-column", "status")


def test_only_attribute_columns_of_the_log_can_be_dropped(log, tmp_path, capsys):
    assert main(["run", log, "--drop-column", "nope", "--dry-run"]) == 1
    assert "no column 'nope'" in capsys.readouterr().err
    assert main(["run", log, "--drop-column", "concept:name", "--dry-run"]) == 1
    assert "carries a column role" in capsys.readouterr().err


def test_no_resource_keeps_the_resource_column_out_of_its_role(log, tmp_path, capsys):
    assert "hasResource" in _dumped(log, tmp_path)
    mapping = _dumped(
        log, tmp_path, "--case", "case_id", "--activity", "activity",
        "--timestamp", "timestamp", "--no-resource",
    )
    assert "hasResource" not in mapping and "resource" in mapping  # an attribute now
    assert main(["run", log, "--resource", "resource", "--no-resource", "--dry-run"]) == 1
    assert "contradict" in capsys.readouterr().err


def test_the_separator_can_be_given_by_name(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text(CSV.replace(",", ";"), encoding="utf-8")
    assert "status" in _dumped(str(path), tmp_path, "--separator", "semicolon")
    with pytest.raises(SystemExit):
        main(["run", str(path), "--separator", "x", "--dry-run"])


def test_the_command_says_what_was_set_and_parses_back():
    from elkg.cli import build_parser, command_tokens, format_command
    from elkg.mapping import GraphOptions
    from elkg.preprocessing import ColumnMapping, PreprocessingConfig

    config = PreprocessingConfig(
        mapping=ColumnMapping(case="id", activity="task", timestamp="when"),
        csv_sep=";",
        dayfirst=True,
        assume_tz="Europe/Berlin",
        lifecycle_keep=("complete",),
        activity_keep_prefixes=("A_", "W_"),
        drop_duplicate_events=True,
        resource_placeholders_as_missing=False,
        merge_case_variants=False,
    )
    options = GraphOptions.preset("standard").override(
        case_back_edge=False, chains_across_cases=True
    )
    tokens = command_tokens(
        "data/my log.csv", config, options, out="exports/my log.ttl",
        base="http://example.org/x/", dropped=["note"], no_resource=True,
        log_csv="exports/my log.csv", report="elsewhere/r.md",
    )
    assert tokens[:2] == ["run", "data/my log.csv"]
    # the closest preset, then only what differs from it
    assert tokens[tokens.index("--variant") + 1] == "standard"
    assert "--no-back-edge" in tokens and "--chains-across-cases" in tokens
    assert "--timestamp-level" not in tokens and "--no-resource" in tokens
    assert tokens[tokens.index("--separator") + 1] == "semicolon"
    # a companion at its default place needs no path, another one does
    assert tokens[tokens.index("--log-csv") + 1] == "--report"
    assert tokens[tokens.index("--report") + 1] == "elsewhere/r.md"
    assert "--ontology" not in tokens
    build_parser().parse_args(tokens)

    text = format_command(["python", "-m", "elkg", *tokens])
    assert text.startswith("python -m elkg run 'data/my log.csv' \\\n  --case id \\\n")
    assert "--out 'exports/my log.ttl'" in text


def test_no_command_for_what_the_cli_cannot_say():
    from dataclasses import replace

    from elkg.cli import command_tokens
    from elkg.mapping import GraphOptions
    from elkg.preprocessing import PreprocessingConfig

    plain = PreprocessingConfig()
    assert command_tokens("log.csv", plain, GraphOptions(), out="g.ttl") is not None
    # the CLI has no switch for this: rather no command than one for another run
    odd = replace(plain, merge_whitespace_variants=False)
    assert command_tokens("log.csv", odd, GraphOptions(), out="g.ttl") is None
    # a value argparse would read as an option
    leading = replace(plain, activity_keep_prefixes=("-x",))
    assert command_tokens("log.csv", leading, GraphOptions(), out="g.ttl") is None


def test_turtle_into_a_path_ending_in_nt_is_said_explicitly():
    from elkg.cli import command_tokens
    from elkg.mapping import GraphOptions
    from elkg.preprocessing import PreprocessingConfig

    tokens = command_tokens("log.csv", PreprocessingConfig(), GraphOptions(), out="g.nt")
    assert tokens[-2:] == ["--format", "turtle"]
    streamed = command_tokens(
        "log.csv", PreprocessingConfig(), GraphOptions(), out="g.nt.gz", stream=True
    )
    assert "--format" not in streamed and "--stream" in streamed


def test_a_log_without_a_case_or_activity_column_says_which_options_name_them(tmp_path, capsys):
    """Seen on BPI 2014 Detail_Change: the columns were listed, what to do was not."""
    log = tmp_path / "log.csv"
    log.write_text("alpha,beta,timestamp\nx,y,2024-01-01\nx,z,2024-01-02\n", encoding="utf-8")
    assert main(["run", str(log), "--out", str(tmp_path / "out.ttl")]) == 1
    error = capsys.readouterr().err
    assert "No column was found or chosen for the case ID and activity." in error
    assert "]. Name the columns with --case <column> and --activity <column>." in error
    assert "'alpha', 'beta'" in error


def test_an_error_without_missing_roles_gets_no_hint():
    from elkg.cli import _role_hint
    from elkg.preprocessing import SchemaError

    assert _role_hint(SchemaError("something else")) == ""


@pytest.mark.rml
def test_short_iris_write_prefixes_and_a_base_and_the_same_graph(log, tmp_path):
    full, short = tmp_path / "full.ttl", tmp_path / "short.ttl"
    assert main(["run", log, "--out", str(full)]) == 0
    assert main(["run", log, "--out", str(short), "--short-iris"]) == 0
    text = short.read_text(encoding="utf-8")
    assert "@base <http://example.org/elkg/> ." in text and "case:1" in text
    assert short.stat().st_size < full.stat().st_size
    assert set(Graph().parse(short, format="turtle")) == set(Graph().parse(full, format="turtle"))


@pytest.mark.parametrize("extra", [["--stream"], ["--format", "nt"], ["--out", "graph.nt"]])
def test_short_iris_are_refused_for_n_triples_before_preprocessing(
    log, tmp_path, monkeypatch, capsys, extra
):
    monkeypatch.chdir(tmp_path)
    assert main(["run", log, "--short-iris", *extra]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("Error: --short-iris writes Turtle")
    assert "Preprocessed" not in captured.out


def test_the_command_repeats_short_iris():
    from elkg.cli import build_parser, command_tokens
    from elkg.mapping import GraphOptions
    from elkg.preprocessing import PreprocessingConfig

    tokens = command_tokens("log.csv", PreprocessingConfig(), GraphOptions(), out="g.ttl", short_iris=True)
    assert "--short-iris" in tokens and build_parser().parse_args(tokens).short_iris
    plain = command_tokens("log.csv", PreprocessingConfig(), GraphOptions(), out="g.ttl")
    assert "--short-iris" not in plain


def test_activities_can_be_kept_by_a_regular_expression(log, capsys):
    assert main(["run", log, "--dry-run", "--activity-pattern", "[AC]"]) == 0
    assert "Preprocessed: 4 events / 2 cases" in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--activity-pattern", "(A"], "not a valid regular expression"),
        (["--activity-pattern", "A.*", "--activity-prefix", "A"], "not allowed with argument"),
    ],
)
def test_a_pattern_that_cannot_work_ends_before_the_run(log, capsys, extra, message):
    with pytest.raises(SystemExit) as exc:
        main(["run", log, "--dry-run", *extra])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("pattern", ["A_.*", "-x.*", "^(A_|W_) .*$", "(?i)a'b"])
def test_the_command_repeats_the_pattern(pattern):
    """Also a pattern with a leading "-", blanks or a quote: one token, quoted
    for the shell, read back as it was."""
    import shlex

    from elkg.cli import _preprocessing_config, build_parser, command_tokens, format_command
    from elkg.mapping import GraphOptions
    from elkg.preprocessing import PreprocessingConfig

    config = PreprocessingConfig(activity_keep_pattern=pattern)
    tokens = command_tokens("log.csv", config, GraphOptions(), out="g.ttl")
    assert tokens is not None and f"--activity-pattern={pattern}" in tokens
    assert _preprocessing_config(build_parser().parse_args(tokens)).activity_keep_pattern == pattern
    # as the shell reads the command in the report
    words = shlex.split(format_command(tokens).replace("\\\n", " "))
    assert f"--activity-pattern={pattern}" in words


def test_the_version_is_the_one_of_the_package(capsys):
    """``--version`` and the provenance read ``elkg.__version__``; it must be
    the version ``pyproject.toml`` gives the package, or the two drift apart."""
    import tomllib
    from pathlib import Path

    import elkg

    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert elkg.__version__ == declared
    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out.strip() == f"elkg {declared}"
