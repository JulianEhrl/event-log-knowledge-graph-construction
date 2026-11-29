"""Tests for the export pipeline: target resolution, filesystem policy, output."""

from __future__ import annotations

import pandas as pd
import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, XSD

from elkg.export import (
    ExportConfig,
    ExportError,
    export_graph,
    export_log,
    export_ontology,
    export_report,
    graph_report,
)
from elkg.mapping import ELKG, GraphOptions, MappingResult, generate_default_mapping
from elkg.preprocessing import ACTIVITY_COLUMN, CASE_COLUMN, TIMESTAMP_COLUMN, preprocess

BASE = "http://example.org/elkg/"


def _small_graph() -> Graph:
    """Two cases with their events, the shape a mapping run produces.

    Built by hand, so the export tests need neither Java nor RMLMapper.
    """
    graph = Graph()
    graph.bind("elkg", str(ELKG))
    for case, times in {"1": ["10:00", "11:00", "12:00"], "2": ["09:00", "10:00"]}.items():
        case_iri = URIRef(f"{BASE}case/{case}")
        graph.add((case_iri, RDF.type, ELKG.Case))
        previous = None
        for seq, time in enumerate(times):
            event = URIRef(f"{BASE}event/{case}/{seq}")
            graph.add((event, RDF.type, ELKG.Event))
            graph.add((event, ELKG.hasCase, case_iri))
            graph.add(
                (event, ELKG.timestampValue, Literal(f"2012-01-01T{time}:00+00:00", datatype=XSD.dateTime))
            )
            if previous is not None:
                graph.add((previous, ELKG.directlyFollows, event))
            previous = event
    return graph


@pytest.fixture
def simple_graph() -> Graph:
    return _small_graph()


@pytest.fixture
def result() -> MappingResult:
    graph = _small_graph()
    return MappingResult(graph=graph, n_triples=len(graph))


# --- happy path -----------------------------------------------------------------
def test_export_writes_parseable_turtle(result, tmp_path):
    exported = export_graph(result, tmp_path / "graph.ttl")
    reloaded = Graph().parse(exported.path, format="turtle")
    assert set(reloaded) == set(result.graph)


def test_export_accepts_graph_and_mapping_result(result, tmp_path):
    from_result = export_graph(result, tmp_path / "a.ttl")
    from_graph = export_graph(result.graph, tmp_path / "b.ttl")
    assert from_result.n_triples == from_graph.n_triples == len(result.graph)
    assert from_result.path.read_bytes() == from_graph.path.read_bytes()


def test_result_metadata(result, tmp_path):
    exported = export_graph(result, tmp_path / "graph.ttl")
    assert exported.path == (tmp_path / "graph.ttl").resolve()
    assert exported.format == "turtle"
    assert exported.n_triples == len(result.graph)
    assert exported.file_size_bytes == exported.path.stat().st_size > 0
    assert exported.duration_s >= 0


def test_summary_shape(result, tmp_path):
    summary = export_graph(result, tmp_path / "graph.ttl").summary()
    lines = summary.splitlines()
    assert lines[0] == "Steps performed:"
    assert all(line.startswith("  - ") for line in lines[1:-1])
    assert lines[-1].startswith("Result: ")
    assert "triples" in lines[-1]


def test_prefixes_preserved(result, tmp_path):
    exported = export_graph(result, tmp_path / "graph.ttl")
    text = exported.path.read_text(encoding="utf-8")
    assert "@prefix elkg: <http://example.org/elkg/vocab#> ." in text


def test_empty_graph_export(tmp_path):
    exported = export_graph(Graph(), tmp_path / "empty.ttl")
    assert exported.n_triples == 0
    assert exported.path.exists()
    assert len(Graph().parse(exported.path, format="turtle")) == 0


# --- target resolution / precedence ----------------------------------------------
def test_target_argument_wins_over_config_path(result, tmp_path):
    argument_path = tmp_path / "argument.ttl"
    config_path = tmp_path / "config.ttl"
    exported = export_graph(result, argument_path, config=ExportConfig(path=config_path))
    assert exported.path == argument_path.resolve()
    assert not config_path.exists()
    assert "from the call" in exported.actions_log[0]


def test_config_path_is_used_without_an_argument(result, tmp_path):
    config_path = tmp_path / "config.ttl"
    exported = export_graph(result, config=ExportConfig(path=config_path))
    assert exported.path == config_path.resolve()
    assert "from ExportConfig" in exported.actions_log[0]


def test_no_target_anywhere_raises(result):
    with pytest.raises(ExportError, match=r"No output target"):
        export_graph(result)


# --- format ----------------------------------------------------------------------
def test_unsupported_format_raises(tmp_path):
    with pytest.raises(ExportError, match=r"Unsupported output format 'n3'"):
        export_graph(Graph(), tmp_path / "graph.n3", config=ExportConfig(format="n3"))


# --- filesystem policy -------------------------------------------------------------
def test_creates_parent_dirs_and_logs(tmp_path):
    nested = tmp_path / "a" / "b" / "graph.ttl"
    exported = export_graph(Graph(), nested)
    assert nested.exists()
    assert any("Created the parent directory" in action for action in exported.actions_log)


def test_make_parents_false_raises(tmp_path):
    nested = tmp_path / "missing" / "graph.ttl"
    with pytest.raises(ExportError, match=r"does not exist"):
        export_graph(Graph(), nested, config=ExportConfig(make_parents=False))
    assert not nested.exists()


def test_overwrite_default_replaces_and_logs(result, tmp_path):
    path = tmp_path / "graph.ttl"
    export_graph(Graph(), path)
    exported = export_graph(result, path)
    assert any("replaced the existing file" in action for action in exported.actions_log)
    assert len(Graph().parse(path, format="turtle")) == exported.n_triples


def test_overwrite_false_raises(tmp_path):
    path = tmp_path / "graph.ttl"
    export_graph(Graph(), path)
    with pytest.raises(ExportError, match=r"already exists"):
        export_graph(Graph(), path, config=ExportConfig(overwrite=False))


def test_directory_path_raises(tmp_path):
    with pytest.raises(ExportError, match=r"is a directory, not a file"):
        export_graph(Graph(), tmp_path)


# --- atomic writes ---------------------------------------------------------------
def test_failed_export_leaves_the_previous_file_intact(result, tmp_path):
    """The whole point of writing to a scratch file first."""
    target = tmp_path / "graph.ttl"
    target.write_text("# a previous, good export\n", encoding="utf-8")

    def explode(*args, **kwargs):
        raise MemoryError("simulated out-of-memory during serialization")

    result.graph.serialize = explode
    with pytest.raises(MemoryError):
        export_graph(result, target)

    assert target.read_text(encoding="utf-8") == "# a previous, good export\n"
    assert not (tmp_path / "graph.ttl.part").exists()  # scratch file cleaned up


def test_successful_export_leaves_no_scratch_file(result, tmp_path):
    target = tmp_path / "graph.ttl"
    export_graph(result, target)
    assert target.exists()
    assert list(tmp_path.glob("*.part")) == []


def test_filesystem_failure_becomes_export_error(result, tmp_path):
    """A parent that is a file only fails at write time and must not leak a traceback."""
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(ExportError) as excinfo:
        export_graph(result, blocker / "graph.ttl")
    assert "Cannot write" in str(excinfo.value)


# --- companion event log ---------------------------------------------------------
def test_export_log_writes_a_readable_csv(standard_log_df, tmp_path):
    target = tmp_path / "log.csv"
    result = export_log(standard_log_df, target)

    assert result.path == target.resolve()
    assert result.n_events == 5
    assert result.n_cases == 2
    assert result.file_size_bytes > 0

    written = pd.read_csv(target)
    assert list(written.columns) == list(standard_log_df.columns)  # verbatim headers
    assert len(written) == 5
    assert "Unnamed: 0" not in written.columns  # no index column


def test_export_log_accepts_renamed_columns(standard_log_df, tmp_path):
    """Adapting headers for a downstream consumer is the caller's job."""
    target = tmp_path / "log.csv"
    renamed = standard_log_df.rename(columns={CASE_COLUMN: "caseID"})
    export_log(renamed, target)
    assert "caseID" in pd.read_csv(target).columns


def test_export_log_via_config_path(standard_log_df, tmp_path):
    target = tmp_path / "nested" / "log.csv"
    result = export_log(standard_log_df, config=ExportConfig(path=target))
    assert target.exists()  # parent created by make_parents
    assert any("Created the parent directory" in a for a in result.actions_log)


def test_export_log_without_target_raises(standard_log_df):
    with pytest.raises(ExportError) as excinfo:
        export_log(standard_log_df)
    assert "No target given for the event log" in str(excinfo.value)


def test_export_log_respects_overwrite_false(standard_log_df, tmp_path):
    target = tmp_path / "log.csv"
    target.write_text("keep me", encoding="utf-8")
    with pytest.raises(ExportError):
        export_log(standard_log_df, target, config=ExportConfig(overwrite=False))
    assert target.read_text(encoding="utf-8") == "keep me"


def test_export_log_summary_mentions_counts(standard_log_df, tmp_path):
    result = export_log(standard_log_df, tmp_path / "log.csv")
    assert "5 events / 2 cases" in result.summary()


# ---------------------------------------------------------------------------
# N-Triples as a second serialization
# ---------------------------------------------------------------------------
def test_ntriples_is_a_supported_format(simple_graph, tmp_path):
    target = tmp_path / "graph.nt"
    result = export_graph(simple_graph, target, config=ExportConfig(format="nt"))
    assert result.format == "nt"
    assert target.is_file()
    text = target.read_text(encoding="utf-8")
    # One triple per line, no prefix block.
    assert len([line for line in text.splitlines() if line.strip()]) == len(simple_graph)
    assert "@prefix" not in text


def test_ntriples_round_trips_to_the_same_triples(simple_graph, tmp_path):
    target = tmp_path / "graph.nt"
    export_graph(simple_graph, target, config=ExportConfig(format="nt"))
    reloaded = Graph()
    reloaded.parse(target, format="nt")
    assert set(reloaded) == set(simple_graph)


def test_an_unknown_format_still_names_the_valid_ones(simple_graph, tmp_path):
    with pytest.raises(ExportError, match="turtle"):
        export_graph(simple_graph, tmp_path / "g.xml", config=ExportConfig(format="rdfxml"))


# ---------------------------------------------------------------------------
# Graph report
# ---------------------------------------------------------------------------
def test_graph_report_counts_triples_and_classes(simple_graph):
    text = graph_report(simple_graph)
    assert f"| Triples | {len(simple_graph):,} |" in text
    assert "## Instances per class" in text


@pytest.mark.rml
def test_graph_report_names_the_directly_follows_levels(mapped):
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["c1", "c1", "c1"],
            ACTIVITY_COLUMN: ["A", "B", "A"],
            TIMESTAMP_COLUMN: pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-03"], utc=True
            ),
        }
    )
    result = mapped(df, generate_default_mapping(df))
    text = graph_report(result.graph, title="Mini")
    assert text.startswith("# Mini")
    assert "## Directly-follows edges per node level" in text
    assert "elkg:Event" in text
    # 3 events in one case -> 2 event-level edges
    assert "| elkg:Event | 2 |" in text


def test_export_report_writes_a_file(simple_graph, tmp_path):
    path = export_report(simple_graph, tmp_path / "out" / "report.md")
    assert path.is_file()
    assert path.read_text(encoding="utf-8").startswith("# Graph report")


def test_export_report_leaves_no_partial_file(simple_graph, tmp_path):
    export_report(simple_graph, tmp_path / "report.md")
    assert not list(tmp_path.glob("*.part"))


def test_the_report_opens_with_what_the_preprocessing_did(
    simple_graph, tmp_path, standard_log_df
):
    """The provenance of the cleaning, next to the graph it produced."""
    prep = preprocess(standard_log_df)
    path = export_report(simple_graph, tmp_path / "log.md", title="log.csv", preprocessing=prep)
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# log.csv\n\n## Preprocessing\n\n5 → 5 events, 2 → 2 cases.")
    assert "- Sorted the events by case ID and timestamp" in text
    assert "### Warnings\n\nNone." in text
    assert "| Figure | Before preprocessing | After preprocessing |" in text
    assert text.index("## Preprocessing") < text.index("## Graph") < text.index("| Triples |")


def test_without_preprocessing_the_report_is_the_graph_report(simple_graph):
    assert graph_report(simple_graph, preprocessing=None) == graph_report(simple_graph)
    assert "Vorverarbeitung" not in graph_report(simple_graph)


# --- the vocabulary as a standalone artefact ----------------------------------
def test_export_ontology_writes_a_parsable_tbox(tmp_path):
    path = export_ontology(tmp_path / "vocab.ttl")
    vocab = Graph().parse(path, format="turtle")
    assert len(vocab) > 0
    # It describes the vocabulary, so it must mention terms the graphs use.
    assert "hasAttributeValue" in path.read_text(encoding="utf-8")
    assert not list(tmp_path.glob("*.part"))


def test_export_ontology_obeys_the_filesystem_policy(tmp_path):
    target = tmp_path / "vocab.ttl"
    export_ontology(target)
    with pytest.raises(ExportError, match="already exists"):
        export_ontology(target, config=ExportConfig(overwrite=False))


_FORMS = {
    "full": GraphOptions(),
    "minimal": GraphOptions.preset("minimal"),
    "literal": GraphOptions(resource="literal", timestamp="literal", attributes="literal"),
    "per event": GraphOptions(activity="event", resource="event", timestamp="event", attributes="event"),
    "across": GraphOptions(chains_across_cases=True),
}


@pytest.mark.rml
@pytest.mark.parametrize("name", sorted(_FORMS))
def test_the_turtle_export_is_rdflibs_turtle_byte_for_byte(stress_log_df, mapped, name, tmp_path):
    """The export skips rdflib's prefix searches that cannot succeed; the file
    must still be exactly what rdflib's own Turtle serializer writes."""
    graph = mapped(stress_log_df, generate_default_mapping(stress_log_df, options=_FORMS[name])).graph
    expected = _fresh(graph).serialize(format="turtle").encode("utf-8")
    export_graph(_fresh(graph), tmp_path / "graph.ttl")
    assert (tmp_path / "graph.ttl").read_bytes() == expected


def _fresh(graph):
    """A copy with its own prefix table: serializing binds prefixes in place."""
    copy = Graph()
    for prefix, namespace in graph.namespaces():
        copy.bind(prefix, namespace, override=True, replace=True)
    for triple in graph:
        copy.add(triple)
    return copy


def test_clashing_files_compares_resolved_paths_without_case(tmp_path, monkeypatch):
    from elkg.export.targets import clashing_files

    monkeypatch.chdir(tmp_path)
    assert clashing_files([("a", "x.csv"), ("b", None), ("c", "y.csv")]) == []
    (clash,) = clashing_files([("a", "x.csv"), ("b", str(tmp_path / "sub" / ".." / "X.CSV"))])
    assert clash[:2] == ("a", "b")
    assert str(clash[2]).casefold() == str(tmp_path.resolve() / "x.csv").casefold()

