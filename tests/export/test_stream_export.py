"""Tests for export_streamed: the export rules of export_graph around the streaming path."""

from __future__ import annotations

import gzip

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, RDFS, XSD
from rdflib.plugins.serializers.nt import _nt_row

from elkg.export import (
    ExportConfig,
    ExportError,
    export_report,
    export_streamed,
    file_report,
    graph_report,
)
from elkg.export import pipeline
from elkg.mapping import ELKG, GRAPH_VARIANTS, MappingError, generate_default_mapping

BASE = "http://example.org/elkg/"


def test_turtle_is_refused_before_anything_runs(standard_log_df, tmp_path):
    with pytest.raises(ExportError, match="N-Triples"):
        export_streamed(
            standard_log_df,
            generate_default_mapping(standard_log_df),
            tmp_path / "graph.ttl",
            config=ExportConfig(format="turtle"),
        )
    assert list(tmp_path.iterdir()) == []


def test_a_target_is_required(standard_log_df):
    with pytest.raises(ExportError, match="No output target"):
        export_streamed(standard_log_df, generate_default_mapping(standard_log_df))


def test_a_directory_is_not_a_target(standard_log_df, tmp_path):
    with pytest.raises(ExportError, match="directory"):
        export_streamed(standard_log_df, generate_default_mapping(standard_log_df), tmp_path)


def test_a_failed_run_keeps_the_previous_file_and_its_own_error(
    standard_log_df, tmp_path, monkeypatch
):
    target = tmp_path / "graph.nt"
    target.write_text("vorherige gute Datei\n", encoding="utf-8")

    def broken(df, mapping, destination, **kwargs):
        destination.write_text("halb geschrieben", encoding="utf-8")
        raise MappingError("RMLMapper ist fehlgeschlagen: simuliert")

    monkeypatch.setattr(pipeline, "stream_log", broken)
    # A MappingError is a ValueError; it must not come back as "invalid path".
    with pytest.raises(MappingError, match="simuliert"):
        export_streamed(standard_log_df, generate_default_mapping(standard_log_df), target)
    assert target.read_text(encoding="utf-8") == "vorherige gute Datei\n"
    assert [p.name for p in tmp_path.iterdir()] == ["graph.nt"]


def test_a_full_disk_is_an_export_error(standard_log_df, tmp_path, monkeypatch):
    def full(df, mapping, destination, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(pipeline, "stream_log", full)
    with pytest.raises(ExportError, match="No space left"):
        export_streamed(
            standard_log_df, generate_default_mapping(standard_log_df), tmp_path / "graph.nt"
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.rml
def test_the_file_holds_the_graph_of_the_main_path(standard_log_df, mapped, tmp_path):
    document = generate_default_mapping(standard_log_df)
    result, exported = export_streamed(standard_log_df, document, tmp_path / "out" / "graph.nt")
    expected = sorted({_nt_row(t).encode() for t in mapped(standard_log_df, document).graph})
    assert exported.path.read_bytes() == b"".join(expected)
    assert exported.format == "nt"
    assert exported.n_triples == result.n_triples == len(expected)
    assert exported.file_size_bytes == exported.path.stat().st_size
    assert any("Created" in action for action in exported.actions_log)
    assert [p.name for p in exported.path.parent.iterdir()] == ["graph.nt"]


@pytest.mark.rml
def test_a_target_ending_in_gz_is_compressed(standard_log_df, mapped, tmp_path):
    document = generate_default_mapping(standard_log_df)
    _, packed = export_streamed(standard_log_df, document, tmp_path / "graph.nt.gz")
    expected = sorted({_nt_row(t).encode() for t in mapped(standard_log_df, document).graph})
    assert gzip.decompress(packed.path.read_bytes()) == b"".join(expected)
    assert packed.file_size_bytes == packed.path.stat().st_size
    assert "(nt, gzip, " in packed.actions_log[-1]
    assert [p.name for p in tmp_path.iterdir()] == ["graph.nt.gz"]  # no .part left


def test_the_file_report_reads_a_compressed_file(tmp_path):
    plain = _sorted_file(_report_graph(), tmp_path / "graph.nt")
    packed = tmp_path / "graph.nt.gz"
    packed.write_bytes(gzip.compress(plain.read_bytes()))
    assert file_report(packed, title="t") == file_report(plain, title="t")


# ---------------------------------------------------------------------------
# The report, read back from the file
# ---------------------------------------------------------------------------
def _report_graph() -> Graph:
    """Classes, a chain per level, attribute values with their type, an untyped chain."""
    graph = Graph()
    events = [URIRef(f"{BASE}event/1/{i}") for i in range(3)]
    for event in events:
        graph.add((event, RDF.type, ELKG.Event))
    graph.add((events[0], ELKG.directlyFollows, events[1]))
    graph.add((events[1], ELKG.directlyFollows, events[2]))
    activities = [URIRef(f"{BASE}activity/{name}") for name in ("A", "B")]
    for activity in activities:
        graph.add((activity, RDF.type, ELKG.Activity))
        graph.add((activity, RDFS.label, Literal(str(activity)[-1], datatype=XSD.string)))
    graph.add((activities[0], ELKG.directlyFollows, activities[1]))
    graph.add((activities[1], ELKG.directlyFollows, activities[0]))
    attribute = URIRef(f"{BASE}attribute/lifecycle%3Atransition")
    graph.add((attribute, RDF.type, ELKG.Attribute))
    values = [URIRef(f"{BASE}value/lifecycle%3Atransition/{v}") for v in ("start", "complete")]
    for value in values:
        graph.add((value, RDF.type, ELKG.AttributeValue))
        graph.add((value, ELKG.attributeType, attribute))
        graph.add((value, ELKG.value, Literal(str(value).rsplit("/", 1)[-1], datatype=XSD.string)))
    graph.add((values[0], ELKG.directlyFollows, values[1]))
    graph.add((URIRef(f"{BASE}loose/1"), ELKG.directlyFollows, URIRef(f"{BASE}loose/2")))
    return graph


def _sorted_file(graph: Graph, path):
    path.write_bytes(b"".join(sorted({_nt_row(t).encode() for t in graph})))
    return path


def test_the_file_report_has_the_figures_of_the_graph_report(tmp_path):
    graph = _report_graph()
    text = file_report(_sorted_file(graph, tmp_path / "graph.nt"), title="t")
    expected = graph_report(graph, title="t")
    # The same rows; rows with equal counts may come in another order.
    assert sorted(text.splitlines()) == sorted(expected.splitlines())
    assert text.split("## Instances")[0] == expected.split("## Instances")[0]
    assert "| elkg:AttributeValue (lifecycle:transition) | 1 |" in text
    assert "| untyped | 1 |" in text


def test_export_report_reads_a_streamed_file(tmp_path):
    path = _sorted_file(_report_graph(), tmp_path / "graph.nt")
    written = export_report(path, tmp_path / "graph.md", title="t")
    assert written.read_text(encoding="utf-8") == file_report(path, title="t")


def test_a_missing_file_cannot_be_reported(tmp_path):
    with pytest.raises(ExportError, match="Cannot read"):
        export_report(tmp_path / "fehlt.nt", tmp_path / "graph.md")


@pytest.mark.rml
@pytest.mark.parametrize("variant", GRAPH_VARIANTS)
def test_the_report_of_a_streamed_graph_is_that_of_the_main_path(
    stress_log_df, mapped, tmp_path, variant
):
    document = generate_default_mapping(stress_log_df, variant=variant)
    _, exported = export_streamed(stress_log_df, document, tmp_path / "graph.nt")
    expected = graph_report(mapped(stress_log_df, document).graph)
    assert sorted(file_report(exported.path).splitlines()) == sorted(expected.splitlines())
