"""Tests for the optional PROV-O provenance block."""

from __future__ import annotations

import pandas as pd
import pytest
from rdflib import Graph, URIRef
from rdflib.namespace import DCTERMS, PROV, RDF

import elkg
from elkg.mapping import (
    DEFAULT_BASE,
    ELKG_AGENT,
    add_provenance,
    generate_default_mapping,
    map_log,
    source_checksum,
)
from elkg.mapping.vocabulary import DEFAULT_VOCAB
from elkg.preprocessing import ACTIVITY_COLUMN, CASE_COLUMN, TIMESTAMP_COLUMN


def _graph_with_provenance(**kwargs) -> Graph:
    graph = Graph()
    add_provenance(graph, base=DEFAULT_BASE, **kwargs)
    return graph


def test_provenance_names_the_tool_and_its_version():
    graph = _graph_with_provenance()
    assert (ELKG_AGENT, RDF.type, PROV.SoftwareAgent) in graph
    versions = list(graph.objects(ELKG_AGENT, DCTERMS.hasVersion))
    assert [str(v) for v in versions] == [elkg.__version__]


def test_provenance_names_the_mapping_tools_that_built_the_graph():
    graph = _graph_with_provenance()
    requires = {str(o) for o in graph.objects(ELKG_AGENT, DCTERMS.requires)}
    assert "RMLMapper 8.1.0" in requires
    assert "yarrrml-parser 1.12.2" in requires


def test_provenance_links_dataset_run_and_source(tmp_path):
    source = tmp_path / "log.csv"
    source.write_text("case,activity\n1,A\n", encoding="utf-8")
    graph = _graph_with_provenance(source=source)

    dataset = URIRef(DEFAULT_BASE + "dataset")
    run = URIRef(DEFAULT_BASE + "run")
    assert (dataset, PROV.wasGeneratedBy, run) in graph
    used = list(graph.objects(run, PROV.used))
    assert len(used) == 1
    assert str(next(graph.objects(used[0], DCTERMS.title))) == "log.csv"
    assert (dataset, PROV.wasDerivedFrom, used[0]) in graph


def test_provenance_records_the_source_checksum(tmp_path):
    source = tmp_path / "log.csv"
    source.write_text("case,activity\n1,A\n", encoding="utf-8")
    graph = _graph_with_provenance(source=source)
    identifiers = [str(o) for o in graph.objects(None, DCTERMS.identifier)]
    assert identifiers == [source_checksum(source)]
    assert identifiers[0].startswith("sha256:")


def test_checksum_changes_with_the_content(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("x", encoding="utf-8")
    b.write_text("y", encoding="utf-8")
    assert source_checksum(a) != source_checksum(b)


def test_checksum_of_a_missing_file_is_none(tmp_path):
    assert source_checksum(tmp_path / "nope.csv") is None


def test_provenance_records_variant_and_settings():
    graph = _graph_with_provenance(variant="standard", settings="dayfirst=True")
    run = URIRef(DEFAULT_BASE + "run")
    assert str(next(graph.objects(run, DCTERMS.type))) == "standard"
    assert "dayfirst=True" in str(next(graph.objects(run, DCTERMS.description)))


def test_provenance_uses_no_elkg_vocabulary():
    """The guiding rule is to invent as little vocabulary as possible."""
    graph = _graph_with_provenance(source="x.csv", variant="full", settings="s")
    assert not any(DEFAULT_VOCAB in str(term) for triple in graph for term in triple)


@pytest.mark.rml
def test_provenance_is_additive_and_opt_in():
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["c1", "c1"],
            ACTIVITY_COLUMN: ["a", "b"],
            TIMESTAMP_COLUMN: pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True),
        }
    )
    result = map_log(df, generate_default_mapping(df))
    before = len(result.graph)
    added = add_provenance(result.graph, base=DEFAULT_BASE)
    assert len(result.graph) == before + added
