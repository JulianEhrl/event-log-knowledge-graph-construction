"""Short IRIs in the Turtle file: prefixes where Turtle allows them, the rest
relative to the base. The file is shorter; the graph read back is the same."""

from __future__ import annotations

import pytest
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from elkg.export import ExportConfig, ExportError, export_graph
from elkg.mapping import ELKG, GraphOptions, generate_default_mapping

BASE = "http://example.org/elkg/"


def _graph(base: str = BASE) -> Graph:
    """Two events of one case, with the kinds of IRI the tool mints."""
    graph = Graph()
    graph.bind("elkg", ELKG)
    graph.bind("attr", Namespace(base + "attribute/"))
    event, following = URIRef(base + "event/1/0"), URIRef(base + "event/1/1")
    case = URIRef(base + "case/1")
    graph.add((event, RDF.type, ELKG.Event))
    graph.add((event, ELKG.directlyFollows, following))
    graph.add((event, ELKG.hasCase, case))
    graph.add((case, ELKG.contains, event))
    graph.add((event, ELKG.hasActivity, URIRef(base + "activity/Submit%20application")))
    graph.add((event, ELKG.hasResource, URIRef(base + "resource/Mia")))
    graph.add((event, ELKG.hasTimestamp, URIRef(base + "timestamp/2024-02-05%2009%3A55%3A00")))
    graph.add((event, ELKG.hasAttributeValue, URIRef(base + "value/amount/20000")))
    graph.add((case, URIRef(base + "attribute/AMOUNT_REQ"), Literal("5000", datatype=XSD.integer)))
    return graph


def _write(graph: Graph, path, base: str = BASE) -> str:
    export_graph(graph, path, config=ExportConfig(short_iris=base))
    return path.read_text(encoding="utf-8")


def _read(text: str) -> set:
    back = Graph()
    back.parse(data=text, format="turtle")
    return set(back)


def test_prefixes_where_turtle_allows_them_and_the_base_for_the_rest(tmp_path):
    graph = _graph()
    text = _write(graph, tmp_path / "graph.ttl")
    assert f"@base <{BASE}> ." in text
    assert f"@prefix case: <{BASE}case/> ." in text
    assert "elkg:hasCase case:1" in text
    assert "elkg:hasActivity activity:Submit%20application" in text
    assert "elkg:hasResource resource:Mia" in text
    assert "timestamp:2024-02-05%2009%3A55%3A00" in text
    # A slash inside the name: no prefix is valid, so relative to the base.
    assert "<event/1/0> a elkg:Event" in text
    assert "elkg:hasAttributeValue <value/amount/20000>" in text
    # The vocabulary keeps its prefix, although it lies under the base.
    assert "elkg:directlyFollows" in text and "<vocab#" not in text
    assert BASE + "event" not in text
    assert _read(text) == set(graph)


def test_the_file_is_shorter_than_with_full_iris(tmp_path):
    """On more than a handful of cases: the prefix lines cost once, every IRI saves."""
    graph = _graph()
    for case in range(2, 200):
        event = URIRef(f"{BASE}event/{case}/0")
        graph.add((event, ELKG.hasCase, URIRef(f"{BASE}case/{case}")))
        graph.add((event, ELKG.hasActivity, URIRef(f"{BASE}activity/Submit%20application")))
    export_graph(graph, tmp_path / "full.ttl")
    short = _write(graph, tmp_path / "short.ttl")
    assert len(short.encode()) < 0.8 * (tmp_path / "full.ttl").stat().st_size


def test_a_base_ending_in_a_hash_writes_fragments(tmp_path):
    base = "http://x.org/data#"
    graph = _graph(base)
    text = _write(graph, tmp_path / "graph.ttl", base)
    assert "@base <http://x.org/data> ." in text
    assert "<#event/1/0> a elkg:Event" in text
    assert _read(text) == set(graph)


@pytest.mark.parametrize(
    "iri",
    [
        "http://other.org/case/1",  # outside the base
        BASE + "a:b/c",  # relative, its first segment would read as a scheme
        BASE + "value/x/..",  # a dot segment that resolvers treat differently
        BASE + "case/1.",  # a prefixed name cannot end in a dot
        BASE + "case/%C3%A4%7E",  # encoded characters are fine in a prefixed name
        BASE + "case/",  # nothing after the prefix
    ],
)
def test_every_iri_reads_back_as_it_was(tmp_path, iri):
    graph = _graph()
    graph.add((URIRef(iri), RDF.type, ELKG.Case))
    text = _write(graph, tmp_path / "graph.ttl")
    assert _read(text) == set(graph)
    if iri.startswith("http://other.org/"):
        assert f"<{iri}>" in text
    if "a:b" in iri or iri.endswith(".."):
        assert f"<{iri}>" in text  # left in full: its short form would not resolve back


def test_a_prefix_name_the_graph_uses_otherwise_is_not_mixed_up(tmp_path):
    graph = _graph()
    other = Namespace("http://other.org/case/")
    graph.bind("case", other)
    graph.add((other["7"], RDF.type, ELKG.Case))
    text = _write(graph, tmp_path / "graph.ttl")
    assert _read(text) == set(graph)


def test_the_graph_keeps_its_prefix_bindings(tmp_path):
    graph = _graph()
    before = sorted((p, str(n)) for p, n in graph.namespaces())
    _write(graph, tmp_path / "graph.ttl")
    assert sorted((p, str(n)) for p, n in graph.namespaces()) == before


def test_the_same_graph_gives_the_same_bytes(tmp_path):
    graph = _graph()
    assert _write(graph, tmp_path / "a.ttl") == _write(graph, tmp_path / "b.ttl")


def test_the_action_log_says_so(tmp_path):
    result = export_graph(_graph(), tmp_path / "graph.ttl", config=ExportConfig(short_iris=BASE))
    assert any("short IRIs" in action and BASE in action for action in result.actions_log)


def test_n_triples_cannot_have_short_iris(tmp_path):
    with pytest.raises(ExportError, match="N-Triples"):
        export_graph(_graph(), tmp_path / "graph.nt", config=ExportConfig(format="nt", short_iris=BASE))


def test_without_the_option_nothing_changes(tmp_path):
    graph = _graph()
    export_graph(graph, tmp_path / "graph.ttl")
    assert "@base" not in (tmp_path / "graph.ttl").read_text(encoding="utf-8")


_FORMS = {
    "full": GraphOptions(),
    "minimal": GraphOptions.preset("minimal"),
    "literal": GraphOptions(resource="literal", timestamp="literal", attributes="literal"),
    "per event": GraphOptions(activity="event", resource="event", timestamp="event", attributes="event"),
    "across": GraphOptions(chains_across_cases=True),
}


@pytest.mark.rml
@pytest.mark.parametrize("name", sorted(_FORMS))
def test_the_stress_log_reads_back_the_same_in_every_form(stress_log_df, mapped, name, tmp_path):
    """Special characters, ``~``, blanks and gaps of the stress log: the short
    file holds the same triples as the graph."""
    graph = mapped(stress_log_df, generate_default_mapping(stress_log_df, options=_FORMS[name])).graph
    text = _write(graph, tmp_path / "graph.ttl")
    assert "@base" in text
    assert _read(text) == set(graph)
