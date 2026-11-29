"""Keeps the emitted graphs and the T-Box in :file:`vocab.ttl` in step.

The vocabulary used to exist only as Python constants, which cannot express a
domain or a range. That is precisely why two contradictions stayed invisible for
months (one predicate carrying five meanings, and properties whose range flipped
with the preset). These tests are what keeps them from coming back.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote

import pandas as pd
import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import OWL, PROV, RDF, RDFS

from elkg.mapping import GRAPH_VARIANTS, GraphOptions, generate_default_mapping
from elkg.mapping.vocabulary import DEFAULT_VOCAB, ELKG, VOCAB_PATH

#: Properties that deliberately carry no domain and/or no range. Listed here so
#: that relaxing the check cannot quietly wave through a forgotten declaration.
#: ``hasAttributeValue`` leaves the case as well as the event, so a domain
#: would let a reasoner infer that cases are events.
NO_DOMAIN = {ELKG.directlyFollows, ELKG.value, ELKG.hasAttributeValue}
NO_RANGE = {ELKG.directlyFollows, ELKG.value, ELKG.resourceValue, ELKG.activityValue}


@pytest.fixture(scope="module")
def vocab() -> Graph:
    return Graph().parse(VOCAB_PATH, format="turtle")


@pytest.fixture(scope="module")
def log() -> pd.DataFrame:
    """A log exercising every node level the generator knows."""
    return pd.DataFrame(
        {
            "case:concept:name": ["c1", "c1", "c2"],
            "concept:name": ["Antrag prüfen", "Entscheiden", "Antrag prüfen"],
            "time:timestamp": pd.to_datetime(
                ["2024-01-01T10:00Z", "2024-01-01T11:00Z", "2024-01-02T09:00Z"]
            ),
            "org:resource": ["Anna", "Ben", "Anna"],
            "lifecycle:transition": ["complete", "complete", "start"],
            "case:AMOUNT": ["1200", "1200", "800"],
        }
    )


@pytest.fixture(scope="module")
def graphs(log: pd.DataFrame, mapped) -> dict[str, Graph]:
    """One graph per preset (via RMLMapper), plus one with a node per event for
    every value and one with the activity as a literal; the terms only appear
    in their union."""
    graphs = {
        variant: mapped(log, generate_default_mapping(log, variant=variant)).graph
        for variant in GRAPH_VARIANTS
    }
    per_event = GraphOptions(activity="event", resource="event", timestamp="event", attributes="event")
    graphs["per event"] = mapped(log, generate_default_mapping(log, options=per_event)).graph
    activity_literal = GraphOptions(activity="literal")
    graphs["activity literal"] = mapped(log, generate_default_mapping(log, options=activity_literal)).graph
    return graphs


def _object_kinds(graphs: dict[str, Graph]) -> dict[URIRef, set[str]]:
    """Map every emitted predicate to the kinds of object it takes.

    Unioned over all presets, because that is where a property type would
    flip: the same predicate pointing at a node in ``full`` and at a literal in
    ``minimal``.
    """
    kinds: dict[URIRef, set[str]] = {}
    for graph in graphs.values():
        for _, predicate, obj in graph:
            kind = "literal" if isinstance(obj, Literal) else "iri"
            kinds.setdefault(predicate, set()).add(kind)
    return kinds


# ---------------------------------------------------------------------------
# The core schema is the same for every dataset
# ---------------------------------------------------------------------------
@pytest.mark.rml
def test_resources_are_elkg_resources(log: pd.DataFrame, graphs) -> None:
    """prov:Agent was tried and rejected.

    The generated graphs must expose one core schema regardless of the source
    dataset; an alignment with PROV-O belongs in the ontology, not here.
    """
    graph = graphs["full"]
    agents = set(graph.subjects(RDF.type, ELKG.Resource))
    assert {str(a).rsplit("/", 1)[-1] for a in agents} == {"Anna", "Ben"}
    assert not list(graph.subjects(RDF.type, PROV.Agent))

    document = generate_default_mapping(log, variant="full")
    assert ["a", "elkg:Resource"] in document["mappings"]["resource"]["po"]
    # ... and no unused prov prefix travels with the generated YARRRML.
    assert "prov" not in document["prefixes"]


@pytest.mark.rml
def test_sparse_variants_emit_no_resource_nodes(graphs) -> None:
    """minimal keeps the value as a literal, so no resource node is minted."""
    graph = graphs["minimal"]
    assert not list(graph.subjects(RDF.type, ELKG.Resource))
    assert list(graph.triples((None, ELKG.resourceValue, None)))


@pytest.mark.rml
def test_dataset_columns_become_data_not_vocabulary(graphs) -> None:
    """A column is an elkg:Attribute *instance*, never a new class or predicate.

    This is what keeps vocab.ttl identical across datasets, and therefore what
    lets downstream tasks work independently of the source log. The event-level
    and the trace-level column take the same form.
    """
    graph = graphs["full"]
    attributes = {str(a).rsplit("/", 1)[-1]: a for a in graph.subjects(RDF.type, ELKG.Attribute)}
    assert set(attributes) == {"lifecycle%3Atransition", "AMOUNT"}

    values = set(graph.subjects(RDF.type, ELKG.AttributeValue))
    by_attribute = {}
    for value_node in values:
        by_attribute.setdefault(graph.value(value_node, ELKG.attributeType), set()).add(
            str(graph.value(value_node, ELKG.value))
        )
        # The carrier points at it with the generic predicate, not a per-column one.
        assert list(graph.subjects(ELKG.hasAttributeValue, value_node))
    assert by_attribute == {
        attributes["lifecycle%3Atransition"]: {"complete", "start"},
        attributes["AMOUNT"]: {"1200", "800"},
    }
    # Event attributes hang off events, trace attributes off cases.
    for carrier, _ in graph.subject_objects(ELKG.hasAttributeValue):
        assert (carrier, RDF.type, ELKG.Event) in graph or (carrier, RDF.type, ELKG.Case) in graph

    # No emitted term is minted from the column name.
    for _, predicate, _ in graph:
        assert "lifecycle" not in str(predicate).replace(DEFAULT_VOCAB, "")
        assert "AMOUNT" not in str(predicate)


@pytest.mark.rml
def test_attribute_chains_stay_within_one_attribute_type(graphs) -> None:
    """One predicate for all columns, yet the chains never cross between them."""
    graph = graphs["full"]
    for subject, _, obj in graph.triples((None, ELKG.directlyFollows, None)):
        if (subject, RDF.type, ELKG.AttributeValue) not in graph:
            continue
        assert graph.value(subject, ELKG.attributeType) == graph.value(
            obj, ELKG.attributeType
        )


# ---------------------------------------------------------------------------
# T-Box and graphs describe the same thing
# ---------------------------------------------------------------------------
@pytest.mark.rml
def test_declared_and_emitted_terms_match(vocab: Graph, graphs) -> None:
    """No dead terms in the file, and no undeclared term in a graph."""
    declared = {
        term
        for term, _, kind in vocab.triples((None, RDF.type, None))
        if kind in (OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty)
    }
    assert declared, "vocab.ttl declares nothing. Wrong path?"

    emitted: set[URIRef] = set()
    for graph in graphs.values():
        for _, predicate, obj in graph:
            emitted.add(predicate)
            if predicate == RDF.type:
                emitted.add(obj)
    emitted = {term for term in emitted if str(term).startswith(DEFAULT_VOCAB)}

    assert declared == emitted, (
        f"declared but never emitted: {sorted(declared - emitted)}; "
        f"emitted but not declared: {sorted(emitted - declared)}"
    )


def test_every_term_carries_a_label_and_a_comment(vocab: Graph) -> None:
    """Explicitly requested: a human-readable definition per term."""
    for kind in (OWL.Ontology, OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty):
        for term in vocab.subjects(RDF.type, kind):
            assert list(vocab.objects(term, RDFS.label)), term
            assert list(vocab.objects(term, RDFS.comment)), term


def test_domains_and_ranges_are_declared_or_deliberately_absent(vocab: Graph) -> None:
    """At most one each, and only the documented terms may go without.

    ``directlyFollows`` spans every node level and ``hasAttributeValue`` leaves
    cases as well as events, so any domain would let a reasoner infer that
    activities, timestamps or cases are events too. ``value`` takes whatever
    datatype its source column carries, and ``resourceValue`` and
    ``activityValue`` are always strings, which their comments say.
    """
    properties = set(vocab.subjects(RDF.type, OWL.ObjectProperty)) | set(
        vocab.subjects(RDF.type, OWL.DatatypeProperty)
    )
    assert properties
    for prop in properties:
        domains = list(vocab.objects(prop, RDFS.domain))
        ranges = list(vocab.objects(prop, RDFS.range))
        assert len(domains) <= 1 and len(ranges) <= 1, prop
        assert bool(domains) is (prop not in NO_DOMAIN), prop
        assert bool(ranges) is (prop not in NO_RANGE), prop


@pytest.mark.rml
def test_no_predicate_is_both_object_and_datatype_valued(graphs) -> None:
    """One name, one range: the node form and the literal form never share one.

    An earlier version let ``elkg:atTime`` and ``elkg:hasResource`` point at a
    node in ``full`` and at a literal in ``minimal``, which OWL forbids and
    which made the T-Box unwritable.
    """
    flipped = {
        predicate: kinds
        for predicate, kinds in _object_kinds(graphs).items()
        if len(kinds) > 1
    }
    assert not flipped, f"range depends on the preset: {sorted(flipped)}"


@pytest.mark.rml
def test_the_ontology_is_never_part_of_a_graph(graphs) -> None:
    """Schema triples in the data would skew every random walk over it."""
    for graph in graphs.values():
        assert not list(graph.subjects(RDF.type, OWL.Class))
        assert not list(graph.triples((None, RDFS.domain, None)))
        assert URIRef(DEFAULT_VOCAB) not in set(graph.subjects())


# ---------------------------------------------------------------------------
# No dataset-specific predicate, whatever the columns
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def mixed_log() -> pd.DataFrame:
    """A log with all four kinds of attribute column at once.

    The column profile of BPI 2012 (a categorical event attribute plus a datetime
    and a string trace attribute) plus a numeric event attribute, which BPI 2012
    happens not to have. Every one of them takes the generic form, none keeps a
    predicate of its own.
    """
    return pd.DataFrame(
        {
            "case:concept:name": ["c1", "c1", "c2"],
            "concept:name": ["Antrag", "Prüfen", "Antrag"],
            "time:timestamp": pd.to_datetime(
                ["2024-01-01T10:00Z", "2024-01-01T11:00Z", "2024-01-02T09:00Z"]
            ),
            "org:resource": ["Anna", "Ben", "Anna"],
            "lifecycle:transition": ["complete", "start", "complete"],  # categorical
            "dauer_min": [12, 7, 30],  # numeric event attribute
            "case:REG_DATE": pd.to_datetime(  # datetime trace attribute
                ["2024-01-01T00:00Z", "2024-01-01T00:00Z", "2024-01-02T00:00Z"]
            ),
            "case:AMOUNT_REQ": ["1000", "1000", "2500"],  # string trace attribute
        }
    )


def _foreign_predicates(graph: Graph) -> set[str]:
    """Predicates outside the ELKG vocabulary, by their decoded column name."""
    standard = {RDF.type, RDFS.label}
    return {
        unquote(str(predicate).rsplit("/", 1)[-1])
        for _, predicate, _ in graph
        if predicate not in standard and not str(predicate).startswith(DEFAULT_VOCAB)
    }


@pytest.mark.rml
@pytest.mark.parametrize("variant", GRAPH_VARIANTS)
def test_no_preset_emits_a_dataset_specific_predicate(mixed_log: pd.DataFrame, mapped, variant) -> None:
    """Every column, of any kind and on either level, goes through the generic
    form. A new foreign predicate, anywhere and in any preset, turns this red.
    """
    graph = mapped(mixed_log, generate_default_mapping(mixed_log, variant=variant)).graph
    assert _foreign_predicates(graph) == set(), variant


@pytest.mark.rml
def test_the_literal_level_is_the_only_source_of_column_predicates(
    mixed_log: pd.DataFrame, mapped
) -> None:
    """Choosing literals is the one way to get a predicate per column, and even
    then it is minted under the data base, not in the vocabulary."""
    options = GraphOptions(attributes="literal")
    graph = mapped(mixed_log, generate_default_mapping(mixed_log, options=options)).graph
    assert _foreign_predicates(graph) == {"AMOUNT_REQ", "REG_DATE", "dauer_min", "lifecycle:transition"}
    assert not list(graph.subjects(RDF.type, ELKG.AttributeValue))


@pytest.mark.rml
def test_no_column_ever_mints_a_term_in_the_vocabulary_namespace(
    mixed_log: pd.DataFrame, vocab: Graph, mapped
) -> None:
    """No dataset column may ever add a term to the vocabulary namespace.

    The per-column predicates live under the *data* base IRI, so vocab.ttl
    stays byte-identical no matter which log is mapped.
    """
    declared = set(vocab.subjects())
    for variant in GRAPH_VARIANTS:
        graph = mapped(
            mixed_log, generate_default_mapping(mixed_log, variant=variant)
        ).graph
        for _, predicate, _ in graph:
            if str(predicate).startswith(DEFAULT_VOCAB):
                assert predicate in declared, predicate


def test_vocab_file_ships_with_the_package() -> None:
    """It is an artefact, not just a repo file; export_ontology reads it."""
    assert VOCAB_PATH == Path(__file__).parents[2] / "elkg" / "mapping" / "vocab.ttl"
    assert VOCAB_PATH.is_file()
