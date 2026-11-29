"""Tests for the RMLMapper adapter and the tool setup.

Everything marked ``rml`` runs the real chain (yarrrml-parser, RMLMapper) and
is skipped when the tools are not installed.
"""

from __future__ import annotations

import ssl
import urllib.error
from urllib.parse import quote

import numpy as np
import pandas as pd
import pytest
from rdflib import Literal, URIRef
from rdflib.namespace import RDF, RDFS, XSD

from elkg.mapping import GraphOptions, rml, tools
from elkg.mapping.model import MappingError
from elkg.mapping.rml import PHASES, map_log, plan_blocks
from elkg.mapping.table import build_table, text_values
from elkg.mapping.tools import RMLMAPPER_JAR_NAME, find_tools, install_tools
from elkg.mapping.vocabulary import ELKG
from elkg.mapping.options import GRAPH_VARIANTS
from elkg.mapping.yarrrml import (
    additions_per_row,
    dump_yarrrml,
    generate_default_mapping,
)
from elkg.preprocessing import (
    ACTIVITY_COLUMN,
    CASE_COLUMN,
    RESOURCE_COLUMN,
    TIMESTAMP_COLUMN,
)

BASE = "http://example.org/elkg/"


def iri(path: str) -> URIRef:
    return URIRef(BASE + path)


def _preset_df(standard_log_df) -> pd.DataFrame:
    df = standard_log_df.copy()
    df["lifecycle:transition"] = ["COMPLETE"] * 5
    df["case:AMOUNT_REQ"] = ["10000", "10000", "10000", "25000", "25000"]
    df["amount"] = [1, 2, 3, 4, 5]
    return df


def _attribute_value(graph, subject: URIRef, attribute: str):
    """The value node of ``attribute`` (its name under ``attribute/``) that
    ``subject`` points at, or ``None``."""
    wanted = iri(f"attribute/{attribute}")
    for node in graph.objects(subject, ELKG.hasAttributeValue):
        if graph.value(node, ELKG.attributeType) == wanted:
            return node
    return None


# ---------------------------------------------------------------------------
# Tools (no Java needed)
# ---------------------------------------------------------------------------
def test_missing_tools_are_listed_with_the_install_command(tmp_path, monkeypatch):
    for variable in ("ELKG_RMLMAPPER_JAR", "ELKG_YARRRML_PARSER"):
        monkeypatch.delenv(variable, raising=False)
    with pytest.raises(MappingError) as excinfo:
        find_tools(tmp_path)
    message = str(excinfo.value)
    assert "RMLMapper is missing" in message
    assert "yarrrml-parser is missing" in message
    assert "python -m elkg setup" in message


def test_a_download_with_the_wrong_checksum_is_discarded(tmp_path):
    def fake_download(url: str, target) -> None:
        target.write_bytes(b"not the jar")

    with pytest.raises(MappingError, match="wrong checksum"):
        install_tools(tmp_path, say=lambda _: None, download=fake_download)
    assert list(tmp_path.iterdir()) == []  # neither the jar nor a partial file


def test_the_download_trusts_certifi_where_python_has_no_certificates(monkeypatch):
    # Python from python.org on macOS has none until "Install Certificates.command"
    # has run. Without certifi the jar download fails there with
    # CERTIFICATE_VERIFY_FAILED, although pip works.
    pytest.importorskip("certifi")
    monkeypatch.setenv("SSL_CERT_FILE", "/nonexistent/cert.pem")
    monkeypatch.setenv("SSL_CERT_DIR", "/nonexistent")
    assert len(tools._tls_context().get_ca_certs()) > 100


def test_a_failed_download_is_explained_and_leaves_no_partial_file(tmp_path):
    def unverified(url: str, target) -> None:
        target.write_bytes(b"the first megabyte")
        raise urllib.error.URLError(ssl.SSLCertVerificationError(1, "certificate verify failed"))

    with pytest.raises(MappingError, match="could not be downloaded.*certificate verify"):
        install_tools(tmp_path, say=lambda _: None, download=unverified)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(not tools.graphviz_available(), reason="Graphviz is not installed in tools/")
def test_graphviz_lays_out_a_drawing_on_the_server():
    svg = tools.dot_to_svg('digraph g { a [label="first"]; a -> b; }')
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
    assert ">first</text>" in svg
    assert tools.dot_to_svg("digraph g { a -> }") is None  # a syntax error


def test_without_graphviz_there_is_no_picture(tmp_path):
    assert not tools.graphviz_available(tmp_path)
    assert tools.dot_to_svg("digraph g { a -> b; }", tmp_path) is None


def test_an_empty_log_needs_no_tools(standard_log_df, monkeypatch):
    monkeypatch.setenv("ELKG_RMLMAPPER_JAR", "/nonexistent/" + RMLMAPPER_JAR_NAME)
    empty = standard_log_df.iloc[0:0]
    result = map_log(empty, generate_default_mapping(standard_log_df))
    assert result.n_triples == 0


# ---------------------------------------------------------------------------
# The chain
# ---------------------------------------------------------------------------
@pytest.mark.rml
def test_the_result_reports_every_phase(stress_log_df, mapped):
    result = mapped(stress_log_df, generate_default_mapping(stress_log_df))
    assert list(result.durations) == list(PHASES)
    assert result.n_written >= result.n_triples > 0
    assert "RMLMapper 8.1.0" in result.summary()


@pytest.mark.rml
def test_progress_is_reported_after_each_phase(standard_log_df):
    calls = []
    map_log(
        standard_log_df,
        generate_default_mapping(standard_log_df, variant="minimal"),
        progress=lambda done, total, label: calls.append((done, total, label)),
    )
    assert calls == [(0, 4, "starting"), *[(i + 1, 4, phase) for i, phase in enumerate(PHASES)]]


@pytest.mark.rml
def test_intermediate_files_can_be_kept(standard_log_df, tmp_path):
    map_log(standard_log_df, generate_default_mapping(standard_log_df), keep_files=tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {
        "log.csv",
        "mapping.yml",
        "mapping.rml.ttl",
        "output_0.nq",
    }
    assert len(pd.read_csv(tmp_path / "log.csv")) == len(standard_log_df)


@pytest.mark.rml
def test_dates_kept_as_text_give_the_graph_of_parsed_dates(stress_log_df, mapped):
    """BPI 2012 in small: the CSV the tool writes beside a graph holds
    case:REG_DATE as text. Read back, it has to give the graph of the XES,
    where the column is a typed date (without the date typing, BPI 2012 had
    13 087 different literals)."""
    as_text = stress_log_df.copy()
    as_text["case:REG_DATE"] = text_values(stress_log_df["case:REG_DATE"])
    document = generate_default_mapping(stress_log_df)
    assert generate_default_mapping(as_text) == document
    result = map_log(as_text, document)
    assert set(result.graph) == set(mapped(stress_log_df, document).graph)
    assert "Typed the column 'case:REG_DATE' as dates (xsd:dateTime, ISO 8601)" in result.actions_log


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------
def test_blocks_keep_cases_together_and_cover_every_row_once(stress_log_df):
    table = build_table(stress_log_df, ["case_concept_name"])
    blocks = plan_blocks(table, rows_per_block=7)
    rows = np.concatenate(blocks)
    assert sorted(rows.tolist()) == list(range(len(table)))
    cases = [set(table["case_concept_name"].iloc[b]) for b in blocks]
    for i, left in enumerate(cases):
        for right in cases[i + 1 :]:
            assert not left & right  # no case is split between blocks
    # case 1 (6 rows) and case 2 (6 rows) do not fit into one block of 7
    assert len(blocks) > 2


def test_a_case_larger_than_a_block_becomes_a_block_of_its_own(stress_log_df):
    table = build_table(stress_log_df, ["case_concept_name"])
    blocks = plan_blocks(table, rows_per_block=2)
    assert max(len(b) for b in blocks) == 6  # cases 1 and 2 have six events


def test_a_table_without_cases_is_split_by_rows(stress_log_df):
    table = build_table(stress_log_df, ["concept_name"])
    assert [len(b) for b in plan_blocks(table, rows_per_block=10)] == [10, 10, 3]


@pytest.mark.rml
def test_mapping_in_blocks_gives_the_graph_of_one_run(stress_log_df, mapped):
    document = generate_default_mapping(stress_log_df)
    whole = mapped(stress_log_df, document)
    split = map_log(stress_log_df, document, block_additions=additions_per_row(document) * 5)
    assert whole.n_blocks == 1 and split.n_blocks > 2
    assert set(split.graph) == set(whole.graph)


@pytest.mark.rml
def test_a_block_that_runs_out_of_memory_is_split_and_retried(standard_log_df, mapped, monkeypatch):
    original = rml.execute_rules

    def tight_memory(rules, output, **kwargs):
        if len(pd.read_csv(rules.parent / "log.csv")) > 2:
            raise rml.RMLMapperMemoryError("simulated")
        return original(rules, output, **kwargs)

    monkeypatch.setattr(rml, "execute_rules", tight_memory)
    document = generate_default_mapping(standard_log_df)
    result = map_log(standard_log_df, document)
    assert result.n_blocks == 3  # 5 rows fail -> cap 2: 2, then 3 split into 2 + 1
    assert "ran out of memory" in result.summary()
    assert set(result.graph) == set(mapped(standard_log_df, document).graph)


@pytest.mark.rml
def test_the_mapping_may_be_given_as_text(standard_log_df, mapped):
    document = generate_default_mapping(standard_log_df)
    from_text = map_log(standard_log_df, dump_yarrrml(document))
    assert set(from_text.graph) == set(mapped(standard_log_df, document).graph)


@pytest.mark.rml
def test_strings_keep_the_type_the_mapping_declares(standard_log_df, mapped):
    graph = mapped(standard_log_df, generate_default_mapping(standard_log_df)).graph
    assert graph.value(iri("activity/A"), RDFS.label) == Literal("A", datatype=XSD.string)
    assert not any(
        isinstance(o, Literal) and o.datatype is None for o in graph.objects()
    )


@pytest.mark.rml
def test_values_reach_the_graph_unchanged_and_encoded_injectively(mapped):
    values = ["a b", "a%20b", "a/b", "a:b", "Prüfung", "😀", " lead", "trail ", 'q"u,o', "x\ny", "(z)", "{w}"]
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1"] * len(values),
            ACTIVITY_COLUMN: ["A"] * len(values),
            TIMESTAMP_COLUMN: pd.date_range("2024-01-01", periods=len(values), freq="h", tz="UTC"),
            "label": values,
        }
    )
    graph = mapped(df, generate_default_mapping(df)).graph
    nodes = {str(s): str(o) for s, o in graph.subject_objects(ELKG.value) if "/value/" in str(s)}
    assert nodes == {BASE + "value/label/" + quote(v, safe=""): v for v in values}


@pytest.mark.rml
def test_empty_cells_produce_no_triples_and_are_counted(standard_log_df, mapped):
    df = standard_log_df.copy()
    df.loc[2, RESOURCE_COLUMN] = None
    result = mapped(df, generate_default_mapping(df))
    assert result.graph.value(iri("event/1/2"), ELKG.hasResource) is None
    assert result.empty_cells["org_resource"] == 1
    # a missing value never turns into the text "nan"
    assert not any(str(o) in {"nan", "None", "NaT"} for o in result.graph.objects())


#: Triples per preset of the stress log (23 events, 7 cases).
#:
#: Before every column took the generic attribute form, these were 270 / 350 /
#: 408, verified identical to the graphs of the tool's first mapping engine (an
#: interpreter of its own, since replaced by RMLMapper). The generic attribute
#: form for every column adds, per column, three triples per distinct value
#: (type, attributeType, value) plus one for the elkg:Attribute instance, while
#: the hasAttributeValue edges replace the former attr: literals one for one:
#:   dauer_min 12·3+1 = 37, ok 2·3+1 = 7, case:REG_DATE 6·3+1 = 19,
#:   case:AMOUNT_REQ 7·3+1 = 22, case:score 7·3+1 = 22            -> +107
#: standard/full also chain the event attributes: dauer_min 11 distinct edges
#: (the chain bridges the empty cell), ok 3                       -> +14
#: minimal gains the lifecycle nodes it used to keep as literals: 6·3+1 -> +19
STRESS_LOG_TRIPLES = {"minimal": 270 + 107 + 19, "standard": 350 + 107 + 14, "full": 408 + 107 + 14}


@pytest.mark.rml
@pytest.mark.parametrize("variant", GRAPH_VARIANTS)
def test_the_stress_log_keeps_its_verified_size(stress_log_df, mapped, variant):
    result = mapped(stress_log_df, generate_default_mapping(stress_log_df, variant=variant))
    assert result.n_triples == STRESS_LOG_TRIPLES[variant]


#: Triples of the stress log on the full preset with one level as a node per
#: event, worked out before the first run. A node per event costs three
#: triples per event (link, type, label or value) where the shared node costs
#: one link per event, two triples per distinct value and the distinct chain
#: edges; an attribute column costs four per event or case (link, type,
#: attributeType, value) where the shared form costs one link, three per
#: distinct value and the chain:
#:   activity    3·23 − (23 + 2·14 + 14)                       =   +4
#:   resource    3·18 − (18 + 2·7 + 10), 5 events without one  =  +12
#:   timestamp   3·23 − (23 + 2·21 + 16)                       =  −12
#:   attributes  lifecycle 3·22 − 3·6 − 8 = 40, dauer_min 3·22 − 3·12 − 11 = 19,
#:               ok 3·23 − 3·2 − 3 = 60, case:REG_DATE 3·7 − 3·6 = 3,
#:               case:AMOUNT_REQ and case:score 3·7 − 3·7 = 0  = +122
STRESS_LOG_PER_EVENT = {"activity": 529 + 4, "resource": 529 + 12, "timestamp": 529 - 12, "attributes": 529 + 122}


@pytest.mark.rml
@pytest.mark.parametrize("field", sorted(STRESS_LOG_PER_EVENT))
def test_a_node_per_event_costs_what_the_counts_say(stress_log_df, mapped, field):
    options = GraphOptions().override(**{field: "event"})
    result = mapped(stress_log_df, generate_default_mapping(stress_log_df, options=options))
    assert result.n_triples == STRESS_LOG_PER_EVENT[field]


@pytest.mark.rml
def test_every_value_per_event_leaves_only_the_event_chain(stress_log_df, mapped):
    options = GraphOptions(activity="event", resource="event", timestamp="event", attributes="event")
    graph = mapped(stress_log_df, generate_default_mapping(stress_log_df, options=options)).graph
    assert len(graph) == 529 + 4 + 12 - 12 + 122
    # one node per event and kind, none shared
    assert len(set(graph.subjects(RDF.type, ELKG.Activity))) == 23
    assert len(set(graph.subjects(RDF.type, ELKG.Timestamp))) == 23
    assert len(set(graph.subjects(RDF.type, ELKG.Resource))) == 18
    # directly-follows only between events: events − cases
    follows = list(graph.subject_objects(ELKG.directlyFollows))
    assert len(follows) == 23 - 7
    assert all((s, RDF.type, ELKG.Event) in graph for s, _ in follows)


#: The full preset with one level as a node per event *with* directly-follows,
#: worked out before the first run: the triples of the form without chain plus
#: one edge per event with a value but the first of its case. Activity and
#: timestamp: 23 events − 7 cases = 16; resource: 18 events with one in 6 cases
#: (case 4 has none) = 12. Across cases one per such event but the very first:
#: 22, 17 and 22.
STRESS_LOG_PER_EVENT_CHAINED = {
    "activity": STRESS_LOG_PER_EVENT["activity"] + 16,
    "resource": STRESS_LOG_PER_EVENT["resource"] + 12,
    "timestamp": STRESS_LOG_PER_EVENT["timestamp"] + 16,
}


@pytest.mark.rml
@pytest.mark.parametrize("field", sorted(STRESS_LOG_PER_EVENT_CHAINED))
def test_directly_follows_between_nodes_per_event_costs_what_the_counts_say(stress_log_df, mapped, field):
    options = GraphOptions().override(**{field: "event_chain"})
    result = mapped(stress_log_df, generate_default_mapping(stress_log_df, options=options))
    assert result.n_triples == STRESS_LOG_PER_EVENT_CHAINED[field]


@pytest.mark.rml
@pytest.mark.parametrize("across", [False, True])
def test_directly_follows_between_nodes_per_event_follows_the_trace(stress_log_df, mapped, across):
    """Activity and timestamp: every event has one, so each edge between their
    nodes is a trace edge one level down. The resource skips the events
    without one, as its shared chain does."""
    options = GraphOptions(activity="event_chain", resource="event_chain", timestamp="event_chain",
                           chains_across_cases=across)
    graph = mapped(stress_log_df, generate_default_mapping(stress_log_df, options=options)).graph
    events = set(graph.subjects(RDF.type, ELKG.Event))
    trace = {(s, o) for s, o in graph.subject_objects(ELKG.directlyFollows) if s in events}
    assert len(trace) == (23 - 1 if across else 23 - 7)
    for kind, cls in (("activity", ELKG.Activity), ("timestamp", ELKG.Timestamp)):
        nodes = set(graph.subjects(RDF.type, cls))
        edges = {(s, o) for s, o in graph.subject_objects(ELKG.directlyFollows) if s in nodes}
        assert edges == {(URIRef(f"{s}/{kind}"), URIRef(f"{o}/{kind}")) for s, o in trace}
    resources = set(graph.subjects(RDF.type, ELKG.Resource))
    edges = [(s, o) for s, o in graph.subject_objects(ELKG.directlyFollows) if s in resources]
    assert len(edges) == (18 - 1 if across else 18 - 6) and all(o in resources for _, o in edges)
    # the counts of both runs, worked out before: 577 within, + 6 + 2 + 3
    # (event, lifecycle, dauer_min) + 6 + 5 + 6 (the three chains) across
    assert len(graph) == (605 if across else 529 + 4 + 12 - 12 + 16 + 12 + 16)


@pytest.mark.rml
def test_literals_carry_their_column_types(stress_log_df, mapped):
    graph = mapped(stress_log_df, generate_default_mapping(stress_log_df)).graph

    def value(path: str, attribute: str) -> Literal:
        return graph.value(_attribute_value(graph, iri(path), attribute), ELKG.value)

    assert value("case/1", "AMOUNT_REQ") == Literal("6000", datatype=XSD.integer)
    assert value("case/1", "score") == Literal("12.5", datatype=XSD.decimal)
    assert value("case/1", "REG_DATE") == Literal("2011-12-31T23:59:59+00:00", datatype=XSD.dateTime)
    assert value("event/1/0", "dauer_min") == Literal("1.5", datatype=XSD.double)
    assert value("event/1/0", "ok") == Literal("true", datatype=XSD.boolean)
    # a timestamp with microseconds keeps them
    ts = graph.value(iri("event/1/2"), ELKG.hasTimestamp)
    assert graph.value(ts, ELKG.value) == Literal(
        "2012-01-01T10:05:00.123456+00:00", datatype=XSD.dateTime
    )


@pytest.mark.rml
def test_a_broken_mapping_reports_the_tool_message(standard_log_df):
    document = generate_default_mapping(standard_log_df)
    document["mappings"]["activity"]["po"].append(["nowhere:p", "$(concept_name)", "xsd:string"])
    with pytest.raises(MappingError, match='yarrrml-parser.*prefix "nowhere" was not found'):
        map_log(standard_log_df, document)


# ---------------------------------------------------------------------------
# The graph it builds
# ---------------------------------------------------------------------------
@pytest.mark.rml
def test_the_default_structure_end_to_end(standard_log_df, mapped):
    df = _preset_df(standard_log_df)
    g = mapped(df, generate_default_mapping(df)).graph
    assert (iri("event/1/0"), RDF.type, ELKG.Event) in g
    assert (iri("event/1/0"), ELKG.hasCase, iri("case/1")) in g
    assert (iri("case/1"), ELKG.contains, iri("event/1/0")) in g
    # trace attribute -> value node on the case, in the same generic form
    amount = _attribute_value(g, iri("case/1"), "AMOUNT_REQ")
    assert amount == iri("value/case_AMOUNT_REQ/10000")
    assert g.value(amount, ELKG.value).toPython() == 10000
    assert (iri("attribute/AMOUNT_REQ"), RDF.type, ELKG.Attribute) in g
    # event attribute -> shared value node, typed and named
    lifecycle = _attribute_value(g, iri("event/1/0"), "lifecycle%3Atransition")
    assert lifecycle == iri("value/lifecycle_transition/COMPLETE")
    assert str(g.value(lifecycle, ELKG.value)) == "COMPLETE"
    assert g.value(lifecycle, ELKG.attributeType) == iri("attribute/lifecycle%3Atransition")
    assert (iri("attribute/lifecycle%3Atransition"), RDF.type, ELKG.Attribute) in g
    # timestamp value node carries the typed literal
    ts_node = g.value(iri("event/1/0"), ELKG.hasTimestamp)
    assert (ts_node, RDF.type, ELKG.Timestamp) in g
    assert g.value(ts_node, ELKG.value).datatype == XSD.dateTime
    events = {(s, o) for s, o in g.subject_objects(ELKG.directlyFollows) if "/event/" in str(s)}
    assert events == {
        (iri("event/1/0"), iri("event/1/1")),
        (iri("event/1/1"), iri("event/1/2")),
        (iri("event/2/0"), iri("event/2/1")),
    }
    # value-level DF: case 1 = (A,B,C), case 2 = (A,C)
    activities = {(s, o) for s, o in g.subject_objects(ELKG.directlyFollows) if "/activity/" in str(s)}
    assert activities == {
        (iri("activity/A"), iri("activity/B")),
        (iri("activity/B"), iri("activity/C")),
        (iri("activity/A"), iri("activity/C")),
    }
    # all rows share COMPLETE -> one deduplicated self-loop
    assert (lifecycle, ELKG.directlyFollows, lifecycle) in g


@pytest.mark.rml
def test_cases_are_chained_by_start_time_and_self_loops_survive(mapped):
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1", "1", "2", "2"],
            ACTIVITY_COLUMN: ["A", "B", "A", "A"],  # case 2 repeats A
            TIMESTAMP_COLUMN: pd.to_datetime(
                ["2012-01-02 10:00", "2012-01-02 11:00", "2012-01-01 09:00", "2012-01-01 10:00"]
            ),
        }
    )
    g = mapped(df, generate_default_mapping(df)).graph
    assert set(g.subject_objects(ELKG.caseFollows)) == {(iri("case/2"), iri("case/1"))}
    assert (iri("activity/A"), ELKG.directlyFollows, iri("activity/A")) in g


@pytest.mark.rml
def test_minimal_keeps_the_event_chain_and_the_case_links(standard_log_df, mapped):
    df = _preset_df(standard_log_df)
    g = mapped(df, generate_default_mapping(df, variant="minimal")).graph
    assert (iri("case/1"), ELKG.contains, iri("event/1/0")) in g
    assert (None, ELKG.hasCase, None) not in g
    assert (None, ELKG.caseFollows, None) not in g
    assert isinstance(g.value(iri("event/1/0"), ELKG.timestampValue), Literal)
    assert (None, RDF.type, ELKG.Timestamp) not in g
    # attributes stay nodes, only without their chains
    assert _attribute_value(g, iri("event/1/0"), "amount") == iri("value/amount/1")
    assert _attribute_value(g, iri("case/1"), "AMOUNT_REQ") is not None
    for subject, _ in g.subject_objects(ELKG.directlyFollows):
        assert (subject, RDF.type, ELKG.AttributeValue) not in g


@pytest.mark.rml
def test_case_attribute_values_hang_off_the_case_without_a_chain(standard_log_df, mapped):
    df = _preset_df(standard_log_df)
    g = mapped(df, generate_default_mapping(df)).graph
    values = {_attribute_value(g, iri(f"case/{c}"), "AMOUNT_REQ") for c in ("1", "2")}
    assert values == {iri("value/case_AMOUNT_REQ/10000"), iri("value/case_AMOUNT_REQ/25000")}
    for value in values:
        assert (value, RDF.type, ELKG.AttributeValue) in g
        assert (value, ELKG.directlyFollows, None) not in g
        assert (None, ELKG.directlyFollows, value) not in g
    # and no event points at a trace attribute
    for event in g.subjects(RDF.type, ELKG.Event):
        assert _attribute_value(g, event, "AMOUNT_REQ") is None


@pytest.mark.rml
def test_sparser_presets_produce_fewer_triples(standard_log_df, mapped):
    df = _preset_df(standard_log_df)
    counts = [
        mapped(df, generate_default_mapping(df, variant=v)).n_triples for v in GRAPH_VARIANTS
    ]
    assert counts[0] < counts[1] < counts[2]


@pytest.mark.rml
def test_demoting_a_column_shrinks_the_graph_without_losing_it(mapped):
    n = 30
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["c1"] * n,
            ACTIVITY_COLUMN: [f"a{i}" for i in range(n)],
            TIMESTAMP_COLUMN: pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
            "surrogate": [f"id-{i}" for i in range(n)],
        }
    )
    full = mapped(df, generate_default_mapping(df))
    lean = mapped(df, generate_default_mapping(df, max_value_cardinality=10))
    assert lean.n_triples < full.n_triples
    assert any("id-7" == str(o) for _, _, o in lean.graph)


#: Values with a backslash; the ones with a comma or quote are written quoted,
#: and RMLMapper read a backslash there as an escape (\n became a line break).
BACKSLASH_VALUES = [
    "a\\nb",
    "a\\nb, mit Komma",
    'a\\nb "mit Zitat"',
    "it\\'s, ok",
    "C:\\temp, x",
    "ende\\",
    "ende\\, x",
    "zwei\\\\, x",
    "zeile\nzwei\\n",
    "\\,",
    'x\\"y',
]


def test_write_table_doubles_backslashes_only_in_quoted_fields(tmp_path):
    table = pd.DataFrame({"note": ["plain\\n", "quoted\\n, x", "no backslash, x", None]})
    path = rml.write_table(table, tmp_path / "log.csv")
    assert path.read_text(encoding="utf-8").splitlines() == [
        "note",
        "plain\\n",
        '"quoted\\\\n, x"',
        '"no backslash, x"',
        '""',  # pandas quotes the lone empty field, so the line is not blank
    ]


def test_write_table_leaves_a_table_without_such_fields_unchanged(tmp_path):
    table = pd.DataFrame({"note": ["plain\\n", "a, b", None], "n": [1, 2, 3]})
    ours = rml.write_table(table, tmp_path / "ours.csv").read_bytes()
    table.to_csv(tmp_path / "plain.csv", index=False, encoding="utf-8")
    assert ours == (tmp_path / "plain.csv").read_bytes()


@pytest.mark.rml
def test_backslashes_reach_the_graph_unchanged(mapped):
    df = pd.DataFrame(
        {
            CASE_COLUMN: ["1"] * len(BACKSLASH_VALUES),
            ACTIVITY_COLUMN: ["A"] * len(BACKSLASH_VALUES),
            TIMESTAMP_COLUMN: pd.date_range(
                "2024-01-01", periods=len(BACKSLASH_VALUES), freq="h", tz="UTC"
            ),
            "note": BACKSLASH_VALUES,
        }
    )
    graph = mapped(df, generate_default_mapping(df)).graph
    values = {
        str(o) for s, _, o in graph.triples((None, ELKG.value, None)) if "/value/note/" in str(s)
    }
    assert values == set(BACKSLASH_VALUES)


def test_take_block_cuts_to_the_cap_and_keeps_every_row():
    pending = [np.arange(0, 7), np.arange(7, 9)]
    first, extra = rml.take_block(pending, cap=3)
    assert first.tolist() == [0, 1, 2] and extra == 2
    rest = [rows.tolist() for rows in pending]
    assert rest == [[3, 4, 5], [6], [7, 8]]
    unchanged = [np.arange(0, 4)]
    rows, extra = rml.take_block(unchanged, cap=None)
    assert rows.tolist() == [0, 1, 2, 3] and extra == 0 and unchanged == []


@pytest.mark.rml
def test_after_one_halving_no_later_block_runs_out_of_memory(stress_log_df, mapped, monkeypatch):
    """After a halving, the later blocks keep the halved size instead of failing again."""
    document = generate_default_mapping(stress_log_df)
    original = rml.execute_rules
    events = []

    def tight_memory(rules, output, **kwargs):
        if len(pd.read_csv(rules.parent / "log.csv")) > 3:
            events.append("fail")
            raise rml.RMLMapperMemoryError("simulated")
        events.append("ok")
        return original(rules, output, **kwargs)

    monkeypatch.setattr(rml, "execute_rules", tight_memory)
    result = map_log(stress_log_df, document, block_additions=additions_per_row(document) * 8)
    first_ok = events.index("ok")
    assert events[:first_ok] and "fail" not in events[first_ok:]  # failures only up front
    assert result.n_blocks > 2
    assert set(result.graph) == set(mapped(stress_log_df, document).graph)


@pytest.mark.rml
def test_an_event_without_a_value_gets_no_node_of_its_own(stress_log_df, mapped):
    """Row 2 of case 1 has no resource: no empty resource node may stand for it."""
    options = GraphOptions(resource="event", attributes="event")
    graph = mapped(stress_log_df, generate_default_mapping(stress_log_df, options=options)).graph
    resources = set(graph.subjects(RDF.type, ELKG.Resource))
    assert len(resources) == int(stress_log_df["org:resource"].notna().sum()) == 18
    assert all(graph.value(node, RDFS.label) is not None for node in resources)
    values = set(graph.subjects(RDF.type, ELKG.AttributeValue))
    assert all(graph.value(node, ELKG.value) is not None for node in values)


#: The stress log with chains across cases: per chain, the new distinct pairs
#: between the end of one case and the start of the next (worked out with the
#: table's order before the first run): event +6, activity +5, resource +2
#: (case 4 has none, so 5 boundaries), timestamp +6, lifecycle +2, dauer_min +3,
#: ok +0. minimal chains only events and activities, standard no timestamps.
STRESS_LOG_ACROSS = {"minimal": 396 + 6 + 5, "standard": 471 + 6 + 5 + 2 + 2 + 3, "full": 529 + 24}


@pytest.mark.rml
@pytest.mark.parametrize("variant", GRAPH_VARIANTS)
def test_chains_across_cases_add_the_boundary_edges(stress_log_df, mapped, variant):
    options = GraphOptions.preset(variant).override(chains_across_cases=True)
    graph = mapped(stress_log_df, generate_default_mapping(stress_log_df, options=options)).graph
    assert len(graph) == STRESS_LOG_ACROSS[variant]
    events = set(graph.subjects(RDF.type, ELKG.Event))
    event_edges = [(s, o) for s, o in graph.subject_objects(ELKG.directlyFollows) if s in events]
    assert len(event_edges) == len(stress_log_df) - 1


@pytest.mark.rml
def test_a_case_attribute_that_changes_within_its_case_keeps_every_value(mapped):
    """XES keeps a trace attribute once per case, but a hand-made CSV can give
    a ``case:`` column several values in one case. Nothing is lost either way:
    shared, the case points at each value's node; per event (one node per
    case), that node holds every value."""
    df = pd.DataFrame({
        CASE_COLUMN: ["1", "1", "2"],
        ACTIVITY_COLUMN: ["A", "B", "A"],
        TIMESTAMP_COLUMN: pd.to_datetime(["2024-01-01 10:00", "2024-01-01 11:00", "2024-01-02 10:00"], utc=True),
        "case:region": ["north", "south", "east"],
    })
    shared = mapped(df, generate_default_mapping(df, options=GraphOptions(attributes="node"))).graph
    own = mapped(df, generate_default_mapping(df, options=GraphOptions(attributes="event"))).graph
    for graph in (shared, own):
        values = {str(o) for s, o in graph.subject_objects(ELKG.value) if "region" in str(s)}
        assert values == {"north", "south", "east"}
    node = URIRef(BASE + "case/1/value/case_region")
    assert {str(v) for v in own.objects(node, ELKG.value)} == {"north", "south"}
