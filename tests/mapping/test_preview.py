"""Tests for the mapping preview: which case, which rows, and that it tells the truth.

The claim the preview rests on is that it shows part of the real graph, not a
second rendering of the structure. Without Java that is checked on the table:
the preview rows get the same positions and successors as in the whole log.
With Java (``rml``) it is checked on the graphs themselves.
"""

from __future__ import annotations

import pandas as pd
import pytest
from rdflib import URIRef
from rdflib.namespace import RDF

from elkg.mapping import GraphOptions, MappingError, preview_frame, preview_graph, typical_cases
from elkg.mapping.options import GRAPH_VARIANTS
from elkg.mapping.table import NEXT_CASE_COLUMN, SEQ_COLUMN, build_table, safe_name
from elkg.mapping.vocabulary import ELKG
from elkg.mapping.yarrrml import generate_default_mapping, referenced_columns
from elkg.preprocessing import ACTIVITY_COLUMN, CASE_COLUMN, TIMESTAMP_COLUMN

CASE = safe_name(CASE_COLUMN)


def _log(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=[CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN])
    df[TIMESTAMP_COLUMN] = pd.to_datetime(df[TIMESTAMP_COLUMN], utc=True)
    return df


# ---------------------------------------------------------------------------
# Which case
# ---------------------------------------------------------------------------
def test_variants_are_ranked_by_how_many_cases_follow_them():
    df = _log(
        [
            ["x", "A", "2024-01-01 10:00"], ["x", "C", "2024-01-01 11:00"],
            ["a", "A", "2024-01-02 10:00"], ["a", "B", "2024-01-02 11:00"],
            ["b", "A", "2024-01-03 10:00"], ["b", "B", "2024-01-03 11:00"],
            ["c", "A", "2024-01-04 10:00"], ["c", "B", "2024-01-04 11:00"],
            ["y", "A", "2024-01-05 10:00"], ["y", "C", "2024-01-05 11:00"],
            ["z", "B", "2024-01-06 10:00"],
        ]
    )
    cases = typical_cases(df)
    assert [(c.rank, c.case, c.n_events) for c in cases] == [(1, "a", 2), (2, "x", 2), (3, "z", 1)]
    assert [round(c.share, 3) for c in cases] == [0.5, 0.333, 0.167]


def test_a_variant_is_shown_by_the_case_that_starts_first_not_the_first_in_the_file():
    df = _log(
        [
            ["late", "A", "2024-02-01 10:00"], ["late", "B", "2024-02-01 11:00"],
            ["early", "B", "2024-01-01 11:00"], ["early", "A", "2024-01-01 10:00"],
        ]
    )
    (only,) = typical_cases(df)
    assert only.case == "early"  # its rows are out of order in the file, too


def test_the_number_of_example_cases_is_limited(stress_log_df):
    assert len(typical_cases(stress_log_df, limit=3)) == 3
    assert [c.rank for c in typical_cases(stress_log_df)] == list(range(1, 8))


def test_a_log_without_timestamps_has_no_example_case():
    df = _log([["1", "A", None], ["1", "B", None]])
    assert typical_cases(df) == []
    assert typical_cases(df.iloc[0:0]) == []


# ---------------------------------------------------------------------------
# Which rows
# ---------------------------------------------------------------------------
def test_the_preview_takes_the_first_events_in_time_order(stress_log_df):
    frame = preview_frame(stress_log_df, "1", 3)
    assert frame[CASE_COLUMN].tolist() == ["1", "1", "1", "2"]
    # The tie at 10:00:00 keeps the input order, as the table does.
    assert frame[ACTIVITY_COLUMN].tolist()[:3] == [
        "A_SUBMITTED",
        "A_PARTLYSUBMITTED",
        "W_Completeren aanvraag",
    ]


def test_the_extra_row_is_the_first_event_of_the_case_the_table_links_next(stress_log_df):
    table = build_table(stress_log_df, [CASE, NEXT_CASE_COLUMN])
    linked = dict(table.dropna().itertuples(index=False, name=None))
    for case in stress_log_df[CASE_COLUMN].unique():
        frame = preview_frame(stress_log_df, case, 2)
        extra = frame.loc[frame[CASE_COLUMN] != case]
        if case in linked:
            assert extra[CASE_COLUMN].tolist() == [linked[case]]
            first = stress_log_df.loc[stress_log_df[CASE_COLUMN] == linked[case], TIMESTAMP_COLUMN].min()
            assert extra[TIMESTAMP_COLUMN].tolist() == [first]
        else:
            assert extra.empty  # the last case has nothing after it
    # Cases 9 and 10 start at the same moment; the id decides, as a string.
    assert linked["10"] == "9"


@pytest.mark.parametrize("variant", GRAPH_VARIANTS)
@pytest.mark.parametrize("case", ["1", "2", "4", "10"])
def test_preview_rows_get_the_positions_and_successors_of_the_whole_log(stress_log_df, variant, case):
    """Every cell the preview maps is the cell the full run maps, except a
    successor the preview cuts off. So its triples are triples of the graph."""
    document = generate_default_mapping(stress_log_df, variant=variant)
    names = referenced_columns(document)
    whole = build_table(stress_log_df, names).set_index([CASE, SEQ_COLUMN])
    preview = build_table(preview_frame(stress_log_df, case, 3), names)

    for row in preview.to_dict("records"):
        expected = whole.loc[(row[CASE], row[SEQ_COLUMN])].to_dict()
        for name, value in row.items():
            if name in (CASE, SEQ_COLUMN, NEXT_CASE_COLUMN):
                continue
            cut_off = name.startswith("__next")
            assert value == expected[name] or (value is None and cut_off), (row[CASE], name)
    # The case chain is one edge per case, on whichever of its rows the table
    # puts it; the triple has the case as its subject either way.
    if NEXT_CASE_COLUMN in names:
        shown = set(preview.loc[preview[CASE] == case, NEXT_CASE_COLUMN].dropna())
        assert shown == set(whole.loc[case, NEXT_CASE_COLUMN].dropna())


def test_an_unknown_case_cannot_be_previewed(stress_log_df):
    with pytest.raises(MappingError, match="no case"):
        preview_frame(stress_log_df, "404")


# ---------------------------------------------------------------------------
# The real chain
# ---------------------------------------------------------------------------
@pytest.mark.rml
@pytest.mark.parametrize("variant", GRAPH_VARIANTS)
def test_the_preview_is_part_of_the_graph_of_the_whole_log(stress_log_df, mapped, variant):
    document = generate_default_mapping(stress_log_df, variant=variant)
    graph, case = preview_graph(stress_log_df, document, "2", 4)
    whole = mapped(stress_log_df, document).graph

    assert case == URIRef("http://example.org/elkg/case/2")
    assert set(graph) <= set(whole)
    assert len(set(graph.objects(case, ELKG.contains))) == 4
    if variant != "minimal":
        assert set(graph.objects(case, ELKG.caseFollows)) == set(whole.objects(case, ELKG.caseFollows))


@pytest.mark.rml
def test_a_case_with_a_single_event_can_be_previewed(stress_log_df):
    document = generate_default_mapping(stress_log_df, variant="minimal")
    graph, case = preview_graph(stress_log_df, document, "3")
    events = list(graph.objects(case, ELKG.contains))
    assert len(events) == 1
    assert (events[0], RDF.type, ELKG.Event) in graph


@pytest.mark.rml
def test_dates_whose_order_only_the_whole_log_proves_are_previewed_as_dates(stress_log_df, mapped):
    """Only case 5's 25.12.2012 proves that the day comes first. Case 2 and the
    case after it (3) are all the preview maps, and their dates read either
    way; mapped on their own, they would be text under an xsd:date type."""
    planned = {"1": "05.01.2012", "2": "03.02.2012", "3": "07.03.2012", "4": "08.04.2012",
               "9": "09.05.2012", "10": "10.06.2012", "5": "25.12.2012"}
    df = stress_log_df.assign(**{"case:geplant": stress_log_df[CASE_COLUMN].map(planned)})
    document = generate_default_mapping(df, variant="minimal")
    graph, _ = preview_graph(df, document, "2", 4)

    assert set(graph) <= set(mapped(df, document).graph)
    values = {str(v) for v in graph.objects(None, ELKG.value)}
    assert {"2012-02-03", "2012-03-07"} <= values


#: Every value level as a node per event: the preview keeps showing only
#: triples of the graph.
PER_EVENT = GraphOptions(activity="event", resource="event", timestamp="event", attributes="event")
PER_EVENT_CHAINED = GraphOptions(activity="event_chain", resource="event_chain", timestamp="event_chain")


@pytest.mark.parametrize("options", [PER_EVENT, PER_EVENT_CHAINED])
@pytest.mark.parametrize("case", ["1", "2", "4", "10"])
def test_preview_rows_of_nodes_per_event_are_rows_of_the_whole_log(stress_log_df, case, options):
    document = generate_default_mapping(stress_log_df, options=options)
    names = referenced_columns(document)
    whole = build_table(stress_log_df, names).set_index([CASE, SEQ_COLUMN])
    preview = build_table(preview_frame(stress_log_df, case, 3), names)
    for row in preview.to_dict("records"):
        expected = whole.loc[(row[CASE], row[SEQ_COLUMN])].to_dict()
        for name, value in row.items():
            if name in (CASE, SEQ_COLUMN, NEXT_CASE_COLUMN):
                continue
            assert value == expected[name] or (value is None and name.startswith("__next")), (case, name)


@pytest.mark.rml
def test_the_preview_of_nodes_per_event_is_part_of_the_graph(stress_log_df, mapped):
    document = generate_default_mapping(stress_log_df, options=PER_EVENT)
    graph, case = preview_graph(stress_log_df, document, "2", 4)
    assert set(graph) <= set(mapped(stress_log_df, document).graph)
    assert len(set(graph.subjects(RDF.type, ELKG.Activity))) == 5  # 4 events + the next case's first


ACROSS = GraphOptions(chains_across_cases=True)


@pytest.mark.rml
@pytest.mark.parametrize("options", [ACROSS, PER_EVENT_CHAINED.override(chains_across_cases=True)])
@pytest.mark.parametrize("case, events", [("3", 3), ("2", 3), ("2", 6)])
def test_the_preview_with_chains_across_cases_is_part_of_the_graph(stress_log_df, mapped, case, events, options):
    """Case 3 has one event and case 2 six: shown whole, the last event links into
    the next case; cut short, the chains stay within the case."""
    document = generate_default_mapping(stress_log_df, options=options)
    graph, case_iri = preview_graph(stress_log_df, document, case, events)
    whole = mapped(stress_log_df, document).graph
    assert set(graph) <= set(whole)
    shown = set(graph.objects(case_iri, ELKG.contains))
    crossing = [o for s in shown for o in graph.objects(s, ELKG.directlyFollows) if o not in shown]
    complete = events >= int((stress_log_df[CASE_COLUMN] == case).sum())
    assert bool(crossing) == complete


@pytest.mark.parametrize("options", [ACROSS, PER_EVENT_CHAINED.override(chains_across_cases=True)])
@pytest.mark.parametrize(
    "case, events, n_cases",
    [("2", 3, 3), ("3", 1, 2), ("4", 2, 3), ("1", 3, 2), ("1", 6, 3), ("9", 2, 2), ("10", 2, 3)],
)
def test_preview_rows_across_cases_get_the_successors_of_the_whole_log(stress_log_df, options, case, events, n_cases):
    """Several cases, some cut short (the stress log's cases start in the order
    1, 2, 3, 4, 10, 9, 5 with 6, 6, 1, 3, 2, 2, 3 events): every successor in
    the preview is the whole log's, and the trace runs into the next case from
    exactly the cases shown in full."""
    from elkg.mapping.preview import cut_cases, shown_cases
    from elkg.mapping.table import next_across_column

    document = generate_default_mapping(stress_log_df, options=options)
    names = referenced_columns(document)
    whole = build_table(stress_log_df, names).set_index([CASE, SEQ_COLUMN])
    cut = cut_cases(stress_log_df, case, events, n_cases)
    preview = build_table(preview_frame(stress_log_df, case, events, n_cases), names, cut_cases=cut)

    trace = next_across_column(CASE_COLUMN)
    crossing = set()
    for row in preview.to_dict("records"):
        expected = whole.loc[(row[CASE], row[SEQ_COLUMN])].to_dict()
        for name, value in row.items():
            if name in (CASE, SEQ_COLUMN, NEXT_CASE_COLUMN):
                continue
            assert value == expected[name] or (value is None and name.startswith("__next")), (row[CASE], name)
        if row[trace] is not None and row[trace] != row[CASE]:
            crossing.add(row[CASE])
    shown = shown_cases(stress_log_df, case, n_cases)
    assert crossing == {c for c in shown if c not in cut and c != "5"}  # 5 starts last


def test_a_chain_across_cases_does_not_pass_over_a_case_cut_short():
    """Case B is cut after its first event, which has no resource. In the whole
    log A's resource is followed by B's second one; the preview rows alone would
    link it to C's. With B named as cut, the cell stays empty."""
    from elkg.mapping.preview import cut_cases
    from elkg.mapping.table import next_across_column
    from elkg.preprocessing import RESOURCE_COLUMN

    df = pd.DataFrame(
        [
            ("A", "a", "2024-01-01 08:00", "r1"),
            ("B", "a", "2024-01-01 09:00", None),
            ("B", "b", "2024-01-01 09:30", "r2"),
            ("C", "a", "2024-01-01 10:00", "r4"),
            ("B", "c", "2024-01-01 11:00", "r3"),
        ],
        columns=[CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN, RESOURCE_COLUMN],
    )
    df[TIMESTAMP_COLUMN] = pd.to_datetime(df[TIMESTAMP_COLUMN], utc=True)
    names = referenced_columns(generate_default_mapping(df, options=ACROSS))
    column = next_across_column(RESOURCE_COLUMN)
    assert column in names

    frame = preview_frame(df, "A", 1, 2)
    assert frame[CASE_COLUMN].tolist() == ["A", "B", "C"]
    whole = build_table(df, names)
    assert whole.loc[df[CASE_COLUMN] == "A", column].tolist() == ["r2"]
    assert build_table(frame, names).loc[0, column] == "r4"  # what the rows alone would say
    cut = cut_cases(df, "A", 1, 2)
    assert cut == {"B"}
    assert build_table(frame, names, cut_cases=cut).loc[0, column] is None


@pytest.mark.rml
def test_a_case_shown_in_full_links_into_a_next_case_that_is_cut_short(stress_log_df, mapped):
    """Case 3 (one event) shown in full, case 4 cut after one of its three: the
    trace runs from case 3 into case 4, and nothing leaves case 4."""
    from elkg.mapping.preview import case_node

    document = generate_default_mapping(stress_log_df, options=ACROSS)
    graph, first = preview_graph(stress_log_df, document, "3", 1, n_cases=2)
    assert set(graph) <= set(mapped(stress_log_df, document).graph)
    ones = set(graph.objects(first, ELKG.contains))
    twos = set(graph.objects(case_node(graph, "4"), ELKG.contains))
    assert any(o in twos for s in ones for o in graph.objects(s, ELKG.directlyFollows))
    assert not [o for s in twos for o in graph.objects(s, ELKG.directlyFollows)]


@pytest.mark.rml
@pytest.mark.parametrize("event_chain", [True, False])
@pytest.mark.parametrize(
    "level", ["chain", "event_chain"], ids=["values per value", "values per event"]
)
def test_the_drawing_shows_only_the_trace_crossing_into_the_next_case(stress_log_df, mapped, event_chain, level):
    """Shown whole, case 3's chains run into the next case. The drawing shows
    the trace there (violet, into the next case's first event) and none of the
    value chains, though the graph has them: one violet line per kind of value
    hid more than it showed."""
    from elkg.export import case_graph_dot
    from elkg.export.report import _ACROSS_COLOUR

    options = GraphOptions(
        chains_across_cases=True, event_chain=event_chain, activity=level, resource=level, timestamp=level
    )
    document = generate_default_mapping(stress_log_df, options=options)
    graph, case_iri = preview_graph(stress_log_df, document, "3", 3)
    dot = case_graph_dot(graph, case_iri)
    assert dot.count(_ACROSS_COLOUR) == (1 if event_chain else 0)
    assert dot.count('label="elkg:Event\\n') == (2 if event_chain else 1)  # case 3's event (and the next case's first)
    # the value chains do cross in the graph the preview drew from
    assert any(
        (o, ELKG.directlyFollows, None) in graph
        for e in graph.objects(case_iri, ELKG.contains)
        for o in graph.objects(e, ELKG.hasActivity)
    )

    plain, case_iri = preview_graph(stress_log_df, generate_default_mapping(stress_log_df), "3", 3)
    assert _ACROSS_COLOUR not in case_graph_dot(plain, case_iri)


@pytest.mark.rml
def test_the_first_event_of_the_next_case_stands_in_a_frame_of_its_own_under_its_case(stress_log_df):
    """Case 3 shown whole: its chains run into case 4, whose first event is drawn
    in a frame named for it and joined to its case box, not loose among the
    shown cases."""
    import re

    from elkg.export import case_graph_dot

    document = generate_default_mapping(stress_log_df, options=GraphOptions(chains_across_cases=True))
    graph, case_iri = preview_graph(stress_log_df, document, "3", 3)
    dot = case_graph_dot(graph, case_iri)
    frame = re.search(r'subgraph cluster_\d+ \{ label="next case 4, first event";[^}]*\}', dot)
    assert frame, dot
    first = re.search(r'(n\d+) \[label="elkg:Event\\nevent/4/0"', dot).group(1)
    case_box = re.search(r'(n\d+) \[label="elkg:Case\\n4"', dot).group(1)
    assert re.search(rf"\b{first}\b", frame.group(0))
    assert f"{case_box} -> {first} [dir=both]" in dot  # contains and hasCase, as for the shown cases


@pytest.mark.rml
@pytest.mark.parametrize("n_cases", [1, 2])
def test_chains_within_a_case_are_not_drawn_as_crossing_cases(stress_log_df, n_cases):
    """Each event points at a value of every attribute column. The values of one
    column follow each other within the case; drawn violet, they read as edges
    into another case."""
    from elkg.export import case_graph_dot
    from elkg.export.report import _ACROSS_COLOUR
    from elkg.mapping.preview import case_node, shown_cases

    graph, case_iri = preview_graph(stress_log_df, generate_default_mapping(stress_log_df), "1", 6, n_cases=n_cases)
    more = [case_node(graph, case) for case in shown_cases(stress_log_df, "1", n_cases)[1:]]
    assert _ACROSS_COLOUR not in case_graph_dot(graph, case_iri, max_events=6, more_cases=more)


_LINE_FORMS = {
    "full": GraphOptions(),
    "minimal": GraphOptions.preset("minimal"),
    "per event": GraphOptions(activity="event", resource="event", timestamp="event", attributes="event"),
    "literal": GraphOptions(activity="literal", resource="literal", timestamp="literal", attributes="literal"),
    "across": GraphOptions(chains_across_cases=True),
    "per event chained": GraphOptions(activity="event_chain", resource="event_chain", timestamp="event_chain"),
    "per event chained across": GraphOptions(activity="event_chain", resource="event_chain", timestamp="event_chain", chains_across_cases=True),
}


@pytest.mark.rml
@pytest.mark.parametrize("name", sorted(_LINE_FORMS))
@pytest.mark.parametrize("case", ["1", "3", "4"])
def test_every_line_shown_under_a_choice_is_a_triple_of_the_graph(stress_log_df, mapped, name, case):
    """The lines under each choice are filled from the mapping in Python; they
    must be triples RMLMapper writes for the whole log, nothing else."""
    from rdflib import Literal
    from rdflib.namespace import RDF

    from elkg.mapping.preview import value_triples

    document = generate_default_mapping(stress_log_df, options=_LINE_FORMS[name])
    graph = mapped(stress_log_df, document).graph
    prefixes = document["prefixes"]

    def term(value):
        if value[0] == "iri":
            return URIRef(value[1])
        if value[0] == "curie":
            prefix, _, local = value[1].partition(":")
            return URIRef(prefixes[prefix] + local)
        prefix, _, local = value[2].partition(":")
        return Literal(value[1], datatype=URIRef(prefixes[prefix] + local))

    def predicate(name):
        if name == "a":
            return RDF.type
        prefix, _, local = name.partition(":")
        return URIRef(prefixes[prefix] + local)

    found = value_triples(stress_log_df, document, case)
    assert set(found) >= {"activity", "timestamp", "case_attributes"}
    for kind, triples in found.items():
        for s, p, o in triples:
            assert (URIRef(s), predicate(p), term(o)) in graph, (kind, s, p, o)


def test_the_lines_follow_the_chosen_form(stress_log_df):
    from elkg.mapping.preview import value_lines

    def lines(**form):
        return value_lines(stress_log_df, generate_default_mapping(stress_log_df, options=GraphOptions(**form)), "1")

    assert "elkg:timestampValue" in lines(timestamp="literal")["timestamp"][0]
    assert len(lines(timestamp="literal")["timestamp"]) == 1  # a literal is no node
    assert "<timestamp/" in lines(timestamp="node")["timestamp"][0]
    assert "<event/1/0/timestamp>" in lines(timestamp="event")["timestamp"][0]
    assert "elkg:directlyFollows" in lines(timestamp="chain")["timestamp"][1]
    assert "elkg:directlyFollows" not in lines(timestamp="node")["timestamp"][1]
    assert "attr:lifecycle%3Atransition" in lines()["attributes"][1]  # the column, as the file names it
    # a case attribute stands on the case, beside the event's
    assert lines()["case_attributes"][0].startswith("<case/1> elkg:hasAttributeValue <value/")
    assert "<case/1/value/" in lines(attributes="event")["case_attributes"][0]  # one node per case
    assert lines(attributes="literal")["case_attributes"][0].startswith("<case/1> attr:")


def test_the_shown_cases_are_the_ones_that_start_one_after_another(stress_log_df):
    from elkg.mapping.preview import _following_case, shown_cases

    cases = shown_cases(stress_log_df, "1", 3)
    assert cases[0] == "1" and len(cases) == 3
    assert cases[1] == _following_case(stress_log_df, "1")
    assert cases[2] == _following_case(stress_log_df, cases[1])
    assert shown_cases(stress_log_df, "1", 1) == ["1"]


@pytest.mark.rml
@pytest.mark.parametrize("name", sorted(_LINE_FORMS))
@pytest.mark.parametrize("n_cases, events", [(2, 3), (3, 2), (2, 10)])
def test_a_preview_of_several_cases_is_part_of_the_graph(stress_log_df, mapped, name, n_cases, events):
    """Several cases that follow each other: caseFollows between them and the
    chains across cases are the graph's own."""
    document = generate_default_mapping(stress_log_df, options=_LINE_FORMS[name])
    graph, _ = preview_graph(stress_log_df, document, "1", events, n_cases=n_cases)
    assert set(graph) <= set(mapped(stress_log_df, document).graph)


@pytest.mark.rml
def test_per_value_shares_a_node_between_the_cases_per_event_does_not(stress_log_df):
    """What the second case is for: one activity node for both cases per
    value, one per event with nodes of their own."""
    from elkg.export import case_graph_dot
    from elkg.mapping.preview import case_node, shown_cases
    from tests.export.test_report import boxes, framed

    def activity_targets(options):
        document = generate_default_mapping(stress_log_df, options=options)
        graph, first = preview_graph(stress_log_df, document, "1", 3, n_cases=2)
        second = case_node(graph, shown_cases(stress_log_df, "1", 2)[1])
        dot = case_graph_dot(graph, first, max_events=3, more_cases=[second])
        assert dot.count('label="elkg:Case\\n') >= 2  # both cases drawn
        assert 'label="1 · case 1"' in dot and 'label="2 · case ' in dot  # a frame each
        assert not boxes(dot, "elkg:Attribute") & framed(dot)  # the column node is shared
        return {o for s, o in graph.subject_objects(ELKG.hasActivity)}, dot

    shared, dot = activity_targets(GraphOptions())
    assert not boxes(dot, "elkg:Activity") & framed(dot)  # shared: outside the frames
    own, dot = activity_targets(GraphOptions(activity="event"))
    assert boxes(dot, "elkg:Activity") <= framed(dot)  # in the frame of their case
    assert len(shared) < len(own)  # equal activities in both cases meet in one node


def test_the_example_of_the_forms_is_ben_twice_in_each_form():
    """The Turtle under the explanation of the forms, the same for every log."""
    from elkg.mapping.preview import forms_example

    example = forms_example()
    assert example["literal"] == [
        '<event/1/0> elkg:resourceValue "Ben"^^xsd:string .',
        '<event/1/1> elkg:resourceValue "Ben"^^xsd:string .',
    ]
    assert example["node"] == [
        "<event/1/0> elkg:hasResource <resource/Ben> .",
        "<event/1/1> elkg:hasResource <resource/Ben> .",
        '<resource/Ben> a elkg:Resource ;\n    rdfs:label "Ben"^^xsd:string .',
    ]
    assert example["event"] == [
        "<event/1/0> elkg:hasResource <event/1/0/resource> .",
        '<event/1/0/resource> a elkg:Resource ;\n    rdfs:label "Ben"^^xsd:string .',
        "<event/1/1> elkg:hasResource <event/1/1/resource> .",
        '<event/1/1/resource> a elkg:Resource ;\n    rdfs:label "Ben"^^xsd:string .',
    ]


@pytest.mark.rml
@pytest.mark.parametrize("form", ["literal", "node", "event"])
def test_the_example_of_the_forms_is_what_rmlmapper_writes(mapped, form):
    """Read back as Turtle, every line of the example is a triple RMLMapper
    writes for the example's log in that form."""
    from rdflib import Graph

    from elkg.mapping.preview import _forms_example_log, forms_example

    df = _forms_example_log()
    document = generate_default_mapping(df, options=GraphOptions(resource=form))
    prefixes = "".join(f"@prefix {name}: <{iri}> .\n" for name, iri in document["prefixes"].items())
    turtle = Graph().parse(
        data=prefixes + "\n".join(forms_example()[form]), format="turtle", publicID=document["prefixes"]["base"]
    )
    assert len(turtle) > 0
    assert set(turtle) <= set(mapped(df, document).graph)
