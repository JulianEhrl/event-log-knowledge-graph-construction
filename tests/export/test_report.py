"""Tests for the drawing of one case (the mapping preview), on hand-built graphs.

No Graphviz is needed: the tests read the DOT text. Whether it renders is
checked in the GUI.
"""

from __future__ import annotations

import random
import re

import pytest

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, XSD

from elkg.export import case_graph_dot
from elkg.export.report import _ordered_events, _value_row, _wrap, graph_checks
from elkg.mapping import ELKG, GraphOptions, generate_default_mapping
from elkg.mapping.estimate import LogFigures

BASE = "http://example.org/elkg/"
ATTR = Namespace(BASE + "attribute/")


def iri(path: str) -> URIRef:
    return URIRef(BASE + path)


def _triples(resource_as_node: bool = True) -> list[tuple]:
    """Case 1 with three events, in the shape of the ``standard`` level.

    The activity ``A`` occurs twice and the second event has no resource, so
    the drawing has a shared node and a chain across a gap.
    """
    case = iri("case/1")
    events = [iri(f"event/1/{seq}") for seq in range(3)]
    amount = iri("value/case_AMOUNT_REQ/5000")
    triples = [
        (case, RDF.type, ELKG.Case),
        (case, RDFS.label, Literal("1", datatype=XSD.string)),
        # the trace attribute in the generic form: value node above the case
        (case, ELKG.hasAttributeValue, amount),
        (amount, RDF.type, ELKG.AttributeValue),
        (amount, ELKG.attributeType, iri("attribute/AMOUNT_REQ")),
        (amount, ELKG.value, Literal("5000", datatype=XSD.integer)),
        (iri("attribute/AMOUNT_REQ"), RDF.type, ELKG.Attribute),
        (case, ELKG.caseFollows, iri("case/2")),
        (iri("case/2"), RDF.type, ELKG.Case),
        (iri("case/2"), RDFS.label, Literal("2", datatype=XSD.string)),
        (iri("attribute/lifecycle%3Atransition"), RDF.type, ELKG.Attribute),
    ]
    for activity in ("A", "B"):
        node = iri(f"activity/{activity}")
        triples += [(node, RDF.type, ELKG.Activity), (node, RDFS.label, Literal(activity, datatype=XSD.string))]
    value = iri("value/lifecycle_transition/complete")
    triples += [
        (value, RDF.type, ELKG.AttributeValue),
        (value, ELKG.attributeType, iri("attribute/lifecycle%3Atransition")),
        (value, ELKG.value, Literal("complete", datatype=XSD.string)),
        (value, ELKG.directlyFollows, value),
    ]
    for seq, (event, activity, resource) in enumerate(zip(events, "ABA", ["r1", None, "r2"])):
        triples += [
            (event, RDF.type, ELKG.Event),
            (case, ELKG.contains, event),
            (event, ELKG.hasCase, case),
            (event, ELKG.hasActivity, iri(f"activity/{activity}")),
            (event, ELKG.timestampValue, Literal(f"2024-01-01T1{seq}:00:00+00:00", datatype=XSD.dateTime)),
            (event, ELKG.hasAttributeValue, value),
        ]
        if resource and resource_as_node:
            triples += [
                (event, ELKG.hasResource, iri(f"resource/{resource}")),
                (iri(f"resource/{resource}"), RDF.type, ELKG.Resource),
                (iri(f"resource/{resource}"), RDFS.label, Literal(resource, datatype=XSD.string)),
            ]
        elif resource:
            triples.append((event, ELKG.resourceValue, Literal(resource, datatype=XSD.string)))
    triples += [
        (events[0], ELKG.directlyFollows, events[1]),
        (events[1], ELKG.directlyFollows, events[2]),
        (iri("activity/A"), ELKG.directlyFollows, iri("activity/B")),
        (iri("activity/B"), ELKG.directlyFollows, iri("activity/A")),
    ]
    if resource_as_node:
        triples.append((iri("resource/r1"), ELKG.directlyFollows, iri("resource/r2")))
    return triples


def _graph(triples) -> Graph:
    graph = Graph()
    graph.bind("elkg", str(ELKG))
    graph.bind("attr", str(ATTR))
    for triple in triples:
        graph.add(triple)
    return graph


def _dot(**kwargs) -> str:
    return case_graph_dot(_graph(_triples(**kwargs)), iri("case/1"))


def _labels(dot: str) -> list[str]:
    return re.findall(r'\[label="((?:[^"\\]|\\.)*)"', dot)


def test_a_shared_value_is_one_box_and_every_event_its_own():
    labels = _labels(_dot())
    assert labels.count("elkg:Activity\\nA") == 1  # used by two events, drawn once
    assert sum(label.startswith("elkg:Event\\n") for label in labels) == 3
    assert "elkg:Case\\n2" in labels  # the case that follows


def test_literals_are_dashed_boxes_with_their_datatype():
    dot = _dot()
    literal_lines = [line for line in dot.splitlines() if "dashed" in line and "cluster" not in line]
    assert len(literal_lines) == 3  # the three timestamps
    assert all("xsd:dateTime" in line for line in literal_lines)
    assert not any("elkg:Event" in line for line in literal_lines)


def test_case_attribute_values_sit_above_the_case_with_their_attribute_above():
    dot = _dot()
    labels = _labels(dot)
    assert "elkg:AttributeValue\\n5000" in labels  # a box, not a dashed literal
    assert "elkg:Attribute\\nattribute/AMOUNT_REQ" in labels
    # Named once at the left of their rows, like the rows below the events;
    # the rows above the case count down from -1.
    assert re.search(r'row_1 \[label=<<TABLE [^>]*><TR><TD ALIGN="LEFT" BALIGN="LEFT"><FONT COLOR="#[0-9a-f]+">elkg:hasAttributeValue</FONT>', dot)
    assert "row_1" in dot and "row_2" in dot
    assert dot.count("elkg:attributeType") == 2  # once per attribute row


def test_the_turtle_excerpt_carries_the_case_attribute_values():
    from elkg.export import sample_case_turtle

    turtle = sample_case_turtle(_graph(_triples()))
    assert "elkg:hasAttributeValue <http://example.org/elkg/value/case_AMOUNT_REQ/5000>" in turtle
    # the value node itself is in the excerpt, with its literal (Turtle writes
    # an xsd:integer as a bare number)
    assert "elkg:attributeType attr:AMOUNT_REQ ;\n    elkg:value 5000 ." in turtle


def test_contains_and_has_case_are_one_line_with_two_arrowheads():
    dot = _dot()
    assert dot.count("dir=both") == 3
    assert '>elkg:contains</FONT><BR ALIGN="LEFT"/><FONT COLOR="#76808c">elkg:hasCase<' in dot  # named once


def test_every_row_is_named_once_at_its_left_instead_of_on_its_edges():
    dot = _dot()
    assert dot.count("elkg:hasActivity") == 1
    assert dot.count("elkg:hasAttributeValue") == 2  # the case row and the event row
    # events, activities, resources and attribute values each have a chain
    assert dot.count("→ elkg:directlyFollows") == 4
    # Only the edge outside the rows keeps a label: caseFollows.
    assert len(re.findall(r"-> n\d+ \[label=", dot)) == 1


def test_a_row_name_has_the_colour_of_its_edges():
    from elkg.export.report import _EDGE_COLOUR, _KIND_COLOURS

    dot = _dot()
    assert f'<FONT COLOR="{_KIND_COLOURS["activity"]}">elkg:hasActivity</FONT>' in dot
    assert f'<FONT COLOR="{_KIND_COLOURS["activity"]}">→ elkg:directlyFollows</FONT>' in dot
    # every name starts at the same left edge: one width for all
    assert len(set(re.findall(r'row_?\d+ \[label=<<TABLE [^>]*WIDTH="(\d+)"', dot))) == 1
    assert f'<FONT COLOR="{_EDGE_COLOUR}">elkg:contains</FONT>' in dot  # between case and events: grey


def test_a_timestamp_breaks_between_date_and_time():
    assert _wrap("2011-10-01T06:11:08.866000+00:00") == ["2011-10-01", "T06:11:08.866000+00:00"]
    assert _wrap("W_Completeren aanvraag") == ["W_Completeren aanvraag"]
    assert _wrap("attribute/lifecycle:transition") == ["attribute/lifecycle:", "transition"]


def test_a_value_keeps_its_row_whether_node_or_literal():
    node_graph, literal_graph = _graph(_triples()), _graph(_triples(resource_as_node=False))
    event = iri("event/1/0")
    assert _value_row(node_graph, ELKG.hasResource, iri("resource/r1")) == _value_row(
        literal_graph, ELKG.resourceValue, Literal("r1", datatype=XSD.string)
    )
    # For attributes, the column's literal predicate is the attribute node's IRI.
    value = iri("value/lifecycle_transition/complete")
    assert _value_row(node_graph, ELKG.hasAttributeValue, value) == _value_row(
        node_graph, URIRef(BASE + "attribute/lifecycle%3Atransition"), Literal("complete")
    )
    assert _value_row(node_graph, ELKG.hasActivity, event) != _value_row(node_graph, ELKG.hasResource, event)


def test_the_drawing_does_not_depend_on_the_order_the_triples_were_read():
    triples = _triples()
    shuffled = triples[:]
    random.Random(7).shuffle(shuffled)
    case = iri("case/1")
    assert case_graph_dot(_graph(triples), case) == case_graph_dot(_graph(shuffled), case)


def test_events_are_drawn_along_their_chain_else_in_natural_order():
    graph = Graph()
    case = iri("case/1")
    nine, ten = iri("event/1/9"), iri("event/1/10")
    for event in (ten, nine):
        graph.add((case, ELKG.contains, event))
    assert _ordered_events(graph, case) == [nine, ten]  # not "10" before "9"
    graph.add((ten, ELKG.directlyFollows, nine))
    assert _ordered_events(graph, case) == [ten, nine]


def test_the_number_of_events_can_be_limited():
    labels = _labels(case_graph_dot(_graph(_triples()), iri("case/1"), max_events=2))
    assert sum(label.startswith("elkg:Event\\n") for label in labels) == 2


def test_quotes_and_backslashes_cannot_break_the_dot_text():
    triples = _triples()
    triples.append((iri("activity/B"), RDFS.label, Literal('say "hi" \\ bye', datatype=XSD.string)))
    triples.remove((iri("activity/B"), RDFS.label, Literal("B", datatype=XSD.string)))
    dot = case_graph_dot(_graph(triples), iri("case/1"))
    assert 'say \\"hi\\" \\\\ bye' in dot
    # Every line opens and closes its quoted strings.
    for line in dot.splitlines():
        assert len(re.findall(r'(?<!\\)"', line.replace("\\\\", ""))) % 2 == 0, line


def test_long_values_are_clipped_but_kept_whole_in_the_tooltip():
    long_value = "Kommentar " * 10
    triples = _triples()
    triples.append((iri("case/1"), ATTR["note"], Literal(long_value, datatype=XSD.string)))
    dot = case_graph_dot(_graph(triples), iri("case/1"))
    (label,) = [label for label in _labels(dot) if label.startswith('\\"Kommentar')]
    *value_lines, datatype = label.split("\\n")
    assert len(value_lines) == 2 and value_lines[-1].endswith('…\\"')
    assert datatype == "xsd:string"
    assert long_value in dot  # in the tooltip


def test_a_node_of_one_event_is_filled_and_a_shared_one_is_not():
    """Below the event's IRI means the event's own node: filled, like the event."""
    graph = _graph(_triples())
    own = iri("event/1/0/activity")
    graph.remove((iri("event/1/0"), ELKG.hasActivity, iri("activity/A")))
    graph.add((iri("event/1/0"), ELKG.hasActivity, own))
    graph.add((own, RDF.type, ELKG.Activity))
    graph.add((own, RDFS.label, Literal("A", datatype=XSD.string)))
    dot = case_graph_dot(graph, iri("case/1"))
    (own_line,) = [line for line in dot.splitlines() if 'tooltip="http://example.org/elkg/event/1/0/activity"' in line]
    (shared_line,) = [line for line in dot.splitlines() if 'tooltip="http://example.org/elkg/activity/A"' in line]
    assert "filled" in own_line and "filled" not in shared_line
    # inside the frame of its case; the shared node outside
    own_id, shared_id = own_line.split()[0], shared_line.split()[0]
    assert own_id in framed(dot) and shared_id not in framed(dot)


def framed(dot: str) -> set[str]:
    """The ids of the boxes inside a case frame."""
    return {
        node for line in dot.splitlines() if "subgraph cluster_" in line
        for node in re.findall(r"\bn\d+\b", line.split("fontsize=9;", 1)[1])
    }


def boxes(dot: str, title: str) -> set[str]:
    """The ids of the boxes whose label starts with ``title`` and a line break."""
    return set(re.findall(r'^  (n\d+) \[label="' + re.escape(title) + r"\\n", dot, re.M))


def test_a_frame_holds_the_case_and_its_events_but_not_a_shared_value():
    dot = _dot()
    assert 'label="1 · case 1"' in dot  # numbered in the order the cases start
    assert boxes(dot, "elkg:Event") <= framed(dot)
    assert not boxes(dot, "elkg:Case") & framed(dot)  # above its frame, not in it
    assert not boxes(dot, "elkg:Activity") & framed(dot)  # shared by every event with its value
    assert not any(label.endswith("\\ncase 1") for label in _labels(dot))  # no case line in a box


def test_each_kind_of_value_is_drawn_in_its_colour():
    """The preview speaks the blueprint's colours: a node, a literal and the
    edges into it take the colour of their kind of value."""
    from elkg.export.report import _CONTROL_FLOW_COLOUR, _KIND_COLOURS

    dot = _dot()
    by_label = {line.split(" [")[0].strip(): line for line in dot.splitlines() if "label=" in line and " -> " not in line}
    activity = [line for line in by_label.values() if "elkg:Activity" in line]
    assert activity and all(_KIND_COLOURS["activity"] in line for line in activity)
    events = [line for line in by_label.values() if "elkg:Event" in line]
    assert events and all(_CONTROL_FLOW_COLOUR in line for line in events)
    # the edge into an activity has the activity's colour
    activity_ids = {line.split(" [")[0].strip() for line in activity}
    into = [line for line in dot.splitlines() if " -> " in line and "invis" not in line
            and line.split(" -> ")[1].split(" ")[0].rstrip(";") in activity_ids]
    assert into and all(_KIND_COLOURS["activity"] in line for line in into)
    # a literal is dashed in the colour of its kind
    literal = _dot(resource_as_node=False)
    resource_literals = [line for line in literal.splitlines() if "dashed" in line and "label=" in line and " -> " not in line]
    assert resource_literals and any(_KIND_COLOURS["resource"] in line for line in resource_literals)


def test_turtle_html_colours_each_term_like_its_part_of_the_blueprint():
    import html as html_module
    import re as re_module

    from elkg.export.report import _CONTROL_FLOW_COLOUR, _EDGE_COLOUR, _KIND_COLOURS, turtle_html

    text = (
        "<event/1/0> elkg:hasResource <resource/112> .\n"
        "<resource/112> a elkg:Resource ;\n"
        '    rdfs:label "112"^^xsd:string ;\n'
        "    elkg:directlyFollows <resource/113> .\n"
        '<http://example.org/elkg/event/1/1> elkg:resourceValue "a<b & c"^^xsd:string ;\n'
        "    elkg:hasAttributeValue <event/1/1/value/lifecycle_transition> .\n"
    )
    out = turtle_html(text, BASE)

    def colour(token: str) -> str:
        (found,) = set(re_module.findall(rf'<span style="color:(#[0-9a-f]+)">{re_module.escape(token)}</span>', out))
        return found  # one colour wherever the term stands

    resource, blue = _KIND_COLOURS["resource"], _CONTROL_FLOW_COLOUR
    assert colour("&lt;event/1/0&gt;") == blue
    assert colour("elkg:hasResource") == resource and colour("&lt;resource/112&gt;") == resource
    assert colour("elkg:Resource") == resource and colour('"112"') == resource
    assert colour("rdfs:label") == resource and colour("elkg:directlyFollows") == resource
    assert colour("&lt;http://example.org/elkg/event/1/1&gt;") == blue  # full IRIs too
    assert colour('"a&lt;b &amp; c"') == resource  # the literal of resourceValue is a resource
    assert colour("&lt;event/1/1/value/lifecycle_transition&gt;") == _KIND_COLOURS["value"]
    assert _EDGE_COLOUR in out  # the datatypes
    # nothing but spans was added: without the tags it is the Turtle again
    assert html_module.unescape(re_module.sub(r"<[^>]+>", "", out)) == text


# ---------------------------------------------------------------------------
# The check of a mapped graph against the log
# ---------------------------------------------------------------------------
_CHECK_FORMS = {
    "full": GraphOptions(),
    "minimal": GraphOptions.preset("minimal"),
    "all per event": GraphOptions(activity="event", resource="event", timestamp="event", attributes="event"),
    "across": GraphOptions(chains_across_cases=True),
    "literals": GraphOptions(activity="literal", resource="literal", timestamp="literal", attributes="literal"),
    "per event with directly-follows": GraphOptions(activity="event_chain", resource="event_chain", timestamp="event_chain"),
    "per event with directly-follows across": GraphOptions(activity="event_chain", resource="event_chain", timestamp="event_chain", chains_across_cases=True),
}


def _attribute_columns(df) -> list[str]:
    roles = {"case:concept:name", "concept:name", "time:timestamp", "org:resource"}
    return [c for c in df.columns if c not in roles]


@pytest.mark.rml
@pytest.mark.parametrize("name", sorted(_CHECK_FORMS))
def test_every_check_of_the_graph_holds_in_every_form(stress_log_df, mapped, name):
    """Counted in the RMLMapper graph and in the log by pandas, the figures
    agree: on the stress log with its gaps, ties and odd characters too."""
    options = _CHECK_FORMS[name]
    graph = mapped(stress_log_df, generate_default_mapping(stress_log_df, options=options)).graph
    checks = graph_checks(graph, options, LogFigures(stress_log_df), _attribute_columns(stress_log_df))
    assert len(checks) >= 9  # all literals: activity nodes and hasActivity become one line
    assert [c for c in checks if not c.ok] == []
    assert not [c.reason for c in checks if "activitys" in c.reason or " a activity" in c.reason]


@pytest.mark.rml
def test_a_missing_edge_fails_its_check_and_only_that(stress_log_df, mapped):
    shared = mapped(stress_log_df, generate_default_mapping(stress_log_df)).graph
    graph = Graph()
    for triple in shared:  # the cached graph stays as it is
        graph.add(triple)
    graph.remove(next(iter(graph.triples((None, ELKG.hasCase, None)))))
    checks = graph_checks(graph, GraphOptions(), LogFigures(stress_log_df), _attribute_columns(stress_log_df))
    failed = [c for c in checks if not c.ok]
    assert [c.name for c in failed] == ["Link back to case (elkg:hasCase)"]
    assert failed[0].found == failed[0].expected - 1


@pytest.mark.rml
def test_the_process_map_is_checked_against_pm4py(stress_log_df, mapped):
    """The chain between activities holds the same pairs as pm4py's
    directly-follows graph of the log; a pair swapped for another one keeps
    the number and still fails."""
    shared = mapped(stress_log_df, generate_default_mapping(stress_log_df)).graph
    figures = LogFigures(stress_log_df)
    columns = _attribute_columns(stress_log_df)
    before = list(stress_log_df.columns)
    (check,) = [c for c in graph_checks(shared, GraphOptions(), figures, columns) if "pm4py" in c.name]
    assert check.ok and check.found > 0 and "the same pairs" in check.reason
    # pm4py adds a column to a frame it is given; the log must stay as it was
    assert list(stress_log_df.columns) == before
    # not where pm4py has nothing to compare with
    for options in (GraphOptions(chains_across_cases=True), GraphOptions(activity="event")):
        assert not [c for c in graph_checks(shared, options, figures, columns) if "pm4py" in c.name]

    graph = Graph()
    for triple in shared:  # the cached graph stays as it is
        graph.add(triple)
    activities = sorted(graph.subjects(RDF.type, ELKG.Activity))
    edge = next((s, p, o) for s, p, o in graph.triples((None, ELKG.directlyFollows, None)) if s in activities)
    graph.remove(edge)
    pairs = set(graph.triples((None, ELKG.directlyFollows, None)))
    swapped = next((a, ELKG.directlyFollows, b) for a in activities for b in activities
                   if (a, ELKG.directlyFollows, b) not in pairs and (a, b) != (edge[0], edge[2]))
    graph.add(swapped)
    (check,) = [c for c in graph_checks(graph, GraphOptions(), figures, columns) if "pm4py" in c.name]
    assert check.found == check.expected and not check.ok
    assert "2 pairs differ" in check.reason


def test_the_report_carries_the_check_against_the_log(tmp_path):
    """The figures the GUI folds away stand in the report in full, between
    the graph figures and the command line."""
    from elkg.export import export_report
    from elkg.export.report import GraphCheck, checks_markdown

    checks = [
        GraphCheck("Events (elkg:Event)", 3, 3, "3 events in the log"),
        GraphCheck("Trace (elkg:directlyFollows)", 1, 2, "3 events − 1 case"),
    ]
    text = checks_markdown(checks)
    assert text.startswith("## Check against the log")
    assert "1 of 2 figures agree." in text
    assert "| ✓ Events (elkg:Event) | 3 | 3 | 3 events in the log |" in text
    assert "| ✗ Trace (elkg:directlyFollows) | 1 | 2 |" in text
    path = export_report(Graph(), tmp_path / "graph.md", checks=checks, command="python -m elkg run x")
    written = path.read_text(encoding="utf-8")
    assert written.index("## Check against the log") < written.index("## Repeat on the command line")
    assert "## Check against the log" not in export_report(Graph(), tmp_path / "plain.md").read_text(encoding="utf-8")


def test_the_sample_turtle_can_use_short_iris():
    from rdflib import Graph

    from elkg.export import sample_case_turtle
    graph = _graph(_triples())
    short = sample_case_turtle(graph, short_iris=BASE)
    assert "@base" in short
    full = Graph().parse(data=sample_case_turtle(graph), format="turtle")
    assert set(Graph().parse(data=short, format="turtle")) == set(full)
