"""Tests for the drawing of the structure a set of building blocks produces.

No Graphviz is needed: the tests read the DOT text. Whether it renders is
checked in the GUI.
"""

from __future__ import annotations

import re

import pytest

from elkg.export import SchemaCounts, schema_dot
from elkg.export.report import (
    _ACROSS_COLOUR,
    _CONTROL_FLOW_COLOUR,
    _EDGE_COLOUR,
    _KIND_COLOURS,
    _OFF_COLOUR,
    absent_parts,
    changed_parts,
)
from elkg.mapping import GRAPH_VARIANTS, GraphOptions

COUNTS = SchemaCounts(
    cases=13_087,
    events=262_200,
    activities=24,
    resources=68,
    timestamps=248_189,
    event_attribute_columns=1,
    case_attribute_columns=2,
    attribute_values=13_721,
    resource_events=244_190,
    attribute_occurrences=262_200 + 2 * 13_087,
)
ALL_PER_EVENT = GraphOptions(activity="event", resource="event", timestamp="event", attributes="event")


def _lines(dot: str, needle: str) -> list[str]:
    return [line for line in dot.splitlines() if needle in line]


def _edge(dot: str, tail: str, head: str) -> str:
    (line,) = [
        line for line in dot.splitlines()
        if line.startswith(f"  {tail} -> {head} [") or line == f"  {tail} -> {head};"
    ]
    return line


def _said(dot: str, tail: str, head: str) -> str:
    """The text of an edge's label, its lines joined by spaces."""
    return " ".join(re.findall(r">([^<>]+)</(?:FONT|TD)>", _edge(dot, tail, head)))


def _box(dot: str, node: str) -> str:
    (line,) = _lines(dot, f"  {node} [")
    return line


def test_the_full_preset_switches_nothing_off():
    dot = schema_dot(GraphOptions.preset("full"), COUNTS)
    drawn = [line for line in dot.splitlines() if "label=" in line]  # boxes and edges
    assert not [line for line in drawn if "(off)" in line or _OFF_COLOUR in line or "dashed" in line]
    # every level has its chain, the case its order, the event its back edge
    loops = [node for node in ("event", "activity", "resource", "timestamp", "value")
             if "elkg:directlyFollows up to 249,113" in _said(dot, node, node)]
    assert len(loops) == 5
    assert "elkg:hasCase 262,200" in _said(dot, "event", "case")
    assert "elkg:caseFollows 13,086" in _said(dot, "case", "case")


def test_the_minimal_preset_leaves_out_what_it_removes():
    """What is not in the graph is not drawn; absent_parts names it."""
    dot = schema_dot(GraphOptions.preset("minimal"), COUNTS)
    assert not _lines(dot, "  event -> case") and not _lines(dot, "  case -> case")
    assert "(off)" not in dot and _OFF_COLOUR not in "".join(line for line in dot.splitlines() if "label=" in line)
    # resource and timestamp as literals: dashed boxes in their colour, the
    # literal predicate on the dashed edge, no chain
    for node, predicate in (("resource", "elkg:resourceValue"), ("timestamp", "elkg:timestampValue")):
        box, edge = _box(dot, node), _edge(dot, "event", node)
        assert _KIND_COLOURS[node] in box and "dashed" in box and "literal on the event" in box
        assert predicate in edge and "dashed" in edge and _KIND_COLOURS[node] in edge
        assert not _lines(dot, f"  {node} -> {node}")
    # attributes keep their nodes and only lose the chain
    assert "dashed" not in _box(dot, "value") and not _lines(dot, "  value -> value")
    # the core stays
    assert _lines(dot, "  event -> event") and _lines(dot, "  activity -> activity")
    assert absent_parts(GraphOptions.preset("minimal"), COUNTS) == [
        "resource directly-follows (not for a literal)", "timestamp directly-follows (not for a literal)",
        "attribute directly-follows", "event → case (elkg:hasCase)", "case order (elkg:caseFollows)",
    ]
    # the reason is named only where the form leaves no chain, not where it is switched off
    assert absent_parts(GraphOptions(activity="event"), COUNTS) == ["activity directly-follows"]
    assert absent_parts(GraphOptions(attributes="event"), COUNTS) == ["attribute directly-follows (only with Per value)"]
    assert absent_parts(GraphOptions(activity="event_chain", timestamp="event_chain"), COUNTS) == []


def test_the_node_level_keeps_the_box_and_drops_the_chain():
    dot = schema_dot(GraphOptions(timestamp="node"), COUNTS)
    assert _KIND_COLOURS["timestamp"] in _box(dot, "timestamp") and "dashed" not in _box(dot, "timestamp")
    assert "elkg:hasTimestamp" in _edge(dot, "event", "timestamp")
    assert not _lines(dot, "  timestamp -> timestamp")
    assert absent_parts(GraphOptions(timestamp="node"), COUNTS) == ["timestamp directly-follows"]


def test_the_literal_level_for_attributes_names_the_column_predicate():
    dot = schema_dot(GraphOptions(attributes="literal"), COUNTS)
    assert "attr:&lt;column&gt;" in _edge(dot, "event", "value")
    assert "attr:&lt;column&gt;" in _edge(dot, "case", "value")
    assert not _lines(dot, "  attribute [") and not _lines(dot, "  value -> attribute")
    assert "attribute nodes (the column is the predicate attr:<column>)" in absent_parts(
        GraphOptions(attributes="literal"), COUNTS
    )


def test_counts_annotate_the_boxes_and_the_chains():
    dot = schema_dot(GraphOptions(), COUNTS)
    assert "13,087" in _box(dot, "case")
    assert "262,200" in _box(dot, "event")
    assert "248,189" in _box(dot, "timestamp")
    assert "13,721 values · 3 columns" in _box(dot, "value")
    assert "elkg:directlyFollows up to 249,113" in _said(dot, "event", "event")  # events − cases
    assert "elkg:caseFollows 13,086" in _said(dot, "case", "case")  # cases − 1
    # case attributes give the case its own edge
    assert "elkg:hasAttributeValue" in _edge(dot, "case", "value")


def test_without_counts_there_are_no_numbers_but_every_edge():
    dot = schema_dot(GraphOptions())
    with_counts = schema_dot(GraphOptions(), COUNTS)
    for number in ("13,087", "262,200", "Activity\\n24", "Resource\\n68", "248,189", "13,721", "up to", "13,086"):
        assert number in with_counts and number not in dot, number
    assert _edge(dot, "case", "value")
    assert _edge(dot, "event", "value")


def test_a_log_without_a_resource_column_has_no_resource_box():
    counts = SchemaCounts(**{**COUNTS.__dict__, "resources": None})
    dot = schema_dot(GraphOptions(), counts)
    assert not _lines(dot, "  resource [") and not _lines(dot, "  event -> resource")
    assert not _lines(dot, "  resource -> resource")
    # the column skips the missing box: activity straight above timestamp
    assert _lines(dot, "  activity -> timestamp [style=invis]")
    assert "  { rank=same; activity; timestamp; value; attribute; }" in dot
    assert "resource (no column in the log)" in absent_parts(GraphOptions(), counts)


def test_without_attribute_columns_there_are_no_attribute_boxes():
    counts = SchemaCounts(
        **{**COUNTS.__dict__, "event_attribute_columns": 0, "case_attribute_columns": 0, "attribute_values": 0}
    )
    dot = schema_dot(GraphOptions(), counts)
    assert not _lines(dot, "  value [") and not _lines(dot, "  attribute [")
    assert not _lines(dot, "  case -> value") and not _lines(dot, "  event -> value")
    assert "attributes (no column chosen)" in absent_parts(GraphOptions(), counts)


@pytest.mark.parametrize("variant", GRAPH_VARIANTS)
def test_the_drawing_is_deterministic_and_well_quoted(variant):
    options = GraphOptions.preset(variant)
    dot = schema_dot(options, COUNTS)
    assert dot == schema_dot(options, COUNTS)
    assert dot.startswith("digraph schema {") and dot.endswith("}\n")
    for line in dot.splitlines():
        assert len(re.findall(r'(?<!\\)"', line)) % 2 == 0, line
        assert line.count("<TABLE") == line.count("</TABLE>"), line


def test_every_edge_carries_its_label_on_the_line():
    dot = schema_dot(GraphOptions.preset("full"), COUNTS)
    edges = [line for line in dot.splitlines() if " -> " in line and "style=invis" not in line]
    assert edges and all("label=<" in line for line in edges)
    assert "elkg:hasActivity" in _edge(dot, "event", "activity")
    assert "elkg:attributeType" in _edge(dot, "value", "attribute")
    # the value column top to bottom in this order, the attribute under its values
    assert "  { rank=same; activity; resource; timestamp; value; attribute; }" in dot
    for upper, lower in (("activity", "resource"), ("resource", "timestamp"), ("timestamp", "value")):
        assert _lines(dot, f"  {upper} -> {lower} [style=invis]")


def test_a_label_reserves_the_width_the_browser_needs():
    """Graphviz reckons narrower than the browser sets the text; without the
    reserved width labels ran into lines and were cut off at the edge."""
    dot = schema_dot(GraphOptions.preset("full"), COUNTS)
    (width,) = re.findall(r'WIDTH="(\d+)"', _edge(dot, "activity", "activity"))
    assert int(width) >= len("elkg:directlyFollows") * 9 * 0.55


def test_labels_stay_narrow_so_the_schema_is_not_shrunk_much():
    """Predicate and count stand on lines of their own and a chain's meaning
    is wrapped: the widest line sets how far the GUI shrinks the drawing."""
    dot = schema_dot(GraphOptions.preset("full"), COUNTS)
    lines = re.findall(r">([^<>]+)</(?:FONT|TD)>", dot)
    assert max(len(line) for line in lines) <= 24
    assert "elkg:directlyFollows" in lines and "up to 249,113" in lines


def test_a_chain_that_is_on_carries_the_class_the_gui_animates():
    dot = schema_dot(GraphOptions.preset("minimal"), COUNTS)
    assert 'class="chain"' in _edge(dot, "event", "event")  # on in minimal
    assert not _lines(dot, "  timestamp -> timestamp")  # off: not drawn
    assert 'class="chain"' not in _edge(dot, "case", "event")  # not a chain


def test_every_kind_of_value_has_its_own_colour_on_box_line_and_label():
    dot = schema_dot(GraphOptions(), COUNTS)
    for node in ("activity", "resource", "timestamp", "value"):
        colour = _KIND_COLOURS[node]
        assert f'color="{colour}"' in _box(dot, node)
        edge = _edge(dot, "event", node)
        assert f'color="{colour}"' in edge and f'fontcolor="{colour}"' in edge
        assert f'color="{colour}"' in _edge(dot, node, node)
    assert len(set(_KIND_COLOURS.values()) | {_CONTROL_FLOW_COLOUR, _ACROSS_COLOUR}) == 6
    for node in ("case", "event"):  # tinted in their own colour
        box = _box(dot, node)
        assert "filled" in box and f'fillcolor="{_CONTROL_FLOW_COLOUR}' in box


def _luminance(colour: str) -> float:
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(a: str, b: str) -> float:
    light, dark = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


# White, the page, the chart background, and the light text on a chosen segment.
@pytest.mark.parametrize("background", ["#ffffff", "#fbfaf7", "#f2f0ea", "#f8f6f1"])
def test_every_colour_is_readable(background):
    # These colours are text too (labels, switch names), so they need the
    # 4.5:1 of normal text; the greys only draw lines and stay at 3:1.
    for colour in [*_KIND_COLOURS.values(), _CONTROL_FLOW_COLOUR, _ACROSS_COLOUR]:
        assert _contrast(colour, background) >= 4.5, colour
    for colour in [_OFF_COLOUR, _EDGE_COLOUR]:
        assert _contrast(colour, background) >= 3, colour


@pytest.mark.parametrize("node", ["activity", "resource", "timestamp", "value"])
def test_a_node_per_event_is_filled_and_counts_its_events(node):
    dot = schema_dot(ALL_PER_EVENT, COUNTS)
    box = _box(dot, node)
    assert "one per event" in box and "filled" in box and f'fillcolor="{_KIND_COLOURS[node]}' in box
    expected = {"activity": "262,200", "resource": "244,190", "timestamp": "262,200", "value": "288,374"}
    assert expected[node] in box
    # a node per event has no chain
    assert not _lines(dot, f"  {node} -> {node}")


def test_a_shared_node_stays_outlined():
    dot = schema_dot(GraphOptions.preset("full"), COUNTS)
    for node in ("activity", "resource", "timestamp", "value"):
        box = _box(dot, node)
        assert "filled" not in box and "one per event" not in box


def test_every_chain_says_in_words_what_it_links():
    dot = schema_dot(GraphOptions.preset("full"), COUNTS)
    assert "↻ case → case that starts next" in _said(dot, "case", "case")
    assert "↻ event → next event in the case" in _said(dot, "event", "event")
    assert "process map" in _said(dot, "activity", "activity")
    assert "handover" in _said(dot, "resource", "resource")


def test_nodes_per_event_with_directly_follows_are_filled_and_looped():
    """The box is filled like the node per event, and its loop links one
    event's value to the next event's: no process map, no handover."""
    options = GraphOptions(activity="event_chain", resource="event_chain", timestamp="event")
    dot = schema_dot(options, COUNTS)
    for node in ("activity", "resource"):
        assert "filled" in _box(dot, node) and "one per event" in _box(dot, node)
        assert 'class="chain"' in _edge(dot, node, node)
    assert "↻ activity of the next event" in _said(dot, "activity", "activity")
    assert "↻ resource of the next event" in _said(dot, "resource", "resource")
    assert "process map" not in dot and "handover" not in dot
    assert not _lines(dot, "  timestamp -> timestamp")
    assert absent_parts(options, COUNTS) == ["timestamp directly-follows"]
    # switching the loop on or off is a change of the loop, not of the box
    assert changed_parts(GraphOptions(activity="event"), GraphOptions(activity="event_chain")) == {"activity_chain"}
    assert changed_parts(GraphOptions(), GraphOptions(activity="event_chain")) == {"activity"}


def test_a_log_of_single_event_cases_has_no_chain_edges():
    counts = SchemaCounts(cases=10, events=10, activities=2, resources=None, timestamps=10,
                          event_attribute_columns=0, case_attribute_columns=0, attribute_values=0)
    dot = schema_dot(GraphOptions.preset("full"), counts)
    assert "none, one event per case" in _said(dot, "event", "event")
    assert "≤ 0" not in dot and "up to 0" not in dot


def test_chains_across_cases_are_drawn_in_their_own_colour():
    dot = schema_dot(GraphOptions(chains_across_cases=True), COUNTS)
    assert _ACROSS_COLOUR in _edge(dot, "event", "event")
    assert "↻ event → next event, also across cases" in _said(dot, "event", "event")
    assert "up to 262,199" in _edge(dot, "event", "event")  # events − 1
    assert _ACROSS_COLOUR not in _edge(dot, "case", "case")


# -- what the last change changed --------------------------------------------
@pytest.mark.parametrize(
    "after, parts",
    [
        (GraphOptions(timestamp="event"), {"timestamp"}),
        (GraphOptions(timestamp="literal"), {"timestamp"}),
        (GraphOptions(timestamp="node"), {"timestamp_chain"}),
        (GraphOptions(attributes="event"), {"value"}),
        (GraphOptions(event_chain=False), {"event_chain"}),
        (GraphOptions(case_back_edge=False), {"back_edge"}),
        (GraphOptions(case_order=False), {"case_order"}),
        (GraphOptions(chains_across_cases=True), {"across"}),
        (GraphOptions(), set()),
    ],
)
def test_changed_parts_names_exactly_what_a_switch_changes(after, parts):
    assert changed_parts(GraphOptions(), after) == parts


def test_a_preset_change_names_every_part_it_changes():
    assert changed_parts(GraphOptions.preset("full"), GraphOptions.preset("minimal")) == {
        "resource", "timestamp", "value_chain", "back_edge", "case_order",
    }


def _bold(line: str) -> bool:
    """Marked as changed: the GUI fades it in."""
    return re.search(r'class="[^"]*\bchanged\b', line) is not None


def test_the_last_change_is_marked_and_nothing_else():
    after = GraphOptions(timestamp="event")
    dot = schema_dot(after, COUNTS, changed_parts(GraphOptions(), after))
    assert _bold(_box(dot, "timestamp")) and _bold(_edge(dot, "event", "timestamp"))
    assert not _lines(dot, "  timestamp -> timestamp")  # per event: no chain to draw
    others = [line for line in dot.splitlines() if "timestamp" not in line.split("[")[0]]
    assert not [line for line in others if "changed" in line]
    # without a change nothing is bold
    assert "changed" not in schema_dot(after, COUNTS)
    # the change says which one it is: the browser restarts the fade only
    # when the class changes, also for the same part again
    assert "flash-0" in _box(dot, "timestamp")
    assert "flash-1" in _box(schema_dot(after, COUNTS, changed_parts(GraphOptions(), after), flash=3), "timestamp")
    # marking a part changes nothing in the drawing: no box moves
    unmark = lambda text: re.sub(r', class="[^"]*"', "", text)
    assert unmark(dot) == unmark(schema_dot(after, COUNTS))


def test_switching_chains_across_cases_highlights_every_chain_that_is_on():
    after = GraphOptions(timestamp="literal", chains_across_cases=True)
    dot = schema_dot(after, COUNTS, changed_parts(GraphOptions(timestamp="literal"), after))
    for node in ("event", "activity", "resource", "value"):
        assert _bold(_edge(dot, node, node))
    assert not _lines(dot, "  timestamp -> timestamp")  # off: not drawn
    assert not _bold(_edge(dot, "case", "case"))  # caseFollows is no chain across cases
