"""A structural report of a finished graph, as Markdown, and the drawings.

This is the part of the export module that describes a mapped graph, after
the mapping step and beside the written file. Counts triples per class and
per predicate, nodes, literals, and the length of the directly-follows chain
at each node level: the table every demonstration run needs anyway. Derived
from the graph itself, so the numbers in a write-up cannot drift from the
file; a streamed N-Triples file gets the same report without loading it.
Also renders one example case for the GUI, as Turtle and as a drawing, and
the structure a set of building blocks produces before anything is mapped.
"""

from __future__ import annotations

import gzip
import html
import re
import textwrap
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence, Union
from urllib.parse import unquote

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, RDFS

from elkg.mapping.options import GraphOptions, chained, per_event
from elkg.mapping.vocabulary import ELKG
from elkg.preprocessing.quality import compare_markdown, tie_note
from elkg.text import count

if TYPE_CHECKING:
    from elkg.mapping.estimate import LogFigures
    from elkg.preprocessing import PreprocessingResult


@dataclass(frozen=True)
class GraphCheck:
    """One figure of the finished graph beside what the log says it must be."""

    #: What is counted, e.g. "Trace (elkg:directlyFollows)".
    name: str
    #: Counted in the graph.
    found: int
    #: Counted in the log.
    expected: int
    #: How the expected figure follows from the log, e.g.
    #: "262,200 events − 13,087 cases".
    reason: str
    #: Whether what was counted is also the same, not only as many: the
    #: process map's pairs against those of pm4py.
    same: bool = True

    @property
    def ok(self) -> bool:
        """Whether the graph and the log agree: same count, same content."""
        return self.found == self.expected and self.same


#: Above the table of the check, in the GUI and in the report.
CHECKS_NOTE = (
    "Each figure is counted twice: in the graph RMLMapper wrote, and in the "
    "preprocessed log that went into it (the same table, after "
    "preprocessing). pandas counts the log, and pm4py, an established process mining "
    "library, computes the process map on its own. They must agree. A ✗ would "
    "point to a fault in the tool, not in the data."
)


def checks_markdown(checks: Sequence[GraphCheck]) -> str:
    """The check of the graph against the log as a Markdown section."""
    passed = sum(check.ok for check in checks)
    lines = [
        "## Check against the log",
        "",
        CHECKS_NOTE,
        "",
        f"{passed} of {len(checks)} figures agree.",
        "",
        "| Figure | In the graph | From the log | Because |",
        "| --- | ---: | ---: | --- |",
    ]
    lines += [
        f"| {'✓' if check.ok else '✗'} {check.name} | {count(check.found)} | "
        f"{count(check.expected)} | {check.reason} |"
        for check in checks
    ]
    return "\n".join(lines) + "\n"


def graph_checks(
    graph: Graph, options: GraphOptions, figures: "LogFigures", attribute_columns: Sequence[str] = ()
) -> list[GraphCheck]:
    """Check a finished graph against the log: one :class:`GraphCheck` per figure.

    These are the figures of the graph that follow from the log alone, each
    counted twice: in the graph RMLMapper wrote, and in the log by pandas
    (``figures``, :class:`elkg.mapping.estimate.LogFigures` of the
    preprocessed log). Every event is one ``elkg:Event``, the event chain has
    one edge per event but the first of its case, a node per value exists once
    per different value, and so on, for the parts ``options`` puts into the
    graph. ``attribute_columns`` are the attribute columns that were mapped.
    The process map, the chain between activities, is checked against
    pm4py instead (:func:`_process_map_check`).
    """
    from elkg.mapping.table import safe_name
    from elkg.preprocessing.schema import ACTIVITY_COLUMN, RESOURCE_COLUMN, TIMESTAMP_COLUMN

    def edges(predicate) -> int:
        """Number of triples with ``predicate``."""
        return sum(1 for _ in graph.triples((None, predicate, None)))

    def nodes(cls) -> int:
        """Number of subjects of type ``cls``."""
        return sum(1 for _ in graph.subjects(RDF.type, cls))

    events, cases = figures.rows, figures.cases
    checks = [
        GraphCheck("Events (elkg:Event)", nodes(ELKG.Event), events, f"{count(events)} events in the log"),
        GraphCheck("Cases (elkg:Case)", nodes(ELKG.Case), cases, f"{count(cases)} cases in the log"),
        GraphCheck("Case → event (elkg:contains)", edges(ELKG.contains), events, "one per event"),
    ]
    if options.case_back_edge:
        checks.append(GraphCheck("Link back to case (elkg:hasCase)", edges(ELKG.hasCase), events, "one per event"))
    if options.event_chain:
        event_nodes = set(graph.subjects(RDF.type, ELKG.Event))
        chain = sum(1 for s in graph.subjects(ELKG.directlyFollows, None) if s in event_nodes)
        if options.chains_across_cases:
            checks.append(GraphCheck("Trace (elkg:directlyFollows)", chain, max(events - 1, 0),
                                     f"{count(events)} events − 1"))
        else:
            checks.append(GraphCheck("Trace (elkg:directlyFollows)", chain, max(events - cases, 0),
                                     f"{count(events)} events − {count(cases)} cases"))
    if options.case_order:
        checks.append(GraphCheck("Case order (elkg:caseFollows)", edges(ELKG.caseFollows), max(cases - 1, 0),
                                 f"{count(cases)} cases − 1"))

    def values(name: str, cls, level: str, column: str, nouns: str, own: str) -> None:
        """The value nodes of one kind: one per different value, or ``own``.

        Nodes per event with a chain: one edge per such node but the first of
        its case (or the very first, across cases), as in the trace.
        """
        present, different, cases_with = figures.column(safe_name(column))
        if per_event(level):
            checks.append(GraphCheck(f"{name} nodes ({_short(cls)})", nodes(cls), present, own))
            if chained(level):
                own_nodes = set(graph.subjects(RDF.type, cls))
                links = sum(1 for s, _, _ in graph.triples((None, ELKG.directlyFollows, None)) if s in own_nodes)
                if options.chains_across_cases:
                    expected, reason = max(present - 1, 0), f"{count(present)} nodes − 1"
                else:
                    expected = max(present - cases_with, 0)
                    reason = f"{count(present)} nodes − {count(cases_with)} cases"
                checks.append(GraphCheck(f"{name} directly-follows (elkg:directlyFollows)", links,
                                         expected, reason))
        elif level != "literal":
            checks.append(GraphCheck(f"{name} nodes ({_short(cls)})", nodes(cls), different,
                                     f"{count(different)} different {nouns}"))

    present = figures.column(safe_name(ACTIVITY_COLUMN))[0]
    if options.activity == "literal":
        checks.append(GraphCheck("Activity literals (elkg:activityValue)", edges(ELKG.activityValue), present,
                                 "one per event"))
    else:
        values("Activity", ELKG.Activity, options.activity, ACTIVITY_COLUMN, "activities", "one per event")
        if options.activity == "chain" and not options.chains_across_cases:
            checks.append(_process_map_check(graph, figures.df))
        checks.append(GraphCheck("Event → activity (elkg:hasActivity)", edges(ELKG.hasActivity), present,
                                 "one per event"))
    if RESOURCE_COLUMN in figures.df.columns:
        present = figures.column(safe_name(RESOURCE_COLUMN))[0]
        if options.resource == "literal":
            checks.append(GraphCheck("Resource literals (elkg:resourceValue)", edges(ELKG.resourceValue), present,
                                     "one per event with a resource"))
        else:
            values("Resource", ELKG.Resource, options.resource, RESOURCE_COLUMN, "resources",
                   "one per event with a resource")
            checks.append(GraphCheck("Event → resource (elkg:hasResource)", edges(ELKG.hasResource), present,
                                     "one per event with a resource"))
    if options.timestamp == "literal":
        present = figures.column(safe_name(TIMESTAMP_COLUMN))[0]
        checks.append(GraphCheck("Timestamp literals (elkg:timestampValue)", edges(ELKG.timestampValue), present,
                                 "one per event"))
    else:
        values("Timestamp", ELKG.Timestamp, options.timestamp, TIMESTAMP_COLUMN, "timestamps", "one per event")
    columns = list(attribute_columns)
    if columns and options.attributes != "literal":
        per_column = [figures.column(safe_name(c)) for c in columns]
        if options.attributes == "event":
            # an event column has a node per event with a value, a case column one per case
            expected = sum(
                (fig[2] if str(c).startswith("case:") else fig[0]) for c, fig in zip(columns, per_column)
            )
            reason = "one per event (case) with a value, summed over the columns"
        else:
            expected = sum(fig[1] for fig in per_column)
            reason = "different values, summed over the columns"
        checks.append(GraphCheck("Attribute value nodes (elkg:AttributeValue)", nodes(ELKG.AttributeValue),
                                 expected, reason))
        checks.append(GraphCheck("Attribute nodes (elkg:Attribute)", nodes(ELKG.Attribute), len(columns),
                                 "one per column"))
    return checks


def _process_map_check(graph: Graph, log) -> GraphCheck:
    """The process map in the graph against pm4py's directly-follows graph.

    pm4py is an established process mining library and computes the
    directly-follows pairs on its own, from the same preprocessed log. The
    graph's pairs are read from its ``elkg:directlyFollows`` edges between
    activities, by their labels. Not only the number has to agree but every
    pair. Both order events with the same timestamp as the file does
    (measured on BPI 2012, 25,369 such events: the same 125 pairs). Chains
    across cases add pairs pm4py does not know, so the check is left out then.
    """
    import pm4py

    from elkg.preprocessing.schema import ACTIVITY_COLUMN, CASE_COLUMN, TIMESTAMP_COLUMN

    activities = set(graph.subjects(RDF.type, ELKG.Activity))
    label = {node: str(graph.value(node, RDFS.label)) for node in activities}
    in_graph = {
        (label[s], label[o])
        for s, _, o in graph.triples((None, ELKG.directlyFollows, None))
        if s in activities and o in activities
    }
    # A copy: pm4py adds a column 'start_timestamp' to the frame it is given,
    # and this one is the log the export step writes as CSV afterwards.
    roles = [CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN]
    dfg, _, _ = pm4py.discover_dfg(
        log[roles].copy(), activity_key=ACTIVITY_COLUMN, case_id_key=CASE_COLUMN, timestamp_key=TIMESTAMP_COLUMN
    )
    by_pm4py = {(str(a), str(b)) for a, b in dfg}
    differing = len(in_graph ^ by_pm4py)
    reason = f"pairs in pm4py's directly-follows graph of the log ({count(sum(dfg.values()))} transitions)"
    if differing:
        reason += f", {count(differing)} pairs differ"
    else:
        reason += ", the same pairs"
    return GraphCheck("Process map, checked with pm4py", len(in_graph), len(by_pm4py), reason,
                      same=not differing)


def graph_report(
    graph: Graph,
    *,
    title: Optional[str] = None,
    preprocessing: Optional["PreprocessingResult"] = None,
) -> str:
    """Render a Markdown report describing ``graph``'s structure.

    One pass over the graph; on a three-million-triple export that is seconds,
    not minutes, and it needs no extra memory beyond the counters. With
    ``preprocessing``, the report opens with what the preprocessing did
    (:func:`preprocessing_report`) and the graph figures follow under their
    own heading; without it, the output is the graph report alone.
    """
    classes: Counter = Counter()
    predicates: Counter = Counter()
    subjects: set = set()
    objects: set = set()
    literals = 0

    for subject, predicate, obj in graph:
        subjects.add(subject)
        if predicate == RDF.type:
            classes[obj] += 1
        else:
            predicates[predicate] += 1
        if isinstance(obj, URIRef):
            objects.add(obj)
        elif isinstance(obj, Literal):
            literals += 1

    nodes = subjects | objects
    return _render_report(
        n_triples=len(graph),
        n_nodes=len(nodes),
        n_subjects=len(subjects),
        literals=literals,
        classes=classes,
        predicates=predicates,
        follows=_directly_follows_by_level(graph),
        title=title,
        preprocessing=preprocessing,
    )


def file_report(
    path: Union[str, Path],
    *,
    title: Optional[str] = None,
    preprocessing: Optional["PreprocessingResult"] = None,
) -> str:
    """:func:`graph_report` for a sorted N-Triples file, without loading the graph.

    For the file of :func:`elkg.export.export_streamed`: sorted, so every
    triple of a subject is on adjacent lines, and written by rdflib's
    N-Triples serialiser, so subject and predicate are IRIs without spaces.
    A file ending in ``.gz`` is read decompressed.
    One pass; memory goes to the sets of distinct subjects and objects only.
    The figures are those of :func:`graph_report` on the same graph; rows
    with equal counts may come in another order.
    """
    rdf_type = f"<{RDF.type}>".encode()
    follows_predicate = f"<{ELKG.directlyFollows}>".encode()
    attribute_type = f"<{ELKG.attributeType}>".encode()
    classes: Counter = Counter()
    predicates: Counter = Counter()
    follows: Counter = Counter()
    subjects: set = set()
    objects: set = set()
    literals = n_triples = 0
    names: dict[bytes, str] = {}
    group: list = [None, [], None, 0]  # subject, its types, its attributeType, its chain edges

    def close_group() -> None:
        """Add the chain edges of the subject group just read to ``follows``,
        under the short name of its class (an attribute value under its column)."""
        _, types, attribute, chain = group
        if not chain:
            return
        if not types:
            follows["untyped"] += chain
            return
        level = _short(_iri(types[0]))
        if _iri(types[0]) == str(ELKG.AttributeValue) and attribute is not None:
            name = names.get(attribute)
            if name is None:
                name = names[attribute] = unquote(_iri(attribute).rsplit("/", 1)[-1])
            level = f"{level} ({name})"
        follows[level] += chain

    opener = gzip.open if Path(path).name.lower().endswith(".gz") else open
    with opener(path, "rb") as handle:
        for line in handle:
            subject, predicate, rest = line.split(b" ", 2)
            obj = rest[: -len(b" .\n")]
            n_triples += 1
            if subject != group[0]:
                close_group()
                group[:] = [subject, [], None, 0]
                subjects.add(subject)
            if predicate == rdf_type:
                classes[_iri(obj)] += 1
                group[1].append(obj)
            else:
                predicates[_iri(predicate)] += 1
                if predicate == attribute_type:
                    group[2] = obj
                elif predicate == follows_predicate:
                    group[3] += 1
            if obj.startswith(b"<"):
                objects.add(obj)
            elif obj.startswith(b'"'):
                literals += 1
    close_group()
    return _render_report(
        n_triples=n_triples,
        n_nodes=len(subjects | objects),
        n_subjects=len(subjects),
        literals=literals,
        classes=classes,
        predicates=predicates,
        follows=dict(follows),
        title=title,
        preprocessing=preprocessing,
    )


def _iri(term: bytes) -> str:
    """``<http://…>`` as written in N-Triples, to the IRI ``http://…``."""
    return term[1:-1].decode()


def _render_report(
    *,
    n_triples: int,
    n_nodes: int,
    n_subjects: int,
    literals: int,
    classes: Counter,
    predicates: Counter,
    follows: dict,
    title: Optional[str],
    preprocessing: Optional["PreprocessingResult"],
) -> str:
    """The Markdown of :func:`graph_report` and :func:`file_report`.

    With a preprocessing part the figures of the graph stand under their own
    heading "Graph", and its tables one level below it. Rows with the same
    count are ordered by name, so that the same graph always gives the same
    report, whatever order its triples were added in.
    """
    lines = [f"# {title}" if title else "# Graph report", ""]
    level = "##"
    if preprocessing is not None:
        lines += [preprocessing_report(preprocessing), "## Graph", ""]
        level = "###"
    lines += [
        "| Figure | Value |",
        "| --- | --- |",
        f"| Triples | {count(n_triples)} |",
        f"| IRI nodes | {count(n_nodes)} |",
        f"| Subjects | {count(n_subjects)} |",
        f"| Literals as objects | {count(literals)} |",
        f"| Classes | {count(len(classes))} |",
        f"| Predicates | {count(len(predicates))} |",
        "",
    ]

    if classes:
        lines += [
            f"{level} Instances per class",
            "",
            "| Class | Instances |",
            "| --- | ---: |",
        ]
        lines += [
            f"| {_short(term)} | {count(n)} |"
            for term, n in sorted(classes.items(), key=lambda kv: (-kv[1], _short(kv[0])))
        ]
        lines.append("")

    if predicates:
        lines += [
            f"{level} Triples per predicate",
            "",
            "| Predicate | Triples |",
            "| --- | ---: |",
        ]
        lines += [
            f"| {_short(term)} | {count(n)} |"
            for term, n in sorted(predicates.items(), key=lambda kv: (-kv[1], _short(kv[0])))
        ]
        lines.append("")

    if follows:
        lines += [
            f"{level} Directly-follows edges per node level",
            "",
            "Equal values share a node. A level with many repetitions therefore "
            "collapses into far fewer edges than there are events. On the activities, "
            "this is the process map.",
            "",
            "| Level | Edges |",
            "| --- | ---: |",
        ]
        lines += [
            f"| {name} | {count(n)} |"
            for name, n in sorted(follows.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        lines.append("")

    return "\n".join(lines)


def preprocessing_report(result: "PreprocessingResult") -> str:
    """What the preprocessing did to the log, as a Markdown section.

    The graph file holds the outcome, this holds the way there: every step
    with its count, every warning, the order of events that share a
    timestamp, and the figures before and after. Written beside the graph, so
    the preprocessing stays traceable once the GUI is closed. The steps and
    warnings appear verbatim, as the GUI and the CLI show them.
    """
    before, after = result.report_before, result.report_after
    lines = [
        "## Preprocessing",
        "",
        f"{count(before.n_events)} → {count(after.n_events)} events, "
        f"{count(before.n_cases)} → {count(after.n_cases)} cases.",
        "",
        "### What the preprocessing did",
        "",
        *[f"- {action}" for action in result.actions_log],
        "",
        "### Warnings",
        "",
        *([f"- {warning}" for warning in result.warnings] or ["None."]),
        "",
    ]
    note = tie_note(after)
    if note:
        lines += ["### Events with the same case and timestamp", "", note, ""]
    lines += [
        "### Figures before and after preprocessing",
        "",
        compare_markdown(before, after, result.names_in_file),
        "",
    ]
    return "\n".join(lines)


def sample_case_turtle(
    graph: Graph,
    *,
    case: Optional[URIRef] = None,
    max_events: int = 3,
    short_iris: Optional[str] = None,
) -> Optional[str]:
    """Serialise one example case and a few of its events as Turtle.

    Where the user sees the RDF: otherwise they pick columns, press a button
    and get a file. ``case`` picks the case (the preview's); by default the
    first in natural order, so the excerpt is the same on every run. ``None``
    for a graph without cases; indexed lookups only, so it stays fast on
    millions of triples. ``short_iris`` (the instance base) writes the
    excerpt as the export does with short IRIs: prefixes and ``@base``.
    """
    if case is None:
        case = min(graph.subjects(RDF.type, ELKG.Case), key=_natural_key, default=None)
    if case is None:
        return None

    excerpt = Graph()
    for prefix, namespace in graph.namespaces():
        excerpt.bind(prefix, namespace)

    def copy_subject(subject) -> None:
        """Copy every triple of ``subject`` into the excerpt."""
        for predicate, obj in graph.predicate_objects(subject):
            excerpt.add((subject, predicate, obj))

    copy_subject(case)
    # The case's attribute-value nodes carry the values; without them the
    # excerpt would show a bare IRI.
    for obj in graph.objects(case, ELKG.hasAttributeValue):
        if isinstance(obj, URIRef):
            copy_subject(obj)
    # In the order of the case (contains or, without it, hasCase).
    events = _ordered_events(graph, case)[:max_events]
    for event in events:
        copy_subject(event)
        # One hop further: the value nodes an event points at carry the labels.
        for _, obj in graph.predicate_objects(event):
            if isinstance(obj, URIRef) and obj != case:
                copy_subject(obj)
    if short_iris is not None:
        return excerpt.serialize(format="elkg-short-turtle", base=short_iris)
    return excerpt.serialize(format="turtle")


# ---------------------------------------------------------------------------
# Drawing of one case
# ---------------------------------------------------------------------------
#: The palette of the drawings. Case and event are blue; every kind of value
#: has a colour of its own, shared by its box, its edges and their labels, in
#: the blueprint, the explanatory pictures and the case preview, so a line
#: can be told by its colour. Violet is kept for chains across cases. These
#: colours are also text (labels in the drawings, the names of the switches,
#: light text on a chosen segment), so each has at least 4.5:1 against white,
#: the page, the chart background and the light segment text (tested). Each
#: keeps its hue; only its OKLCH lightness is set low enough for that.
#: Form is told by shape: filled once per event, outlined once per value,
#: dashed a literal.
_CONTROL_FLOW_COLOUR = "#2f729a"
_KIND_COLOURS = {
    "activity": "#167a5f",
    "resource": "#ae5028",
    "timestamp": "#8c6402",
    "value": "#b03d6b",
}
_EDGE_COLOUR = "#76808c"
#: Edges across a case boundary.
_ACROSS_COLOUR = "#88589c"
#: Point sizes in the graph schema: the boxes, an edge label (the meaning of
#: a chain), and below it, a size smaller, the predicate and the count on
#: lines of their own. The GUI shrinks the drawing to its column, so a larger
#: size alone gains little (the drawing widens and shrinks with it); the
#: column decides (``mapping.py``). With 13, 12 and 11 in a column of 2/3 the
#: text renders at 10.3 to 12.1 px on BPI 2012 Full.
_BOX_SIZE = 13
_LABEL_SIZE = 12
_DETAIL_SIZE = 11
#: Characters per line of a chain's meaning. Measured on BPI 2012 (Full): the
#: drawing goes from 664 to 613 pt, in a column of about 590 px that is
#: 9.6 px instead of 8.9 px for the meaning; shorter lines win nothing more.
_MEANING_WIDTH = 22
#: The DOT class of what the last change of the settings changed; the GUI
#: fades it in (CSS in ``chrome.py``), with ``flash-0`` or ``flash-1``
#: (which change it is). It changes nothing in the drawing itself.
_CHANGED_CLASS = "changed"
_FONT = "Helvetica,Arial,sans-serif"
#: Alpha of a box tinted with its own colour (hex, about 10 %).
_TINT = "1a"
#: The frame around a case in the preview: the edge grey, half transparent.
_FRAME_COLOUR = _EDGE_COLOUR + "80"

#: Characters per line of a box's value, which gets at most two lines; the
#: tooltip carries the full term. Narrow boxes keep the drawing narrow.
_LINE_CHARS = 24

#: Literals shown inside their node's box instead of as boxes of their own.
_FOLDED = (RDFS.label, ELKG.value)

#: The row of an event's value, by predicate. Node form and literal form of
#: the same value share a row, so two structures compare row by row.
_ROW_ORDER = {
    ELKG.hasActivity: 0,
    ELKG.activityValue: 0,
    ELKG.hasResource: 1,
    ELKG.resourceValue: 1,
    ELKG.hasTimestamp: 2,
    ELKG.timestampValue: 2,
}
_ATTRIBUTE_ROW = 3
_OTHER_ROW = 4

#: Ranks of the drawing from the top; the value rows follow from 2 on.
_CASE_ATTRIBUTE_TYPES_RANK = -2
_CASE_ATTRIBUTES_RANK = -1
_CASE_RANK = 0
_EVENTS_RANK = 1


def case_graph_dot(
    graph: Graph, case: URIRef, *, max_events: int = 8, more_cases: Sequence[URIRef] = ()
) -> str:
    """Draw one case, or a few cases side by side, and what hangs off them
    as a Graphviz graph (DOT).

    Top to bottom: each case's attribute values (nodes with the
    ``elkg:Attribute`` node naming the column above them, or literals), the
    cases with the case that follows the last one; their events in order; then
    one row per kind of value the events point at (activity, resource,
    timestamp, each attribute), and below an attribute's values the
    ``elkg:Attribute`` node naming the column. A value keeps its row whether
    the chosen building blocks make it a node or a literal, so two graphs
    compare row by row. With ``more_cases`` (the cases that start right after
    ``case``) one node per value is shared by the events of all of them, one
    node per event is not, which is what the comparison is for. Boxes show the
    class and the ``rdfs:label`` or ``elkg:value``. A dashed frame, numbered in
    the order the cases start, holds a case's events and what exists once for
    one of them; the case box stands right above it, shared boxes outside.
    Where the trace runs on into the case after the last shown one, that
    case's first event gets a frame of its own (``next case …, first event``).

    Rather than on every edge, a predicate is written once, at the left of the
    row its edges lead to, together with whether the row has a directly-follows
    chain (its arrows within the row). Only the edges to a case's literal
    attributes and between the cases keep a label of their own. Edge
    labels in the layout also made every row they crossed wider. Across cases
    only the trace is drawn, violet: the chains of the values stop at the case
    boundary in the drawing, though the graph has them too.

    Meant for a graph holding the shown cases, such as the preview: on a full
    graph a shared node also shows the directly-follows edges other cases put
    between the drawn nodes.
    """
    cases = [case, *[other for other in more_cases if other != case]]
    drawing = _Drawing(graph, case)
    case_ids = {}
    for number, shown in enumerate(cases, 1):
        case_ids[shown] = drawing.node(shown)
        drawing.rank(_CASE_RANK, case_ids[shown])
        drawing.frame(shown, title=f"{number} · case {_case_name(graph, shown)}")
        _draw_case_attributes(drawing, shown, case_ids[shown])
    for shown in cases:
        for follower in drawing.pairs(shown, ELKG.caseFollows):
            follower_id = drawing.node(follower)
            drawing.rank(_CASE_RANK, follower_id)
            if follower not in cases:
                drawing.frame(follower, title=_next_case_title(graph, follower))
            drawing.edge(case_ids[shown], follower_id, label=ELKG.caseFollows)
    for before, after in zip(cases, cases[1:]):  # the cases left to right, with or without caseFollows
        drawing.order(case_ids[before], case_ids[after])

    #: The events drawn, each with the shown case it belongs to, in order.
    event_case: dict[URIRef, URIRef] = {}
    for shown in cases:
        for event in _ordered_events(graph, shown)[: max(0, max_events)]:
            event_case.setdefault(event, shown)
    event_ids = {event: drawing.node(event) for event in event_case}
    #: First events of the case after the last shown one that a chain runs into.
    boundary: list[URIRef] = []
    for event, shown in event_case.items():
        event_id = event_ids[event]
        drawing.rank(_EVENTS_RANK, event_id)
        drawing.group(event_id, event_id)
        drawing.frame(shown, event_id)
        if not drawing.nodes[case_ids[shown]].get("group"):  # the case right above its first event
            drawing.group(case_ids[shown], event_id)
        # elkg:contains and its inverse elkg:hasCase as one line, with an
        # arrowhead at each end that has a triple behind it.
        contains = (shown, ELKG.contains, event) in graph
        has_case = (event, ELKG.hasCase, shown) in graph
        if contains:
            drawing.name_row(_EVENTS_RANK, ELKG.contains)
        if has_case:
            drawing.name_row(_EVENTS_RANK, ELKG.hasCase)
        if contains or has_case:
            direction = "both" if contains and has_case else "forward" if contains else "back"
            drawing.edge(case_ids[shown], event_id, direction=direction)

    values: list[tuple[URIRef, URIRef, Union[URIRef, Literal], tuple]] = []
    for event, shown in event_case.items():
        for predicate, obj in drawing.pairs(event):
            if predicate in (RDF.type, ELKG.hasCase) or predicate in _FOLDED or obj in case_ids:
                continue
            if obj in event_ids:
                if predicate == ELKG.directlyFollows:
                    # within a case as usual, into the next shown case violet
                    drawing.edge(event_ids[event], event_ids[obj], across=event_case[obj] != shown)
                    drawing.chain_row(_EVENTS_RANK)
            elif isinstance(obj, URIRef) and (obj, RDF.type, ELKG.Event) in graph:
                in_shown = any(
                    (other, ELKG.contains, obj) in graph or (obj, ELKG.hasCase, other) in graph
                    for other in cases
                )
                if predicate == ELKG.directlyFollows and not in_shown:
                    # The chain goes on into the case after the last shown
                    # one: its first event, beside the others, violet.
                    other = drawing.node(obj)
                    drawing.rank(_EVENTS_RANK, other)
                    drawing.frame(_case_of(graph, obj), other)
                    drawing.edge(event_ids[event], other, across=True)
                    boundary.append(obj)
            else:
                values.append((event, predicate, obj, _value_row(graph, predicate, obj)))
    # Pairs of values that follow each other within a case; a chain edge
    # between values that is none of them comes from across a case boundary.
    # An event points at one value per attribute, so the values of each
    # column (its elkg:attributeType) make a sequence of their own.
    inside: set = set()
    for shown in cases:
        whole = _ordered_events(graph, shown)
        for predicate in {predicate for event in whole for predicate, _ in drawing.pairs(event)}:
            columns: dict[tuple, list] = {}
            for event in whole:
                for obj in drawing.pairs(event, predicate):
                    column = tuple(drawing.pairs(obj, ELKG.attributeType)) if isinstance(obj, URIRef) else ()
                    columns.setdefault(column, []).append(obj)
            for sequence in columns.values():
                inside |= set(zip(sequence, sequence[1:]))
    last_case = cases[-1]
    # That event stands in a frame of its own, under its case box where the
    # case order draws one, and right of the events shown: left to Graphviz,
    # it landed between the shown cases and looked like one of theirs.
    shown_ids = [event_ids[event] for event, shown in event_case.items() if shown == last_case]
    for first in boundary:
        first_id = drawing.node(first)
        follower = _case_of(graph, first)
        drawing.frame(follower, first_id, keep=True)
        if follower in drawing.ids:
            # the case box right above it, joined as for the shown cases
            # (a group on the event alone moved the shown events out of order)
            follower_id = drawing.ids[follower]
            drawing.group(first_id, first_id)
            drawing.group(follower_id, first_id)
            contains = (follower, ELKG.contains, first) in graph
            has_case = (first, ELKG.hasCase, follower) in graph
            if contains or has_case:
                direction = "both" if contains and has_case else "forward" if contains else "back"
                drawing.edge(follower_id, first_id, direction=direction)
        if shown_ids:
            drawing.order(shown_ids[-1], first_id)

    rows = _number_rows(graph, values)
    nodes: dict[URIRef, int] = {}
    owners: dict[str, set] = {}
    for event, predicate, obj, key in values:
        row = rows[key]
        kind_colour = _KIND_COLOURS[_PREDICATE_KINDS.get(predicate, "value")]
        target = drawing.literal(obj, kind_colour) if isinstance(obj, Literal) else drawing.node(obj)
        owner = event_case.get(event) or _case_of(graph, event)
        if isinstance(obj, URIRef):
            nodes.setdefault(obj, row)
            if drawing.own(target, obj, event):
                drawing.frame(owner, target)
        else:  # a literal exists once per occurrence
            drawing.frame(owner, target)
        owners.setdefault(target, set()).add(event_ids[event])
        drawing.rank(row, target)
        drawing.name_row(row, predicate)
        drawing.edge(event_ids[event], target, minlen=row - _EVENTS_RANK,
                     colour=drawing.nodes[target]["color"].strip('"'))
    # A value only one event points at goes straight below that event; shared
    # values are placed freely between the events that use them.
    for target, events_using in owners.items():
        if len(events_using) == 1:
            drawing.group(target, next(iter(events_using)))
    for node, row in nodes.items():
        for successor in drawing.pairs(node, ELKG.directlyFollows):
            # Across cases only the trace is drawn: seven violet lines per
            # boundary, one per kind of value, hid more than they showed.
            if successor in nodes and (node, successor) in inside:
                drawing.edge(drawing.node(node), drawing.node(successor),
                             colour=drawing.nodes[drawing.node(successor)]["color"].strip('"'))
                drawing.chain_row(row)
        for attribute in drawing.pairs(node, ELKG.attributeType):
            drawing.rank(row + 1, drawing.node(attribute))
            drawing.name_row(row + 1, ELKG.attributeType)
            drawing.edge(drawing.node(node), drawing.node(attribute), colour=_KIND_COLOURS["value"])
    return drawing.render()


# ---------------------------------------------------------------------------
# Drawing of the structure a set of options produces
# ---------------------------------------------------------------------------
#: Parts of the drawing that are switched off.
_OFF_COLOUR = "#76808c"


#: What each chain of the blueprint links, in words, by its box. ↻ marks a
#: chain: the arrow from a box back to itself.
_MEANINGS = {
    "case": "↻ case → case that starts next",
    "event": "↻ event → next event in the case",
    "activity": "↻ next activity (process map)",
    "resource": "↻ next resource (handover)",
    "timestamp": "↻ next timestamp in the case",
    "value": "↻ next value of the column",
}

#: The same for a chain between nodes per event: it links one event's value to
#: the next event's, so it is no process map and no handover.
_EVENT_MEANINGS = {
    "activity": "↻ activity of the next event",
    "resource": "↻ resource of the next event",
    "timestamp": "↻ time of the next event",
}

#: The kind of value each box of the blueprint belongs to.
_BOX_KINDS = {"activity": "activity", "resource": "resource", "timestamp": "timestamp",
              "value": "value", "attribute": "value"}


@dataclass(frozen=True)
class SchemaCounts:
    """What the log would put into each part of the structure.

    Node counts are distinct values, or occurrences where each event gets a
    node of its own; the chains get an upper bound, because equal values share
    a node and RDF drops duplicate edges.
    """

    cases: int
    events: int
    activities: int
    #: ``None`` when the log has no resource column.
    resources: Optional[int]
    timestamps: int
    event_attribute_columns: int
    case_attribute_columns: int
    #: Distinct values summed over the included attribute columns.
    attribute_values: int
    #: Events with a resource: the resource nodes when each event has its own.
    resource_events: Optional[int] = None
    #: Values on the events plus values on the cases, summed over the included
    #: attribute columns: the value nodes when each event (case) has its own.
    attribute_occurrences: int = 0
    #: Cases with at least one resource. With ``resource_events`` it gives the
    #: steps a resource chain can take, since the chain passes over events
    #: without a resource; ``None`` where it was not counted.
    resource_cases: Optional[int] = None

    @property
    def chain_bound(self) -> int:
        """Edges a per-case chain can have at most: one per event but the first of each case."""
        return max(0, self.events - self.cases)

    def bound_for(self, kind: str, across: bool = False) -> int:
        """The most edges the chain of ``kind`` can have.

        ``kind`` is ``resource`` or any other level. The resource chain only
        links events with a resource: one edge per such event but the first
        of its case, or but the very first across cases.
        """
        if kind == "resource" and self.resource_events is not None:
            if across:
                return max(0, self.resource_events - 1)
            if self.resource_cases is not None:
                return max(0, self.resource_events - self.resource_cases)
        return self.across_bound if across else self.chain_bound

    @property
    def across_bound(self) -> int:
        """Edges a chain across cases can have at most: one per event but the very first."""
        return max(0, self.events - 1)

    @property
    def attribute_columns(self) -> int:
        """Event and case attribute columns together."""
        return self.event_attribute_columns + self.case_attribute_columns


def _box(node_id: str, label: str, colour: str, *, filled: bool = False, dashed: bool = False) -> str:
    """One box of the explanatory pictures, in the drawing rules of the blueprint."""
    style = "rounded" + (",filled" if filled else "") + (",dashed" if dashed else "")
    fill = f', fillcolor="{colour}{_TINT}"' if filled else ""
    return f'    {node_id} [label={_label(label)}, color="{colour}", fontcolor="{colour}", style="{style}"{fill}];'


_PICTURE_HEAD = [
    f'  graph [rankdir=TB, newrank=true, bgcolor="transparent", nodesep=0.2, ranksep=0.3, fontname="{_FONT}", fontsize=10];',
    f'  node [shape=box, penwidth=1.2, fontsize=10, margin="0.08,0.03", fontname="{_FONT}"];',
    f'  edge [color="{_EDGE_COLOUR}", arrowsize=0.5, penwidth=1.0];',
]


def forms_dot() -> str:
    """The three forms of a value, on two events both done by Ben (DOT).

    A static picture for the mapping step: as a literal, "Ben" is written on
    each event; per value, both events point at one shared node; per event,
    each has a node of its own. Drawn in the blueprint's rules: filled boxes
    exist once per event, outlined ones once per value, dashed ones are
    literals.
    """
    lines = ["digraph forms {", *_PICTURE_HEAD]
    for key, title in (("l", "Literal"), ("v", "Per value"), ("e", "Per event")):
        lines.append(f'  subgraph cluster_{key} {{ label={_label(title)}; color="transparent"; fontcolor="{_EDGE_COLOUR}";')
        lines.append(_box(f"{key}1", "Event 1", _CONTROL_FLOW_COLOUR, filled=True))
        lines.append(_box(f"{key}2", "Event 2", _CONTROL_FLOW_COLOUR, filled=True))
        ben = _KIND_COLOURS["resource"]  # Ben is who did the events: a resource
        if key == "l":
            lines += [_box("l_b1", '"Ben"', ben, dashed=True), _box("l_b2", '"Ben"', ben, dashed=True)]
            lines += [f'    l1 -> l_b1 [color="{ben}", style=dashed];', f'    l2 -> l_b2 [color="{ben}", style=dashed];']
        elif key == "v":
            lines += [_box("v_b", "Ben", ben), f'    v1 -> v_b [color="{ben}"];', f'    v2 -> v_b [color="{ben}"];']
        else:
            lines += [_box("e_b1", "Ben", ben, filled=True), _box("e_b2", "Ben", ben, filled=True)]
            lines += [f'    e1 -> e_b1 [color="{ben}"];', f'    e2 -> e_b2 [color="{ben}"];']
        lines.append("  }")
    lines.append("  { rank=same; l1; l2; v1; v2; e1; e2; }")
    return "\n".join(lines + ["}"]) + "\n"


def connections_dot(across: bool) -> str:
    """Two cases and their event chains, with or without the edge between them (DOT).

    The edge from the last event of case A to the first of case B is what the
    setting that connects the chains across cases adds: violet and dashed when
    on, grey and dotted with the label "(off)" when off.
    """
    lines = ["digraph connections {", *_PICTURE_HEAD]
    lines[1] = lines[1].replace("rankdir=TB", "rankdir=LR")
    for key, title, n in (("a", "Case A", 3), ("b", "Case B", 2)):
        lines.append(f'  subgraph cluster_{key} {{ label={_label(title)}; color="{_CONTROL_FLOW_COLOUR}"; fontcolor="{_CONTROL_FLOW_COLOUR}"; style="rounded,dashed";')
        lines += [_box(f"{key}{i}", f"Event {i}", _CONTROL_FLOW_COLOUR, filled=True) for i in range(1, n + 1)]
        lines += [f'    {key}{i} -> {key}{i + 1} [color="{_CONTROL_FLOW_COLOUR}"];' for i in range(1, n)]
        lines.append("  }")
    if across:
        lines.append(f'  a3 -> b1 [color="{_ACROSS_COLOUR}", style=dashed, penwidth=1.4];')
    else:
        lines.append(f'  a3 -> b1 [color="{_OFF_COLOUR}", style=dotted, label=" (off)", fontsize=9, fontcolor="{_OFF_COLOUR}"];')
    return "\n".join(lines + ["}"]) + "\n"


def schema_dot(
    options: GraphOptions,
    counts: Optional[SchemaCounts] = None,
    changed: frozenset = frozenset(),
    flash: int = 0,
) -> str:
    """Draw the structure the options produce, as a Graphviz graph (DOT).

    One box per kind of node and one edge per predicate, independent of any
    data: the instant picture next to the switches, drawn without RMLMapper.
    A part that is switched off or not possible in the chosen form is left out
    (:func:`absent_parts` names it in words); a value kept as a literal is
    drawn as a dashed box with the literal predicate on its edge. With ``counts``
    every box says how many nodes the log would produce and every chain how
    many edges it can have at most.

    Each kind of value has its own colour (:data:`_KIND_COLOURS`), and every
    edge carries its label, small, on the line: the predicate with its count,
    and at a chain (the loop from a box back to itself) what it links in
    words. ``changed`` names the parts the last change of the settings
    changed (:func:`changed_parts`); they get the class ``changed``, which the
    GUI fades in, and are drawn exactly as they would be unmarked, so marking
    them never moves a box. ``flash`` counts the changes: the browser
    keeps the drawn elements between reruns, so a part changed twice in a row
    keeps its class, and only the alternating ``flash-0`` / ``flash-1`` makes
    the browser start the highlight again.
    """
    return _Schema(options, counts, changed, flash).render()


def changed_parts(before: GraphOptions, after: GraphOptions) -> frozenset:
    """The parts of the blueprint that differ between two sets of options.

    A kind of value whose form changed is its box with its edges and chain
    (``"activity"``, ``"resource"``, ``"timestamp"``, ``"value"``); one whose
    chain alone changed is ``"<kind>_chain"``; the switches are
    ``"event_chain"``, ``"back_edge"``, ``"case_order"`` and ``"across"`` (every
    chain changes colour).
    """
    def form(level: str) -> str:
        """How a level stores its values: ``node``, ``event`` or ``literal``."""
        return {"chain": "node", "event_chain": "event"}.get(level, level)

    parts = set()
    for field, kind in (("activity", "activity"), ("resource", "resource"),
                        ("timestamp", "timestamp"), ("attributes", "value")):
        old, new = getattr(before, field), getattr(after, field)
        if old != new:
            parts.add(kind if form(old) != form(new) else f"{kind}_chain")
    for field, part in (("event_chain", "event_chain"), ("case_back_edge", "back_edge"),
                        ("case_order", "case_order"), ("chains_across_cases", "across")):
        if getattr(before, field) != getattr(after, field):
            parts.add(part)
    return frozenset(parts)


def absent_parts(options: GraphOptions, counts: Optional[SchemaCounts] = None) -> list[str]:
    """What the blueprint leaves out because the graph will not have it, in words.

    The blueprint draws only what is in the graph; this names the rest, so a
    missing chain does not go unnoticed: the chains switched off or not
    possible in the chosen form, the back edge and the case order when off,
    and values the log has no column for.
    """
    absent = []
    if not options.event_chain:
        absent.append("trace")
    no_resource = counts is not None and counts.resources is None
    no_attributes = counts is not None and counts.attribute_columns == 0
    for name, level, missing in (
        ("activity", options.activity, None),
        ("resource", options.resource, "resource (no column in the log)" if no_resource else None),
        ("timestamp", options.timestamp, None),
        ("attribute", options.attributes, "attributes (no column chosen)" if no_attributes else None),
    ):
        if missing:
            absent.append(missing)
        elif level == "literal":  # the form leaves no chain
            absent.append(f"{name} directly-follows (not for a literal)")
        elif level == "event" and name == "attribute":
            absent.append(f"{name} directly-follows (only with Per value)")
        elif not chained(level):
            absent.append(f"{name} directly-follows")
    if options.attributes == "literal" and not no_attributes:
        absent.append("attribute nodes (the column is the predicate attr:<column>)")
    if not options.case_back_edge:
        absent.append("event → case (elkg:hasCase)")
    if not options.case_order:
        absent.append("case order (elkg:caseFollows)")
    return absent


class _Schema:
    """Builds the DOT text of :func:`schema_dot`."""

    #: The boxes in the value column, top to bottom.
    _COLUMN = ("activity", "resource", "timestamp", "value", "attribute")

    def __init__(
        self, options: GraphOptions, counts: Optional[SchemaCounts], changed: frozenset, flash: int = 0
    ) -> None:
        """``changed`` are the parts drawn to fade in, ``flash`` alternates per change."""
        self.options = options
        self.counts = counts
        self.changed = changed
        self.flash = flash % 2
        self.nodes: list[str] = []
        self.edges: list[str] = []
        #: Per box, its colour; an edge takes the colour of the box it leads to.
        self.colours: dict[str, str] = {}

    # -- helpers -----------------------------------------------------------
    def _n(self, value: Optional[int]) -> Optional[str]:
        """``value`` as text, or ``None`` when there are no counts to show."""
        if self.counts is None or value is None:
            return None
        return count(value)

    def node(
        self,
        node_id: str,
        title: str,
        *lines: Optional[str],
        colour: str,
        style: str = "rounded",
        filled: bool = False,
        bold: bool = False,
    ) -> None:
        """A box in ``colour``; ``filled`` tints it with the same colour."""
        shown = [title, *[line for line in lines if line]]
        label = _label(*shown)
        fill = f', fillcolor="{colour}{_TINT}"' if filled else ""
        style = f"{style},filled" if filled else style
        changed = f', class="{" ".join(self._changed())}"' if bold else ""
        self.nodes.append(
            f'  {node_id} [label={label}, color="{colour}", fontcolor="{colour}", style="{style}"{fill}{changed}];'
        )
        self.colours[node_id] = colour

    def _changed(self) -> list[str]:
        """The classes of a changed part: changed, and which change it is."""
        return [_CHANGED_CLASS, f"flash-{self.flash}"]

    def edge(
        self,
        tail: str,
        head: str,
        predicate: str,
        *,
        on: bool = True,
        count: Optional[str] = None,
        literal: bool = False,
        bold: bool = False,
        meaning: Optional[str] = None,
    ) -> None:
        """An edge with its label on the line; nothing if it is switched off.

        What is not in the graph is not drawn: greyed out, it read as part of
        the graph (:func:`absent_parts` names it in words instead). The edge
        and its label take the colour of the box they lead to, dashed for a
        literal. A chain (an edge from a box to itself) says in words what it
        links (``meaning``, by default :data:`_MEANINGS`), and below, a size smaller, the predicate
        with the edges the log gives it at most; it gets the class ``chain``,
        which the GUI animates. Chains across cases are violet.
        """
        if not on:
            return
        chain = tail == head
        across = chain and self.options.chains_across_cases and predicate == "elkg:directlyFollows"
        colour = _ACROSS_COLOUR if across else self.colours[head]
        attributes = [f'color="{colour}"', f'fontcolor="{colour}"']
        classes = (["chain"] if chain else []) + (self._changed() if bold else [])
        if classes:
            attributes.append(f'class="{" ".join(classes)}"')
        if literal:
            attributes.append("style=dashed")
        lines: list[tuple[str, Optional[float]]] = []
        if chain:
            meaning = meaning or _MEANINGS.get(head, predicate)
            if across:
                meaning = meaning.replace(" in the case", "") + ", also across cases"
            lines += [(part, None) for part in textwrap.wrap(meaning, _MEANING_WIDTH)]
        # Predicate and count one above the other, and the meaning on short
        # lines: the widest labels set the width of the drawing, and the width
        # decides how far the GUI shrinks it.
        lines.append((predicate, _DETAIL_SIZE))
        if count:
            lines.append((count, _DETAIL_SIZE))
        # An edge between two boxes of the value column (only value ->
        # attribute) runs straight down, and Graphviz set its label across the
        # line (measured: elkg:attributeType ended 2 px right of it). As an
        # external label it stands clear beside the line.
        flat = not chain and tail in self._COLUMN and head in self._COLUMN
        attributes.append(f"{'xlabel' if flat else 'label'}={_html_lines(lines)}")
        self.edges.append(f"  {tail} -> {head} [{', '.join(attributes)}];")

    def chain(self, node_id: str, on: bool, *, bold: bool = False, meaning: Optional[str] = None) -> None:
        """The directlyFollows chain of a box, with the edges this log gives it at most."""
        count = None
        if self.counts:
            bound = self.counts.bound_for(node_id, self.options.chains_across_cases)
            count = f"up to {self._n(bound)}" if bound else "none, one event per case"
        across_changed = "across" in self.changed and on
        self.edge(node_id, node_id, "elkg:directlyFollows", on=on, count=count, bold=bold or across_changed,
                  meaning=meaning)

    def value_level(
        self,
        node_id: str,
        title: str,
        level: str,
        node_predicate: str,
        literal_predicate: str,
        count: Optional[str],
        events: Optional[str] = None,
        present: bool = True,
    ) -> None:
        """A value the event carries: shared node, node per event, literal, or absent.

        A node per event is filled, like case and event, which also exist once
        per occurrence; a shared node is only outlined.
        """
        colour = _KIND_COLOURS[_BOX_KINDS[node_id]]
        bold = node_id in self.changed
        if not present:  # no column in the log: nothing to draw
            return
        if level == "literal":
            self.node(node_id, title, "literal on the event", colour=colour, style="rounded,dashed", bold=bold)
            self.edge("event", node_id, literal_predicate, literal=True, bold=bold)
        elif per_event(level):
            self.node(node_id, title, "one per event", events, colour=colour, filled=True, bold=bold)
            self.edge("event", node_id, node_predicate, bold=bold)
        else:
            self.node(node_id, title, count, colour=colour, bold=bold)
            self.edge("event", node_id, node_predicate, bold=bold)
        self.chain(node_id, on=chained(level), bold=bold or f"{node_id}_chain" in self.changed,
                   meaning=_EVENT_MEANINGS.get(node_id) if per_event(level) else None)

    # -- the drawing -------------------------------------------------------
    def render(self) -> str:
        """Draw the schema as Graphviz DOT, in the order the options imply."""
        options, counts = self.options, self.counts
        self.node("case", "Case", self._n(counts.cases if counts else None),
                  colour=_CONTROL_FLOW_COLOUR, filled=True)
        self.node("event", "Event", self._n(counts.events if counts else None),
                  colour=_CONTROL_FLOW_COLOUR, filled=True)
        events = self._n(counts.events if counts else None)
        self.edge("case", "event", "elkg:contains", count=events)
        self.edge("event", "case", "elkg:hasCase", on=options.case_back_edge, count=events,
                  bold="back_edge" in self.changed)
        self.edge("case", "case", "elkg:caseFollows", on=options.case_order,
                  count=self._n(max(counts.cases - 1, 0)) if counts else None,
                  bold="case_order" in self.changed)
        self.chain("event", on=options.event_chain, bold="event_chain" in self.changed)

        self.value_level(
            "activity", "Activity", options.activity, "elkg:hasActivity", "elkg:activityValue",
            self._n(counts.activities if counts else None), events,
        )
        self.value_level(
            "resource", "Resource", options.resource, "elkg:hasResource", "elkg:resourceValue",
            self._n(counts.resources if counts else None),
            self._n(counts.resource_events if counts else None),
            present=counts is None or counts.resources is not None,
        )
        self.value_level(
            "timestamp", "Timestamp", options.timestamp, "elkg:hasTimestamp", "elkg:timestampValue",
            self._n(counts.timestamps if counts else None), events,
        )
        self._attributes()

        # Left to right: case, event, and the value levels stacked in one
        # column, with the attribute below them, so the drawing stays narrow
        # enough for the column beside the switches.
        head = [
            "digraph schema {",
            f'  graph [rankdir=LR, newrank=true, bgcolor="transparent", nodesep=0.25, ranksep=0.5, pad="0.2", fontname="{_FONT}"];',
            f'  node [shape=box, style=rounded, penwidth=1.4, fontsize={_BOX_SIZE}, margin="0.12,0.05", fontname="{_FONT}"];',
            f'  edge [color="{_EDGE_COLOUR}", arrowsize=0.6, penwidth=1.1, fontsize={_LABEL_SIZE}, fontname="{_FONT}"];',
        ]
        column = [node for node in self._COLUMN if node in self.colours]
        ranks = [f"  {{ rank=same; {'; '.join(column)}; }}"] if column else []
        # The column in a fixed order, top to bottom; left to itself Graphviz
        # moved the attribute values up to the case that also points at them.
        order = [
            f"  {upper} -> {lower} [style=invis];"
            for upper, lower in zip(column, column[1:])
            if (upper, lower) != ("value", "attribute")
        ]
        return "\n".join(head + self.nodes + ranks + self.edges + order + ["}"]) + "\n"

    def _attributes(self) -> None:
        """Draw the attribute-value and attribute boxes and their edges.

        Nothing is drawn when no attribute column is chosen. The form
        (literal, per value, per event) decides which boxes and chains appear."""
        options, counts = self.options, self.counts
        colour = _KIND_COLOURS["value"]
        bold = "value" in self.changed
        present = counts is None or counts.attribute_columns > 0
        if not present:  # no column chosen: nothing to draw
            return
        columns = None
        if counts:
            noun = "column" if counts.attribute_columns == 1 else "columns"
            columns = f"{self._n(counts.attribute_values)} values · {counts.attribute_columns} {noun}"
        if options.attributes == "literal":
            # the column is the predicate attr:<column>: no attribute node
            self.node("value", "Attribute value", "literal on the event / case", colour=colour,
                      style="rounded,dashed", bold=bold)
            self.edge("event", "value", "attr:<column>", literal=True, bold=bold)
            if counts is None or counts.case_attribute_columns:
                self.edge("case", "value", "attr:<column>", literal=True, bold=bold)
            return
        if options.attributes == "event":
            occurrences = self._n(counts.attribute_occurrences if counts else None)
            self.node("value", "Attribute value", "one per event / case", occurrences,
                      colour=colour, filled=True, bold=bold)
        else:
            self.node("value", "Attribute value", columns, colour=colour, bold=bold)
        self.node("attribute", "Attribute", self._n(counts.attribute_columns if counts else None), colour=colour)
        if counts is None or counts.event_attribute_columns:
            self.edge("event", "value", "elkg:hasAttributeValue", bold=bold)
        if counts is None or counts.case_attribute_columns:
            self.edge("case", "value", "elkg:hasAttributeValue", bold=bold)
        self.edge("value", "attribute", "elkg:attributeType")
        self.chain("value", on=options.attributes == "chain", bold=bold or "value_chain" in self.changed)


#: The kind of value an edge of the case preview leads to, by its predicate.
_PREDICATE_KINDS = {
    ELKG.hasActivity: "activity",
    ELKG.activityValue: "activity",
    ELKG.hasResource: "resource",
    ELKG.resourceValue: "resource",
    ELKG.hasTimestamp: "timestamp",
    ELKG.timestampValue: "timestamp",
}

#: The kind of value of a node of the case preview, by its class.
_CLASS_KINDS = {
    ELKG.Activity: "activity",
    ELKG.Resource: "resource",
    ELKG.Timestamp: "timestamp",
}


def _class_colour(types) -> str:
    """The colour of a value node: its kind's, attribute values and anything else rose."""
    for kind in (_CLASS_KINDS.get(t) for t in types):
        if kind:
            return _KIND_COLOURS[kind]
    return _KIND_COLOURS["value"]


# ---------------------------------------------------------------------------
# Turtle in the colours of the blueprint
# ---------------------------------------------------------------------------
#: The parts of a Turtle text, in the order they are tried.
_TURTLE_TOKEN = re.compile(
    r'(?P<prefix>@(?:prefix|base)[^\n]*)'
    r'|(?P<literal>"""[\s\S]*?"""|"(?:[^"\\\n]|\\.)*")(?P<type>\^\^\S+?|@[\w-]+)?(?=[\s;,.]|$)'
    r'|(?P<iri><[^>\s]*>)'
    r'|(?P<name>[A-Za-z][\w.-]*:[^\s;,()\[\]]*|:[^\s;,()\[\]]+)'
    r'|(?P<keyword>\ba\b)'
    r'|(?P<mark>[;,.])'
)

#: Terms of the vocabulary and the kind of the blueprint they belong to;
#: ``None`` for those that take the colour of their subject.
_TERM_KINDS = {
    "elkg:Event": "control", "elkg:Case": "control", "elkg:hasCase": "control",
    "elkg:contains": "control", "elkg:caseFollows": "control",
    "elkg:Activity": "activity", "elkg:hasActivity": "activity", "elkg:activityValue": "activity",
    "elkg:Resource": "resource", "elkg:hasResource": "resource", "elkg:resourceValue": "resource",
    "elkg:Timestamp": "timestamp", "elkg:hasTimestamp": "timestamp", "elkg:timestampValue": "timestamp",
    "elkg:AttributeValue": "value", "elkg:Attribute": "value",
    "elkg:hasAttributeValue": "value", "elkg:attributeType": "value",
}

#: The kind of an instance IRI, by its path below the base.
_IRI_KINDS = (
    (re.compile(r"^event/[^/]+/[^/]+/(activity|resource|timestamp)$"), None),
    (re.compile(r"^(event|case)/[^/]+(/[^/]+)?/value/"), "value"),
    (re.compile(r"^(event|case)/"), "control"),
    (re.compile(r"^activity/"), "activity"),
    (re.compile(r"^resource/"), "resource"),
    (re.compile(r"^timestamp/"), "timestamp"),
    (re.compile(r"^(value|attribute)/"), "value"),
)


#: The prefixes of short IRIs (see ``targets.SHORT_PREFIXES``) and their colour.
_SHORT_KINDS = {"case": "control", "activity": "activity", "resource": "resource", "timestamp": "timestamp"}


def turtle_html(text: str, base: str) -> str:
    """Turtle as HTML, every term in the colour of its part of the blueprint.

    An event or a case is blue; a value node, the edge to it and its class
    take the colour of their kind of value; a label, a value, a chain and a
    literal take the colour of the node they belong to (the literal of
    ``elkg:resourceValue`` that of the resource it stands for); datatypes and
    prefix and base lines are grey. ``base`` is the instance base: IRIs may
    stand relative to it, in full or as short prefixed names. The text itself is unchanged, only wrapped in
    spans, so it can be copied as Turtle.
    """
    colours = {"control": _CONTROL_FLOW_COLOUR, "grey": _EDGE_COLOUR, **_KIND_COLOURS}

    def span(token: str, kind: Optional[str]) -> str:
        """Wrap ``token`` in a coloured span (HTML-escaped) when it has a kind."""
        escaped = html.escape(token, quote=False)
        return f'<span style="color:{colours[kind]}">{escaped}</span>' if kind else escaped

    def iri_kind(token: str) -> Optional[str]:
        """Colour kind of an instance IRI, from the path below the base."""
        path = token[1:-1]
        path = path[len(base):] if path.startswith(base) else path
        for pattern, kind in _IRI_KINDS:
            match = pattern.search(path)
            if match:
                return kind or match.group(1)
        return None

    def name_kind(token: str) -> Optional[str]:
        """Colour kind of a prefixed name such as ``attr:x`` or ``xsd:string``."""
        if token.startswith("attr:"):
            return "value"
        if token.startswith("xsd:"):
            return "grey"
        short = token.split(":", 1)[0]
        if short in _SHORT_KINDS:  # a short IRI: case:1001, activity:A
            return _SHORT_KINDS[short]
        return _TERM_KINDS.get(token)

    out: list[str] = []
    position, subject, predicate = "subject", None, None
    last = 0
    for match in _TURTLE_TOKEN.finditer(text):
        out.append(html.escape(text[last:match.start()], quote=False))
        last = match.end()
        group = match.lastgroup if match.group("literal") is None else "literal"
        if group == "prefix":
            out.append(span(match.group(), "grey"))
            continue
        if group == "mark":
            mark = match.group()
            position = {";": "predicate", ",": "object", ".": "subject"}[mark]
            out.append(span(mark, None))
            continue
        if group == "literal":
            kind = predicate or subject
            out.append(span(match.group("literal"), kind))
            if match.group("type"):
                kind_type = name_kind(match.group("type")[2:]) if match.group("type").startswith("^^") else None
                out.append(span(match.group("type"), kind_type or "grey"))
            position = "object"
            continue
        token = match.group()
        kind = iri_kind(token) if group == "iri" else None if group == "keyword" else name_kind(token)
        if position == "subject":
            subject, predicate = kind, None
            out.append(span(token, kind))
            position = "predicate"
        elif position == "predicate":
            predicate = kind if group != "keyword" else None
            out.append(span(token, kind or subject))
            position = "object"
        else:
            out.append(span(token, kind or subject))
    out.append(html.escape(text[last:], quote=False))
    return '<pre class="elkg-turtle">' + "".join(out) + "</pre>"


def _draw_case_attributes(drawing: "_Drawing", case: URIRef, case_id: str) -> None:
    """A case's attribute values above it, the attribute naming each column above that."""
    for predicate, obj in drawing.pairs(case):
        if isinstance(obj, Literal) and predicate not in _FOLDED:
            literal = drawing.literal(obj)
            drawing.rank(_CASE_ATTRIBUTES_RANK, literal)
            drawing.edge(literal, case_id, label=predicate, direction="back", colour=_KIND_COLOURS["value"])
        elif predicate == ELKG.hasAttributeValue and isinstance(obj, URIRef):
            # Same layout as the attribute rows below the events, mirrored:
            # the value above the case, the attribute naming the column above it.
            value_id = drawing.node(obj)
            drawing.own(value_id, obj, case)
            drawing.rank(_CASE_ATTRIBUTES_RANK, value_id)
            drawing.name_row(_CASE_ATTRIBUTES_RANK, predicate)
            drawing.edge(value_id, case_id, direction="back", colour=_KIND_COLOURS["value"])
            drawing.group(value_id, value_id)
            for attribute in drawing.pairs(obj, ELKG.attributeType):
                attribute_id = drawing.node(attribute)
                drawing.rank(_CASE_ATTRIBUTE_TYPES_RANK, attribute_id)
                drawing.name_row(_CASE_ATTRIBUTE_TYPES_RANK, ELKG.attributeType)
                drawing.edge(attribute_id, value_id, direction="back", colour=_KIND_COLOURS["value"])
                drawing.group(attribute_id, value_id)


def _case_name(graph: Graph, case: URIRef) -> str:
    """A case's identifier: its label, else the end of its IRI."""
    return str(graph.value(case, RDFS.label) or unquote(str(case).rsplit("/", 1)[-1]))


def _case_of(graph: Graph, event: URIRef) -> Optional[URIRef]:
    """The case an event belongs to, by elkg:contains or elkg:hasCase."""
    return graph.value(predicate=ELKG.contains, object=event) or graph.value(event, ELKG.hasCase)


def _next_case_title(graph: Graph, case: URIRef) -> str:
    """The title of the frame of the case after the last shown one."""
    return f"next case {_case_name(graph, case)}, first event"


def _ordered_events(graph: Graph, case: URIRef) -> list[URIRef]:
    """The case's events along their directly-follows chain.

    Whatever the chain does not reach comes last, in natural IRI order.
    """
    events = {
        event
        for event in [*graph.objects(case, ELKG.contains), *graph.subjects(ELKG.hasCase, case)]
        if isinstance(event, URIRef)
    }
    successor: dict[URIRef, URIRef] = {}
    for event in events:
        for target in sorted(graph.objects(event, ELKG.directlyFollows), key=str):
            if target in events and target != event:
                successor[event] = target
                break
    starts = sorted(events - set(successor.values()), key=_natural_key)
    ordered: list[URIRef] = []
    seen: set = set()
    for start in starts + sorted(events, key=_natural_key):
        node = start
        while node is not None and node not in seen:
            ordered.append(node)
            seen.add(node)
            node = successor.get(node)
    return ordered


def _value_row(graph: Graph, predicate: URIRef, obj) -> tuple[int, str]:
    """Which row an event's value belongs to.

    An attribute's value node and the literal of the same column share a key:
    the predicate of the literal form and the ``elkg:attributeType`` of the
    node form are the same IRI.
    """
    if predicate in _ROW_ORDER:
        return (_ROW_ORDER[predicate], "")
    if predicate == ELKG.hasAttributeValue:
        attribute = graph.value(obj, ELKG.attributeType)
        return (_ATTRIBUTE_ROW, str(attribute if attribute is not None else obj))
    if isinstance(obj, Literal):
        return (_ATTRIBUTE_ROW, str(predicate))
    return (_OTHER_ROW, str(predicate))


def _number_rows(graph: Graph, values: list) -> dict[tuple, int]:
    """Ranks for the value rows below the events, leaving a rank under every
    row of attribute value nodes for the attribute node."""
    with_attribute = {
        key for _, _, obj, key in values if (obj, ELKG.attributeType, None) in graph
    }
    rows: dict[tuple, int] = {}
    row = _EVENTS_RANK + 1
    for key in sorted({key for *_, key in values}):
        rows[key] = row
        row += 2 if key in with_attribute else 1
    return rows


class _Drawing:
    """Collects nodes, rank groups and edges, and writes them as DOT."""

    def __init__(self, graph: Graph, case: URIRef) -> None:
        """Start a drawing of ``case`` in ``graph``.

        Instance IRIs are shown relative to the base the case was minted under,
        and predicates under the prefixes bound in the graph."""
        self.graph = graph
        # Instance IRIs are shown relative to the base the case was minted under.
        self.base = str(case).rsplit("/", 2)[0] + "/"
        self.namespaces = sorted(
            ((prefix, str(namespace)) for prefix, namespace in graph.namespaces() if prefix),
            key=lambda item: -len(item[1]),
        )
        self.ids: dict[URIRef, str] = {}
        self.count = 0
        #: Attributes per node id, written out at the end.
        self.nodes: dict[str, dict[str, str]] = {}
        self.ranks: dict[int, list[str]] = {}
        self.edges: list[str] = []
        self.drawn: set = set()
        #: Per rank, the predicates leading to it and whether it has a chain.
        self.row_names: dict[int, list[tuple[str, str]]] = {}
        self.chains: set[int] = set()
        #: Per case, the boxes inside its frame, and the frame's title.
        self.frames: dict[URIRef, list[str]] = {}
        self.frame_titles: dict[URIRef, str] = {}
        #: Cases whose frame is drawn even around a single box.
        self.kept_frames: set = set()

    def pairs(self, subject, predicate=None) -> list:
        """``(predicate, object)`` pairs, or objects if ``predicate`` is given,
        in a fixed order so the drawing does not depend on how the graph was read."""
        if predicate is not None:
            return sorted(self.graph.objects(subject, predicate), key=_term_key)
        return sorted(
            self.graph.predicate_objects(subject),
            key=lambda pair: (str(pair[0]), _term_key(pair[1])),
        )

    def _new_id(self) -> str:
        self.count += 1
        return f"n{self.count}"

    def node(self, term: URIRef) -> str:
        """The box of an IRI, drawn once however many edges point at it."""
        if term in self.ids:
            return self.ids[term]
        node_id = self.ids[term] = self._new_id()
        types = self.pairs(term, RDF.type)
        shown = self.graph.value(term, RDFS.label)
        if shown is None:
            shown = self.graph.value(term, ELKG.value)
        if shown is None:
            text = str(term)
            shown = unquote(text[len(self.base) :] if text.startswith(self.base) else text)
        occurrence = bool({ELKG.Case, ELKG.Event} & set(types))
        colour = _CONTROL_FLOW_COLOUR if occurrence else _class_colour(types)
        title = ", ".join(self.curie(t) for t in types) or "IRI"
        self.nodes[node_id] = {
            "label": _label(title, *_wrap(str(shown))),
            "color": _label(colour),
            "fontcolor": _label(colour),
            "tooltip": _label(str(term)),
        }
        if occurrence:  # once per case or event, filled like in the blueprint
            self.nodes[node_id]["style"] = _label("rounded,filled")
            self.nodes[node_id]["fillcolor"] = _label(colour + _TINT)
        return node_id

    def literal(self, literal: Literal, colour: str = _KIND_COLOURS["value"]) -> str:
        """A box per occurrence: two events with the same value get two boxes,
        dashed in the colour of the kind of value it holds."""
        node_id = self._new_id()
        if literal.language:
            kind = f"@{literal.language}"
        elif literal.datatype is not None:
            kind = self.curie(literal.datatype)
        else:
            kind = "Literal"
        lines = _wrap(str(literal), _LINE_CHARS - 1)
        lines[0] = '"' + lines[0]
        lines[-1] = lines[-1] + '"'
        self.nodes[node_id] = {
            "label": _label(*lines, kind),
            "color": _label(colour),
            "fontcolor": _label(colour),
            "style": _label("rounded,dashed"),
            "tooltip": _label(literal.n3()),
        }
        return node_id

    def own(self, node_id: str, term: URIRef, owner: URIRef) -> bool:
        """Fill the box of a node that belongs to one event or case alone.

        Such a node sits below its owner's IRI (``event/<case>/<seq>/activity``,
        ``case/<case>/value/<column>``). Filled like case and event, which exist
        once per occurrence too; a node shared by every event with its value
        stays outlined. Tells whether the node is the owner's.
        """
        if not str(term).startswith(str(owner) + "/"):
            return False
        colour = self.nodes[node_id]["color"].strip('"')
        self.nodes[node_id]["style"] = _label("rounded,filled")
        self.nodes[node_id]["fillcolor"] = _label(colour + _TINT)
        return True

    def frame(
        self, case: Optional[URIRef], node_id: Optional[str] = None, *, title: Optional[str] = None, keep: bool = False
    ) -> None:
        """Put a box into the frame of the case it exists for, or name the frame.

        A frame holds a case's events and whatever exists once for one of
        them (nodes per event, literals); a node per value stays outside,
        shared even where only one drawn event points at it. The case box
        itself and its attributes stand right above the frame: inside it,
        Graphviz neither kept the cases in order nor drew caseFollows once.
        ``keep`` draws the frame even around a single box.
        """
        if case is None:
            return
        if keep:
            self.kept_frames.add(case)
        members = self.frames.setdefault(case, [])
        if node_id is not None and node_id not in members:
            members.append(node_id)
        if title is not None:
            self.frame_titles.setdefault(case, title)

    def order(self, tail: str, head: str) -> None:
        """Keep ``head`` right of ``tail`` in their row, without a visible edge."""
        if (tail, head) not in self.drawn:
            self.drawn.add((tail, head))
            self.edges.append(f"  {tail} -> {head} [style=invis];")

    def _frames(self) -> list[str]:
        """The frames as Graphviz clusters, dashed and faint; none around a lone
        box, unless the frame is kept."""
        lines = []
        for number, (case, members) in enumerate(self.frames.items()):
            if len(members) < 2 and case not in self.kept_frames:
                continue
            title = self.frame_titles.get(case) or _next_case_title(self.graph, case)
            lines.append(
                f"  subgraph cluster_{number} {{ label={_label(title)}; labeljust=l; "
                f'style="rounded,dashed"; color="{_FRAME_COLOUR}"; fontcolor="{_EDGE_COLOUR}"; '
                f"fontsize=9; {'; '.join(members)}; }}"
            )
        return lines

    def group(self, node_id: str, name: str) -> None:
        """Nodes of one group are lined up vertically where possible."""
        self.nodes[node_id]["group"] = _label(name)

    def rank(self, rank: int, node_id: str) -> None:
        """Put ``node_id`` into the row of the given rank."""
        members = self.ranks.setdefault(rank, [])
        if node_id not in members:
            members.append(node_id)

    def name_row(self, rank: int, predicate: URIRef) -> None:
        """Name a row by a predicate leading to it, in the colour of its kind of
        value (grey for the edges between case and events)."""
        names = self.row_names.setdefault(rank, [])
        if predicate in (ELKG.contains, ELKG.hasCase):
            colour = _EDGE_COLOUR
        else:
            colour = _KIND_COLOURS[_PREDICATE_KINDS.get(predicate, "value")]
        if self.curie(predicate) not in [name for name, _ in names]:
            names.append((self.curie(predicate), colour))

    def chain_row(self, rank: int) -> None:
        """Mark the row of this rank as one that carries a chain."""
        self.chains.add(rank)

    def edge(
        self,
        tail: str,
        head: str,
        *,
        label: Optional[URIRef] = None,
        direction: str = "forward",
        minlen: int = 1,
        across: bool = False,
        colour: Optional[str] = None,
    ) -> None:
        """Add the edge from ``tail`` to ``head`` once: ``label`` names it,
        ``across`` draws it violet and dashed (a chain across cases)."""
        if (tail, head) in self.drawn:
            return
        self.drawn.add((tail, head))
        if across:
            attributes = [f'color="{_ACROSS_COLOUR}"', "style=dashed"]
        else:
            attributes = [f'color="{colour}"'] if colour else []
        if label is not None:
            attributes.append(f"label={_label(self.curie(label))}")
        if direction != "forward":
            attributes.append(f"dir={direction}")
        if minlen > 1:
            attributes.append(f"minlen={minlen}")
        self.edges.append(f"  {tail} -> {head}" + (f" [{', '.join(attributes)}]" if attributes else "") + ";")

    def _row_headers(self) -> tuple[list[str], list[str]]:
        """The names of the rows, as a column of text left of them, each name in
        the colour of the edges it names, like the edge labels of the blueprint.

        Invisible edges keep each name left of its row and the names one
        above the other.
        """
        nodes, edges = [], []
        chain = self.curie(ELKG.directlyFollows)
        # the arrows within a row, in the colour of its values
        rows = {
            rank: names + ([(f"→ {chain}", names[-1][1])] if rank in self.chains else [])
            for rank, names in self.row_names.items()
        }
        # one width for every name, so that all start at the same left edge
        width = round(max((len(name) * 9 * 0.58 for lines in rows.values() for name, _ in lines), default=0))
        previous = None
        for rank in sorted(rows):
            header = f"row{rank}".replace("-", "_")
            text = '<BR ALIGN="LEFT"/>'.join(
                f'<FONT COLOR="{colour}">{html.escape(name)}</FONT>' for name, colour in rows[rank]
            )
            label = (
                f'<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="0" WIDTH="{width}">'
                f'<TR><TD ALIGN="LEFT" BALIGN="LEFT">{text}<BR ALIGN="LEFT"/></TD></TR></TABLE>'
            )
            nodes.append(f'  {header} [label=<{label}>, shape=plaintext, fontsize=9, group="rows"];')
            edges += [f"  {header} -> {member} [style=invis];" for member in self.ranks.get(rank, [])]
            if previous is not None:
                edges.append(f"  {previous[1]} -> {header} [style=invis, minlen={rank - previous[0]}];")
            self.ranks.setdefault(rank, []).insert(0, header)
            previous = (rank, header)
        return nodes, edges

    def curie(self, term) -> str:
        """``term`` as a prefixed name, or its short form when no prefix fits."""
        text = str(term)
        for prefix, namespace in self.namespaces:
            if text.startswith(namespace) and len(text) > len(namespace):
                return f"{prefix}:{text[len(namespace):]}"
        return _short(term)

    def render(self) -> str:
        """Write the whole drawing as DOT: rows by rank, cases in order."""
        head = [
            "digraph case {",
            f'  graph [rankdir=TB, newrank=true, bgcolor="transparent", nodesep=0.2, ranksep=0.35, fontname="{_FONT}"];',
            f'  node [shape=box, style=rounded, penwidth=1.4, fontsize=11, margin="0.12,0.05", fontname="{_FONT}"];',
            f'  edge [color="{_EDGE_COLOUR}", fontcolor="{_EDGE_COLOUR}", fontsize=9, arrowsize=0.6, penwidth=1.1, fontname="{_FONT}"];',
        ]
        nodes = [
            f"  {node_id} [{', '.join(f'{key}={value}' for key, value in attributes.items())}];"
            for node_id, attributes in self.nodes.items()
        ]
        header_nodes, header_edges = self._row_headers()
        ranks = [f"  {{ rank=same; {'; '.join(members)}; }}" for members in self.ranks.values()]
        return "\n".join(head + nodes + header_nodes + self._frames() + ranks + self.edges + header_edges + ["}"]) + "\n"


def _label(*lines: str) -> str:
    """A quoted DOT string; the lines are joined with DOT's centred line break."""
    escaped = [line.replace("\\", "\\\\").replace('"', '\\"') for line in lines]
    return '"' + "\\n".join(escaped) + '"'


def _html_lines(lines: list[tuple[str, Optional[float]]]) -> str:
    """An HTML-like DOT label: one line per ``(text, point size)``, ``None``
    for the edge default (:data:`_LABEL_SIZE`).

    The lines sit in a table as wide as the browser sets them: Helvetica at
    about 0.58 em per character (measured), wider than
    Graphviz reckons, so without it labels ran into lines and boxes, and
    those at the edge of the drawing were cut off.
    """
    def width(text: str, size: Optional[float]) -> float:
        """Width of ``text`` in points, as the browser sets it."""
        return len(text) * (size or _LABEL_SIZE) * 0.58

    def line(text: str, size: Optional[float]) -> str:
        """One table row of a label, at ``size`` points."""
        shown = html.escape(text)
        if size:
            shown = f'<FONT POINT-SIZE="{size}">{shown}</FONT>'
        return f"<TR><TD>{shown}</TD></TR>"

    widest = round(max(width(text, size) for text, size in lines))
    rows = "".join(line(text, size) for text, size in lines)
    return f'<<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="1" WIDTH="{widest}">{rows}</TABLE>>'


#: An ISO 8601 timestamp, which is best broken between date and time.
_DATE_TIME = re.compile(r"(\d{4}-\d\d-\d\d)T(.+)")

#: A line break is placed after one of these where possible.
_BREAK_AFTER = " /_-:.,;+"


def _wrap(text: str, width: int = _LINE_CHARS) -> list[str]:
    """A value as at most two lines of ``width`` characters.

    Breaks a timestamp between date and time, anything else after the last
    separator that fits, and clips the second line if the value is longer.
    """
    text = " ".join(text.split())
    if len(text) <= width:
        return [text]
    timestamp = _DATE_TIME.fullmatch(text)
    if timestamp:
        return [timestamp.group(1), _clip("T" + timestamp.group(2), width)]
    cut = max((i + 1 for i, char in enumerate(text[:width]) if char in _BREAK_AFTER), default=width)
    return [text[:cut].rstrip(), _clip(text[cut:].lstrip(), width)]


def _clip(text: str, limit: int) -> str:
    """One line of at most ``limit`` characters."""
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _natural_key(term) -> tuple:
    """Sort ``event/1/10`` after ``event/1/9``."""
    return tuple((0, int(part), "") if part.isdigit() else (1, 0, part) for part in re.split(r"(\d+)", str(term)))


def _term_key(term) -> tuple:
    """Sort key: IRIs before literals, each in natural order."""
    return (isinstance(term, Literal), _natural_key(term))


def _directly_follows_by_level(graph: Graph) -> dict[str, int]:
    """Count ``elkg:directlyFollows`` edges by the node level they link.

    Attribute values share one class, so grouping by ``rdf:type`` would collapse
    every column into one row, which is the breakdown this table exists for.
    Grouped by ``elkg:attributeType`` instead; unquoting its last IRI segment
    gives the column name back.
    """
    counts: Counter = Counter()
    names: dict[URIRef, str] = {}
    for subject, _, _ in graph.triples((None, ELKG.directlyFollows, None)):
        types = list(graph.objects(subject, RDF.type))
        if not types:
            counts["untyped"] += 1
            continue
        level = _short(types[0])
        if types[0] == ELKG.AttributeValue:
            attribute = graph.value(subject, ELKG.attributeType)
            if attribute is not None:
                name = names.get(attribute)
                if name is None:
                    name = unquote(str(attribute).rsplit("/", 1)[-1])
                    names[attribute] = name
                level = f"{level} ({name})"
        counts[level] += 1
    return dict(counts)


def _short(term) -> str:
    """Render an IRI as a CURIE-ish short form for the report tables."""
    text = str(term)
    for namespace, prefix in (
        (str(ELKG), "elkg:"),
        ("http://www.w3.org/2000/01/rdf-schema#", "rdfs:"),
        ("http://www.w3.org/1999/02/22-rdf-syntax-ns#", "rdf:"),
        ("http://www.w3.org/ns/prov#", "prov:"),
        ("http://purl.org/dc/terms/", "dcterms:"),
    ):
        if text.startswith(namespace):
            return prefix + text[len(namespace) :]
    return text
