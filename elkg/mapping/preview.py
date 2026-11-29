"""A preview of the graph: one example case, mapped the way the whole log will be.

Before a long run the user should see what the graph will look like with the
current settings. The preview does not describe that structure a second time.
It cuts the rows of one case out of the log and sends them through the same
chain as the full run (table, yarrrml-parser, RMLMapper) with the same mapping,
so it cannot show anything the export would not contain.

The rows are chosen so that every triple of the preview is also a triple of
the full graph: the first events of the case in the order the table uses, plus
the first event of the case that starts next, which gives ``elkg:caseFollows``
its target. Only the chains stop early, at the last event shown; across cases
they leave only a case shown in full (:func:`cut_cases`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterator, Optional
from urllib.parse import quote

import numpy as np
import pandas as pd
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, RDFS, XSD

from elkg.preprocessing.schema import ACTIVITY_COLUMN, CASE_COLUMN, RESOURCE_COLUMN, TIMESTAMP_COLUMN

from .model import MappingError
from .rml import map_log
from .table import build_table, text_values
from .tools import MappingTools
from .vocabulary import ELKG
from .options import GraphOptions
from .yarrrml import _REFERENCE, Document, generate_default_mapping, referenced_columns

#: How many events of the example case the preview maps by default. Three
#: already show every chain; each further event makes the drawing wider.
DEFAULT_PREVIEW_EVENTS = 3


@dataclass(frozen=True)
class ExampleCase:
    """The first case of one of the most frequent variants."""

    case: object
    #: 1 for the most frequent variant, 2 for the next, and so on.
    rank: int
    #: Events in the case, and so in every case of the variant.
    n_events: int
    #: Share of all cases that follow this variant.
    share: float


def typical_cases(df: pd.DataFrame, limit: int = 10) -> list[ExampleCase]:
    """One example for each of the ``limit`` most frequent variants.

    A variant is the sequence of activities of a case in time order, as in
    the variant filter of the preprocessing. Its example is the case that
    starts first, which makes the choice deterministic. Events without a
    timestamp have no place in that order and are left out.
    """
    needed = [CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN]
    if df.empty or any(column not in df.columns for column in needed):
        return []
    frame = df.loc[df[CASE_COLUMN].notna() & df[TIMESTAMP_COLUMN].notna(), needed]
    if frame.empty:
        return []
    # Integer codes instead of labels: tuples of ints compare cheaply, and a
    # missing label gets a code of its own instead of an unequal NaN.
    codes = pd.factorize(frame[ACTIVITY_COLUMN], use_na_sentinel=False)[0]
    frame = frame.assign(__code__=codes).sort_values(TIMESTAMP_COLUMN, kind="stable")
    # Groups in order of first appearance in time, so the first case of a
    # variant is the one that starts first.
    variants = frame.groupby(CASE_COLUMN, sort=False)["__code__"].agg(tuple)
    counts = Counter(variants.tolist())
    first: dict[tuple, int] = {}
    for position, variant in enumerate(variants.tolist()):
        first.setdefault(variant, position)
    ranked = sorted(first.items(), key=lambda item: (-counts[item[0]], item[1]))
    cases = variants.index
    return [
        ExampleCase(
            case=_plain(cases[position]),
            rank=rank,
            n_events=len(variant),
            share=counts[variant] / len(variants),
        )
        for rank, (variant, position) in enumerate(ranked[:limit], start=1)
    ]


def preview_frame(
    df: pd.DataFrame, case: object, max_events: int = DEFAULT_PREVIEW_EVENTS, n_cases: int = 1
) -> pd.DataFrame:
    """The rows the preview maps.

    The first ``max_events`` events of ``case`` in the order the table gives
    them (time, ties in input order), and as many of each of the next
    ``n_cases - 1`` cases (:func:`shown_cases`); then the first event of the
    case that starts after the last shown one. The next case is found the way
    the table finds it: by start time, ties by case id. Shown cases follow
    each other, so the order between them is the graph's order.

    :raises MappingError: if the log has no such case, or the case ids cannot
        be ordered.
    """
    if not (df[CASE_COLUMN] == case).any():
        raise MappingError(f"The event log has no case {case!r} to preview.")
    cases = shown_cases(df, case, n_cases)
    limit = max(1, int(max_events))
    parts = [_first_events(df, shown, limit) for shown in cases]
    following = _following_case(df, cases[-1])
    if following is not None:
        parts.append(_first_events(df, following, 1))
    return pd.concat(parts).reset_index(drop=True)


def shown_cases(df: pd.DataFrame, case: object, n_cases: int = 1) -> list:
    """``case`` and the cases that start right after it, ``n_cases`` at most."""
    cases = [case]
    while len(cases) < max(1, int(n_cases)):
        following = _following_case(df, cases[-1])
        if following is None:
            break
        cases.append(following)
    return cases


def _first_events(df: pd.DataFrame, case: object, limit: int) -> pd.DataFrame:
    """The first ``limit`` rows of ``case`` in time order, ties in input order."""
    rows = df.loc[(df[CASE_COLUMN] == case).to_numpy()]
    return rows.sort_values(TIMESTAMP_COLUMN, kind="stable").head(limit)


def _following_case(df: pd.DataFrame, case: object) -> Optional[object]:
    """The case that starts after ``case``, or ``None`` for the last one."""
    frame = df.loc[
        df[CASE_COLUMN].notna() & df[TIMESTAMP_COLUMN].notna(), [CASE_COLUMN, TIMESTAMP_COLUMN]
    ]
    # Like the table: a case whose id renders as empty text takes no part.
    frame = frame.loc[pd.notna(text_values(frame[CASE_COLUMN]))]
    starts = frame.groupby(CASE_COLUMN, sort=False)[TIMESTAMP_COLUMN].min().reset_index()
    try:
        starts = starts.sort_values([TIMESTAMP_COLUMN, CASE_COLUMN], kind="stable")
    except TypeError as exc:
        raise MappingError(
            f"The cases cannot be ordered for the preview: the case ids "
            f"cannot be compared with each other ({exc})"
        ) from exc
    ids = starts[CASE_COLUMN].tolist()
    matches = [i for i, value in enumerate(ids) if value == case]
    if not matches or matches[0] + 1 >= len(ids):
        return None
    return ids[matches[0] + 1]


def cut_cases(
    df: pd.DataFrame, case: object, max_events: int = DEFAULT_PREVIEW_EVENTS, n_cases: int = 1
) -> frozenset:
    """The cases :func:`preview_frame` shows only in part.

    A shown case with more than ``max_events`` events, and the case after the
    last shown one if it has more than its first event. A chain across cases
    may not leave such a case, nor pass over it (see
    :func:`~elkg.mapping.table.build_table`): its next value may be in an event
    the preview leaves out. Chains out of cases shown in full keep their edge
    into the next case, which is an edge of the graph.
    """
    limit = max(1, int(max_events))
    cases = shown_cases(df, case, n_cases)
    cut = {shown for shown in cases if int((df[CASE_COLUMN] == shown).sum()) > limit}
    following = _following_case(df, cases[-1])
    if following is not None and int((df[CASE_COLUMN] == following).sum()) > 1:
        cut.add(following)
    return frozenset(cut)


def preview_graph(
    df: pd.DataFrame,
    mapping: Document,
    case: object,
    max_events: int = DEFAULT_PREVIEW_EVENTS,
    *,
    n_cases: int = 1,
    tools: Optional[MappingTools] = None,
) -> tuple[Graph, URIRef]:
    """Map the preview rows with the real chain.

    :param mapping: the mapping the full run will use, generated from the
        whole log. Generating it from the preview rows could choose other
        datatypes and value nodes than the run.
    :param n_cases: how many cases to show, ``case`` and those that start
        right after it (:func:`shown_cases`); :func:`case_node` finds each.
    :returns: the graph and the IRI of the example case in it.
    :raises MappingError: if the case is unknown, or a tool is missing or fails.
    """
    frame = preview_frame(df, case, max_events, n_cases)
    # The datatypes are the whole log's: whether a date puts the day first is
    # often proven by a row the preview leaves out.
    graph = map_log(
        frame, mapping, tools=tools, types_from=df, cut_cases=cut_cases(df, case, max_events, n_cases)
    ).graph
    return graph, case_node(graph, case)


def case_node(graph: Graph, case: object) -> URIRef:
    """The IRI of the case with id ``case`` in a preview graph."""
    label = text_values(pd.Series([case], dtype=object))[0]
    for subject in graph.subjects(RDFS.label, Literal(label, datatype=XSD.string)):
        if (subject, RDF.type, ELKG.Case) in graph:
            return subject
    raise MappingError(f"The preview graph has no node for case {case!r}.")


def _plain(value: object) -> object:
    """A numpy scalar as the Python value, for labels and fingerprints."""
    return value.item() if isinstance(value, np.generic) else value


# ---------------------------------------------------------------------------
# What each kind of value writes, for one event
# ---------------------------------------------------------------------------
#: Events of the example case searched for a value of each kind.
VALUE_LINE_EVENTS = 10

#: The edges from an event (or, for case attributes, a case) that carry each
#: kind of value, as predicates or a predicate prefix.
_KIND_EDGES = {
    "activity": ("elkg:hasActivity", "elkg:activityValue"),
    "resource": ("elkg:hasResource", "elkg:resourceValue"),
    "timestamp": ("elkg:hasTimestamp", "elkg:timestampValue"),
    "attributes": ("elkg:hasAttributeValue", "attr:"),
}

#: A term of a triple: ``("iri", full IRI)``, ``("curie", name)`` (a class
#: after ``a``) or ``("literal", lexical form, datatype)``.
Term = tuple
Triple = tuple[str, str, Term]


def value_triples(df: pd.DataFrame, mapping: Document, case: object) -> dict[str, list[Triple]]:
    """Per kind of value, the triples the mapping writes for one event of ``case``.

    The event is the first of the case that has a value of that kind. Case
    attributes stand on the case, under ``"case_attributes"``, beside the
    event attributes under ``"attributes"``. The triples come from
    the generated mapping itself, filled with the table row RMLMapper would
    get, so the lines shown under a choice are the lines of the file; a test
    holds every one of them against the RMLMapper graph. The edge from the
    event comes first, then what the node it leads to carries: its class, its
    value, its column, its chain. Without RMLMapper, so it is there at once.
    """
    frame = preview_frame(df, case, VALUE_LINE_EVENTS)
    table = build_table(
        frame, referenced_columns(mapping), types_from=df, cut_cases=cut_cases(df, case, VALUE_LINE_EVENTS)
    )
    in_case = (frame[CASE_COLUMN] == case).to_numpy()
    rows = [list(_row_triples(mapping, table.iloc[i].to_dict())) for i in range(len(table)) if in_case[i]]
    result: dict[str, list[Triple]] = {}
    for kind, edges in _KIND_EDGES.items():
        # attributes twice: on the event, and on the case under a key of its own
        owners = (("event", kind), ("case", "case_attributes")) if kind == "attributes" else (("event", kind),)
        for owner, key in owners:
            for triples in rows:
                subject = _subject(owner, triples)
                found = [
                    triple for triple in triples
                    if triple[0] == subject and any(triple[1].startswith(edge) for edge in edges)
                ]
                if found:
                    edge = found[0]
                    node = edge[2][1] if edge[2][0] == "iri" else None
                    result[key] = [edge] + [triple for triple in triples if node and triple[0] == node]
                    break
    return result


def value_lines(df: pd.DataFrame, mapping: Document, case: object) -> dict[str, list[str]]:
    """:func:`value_triples` as Turtle lines, IRIs relative to the instance base.

    Per kind, the edge from the event, then the node it leads to with one
    predicate per line, as the Turtle file writes it.
    """
    prefixes = mapping["prefixes"]
    lines: dict[str, list[str]] = {}
    for kind, triples in value_triples(df, mapping, case).items():
        edge, *node = triples
        lines[kind] = [_edge_line(edge, prefixes)] + ([_node_block(node, prefixes)] if node else [])
    return lines


def forms_example() -> dict[str, list[str]]:
    """The Turtle of a fixed example that explains the three forms of a value.

    One case with two events, both done by Ben, the resource as a literal
    (``"literal"``), one node per value (``"node"``, without its chain) and one
    node per event (``"event"``). The same for every log; filled from the
    generated mapping like :func:`value_lines`, so it is what the tool writes,
    not a copy.
    """
    df = _forms_example_log()
    example: dict[str, list[str]] = {}
    for form in ("literal", "node", "event"):
        mapping = generate_default_mapping(df, options=GraphOptions(resource=form))
        prefixes = mapping["prefixes"]
        table = build_table(df, referenced_columns(mapping))
        edges, nodes = [], {}
        for i in range(len(table)):
            triples = list(_row_triples(mapping, table.iloc[i].to_dict()))
            event = _subject("event", triples)
            edge = next(t for t in triples if t[0] == event and t[1] in _KIND_EDGES["resource"])
            node = edge[2][1] if edge[2][0] == "iri" else None
            edges.append(_edge_line(edge, prefixes))
            if node and node not in nodes:
                nodes[node] = _node_block([t for t in triples if t[0] == node], prefixes)
                if form == "event":  # each event with its own node right below it
                    edges.append(nodes[node])
        # one node per value: both events first, then the node they share
        example[form] = edges + (list(nodes.values()) if form != "event" else [])
    return example


def _forms_example_log() -> pd.DataFrame:
    """The log of :func:`forms_example`: one case, two events, both by Ben."""
    return pd.DataFrame({
        CASE_COLUMN: ["1", "1"],
        ACTIVITY_COLUMN: ["A", "B"],
        TIMESTAMP_COLUMN: pd.to_datetime(["2024-01-01 10:00", "2024-01-01 11:00"], utc=True),
        RESOURCE_COLUMN: ["Ben", "Ben"],
    })


def _edge_line(edge: Triple, prefixes: dict) -> str:
    """The edge from an event or case to its value, as one Turtle line."""
    return f"{_show(('iri', edge[0]), prefixes)} {edge[1]} {_show(edge[2], prefixes)} ."


def _node_block(node: list[Triple], prefixes: dict) -> str:
    """A node with what it carries, laid out as the Turtle file has it: one
    predicate per line, the class first."""
    order = {"a": 0, "rdfs:label": 1, "elkg:value": 1, "elkg:attributeType": 2}
    node = sorted(node, key=lambda triple: order.get(triple[1], 3))
    entries = [f"{predicate} {_show(obj, prefixes)}" for _, predicate, obj in node]
    return f"{_show(('iri', node[0][0]), prefixes)} " + " ;\n    ".join(entries) + " ."


def _row_triples(document: Document, row: dict) -> Iterator[Triple]:
    """The triples every mapping of ``document`` makes of one table row.

    A reference to an empty cell drops the subject or the entry, as it does
    in RMLMapper; in an IRI a value is encoded the way RMLMapper encodes it.
    """
    prefixes = document["prefixes"]
    for entry in document["mappings"].values():
        subject = _fill(entry["s"], row, encode=True)
        if subject is None:
            continue
        subject = _expand(subject, prefixes)
        for po in entry.get("po", []):
            predicate, obj = po[0], po[1]
            if obj.endswith("~iri"):
                filled = _fill(obj[: -len("~iri")], row, encode=True)
                term = None if filled is None else ("iri", _expand(filled, prefixes))
            elif "$(" in obj:
                filled = _fill(obj, row, encode=False)
                term = None if filled is None else ("literal", filled, po[2] if len(po) > 2 else "xsd:string")
            else:
                term = ("curie", obj)
            if term is not None:
                yield (subject, predicate, term)


def _fill(template: str, row: dict, *, encode: bool) -> Optional[str]:
    """``template`` with every ``$(name)`` replaced by the row's cell; ``None``
    if a cell is empty."""
    missing = False

    def cell(match) -> str:
        """Fill one ``$(column)`` reference from the row."""
        nonlocal missing
        value = row.get(match.group(1))
        if value is None or value == "":
            missing = True
            return ""
        # RMLMapper encodes with Java's URLEncoder: as quote(safe="") but "~" too
        return quote(str(value), safe="").replace("~", "%7E") if encode else str(value)

    filled = _REFERENCE.sub(cell, template)
    return None if missing else filled


def _expand(name: str, prefixes: dict) -> str:
    """``prefix:local`` as a full IRI; a name with an unknown prefix stays as it is."""
    prefix, _, local = name.partition(":")
    return prefixes[prefix] + local if prefix in prefixes else name


def _subject(owner: str, triples: list[Triple]) -> Optional[str]:
    """The IRI of the row's event or case: the subject typed so."""
    wanted = {"event": "elkg:Event", "case": "elkg:Case"}[owner]
    return next((s for s, p, o in triples if p == "a" and o == ("curie", wanted)), None)


def _show(term: Term, prefixes: dict) -> str:
    """A term as the Turtle file writes it, instance IRIs relative to the base."""
    if term[0] == "iri":
        text, attr, base = term[1], prefixes.get("attr", ""), prefixes["base"]
        if attr and text.startswith(attr):  # the file names attributes attr:<column>
            return "attr:" + text[len(attr):]
        return f"<{text[len(base):]}>" if text.startswith(base) else f"<{text}>"
    if term[0] == "curie":
        return term[1]
    lexical = term[1].replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{lexical}"^^{term[2]}'
