"""Derives a complete YARRRML mapping from the event log's columns and dtypes.

This is the automated half of the tool: instead of writing a mapping, the
user picks the building blocks of the graph and the columns and gets a working
one, which the GUI shows but does not let them edit. RMLMapper executes the
result, so the output is standard YARRRML that any RML processor can run.

The structure: cases point to their events, values become nodes, and every
node level gets a per-case directly-follows chain. RML maps one row at a time,
so a chain is an ordinary mapping from a node to the node named in a successor
column that :mod:`elkg.mapping.table` computes beforehand. Which blocks a graph
contains is a :class:`~elkg.mapping.options.GraphOptions` with three named
presets.

Every dataset column, on the event and on the case, takes the same generic
form: an ``elkg:Attribute`` instance standing for the column, one
``elkg:AttributeValue`` node per distinct value, and ``elkg:hasAttributeValue``
from the event or case. No term is minted per column, so the vocabulary is the
same for every log. The per-column literal form (``attr:<column>``) exists only
when the attributes level is set to ``literal`` or a size threshold demotes a
single column.

Columns are referenced by their simplified names (``case:concept:name``
becomes ``$(case_concept_name)``), because yarrrml-parser reads a colon inside
a reference as a prefix.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional, Union
from urllib.parse import quote

import pandas as pd
import yaml
from rdflib.namespace import RDFS, XSD

from elkg.preprocessing.schema import (
    ACTIVITY_COLUMN,
    CASE_COLUMN,
    RESOURCE_COLUMN,
    TIMESTAMP_COLUMN,
)

from .model import MappingError, validate_base
from .options import (
    DEFAULT_OPTIONS,
    GraphOptions,
    Level,
    chained,
    per_event,
)
from .table import (
    CASE_OF_PREFIX,
    LEX_PREFIX,
    NEXT_ACROSS_CASE_OF_PREFIX,
    NEXT_ACROSS_PREFIX,
    NEXT_ACROSS_SEQ_OF_PREFIX,
    NEXT_CASE_COLUMN,
    NEXT_PREFIX,
    NEXT_SEQ_ACROSS_COLUMN,
    NEXT_SEQ_COLUMN,
    NEXT_SEQ_OF_PREFIX,
    SEQ_COLUMN,
    SEQ_OF_PREFIX,
    case_of_column,
    lex_column,
    literal_datatype,
    next_across_case_of_column,
    next_across_column,
    next_across_seq_of_column,
    next_column,
    next_seq_of_column,
    safe_name,
    seq_of_column,
)
from .vocabulary import DEFAULT_BASE, DEFAULT_VOCAB

#: A YARRRML document as PyYAML reads and writes it.
Document = dict

#: The one logical source every mapping reads, and the file name it points at.
#: The tool writes the table there before RMLMapper runs.
SOURCE_NAME = "log"
TABLE_FILE = "log.csv"

#: Prefix of the instance IRIs (``base:case/...``); the vocabulary stays fixed.
BASE_PREFIX = "base"

_STANDARD_COLUMNS = {CASE_COLUMN, ACTIVITY_COLUMN, TIMESTAMP_COLUMN, RESOURCE_COLUMN}
_CASE_PREFIX = "case:"
_REFERENCE = re.compile(r"\$\(([^()]*)\)")


# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------
def _ref(column: str) -> str:
    """A reference to a column of the table."""
    return f"$({column})"


def _node(path: str) -> str:
    """An instance IRI below the base, e.g. ``base:case/$(case_concept_name)``."""
    return f"{BASE_PREFIX}:{path}"


def _link(predicate: str, path: str) -> list[str]:
    """A predicate-object entry whose object is an instance IRI."""
    return [predicate, _node(path) + "~iri"]


def _literal(df: pd.DataFrame, predicate: str, column: str, datatype: Optional[str] = None) -> list[str]:
    """A predicate-object entry whose object is a typed literal.

    Text is taken from the column itself; any other type from its ``__lex__``
    column, where the value already has its canonical lexical form.
    """
    datatype = datatype or literal_datatype(df[column])
    reference = safe_name(column) if datatype == "xsd:string" else lex_column(column)
    return [predicate, _ref(reference), datatype]


def encode_iri_component(value: str) -> str:
    """Percent-encode a column name for a constant IRI. ``safe=""`` encodes
    every reserved character, which keeps the encoding injective."""
    return quote(value, safe="")


# ---------------------------------------------------------------------------
# The building blocks, in the order they appear in the generated mapping
# ---------------------------------------------------------------------------
def _mapping(subject: str, rdf_type: Optional[str], po: list[list[str]]) -> dict:
    """One mapping on the single source: the type (``a``) first if given, then ``po``."""
    entries = ([["a", rdf_type]] if rdf_type else []) + po
    return {"sources": SOURCE_NAME, "s": subject, "po": entries}


def _case_path() -> str:
    """``case/$(case_concept_name)``: one node per case."""
    return f"case/{_ref(safe_name(CASE_COLUMN))}"


def _event_path() -> str:
    """``event/$(case_concept_name)/$(__seq__)``: one node per event.

    Exactly three segments: RMLMapper percent-encodes every referenced value,
    a slash in a case id included, so a node below an event
    (``event/<case>/<seq>/activity``) can never be mistaken for another event.
    """
    return f"event/{_ref(safe_name(CASE_COLUMN))}/{_ref(SEQ_COLUMN)}"


def _own_event_path(column: str) -> str:
    """The event's IRI, but only on the rows where ``column`` has a value.

    The same text as :func:`_event_path`; the position comes from
    ``__seq_of__<column>``, which is empty where the event has no value, so no
    node is minted for a value the event does not have.
    """
    return f"event/{_ref(safe_name(CASE_COLUMN))}/{_ref(seq_of_column(column))}"


def _own_case_path(column: str) -> str:
    """The case's IRI, but only on the rows where ``column`` has a value."""
    return f"case/{_ref(case_of_column(column))}"


def _value_path(kind: str, column: str, level: Level) -> str:
    """The node an event points at for one kind of value.

    Shared by every event with the value (``activity/<label>``), or, in the
    forms ``event`` and ``event_chain``, the event's own node below the
    event's IRI.
    """
    if per_event(level):
        return f"{_own_event_path(column)}/{kind}"
    return f"{kind}/{_ref(safe_name(column))}"


def _case_mapping(df: pd.DataFrame, attribute_objects: list[list[str]]) -> dict:
    """The case node: its label, its events, and the trace-level attributes."""
    po = [
        # The case id is an identifier: always text, even when it looks like a number.
        _literal(df, "rdfs:label", CASE_COLUMN, "xsd:string"),
        _link("elkg:contains", _event_path()),
    ]
    return _mapping(_node(_case_path()), "elkg:Case", po + attribute_objects)


def _case_attribute_name(column: str, event_attributes: list[str]) -> str:
    """The name a trace attribute is known by in IRIs: without its ``case:``
    prefix, unless stripping it would collide with an event-level attribute of
    the same name or leave nothing behind."""
    local = column[len(_CASE_PREFIX) :]
    if not local or local in event_attributes:
        return column
    return local


def _label_node_mapping(
    df: pd.DataFrame, kind: str, column: str, rdf_type: str, level: Level
) -> dict:
    """An activity or resource node, with its label.

    Equal labels share it, which is what aggregates the event-level chain into
    the directly-follows process map; in the forms ``event`` and
    ``event_chain`` every event has its own.
    """
    return _mapping(
        _node(_value_path(kind, column, level)),
        rdf_type,
        [_literal(df, "rdfs:label", column, "xsd:string")],
    )


def _timestamp_mapping(df: pd.DataFrame, level: Level) -> dict:
    """The timestamp node: a node rather than a literal so it can carry its own
    DF chain. Near-unique per event, so the largest block a variant can drop."""
    return _mapping(
        _node(_value_path("timestamp", TIMESTAMP_COLUMN, level)),
        "elkg:Timestamp",
        [_literal(df, "elkg:value", TIMESTAMP_COLUMN, "xsd:dateTime")],
    )


def _attribute_objects(
    df: pd.DataFrame,
    columns: list[str],
    *,
    iri_names: dict[str, str],
    level: Level,
    carrier,
    chains: bool,
    mappings: dict[str, dict],
    max_value_cardinality: Optional[int],
    max_value_length: Optional[int],
) -> tuple[list[list[str]], dict[str, str]]:
    """Attach attribute columns to their carrier (the event or the case).

    Writes the ``attribute_*`` and ``value_*`` mappings into ``mappings`` and
    returns the carrier's predicate-objects together with the value mappings
    that get a chain of their own (``chains`` says whether any do: values on
    the case level have no order within a case).

    A column in the generic form produces three things: the ``elkg:Attribute``
    instance standing for the column itself, one ``elkg:AttributeValue`` node
    per distinct value, and the ``elkg:hasAttributeValue`` edge from the
    carrier. The column is named by ``elkg:attributeType`` on the value node
    rather than by the predicate, so no term is minted per dataset column and
    the T-Box stays the same for every log. The chains stay separate all the
    same: each column has its own IRI space and its own chain, so an edge only
    ever links values of one attribute type. ``iri_names`` gives the name the
    column is known by in IRIs (trace attributes drop their ``case:`` prefix).

    Any dtype takes part. Whether a column is worth a node is not a question
    of its type but of its size, which the two thresholds answer per column;
    ``level == "literal"`` keeps every column a literal. In the form ``event``
    each value node belongs to its carrier, named ``<carrier>/value/<column>``
    (``carrier(column)`` gives the carrier's path where the column has a
    value): it holds the value without putting it into the IRI, so neither
    threshold applies.
    """
    po: list[list[str]] = []
    value_columns: dict[str, str] = {}
    for column in columns:
        if level == "event" or (
            level != "literal"
            and _fits_value_node(df[column], max_value_cardinality, max_value_length)
        ):
            local = _value_local(column, mappings)
            # The column becomes a node under this IRI instead of a predicate,
            # so its name lives in the data, not in the vocabulary.
            attribute = f"attribute/{encode_iri_component(iri_names[column])}"
            mappings[f"attribute_{local}"] = _mapping(_node(attribute), "elkg:Attribute", [])
            name = f"value_{local}"
            if level == "event":
                path = f"{carrier(column)}/value/{local}"
            else:
                path = f"value/{local}/{_ref(safe_name(column))}"
            mappings[name] = _mapping(
                _node(path),
                "elkg:AttributeValue",
                [
                    _link("elkg:attributeType", attribute),
                    _literal(df, "elkg:value", column),
                ],
            )
            if chains and level == "chain":
                value_columns[name] = column
            po.append(_link("elkg:hasAttributeValue", path))
        else:
            # A literal keeps a per-column predicate, minted under the *data*
            # base IRI rather than the vocabulary namespace, so the T-Box
            # stays dataset-independent even then.
            po.append(_literal(df, f"attr:{encode_iri_component(iri_names[column])}", column))
    return po, value_columns


def _event_mapping(
    df: pd.DataFrame,
    options: GraphOptions,
    has_resource: bool,
    attribute_objects: list[list[str]],
) -> dict:
    """The event node, the hub every other level hangs off."""
    po = []
    if options.case_back_edge:
        # Inverse of elkg:contains. Redundant for consumers that materialise
        # inverse edges themselves, so the sparsest preset leaves it out.
        po.append(_link("elkg:hasCase", _case_path()))
    # Node form and literal form never share a name, so every property keeps
    # one range whatever the options.
    if options.activity != "literal":
        po.append(
            _link("elkg:hasActivity", _value_path("activity", ACTIVITY_COLUMN, options.activity))
        )
    else:
        # An activity name is text, as the label of the activity node is.
        po.append(_literal(df, "elkg:activityValue", ACTIVITY_COLUMN, "xsd:string"))
    if has_resource:
        if options.resource != "literal":
            po.append(
                _link("elkg:hasResource", _value_path("resource", RESOURCE_COLUMN, options.resource))
            )
        else:
            # A resource id is an identifier, like the case id: text even
            # when it looks like a number (BPI 2012 writes "112"), as the
            # label of the resource node is.
            po.append(_literal(df, "elkg:resourceValue", RESOURCE_COLUMN, "xsd:string"))
    if options.timestamp != "literal":
        po.append(
            _link("elkg:hasTimestamp", _value_path("timestamp", TIMESTAMP_COLUMN, options.timestamp))
        )
    else:
        # Same typed literal the timestamp node would carry as elkg:value.
        po.append(_literal(df, "elkg:timestampValue", TIMESTAMP_COLUMN, "xsd:dateTime"))
    po += attribute_objects
    return _mapping(_node(_event_path()), "elkg:Event", po)


def _chain(subject_path: str, next_path: str, predicate: str = "elkg:directlyFollows") -> dict:
    """A chain as a mapping: from a node to the node in the successor column."""
    return _mapping(_node(subject_path), None, [_link(predicate, next_path)])


def _directly_follows_chains(
    options: GraphOptions, has_resource: bool, value_columns: dict[str, str]
) -> dict[str, dict]:
    """The directly-follows mappings of every level whose chain is switched on.

    One per node level, in the order the mappings appear. A chain between
    nodes per event (``event_chain``) links the node of each event to the node
    of the next event of the case that has a value; across cases, the case of
    that event comes from a column of its own too.
    """
    case = _ref(safe_name(CASE_COLUMN))
    across = options.chains_across_cases
    successor = next_across_column if across else next_column
    chains = {}
    if options.event_chain:
        # Across cases the next event may be in another case, so its case
        # comes from the successor column as well.
        target = (
            f"event/{_ref(next_across_column(CASE_COLUMN))}/{_ref(NEXT_SEQ_ACROSS_COLUMN)}"
            if across
            else f"event/{case}/{_ref(NEXT_SEQ_COLUMN)}"
        )
        chains["directly_follows"] = _chain(_event_path(), target)
    levels = [
        (name, name, column, level)
        for name, column, level in (
            ("activity", ACTIVITY_COLUMN, options.activity),
            ("timestamp", TIMESTAMP_COLUMN, options.timestamp),
            ("resource", RESOURCE_COLUMN, options.resource if has_resource else "literal"),
        )
        if chained(level)
    ]
    for name, column in value_columns.items():
        levels.append((name, f"value/{name[len('value_'):]}", column, "chain"))
    for name, path, column, level in levels:
        if level == "event_chain":
            target = (
                f"event/{_ref(next_across_case_of_column(column))}/{_ref(next_across_seq_of_column(column))}"
                if across
                else f"event/{case}/{_ref(next_seq_of_column(column))}"
            )
            chains[f"{name}_directly_follows"] = _chain(
                _value_path(name, column, level), f"{target}/{name}"
            )
        else:
            chains[f"{name}_directly_follows"] = _chain(
                f"{path}/{_ref(safe_name(column))}", f"{path}/{_ref(successor(column))}"
            )
    return chains


def _case_follows_chain() -> dict:
    """Chain the cases by start time. Its own predicate, so inter-case order is
    never read as control flow."""
    return _chain(_case_path(), f"case/{_ref(NEXT_CASE_COLUMN)}", predicate="elkg:caseFollows")


def generate_default_mapping(
    df: pd.DataFrame,
    *,
    base: str = DEFAULT_BASE,
    options: Optional[GraphOptions] = None,
    variant: Optional[str] = None,
    max_value_cardinality: Optional[int] = None,
    max_value_length: Optional[int] = None,
) -> Document:
    """Derive a complete YARRRML mapping from the DataFrame's columns/dtypes.

    ``base`` controls the *instance* IRIs (``case/...``, ``event/...``) and the
    generated ``attr:`` namespace; the ELKG vocabulary namespace stays fixed
    (it identifies the ontology, not the deployment; see
    :mod:`elkg.mapping.vocabulary`).

    ``options`` says which building blocks the graph contains (see
    :class:`~elkg.mapping.options.GraphOptions`); ``variant`` is the shorthand
    for one of its presets (:data:`~elkg.mapping.options.GRAPH_VARIANTS`). Neither given, the
    default preset applies. Every combination covers the same columns; the
    sparser ones only demote nodes to literals and drop chains, and the forms
    ``event`` and ``event_chain`` give each event a node of its own instead of
    a shared one.

    ``max_value_cardinality`` and ``max_value_length`` demote *individual*
    columns to literals, based on what the data looks like rather than on a
    global switch. Both default to ``None`` (off).

    A surrogate-key column is the case worth catching: measured on BPI 2014,
    ``IncidentActivity_Number`` (60 000 distinct values in 60 000 rows)
    contributed 26 % of all triples, including a directly-follows chain of
    55 549 single-use edges that carries no process information whatsoever.
    Long free-text values are the other half of the problem: few distinct
    values, but each one mints an IRI as long as the text.

    :raises MappingError: if ``base`` does not end with ``/`` or ``#``, if
        ``variant`` is not one of :data:`~elkg.mapping.options.GRAPH_VARIANTS`, if both ``options``
        and ``variant`` are given, or if two columns simplify to the same name.
    """
    base = validate_base(base)
    options = _resolve_options(options, variant)
    _reject_ambiguous_names(df)

    has_resource = RESOURCE_COLUMN in df.columns
    attribute_columns = [c for c in df.columns if c not in _STANDARD_COLUMNS]
    case_attributes = [c for c in attribute_columns if c.startswith(_CASE_PREFIX)]
    event_attributes = [c for c in attribute_columns if not c.startswith(_CASE_PREFIX)]

    # The attribute_*/value_* mappings of both levels. Event attributes go
    # first so that they keep their names; a name clash falls on the case
    # attribute (value_<name>_2).
    attribute_mappings: dict[str, dict] = {}
    thresholds = dict(
        max_value_cardinality=max_value_cardinality, max_value_length=max_value_length
    )
    event_objects, value_columns = _attribute_objects(
        df,
        event_attributes,
        iri_names={c: c for c in event_attributes},
        level=options.attributes,
        carrier=_own_event_path,
        chains=True,
        mappings=attribute_mappings,
        **thresholds,
    )
    case_objects, _ = _attribute_objects(
        df,
        case_attributes,
        iri_names={c: _case_attribute_name(c, event_attributes) for c in case_attributes},
        level=options.attributes,
        carrier=_own_case_path,
        chains=False,  # no order within a case
        mappings=attribute_mappings,
        **thresholds,
    )

    # Node levels, in document order; the value_* mappings land before the
    # event mapping that points at them.
    mappings: dict[str, dict] = {"case": _case_mapping(df, case_objects)}
    if options.activity != "literal":
        mappings["activity"] = _label_node_mapping(
            df, "activity", ACTIVITY_COLUMN, "elkg:Activity", options.activity
        )
    if has_resource and options.resource != "literal":
        mappings["resource"] = _label_node_mapping(
            df, "resource", RESOURCE_COLUMN, "elkg:Resource", options.resource
        )
    if options.timestamp != "literal":
        mappings["timestamp"] = _timestamp_mapping(df, options.timestamp)
    mappings.update(attribute_mappings)
    mappings["event"] = _event_mapping(df, options, has_resource, event_objects)

    # Edges between the levels. A column named like a chain
    # (``x_directly_follows`` beside ``x``) already holds the chain's name for
    # its values; the chain then takes the next free one instead of silently
    # replacing them. The IRIs differ anyway, only the key would clash.
    for key, chain in _directly_follows_chains(options, has_resource, value_columns).items():
        mappings[_free_name(key, mappings)] = chain
    if options.case_order:
        mappings["case_follows"] = _case_follows_chain()

    return {
        "prefixes": {
            "rdfs": str(RDFS),
            "xsd": str(XSD),
            "elkg": DEFAULT_VOCAB,
            BASE_PREFIX: base,
            "attr": base + "attribute/",
        },
        "sources": {SOURCE_NAME: {"access": TABLE_FILE, "referenceFormulation": "csv"}},
        "mappings": mappings,
    }


def _resolve_options(options: Optional[GraphOptions], variant: Optional[str]) -> GraphOptions:
    """The options to build with: explicit, from a preset name, or the default.

    :raises MappingError: if both are given, or on an unknown preset name.
    """
    if options is not None and variant is not None:
        raise MappingError("Give either options or variant, not both.")
    if variant is not None:
        return GraphOptions.preset(variant)
    return options if options is not None else DEFAULT_OPTIONS


def _reject_ambiguous_names(df: pd.DataFrame) -> None:
    """Two columns that simplify to the same name cannot both be referenced.

    :raises MappingError: naming the columns.
    """
    seen: dict[str, str] = {}
    for column in df.columns:
        name = safe_name(column)
        if name in seen:
            raise MappingError(
                f"The columns {seen[name]!r} and {str(column)!r} both become "
                f"{name!r} in the mapping, which then cannot tell them apart. "
                "Rename one of them in the source data or leave it out."
            )
        seen[name] = str(column)


#: Values inspected when measuring a column's value length (a threshold check,
#: not a census, because rendering every cell of a 260k-row log costs seconds).
_LENGTH_SAMPLE = 1000


def _fits_value_node(
    series: pd.Series, max_cardinality: Optional[int], max_length: Optional[int]
) -> bool:
    """Whether a column is worth turning into value nodes. Both limits are
    opt-in; without them every column becomes one."""
    if max_cardinality is not None:
        try:
            distinct = int(series.nunique(dropna=True))
        except TypeError:  # unhashable values (nested XES attributes)
            distinct = int(series.dropna().astype(str).nunique())
        if distinct > max_cardinality:
            return False
    if max_length is not None:
        sample = series.dropna().head(_LENGTH_SAMPLE)
        longest = int(sample.astype(str).str.len().max()) if len(sample) else 0
        if longest > max_length:
            return False
    return True


def _free_name(name: str, taken) -> str:
    """``name``, or ``name_2``, ``name_3`` … if a mapping has it already."""
    candidate, n = name, 2
    while candidate in taken:
        candidate = f"{name}_{n}"
        n += 1
    return candidate


def _value_local(column: str, taken) -> str:
    """YAML-/IRI-safe local name for a value-node mapping, unique per column."""
    local = re.sub(r"[^0-9A-Za-z_]+", "_", str(column)).strip("_") or "attribute"
    candidate, n = local, 2
    while f"value_{candidate}" in taken:
        candidate = f"{local}_{n}"
        n += 1
    return candidate


# ---------------------------------------------------------------------------
# Reading, writing and checking documents
# ---------------------------------------------------------------------------
_HEADER = """\
# ELKG mapping in YARRRML, executed with RMLMapper.
#
# The source log.csv is written by the tool: the event log with simplified
# column names (case:concept:name -> case_concept_name) plus the columns RML
# cannot compute itself: __seq__ (position in the case), __next_seq__ and
# __next__<column> (the next event of the same case), __next_case__ (the case
# starting next) and __lex__<column> (typed literal values); with a node per
# event also __seq_of__<column> and __case_of__<column> (__seq__ and the case
# id, only where the column has a value); with traces connected across cases
# __next_seq_across__ and __next_across__<column> (the next event, after the last
# event of a case the first event of the case starting next).
"""


#: Text that stays unambiguous without quotes inside ``[...]``, such as
#: ``elkg:Case`` or ``base:case/$(case_concept_name)~iri``.
_FLOW_PLAIN = re.compile(r"[A-Za-z_$][^\s,\[\]{}#'\"`]*")


class _Dumper(yaml.SafeDumper):
    """Block style for mappings, flow style for the short predicate-object lists.

    PyYAML quotes every scalar with a colon inside a flow sequence, although a
    colon that is not followed by a space ends nothing there. Hand-written
    YARRRML leaves ``[a, elkg:Case]`` unquoted, and so does this dumper.
    """

    def analyze_scalar(self, scalar):
        """Allow plain scalars such as ``$(x)`` to stay unquoted in flow style."""
        analysis = super().analyze_scalar(scalar)
        if _FLOW_PLAIN.fullmatch(scalar) and not scalar.endswith(":"):
            analysis.allow_flow_plain = True
        return analysis


def _represent_list(dumper: yaml.SafeDumper, data: list):
    """Flow style for a list of plain values, block style for a list of lists or dicts."""
    flow = all(not isinstance(item, (list, dict)) for item in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)


_Dumper.add_representer(list, _represent_list)


def dump_yarrrml(document: Document) -> str:
    """Serialise a mapping as YARRRML text, with a header explaining the table."""
    body = yaml.dump(
        document, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=100
    )
    return _HEADER + "\n" + body


def load_yarrrml(source: Union[str, os.PathLike]) -> Document:
    """Read a YARRRML document from text or from a file path.

    :raises MappingError: if the text is not YAML or not a mapping.
    """
    text = str(source)
    if "\n" not in text:
        path = Path(text).expanduser()
        if path.is_file():
            text = path.read_text(encoding="utf-8")
    try:
        document = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise MappingError(f"The mapping is not valid YAML: {exc}") from exc
    if not isinstance(document, dict):
        raise MappingError(
            "The mapping must be a YAML document with the keys prefixes, "
            "sources and mappings."
        )
    return document


def additions_per_row(document: Document) -> int:
    """Triples RMLMapper tries per table row: one per predicate-object entry."""
    return sum(
        len(mapping.get("po", []) or [])
        for mapping in document.get("mappings", {}).values()
        if isinstance(mapping, dict)
    )


def referenced_columns(document: Document) -> list[str]:
    """Every table column the mappings reference via ``$(...)``, in document order."""
    found: dict[str, None] = {}

    def walk(node) -> None:
        """Collect every column referenced by ``$(...)`` below ``node``."""
        if isinstance(node, str):
            for match in _REFERENCE.finditer(node):
                found.setdefault(match.group(1), None)
        elif isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(document.get("mappings", {}))
    return list(found)


def check_document(document: Document, df: pd.DataFrame) -> None:
    """Check a mapping against what the tool can run.

    The generated mapping always passes; the check is for callers of the
    Python API that hand :func:`~elkg.mapping.rml.map_log` a document of their own.

    Exactly one source, which the tool provides as the table; no targets,
    because where the graph goes is decided in the export step; and every
    referenced column either in the log or derivable from it.

    :raises MappingError: naming the first problem found.
    """
    mappings = document.get("mappings")
    if not isinstance(mappings, dict) or not mappings:
        raise MappingError("The mapping lacks the section 'mappings'.")
    if "targets" in document or any(
        isinstance(m, dict) and "targets" in m for m in mappings.values()
    ):
        raise MappingError(
            "The mapping declares 'targets'. Where the graph is written is "
            "decided by the export step (or --out). Please remove the targets "
            "block."
        )
    sources = document.get("sources")
    if not isinstance(sources, dict) or len(sources) != 1:
        raise MappingError(
            "The mapping must declare exactly one source under 'sources': the "
            f"event log table, e.g. sources: {{{SOURCE_NAME}: {{access: "
            f"{TABLE_FILE}, referenceFormulation: csv}}."
        )
    (source_name,) = sources
    for name, mapping in mappings.items():
        if not isinstance(mapping, dict):
            raise MappingError(f"The mapping {name!r} must be a YAML object.")
        used = mapping.get("sources", source_name)
        used = used if isinstance(used, list) else [used]
        if any(item != source_name for item in used):
            raise MappingError(
                f"The mapping {name!r} reads a source other than "
                f"{source_name!r}. The tool provides exactly one source: the "
                "event log table."
            )

    available = {safe_name(c) for c in df.columns}
    derived = {SEQ_COLUMN, NEXT_SEQ_COLUMN, NEXT_SEQ_ACROSS_COLUMN, NEXT_CASE_COLUMN}
    unknown = []
    for column in referenced_columns(document):
        if column in available or column in derived:
            continue
        for prefix in (NEXT_PREFIX, NEXT_ACROSS_PREFIX, LEX_PREFIX, SEQ_OF_PREFIX, CASE_OF_PREFIX,
                       NEXT_SEQ_OF_PREFIX, NEXT_ACROSS_SEQ_OF_PREFIX, NEXT_ACROSS_CASE_OF_PREFIX):
            if column.startswith(prefix) and column[len(prefix) :] in available:
                break
        else:
            unknown.append(column)
    if unknown:
        raise MappingError(
            f"The mapping refers to {', '.join(repr(c) for c in unknown)}, but the "
            "event log has no such columns. Available: "
            f"{', '.join(sorted(available))}; derived: "
            f"{', '.join(sorted(derived))}, __next__<column>, __lex__<column>, "
            "__seq_of__<column>, __case_of__<column>."
        )
