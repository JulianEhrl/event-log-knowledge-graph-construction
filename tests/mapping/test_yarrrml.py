"""Tests for the YARRRML generator: the document it writes, not yet the graph.

What RMLMapper makes of these documents is tested in ``test_rml.py``.
"""

from __future__ import annotations

import pandas as pd
import pytest

from elkg.mapping import GraphOptions
from elkg.mapping.model import MappingError
from elkg.mapping.options import GRAPH_VARIANTS
from elkg.mapping.yarrrml import (
    check_document,
    dump_yarrrml,
    generate_default_mapping,
    load_yarrrml,
    referenced_columns,
)
from elkg.preprocessing import (
    ACTIVITY_COLUMN,
    CASE_COLUMN,
    RESOURCE_COLUMN,
    TIMESTAMP_COLUMN,
)

DERIVED_PREFIXES = ("__next__", "__lex__")


def _minimal_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            CASE_COLUMN: ["1", "1"],
            ACTIVITY_COLUMN: ["A", "B"],
            TIMESTAMP_COLUMN: pd.to_datetime(["2012-01-01 10:00", "2012-01-01 11:00"]),
        }
    )


def _log_with(column: str, values: list[str]) -> pd.DataFrame:
    n = len(values)
    return pd.DataFrame(
        {
            CASE_COLUMN: ["c1"] * n,
            ACTIVITY_COLUMN: [f"a{i}" for i in range(n)],
            TIMESTAMP_COLUMN: pd.to_datetime(
                pd.date_range("2024-01-01", periods=n, freq="h"), utc=True
            ),
            column: values,
        }
    )


def _preset_df(standard_log_df) -> pd.DataFrame:
    df = standard_log_df.copy()
    df["lifecycle:transition"] = ["COMPLETE"] * 5  # text attribute
    df["amount"] = [1, 2, 3, 4, 5]  # numeric attribute: a value node all the same
    return df


def _po(document: dict, mapping: str) -> dict[str, list]:
    """Predicate -> the rest of the entry (object, and datatype if any)."""
    return {entry[0]: entry[1:] for entry in document["mappings"][mapping]["po"]}


def _objects(document: dict, mapping: str, predicate: str) -> list[str]:
    """Every object of ``predicate`` in a mapping, for predicates used more than once."""
    return [entry[1] for entry in document["mappings"][mapping]["po"] if entry[0] == predicate]


def _chains(document: dict) -> list[str]:
    return [name for name in document["mappings"] if name.endswith(("directly_follows", "case_follows"))]


def _nodes(document: dict) -> set[str]:
    return set(document["mappings"]) - set(_chains(document))


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------
def test_a_log_without_resources_has_no_resource_level():
    document = generate_default_mapping(_minimal_df())
    assert _nodes(document) == {"case", "activity", "timestamp", "event"}
    assert "elkg:hasResource" not in _po(document, "event")
    assert _chains(document) == [
        "directly_follows",
        "activity_directly_follows",
        "timestamp_directly_follows",
        "case_follows",
    ]


def test_every_mapping_reads_the_one_table():
    document = generate_default_mapping(_minimal_df())
    assert document["sources"] == {"log": {"access": "log.csv", "referenceFormulation": "csv"}}
    assert {m["sources"] for m in document["mappings"].values()} == {"log"}


def test_columns_are_referenced_by_their_simplified_names():
    document = generate_default_mapping(_minimal_df())
    assert document["mappings"]["case"]["s"] == "base:case/$(case_concept_name)"
    assert document["mappings"]["event"]["s"] == "base:event/$(case_concept_name)/$(__seq__)"


def test_the_case_points_to_its_events():
    # The case node lists its events.
    document = generate_default_mapping(_minimal_df())
    assert _po(document, "case")["elkg:contains"] == [
        "base:event/$(case_concept_name)/$(__seq__)~iri"
    ]


def test_timestamps_are_nodes_with_a_typed_value():
    document = generate_default_mapping(_minimal_df())
    timestamp = document["mappings"]["timestamp"]
    assert timestamp["s"] == "base:timestamp/$(time_timestamp)"
    assert timestamp["po"] == [
        ["a", "elkg:Timestamp"],
        ["elkg:value", "$(__lex__time_timestamp)", "xsd:dateTime"],
    ]
    event = _po(document, "event")
    assert event["elkg:hasTimestamp"] == ["base:timestamp/$(time_timestamp)~iri"]
    assert "elkg:timestampValue" not in event  # that name is the literal form


def test_every_node_level_gets_a_chain_on_its_successor_column(standard_log_df):
    df = standard_log_df.copy()
    df["channel"] = ["web", "phone", "web", "web", "phone"]
    df["amount"] = [1, 2, 3, 4, 5]  # numeric columns are value levels like any other
    document = generate_default_mapping(df)
    assert _chains(document) == [
        "directly_follows",
        "activity_directly_follows",
        "timestamp_directly_follows",
        "resource_directly_follows",
        "value_channel_directly_follows",
        "value_amount_directly_follows",
        "case_follows",
    ]
    assert document["mappings"]["value_channel_directly_follows"] == {
        "sources": "log",
        "s": "base:value/channel/$(channel)",
        "po": [["elkg:directlyFollows", "base:value/channel/$(__next__channel)~iri"]],
    }
    assert _po(document, "directly_follows")["elkg:directlyFollows"] == [
        "base:event/$(case_concept_name)/$(__next_seq__)~iri"
    ]


def test_cases_are_chained_by_their_own_predicate():
    document = generate_default_mapping(_minimal_df())
    assert document["mappings"]["case_follows"] == {
        "sources": "log",
        "s": "base:case/$(case_concept_name)",
        "po": [["elkg:caseFollows", "base:case/$(__next_case__)~iri"]],
    }


def test_a_categorical_attribute_becomes_a_value_node(standard_log_df):
    df = standard_log_df.copy()
    df["channel"] = ["web", "phone", "web", "web", "phone"]
    document = generate_default_mapping(df)
    value = document["mappings"]["value_channel"]
    assert value["s"] == "base:value/channel/$(channel)"
    assert value["po"] == [
        ["a", "elkg:AttributeValue"],
        ["elkg:attributeType", "base:attribute/channel~iri"],
        ["elkg:value", "$(channel)", "xsd:string"],
    ]
    assert _po(document, "event")["elkg:hasAttributeValue"] == [
        "base:value/channel/$(channel)~iri"
    ]


def test_the_attribute_column_becomes_an_instance_not_a_predicate(standard_log_df):
    """The column is named by the value node, not by the edge: a new column adds
    an elkg:Attribute instance, never a new term."""
    df = standard_log_df.copy()
    df["channel"] = ["web", "phone", "web", "web", "phone"]
    document = generate_default_mapping(df)
    assert document["mappings"]["attribute_channel"] == {
        "sources": "log",
        "s": "base:attribute/channel",
        "po": [["a", "elkg:Attribute"]],
    }
    assert "attr:channel" not in _po(document, "event")


def test_the_generator_declares_no_target():
    # It knows the data, not where the graph should go.
    assert "targets" not in generate_default_mapping(_minimal_df())


def test_a_resource_column_adds_the_resource_level(standard_log_df):
    document = generate_default_mapping(standard_log_df)
    assert document["mappings"]["resource"]["s"] == "base:resource/$(org_resource)"
    assert _po(document, "event")["elkg:hasResource"] == ["base:resource/$(org_resource)~iri"]


def test_trace_attributes_attach_to_the_case_in_the_same_generic_form(standard_log_df):
    df = standard_log_df.copy()
    df["case:AMOUNT_REQ"] = [10000, 10000, 10000, 25000, 25000]
    document = generate_default_mapping(df)
    assert _po(document, "case")["elkg:hasAttributeValue"] == [
        "base:value/case_AMOUNT_REQ/$(case_AMOUNT_REQ)~iri"
    ]
    # The attribute drops the case: prefix in its IRI, the value space keeps it.
    assert document["mappings"]["attribute_case_AMOUNT_REQ"]["s"] == "base:attribute/AMOUNT_REQ"
    assert document["mappings"]["value_case_AMOUNT_REQ"]["po"] == [
        ["a", "elkg:AttributeValue"],
        ["elkg:attributeType", "base:attribute/AMOUNT_REQ~iri"],
        ["elkg:value", "$(__lex__case_AMOUNT_REQ)", "xsd:integer"],
    ]
    event = _po(document, "event")
    assert "elkg:hasAttributeValue" not in event and "attr:AMOUNT_REQ" not in event


def test_case_attributes_never_get_a_chain(standard_log_df):
    """A case has one value per attribute; there is nothing to order."""
    df = standard_log_df.copy()
    df["case:AMOUNT_REQ"] = ["10000"] * 5
    df["channel"] = ["web"] * 5
    document = generate_default_mapping(df)
    assert "value_channel_directly_follows" in document["mappings"]
    assert "value_case_AMOUNT_REQ_directly_follows" not in document["mappings"]


def test_a_trace_attribute_named_like_an_event_attribute_keeps_its_full_name(standard_log_df):
    df = standard_log_df.copy()
    df["case:channel"] = ["web"] * 5
    df["channel"] = ["phone"] * 5
    document = generate_default_mapping(df)
    assert document["mappings"]["attribute_channel"]["s"] == "base:attribute/channel"
    assert document["mappings"]["attribute_case_channel"]["s"] == "base:attribute/case%3Achannel"
    assert document["mappings"]["value_channel"]["s"] == "base:value/channel/$(channel)"
    assert document["mappings"]["value_case_channel"]["s"] == "base:value/case_channel/$(case_channel)"


def test_lifecycle_transition_is_an_ordinary_attribute(standard_log_df):
    df = standard_log_df.copy()
    df["lifecycle:transition"] = ["COMPLETE"] * 5
    document = generate_default_mapping(df)
    assert "attr:lifecycle%3Atransition" not in _po(document, "event")
    assert (
        document["mappings"]["attribute_lifecycle_transition"]["s"]
        == "base:attribute/lifecycle%3Atransition"
    )


def test_datatypes_follow_the_column_dtypes(standard_log_df):
    """Every dtype becomes a value node; only the literal inside differs."""
    df = standard_log_df.copy()
    df["amount"] = [1.5, 2.5, 3.5, 4.5, 5.5]
    df["approved"] = [True, False, True, True, False]
    df["due"] = pd.to_datetime(["2012-02-01"] * 5)
    df["note"] = ["a", "b", "c", "d", "e"]
    document = generate_default_mapping(df)
    assert _po(document, "value_amount")["elkg:value"] == ["$(__lex__amount)", "xsd:double"]
    assert _po(document, "value_approved")["elkg:value"] == ["$(__lex__approved)", "xsd:boolean"]
    assert _po(document, "value_due")["elkg:value"] == ["$(__lex__due)", "xsd:dateTime"]
    assert _po(document, "value_note")["elkg:value"] == ["$(note)", "xsd:string"]
    assert len(_objects(document, "event", "elkg:hasAttributeValue")) == 4
    assert not any(predicate.startswith("attr:") for predicate in _po(document, "event"))


def test_odd_column_names_are_encoded_in_iris_and_simplified_in_references():
    df = _log_with("Betrag (EUR", ["10", "20", "10"])
    document = generate_default_mapping(df)
    # A name that could not go inside $(...) before is no problem any more.
    assert document["mappings"]["value_Betrag_EUR"]["s"] == "base:value/Betrag_EUR/$(Betrag_EUR)"
    assert document["mappings"]["attribute_Betrag_EUR"]["s"] == "base:attribute/Betrag%20%28EUR"
    literal = generate_default_mapping(df, options=GraphOptions(attributes="literal"))
    assert _po(literal, "event")["attr:Betrag%20%28EUR"] == ["$(__lex__Betrag_EUR)", "xsd:integer"]


def test_two_columns_with_the_same_simplified_name_are_rejected():
    df = _minimal_df()
    df["a:b"] = ["x", "y"]
    df["a_b"] = ["x", "y"]
    with pytest.raises(MappingError, match="'a:b' and 'a_b'"):
        generate_default_mapping(df)


def test_a_custom_base_keeps_the_vocabulary_fixed():
    document = generate_default_mapping(_minimal_df(), base="http://uni.example/kg/")
    assert document["prefixes"]["base"] == "http://uni.example/kg/"
    assert document["prefixes"]["attr"] == "http://uni.example/kg/attribute/"
    assert document["prefixes"]["elkg"] == "http://example.org/elkg/vocab#"


def test_a_base_without_terminator_is_rejected_with_a_hint():
    with pytest.raises(MappingError, match=r"must end with '/' or '#'"):
        generate_default_mapping(_minimal_df(), base="http://uni.example/kg")


# ---------------------------------------------------------------------------
# Building blocks and presets
# ---------------------------------------------------------------------------
def test_full_is_the_default_preset(standard_log_df):
    df = _preset_df(standard_log_df)
    assert (
        generate_default_mapping(df)
        == generate_default_mapping(df, variant="full")
        == generate_default_mapping(df, options=GraphOptions.preset("full"))
    )


def test_variant_and_options_are_mutually_exclusive(standard_log_df):
    with pytest.raises(MappingError, match="either options or variant"):
        generate_default_mapping(standard_log_df, variant="full", options=GraphOptions())


def test_minimal_is_the_control_flow_core_with_attribute_nodes(standard_log_df):
    document = generate_default_mapping(_preset_df(standard_log_df), variant="minimal")
    assert set(document["mappings"]) == {
        "case",
        "activity",
        "attribute_lifecycle_transition",
        "value_lifecycle_transition",
        "attribute_amount",
        "value_amount",
        "event",
        "directly_follows",
        "activity_directly_follows",
    }
    event = _po(document, "event")
    assert "elkg:hasCase" not in event
    # Each literal form has its own name, so no property changes range with the options.
    assert event["elkg:timestampValue"] == ["$(__lex__time_timestamp)", "xsd:dateTime"]
    assert event["elkg:resourceValue"] == ["$(org_resource)", "xsd:string"]
    assert "elkg:hasTimestamp" not in event and "elkg:hasResource" not in event
    # Attributes keep the generic form; only their chains are gone.
    assert len(_objects(document, "event", "elkg:hasAttributeValue")) == 2
    assert not any(predicate.startswith("attr:") for predicate in event)


def test_standard_drops_only_the_timestamp_level(standard_log_df):
    df = _preset_df(standard_log_df)
    standard = generate_default_mapping(df, variant="standard")
    full = generate_default_mapping(df, variant="full")
    assert set(full["mappings"]) - set(standard["mappings"]) == {
        "timestamp",
        "timestamp_directly_follows",
    }
    event = _po(standard, "event")
    assert event["elkg:timestampValue"] == ["$(__lex__time_timestamp)", "xsd:dateTime"]
    assert event["elkg:hasResource"] == ["base:resource/$(org_resource)~iri"]


def test_presets_are_strictly_nested(standard_log_df):
    df = _preset_df(standard_log_df)
    names = [set(generate_default_mapping(df, variant=v)["mappings"]) for v in GRAPH_VARIANTS]
    assert names[0] < names[1] < names[2]


def test_every_preset_covers_the_same_columns(standard_log_df):
    # A sparser preset demotes nodes to literals or drops chains; it never drops data.
    df = _preset_df(standard_log_df)

    def source_columns(variant: str) -> set[str]:
        columns = set()
        for name in referenced_columns(generate_default_mapping(df, variant=variant)):
            for prefix in DERIVED_PREFIXES:
                if name.startswith(prefix):
                    name = name[len(prefix) :]
            if not name.startswith("__"):
                columns.add(name)
        return columns

    covered = [source_columns(v) for v in GRAPH_VARIANTS]
    expected = {"case_concept_name", "concept_name", "time_timestamp", "org_resource", "lifecycle_transition", "amount"}
    assert covered[0] == covered[1] == covered[2] == expected


def test_an_unknown_variant_is_rejected_with_the_allowed_list():
    with pytest.raises(MappingError, match=r"unknown graph variant 'M'"):
        generate_default_mapping(_minimal_df(), variant="M")


#: Each switch, turned down from the full preset: the mappings that vanish and
#: the predicates the event gains or loses. Every entry names exactly its part.
_SWITCHES = [
    (dict(event_chain=False), {"directly_follows"}, set(), set()),
    (dict(activity="node"), {"activity_directly_follows"}, set(), set()),
    (dict(activity="event"), {"activity_directly_follows"}, set(), set()),
    (dict(activity="literal"), {"activity", "activity_directly_follows"}, {"elkg:activityValue"}, {"elkg:hasActivity"}),
    (dict(case_back_edge=False), set(), set(), {"elkg:hasCase"}),
    (dict(case_order=False), {"case_follows"}, set(), set()),
    (dict(resource="node"), {"resource_directly_follows"}, set(), set()),
    (dict(resource="event"), {"resource_directly_follows"}, set(), set()),
    (dict(resource="literal"), {"resource", "resource_directly_follows"}, {"elkg:resourceValue"}, {"elkg:hasResource"}),
    (dict(timestamp="node"), {"timestamp_directly_follows"}, set(), set()),
    (dict(timestamp="event"), {"timestamp_directly_follows"}, set(), set()),
    (dict(timestamp="literal"), {"timestamp", "timestamp_directly_follows"}, {"elkg:timestampValue"}, {"elkg:hasTimestamp"}),
    (
        dict(attributes="node"),
        {"value_lifecycle_transition_directly_follows", "value_amount_directly_follows"},
        set(),
        set(),
    ),
    (
        dict(attributes="event"),
        {"value_lifecycle_transition_directly_follows", "value_amount_directly_follows"},
        set(),
        set(),
    ),
    (
        dict(attributes="literal"),
        {
            "attribute_lifecycle_transition",
            "value_lifecycle_transition",
            "value_lifecycle_transition_directly_follows",
            "attribute_amount",
            "value_amount",
            "value_amount_directly_follows",
        },
        {"attr:lifecycle%3Atransition", "attr:amount"},
        {"elkg:hasAttributeValue"},
    ),
]


@pytest.mark.parametrize("changes, gone, gained, lost", _SWITCHES, ids=[str(s[0]) for s in _SWITCHES])
def test_each_switch_removes_exactly_its_part(standard_log_df, changes, gone, gained, lost):
    df = _preset_df(standard_log_df)
    full = generate_default_mapping(df)
    changed = generate_default_mapping(df, options=GraphOptions().override(**changes))
    assert set(full["mappings"]) - set(changed["mappings"]) == gone
    assert set(changed["mappings"]) <= set(full["mappings"])
    full_event, changed_event = set(_po(full, "event")), set(_po(changed, "event"))
    assert changed_event - full_event == gained
    assert full_event - changed_event == lost


def test_the_literal_level_keeps_case_attributes_as_literals_too(standard_log_df):
    df = _preset_df(standard_log_df)
    df["case:AMOUNT_REQ"] = ["10000"] * 5
    document = generate_default_mapping(df, options=GraphOptions(attributes="literal"))
    assert _po(document, "case")["attr:AMOUNT_REQ"] == ["$(__lex__case_AMOUNT_REQ)", "xsd:integer"]
    assert not any(name.startswith(("attribute_", "value_")) for name in document["mappings"])


# ---------------------------------------------------------------------------
# Opt-in thresholds
# ---------------------------------------------------------------------------
def test_thresholds_are_off_by_default():
    document = generate_default_mapping(_log_with("surrogate", [f"id-{i}" for i in range(30)]))
    assert "value_surrogate" in document["mappings"]
    assert "value_surrogate_directly_follows" in document["mappings"]


def test_max_value_cardinality_demotes_a_surrogate_key_to_a_literal():
    df = _log_with("surrogate", [f"id-{i}" for i in range(30)])
    document = generate_default_mapping(df, max_value_cardinality=10)
    assert "value_surrogate" not in document["mappings"]
    assert "value_surrogate_directly_follows" not in document["mappings"]
    # The column is not dropped; it stays as a literal on the event.
    assert _po(document, "event")["attr:surrogate"] == ["$(surrogate)", "xsd:string"]


def test_max_value_length_demotes_a_free_text_column():
    df = _log_with("comment", ["x" * 200, "y" * 200] * 5)
    document = generate_default_mapping(df, max_value_length=80)
    assert "value_comment" not in document["mappings"]
    assert "attr:comment" in _po(document, "event")


def test_a_column_below_both_limits_stays_a_node():
    df = _log_with("status", ["open", "done"] * 5)
    document = generate_default_mapping(df, max_value_cardinality=10, max_value_length=80)
    assert "value_status" in document["mappings"]


def test_thresholds_apply_to_case_attributes_too():
    df = _log_with("status", ["open", "done"] * 5)
    df["case:REG_DATE"] = pd.to_datetime(["2024-01-01"] * 10)
    df["case:token"] = [f"t{i}" for i in range(10)]  # unique per row, so above the limit
    document = generate_default_mapping(df, max_value_cardinality=5)
    assert "value_case_REG_DATE" in document["mappings"]
    assert "value_case_token" not in document["mappings"]
    assert _po(document, "case")["attr:token"] == ["$(case_token)", "xsd:string"]


# ---------------------------------------------------------------------------
# Declared datatypes
# ---------------------------------------------------------------------------
def test_every_literal_declares_its_type():
    document = generate_default_mapping(_minimal_df())
    for mapping in document["mappings"].values():
        for entry in mapping["po"]:
            if not str(entry[1]).endswith("~iri") and entry[0] != "a":
                assert len(entry) == 3 and entry[2].startswith("xsd:"), entry


def _case_value(df: pd.DataFrame, column: str) -> list:
    """The ``elkg:value`` entry of a trace attribute's value node."""
    return _po(generate_default_mapping(df), f"value_case_{column}")["elkg:value"]


def test_numerals_kept_as_text_are_typed_as_numbers():
    df = _minimal_df()
    df["case:AMOUNT_REQ"] = ["6000", "125"]
    assert _case_value(df, "AMOUNT_REQ") == ["$(__lex__case_AMOUNT_REQ)", "xsd:integer"]


def test_decimal_text_becomes_decimal_not_integer():
    df = _minimal_df()
    df["case:betrag"] = ["60.50", "125.00"]
    assert _case_value(df, "betrag")[1] == "xsd:decimal"


def test_identifiers_with_leading_zeros_stay_text():
    df = _minimal_df()
    df["case:kostenstelle"] = ["007", "042"]
    assert _case_value(df, "kostenstelle") == ["$(case_kostenstelle)", "xsd:string"]


def test_one_non_numeric_value_keeps_the_whole_column_text():
    df = _minimal_df()
    df["case:menge"] = ["6000", "unbekannt"]
    assert _case_value(df, "menge")[1] == "xsd:string"


def test_dates_kept_as_text_are_typed_as_dates():
    # what a CSV holds where an XES has a typed <date>
    df = _minimal_df()
    df["case:REG_DATE"] = ["2011-10-01 00:38:44.546000+00:00", "2011-10-02 08:00:00+00:00"]
    assert _case_value(df, "REG_DATE") == ["$(__lex__case_REG_DATE)", "xsd:dateTime"]


def test_a_date_whose_order_the_column_cannot_prove_stays_text():
    df = _minimal_df()
    df["case:termin"] = ["05.01.2024", "03.02.2024"]
    assert _case_value(df, "termin") == ["$(case_termin)", "xsd:string"]


def test_the_datatype_never_changes_the_structure():
    """The XSD type is a lexical question: a numeric text column and a number
    column get the same nodes and chains as a text column."""
    for values in (["1", "2", "1"], [1, 2, 1], ["a", "b", "a"], ["2024-03-04", "2024-03-05", "2024-03-04"]):
        document = generate_default_mapping(_log_with("prio", values))
        assert "value_prio_directly_follows" in document["mappings"]
    document = generate_default_mapping(_log_with("prio", ["1", "2", "1"]))
    assert _po(document, "value_prio")["elkg:value"] == ["$(__lex__prio)", "xsd:integer"]


def test_a_numeric_case_id_is_still_a_string_label():
    df = _minimal_df()
    df[CASE_COLUMN] = ["211065", "211065"]
    assert _po(generate_default_mapping(df), "case")["rdfs:label"] == [
        "$(case_concept_name)",
        "xsd:string",
    ]


# ---------------------------------------------------------------------------
# Reading, writing, checking
# ---------------------------------------------------------------------------
_CUSTOM = GraphOptions(event_chain=False, resource="node", timestamp="literal", attributes="node")


def test_every_preset_and_a_custom_mix_round_trip_through_yaml(stress_log_df):
    documents = [generate_default_mapping(stress_log_df, variant=v) for v in GRAPH_VARIANTS]
    documents.append(generate_default_mapping(stress_log_df, options=_CUSTOM))
    for document in documents:
        assert load_yarrrml(dump_yarrrml(document)) == document


def test_the_dump_reads_like_hand_written_yarrrml(standard_log_df):
    text = dump_yarrrml(generate_default_mapping(standard_log_df))
    assert text.startswith("# ELKG mapping in YARRRML")
    assert "- [a, elkg:Case]" in text
    assert "- [elkg:hasCase, base:case/$(case_concept_name)~iri]" in text


def test_a_mapping_can_be_loaded_from_a_file(tmp_path, standard_log_df):
    path = tmp_path / "mapping.yml"
    path.write_text(dump_yarrrml(generate_default_mapping(standard_log_df)), encoding="utf-8")
    assert load_yarrrml(str(path)) == generate_default_mapping(standard_log_df)


@pytest.mark.parametrize("text", ["mappings: [unclosed\n", "- just\n- a list\n"])
def test_text_that_is_no_mapping_document_is_rejected(text):
    with pytest.raises(MappingError):
        load_yarrrml(text)


def test_references_are_listed_in_document_order():
    document = {
        "mappings": {
            "a": {"s": "base:x/$(one)/$(two)", "po": [["p", "$(__lex__three)", "xsd:integer"]]},
            "b": {"s": "base:y/$(one)"},
        }
    }
    assert referenced_columns(document) == ["one", "two", "__lex__three"]


def test_the_generated_mapping_passes_its_own_check(stress_log_df):
    for variant in GRAPH_VARIANTS:
        check_document(generate_default_mapping(stress_log_df, variant=variant), stress_log_df)
    check_document(generate_default_mapping(stress_log_df, options=_CUSTOM), stress_log_df)


def _checked(standard_log_df, change) -> None:
    document = generate_default_mapping(standard_log_df)
    change(document)
    check_document(document, standard_log_df)


def test_the_check_rejects_targets(standard_log_df):
    with pytest.raises(MappingError, match="targets"):
        _checked(standard_log_df, lambda d: d.update(targets={"out": {"access": "g.ttl"}}))


def test_the_check_wants_exactly_one_source(standard_log_df):
    with pytest.raises(MappingError, match="exactly one source"):
        _checked(standard_log_df, lambda d: d["sources"].update(other={"access": "x.csv"}))


def test_the_check_rejects_a_mapping_on_another_source(standard_log_df):
    with pytest.raises(MappingError, match="'case' reads a source other than 'log'"):
        _checked(standard_log_df, lambda d: d["mappings"]["case"].update(sources="elsewhere"))


def test_the_check_names_unknown_columns_and_accepts_derived_ones(standard_log_df):
    def add(entry):
        return lambda d: d["mappings"]["activity"]["po"].append(entry)

    _checked(standard_log_df, add(["ex:p", "base:x/$(__next__org_resource)~iri"]))
    with pytest.raises(MappingError, match="'amount'"):
        _checked(standard_log_df, add(["ex:p", "$(amount)", "xsd:string"]))
    with pytest.raises(MappingError, match="'__next__nope'"):
        _checked(standard_log_df, add(["ex:p", "base:x/$(__next__nope)~iri"]))


def test_a_resource_literal_is_text_even_when_it_looks_like_a_number():
    """BPI 2012 writes its resources as numbers ("112"); a resource id is an
    identifier, so the literal form stays xsd:string like the node's label."""
    df = _log_with(RESOURCE_COLUMN, ["112", "10862"])
    document = generate_default_mapping(df, options=GraphOptions(resource="literal"))
    assert _po(document, "event")["elkg:resourceValue"] == ["$(org_resource)", "xsd:string"]
    node = generate_default_mapping(df, options=GraphOptions(resource="node"))
    assert _po(node, "resource")["rdfs:label"] == ["$(org_resource)", "xsd:string"]


#: A node per event: the kind, its mapping and the predicate the event reaches it by.
_EVENT_FORMS = [
    ("activity", "activity", "elkg:hasActivity"),
    ("resource", "resource", "elkg:hasResource"),
    ("timestamp", "timestamp", "elkg:hasTimestamp"),
]


@pytest.mark.parametrize("field, mapping, predicate", _EVENT_FORMS)
def test_a_node_per_event_sits_below_its_event(standard_log_df, field, mapping, predicate):
    """Same class, same literal, same predicate as the shared node; only the
    subject is the event's own, and the chain on that level is gone."""
    df = _preset_df(standard_log_df)
    shared = generate_default_mapping(df)
    own = generate_default_mapping(df, options=GraphOptions().override(**{field: "event"}))
    column = {"activity": "concept_name", "resource": "org_resource", "timestamp": "time_timestamp"}[field]
    path = f"base:event/$(case_concept_name)/$(__seq_of__{column})/{mapping}"
    assert own["mappings"][mapping]["s"] == path
    assert own["mappings"][mapping]["po"] == shared["mappings"][mapping]["po"]
    assert _po(own, "event")[predicate] == [path + "~iri"]
    assert f"{mapping}_directly_follows" not in own["mappings"]


def test_attribute_values_per_event_and_per_case(standard_log_df):
    """Event columns get a value node per event, case columns one per case;
    each still names its column, and no column predicate appears."""
    df = _preset_df(standard_log_df).assign(**{"case:region": ["north"] * 3 + ["south"] * 2})
    document = generate_default_mapping(df, options=GraphOptions(attributes="event"))
    event_path = "base:event/$(case_concept_name)/$(__seq_of__lifecycle_transition)/value/lifecycle_transition"
    case_path = "base:case/$(__case_of__case_region)/value/case_region"
    assert document["mappings"]["value_lifecycle_transition"]["s"] == event_path
    assert document["mappings"]["value_case_region"]["s"] == case_path
    assert event_path + "~iri" in _objects(document, "event", "elkg:hasAttributeValue")
    assert case_path + "~iri" in _objects(document, "case", "elkg:hasAttributeValue")
    assert _po(document, "value_case_region")["elkg:attributeType"] == ["base:attribute/region~iri"]
    assert not any(name.endswith("_directly_follows") and name.startswith("value_")
                   for name in document["mappings"])
    for mapping in ("event", "case"):
        assert not any(predicate.startswith("attr:") for predicate in _po(document, mapping))


def test_the_size_thresholds_leave_a_node_per_event_alone():
    """A value node per event does not put the value into its IRI, so neither
    a long value nor a near-unique column is a reason to make it a literal."""
    df = _log_with("surrogate", [f"id-{i}" for i in range(30)])
    document = generate_default_mapping(
        df, options=GraphOptions(attributes="event"), max_value_cardinality=10, max_value_length=2
    )
    assert "value_surrogate" in document["mappings"]
    assert "attr:surrogate" not in _po(document, "event")


def test_the_presets_keep_their_shared_nodes(standard_log_df):
    """No preset changes with the new form: every node path is a shared one."""
    df = _preset_df(standard_log_df)
    for variant in ("minimal", "standard", "full"):
        document = generate_default_mapping(df, variant=variant)
        subjects = [m["s"] for m in document["mappings"].values()]
        assert not any("/$(__seq__)/" in s for s in subjects)


def _log_with_a_chain_named_column() -> pd.DataFrame:
    df = _log_with("x", ["p", "q", "p"])
    df["x_directly_follows"] = ["u", "v", "u"]
    return df


def test_a_column_named_like_a_chain_keeps_its_values():
    # The chain of column x is called value_x_directly_follows, and so are
    # the values of a column x_directly_follows. Neither may replace the other.
    doc = generate_default_mapping(_log_with_a_chain_named_column(), variant="full")
    mappings = doc["mappings"]
    values = mappings["value_x_directly_follows"]
    assert "elkg:AttributeValue" in str(values) and "elkg:directlyFollows" not in str(values)
    chain = mappings["value_x_directly_follows_2"]
    assert "elkg:directlyFollows" in str(chain) and "__next__x" in str(chain)
    # Both columns have their values and their chain.
    assert sum("elkg:AttributeValue" in str(m) for m in mappings.values()) == 2
    chains = [k for k, m in mappings.items() if "elkg:directlyFollows" in str(m) and k.startswith("value_")]
    assert sorted(chains) == [
        "value_x_directly_follows_2",
        "value_x_directly_follows_directly_follows",
    ]


@pytest.mark.rml
def test_a_column_named_like_a_chain_reaches_the_graph(mapped):
    from rdflib import Namespace
    from rdflib.namespace import RDF

    elkg = Namespace("http://example.org/elkg/vocab#")
    df = _log_with_a_chain_named_column()
    graph = mapped(df, generate_default_mapping(df, variant="full")).graph
    nodes = set(graph.subjects(RDF.type, elkg.AttributeValue))
    # p, q for x and u, v for x_directly_follows, each with its type and value
    assert len(nodes) == 4
    assert all((node, elkg.attributeType, None) in graph for node in nodes)
    # Each column's chain links its own values: p → q → p and u → v → u.
    between = [(s, o) for s, o in graph.subject_objects(elkg.directlyFollows) if s in nodes]
    assert len(between) == 4 and all(o in nodes for _, o in between)
