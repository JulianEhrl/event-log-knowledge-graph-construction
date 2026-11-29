"""Tests for the building blocks of a graph and their presets."""

from __future__ import annotations

import pytest

from elkg.mapping import (
    ATTRIBUTE_LEVELS,
    DEFAULT_OPTIONS,
    GRAPH_VARIANTS,
    LEVELS,
    PRESETS,
    GraphOptions,
)
from elkg.mapping.model import MappingError


def test_the_presets_are_the_former_detail_levels():
    assert list(PRESETS) == list(GRAPH_VARIANTS) == ["minimal", "standard", "full"]
    assert PRESETS["minimal"] == GraphOptions(
        event_chain=True,
        activity="chain",
        case_back_edge=False,
        case_order=False,
        resource="literal",
        timestamp="literal",
        attributes="node",  # the generic form even here; only the chains go
    )
    assert PRESETS["standard"] == GraphOptions(timestamp="literal")
    assert PRESETS["full"] == GraphOptions()


def test_full_is_the_default():
    assert DEFAULT_OPTIONS == PRESETS["full"] == GraphOptions()


@pytest.mark.parametrize("name", GRAPH_VARIANTS)
def test_a_preset_knows_its_name(name):
    assert GraphOptions.preset(name).preset_name() == name
    assert GraphOptions.preset(name).describe() == name


def test_a_custom_mix_has_no_preset_name_but_a_full_description():
    options = GraphOptions.preset("standard").override(timestamp="node", case_order=False)
    assert options.preset_name() is None
    assert options.describe() == (
        "custom(event_chain=on, case_back_edge=on, case_order=off, chains_across_cases=off, "
        "activity=chain, resource=chain, timestamp=node, attributes=chain)"
    )


def test_override_skips_unset_values():
    base = GraphOptions.preset("minimal")
    assert base.override(resource=None, timestamp=None, event_chain=None) == base
    assert base.override(resource="chain").resource == "chain"
    assert base.override(resource="chain").timestamp == "literal"


def test_an_unknown_preset_is_rejected_with_the_allowed_list():
    with pytest.raises(MappingError, match=r"unknown graph variant 'M'.*minimal, standard, full"):
        GraphOptions.preset("M")


@pytest.mark.parametrize("field", ["resource", "timestamp"])
def test_a_level_must_be_one_of_the_five_forms(field):
    with pytest.raises(MappingError, match=f"{field} must be one of literal, node, chain, event, event_chain"):
        GraphOptions(**{field: "nodes"})
    for level in LEVELS:
        GraphOptions(**{field: level})


def test_attributes_have_no_chain_between_nodes_per_event():
    """One more edge per event and column would inflate wide logs."""
    assert ATTRIBUTE_LEVELS == ("literal", "node", "chain", "event")
    with pytest.raises(MappingError, match="attributes must be one of literal, node, chain, event,"):
        GraphOptions(attributes="event_chain")
    for level in ATTRIBUTE_LEVELS:
        GraphOptions(attributes=level)


def test_the_activity_takes_every_form_the_resource_takes():
    """One rule for activity, resource and timestamp: literal, node, chain,
    node per event, without or with chain."""
    for level in LEVELS:
        GraphOptions(activity=level)
    with pytest.raises(MappingError, match="activity must be one of literal, node, chain, event, event_chain"):
        GraphOptions(activity="nodes")


def test_no_preset_uses_a_node_per_event():
    for options in PRESETS.values():
        assert "event" not in (options.activity, options.resource, options.timestamp, options.attributes)


def test_a_switch_must_be_a_bool():
    with pytest.raises(MappingError, match="case_order must be True or False"):
        GraphOptions(case_order="yes")


def test_options_are_immutable_and_hashable():
    options = GraphOptions()
    with pytest.raises(Exception):
        options.resource = "node"  # type: ignore[misc]
    assert len({options, GraphOptions(), GraphOptions(resource="node")}) == 2
