"""The building blocks of a graph, and the presets that combine them.

A graph is assembled from switches rather than picked from a fixed list: four
on/off switches for edge sets and, for each kind of value an event carries, one
of up to five forms. Three presets, i.e. named :class:`GraphOptions` values,
fill the switches in one go. Every combination is a valid graph; the presets
are only starting points.

The forms of a value level:

``literal``
    The value stays a typed literal on the event (``elkg:activityValue``,
    ``elkg:resourceValue``, ``elkg:timestampValue``, ``attr:<column>``).
    Cheapest; no node, no chain. For the activity this means no process map.
``node``
    Equal values share one node (``elkg:Resource``, ``elkg:Timestamp``,
    ``elkg:AttributeValue``) but the level gets no directly-follows chain.
``chain``
    The shared node plus the per-case directly-follows chain on that level.
``event``
    One node per event, holding the event's value, of the same class and
    reached by the same predicate as the shared node. A link to the shared
    node would only be a detour to the ``node`` form, so there is none.
``event_chain``
    The node per event plus the per-case directly-follows chain between these
    nodes: the node of an event's value to the node of the next event that has
    one. It runs parallel to the event chain, but lets a consumer walk from
    activity to activity without passing the events. Only for the activity,
    the resource and the timestamp (:data:`LEVELS`): for attributes it would be
    one more edge per event and column, which inflates wide logs.

Attribute columns on the case level have no order within a case, so for them
``chain`` behaves like ``node``, and ``event`` means one node per case.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, fields
from typing import Literal, Optional

from .model import MappingError

#: The form a value level takes in the graph.
Level = Literal["literal", "node", "chain", "event", "event_chain"]

#: The forms of the activity, the resource and the timestamp: the shared ones
#: in ascending order of what they add, then the node per event, without and
#: with chain.
LEVELS: tuple[str, ...] = ("literal", "node", "chain", "event", "event_chain")

#: The forms of the attributes: no chain between nodes per event.
ATTRIBUTE_LEVELS: tuple[str, ...] = ("literal", "node", "chain", "event")


def per_event(level: str) -> bool:
    """Whether the form gives every event a node of its own."""
    return level in ("event", "event_chain")


def chained(level: str) -> bool:
    """Whether the form has a directly-follows chain."""
    return level in ("chain", "event_chain")

#: Names of the presets, from the sparsest to the densest structure.
GRAPH_VARIANTS: tuple[str, ...] = ("minimal", "standard", "full")

#: The preset a caller gets when it does not ask for one.
DEFAULT_VARIANT = "full"


@dataclass(frozen=True)
class GraphOptions:
    """Which building blocks a generated graph contains."""

    #: ``event → elkg:directlyFollows → next event`` within the case.
    event_chain: bool = True
    #: ``event → elkg:hasCase → case``, the inverse of ``elkg:contains``.
    case_back_edge: bool = True
    #: ``case → elkg:caseFollows → the case that starts next``.
    case_order: bool = True
    #: Every directlyFollows chain goes on past the last event of a case, to
    #: the first event of the case that starts next (same order as caseFollows).
    chains_across_cases: bool = False
    #: The activity: literal on the event, shared node, shared node with chain
    #: (the process map), or one node per event, without or with chain.
    activity: Level = "chain"
    #: The executing resource: literal on the event, node, node with chain, or
    #: one node per event, without or with chain.
    resource: Level = "chain"
    #: The timestamp, in the same five forms.
    timestamp: Level = "chain"
    #: Every included attribute column, on the event and on the case.
    attributes: Level = "chain"

    def __post_init__(self) -> None:
        """Reject a switch that is not a bool and a form outside its list of levels."""
        for name in ("event_chain", "case_back_edge", "case_order", "chains_across_cases"):
            value = getattr(self, name)
            if not isinstance(value, bool):
                raise MappingError(f"{name} must be True or False, got {value!r}")
        for name, allowed in (
            ("activity", LEVELS),
            ("resource", LEVELS),
            ("timestamp", LEVELS),
            ("attributes", ATTRIBUTE_LEVELS),
        ):
            value = getattr(self, name)
            if value not in allowed:
                raise MappingError(f"{name} must be one of {', '.join(allowed)}, got {value!r}")

    @classmethod
    def preset(cls, name: str) -> "GraphOptions":
        """The options behind a preset name.

        :raises MappingError: on an unknown name, listing the known ones.
        """
        try:
            return PRESETS[name]
        except KeyError:
            raise MappingError(
                f"unknown graph variant {name!r}, expected one of "
                f"{', '.join(GRAPH_VARIANTS)}"
            ) from None

    def preset_name(self) -> Optional[str]:
        """The preset these options are equal to, or ``None`` for a custom mix."""
        for name, options in PRESETS.items():
            if options == self:
                return name
        return None

    def describe(self) -> str:
        """A stable one-line description: the preset name, or every switch.

        Goes into the provenance and into log lines, so it must not depend on
        anything but the values.
        """
        name = self.preset_name()
        if name is not None:
            return name
        parts = []
        for field in fields(self):
            value = getattr(self, field.name)
            parts.append(f"{field.name}={('on' if value else 'off') if isinstance(value, bool) else value}")
        return "custom(" + ", ".join(parts) + ")"

    def override(self, **changes) -> "GraphOptions":
        """A copy with the given switches changed; ``None`` means unchanged.

        Lets a command line say "the standard preset, but timestamps as nodes"
        without spelling out every switch.
        """
        return dataclasses.replace(
            self, **{name: value for name, value in changes.items() if value is not None}
        )


#: The presets. None of them uses the node per event; it is opt-in.
PRESETS: dict[str, GraphOptions] = {
    "minimal": GraphOptions(
        case_back_edge=False,
        case_order=False,
        resource="literal",
        timestamp="literal",
        attributes="node",
    ),
    "standard": GraphOptions(timestamp="literal"),
    "full": GraphOptions(),
}

#: The options a caller gets when it does not ask for any.
DEFAULT_OPTIONS = PRESETS[DEFAULT_VARIANT]
