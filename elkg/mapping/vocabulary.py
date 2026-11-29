"""The ELKG vocabulary's IRIs, as constants Python cannot misspell.

The vocabulary itself is ``vocab.ttl`` next to this module, with the classes,
properties and their meanings; this file only mirrors the names, and a test
fails if the two drift apart. Also holds the default base IRI for instance data
and the prefixes every graph is bound to.
"""

from __future__ import annotations

from pathlib import Path

from rdflib import URIRef
from rdflib.namespace import PROV, RDF, RDFS, XSD, DefinedNamespace, Namespace

#: Base IRI for instance data (case/..., event/...); set per mapping.
DEFAULT_BASE = "http://example.org/elkg/"

#: Fixed namespace of the ELKG vocabulary (classes and properties below).
DEFAULT_VOCAB = "http://example.org/elkg/vocab#"

#: The T-Box as a Turtle file. It may be written *beside* an export, never
#: *into* one: owl:Class and rdfs:domain would become nodes with hundreds of
#: thousands of incoming edges and skew every random walk.
VOCAB_PATH = Path(__file__).with_name("vocab.ttl")


class ELKG(DefinedNamespace):
    """The ELKG classes and properties as an rdflib namespace.

    ``_fail = True``: an unknown term raises instead of quietly becoming a
    URIRef, so a removed name surfaces as an error, not as a wrong graph.
    """

    _NS = Namespace(DEFAULT_VOCAB)
    _fail = True

    # Classes
    Event: URIRef  # a single recorded event (one row of the event log)
    Case: URIRef  # a process instance / trace
    Activity: URIRef  # an activity class shared by events
    Resource: URIRef  # an executing resource (person, system, ...)
    Timestamp: URIRef  # a timestamp value node (typed literal via elkg:value)
    Attribute: URIRef  # the *type* of a dataset attribute, i.e. one column
    AttributeValue: URIRef  # one value of an attribute, as a node

    # Structure
    hasCase: URIRef  # event -> its case
    contains: URIRef  # case -> its events (inverse of hasCase)

    # Node form / literal form of the same fact, never the same name for both
    hasActivity: URIRef  # event -> its activity node
    activityValue: URIRef  # event -> the activity as a plain literal
    hasResource: URIRef  # event -> executing resource node
    resourceValue: URIRef  # event -> the resource as a plain literal
    hasTimestamp: URIRef  # event -> its timestamp node
    timestampValue: URIRef  # event -> the time as an xsd:dateTime literal

    # Dataset attributes, generically (no term is minted per column)
    hasAttributeValue: URIRef  # event or case -> one of its attribute-value nodes
    attributeType: URIRef  # attribute value -> the attribute it is a value of
    value: URIRef  # timestamp/attribute-value node -> its literal

    # Order
    directlyFollows: URIRef  # next-in-case relation on every node level
    caseFollows: URIRef  # case -> the next case by start time (inter-case order)


#: Prefixes bound on every graph the tool builds, so exports stay readable.
DEFAULT_PREFIXES: dict[str, str] = {
    "rdf": str(RDF),
    "rdfs": str(RDFS),
    "xsd": str(XSD),
    "prov": str(PROV),
    "elkg": DEFAULT_VOCAB,
}
