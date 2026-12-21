"""Date values for nodes that stand for a date, read from their labels.

A node standing for a date (an instant, a day, a month, a year) must say which
date it is with a typed ISO 8601 literal: a label alone is text no query can
compare or order. The render is told so; this pass makes it hold in code. A
node is taken to stand for a date when it is the object of a temporal property,
is typed with an OWL-Time class, or carries a label that is a whole calendar
date or month. When its label parses as a date and it carries no date-typed
literal, the parsed value is added: through the one catalog property whose
domain fits the node and whose range is the value's datatype, else OWL-Time's
``inXSD*`` property for a ``time:Instant``, else ``rdf:value``. Nothing is
removed, and a label that does not parse is left as it is. Month names are
read in English.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date, datetime

from rdflib import RDF, RDFS, BNode, Literal, URIRef
from rdflib.namespace import TIME, XSD
from rdflib.term import Node

from ontocast.onto.model import FactsGateRepairKind, GraphRepairRecord
from ontocast.onto.property_sides import side_classes, sides_by_property
from ontocast.onto.rdfgraph import RDFGraph
from ontocast.onto.scaffolding import FactScope
from ontocast.onto.well_known import (
    well_known_datatype_ranges,
    well_known_temporal_properties,
)
from ontocast.onto.xsd_lexical import CALENDAR_DATATYPES, is_valid_temporal_lexical
from ontocast.tool.facts_validation.terms import superclass_closure
from ontocast.tool.llm import record_active_count
from ontocast.util.numeric_inventory import stated_number_spans

#: Datatypes that state a date or a time; a node holding one is dated.
DATE_DATATYPES: frozenset[URIRef] = CALENDAR_DATATYPES

#: Properties of the well-known vocabularies whose object is a time.
_TEMPORAL_PROPERTIES: frozenset[URIRef] = frozenset(
    URIRef(iri) for iri in well_known_temporal_properties()
)

#: OWL-Time's value property per datatype, for a node typed ``time:Instant``:
#: the inverse of its published ranges.
_INSTANT_PROPERTY: dict[URIRef, URIRef] = {
    URIRef(datatype): URIRef(prop)
    for prop, datatypes in well_known_datatype_ranges().items()
    if prop.startswith(str(TIME))
    for datatype in datatypes
}

_MONTHS: dict[str, int] = {
    name: number
    for number, names in enumerate(
        (
            ("january", "jan"),
            ("february", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sep", "sept"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ),
        start=1,
    )
    for name in names
}
_MONTH = r"(?P<month>[a-z]+)\.?"
_YEAR = r"(?P<year>\d{4})"
_DAY = r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
_MONTH_YEAR = re.compile(rf"{_MONTH}\s+{_YEAR}")
_DAY_MONTH_YEAR = re.compile(rf"{_DAY}\s+{_MONTH},?\s+{_YEAR}")
_MONTH_DAY_YEAR = re.compile(rf"{_MONTH}\s+{_DAY},?\s+{_YEAR}")
_ISO_YEAR = re.compile(r"\d{4}")
_ISO_YEAR_MONTH = re.compile(r"(\d{4})-(\d{2})")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_ISO_DATE_TIME = re.compile(r"\d{4}-\d{2}-\d{2}t\d{2}:\d{2}.*")


def parse_date_label(label: str, *, allow_year: bool) -> Literal | None:
    """The typed ISO 8601 literal a label names as a whole, or ``None``.

    Reads ISO forms (``2021``, ``2021-06``, ``2021-06-27``, a date-time) and
    English calendar forms (``June 2021``, ``27 June 2021``, ``June 27, 2021``,
    abbreviated months too). The whole label must be the date: ``mid-June
    2021`` or ``summer 2021`` name no single value and give ``None``.

    Args:
        label: The node's label.
        allow_year: Whether a bare four-digit year counts; it is a date only
            where the node's position already says it stands for a time.

    Returns:
        Literal | None: An ``xsd:gYear``, ``xsd:gYearMonth``, ``xsd:date`` or
        ``xsd:dateTime`` literal.
    """
    text = " ".join(label.split()).strip().lower()
    if _ISO_YEAR.fullmatch(text):
        return Literal(text, datatype=XSD.gYear) if allow_year else None
    if match := _ISO_YEAR_MONTH.fullmatch(text):
        if 1 <= int(match.group(2)) <= 12:
            return Literal(text, datatype=XSD.gYearMonth)
        return None
    if _ISO_DATE.fullmatch(text):
        try:
            return Literal(date.fromisoformat(text).isoformat(), datatype=XSD.date)
        except ValueError:
            return None
    if _ISO_DATE_TIME.fullmatch(text):
        try:
            return Literal(
                datetime.fromisoformat(text.upper()).isoformat(),
                datatype=XSD.dateTime,
            )
        except ValueError:
            pass
    if match := _MONTH_YEAR.fullmatch(text):
        month = _MONTHS.get(match.group("month"))
        if month is not None:
            return Literal(
                f"{match.group('year')}-{month:02d}", datatype=XSD.gYearMonth
            )
        return None
    for pattern in (_DAY_MONTH_YEAR, _MONTH_DAY_YEAR):
        if match := pattern.fullmatch(text):
            month = _MONTHS.get(match.group("month"))
            if month is None:
                return None
            try:
                day = date(int(match.group("year")), month, int(match.group("day")))
            except ValueError:
                return None
            return Literal(day.isoformat(), datatype=XSD.date)
    return None


def _temporal_properties(ontology_graph: RDFGraph) -> set[URIRef]:
    """The well-known temporal properties plus the catalog's own.

    A catalog property is temporal when its declared range is an OWL-Time
    class or a date datatype.
    """
    found = set(_TEMPORAL_PROPERTIES)
    for predicate, range_iri in (
        (predicate, range_iri)
        for predicate, values in sides_by_property(ontology_graph, "range").items()
        for range_iri in values
    ):
        if range_iri in DATE_DATATYPES or str(range_iri).startswith(str(TIME)):
            found.add(predicate)
            continue
        if any(
            str(parent).startswith(str(TIME))
            for parent in superclass_closure(range_iri, ontology_graph)
        ):
            found.add(predicate)
    return found


def _temporal_type(
    node: Node,
    graph: RDFGraph,
    ontology_graph: RDFGraph,
) -> tuple[bool, bool]:
    """Whether ``node`` is typed with an OWL-Time class, and with ``time:Instant``."""
    temporal = instant = False
    for type_iri in graph.objects(node, RDF.type):
        if not isinstance(type_iri, URIRef):
            continue
        closure = superclass_closure(type_iri, ontology_graph) | {type_iri}
        if any(str(parent).startswith(str(TIME)) for parent in closure):
            temporal = True
        if TIME.Instant in closure:
            instant = True
    return temporal, instant


def _date_property(
    node: Node, datatype: URIRef, graph: RDFGraph, ontology_graph: RDFGraph
) -> URIRef | None:
    """The one context property that holds a ``datatype`` date of ``node``'s kind.

    A datatype property whose range is ``datatype`` and whose domain is one of
    the node's types or their superclasses. ``None`` when no property, or more
    than one, fits.
    """
    kinds: set[URIRef] = set()
    for type_iri in graph.objects(node, RDF.type):
        if isinstance(type_iri, URIRef):
            kinds |= superclass_closure(type_iri, ontology_graph) | {type_iri}
    fitting = {
        predicate
        for predicate in ontology_graph.subjects(RDFS.range, datatype)
        if isinstance(predicate, URIRef)
        and side_classes(predicate, [ontology_graph], "domain") & kinds
    }
    return next(iter(fitting)) if len(fitting) == 1 else None


def _is_dated(node: Node, graph: RDFGraph) -> bool:
    return any(
        isinstance(obj, Literal) and obj.datatype in DATE_DATATYPES
        for obj in graph.objects(node, None)
    )


def add_date_values(
    graph: RDFGraph,
    ontology_graph: RDFGraph,
    fact_namespaces: Sequence[str],
) -> list[GraphRepairRecord]:
    """Give every undated node that stands for a date the value its label names.

    Args:
        graph: The aggregated facts graph; edited in place.
        ontology_graph: The ontology context the facts were validated against.
        fact_namespaces: Namespaces holding minted instances.

    Returns:
        list[GraphRepairRecord]: One ``date_value_added`` record per node, its
        target the added literal.
    """
    temporal_properties = _temporal_properties(ontology_graph)
    in_position: set[Node] = {
        obj
        for predicate in temporal_properties
        for obj in graph.objects(None, predicate)
        if isinstance(obj, BNode | URIRef)
    }
    instances = set(FactScope.of(graph, fact_namespaces).instances)
    # A structured value under a temporal property is a blank node.
    candidates = instances | {node for node in in_position if isinstance(node, BNode)}
    records: list[GraphRepairRecord] = []
    for node in sorted(candidates, key=str):
        if _is_dated(node, graph):
            continue
        temporal, instant = _temporal_type(node, graph, ontology_graph)
        positioned = node in in_position or temporal
        labels = sorted(
            str(label)
            for label in graph.objects(node, RDFS.label)
            if isinstance(label, Literal)
        )
        value = next(
            (
                parsed
                for label in labels
                if (parsed := parse_date_label(label, allow_year=positioned))
                is not None
            ),
            None,
        )
        if value is None:
            continue
        datatype = URIRef(str(value.datatype))
        predicate = (
            _date_property(node, datatype, graph, ontology_graph)
            or (_INSTANT_PROPERTY.get(datatype) if instant else None)
            or RDF.value
        )
        graph.add((node, predicate, value))
        records.append(
            GraphRepairRecord(
                kind=FactsGateRepairKind.DATE_VALUE_ADDED,
                source=str(node),
                target=f'"{value}"^^<{value.datatype}>',
            )
        )
    return records


_CALENDAR_PARTS = re.compile(r"-?(\d{4,})(?:-(\d{2}))?(?:-(\d{2}))?")


def _calendar_parts(value: Literal) -> tuple[int, list[int]] | None:
    """The year of a valid calendar literal and its other date parts."""
    datatype = URIRef(str(value.datatype)) if value.datatype else None
    if datatype is None or datatype not in CALENDAR_DATATYPES:
        return None
    lexical = str(value).strip()
    if not is_valid_temporal_lexical(lexical, datatype):
        return None
    match = _CALENDAR_PARTS.match(lexical)
    if match is None:
        return None
    year, *rest = match.groups()
    return int(year), [int(part) for part in rest if part is not None]


def drop_unstated_years(graph: RDFGraph, text: str) -> list[GraphRepairRecord]:
    """Remove calendar literals whose year the text does not state.

    A model asked for an ``xsd:date`` of "July 8" may fill in a year the text
    never gives, and the result is a valid date no datatype check rejects.
    The year counts as stated when the text writes its number in digits more
    often than the literal's own month and day account for, so "July 8" does
    not state the year 8. Read from digits only, the test needs no month
    names and holds in any language. Calendar datatypes only (``xsd:date``,
    ``dateTime``, ``gYearMonth``, ``gYear``); the subject's label keeps the
    text.

    Args:
        graph: A rendered facts graph; edited in place.
        text: The text the graph was rendered from.

    Returns:
        list[GraphRepairRecord]: One ``unstated_year_dropped`` record per
        literal removed, its source the subject and its target the literal.
    """
    written: dict[int, int] = {}
    for value, _, _ in stated_number_spans(text):
        if value.isdigit():
            written[int(value)] = written.get(int(value), 0) + 1
    records: list[GraphRepairRecord] = []
    for subject, predicate, obj in sorted(graph, key=str):
        if not isinstance(obj, Literal):
            continue
        parts = _calendar_parts(obj)
        if parts is None:
            continue
        year, others = parts
        if written.get(year, 0) > others.count(year):
            continue
        graph.remove((subject, predicate, obj))
        records.append(
            GraphRepairRecord(
                kind=FactsGateRepairKind.UNSTATED_YEAR_DROPPED,
                source=str(subject),
                target=f'"{obj}"^^<{obj.datatype}>',
            )
        )
    if records:
        record_active_count("repair/unstated_year", len(records))
    return records


__all__ = [
    "DATE_DATATYPES",
    "add_date_values",
    "drop_unstated_years",
    "parse_date_label",
]
