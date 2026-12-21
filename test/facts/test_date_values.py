"""Nodes standing for a date get the typed ISO value their label names."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest
from rdflib import RDF, Literal, URIRef
from rdflib.namespace import TIME, XSD

from ontocast.config import FactsValidationConfig
from ontocast.onto.constants import DEFAULT_IRI
from ontocast.onto.enum import RetrievalMetric
from ontocast.onto.model import FactsGateRepairKind
from ontocast.onto.prefixes import PrefixTable
from ontocast.onto.rdfgraph import RDFGraph
from ontocast.onto.state import AgentState
from ontocast.stategraph.facts_gate import run_facts_gate
from ontocast.tool.facts_validation.date_values import (
    add_date_values,
    drop_unstated_years,
    parse_date_label,
)
from ontocast.toolbox import ToolBox

pytestmark = pytest.mark.unit

CD = f"{DEFAULT_IRI}/"
EX = "https://x.org/schema#"

PREFIXES = f"""
@prefix cd:   <{CD}> .
@prefix ex:   <{EX}> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix sosa: <http://www.w3.org/ns/sosa/> .
@prefix time: <http://www.w3.org/2006/time#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .
"""


def _graph(body: str) -> RDFGraph:
    graph = RDFGraph()
    graph.parse(data=PREFIXES + body, format="turtle")
    return graph


def _cd(name: str) -> URIRef:
    return URIRef(f"{CD}{name}")


@pytest.mark.parametrize(
    ("label", "allow_year", "expected"),
    [
        ("June 2021", False, ("2021-06", XSD.gYearMonth)),
        ("Sept. 2020", False, ("2020-09", XSD.gYearMonth)),
        ("27 June 2021", False, ("2021-06-27", XSD.date)),
        ("June 27th, 2021", False, ("2021-06-27", XSD.date)),
        ("2021-06", False, ("2021-06", XSD.gYearMonth)),
        ("2021-06-27", False, ("2021-06-27", XSD.date)),
        ("2021-06-27T10:30:00", False, ("2021-06-27T10:30:00", XSD.dateTime)),
        ("2021", True, ("2021", XSD.gYear)),
        ("2021", False, None),
        ("mid-June 2021", False, None),
        ("summer 2021", False, None),
        ("31 June 2021", False, None),
        ("2021-13", False, None),
        ("20210627", False, None),
        ("storm front", False, None),
    ],
)
def test_a_label_parses_only_when_it_is_a_whole_date(
    label: str, allow_year: bool, expected: tuple[str, URIRef] | None
) -> None:
    parsed = parse_date_label(label, allow_year=allow_year)

    if expected is None:
        assert parsed is None
    else:
        assert parsed is not None
        assert (str(parsed), parsed.datatype) == expected


def test_a_bare_month_under_a_temporal_property_gets_its_value() -> None:
    graph = _graph(
        """
        cd:obs a sosa:Observation ; rdfs:label "obs" ; sosa:phenomenonTime cd:june_2021 .
        cd:june_2021 a prov:Entity ; rdfs:label "June 2021" .
        """
    )

    records = add_date_values(graph, RDFGraph(), [CD])

    assert (
        _cd("june_2021"),
        RDF.value,
        Literal("2021-06", datatype=XSD.gYearMonth),
    ) in graph
    assert [(r.kind, r.source) for r in records] == [
        (FactsGateRepairKind.DATE_VALUE_ADDED, str(_cd("june_2021")))
    ]


def test_an_instant_takes_the_owl_time_property() -> None:
    graph = _graph('cd:day a time:Instant ; rdfs:label "27 June 2021" .')

    add_date_values(graph, RDFGraph(), [CD])

    assert (
        _cd("day"),
        TIME.inXSDDate,
        Literal("2021-06-27", datatype=XSD.date),
    ) in graph


def test_the_catalog_property_for_a_date_of_that_kind_is_used() -> None:
    """A catalog that says how its kind of thing holds a date is followed."""
    context = _graph(
        """
        ex:Hearing a <http://www.w3.org/2002/07/owl#Class> .
        ex:heldOn a <http://www.w3.org/2002/07/owl#DatatypeProperty> ;
            rdfs:domain ex:Hearing ; rdfs:range xsd:date .
        ex:hearingDate a <http://www.w3.org/2002/07/owl#DatatypeProperty> ;
            rdfs:domain ex:Session ; rdfs:range xsd:date .
        """
    )
    graph = _graph(
        """
        cd:case ex:decidedAt cd:hearing .
        cd:hearing a ex:Hearing ; rdfs:label "3 March 2019" .
        """
    )

    add_date_values(graph, context, [CD])

    assert (
        _cd("hearing"),
        URIRef(f"{EX}heldOn"),
        Literal("2019-03-03", datatype=XSD.date),
    ) in graph


def test_a_bare_year_counts_only_in_a_temporal_position() -> None:
    graph = _graph(
        """
        cd:event a ex:Event ; rdfs:label "event" ; ex:heldIn cd:y2021 .
        cd:y2021 a ex:Year ; rdfs:label "2021" .
        cd:model a ex:Model ; rdfs:label "2021" .
        """
    )
    ontology = _graph(
        """
        ex:heldIn rdfs:range ex:Year .
        ex:Year rdfs:subClassOf time:TemporalEntity .
        """
    )

    add_date_values(graph, ontology, [CD])

    assert (_cd("y2021"), RDF.value, Literal("2021", datatype=XSD.gYear)) in graph
    assert (_cd("model"), RDF.value, None) not in graph


def test_a_blank_value_under_a_temporal_property_is_dated() -> None:
    graph = _graph(
        'cd:obs a sosa:Observation ; rdfs:label "obs" ; '
        'sosa:resultTime [ rdfs:label "March 2020" ] .'
    )

    add_date_values(graph, RDFGraph(), [CD])

    assert (None, RDF.value, Literal("2020-03", datatype=XSD.gYearMonth)) in graph


def test_a_dated_or_unparsed_node_is_left_alone() -> None:
    graph = _graph(
        """
        cd:obs a sosa:Observation ; rdfs:label "obs" ;
            sosa:phenomenonTime cd:dated , cd:season .
        cd:dated a time:Instant ; rdfs:label "June 2021" ;
            time:inXSDgYearMonth "2021-06"^^xsd:gYearMonth .
        cd:season a prov:Entity ; rdfs:label "summer 2021" .
        """
    )
    before = len(graph)

    assert add_date_values(graph, RDFGraph(), [CD]) == []
    assert len(graph) == before


def _fake_tools() -> ToolBox:
    facts_validation = FactsValidationConfig()
    return cast(
        ToolBox,
        SimpleNamespace(
            prefix_table=lambda: PrefixTable({}, {}),
            shapes_catalog=SimpleNamespace(graph=lambda: None),
            shapes_prompt_contract=lambda: ("", (), False),
            shapes_chapter_terms=lambda context_terms: frozenset(),
            ontology_manager=SimpleNamespace(catalog_terms=lambda: set()),
            get_atomic_tools=lambda: SimpleNamespace(value_classes=lambda: frozenset()),
            config=SimpleNamespace(
                get_tool_config=lambda: SimpleNamespace(
                    facts_validation=facts_validation
                )
            ),
        ),
    )


def test_gate_dates_bare_date_nodes_and_counts_them() -> None:
    state = AgentState()
    state.current_domain = "https://x.org"
    state.doc_hid = "1"
    state.aggregated_facts = _graph(
        """
        cd:obs a sosa:Observation ; rdfs:label "obs" ; sosa:phenomenonTime cd:june_2021 .
        cd:june_2021 a prov:Entity ; rdfs:label "June 2021" .
        """
    )

    run_facts_gate(state, RDFGraph(), _fake_tools(), merge_repair=False)

    assert state.retrieval_metrics[RetrievalMetric.FACTS_DATE_VALUES_ADDED] == 1
    assert (
        None,
        RDF.value,
        Literal("2021-06", datatype=XSD.gYearMonth),
    ) in state.aggregated_facts
    assert [
        record.kind
        for record in state.facts_gate_repairs
        if record.kind == FactsGateRepairKind.DATE_VALUE_ADDED
    ] == [FactsGateRepairKind.DATE_VALUE_ADDED]


def _dated(value: str, datatype: URIRef = XSD.date) -> RDFGraph:
    graph = RDFGraph()
    graph.add((_cd("notice"), URIRef(f"{EX}issued"), Literal(value, datatype=datatype)))
    return graph


@pytest.mark.parametrize(
    ("text", "value", "datatype"),
    [
        ("Exhibition bulletin, July 8.", "0008-07-08", XSD.date),
        ("Exhibition bulletin, July 8.", "2026-07-08", XSD.date),
        ("Bulletin of 8 July, issued at noon.", "0008-07-08T12:00:00", XSD.dateTime),
        ("Issued in July.", "2026-07", XSD.gYearMonth),
        ("Issued in summer.", "2026", XSD.gYear),
    ],
)
def test_a_calendar_value_whose_year_the_text_does_not_state_is_dropped(
    text, value, datatype
):
    graph = _dated(value, datatype)

    records = drop_unstated_years(graph, text)

    assert len(graph) == 0
    assert [(r.kind, r.source) for r in records] == [
        (FactsGateRepairKind.UNSTATED_YEAR_DROPPED, str(_cd("notice")))
    ]


@pytest.mark.parametrize(
    ("text", "value", "datatype"),
    [
        ("July 20, 1969: the landing.", "1969-07-20", XSD.date),
        ("Le bulletin du 8 juillet 2024.", "2024-07-08", XSD.date),
        ("Issued 2024-07-08.", "2024-07-08", XSD.date),
        ("Issued in 2024.", "2024", XSD.gYear),
        # A number written twice may be the year once: kept, not guessed.
        ("On July 8 the 8 members met.", "0008-07-08", XSD.date),
    ],
)
def test_a_calendar_value_whose_year_the_text_states_is_kept(text, value, datatype):
    graph = _dated(value, datatype)

    assert drop_unstated_years(graph, text) == []
    assert len(graph) == 1


def test_only_calendar_values_are_judged():
    graph = RDFGraph()
    graph.add(
        (_cd("notice"), URIRef(f"{EX}day"), Literal("--07-08", datatype=XSD.gMonthDay))
    )
    graph.add(
        (_cd("notice"), URIRef(f"{EX}count"), Literal("1969", datatype=XSD.integer))
    )
    graph.add((_cd("notice"), URIRef(f"{EX}note"), Literal("2026-07-08")))

    assert drop_unstated_years(graph, "July 8.") == []
    assert len(graph) == 3
