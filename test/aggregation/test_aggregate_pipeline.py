from typing import cast

import pytest
from rdflib import OWL, RDF, RDFS, Literal, URIRef

from ontocast.onto.constants import DEFAULT_IRI, PROV, SCHEMA
from ontocast.onto.content_unit import ContentUnit, OutputType
from ontocast.onto.rdfgraph import RDFGraph
from ontocast.tool import EmbeddingBasedAggregator
from ontocast.util.hash import render_text_hash
from test.embedding_test_helpers import distinct_encoder, install_fake_encoder

pytestmark = pytest.mark.unit


def make_fact_unit(
    text: str,
    index: int,
    doc_iri: URIRef | str,
    ttl: str,
) -> ContentUnit:
    graph = RDFGraph()
    graph.parse(data=ttl, format="turtle")
    return ContentUnit(
        text=text,
        index=index,
        doc_iri=URIRef(str(doc_iri)),
        graph=graph,
        type=OutputType.FACTS,
    )


def make_ontology_unit(
    text: str,
    index: int,
    doc_iri: URIRef | str,
    ttl: str,
) -> ContentUnit:
    graph = RDFGraph()
    graph.parse(data=ttl, format="turtle")
    return ContentUnit(
        text=text,
        index=index,
        doc_iri=URIRef(str(doc_iri)),
        graph=graph,
        type=OutputType.ONTOLOGIES,
    )


def test_aggregate_graphs_returns_empty_graph_for_no_units() -> None:
    aggregator = EmbeddingBasedAggregator()
    result = aggregator.aggregate_graphs([], ontology_graph=RDFGraph()).graph
    assert len(result) == 0


def test_fact_entities_use_doc_iri_namespace() -> None:
    doc_iri = "https://my-org.io/reports/annual2025"
    ttl = f"""
    @prefix facts: <{DEFAULT_IRI}/> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    facts:Revenue rdf:type facts:FinancialMetric .
    facts:Revenue rdfs:label "Revenue" .
    facts:Revenue facts:amount "42000000" .
    """
    unit = make_fact_unit("Revenue was $42M.", 0, doc_iri, ttl)

    aggregator = EmbeddingBasedAggregator()
    install_fake_encoder(aggregator.clusterer, distinct_encoder())
    result = aggregator.aggregate_graphs([unit], ontology_graph=RDFGraph()).graph
    assert len(result) > 0

    fact_subjects = {
        str(subject)
        for subject, predicate, _ in result
        if isinstance(subject, URIRef)
        and predicate != RDF.type
        and not str(subject).startswith("http://www.w3.org")
        and not str(subject).startswith("https://schema.org")
        and "/stmt/" not in str(subject)
        and "/chunk/" not in str(subject)
    }
    assert fact_subjects
    assert any(subject.startswith(doc_iri) for subject in fact_subjects)


def test_aggregate_graphs_merges_overlapping_facts(monkeypatch) -> None:
    doc_iri = "https://example.org/docs/report1"
    ttl_chunk_0 = f"""
    @prefix facts: <{DEFAULT_IRI}/> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    facts:UnitedStates rdf:type facts:Country .
    facts:UnitedStates rdfs:label "United States" .
    facts:UnitedStates facts:capitalCity "Washington, D.C." .
    facts:UnitedStates facts:currency "USD" .
    """
    ttl_chunk_1 = f"""
    @prefix facts: <{DEFAULT_IRI}/> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    facts:united_states rdf:type facts:Country .
    facts:united_states rdfs:label "United States" .
    facts:united_states facts:population "331000000" .
    """
    ttl_chunk_2 = f"""
    @prefix facts: <{DEFAULT_IRI}/> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    facts:UnitedStatesBank rdf:type facts:Company .
    facts:UnitedStatesBank rdfs:label "United States Bank" .
    facts:UnitedStatesBank facts:headquarters "Portland" .
    """

    text_0 = "The United States has capital Washington, D.C. and uses USD."
    text_1 = "In another section, united_states is described with population data."
    text_2 = "United States Bank is headquartered in Portland."
    units = [
        make_fact_unit(
            text_0,
            0,
            doc_iri,
            ttl_chunk_0,
        ),
        make_fact_unit(
            text_1,
            1,
            doc_iri,
            ttl_chunk_1,
        ),
        make_fact_unit(
            text_2,
            2,
            doc_iri,
            ttl_chunk_2,
        ),
    ]
    aggregator = EmbeddingBasedAggregator()

    def cluster_by_normal_form(representations):
        clusters_by_key: dict[str, list[URIRef]] = {}
        for entity, representation in representations.items():
            clusters_by_key.setdefault(representation.normal_form, []).append(entity)
        return list(clusters_by_key.values()), {}

    monkeypatch.setattr(
        aggregator.clusterer, "cluster_entities", cluster_by_normal_form
    )
    result = aggregator.aggregate_graphs(units, ontology_graph=RDFGraph()).graph
    result.bind("unused", "https://unused.example/")
    turtle = result.serialize(format="turtle")

    assert "Washington, D.C." in turtle
    assert "USD" in turtle
    assert "331000000" in turtle
    assert "Portland" in turtle
    assert "@prefix doc:" in turtle
    assert "@prefix unused:" not in turtle
    assert len(list(result.triples((None, RDFS.label, None)))) >= 2

    us_subjects = {
        subject
        for subject in result.subjects(RDFS.label, Literal("United States"))
        if isinstance(subject, URIRef)
    }
    assert len(us_subjects) == 1
    us_entity = next(iter(us_subjects))

    bank_subjects = {
        subject
        for subject in result.subjects(RDFS.label, Literal("United States Bank"))
        if isinstance(subject, URIRef)
    }
    assert len(bank_subjects) == 1
    bank_entity = next(iter(bank_subjects))

    assert us_entity != bank_entity
    assert str(us_entity).startswith(doc_iri)
    assert str(bank_entity).startswith(doc_iri)

    assert (us_entity, None, Literal("USD")) in result
    assert (us_entity, None, Literal("331000000")) in result
    assert (bank_entity, None, Literal("Portland")) in result

    original_camel = URIRef(f"{DEFAULT_IRI}/UnitedStates")
    original_snake = URIRef(f"{DEFAULT_IRI}/united_states")
    assert (us_entity, OWL.sameAs, original_camel) not in result
    assert (us_entity, OWL.sameAs, original_snake) not in result

    statement_nodes = list(result.reifications.reifiers())
    assert statement_nodes
    assert all(
        len(set(result.objects(stmt, PROV.wasDerivedFrom))) >= 1
        for stmt in statement_nodes
    )

    chunk_ids = {str(value) for value in result.objects(None, SCHEMA.identifier)}
    expected_ids = {
        render_text_hash(text_0),
        render_text_hash(text_1),
        render_text_hash(text_2),
    }
    assert expected_ids <= chunk_ids


def test_aggregate_graphs_preserves_ontology_uris_and_provenance(monkeypatch) -> None:
    doc_iri = "https://example.org/docs/report1"
    ttl_chunk_0 = """
    @prefix ex: <http://example.org/onto#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    ex:Person rdf:type rdfs:Class .
    ex:Person rdfs:label "Person" .
    """
    ttl_chunk_1 = """
    @prefix ex: <http://example.org/onto#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    ex:Persno rdf:type rdfs:Class .
    ex:Persno rdfs:label "Person" .
    """
    units = [
        make_ontology_unit("Defines Person class.", 0, doc_iri, ttl_chunk_0),
        make_ontology_unit("Repeats class with typo URI.", 1, doc_iri, ttl_chunk_1),
    ]

    aggregator = EmbeddingBasedAggregator()

    def force_typo_and_canonical_in_one_cluster(representations):
        canonical = URIRef("http://example.org/onto#Person")
        typo = URIRef("http://example.org/onto#Persno")
        entities = set(representations.keys())
        if canonical in entities and typo in entities:
            return [[canonical, typo]], {}
        return [list(entities)], {}

    monkeypatch.setattr(
        aggregator.clusterer,
        "cluster_entities",
        force_typo_and_canonical_in_one_cluster,
    )

    result = aggregator.aggregate_graphs(units, ontology_graph=RDFGraph()).graph

    canonical = URIRef("http://example.org/onto#Person")
    typo = URIRef("http://example.org/onto#Persno")

    assert (canonical, RDFS.label, Literal("Person")) in result
    assert (typo, RDFS.label, Literal("Person")) in result
    assert (canonical, OWL.sameAs, typo) not in result
    assert (typo, OWL.sameAs, canonical) not in result
    assert str(canonical).startswith("http://example.org/onto#")

    statement_nodes = list(result.reifications.reifiers())
    assert statement_nodes
    assert all(
        len(set(result.objects(stmt, PROV.wasDerivedFrom))) >= 1
        for stmt in statement_nodes
    )


def test_facts_doc_entity_can_merge_into_matching_ontology_entity(monkeypatch) -> None:
    doc_iri = "https://example.org/docs/case-42"
    ontology_court = URIRef("https://growgraph.dev/fcaont#CourAppelRouen")
    doc_court = URIRef(f"{doc_iri}/CourAppelRouen")
    heard_at = URIRef("https://growgraph.dev/fcaont#heardAt")
    court_type = URIRef("https://growgraph.dev/fcaont#Court")

    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    doc:Case1 fcaont:heardAt doc:CourAppelRouen .
    doc:Case2 fcaont:heardAt fcaont:CourAppelRouen .
    doc:CourAppelRouen rdf:type fcaont:Court .
    fcaont:CourAppelRouen rdf:type fcaont:Court .
    """
    unit = make_fact_unit("Rouen court references.", 0, doc_iri, ttl)
    aggregator = EmbeddingBasedAggregator()
    ontology_graph = RDFGraph()
    ontology_graph.add((ontology_court, RDF.type, court_type))

    def force_doc_and_ontology_court_together(representations):
        entities = set(representations.keys())
        if doc_court in entities and ontology_court in entities:
            remaining = [e for e in entities if e not in {doc_court, ontology_court}]
            return [[doc_court, ontology_court], *[[e] for e in remaining]], {}
        return [list(entities)], {}

    monkeypatch.setattr(
        aggregator.clusterer,
        "cluster_entities",
        force_doc_and_ontology_court_together,
    )

    result = aggregator.aggregate_graphs([unit], ontology_graph=ontology_graph).graph

    assert (ontology_court, RDF.type, court_type) in result
    assert (ontology_court, OWL.sameAs, doc_court) not in result
    assert (doc_court, OWL.sameAs, ontology_court) not in result

    heard_at_targets = set(result.objects(None, heard_at))
    assert ontology_court in heard_at_targets
    assert doc_court not in heard_at_targets


def test_ontology_entities_in_same_cluster_keep_original_iris(monkeypatch) -> None:
    doc_iri = "https://example.org/docs/case-43"
    court_fr = URIRef("https://growgraph.dev/fcaont#CourAppelRouen")
    court_en = URIRef("https://growgraph.dev/fcaont#AppealCourt_Rouen")
    heard_at = URIRef("https://growgraph.dev/fcaont#heardAt")
    same_as = OWL.sameAs
    rdfs_label = RDFS.label

    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    doc:Case1 fcaont:heardAt fcaont:CourAppelRouen .
    doc:Case2 fcaont:heardAt fcaont:AppealCourt_Rouen .
    fcaont:CourAppelRouen rdfs:label "Cour d'appel de Rouen" .
    fcaont:AppealCourt_Rouen rdfs:label "Rouen Court of Appeal" .
    """
    unit = make_fact_unit("Rouen court variants.", 0, doc_iri, ttl)
    aggregator = EmbeddingBasedAggregator()
    ontology_graph = RDFGraph()
    ontology_graph.add((court_fr, rdfs_label, Literal("Cour d'appel de Rouen")))
    ontology_graph.add((court_en, rdfs_label, Literal("Rouen Court of Appeal")))

    def force_ontology_variants_together(representations):
        entities = set(representations.keys())
        if court_fr in entities and court_en in entities:
            remaining = [
                entity for entity in entities if entity not in {court_fr, court_en}
            ]
            return [[court_fr, court_en], *[[entity] for entity in remaining]], {}
        return [list(entities)], {}

    monkeypatch.setattr(
        aggregator.clusterer,
        "cluster_entities",
        force_ontology_variants_together,
    )

    result = aggregator.aggregate_graphs([unit], ontology_graph=ontology_graph).graph

    assert (court_fr, rdfs_label, Literal("Cour d'appel de Rouen")) in result
    assert (court_en, rdfs_label, Literal("Rouen Court of Appeal")) in result
    assert (court_fr, heard_at, None) not in result
    assert (court_en, heard_at, None) not in result

    heard_at_targets = set(result.objects(None, heard_at))
    assert court_fr in heard_at_targets
    assert court_en in heard_at_targets

    assert (court_fr, same_as, court_en) not in result
    assert (court_en, same_as, court_fr) not in result


def test_directly_related_entities_do_not_merge_even_if_lexically_similar(
    monkeypatch,
) -> None:
    doc_iri = "https://example.org/docs/case-direct-relation"
    fact_trial = URIRef(f"{DEFAULT_IRI}/tribunal_correctionnel_1")
    fact_court = URIRef(f"{DEFAULT_IRI}/tribunal_correctionnel")
    heard_at = URIRef("https://growgraph.dev/fcaont#heardAt")

    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix facts: <{DEFAULT_IRI}/> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    doc:Case1 fcaont:heardAt facts:tribunal_correctionnel .
    facts:tribunal_correctionnel_1 fcaont:heardAt facts:tribunal_correctionnel .
    """
    unit = make_fact_unit("Direct relation pair", 0, doc_iri, ttl)
    aggregator = EmbeddingBasedAggregator()

    def force_cluster(representations):
        entities = set(representations.keys())
        if fact_trial in entities and fact_court in entities:
            remaining = [
                entity for entity in entities if entity not in {fact_trial, fact_court}
            ]
            return [[fact_trial, fact_court], *[[entity] for entity in remaining]], {}
        return [list(entities)], {}

    monkeypatch.setattr(aggregator.clusterer, "cluster_entities", force_cluster)
    result = aggregator.aggregate_graphs([unit], ontology_graph=RDFGraph()).graph

    heard_at_subjects = {
        subject
        for subject in result.subjects(heard_at, None)
        if isinstance(subject, URIRef)
    }
    heard_at_targets = {
        obj for obj in result.objects(None, heard_at) if isinstance(obj, URIRef)
    }
    assert any(
        str(subject).endswith("/tribunal_correctionnel_1")
        for subject in heard_at_subjects
    )
    assert any(
        str(target).endswith("/tribunalCorrectionnel") for target in heard_at_targets
    )


def test_fact_merged_into_known_ontology_suppresses_fact_subject_assertions(
    monkeypatch,
) -> None:
    doc_iri = "https://example.org/docs/case-annotation-suppress"
    known_court = URIRef("https://growgraph.dev/fcaont#CourAppelRouen")
    fact_court = URIRef(f"{DEFAULT_IRI}/CourAppelRouen")
    heard_at = URIRef("https://growgraph.dev/fcaont#heardAt")
    court_code = URIRef("https://growgraph.dev/fcaont#courtCode")
    court_type = URIRef("https://growgraph.dev/fcaont#AppealCourt")

    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix facts: <{DEFAULT_IRI}/> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    doc:Case1 fcaont:heardAt facts:CourAppelRouen .
    facts:CourAppelRouen rdf:type fcaont:AppealCourt .
    facts:CourAppelRouen rdfs:label "Rouen Court of Appeal" .
    facts:CourAppelRouen fcaont:courtCode "RCA" .
    """
    unit = make_fact_unit("Fact court alias", 0, doc_iri, ttl)
    ontology_graph = RDFGraph()
    ontology_graph.add((known_court, RDF.type, court_type))
    ontology_graph.add((known_court, RDFS.label, Literal("Rouen Court of Appeal")))
    aggregator = EmbeddingBasedAggregator()

    def force_cluster(representations):
        entities = set(representations.keys())
        if known_court in entities and fact_court in entities:
            remaining = [
                entity for entity in entities if entity not in {known_court, fact_court}
            ]
            return [[known_court, fact_court], *[[entity] for entity in remaining]], {}
        return [list(entities)], {}

    monkeypatch.setattr(aggregator.clusterer, "cluster_entities", force_cluster)
    result = aggregator.aggregate_graphs([unit], ontology_graph=ontology_graph).graph

    assert known_court in set(result.objects(None, heard_at))
    assert (known_court, RDFS.label, Literal("Rouen Court of Appeal")) not in result
    assert (known_court, court_code, Literal("RCA")) not in result


def test_uri_builder_uses_instance_lowercamel_and_structured_snakecase() -> None:
    doc_iri = "https://example.org/docs/case-uri-style"
    ttl = f"""
    @prefix facts: <{DEFAULT_IRI}/> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    facts:RouenCourtOfAppeal rdf:type fcaont:AppealCourt .
    facts:tribunal_correctionnel_1 rdf:type fcaont:Trial .
    """
    unit = make_fact_unit("URI style", 0, doc_iri, ttl)
    aggregator = EmbeddingBasedAggregator()
    install_fake_encoder(aggregator.clusterer, distinct_encoder())
    result = aggregator.aggregate_graphs([unit], ontology_graph=RDFGraph()).graph

    uri_nodes = {
        str(node)
        for triple in result
        for node in (triple[0], triple[2])
        if isinstance(node, URIRef) and str(node).startswith(doc_iri)
    }
    assert any(node.endswith("/rouenCourtOfAppeal") for node in uri_nodes)
    assert any(node.endswith("/tribunal_correctionnel_1") for node in uri_nodes)


def test_prefix_extension_ontology_properties_do_not_merge(monkeypatch) -> None:
    doc_iri = "https://example.org/docs/case-prefix-guard"
    has_judgment = URIRef("https://growgraph.dev/fcaont#hasJudgment")
    has_judgment_date = URIRef("https://growgraph.dev/fcaont#hasJudgmentDate")
    property_type = RDF.Property

    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    fcaont:hasJudgment rdf:type rdf:Property .
    fcaont:hasJudgmentDate rdf:type rdf:Property .
    """
    unit = make_fact_unit("Property references", 0, doc_iri, ttl)
    ontology_graph = RDFGraph()
    ontology_graph.add((has_judgment, RDF.type, property_type))
    ontology_graph.add((has_judgment_date, RDF.type, property_type))
    aggregator = EmbeddingBasedAggregator()

    def force_cluster(representations):
        entities = set(representations.keys())
        if has_judgment in entities and has_judgment_date in entities:
            remaining = [
                entity
                for entity in entities
                if entity not in {has_judgment, has_judgment_date}
            ]
            return [
                [has_judgment, has_judgment_date],
                *[[entity] for entity in remaining],
            ], {}
        return [list(entities)], {}

    monkeypatch.setattr(aggregator.clusterer, "cluster_entities", force_cluster)
    result = aggregator.aggregate_graphs([unit], ontology_graph=ontology_graph).graph

    assert (has_judgment, OWL.sameAs, has_judgment_date) not in result
    assert (has_judgment_date, OWL.sameAs, has_judgment) not in result


def test_collect_all_entities_exposes_direct_relation_pairs() -> None:
    doc_iri = "https://example.org/docs/case-direct-pairs"
    left = URIRef(f"{DEFAULT_IRI}/LeftEntity")
    right = URIRef(f"{DEFAULT_IRI}/RightEntity")
    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix facts: <{DEFAULT_IRI}/> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    facts:LeftEntity fcaont:relatedTo facts:RightEntity .
    """
    unit = make_fact_unit("Direct pair", 0, doc_iri, ttl)
    aggregator = EmbeddingBasedAggregator()
    (
        _entities,
        _source_entities,
        _entity_graphs,
        _entity_doc_iris,
        _entity_classification,
        direct_relation_pairs,
        object_groups,
    ) = aggregator._collect_all_entities([unit], known_ontology_entities=set())

    assert frozenset((left, right)) in direct_relation_pairs
    assert frozenset((right, left)) in direct_relation_pairs
    assert object_groups[(left, URIRef("https://growgraph.dev/fcaont#relatedTo"))] == {
        right
    }


def test_aggregate_passes_explicit_known_ontology_map_to_selector(monkeypatch) -> None:
    doc_iri = "https://example.org/docs/case-selector-map"
    known_court = URIRef("https://growgraph.dev/fcaont#CourAppelRouen")
    heard_at = URIRef("https://growgraph.dev/fcaont#heardAt")
    class_type = URIRef("http://www.w3.org/2000/01/rdf-schema#Class")
    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    doc:Case1 fcaont:heardAt fcaont:CourAppelRouenAlias .
    """
    unit = make_fact_unit("Selector map check", 0, doc_iri, ttl)
    ontology_graph = RDFGraph()
    ontology_graph.add((known_court, RDF.type, class_type))
    aggregator = EmbeddingBasedAggregator()
    install_fake_encoder(aggregator.clusterer, distinct_encoder())
    captured: dict[str, dict[URIRef, bool] | None] = {"map": None}

    original_create_mapping = aggregator.selector.create_mapping

    def capture_create_mapping(
        clusters, representations, entity_is_known_ontology=None
    ):
        captured["map"] = entity_is_known_ontology
        return original_create_mapping(
            clusters,
            representations,
            entity_is_known_ontology=entity_is_known_ontology,
        )

    monkeypatch.setattr(aggregator.selector, "create_mapping", capture_create_mapping)
    result = aggregator.aggregate_graphs([unit], ontology_graph=ontology_graph).graph

    assert captured["map"] is not None
    assert captured["map"].get(known_court) is True
    assert any(isinstance(obj, URIRef) for obj in result.objects(None, heard_at))


def _tentative_alias_result(monkeypatch, alias_label: str | None):
    """A unit names an invented term in the catalog's namespace."""
    doc_iri = "https://example.org/docs/case-44"
    known_court = URIRef("https://growgraph.dev/fcaont#AppealCourtRouen")
    invented_court = URIRef("https://growgraph.dev/fcaont#AppealCourt_Rouen")
    court_type = URIRef("https://growgraph.dev/fcaont#Court")

    label = (
        f'fcaont:AppealCourt_Rouen rdfs:label "{alias_label}" .' if alias_label else ""
    )
    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    doc:Case1 fcaont:heardAt fcaont:AppealCourt_Rouen .
    fcaont:AppealCourt_Rouen rdf:type fcaont:Court .
    {label}
    """
    unit = make_fact_unit("Invented ontology-like alias.", 0, doc_iri, ttl)
    aggregator = EmbeddingBasedAggregator()
    ontology_graph = RDFGraph()
    ontology_graph.add((known_court, RDF.type, court_type))
    ontology_graph.add((known_court, RDFS.label, Literal("Rouen Court of Appeal")))

    def force_known_and_invented_together(representations):
        entities = set(representations.keys())
        if known_court in entities and invented_court in entities:
            remaining = [
                entity
                for entity in entities
                if entity not in {known_court, invented_court}
            ]
            return [
                [known_court, invented_court],
                *[[entity] for entity in remaining],
            ], {}
        return [list(entities)], {}

    monkeypatch.setattr(
        aggregator.clusterer,
        "cluster_entities",
        force_known_and_invented_together,
    )

    return aggregator.aggregate_graphs([unit], ontology_graph=ontology_graph).graph


def test_tentative_ontology_like_alias_maps_to_known_ontology(monkeypatch) -> None:
    known_court = URIRef("https://growgraph.dev/fcaont#AppealCourtRouen")
    invented_court = URIRef("https://growgraph.dev/fcaont#AppealCourt_Rouen")
    heard_at = URIRef("https://growgraph.dev/fcaont#heardAt")

    result = _tentative_alias_result(monkeypatch, "Rouen Court of Appeal")

    heard_at_targets = set(result.objects(None, heard_at))
    assert known_court in heard_at_targets
    assert invented_court not in heard_at_targets
    assert (known_court, OWL.sameAs, invented_court) not in result


def test_an_alias_named_like_a_catalog_term_only_by_its_iri_stays_apart(
    monkeypatch,
) -> None:
    """An IRI-derived name only makes identity a question; nothing asks it here."""
    known_court = URIRef("https://growgraph.dev/fcaont#AppealCourtRouen")
    invented_court = URIRef("https://growgraph.dev/fcaont#AppealCourt_Rouen")
    heard_at = URIRef("https://growgraph.dev/fcaont#heardAt")

    result = _tentative_alias_result(monkeypatch, None)

    heard_at_targets = set(result.objects(None, heard_at))
    assert invented_court in heard_at_targets
    assert known_court not in heard_at_targets


def test_tentative_only_ontology_like_entities_are_preserved(monkeypatch) -> None:
    doc_iri = "https://example.org/docs/case-45"
    invented_court_1 = URIRef("https://growgraph.dev/fcaont#AppealCourt_Rouen")
    invented_court_2 = URIRef("https://growgraph.dev/fcaont#CourtOfAppealRouen")
    heard_at = URIRef("https://growgraph.dev/fcaont#heardAt")

    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    doc:Case1 fcaont:heardAt fcaont:AppealCourt_Rouen .
    doc:Case2 fcaont:heardAt fcaont:CourtOfAppealRouen .
    """
    unit = make_fact_unit("Tentative ontology-like terms only.", 0, doc_iri, ttl)
    aggregator = EmbeddingBasedAggregator()

    def force_tentatives_together(representations):
        entities = set(representations.keys())
        if invented_court_1 in entities and invented_court_2 in entities:
            remaining = [
                entity
                for entity in entities
                if entity not in {invented_court_1, invented_court_2}
            ]
            return [
                [invented_court_1, invented_court_2],
                *[[entity] for entity in remaining],
            ], {}
        return [list(entities)], {}

    monkeypatch.setattr(
        aggregator.clusterer,
        "cluster_entities",
        force_tentatives_together,
    )

    result = aggregator.aggregate_graphs([unit], ontology_graph=RDFGraph()).graph

    heard_at_targets = set(result.objects(None, heard_at))
    assert invented_court_1 in heard_at_targets
    assert invented_court_2 in heard_at_targets


def test_aggregate_graphs_requires_ontology_graph(monkeypatch) -> None:
    doc_iri = "https://example.org/docs/case-45-warning"
    invented_court_1 = URIRef("https://growgraph.dev/fcaont#AppealCourt_Rouen")
    invented_court_2 = URIRef("https://growgraph.dev/fcaont#CourtOfAppealRouen")
    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    doc:Case1 fcaont:heardAt fcaont:AppealCourt_Rouen .
    doc:Case2 fcaont:heardAt fcaont:CourtOfAppealRouen .
    """
    unit = make_fact_unit("Tentative ontology-like terms only.", 0, doc_iri, ttl)
    aggregator = EmbeddingBasedAggregator()

    def force_tentatives_together(representations):
        entities = set(representations.keys())
        if invented_court_1 in entities and invented_court_2 in entities:
            remaining = [
                entity
                for entity in entities
                if entity not in {invented_court_1, invented_court_2}
            ]
            return [
                [invented_court_1, invented_court_2],
                *[[entity] for entity in remaining],
            ], {}
        return [list(entities)], {}

    monkeypatch.setattr(
        aggregator.clusterer,
        "cluster_entities",
        force_tentatives_together,
    )

    with pytest.raises(ValueError, match="ontology_graph must not be None"):
        aggregator.aggregate_graphs([unit], ontology_graph=cast(RDFGraph, None))


def test_unused_ontology_entities_do_not_create_spurious_sameas() -> None:
    doc_iri = "https://example.org/docs/case-46"
    court_in_facts = URIRef("https://growgraph.dev/fcaont#CourAppelRouen")
    heard_at = URIRef("https://growgraph.dev/fcaont#heardAt")
    court_type = URIRef("https://growgraph.dev/fcaont#AppealCourt")
    unused_a = URIRef("https://growgraph.dev/fcaont#CourAppelParis")
    unused_b = URIRef("https://growgraph.dev/fcaont#CourAppelLyon")

    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    doc:Case1 fcaont:heardAt fcaont:CourAppelRouen .
    fcaont:CourAppelRouen rdf:type fcaont:AppealCourt .
    """
    unit = make_fact_unit("Case heard at Rouen court of appeal.", 0, doc_iri, ttl)
    ontology_graph = RDFGraph()
    ontology_graph.add((court_in_facts, RDF.type, court_type))
    ontology_graph.add((unused_a, RDF.type, court_type))
    ontology_graph.add((unused_b, RDF.type, court_type))

    aggregator = EmbeddingBasedAggregator()
    install_fake_encoder(aggregator.clusterer, distinct_encoder())

    result = aggregator.aggregate_graphs([unit], ontology_graph=ontology_graph).graph

    # The load-bearing assertion is the last one: the *referenced* court survives.
    # Unused ontology entities never enter the representation set at all, so the
    # two `sameAs` checks below are cheap guards against that changing, not proof
    # that clustering keeps them apart.

    assert (unused_a, OWL.sameAs, unused_b) not in result
    assert (unused_b, OWL.sameAs, unused_a) not in result
    assert court_in_facts in set(result.objects(None, heard_at))


def test_tentative_with_incompatible_type_does_not_merge_to_known_ontology(
    monkeypatch,
) -> None:
    doc_iri = "https://example.org/docs/case-47"
    known_conviction = URIRef("https://growgraph.dev/fcaont#Conviction")
    tentative_person = URIRef("https://growgraph.dev/fcaont#Conviction1")
    associated_with = URIRef("https://growgraph.dev/fcaont#isAssociatedWith")
    conviction_type = URIRef("https://growgraph.dev/fcaont#Conviction")

    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix schema: <https://schema.org/> .
    doc:Judgment1 fcaont:isAssociatedWith fcaont:Conviction1 .
    fcaont:Conviction1 rdf:type schema:Person .
    """
    unit = make_fact_unit("Person associated with judgment.", 0, doc_iri, ttl)
    aggregator = EmbeddingBasedAggregator()
    ontology_graph = RDFGraph()
    ontology_graph.add((known_conviction, RDF.type, conviction_type))
    ontology_graph.add((known_conviction, RDFS.label, Literal("Conviction")))

    def force_known_and_tentative_together(representations):
        entities = set(representations.keys())
        if known_conviction in entities and tentative_person in entities:
            remaining = [
                entity
                for entity in entities
                if entity not in {known_conviction, tentative_person}
            ]
            return [
                [known_conviction, tentative_person],
                *[[entity] for entity in remaining],
            ], {}
        return [list(entities)], {}

    monkeypatch.setattr(
        aggregator.clusterer,
        "cluster_entities",
        force_known_and_tentative_together,
    )

    result = aggregator.aggregate_graphs([unit], ontology_graph=ontology_graph).graph

    assert tentative_person in set(result.objects(None, associated_with))
    assert known_conviction not in set(result.objects(None, associated_with))
    assert (known_conviction, OWL.sameAs, tentative_person) not in result


def test_tentative_prefix_extension_alias_is_not_merged(monkeypatch) -> None:
    doc_iri = "https://example.org/docs/case-47b"
    known_conviction = URIRef("https://growgraph.dev/fcaont#Conviction")
    tentative_alias = URIRef("https://growgraph.dev/fcaont#Conviction1")
    associated_with = URIRef("https://growgraph.dev/fcaont#isAssociatedWith")
    class_type = URIRef("http://www.w3.org/2000/01/rdf-schema#Class")

    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    doc:Judgment1 fcaont:isAssociatedWith fcaont:Conviction1 .
    fcaont:Conviction1 rdf:type fcaont:Conviction .
    """
    unit = make_fact_unit("Ontology-like alias mention.", 0, doc_iri, ttl)
    aggregator = EmbeddingBasedAggregator()
    ontology_graph = RDFGraph()
    ontology_graph.add((known_conviction, RDF.type, class_type))

    def force_known_and_tentative_together(representations):
        entities = set(representations.keys())
        if known_conviction in entities and tentative_alias in entities:
            remaining = [
                entity
                for entity in entities
                if entity not in {known_conviction, tentative_alias}
            ]
            return [
                [known_conviction, tentative_alias],
                *[[entity] for entity in remaining],
            ], {}
        return [list(entities)], {}

    monkeypatch.setattr(
        aggregator.clusterer,
        "cluster_entities",
        force_known_and_tentative_together,
    )

    result = aggregator.aggregate_graphs([unit], ontology_graph=ontology_graph).graph

    assert known_conviction not in set(result.objects(None, associated_with))
    assert tentative_alias in set(result.objects(None, associated_with))
    assert (known_conviction, OWL.sameAs, tentative_alias) not in result


def test_hallucinated_ontology_prefixed_instance_maps_to_fact_entity(
    monkeypatch,
) -> None:
    doc_iri = "https://example.org/docs/case-50"
    fact_imprisonment = URIRef("https://growgraph.dev/facts/imprisonment1")
    hallucinated_imprisonment = URIRef("https://growgraph.dev/fcaont#Imprisonment")
    has_punishment = URIRef("https://growgraph.dev/fcaont#hasPunishment")
    judgement = URIRef("https://growgraph.dev/fcaont#Judgement")

    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix cd: <https://growgraph.dev/facts> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    cd:Judgment1 a fcaont:Judgement ;
        fcaont:hasPunishment cd:imprisonment1 .
    fcaont:imprisonment1 a fcaont:Judgement .
    """
    unit = make_fact_unit("Prefix hallucination on fact instance.", 0, doc_iri, ttl)
    aggregator = EmbeddingBasedAggregator()
    ontology_graph = RDFGraph()
    ontology_graph.add((hallucinated_imprisonment, RDF.type, RDFS.Class))
    ontology_graph.add((judgement, RDF.type, RDFS.Class))

    def force_fact_and_hallucinated_together(representations):
        entities = set(representations.keys())
        if fact_imprisonment in entities and hallucinated_imprisonment in entities:
            remaining = [
                entity
                for entity in entities
                if entity not in {fact_imprisonment, hallucinated_imprisonment}
            ]
            return [
                [fact_imprisonment, hallucinated_imprisonment],
                *[[entity] for entity in remaining],
            ], {}
        return [list(entities)], {}

    monkeypatch.setattr(
        aggregator.clusterer,
        "cluster_entities",
        force_fact_and_hallucinated_together,
    )

    result = aggregator.aggregate_graphs([unit], ontology_graph=ontology_graph).graph
    punishment_targets = {
        obj for obj in result.objects(None, has_punishment) if isinstance(obj, URIRef)
    }

    assert punishment_targets
    assert hallucinated_imprisonment not in punishment_targets

    judgement_entities = {
        entity
        for entity in result.subjects(RDF.type, judgement)
        if isinstance(entity, URIRef)
    }
    assert len(judgement_entities) == 2


def test_known_ontology_class_not_rewritten_as_fact(monkeypatch) -> None:
    doc_iri = "https://example.org/docs/case-51"
    known_imprisonment_class = URIRef("https://growgraph.dev/fcaont#Imprisonment")
    fact_imprisonment = URIRef("https://growgraph.dev/facts/Imprisonment1")
    associated_with = URIRef("https://growgraph.dev/fcaont#isAssociatedWith")
    class_type = URIRef("http://www.w3.org/2000/01/rdf-schema#Class")

    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix cd: <https://growgraph.dev/facts> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    doc:Judgment1 fcaont:isAssociatedWith cd:Imprisonment1 .
    cd:Imprisonment1 rdf:type fcaont:Imprisonment .
    """
    unit = make_fact_unit("Known class and fact instance.", 0, doc_iri, ttl)
    aggregator = EmbeddingBasedAggregator()
    ontology_graph = RDFGraph()
    ontology_graph.add((known_imprisonment_class, RDF.type, class_type))

    def force_known_class_and_fact_instance_together(representations):
        entities = set(representations.keys())
        if known_imprisonment_class in entities and fact_imprisonment in entities:
            remaining = [
                entity
                for entity in entities
                if entity not in {known_imprisonment_class, fact_imprisonment}
            ]
            return [
                [known_imprisonment_class, fact_imprisonment],
                *[[entity] for entity in remaining],
            ], {}
        return [list(entities)], {}

    monkeypatch.setattr(
        aggregator.clusterer,
        "cluster_entities",
        force_known_class_and_fact_instance_together,
    )

    result = aggregator.aggregate_graphs([unit], ontology_graph=ontology_graph).graph
    associated_targets = {
        obj for obj in result.objects(None, associated_with) if isinstance(obj, URIRef)
    }

    assert associated_targets
    assert known_imprisonment_class not in associated_targets


def test_non_alias_ontology_terms_do_not_emit_sameas(monkeypatch) -> None:
    doc_iri = "https://example.org/docs/case-48"
    appeal = URIRef("https://growgraph.dev/fcaont#Appeal")
    appeal_decision = URIRef("https://growgraph.dev/fcaont#AppealDecision")
    type_class = URIRef("http://www.w3.org/2000/01/rdf-schema#Class")

    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    fcaont:Appeal rdf:type rdfs:Class .
    fcaont:AppealDecision rdf:type rdfs:Class .
    """
    unit = make_fact_unit("Ontology class references.", 0, doc_iri, ttl)
    aggregator = EmbeddingBasedAggregator()
    ontology_graph = RDFGraph()
    ontology_graph.add((appeal, RDF.type, type_class))
    ontology_graph.add((appeal_decision, RDF.type, type_class))

    def force_together(representations):
        entities = set(representations.keys())
        if appeal in entities and appeal_decision in entities:
            remaining = [
                entity for entity in entities if entity not in {appeal, appeal_decision}
            ]
            return [[appeal, appeal_decision], *[[entity] for entity in remaining]], {}
        return [list(entities)], {}

    monkeypatch.setattr(aggregator.clusterer, "cluster_entities", force_together)
    result = aggregator.aggregate_graphs([unit], ontology_graph=ontology_graph).graph

    assert (appeal, OWL.sameAs, appeal_decision) not in result
    assert (appeal_decision, OWL.sameAs, appeal) not in result


def test_entity_in_namespace_requires_strict_boundary() -> None:
    malformed_entity = URIRef("https://growgraph.dev/factsConviction1")
    assert not EmbeddingBasedAggregator._entity_in_namespace(
        malformed_entity, "https://growgraph.dev/facts"
    )
    valid_entity = URIRef("https://growgraph.dev/facts/Conviction1")
    assert EmbeddingBasedAggregator._entity_in_namespace(
        valid_entity, "https://growgraph.dev/facts"
    )


def test_fact_entity_forced_with_known_ontology_uses_identity_guard(
    monkeypatch,
) -> None:
    doc_iri = "https://example.org/docs/case-49"
    known_conviction = URIRef("https://growgraph.dev/fcaont#Conviction")
    fact_conviction = URIRef("https://growgraph.dev/facts/Conviction1")
    associated_with = URIRef("https://growgraph.dev/fcaont#isAssociatedWith")
    class_type = URIRef("http://www.w3.org/2000/01/rdf-schema#Class")

    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix cd: <https://growgraph.dev/facts> .
    @prefix fcaont: <https://growgraph.dev/fcaont#> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix schema: <https://schema.org/> .
    doc:Judgment1 fcaont:isAssociatedWith cd:Conviction1 .
    cd:Conviction1 rdf:type schema:Person .
    """
    unit = make_fact_unit("Forced mixed cluster.", 0, doc_iri, ttl)
    aggregator = EmbeddingBasedAggregator()
    ontology_graph = RDFGraph()
    ontology_graph.add((known_conviction, RDF.type, class_type))

    def force_known_and_fact_together(representations):
        entities = set(representations.keys())
        if known_conviction in entities and fact_conviction in entities:
            remaining = [
                entity
                for entity in entities
                if entity not in {known_conviction, fact_conviction}
            ]
            return [
                [known_conviction, fact_conviction],
                *[[entity] for entity in remaining],
            ], {}
        return [list(entities)], {}

    monkeypatch.setattr(
        aggregator.clusterer,
        "cluster_entities",
        force_known_and_fact_together,
    )

    result = aggregator.aggregate_graphs([unit], ontology_graph=ontology_graph).graph

    associated_targets = {
        obj for obj in result.objects(None, associated_with) if isinstance(obj, URIRef)
    }
    assert associated_targets
    assert known_conviction not in associated_targets

    uri_nodes = {
        term for s, _, o in result for term in (s, o) if isinstance(term, URIRef)
    }
    assert all(not str(node).startswith(DEFAULT_IRI) for node in uri_nodes)


def test_cross_chunk_entity_context_is_merged_for_representation(monkeypatch) -> None:
    doc_iri = "https://example.org/docs/context-merge"
    shared = URIRef("https://growgraph.dev/facts/SharedEntity")
    rel_a = URIRef("https://growgraph.dev/facts/HasAlpha")
    rel_b = URIRef("https://growgraph.dev/facts/HasBeta")
    ttl_chunk_0 = """
    @prefix facts: <https://growgraph.dev/facts> .
    facts:SharedEntity facts:HasAlpha "A" .
    """
    ttl_chunk_1 = """
    @prefix facts: <https://growgraph.dev/facts> .
    facts:SharedEntity facts:HasBeta "B" .
    """
    units = [
        make_fact_unit("First chunk", 0, doc_iri, ttl_chunk_0),
        make_fact_unit("Second chunk", 1, doc_iri, ttl_chunk_1),
    ]
    aggregator = EmbeddingBasedAggregator()
    install_fake_encoder(aggregator.clusterer, distinct_encoder())
    original_create_representation = aggregator.normalizer.create_representation
    seen_shared_context: dict[str, set[URIRef]] = {"properties": set()}

    def capture_representation(entity, graph):
        representation = original_create_representation(entity, graph)
        if entity == shared:
            seen_shared_context["properties"] = set(representation.properties)
        return representation

    monkeypatch.setattr(
        aggregator.normalizer,
        "create_representation",
        capture_representation,
    )

    aggregator.aggregate_graphs(units, ontology_graph=RDFGraph())

    assert rel_a in seen_shared_context["properties"]
    assert rel_b in seen_shared_context["properties"]


def test_select_ontology_anchor_candidates_preserves_trigger_doc_iri() -> None:
    aggregator = EmbeddingBasedAggregator()
    doc_a = URIRef("https://example.org/docs/a")
    doc_b = URIRef("https://example.org/docs/b")
    known_court = URIRef("https://growgraph.dev/fcaont#AppealCourtRouen")
    tentative_a = URIRef("https://growgraph.dev/fcaont#AppealCourt_Rouen")
    tentative_b = URIRef("https://growgraph.dev/fcaont#AppealCourtRouenAlias")

    ontology_graph = RDFGraph()
    ontology_graph.add((known_court, RDFS.label, Literal("Appeal Court Rouen")))

    tentative_graph = RDFGraph()
    tentative_graph.add((tentative_a, RDFS.label, Literal("Appeal Court Rouen")))
    tentative_graph.add((tentative_b, RDFS.label, Literal("Appeal Court Rouen")))
    tentative_representations = aggregator.normalizer.create_representations_batch(
        [tentative_a, tentative_b],
        {
            tentative_a: tentative_graph,
            tentative_b: tentative_graph,
        },
    )

    selected = aggregator._select_ontology_anchor_candidates(
        tentative_entities=[tentative_a, tentative_b],
        tentative_representations=tentative_representations,
        tentative_doc_iris={
            tentative_a: doc_a,
            tentative_b: doc_b,
        },
        ontology_graph=ontology_graph,
        known_ontology_entities={known_court},
    )

    assert selected[known_court] == doc_a


def test_jaccard_handles_empty_and_partial_overlap() -> None:
    assert EmbeddingBasedAggregator._jaccard(set(), set()) == 1.0
    assert EmbeddingBasedAggregator._jaccard(set(), {"a"}) == 0.0
    assert EmbeddingBasedAggregator._jaccard({"a", "b"}, {"b", "c"}) == 1 / 3


def test_fact_to_fact_candidate_rejected_when_symbolically_incompatible(
    monkeypatch,
) -> None:
    doc_iri = "https://example.org/docs/case-merge-gate-1"
    criminal_court = URIRef(f"{DEFAULT_IRI}/CriminalCourt")
    civil_court = URIRef(f"{DEFAULT_IRI}/CivilCourt")

    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix facts: <{DEFAULT_IRI}/> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    doc:Case1 facts:heardAt facts:CriminalCourt .
    doc:Case2 facts:heardAt facts:CivilCourt .
    facts:CriminalCourt rdf:type <https://example.org/onto#CriminalCourt> .
    facts:CivilCourt rdf:type <https://example.org/onto#CivilCourt> .
    facts:CriminalCourt rdfs:label "Criminal Court" .
    facts:CivilCourt rdfs:label "Civil Court" .
    """
    unit = make_fact_unit("Two related courts", 0, doc_iri, ttl)
    aggregator = EmbeddingBasedAggregator()

    def force_candidate_cluster(representations):
        entities = set(representations.keys())
        if criminal_court in entities and civil_court in entities:
            remaining = [
                entity
                for entity in entities
                if entity not in {criminal_court, civil_court}
            ]
            return [
                [criminal_court, civil_court],
                *[[entity] for entity in remaining],
            ], {}
        return [list(entities)], {}

    monkeypatch.setattr(
        aggregator.clusterer,
        "cluster_entities",
        force_candidate_cluster,
    )

    result = aggregator.aggregate_graphs([unit], ontology_graph=RDFGraph()).graph
    heard_at_targets = {
        subject
        for subject in result.subjects(RDFS.label, Literal("Criminal Court"))
        if isinstance(subject, URIRef)
    } | {
        subject
        for subject in result.subjects(RDFS.label, Literal("Civil Court"))
        if isinstance(subject, URIRef)
    }

    assert len(heard_at_targets) == 2
    assert all(str(target).startswith(doc_iri) for target in heard_at_targets)


def test_fact_to_fact_candidate_merges_when_symbolically_compatible(
    monkeypatch,
) -> None:
    doc_iri = "https://example.org/docs/case-merge-gate-2"
    united_states = URIRef(f"{DEFAULT_IRI}/UnitedStates")
    united_states_alias = URIRef(f"{DEFAULT_IRI}/united_states")
    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix facts: <{DEFAULT_IRI}/> .
    @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    facts:UnitedStates rdf:type <https://example.org/onto#Country> .
    facts:united_states rdf:type <https://example.org/onto#Country> .
    facts:UnitedStates rdfs:label "United States" .
    facts:united_states rdfs:label "United States" .
    facts:UnitedStates facts:population "331000000" .
    facts:united_states facts:population "331000000" .
    """
    unit = make_fact_unit("US aliases", 0, doc_iri, ttl)
    aggregator = EmbeddingBasedAggregator()

    def force_candidate_cluster(representations):
        entities = set(representations.keys())
        if united_states in entities and united_states_alias in entities:
            remaining = [
                entity
                for entity in entities
                if entity not in {united_states, united_states_alias}
            ]
            return [
                [united_states, united_states_alias],
                *[[entity] for entity in remaining],
            ], {}
        return [list(entities)], {}

    monkeypatch.setattr(
        aggregator.clusterer,
        "cluster_entities",
        force_candidate_cluster,
    )

    result = aggregator.aggregate_graphs([unit], ontology_graph=RDFGraph()).graph
    population_subjects = {
        subject
        for subject, _, obj in result
        if isinstance(subject, URIRef)
        and isinstance(obj, Literal)
        and str(obj) == "331000000"
    }

    assert len(population_subjects) == 1
    target = next(iter(population_subjects))
    assert str(target).startswith(doc_iri)


def test_two_ontology_terms_are_never_a_merge_candidate(monkeypatch) -> None:
    """Ontology terms keep their IRIs, so a pair of two is never weighed or refused."""
    doc_iri = "https://example.org/docs/case-vocabulary-pairs"
    revision_of = URIRef(f"{PROV}wasRevisionOf")
    has_venue = URIRef("https://example.org/onto#hasVenue")
    ttl = f"""
    @prefix doc: <{doc_iri}/> .
    @prefix ex: <https://example.org/onto#> .
    @prefix prov: <{PROV}> .
    @prefix schema: <{SCHEMA}> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    doc:v2 a ex:Event ; rdfs:label "Workshop v2" ; schema:name "Workshop" ;
        prov:wasRevisionOf doc:v1 ; ex:hasVenue doc:r22 .
    doc:v1 a ex:Event ; rdfs:label "Workshop v1" .
    doc:r22 rdfs:label "R22" .
    """
    unit = make_fact_unit("Venue revisions.", 0, doc_iri, ttl)
    ontology_graph = RDFGraph()
    ontology_graph.add((has_venue, RDF.type, OWL.ObjectProperty))
    vocabulary = {RDF.type, RDFS.label, URIRef(f"{SCHEMA}name"), revision_of, has_venue}
    aggregator = EmbeddingBasedAggregator()

    def force_vocabulary_together(representations):
        entities = set(representations.keys())
        others = [[entity] for entity in entities if entity not in vocabulary]
        return [sorted(vocabulary & entities, key=str), *others], {}

    monkeypatch.setattr(
        aggregator.clusterer, "cluster_entities", force_vocabulary_together
    )
    result = aggregator.aggregate_graphs([unit], ontology_graph=ontology_graph)

    assert result.rejected_merge_count == 0
    assert result.lexical_near_misses == []
    assert len(set(result.graph.triples((None, revision_of, None)))) == 1
