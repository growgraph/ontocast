from __future__ import annotations

import numpy as np
import pytest
from rdflib import RDF, RDFS, Literal, URIRef

from ontocast.onto.rdfgraph import RDFGraph
from ontocast.tool.agg.entity_aligner import EntityAligner
from ontocast.tool.agg.match_models import AlignmentEdge, MatchRegime, TaggedGraph
from test.embedding_test_helpers import install_fake_encoder

pytestmark = pytest.mark.unit


def _graph(subject_ns: str, type_ns: str, predicate_ns: str) -> RDFGraph:
    graph = RDFGraph()
    entity = URIRef(f"{subject_ns}Alpha")
    target = URIRef(f"{subject_ns}Beta")
    graph.add((entity, RDF.type, URIRef(f"{type_ns}Person")))
    graph.add((entity, URIRef(f"{predicate_ns}relatedTo"), target))
    return graph


def test_align_identical_graphs_produces_cross_graph_clusters() -> None:
    graph = _graph("https://example/", "https://type.example/", "https://pred.example/")
    aligner = EntityAligner(similarity_threshold=0.1)

    def fake_encode(texts, **_kwargs):
        return [np.array([1.0, 0.0]) for _ in texts]

    install_fake_encoder(aligner.clusterer, fake_encode)
    result = aligner.align_graphs(
        [
            TaggedGraph(id="predicted", graph=graph),
            TaggedGraph(id="gt", graph=graph),
        ]
    )
    assert result.entity_count == 10
    assert result.cluster_count > 0
    assert any(len(cluster.members) >= 2 for cluster in result.clusters)


def test_strict_regime_fewer_cross_graph_edges() -> None:
    predicted_graph = _graph(
        "https://predicted.example/",
        "https://ontology-a.example/",
        "https://pred.example/",
    )
    gt_graph = _graph(
        "https://gt.example/",
        "https://ontology-b.example/",
        "https://pred.example/",
    )
    aligner = EntityAligner(similarity_threshold=0.1)

    def fake_encode(texts, **_kwargs):
        vectors = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        return [vectors[index % len(vectors)] for index in range(len(texts))]

    install_fake_encoder(aligner.clusterer, fake_encode)

    loose = aligner.align_graphs(
        [
            TaggedGraph(id="predicted", graph=predicted_graph),
            TaggedGraph(id="gt", graph=gt_graph),
        ],
        regime=MatchRegime.ONTOLOGY_LOOSE,
    )
    strict = aligner.align_graphs(
        [
            TaggedGraph(id="predicted", graph=predicted_graph),
            TaggedGraph(id="gt", graph=gt_graph),
        ],
        regime=MatchRegime.ONTOLOGY_STRICT,
    )
    assert strict.cluster_count >= loose.cluster_count


def test_align_matches_identical_labels_despite_low_embedding() -> None:
    predicted_graph = RDFGraph()
    gt_graph = RDFGraph()
    predicted_entity = URIRef("https://predicted.example/filmDirectedBy")
    gt_entity = URIRef("https://gt.example/seiji_mizushima")
    person_type = URIRef("https://ontology.example/Person")

    predicted_graph.add((predicted_entity, RDF.type, person_type))
    predicted_graph.add((predicted_entity, RDFS.label, Literal("Seiji Mizushima")))
    gt_graph.add((gt_entity, RDF.type, person_type))
    gt_graph.add((gt_entity, RDFS.label, Literal("Seiji Mizushima")))

    aligner = EntityAligner(similarity_threshold=0.99)

    def fake_encode(texts, **_kwargs):
        return [np.array([1.0, 0.0]), np.array([0.0, 1.0])] * (len(texts) // 2 + 1)

    install_fake_encoder(aligner.clusterer, fake_encode)
    result = aligner.align_graphs(
        [
            TaggedGraph(id="predicted", graph=predicted_graph),
            TaggedGraph(id="gt", graph=gt_graph),
        ]
    )
    cross_graph_pairs = [
        cluster
        for cluster in result.clusters
        if {member.graph_id for member in cluster.members} == {"predicted", "gt"}
        and len(cluster.members) >= 2
    ]
    assert cross_graph_pairs


def test_align_class_entity_matches_instance_of_that_class() -> None:
    predicted_graph = RDFGraph()
    gt_graph = RDFGraph()
    city_class = URIRef("https://ontology.example/Q515")
    film = URIRef("https://predicted.example/fact1")
    city_instance = URIRef("https://gt.example/new_york_city")
    film_type = URIRef("https://ontology.example/Film")
    location_pred = URIRef("https://relations.example/P840")

    predicted_graph.add((film, RDF.type, film_type))
    predicted_graph.add((film, location_pred, city_class))
    gt_graph.add((city_instance, RDF.type, city_class))
    gt_graph.add((city_instance, RDFS.label, Literal("New York City")))

    aligner = EntityAligner(similarity_threshold=0.99)

    def fake_encode(texts, **_kwargs):
        return [np.array([1.0, 0.0, 0.0]) for _ in texts]

    install_fake_encoder(aligner.clusterer, fake_encode)
    result = aligner.align_graphs(
        [
            TaggedGraph(id="predicted", graph=predicted_graph),
            TaggedGraph(id="gt", graph=gt_graph),
        ]
    )
    members_by_entity = {
        member.entity: member
        for cluster in result.clusters
        for member in cluster.members
    }
    assert city_class in members_by_entity
    assert city_instance in members_by_entity
    assert (
        members_by_entity[city_class].graph_id
        != members_by_entity[city_instance].graph_id
    )


def test_align_same_ontology_uri_without_labels_despite_low_embedding() -> None:
    predicted_graph = RDFGraph()
    gt_graph = RDFGraph()
    song_class = URIRef("https://ontology.example/Q2188189")
    predicted_instance = URIRef("https://predicted.example/charitable_events")
    gt_instance = URIRef("https://gt.example/never_too_far_hero_medley")

    predicted_graph.add((predicted_instance, RDF.type, song_class))
    gt_graph.add((gt_instance, RDF.type, song_class))

    aligner = EntityAligner(similarity_threshold=0.99)

    def fake_encode(texts, **_kwargs):
        return [np.array([1.0, 0.0]), np.array([0.0, 1.0])] * (len(texts) // 2 + 1)

    install_fake_encoder(aligner.clusterer, fake_encode)
    result = aligner.align_graphs(
        [
            TaggedGraph(id="predicted", graph=predicted_graph),
            TaggedGraph(id="gt", graph=gt_graph),
        ]
    )
    assert any(
        song_class in {member.entity for member in cluster.members}
        and {"predicted", "gt"}.issubset(
            {member.graph_id for member in cluster.members}
        )
        for cluster in result.clusters
    )


def test_align_same_uri_clusters_in_strict_regime() -> None:
    predicted_graph = RDFGraph()
    gt_graph = RDFGraph()
    shared_predicate = URIRef("https://relations.example/P577")
    predicted_graph.add(
        (
            URIRef("https://predicted.example/fact"),
            shared_predicate,
            URIRef("https://predicted.example/date"),
        )
    )
    gt_graph.add(
        (
            URIRef("https://gt.example/fact"),
            shared_predicate,
            URIRef("https://gt.example/date"),
        )
    )

    aligner = EntityAligner(similarity_threshold=0.99)

    def fake_encode(texts, **_kwargs):
        return [np.array([1.0, 0.0, 0.0])] * len(texts)

    install_fake_encoder(aligner.clusterer, fake_encode)
    result = aligner.align_graphs(
        [
            TaggedGraph(id="predicted", graph=predicted_graph),
            TaggedGraph(id="gt", graph=gt_graph),
        ],
        regime=MatchRegime.ONTOLOGY_STRICT,
    )
    members_by_entity = {
        member.entity: {member.graph_id for member in cluster.members}
        for cluster in result.clusters
        for member in cluster.members
    }
    assert members_by_entity[shared_predicate] == {"predicted", "gt"}


def test_edges_name_the_pairs_that_matched_inside_a_chained_cluster() -> None:
    """p2 carries both names, so one cluster holds all four; p1 matched only g1."""
    sample = URIRef("https://ontology.example/Sample")
    gt_graph = RDFGraph()
    predicted_graph = RDFGraph()
    g1, g2 = URIRef("https://gt.example/g1"), URIRef("https://gt.example/g2")
    p1, p2 = URIRef("https://pred.example/p1"), URIRef("https://pred.example/p2")
    for graph, entity, labels in (
        (gt_graph, g1, ["Sample A"]),
        (gt_graph, g2, ["Sample B"]),
        (predicted_graph, p1, ["Sample A"]),
        (predicted_graph, p2, ["Sample A", "Sample B"]),
    ):
        graph.add((entity, RDF.type, sample))
        for label in labels:
            graph.add((entity, RDFS.label, Literal(label)))

    aligner = EntityAligner(similarity_threshold=0.99)

    def fake_encode(texts, **_kwargs):
        return [np.array([float(i), 1.0]) for i, _ in enumerate(texts)]

    install_fake_encoder(aligner.clusterer, fake_encode)
    result = aligner.align_graphs(
        [
            TaggedGraph(id="predicted", graph=predicted_graph),
            TaggedGraph(id="gt", graph=gt_graph),
        ]
    )

    chained = next(c for c in result.clusters if len(c.members) == 4)
    assert {m.entity for m in chained.members} == {g1, g2, p1, p2}
    instances = {g1, g2, p1, p2}
    pairs = {
        frozenset({edge.left_entity, edge.right_entity})
        for edge in result.edges
        if {edge.left_entity, edge.right_entity} <= instances
    }
    assert pairs == {frozenset({p1, g1}), frozenset({p2, g1}), frozenset({p2, g2})}
    assert all(isinstance(edge, AlignmentEdge) for edge in result.edges)
    assert all(edge.left_graph_id != edge.right_graph_id for edge in result.edges)
