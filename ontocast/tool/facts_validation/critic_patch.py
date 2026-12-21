"""Compile critic-proposed fixes into a validated graph patch, with no LLM call.

The loop's invariant is that **every mutation is a compiled, validated
``GraphUpdate``** -- that is what keeps the two-namespace contract, IRI policy
and literal repair in one place. It had drifted into a stricter and less
defensible rule: that every mutation must come from a *render call*. The
consequence was that a critic fix naming the exact triple to drop still cost a
full re-extraction of the unit, so the loop only ever spent that on fixes it
considered blocking and dropped the rest.

A fix that names the statements it removes and supplies the ones it adds is
already a patch. Compiling it here costs nothing and leaves the invariant
intact: the result goes through the same ``GraphUpdate`` the renderer's wire
compiles to.

**How a fix names what it removes matters more than anything else here.** The
original contract asked the critic to retype the offending statement into
``incorrect_value``, and to match it had to reproduce the stored triple exactly
-- same prefix form, same predicate, same literal shape. Across a large corpus
of real critiques that reproduction succeeds a minority of the time for
``REPLACE`` and almost never for a bare ``REMOVE``: the payload arrives as
prose, as a plausible-but-invented IRI, or as a node-shaped quote spanning
several statements with one predicate wrong, which fails the all-present check
as a whole. Authoring *new* content in ``correct_value`` has no such problem,
because nothing has to match.

So the primary path is by id: the critic is shown a numbered graph and cites
:attr:`TripleFix.triple_ids`, which resolve by lookup. Requoting remains as a
fallback for a fix that cites no id, under the same exact-match rule as before.

Still deliberately conservative. A cited id the index never issued sends the
whole fix back rather than acting on the part that resolved; a statement already
gone is not deleted again; and a fix that removes exactly what it re-adds is
recorded as asking for nothing rather than counted as a fix that landed.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from rdflib import RDF, BNode, Graph, Literal, URIRef
from rdflib.term import Node

from ontocast.onto.annotation import is_annotation
from ontocast.onto.blank_structures import structure_closure
from ontocast.onto.iri_policy import is_iriref_text
from ontocast.onto.model import TripleFix
from ontocast.onto.rdfgraph import RDFGraph, canonicalize_well_known_terms
from ontocast.onto.sparql_models import GraphUpdate, TripleOp
from ontocast.onto.triple_index import Triple, TripleIndex
from ontocast.tool.facts_validation.terms import _local_name

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FixPatch:
    """One kept fix as its own delete-then-insert patch.

    The loop applies these one at a time and judges each on its own, so a fix
    that leaves the unit worse is undone alone instead of taking the whole
    pass with it -- which is how a critique used to lose its good corrections
    to one bad one.
    """

    fix: TripleFix
    update: GraphUpdate
    deletes: int = 0
    inserts: int = 0

    @property
    def insert_triples(self) -> list[Triple]:
        """The statements this patch declares it writes.

        Not the same as what applying it adds to the graph. A REPLACE
        re-states the whole corrected node, so the parts that were already
        right are written as no-ops and the graph diff shows only the delete.
        The rollback test has to judge "wrote nothing" against what the fix
        meant to write, or it undoes corrections whose replacement the graph
        already held.
        """
        return [
            triple
            for operation in self.update.triple_operations
            if operation.type == "insert"
            for triple in operation.graph
        ]


@dataclass(frozen=True)
class CompiledFixes:
    """The mechanical half of a critique, split from the half needing a render."""

    #: Delete-then-insert patch over every fix in ``applied``, or ``None``
    #: when nothing compiled. The whole-pass view; ``patches`` is the same
    #: content one fix at a time.
    update: GraphUpdate | None = None
    #: One patch per fix in ``applied``, in the order proposed.
    patches: list[FixPatch] = field(default_factory=list)
    #: Fixes folded into ``update``.
    applied: list[TripleFix] = field(default_factory=list)
    #: Fixes that could not be applied; counted and reported, not retried.
    residual: list[TripleFix] = field(default_factory=list)
    #: Fixes whose delete set and insert set are the same statements. They ask
    #: for no change, so they are neither applied nor sent back as work -- but
    #: they are counted, because a critique made mostly of these is a critic
    #: producing motion rather than corrections.
    noop: list[TripleFix] = field(default_factory=list)
    #: Ids cited that the index never issued. Counted, never guessed at.
    bad_index_refs: int = 0
    #: True when the delete-share cap fired: every fix that removes something
    #: went back as residual and only the pure additions were kept.
    delete_capped: bool = False
    #: Delete halves withheld by screening, in fixes.
    deletes_refused: int = 0
    #: Fixes whose payload named a prefix nothing declares -- neither the
    #: payload's own ``@context`` nor the unit graph's bindings -- so the
    #: statement it meant could not be identified. Sent back as residual and
    #: counted here rather than applied with ``prefix:local`` as the IRI.
    unresolved_prefix: int = 0
    #: Fixes whose inserts would mint a placeholder: a subject named for an
    #: ignored token or artifact, or a new node carrying only annotations
    #: and no type. The critic's way of "resolving" a coverage finding for a
    #: number it could not place; refused and sent back rather than applied.
    junk_refused: int = 0
    #: Fixes whose payload typed a literal its lexical form cannot hold --
    #: the same defect the render path quarantines. Sent back as residual
    #: rather than written into the unit graph, where every later
    #: serialization and validation walk would re-derive the failed value.
    quarantined_literal: int = 0


@dataclass(frozen=True)
class CriticPatchPolicy:
    """How much destruction one critic pass is allowed to do.

    A compiled patch is transparent -- both halves are known before anything is
    touched -- so the limits are enforced by withholding the delete half rather
    than by inspecting the wreckage afterwards. Every rule here drops something
    and counts it; none of them raises.
    """

    #: Largest share of the target graph one pass may remove. A critique that
    #: wants to delete more than this has stopped correcting and started
    #: rewriting, which is the operation the loop deliberately does not offer.
    #: Over the cap the fixes that remove anything go back whole -- a REPLACE
    #: stripped of its delete half is an ADD of the new value beside the old
    #: one, a different edit from the one proposed -- and only pure additions
    #: are kept.
    max_delete_share: float = 0.25
    #: Deletions always permitted regardless of share. Without a floor the cap
    #: is strictest exactly where it should be loosest: on a short unit a single
    #: legitimate correction is already a large fraction of the graph.
    min_deletes: int = 5
    #: Whether a REPLACE may delete statements about one subject while writing
    #: about another. That is a rename, not a correction, and it leaves the new
    #: subject untyped and unlabelled while orphaning the old one.
    allow_subject_rename: bool = False


def _bindings_for_payload(graph: Graph) -> dict[str, str]:
    """Prefix bindings for parsing a critic fix: catalog map under the unit graph.

    The unit graph's binding wins for any prefix both declare — a graph that
    already uses a prefix is the authority for what that prefix means under
    repair. Catalog-only prefixes (installed for the unit loop via
    :meth:`RDFGraph.set_known_prefixes`) fill in so a fix can introduce a term
    the unit has not used yet, rather than expanding it against nothing.
    """
    catalog = RDFGraph.get_known_prefixes() or {}
    unit = {prefix: str(uri) for prefix, uri in graph.namespaces() if prefix}
    return {**catalog, **unit}


def _prefix_header(graph: Graph) -> str:
    """Turtle ``@prefix`` lines for the bindings a critic fix may use.

    Critic fixes are written as fragments in the prompt's vocabulary and
    usually omit their prefix declarations, so a bare fragment will not parse
    on its own. The unit graph's bindings cover the common case; the catalog
    map fills prefixes a fix introduces for the first time.
    """
    lines = [
        f"@prefix {prefix}: <{uri}> ."
        for prefix, uri in sorted(_bindings_for_payload(graph).items())
    ]
    return "\n".join(lines) + "\n" if lines else ""


#: A Turtle prefix declaration, in either syntax rdflib accepts, anywhere in a
#: payload: a compact payload puts several on one line before its statements.
_TURTLE_PREFIX_DECL = re.compile(
    r"(?<![^\s.])(?:@prefix|(?i:PREFIX))\s+([A-Za-z][\w.-]*)?:\s*<([^>]*)>\s*\.?"
)


def _drop_conflicting_prefix_declarations(body: str, graph: Graph) -> str:
    """Remove ``@prefix`` lines that rebind a prefix already bound for the unit.

    The Turtle counterpart of the JSON-LD ``@context`` reconciliation in
    :func:`_with_unit_bindings`, and it exists for the same reason: the header
    from :func:`_prefix_header` is *prepended*, and in Turtle a later
    declaration wins, so a payload that re-declares ``ex:`` to a namespace
    it half-remembered silently takes every term under that prefix out of the
    catalog. Dropping the line leaves the header's binding in force.
    """
    bindings = _bindings_for_payload(graph)

    def replace(match: re.Match) -> str:
        prefix, declared = match.group(1) or "", match.group(2)
        bound = bindings.get(prefix)
        if bound is None or bound == declared:
            return match.group(0)
        logger.warning(
            "Critic Turtle payload re-declares prefix %r as <%s>; the unit "
            "graph binds it to <%s> -- dropping the re-declaration",
            prefix,
            declared,
            bound,
        )
        return ""

    return _TURTLE_PREFIX_DECL.sub(replace, body)


#: A JSON-LD term object that turned up inside an otherwise-Turtle fragment.
_JSONLD_VALUE = re.compile(
    r'\{\s*"@value"\s*:\s*("(?:[^"\\]|\\.)*")\s*'
    r'(?:,\s*"@(?P<kind>type|language)"\s*:\s*"(?P<tag>[^"]+)"\s*)?\}'
)
_JSONLD_ID = re.compile(r'\{\s*"@id"\s*:\s*"([^"]+)"\s*\}')
#: An absolute IRI written without its angle brackets. The lookbehind keeps it
#: off IRIs that are already bracketed or sitting inside a quoted literal.
_BARE_IRI = re.compile(r"""(?<![<"'\w])(https?://[^\s<>"'\[\]{}]+)""")


def _turtleize(body: str) -> str:
    """Rewrite the JSON-LD shapes models mix into a Turtle fragment.

    The deployment's ``llm_graph_format`` names one syntax for fix payloads, and
    the model does not reliably use it -- under a JSON-LD deployment roughly two
    in five authored payloads come back as Turtle, and the ones that fail are
    usually a Turtle body with a JSON-LD term object where the object should be
    (``rdfs:label {"@value": "x", "@language": "en"}``). Neither parser accepts
    that hybrid, so it used to be discarded whole.

    Nothing here guesses at meaning: ``@value``/``@language``/``@type`` map onto
    the Turtle literal forms that mean the same thing, ``@id`` unwraps to the
    IRI it names, and a bare absolute IRI gets the angle brackets Turtle
    requires. A payload that is still not a statement afterwards stays
    unparseable.
    """

    def value(match: re.Match) -> str:
        literal, kind, tag = match.group(1), match.group("kind"), match.group("tag")
        if kind == "language":
            return f"{literal}@{tag}"
        if kind == "type":
            return f"{literal}^^{tag}"
        return literal

    body = _JSONLD_VALUE.sub(value, body)
    body = _JSONLD_ID.sub(lambda match: match.group(1), body)
    return _BARE_IRI.sub(lambda match: "<" + match.group(1).rstrip(".,;") + ">", body)


def _terminator_candidates(body: str) -> list[str]:
    """A fragment lifted out of a Turtle document, with its ending repaired.

    Such a fragment often keeps the trailing predicate-list separator it was cut
    before, or loses its terminator entirely.
    """
    candidates = [body]
    if body.endswith((";", ",")):
        candidates.append(body[:-1] + " .")
    if not body.endswith("."):
        candidates.append(body + " .")
    return candidates


#: ``prefix:`` head of a compact IRI. ``(?!//)`` keeps ``http://`` and
#: ``https://`` out, the same way the prompt serializer draws the line.
_COMPACT_HEAD = re.compile(r"^([A-Za-z][A-Za-z0-9_.-]*):(?!//)")
#: Schemes that are legitimately written without ``//``. Anything else in the
#: ``scheme:rest`` shape after parsing is a prefix that was never expanded.
_OPAQUE_SCHEMES = ("urn:", "mailto:", "tag:", "doi:", "did:", "tel:", "data:")
_SCHEME_WITH_AUTHORITY = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def _compact_heads(value: object, found: set[str]) -> None:
    """Collect prefix heads from every position a compact IRI can occupy.

    Keys that are not keywords, and the ``@id`` / ``@type`` / ``@value``
    strings. ``@value`` is a literal and gains nothing from a binding, but a
    model that wrote a CURIE there meant an IRI, and listing the prefix costs
    nothing.
    """
    if isinstance(value, dict):
        for key, item in value.items():
            if key.startswith("@"):
                if key in ("@id", "@type", "@value") and isinstance(item, str):
                    match = _COMPACT_HEAD.match(item)
                    if match:
                        found.add(match.group(1))
                elif key == "@type" and isinstance(item, list):
                    _compact_heads(item, found)
                continue
            match = _COMPACT_HEAD.match(key)
            if match:
                found.add(match.group(1))
            _compact_heads(item, found)
    elif isinstance(value, list):
        for item in value:
            _compact_heads(item, found)
    elif isinstance(value, str):
        match = _COMPACT_HEAD.match(value)
        if match:
            found.add(match.group(1))


def _declared_in_context(context: object) -> set[str]:
    declared: set[str] = set()
    if isinstance(context, dict):
        declared.update(key for key in context if not key.startswith("@"))
    elif isinstance(context, list):
        for item in context:
            declared |= _declared_in_context(item)
    return declared


def _with_unit_bindings(body: str, graph: Graph) -> str | None:
    """Reconcile a JSON-LD payload's ``@context`` with the unit's bindings.

    The mirror of :func:`_prefix_header` for the other syntax, and it does two
    things. A JSON-LD fix written in the prompt's vocabulary usually arrives
    with no ``@context``, and the JSON-LD processor then reads ``cd:sample_1``
    as an absolute IRI with scheme ``cd`` -- which parses, and is wrong; so
    prefixes the payload uses and does not declare are filled in from the unit
    graph, refined by the catalog map the unit loop installed.

    A prefix the payload *declares* to a namespace the unit already binds
    elsewhere is **overridden**. The critic is re-transcribing a namespace it
    was shown alongside the statements it is correcting, so a declaration that
    disagrees with the graph under repair is a transcription error rather than
    a second vocabulary -- and honouring it costs the whole fix: every term
    under that prefix becomes an IRI no catalog declares, the payload trips the
    unknown-term check, and the patch is rolled back carrying whatever it
    proposed. A fix that adds a measurement and a fix that adds the
    observation pointing at it are separate patches, so the rollback also
    leaves a dangling reference behind.

    Returns:
        The payload with bindings reconciled, or ``None`` when it is not JSON.
    """
    try:
        payload = json.loads(body)
    except ValueError:
        return None
    used: set[str] = set()
    _compact_heads(payload, used)
    document: dict[str, Any]
    if isinstance(payload, list):
        document = {"@graph": payload}
    elif isinstance(payload, dict):
        document = payload
    else:
        return None
    context = document.get("@context")
    bindings = _bindings_for_payload(graph)
    overridden = _override_conflicting_declarations(context, bindings)
    missing = {
        prefix: bindings[prefix]
        for prefix in sorted(used - _declared_in_context(context))
        if prefix in bindings
    }
    if not missing and not overridden:
        return body
    if context is None:
        document["@context"] = missing
    elif isinstance(context, dict):
        for prefix, namespace in missing.items():
            context.setdefault(prefix, namespace)
    elif isinstance(context, list):
        context.append(missing)
    else:
        document["@context"] = [context, missing]
    return json.dumps(document)


def _override_conflicting_declarations(
    context: object, bindings: dict[str, str]
) -> int:
    """Rewrite declared prefixes that disagree with ``bindings``, in place.

    Only absolute-IRI declarations are touched: a context entry mapping a term
    to a CURIE, or to a term-definition object, is not a prefix binding.

    Returns:
        How many declarations were overridden.
    """
    if isinstance(context, list):
        return sum(
            _override_conflicting_declarations(item, bindings) for item in context
        )
    if not isinstance(context, dict):
        return 0
    overridden = 0
    for prefix, declared in list(context.items()):
        if prefix.startswith("@") or prefix not in bindings:
            continue
        if not isinstance(declared, str) or "://" not in declared:
            continue
        if declared == bindings[prefix]:
            continue
        logger.debug(
            "Critic payload declares prefix %r as <%s>; the unit graph binds "
            "it to <%s> -- overriding the payload",
            prefix,
            declared,
            bindings[prefix],
        )
        context[prefix] = bindings[prefix]
        overridden += 1
    return overridden


def _is_absolute_iri(term: Node) -> bool:
    if not isinstance(term, URIRef):
        return True
    text = str(term)
    return bool(_SCHEME_WITH_AUTHORITY.match(text)) or text.lower().startswith(
        _OPAQUE_SCHEMES
    )


def _has_unexpanded_terms(parsed: Graph) -> bool:
    """Whether any subject, predicate or ``rdf:type`` object is still a CURIE.

    Checked after parsing in both syntaxes: a JSON-LD processor accepts
    ``prefix:local`` as an IRI, and Turtle accepts ``<prefix:local>``. Either
    way the statement names nothing in the graph, and a patch built from it
    would insert a ghost or delete nothing while reporting success.
    """
    for subject, predicate, obj in parsed:
        if not _is_absolute_iri(subject) or not _is_absolute_iri(predicate):
            return True
        if predicate == RDF.type and not _is_absolute_iri(obj):
            return True
    return False


def _has_malformed_iri(parsed: Graph) -> bool:
    """Whether any IRI, datatypes included, is one no ``IRIREF`` can hold.

    rdflib reads ``<a b>`` with only a warning; the update that would carry it
    into the unit graph cannot be written, so the payload is unparseable.
    """
    for triple in parsed:
        for term in triple:
            iri = term.datatype if isinstance(term, Literal) else term
            if isinstance(iri, URIRef) and not is_iriref_text(str(iri)):
                return True
    return False


@dataclass(frozen=True)
class _ParsedPayload:
    """A payload's triples, or the reason there are none."""

    graph: Graph | None = None
    #: The payload parsed but named a prefix nothing declared.
    unresolved_prefix: bool = False
    #: The payload parsed but typed a literal its lexical form cannot hold.
    quarantined_literal: bool = False


def _has_quarantined_literal(parsed: Graph) -> bool:
    """Whether any object literal fails XSD validation for its own datatype.

    The same test the render path applies to a fresh graph, applied to a fix
    payload. A ``"10^-15"^^xsd:decimal`` parses, so nothing stops it entering
    the unit graph -- where every later serialization, SPARQL compile and
    validation walk re-derives its value and rdflib logs the conversion
    failure again. Refusing the fix keeps the bad literal out of the graph
    instead of carrying it for the rest of the unit's life.
    """
    checked = RDFGraph()
    checked += parsed
    _, rejected = RDFGraph.partition_invalid_typed_literals(checked)
    return bool(rejected)


#: A blank node label as Turtle writes it: never ending in a dot, which ends
#: the statement.
_BNODE_LABEL = re.compile(r"_:([A-Za-z0-9_](?:[\w.-]*[\w-])?)")

#: Placeholder IRIs a shown blank node label is parsed as, then mapped back.
_SHOWN_BNODE = "urn:ontocast:shown-bnode:"


def _bind_shown_bnodes(body: str, shown: Mapping[str, BNode], *, iriref: bool) -> str:
    """Write each blank node label the prompt showed as a placeholder IRI.

    A parser scopes a label to its own document, so ``_:b1`` in a fix would
    otherwise be a new node, not the unit's node listed as ``_:b1``. Labels the
    prompt never showed stay blank nodes: the fix mints them.
    """

    def placeholder(match: re.Match[str]) -> str:
        label = match.group(1)
        if label not in shown:
            return match.group(0)
        iri = f"{_SHOWN_BNODE}{label}"
        return f"<{iri}>" if iriref else iri

    return _BNODE_LABEL.sub(placeholder, body) if shown else body


def _restore_shown_bnodes(parsed: Graph, shown: Mapping[str, BNode]) -> None:
    """Replace each placeholder IRI with the unit's blank node it stands for."""

    def node(term: Node) -> Node:
        text = str(term)
        if isinstance(term, URIRef) and text.startswith(_SHOWN_BNODE):
            return shown.get(text.removeprefix(_SHOWN_BNODE), term)
        return term

    for subject, predicate, obj in list(parsed):
        restored = (node(subject), predicate, node(obj))
        if restored != (subject, predicate, obj):
            parsed.remove((subject, predicate, obj))
            parsed.add(restored)


def _parse_payload(
    text: str | None, graph: Graph, shown: Mapping[str, BNode] | None = None
) -> _ParsedPayload:
    """Parse one fix payload, tolerating what models actually emit.

    Deliberately format-tolerant rather than format-dispatched: the payload's
    syntax is whatever the model chose, not what the deployment asked for.

    Args:
        text: ``correct_value`` (or a legacy ``incorrect_value``) as written.
        graph: The unit graph, for prefix bindings.
        shown: The blank node labels the prompt listed, each with the unit's
            node: a payload naming one means that node.

    A well-known term spelled in a variant of its namespace comes back in its
    canonical namespace, as the unit graph holds it.

    Returns:
        The parsed triples, or why there are none: an empty result for an
        unparseable or statement-less payload (an IRI no ``IRIREF`` can hold
        counts as unparseable), ``unresolved_prefix`` for one
        whose terms could not be expanded to IRIs, ``quarantined_literal``
        for one typing a literal its lexical form cannot hold.
    """
    body = (text or "").strip()
    if not body:
        return _ParsedPayload()
    labels = shown or {}
    if body[0] in "{[":
        bound = _with_unit_bindings(
            _bind_shown_bnodes(body, labels, iriref=False), graph
        )
        if bound is None:
            return _ParsedPayload()
        try:
            parsed = Graph()
            parsed.parse(data=bound, format="json-ld")
        except Exception:
            return _ParsedPayload()
        _restore_shown_bnodes(parsed, labels)
        # A JSON body that yields no statement -- a bare literal, or a node
        # reference with no predicates -- is not a patch, whatever it meant.
        if not len(parsed) or _has_malformed_iri(parsed):
            return _ParsedPayload()
        if _has_unexpanded_terms(parsed):
            return _ParsedPayload(unresolved_prefix=True)
        if _has_quarantined_literal(parsed):
            return _ParsedPayload(quarantined_literal=True)
        canonicalize_well_known_terms(parsed)
        return _ParsedPayload(graph=parsed)

    header = _prefix_header(graph)
    body = _bind_shown_bnodes(
        _drop_conflicting_prefix_declarations(body, graph), labels, iriref=True
    )
    for candidate in [
        *_terminator_candidates(body),
        *_terminator_candidates(_turtleize(body)),
    ]:
        try:
            parsed = Graph()
            parsed.parse(data=header + candidate, format="turtle")
        except Exception:
            continue
        _restore_shown_bnodes(parsed, labels)
        if len(parsed):
            if _has_malformed_iri(parsed):
                return _ParsedPayload()
            if _has_unexpanded_terms(parsed):
                return _ParsedPayload(unresolved_prefix=True)
            if _has_quarantined_literal(parsed):
                return _ParsedPayload(quarantined_literal=True)
            canonicalize_well_known_terms(parsed)
            return _ParsedPayload(graph=parsed)
    return _ParsedPayload()


def _parse_fragment(text: str | None, graph: Graph) -> Graph | None:
    """The triples of one fix payload, or ``None``; see :func:`_parse_payload`."""
    return _parse_payload(text, graph).graph


def _deletes_by_id(
    fix: TripleFix, graph: RDFGraph, index: TripleIndex
) -> tuple[list[Triple] | None, int]:
    """Resolve a fix's cited ids against the index it was shown.

    Returns ``(None, bad)`` when any cited id is unknown: a critique that names
    a statement the index never issued has lost track of the graph, and the
    honest response is to send the whole fix back rather than act on the part
    that happened to resolve.

    Ids are looked up in the index object handed to this call, which maps ids to
    the *terms* they stood for -- so a later renumbering cannot silently
    redirect them. What can still go stale is the graph, hence the membership
    check: a statement already gone is simply not deleted again.
    """
    resolved: list[Triple] = []
    bad = 0
    for triple_id in fix.triple_ids:
        triple = index.resolve(triple_id)
        if triple is None:
            bad += 1
            continue
        if triple in graph:
            resolved.append(triple)
    if bad:
        return None, bad
    return resolved, 0


#: Local names a critic gives the placeholder it mints for a number it could
#: not place: ``ignored_token_3``, ``typography_artifact_2``, ``token_12``.
_JUNK_LOCAL_NAME = re.compile(
    r"(ignored|typograph|artifact|placeholder|_token\b|token_)", re.IGNORECASE
)


def _junk_reason(inserts: list[Triple], graph: Graph) -> str | None:
    """Why the inserted statements mint a placeholder rather than a fact.

    Two shapes, both learned from what a critic writes when a coverage
    finding names a number it cannot place: a subject whose local name says
    it is an ignored token or artifact, and a *new* subject (nothing in the
    graph says anything about it) carrying only labels, comments or notes and
    no ``rdf:type``. Annotations added to a subject the graph already
    describes are a legitimate correction and pass.
    """
    subjects = {subject for subject, _, _ in inserts if isinstance(subject, URIRef)}
    for subject in subjects:
        if _JUNK_LOCAL_NAME.search(_local_name(str(subject))):
            return "placeholder_name"
    for subject in subjects:
        if (subject, None, None) in graph:
            continue
        predicates = {predicate for s, predicate, _ in inserts if s == subject}
        if RDF.type in predicates:
            continue
        if predicates and all(is_annotation(p) for p in predicates):
            return "annotation_only"
    return None


@dataclass
class _Candidate:
    """One fix reduced to the statements it would remove and add."""

    fix: TripleFix
    deletes: list[Triple] = field(default_factory=list)
    inserts: list[Triple] = field(default_factory=list)


def _bnode_closure(deletes: list[Triple], graph: RDFGraph) -> list[Triple]:
    """The fix's deletes plus every blank-node structure they would break.

    Deleting part of a blank node leaves the stub the ontology validator flags
    as a degenerate restriction: an ``owl:Restriction`` that constrains nothing,
    still hanging off its ``subClassOf`` edge. A structure (a restriction, a
    list, nested to any depth) goes whole or not at all; see
    :func:`~ontocast.onto.blank_structures.structure_closure`.
    """
    closure = structure_closure(graph, deletes)
    extra = sorted(closure.difference(deletes), key=lambda t: tuple(map(str, t)))
    return [*deletes, *extra]


def _subject_survives(
    subject: Node,
    graph: RDFGraph,
    deletes: list[Triple],
    inserted_subjects: set[Node],
) -> bool:
    """Whether anything is still said about ``subject`` after the pass."""
    if isinstance(subject, BNode):
        # A blank node has no identity of its own to orphan -- it exists only as
        # the object of the statement that references it, and the closure rule
        # above removes that edge too. Emptying one *is* deleting it, which is
        # the intended outcome, not the accident this check guards against.
        return True
    if subject in inserted_subjects:
        return True
    remaining = [
        triple
        for triple in graph.triples((subject, None, None))
        if triple not in deletes
    ]
    return bool(remaining)


def _screen(
    candidates: list[_Candidate],
    graph: RDFGraph,
    policy: CriticPatchPolicy,
) -> tuple[list[_Candidate], list[TripleFix], int, bool]:
    """Withhold the delete halves the policy does not allow.

    Returns the surviving candidates, the fixes pushed back to residual, how
    many delete halves were refused, and whether the share cap fired.
    """
    refused = 0
    residual: list[TripleFix] = []
    inserted_subjects = {
        subject for candidate in candidates for subject, _, _ in candidate.inserts
    }

    kept: list[_Candidate] = []
    for candidate in candidates:
        if not candidate.deletes:
            kept.append(candidate)
            continue

        candidate.deletes = _bnode_closure(candidate.deletes, graph)
        delete_subjects = {subject for subject, _, _ in candidate.deletes}

        if candidate.fix.action == "REPLACE" and not policy.allow_subject_rename:
            insert_subjects = {subject for subject, _, _ in candidate.inserts}
            if not delete_subjects <= insert_subjects:
                # Writing about a different subject than it removes: the fix's
                # real intent is to mint a new node, which a delete/insert pair
                # cannot express without leaving the new one bare.
                candidate.deletes = []
                refused += 1
                if not candidate.inserts:
                    residual.append(candidate.fix)
                    continue

        if candidate.fix.action == "REMOVE":
            orphaned = [
                subject
                for subject in delete_subjects
                if not _subject_survives(
                    subject, graph, candidate.deletes, inserted_subjects
                )
            ]
            if orphaned:
                # Removing the last statement about a node deletes the node.
                # The repair contract is to correct a statement in place, so a
                # fix that empties a subject is asking for something else and
                # goes back for judgement rather than being carried out.
                candidate.deletes = []
                refused += 1
                residual.append(candidate.fix)
                continue

        kept.append(candidate)

    total_deletes = {triple for candidate in kept for triple in candidate.deletes}
    capped = False
    allowance = max(policy.min_deletes, policy.max_delete_share * len(graph))
    if len(total_deletes) > allowance:
        # Over the cap every fix that removes something goes back whole. The
        # previous rule kept the insert halves, which turned a REPLACE into an
        # ADD: the new value landed beside the old one instead of in its
        # place, and a REMOVE simply vanished. Pure additions are still worth
        # having -- they add rather than destroy -- so those stay.
        capped = True
        survivors: list[_Candidate] = []
        for candidate in kept:
            if candidate.deletes:
                residual.append(candidate.fix)
            else:
                survivors.append(candidate)
        kept = survivors

    return kept, residual, refused, capped


def compile_critic_fixes(
    fixes: Sequence[TripleFix],
    graph: RDFGraph,
    *,
    index: TripleIndex | None = None,
    policy: CriticPatchPolicy | None = None,
) -> CompiledFixes:
    """Split a critique into a mechanical patch and the fixes needing a render.

    Args:
        fixes: Fixes from the critique report, in the order proposed.
        graph: The rendered unit graph the fixes refer to.
        index: The ids handed to the critic for this graph. When present, a fix
            that cites ids is resolved by lookup; the requoting path is the
            fallback for a fix that cites none.
        policy: Limits on what the patch may destroy. ``None`` uses the
            defaults, which are the facts-side ones.

    Returns:
        CompiledFixes: ``update`` is delete-then-insert over the fixes in
        ``applied``; ``residual`` holds what needs judgement, ``noop`` what asks
        for nothing.
    """
    active = policy if policy is not None else CriticPatchPolicy()
    candidates: list[_Candidate] = []
    residual: list[TripleFix] = []
    noop: list[TripleFix] = []
    bad_index_refs = 0
    unresolved_prefix = 0
    junk_refused = 0
    quarantined_literal = 0
    shown = (
        {str(label): node for node, label in index.bnode_labels.items()}
        if index is not None
        else {}
    )

    for fix in fixes:
        parsed_correct = _parse_payload(fix.correct_value, graph, shown)
        correct = parsed_correct.graph
        # A payload that named an unexpandable prefix is counted once per fix,
        # and only when the fix needed that payload: a REMOVE cited by id is
        # carried out whatever its unused correct_value says.
        unresolved = parsed_correct.unresolved_prefix and fix.action != "REMOVE"
        # A payload holding an invalid typed literal yields no graph, so an
        # ADD or REPLACE built on it has nothing to insert and falls through
        # to residual below. Counted here, once, where the reason is still
        # known -- and, as with an unresolved prefix, only when the fix needed
        # the payload at all.
        if parsed_correct.quarantined_literal and fix.action != "REMOVE":
            logger.info(
                "Critic fix refused (quarantined_literal): %s", fix.correct_value
            )
            quarantined_literal += 1
        insert_triples = (
            [triple for triple in correct if triple not in graph] if correct else []
        )
        if fix.action in ("ADD", "REPLACE") and insert_triples:
            junk = _junk_reason(insert_triples, graph)
            if junk is not None:
                # Whole fix back, delete half included: carrying out the
                # removal alone would be the delete-only edit the rollback
                # exists to undo.
                logger.info("Critic fix refused (%s): %s", junk, fix.correct_value)
                junk_refused += 1
                residual.append(fix)
                continue

        matched: list[Triple] = []
        if fix.action in ("REMOVE", "REPLACE"):
            if index is not None and fix.triple_ids:
                by_id, bad = _deletes_by_id(fix, graph, index)
                bad_index_refs += bad
                if by_id is None:
                    unresolved_prefix += int(unresolved)
                    residual.append(fix)
                    continue
                matched = by_id
            else:
                # Fallback for a fix that cites no id. The quoted statements must
                # all be present: a misquote has misunderstood the graph, and
                # acting on it would delete something the critic never looked at.
                parsed_incorrect = _parse_payload(fix.incorrect_value, graph, shown)
                incorrect = parsed_incorrect.graph
                unresolved = unresolved or parsed_incorrect.unresolved_prefix
                quoted = (
                    [triple for triple in incorrect if triple in graph]
                    if incorrect
                    else []
                )
                if not quoted or len(quoted) != len(incorrect or []):
                    unresolved_prefix += int(unresolved)
                    residual.append(fix)
                    continue
                matched = quoted

        # A fix that removes exactly what it re-adds changes nothing. Left in
        # `residual` it would ask the next pass to redo nothing; applied, it
        # would inflate the count of fixes that "landed".
        if matched and set(matched) == set(correct or []):
            noop.append(fix)
            continue

        if fix.action == "REMOVE":
            if not matched:
                residual.append(fix)
                continue
            candidates.append(_Candidate(fix=fix, deletes=matched))
        elif fix.action == "ADD":
            if not insert_triples:
                unresolved_prefix += int(unresolved)
                residual.append(fix)
                continue
            candidates.append(_Candidate(fix=fix, inserts=insert_triples))
        elif fix.action == "REPLACE":
            if not matched or not correct:
                unresolved_prefix += int(unresolved)
                residual.append(fix)
                continue
            candidates.append(
                _Candidate(fix=fix, deletes=matched, inserts=list(correct))
            )
        else:
            residual.append(fix)

    kept, screened_out, refused, capped = _screen(candidates, graph, active)
    residual.extend(screened_out)

    deletes = RDFGraph()
    inserts = RDFGraph()
    applied: list[TripleFix] = []
    patches: list[FixPatch] = []
    for candidate in kept:
        if not candidate.deletes and not candidate.inserts:
            residual.append(candidate.fix)
            continue
        fix_deletes = RDFGraph()
        fix_inserts = RDFGraph()
        for triple in candidate.deletes:
            fix_deletes.add(triple)
        for triple in candidate.inserts:
            fix_inserts.add(triple)
        # Delete-then-insert leaves a triple on both sides present either way,
        # so dropping it from the delete side changes nothing and keeps the
        # patch honest about what it removes.
        for triple in fix_inserts:
            fix_deletes.remove(triple)
        operations: list[TripleOp] = []
        if len(fix_deletes):
            operations.append(TripleOp(type="delete", graph=fix_deletes))
        if len(fix_inserts):
            operations.append(TripleOp(type="insert", graph=fix_inserts))
        if not operations:
            noop.append(candidate.fix)
            continue
        patches.append(
            FixPatch(
                fix=candidate.fix,
                update=GraphUpdate(triple_operations=operations),
                deletes=len(fix_deletes),
                inserts=len(fix_inserts),
            )
        )
        applied.append(candidate.fix)
        for triple in fix_deletes:
            deletes.add(triple)
        for triple in fix_inserts:
            inserts.add(triple)

    for triple in inserts:
        deletes.remove(triple)

    if not patches:
        return CompiledFixes(
            residual=residual,
            noop=noop,
            bad_index_refs=bad_index_refs,
            delete_capped=capped,
            deletes_refused=refused,
            unresolved_prefix=unresolved_prefix,
            junk_refused=junk_refused,
            quarantined_literal=quarantined_literal,
        )

    combined: list[TripleOp] = []
    if len(deletes):
        combined.append(TripleOp(type="delete", graph=deletes))
    if len(inserts):
        combined.append(TripleOp(type="insert", graph=inserts))
    logger.info(
        "Critic fixes: %d compiled to patches (-%d/+%d triples), "
        "%d need a render, %d asked for no change, %d delete half(s) refused, "
        "%d refused as placeholders, %d with an unresolved prefix, "
        "%d with a quarantined literal%s",
        len(applied),
        len(deletes),
        len(inserts),
        len(residual),
        len(noop),
        refused,
        junk_refused,
        unresolved_prefix,
        quarantined_literal,
        " (delete-share cap fired)" if capped else "",
    )
    return CompiledFixes(
        update=GraphUpdate(triple_operations=combined),
        patches=patches,
        applied=applied,
        residual=residual,
        noop=noop,
        bad_index_refs=bad_index_refs,
        delete_capped=capped,
        deletes_refused=refused,
        unresolved_prefix=unresolved_prefix,
        junk_refused=junk_refused,
        quarantined_literal=quarantined_literal,
    )


def apply_compiled_patch(graph: RDFGraph, update: GraphUpdate) -> None:
    """Apply a compiled patch to ``graph`` in place, deletes before inserts.

    The ordering is the one :meth:`GraphUpdateRenderReport.to_graph_update`
    fixes, and the operations are the same ``TripleOp``s a render produces --
    this is the render's apply step over an in-memory graph, not a second way
    to mutate one.

    Args:
        graph: The unit graph to patch.
        update: The compiled patch.
    """
    for operation in update.triple_operations:
        if operation.type == "delete":
            for triple in operation.graph:
                graph.remove(triple)
        else:
            for triple in operation.graph:
                graph.add(triple)
