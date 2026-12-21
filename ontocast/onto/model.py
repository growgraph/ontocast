import re
from collections.abc import Sequence
from enum import StrEnum
from typing import Generic, Literal, TypeVar

from pydantic import (
    BaseModel,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from ontocast.onto.identity import validate_minted_ontology_id
from ontocast.onto.llm_graph_payload import LLMGraphWire
from ontocast.onto.rdfgraph import RDFGraph
from ontocast.onto.sparql_models import GraphUpdate, TripleOp


def _coerce_free_text(v: object) -> str:
    """Coerce LLM free-text output to a string.

    Several providers answer a single-string field with a bulleted list. The
    content is usable as-is, so join it rather than rejecting the whole report
    and burning a retry.
    """
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, list | tuple):
        return "\n".join(part for part in (str(item).strip() for item in v) if part)
    return str(v)


class BasePydanticModel(BaseModel):
    """Shared base for the pipeline's Pydantic models.

    Carries no behaviour of its own since the JSON save/load helpers were
    removed with their only consumer; it is kept as the common ancestor the
    state and report models already declare.
    """

    def __init__(self, **kwargs):
        """Initialize the model with given keyword arguments."""
        super().__init__(**kwargs)


def create_ontology_selector_report_model(
    num_ontologies: int,
) -> type[BasePydanticModel]:
    """Create a dynamic OntologySelectorReport model with answer_index constraint.

    The answer_index field is constrained to be between 1 and num_ontologies + 1,
    where:
    - 1 to num_ontologies: corresponds to the ontology at that index (1-based)
    - num_ontologies + 1: represents "None" (no suitable ontology)

    Args:
        num_ontologies: The number of ontologies in the selection list.

    Returns:
        A dynamically created Pydantic model class with the appropriate constraint.
    """
    max_index = num_ontologies + 1

    class OntologySelectorReport(BasePydanticModel):
        """Report from ontology selection process.

        Attributes:
            answer_index: Index of the selected option (1-based).
                1 to num_ontologies: select the ontology at that position.
                num_ontologies + 1: select None (no suitable ontology).
        """

        answer_index: int = Field(
            ge=1,
            le=max_index,
            description=(
                f"Index of the selected ontology from the numbered list (1-{num_ontologies}) "
                f"or {max_index} for 'None' (no suitable ontology). "
                f"Use the number corresponding to your choice from the list."
            ),
        )

    # Set the class name for better error messages
    OntologySelectorReport.__name__ = f"OntologySelectorReport_{num_ontologies}"
    return OntologySelectorReport


# Keep a base class for backward compatibility and type hints
class OntologySelectorReport(BasePydanticModel):
    """Base class for ontology selection report.

    Note: Use create_ontology_selector_report_model() to create
    a model with the correct answer_index constraint.
    """

    answer_index: int = Field(
        description="Index of the selected ontology from the numbered list (1-based). "
        "The maximum value depends on the number of ontologies available."
    )


class ExternalEvidenceRequest(BaseModel):
    """Node-level request for optional web search.

    Nodes use this to explicitly signal whether downstream evidence planning/fetching
    should run for another pass.
    """

    initiate_search: bool = Field(
        default=False,
        description="Whether this node requests external evidence before retrying.",
    )
    rationale: str = Field(
        default="",
        description="Short reason explaining why search is needed (or not needed).",
    )
    query_hints: list[str] = Field(
        default_factory=list,
        description="Optional focused query hints for planner targeting.",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence in this search decision.",
    )

    @field_validator("rationale", mode="before")
    @classmethod
    def coerce_rationale(cls, v: object) -> str:
        return _coerce_free_text(v)

    @field_validator("query_hints", mode="before")
    @classmethod
    def normalize_query_hints(cls, value: object) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            return []
        normalized: list[str] = []
        for item in value:
            if not isinstance(item, str):
                continue
            hint = " ".join(item.split()).strip()
            if hint:
                normalized.append(hint)
        return normalized


class FactsRenderReport(BaseModel):
    """Facts rendering output with optional search decision."""

    semantic_graph: LLMGraphWire = Field(
        default_factory=RDFGraph,
        description=(
            "Semantic triples (facts) representing the document. "
            "Encoding is defined by deployment llm_graph_format and OUTPUT INSTRUCTION."
        ),
    )
    external_evidence_request: ExternalEvidenceRequest = Field(
        default_factory=ExternalEvidenceRequest,
        description="Optional request to run web search before retrying.",
    )

    @model_validator(mode="before")
    @classmethod
    def _flatten_legacy_facts_report(cls, data: object) -> object:
        if not isinstance(data, dict) or "facts_report" not in data:
            return data
        payload = dict(data)
        nested = payload.pop("facts_report")
        if isinstance(nested, dict):
            for key, value in nested.items():
                if key not in payload:
                    payload[key] = value
        return payload


class GraphUpdateRenderReport(BaseModel):
    """Ontology render output: the triples to insert and the triples to delete."""

    # The docstring above is sent to the model as the schema description, so
    # the contract lives in this comment. The wire is flat, two sibling graph
    # fields like FactsRenderReport, with no wrapper and no list: models close a
    # single-element list around one long graph with mismatched brackets. The
    # ordered TripleOp patch is internal (see to_graph_update).

    insert_graph: LLMGraphWire = Field(
        default_factory=RDFGraph,
        description=(
            "Triples to ADD. Encoding is defined by deployment llm_graph_format "
            "and OUTPUT INSTRUCTION. Omit or leave empty when adding nothing."
        ),
    )
    delete_graph: LLMGraphWire = Field(
        default_factory=RDFGraph,
        description=(
            "Triples to REMOVE, matching the stored triples exactly. Encoding is "
            "defined by deployment llm_graph_format and OUTPUT INSTRUCTION. Omit "
            "or leave empty when removing nothing."
        ),
    )
    external_evidence_request: ExternalEvidenceRequest = Field(
        default_factory=ExternalEvidenceRequest,
        description="Optional request to run web search before retrying.",
    )

    def to_graph_update(self) -> GraphUpdate:
        """Compile the wire payload into an ordered patch.

        Deletes are ordered before inserts, and an empty side contributes no
        operation. Interleaving the two within a single render is not
        expressible on this wire: it would only matter for a patch that removes
        and re-adds the same triple, which nets out to nothing.
        """
        operations: list[TripleOp] = []
        if len(self.delete_graph) > 0:
            operations.append(TripleOp(type="delete", graph=self.delete_graph))
        if len(self.insert_graph) > 0:
            operations.append(TripleOp(type="insert", graph=self.insert_graph))
        return GraphUpdate(triple_operations=operations)


class TripleFix(BaseModel):
    """A single actionable correction to an RDF facts or ontology graph.

    ``incorrect_value`` / ``correct_value`` are plain strings; encoding follows
    deployment ``llm_graph_format`` and GRAPH FORMAT INSTRUCTION.
    """

    text_fragment: str = Field(
        description="Exact quote from source text justifying this change"
    )

    action: Literal["ADD", "REMOVE", "REPLACE"] = Field(
        description=(
            "Type of fix:\n"
            "- ADD: Add new triple, prefix declaration, or missing information\n"
            "- REMOVE: Delete incorrect or redundant triple\n"
            "- REPLACE: Substitute one entity, property, or literal for another"
        )
    )

    severity: Literal["critical", "important", "minor"] = Field(
        description=(
            "Severity level: "
            "'critical' (breaks semantic graph), "
            "'important' (significant gap), or "
            "'minor' (polish). "
            "Note: 'major' will be automatically converted to 'important'."
        )
    )

    @field_validator("severity", mode="before")
    @classmethod
    def normalize_severity(cls, v: str) -> str:
        """Normalize severity values to accepted literals.

        Maps 'major' to 'important' for backward compatibility with prompts
        that use 'major' terminology. This allows the LLM to use either term.
        """
        if isinstance(v, str):
            v_lower = v.lower().strip()
            if v_lower == "major":
                return "important"
            # Return as-is if already valid (will be validated by Literal)
            return v
        return v

    target: str | None = Field(
        default=None,
        description=(
            "What is being fixed. Examples:\n"
            "- 'triple' (for triple-level changes)\n"
            "- 'entity' (replacing cd: with ontology entity)\n"
            "- 'property' (using correct property)\n"
            "- 'datatype' (fixing literal type)\n"
            "- 'prefix' (adding namespace declaration)\n"
            "- 'language_tag' (adding/fixing @lang)"
        ),
    )

    triple_ids: list[int] = Field(
        default_factory=list,
        description=(
            "Ids of the statements this fix removes, taken from the bracketed "
            "numbers in the graph chapter. REQUIRED for REMOVE and REPLACE. "
            "Cite the id; never retype the statement."
        ),
    )

    @field_validator("triple_ids", mode="before")
    @classmethod
    def coerce_triple_ids(cls, v: object) -> object:
        """Accept the shapes providers actually return for a list of ints.

        A bare ``12``, a string ``"12"``, a stringified list ``"[12, 13]"`` and a
        list of strings all mean the same thing. This field is the only way a
        REMOVE or REPLACE can address anything, so a formatting quirk here would
        discard the fix -- and, because the report validates as a whole, every
        other fix alongside it.
        """
        if v is None:
            return []
        if isinstance(v, int) and not isinstance(v, bool):
            return [v]
        if isinstance(v, str):
            v = [part for part in re.split(r"[^0-9]+", v) if part]
        if not isinstance(v, (list, tuple, set)):
            return v
        ids: list[int] = []
        for item in v:
            if isinstance(item, bool):
                continue
            if isinstance(item, int):
                ids.append(item)
                continue
            if isinstance(item, str):
                digits = "".join(ch for ch in item if ch.isdigit())
                if digits:
                    ids.append(int(digits))
        return ids

    incorrect_value: str | None = Field(
        default=None,
        description=(
            "Legacy. Prefer `triple_ids`. Only consulted when a REMOVE or "
            "REPLACE cites no ids, because a retyped statement matches the "
            "stored one a minority of the time."
        ),
    )

    correct_value: str | None = Field(
        default=None,
        description=(
            "Proposed correct triple/entity/value (for ADD and REPLACE). "
            "Encoding is defined by deployment llm_graph_format and GRAPH FORMAT INSTRUCTION."
        ),
    )

    explanation: str = Field(
        default="",
        description=(
            "Why this fix is needed. Examples:\n"
            "- 'Missing xsd:date datatype for temporal literal'\n"
            "- 'Namespace prefix fca: not declared'\n"
            "- 'Property onto:decidedBy is canonical, not cd:judgedBy'"
        ),
    )

    @field_validator("text_fragment", "explanation", mode="before")
    @classmethod
    def coerce_free_text(cls, v: object) -> str:
        """Coerce the two free-text fields.

        A provider answering either with a bulleted list would otherwise raise
        and discard the whole critique report. ``explanation`` defaults to empty:
        a fix is actionable without it, and a report missing it is not worth a
        second call. Deliberately
        not applied to ``incorrect_value``/``correct_value``: those carry graph
        syntax, where joining a list would corrupt the payload rather than
        recover it.
        """
        return _coerce_free_text(v)

    def to_markdown(self) -> str:
        """Convert this TripleFix to markdown format.

        Returns:
            Markdown formatted string representing this fix.
        """
        lines = []

        # Add the action and target
        action_text = f"**{self.action}**"
        if self.target:
            action_text += f" ({self.target})"
        lines.append(f"- {action_text}")

        # Add text fragment if available
        if self.text_fragment:
            lines.append(f'  - **Source text:** "{self.text_fragment}"')

        # Add the addressed statements for REMOVE and REPLACE actions
        if self.action in ["REMOVE", "REPLACE"]:
            if self.triple_ids:
                cited = ", ".join(str(triple_id) for triple_id in self.triple_ids)
                lines.append(f"  - **Statements:** `[{cited}]`")
            elif self.incorrect_value:
                lines.append(f"  - **Current (incorrect):** `{self.incorrect_value}`")

        # Add correct value for ADD and REPLACE actions
        if self.action in ["ADD", "REPLACE"] and self.correct_value:
            lines.append(f"  - **Proposed (correct):** `{self.correct_value}`")

        # Add explanation
        if self.explanation:
            lines.append(f"  - **Reason:** {self.explanation}")

        return "\n".join(lines)


def _coerce_critique_score(v: object) -> float:
    """Coerce LLM score output (may be a JSON string) to float."""
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return 0.0
    try:
        return float(str(v))
    except (TypeError, ValueError):
        return 0.0


class OntologyCritiqueReport(BaseModel):
    """Report from ontology update critique process."""

    success: bool = Field(
        description="True if the presented ontology is appropriate, complete, consistent and represents well the domain of the provided text, False otherwise."
    )
    score: float = Field(
        ge=0,
        le=100,
        description="Score 0-100 for how well the presented ontology serves as the ontology for the document. 0 is the worst, 100 is the best.",
    )

    @field_validator("score", mode="before")
    @classmethod
    def coerce_score(cls, v: object) -> float:
        return _coerce_critique_score(v)

    actionable_ontology_fixes: list[TripleFix] = Field(
        default_factory=list,
        description=(
            "List of specific fixes to correct the ontology graph. "
            "For each fix, provide text evidence, action type, and relevant triples "
            "in deployment graph syntax (Turtle or JSON-LD per output instructions)."
        ),
    )

    systemic_critique_summary: str = Field(
        default="",
        description="A high-level summary of systemic deficiencies in the ontology (e.g., poor hierarchy structure, redundant concepts, lack of appropriate granularity, or general failures in Domain Coverage). This addresses strategic issues beyond individual term fixes.",
    )

    @field_validator("systemic_critique_summary", mode="before")
    @classmethod
    def coerce_systemic_critique_summary(cls, v: object) -> str:
        return _coerce_free_text(v)

    external_evidence_request: ExternalEvidenceRequest = Field(
        default_factory=ExternalEvidenceRequest,
        description="Optional request to run web search before retrying.",
    )


class FactsCritiqueReport(BaseModel):
    success: bool = Field(
        description="True if the facts triples fully represent the document, False otherwise."
    )

    score: float = Field(
        ge=0,
        le=100,
        description=(
            "Score 0-100 for how well the triples of facts represent the original document. "
            "0 is the worst, 100 is the best."
        ),
    )

    @field_validator("score", mode="before")
    @classmethod
    def coerce_score(cls, v: object) -> float:
        return _coerce_critique_score(v)

    actionable_triple_fixes: list[TripleFix] = Field(
        default_factory=list,
        description=(
            "List of specific fixes to correct the facts graph. "
            "For each fix, provide text evidence, action type, and relevant triples "
            "in deployment graph syntax (Turtle or JSON-LD per output instructions)."
        ),
    )

    systemic_critique_summary: str = Field(
        default="",
        description=(
            "A high-level, non-itemized summary of systemic or pattern-based issues identified across the facts graph.\n"
            "Focus on strategic problems rather than individual triple fixes, such as:\n"
            "- Consistent failure to extract certain data types (e.g., dates, currencies)\n"
            "- Structural patterns like creating entities instead of reusing existing ontology entities\n"
            "- Repeated misinterpretation of specific ontology properties or classes\n"
            "- Missing coverage of entire categories of information\n\n"
            "This guides strategic improvements to the fact-extraction process."
        ),
    )

    @field_validator("systemic_critique_summary", mode="before")
    @classmethod
    def coerce_systemic_critique_summary(cls, v: object) -> str:
        return _coerce_free_text(v)

    external_evidence_request: ExternalEvidenceRequest = Field(
        default_factory=ExternalEvidenceRequest,
        description="Optional request to run web search before retrying.",
    )


class FactsDomainRepairReport(BaseModel):
    """Output of the facts domain-repair call.

    Each fix replaces one listed statement by the same subject and object
    linked through a property whose domain fits the subject; anything else is
    dropped before it is applied.
    """

    proposed_fixes: list[TripleFix] = Field(
        default_factory=list,
        description=(
            "One REPLACE per statement repaired, citing its id in `triple_ids`; "
            "`correct_value` is that statement with the same subject and "
            "object and the fitting property. A statement no property fits is "
            "left out."
        ),
    )


class FactsCompletionReport(BaseModel):
    """Output of the insert-only facts completion pass.

    Structurally the ADD-only slice of :class:`FactsCritiqueReport`: no
    ``success``/``score`` because this pass does not judge the render, and no
    ``systemic_critique_summary`` because there is nothing to summarize beyond
    the fixes themselves. No web-search request either -- the pass runs after
    the critic loop has already used its evidence budget.
    """

    proposed_fixes: list[TripleFix] = Field(
        default_factory=list,
        description=(
            "One fix per new subject closure, action ADD only -- never REMOVE "
            "or REPLACE, and `triple_ids` is unused. `correct_value` holds "
            "every triple the closure needs (rdf:type, the recovered "
            "fact, rdfs:label), attached to an existing catalog-typed "
            "subject when the EXISTING SUBJECTS chapter offers one for the "
            "same entity rather than minting a duplicate."
        ),
    )


class ExternalEvidenceHit(BaseModel):
    """Normalized external evidence hit metadata."""

    title: str = Field(default="")
    url: str = Field(default="")
    snippet: str = Field(default="")
    domain: str = Field(default="")


class ExternalEvidencePlan(BaseModel):
    """Structured plan for optional external evidence retrieval."""

    should_search: bool = Field(
        default=False,
        description="Whether external evidence retrieval should run for this node.",
    )
    rationale: str = Field(
        default="",
        description="Short explanation of why search is or is not needed.",
    )
    intent: Literal[
        "none",
        "definition",
        "disambiguation",
        "standard",
        "verification",
        "background",
    ] = Field(
        default="none",
        description="Primary reason for searching external evidence.",
    )
    confidence: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Confidence in the decision."
    )
    queries: list[str] = Field(
        default_factory=list, description="Targeted search queries."
    )

    @field_validator("rationale", mode="before")
    @classmethod
    def coerce_rationale(cls, v: object) -> str:
        """Mirror the coercion on ``ExternalEvidenceRequest.rationale``."""
        return _coerce_free_text(v)

    @field_validator("queries", mode="before")
    @classmethod
    def normalize_queries(cls, value: object) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            return []
        normalized: list[str] = []
        for item in value:
            if not isinstance(item, str):
                continue
            query = " ".join(item.split()).strip()
            if query:
                normalized.append(query)
        return normalized


class ExternalEvidenceCacheEntry(BaseModel):
    """Node-scoped external evidence planning/fetch outputs."""

    plan: ExternalEvidencePlan = Field(default_factory=ExternalEvidencePlan)
    hits: list[ExternalEvidenceHit] = Field(default_factory=list)
    text: str = Field(default="")
    source_count: int = Field(default=0, ge=0)
    domains: list[str] = Field(default_factory=list)


class CoreferenceCandidate(BaseModel):
    """A pair of unit-minted entities whose identity is put to the model.

    ``kind`` says why: ``overlap`` (named alike but not equally, so merging
    waits for a verdict), ``near_miss`` (refused for wording alone) or
    ``shared_link`` (same type, different units, pointing to one node by one
    predicate).
    """

    left: str
    right: str
    kind: Literal["overlap", "near_miss", "shared_link"]
    similarity: float = 0.0


class CoreferenceVerdict(BaseModel):
    """The model's answer for one numbered pair of entities."""

    pair: int = Field(description="The pair's number, as listed.")
    verdict: Literal["same", "different", "unsure"] = Field(
        description=(
            "'same' when both denote one real-world thing, 'different' when "
            "they denote distinct things, 'unsure' when the evidence does not "
            "decide."
        )
    )
    reason: str = Field(
        default="", max_length=300, description="One short sentence on why."
    )


class CoreferenceReport(BaseModel):
    """Verdicts for the pairs put to the model; a pair left out is 'unsure'."""

    verdicts: list[CoreferenceVerdict] = Field(default_factory=list)


class FactsIsolatedInstance(BaseModel):
    """An instance the served facts link to nothing, kept and listed.

    ``kind`` is read from structure, not vocabulary: ``holds_value`` when it
    carries a value or a non-annotation literal (a statement with no subject,
    such as an observation of nothing), ``other`` when it carries neither.
    """

    iri: str
    label: str = ""
    kind: Literal["holds_value", "other"]


class OntologyIdentityProposal(BaseModel):
    """What the model proposes for a document's home ontology.

    The IRI is never proposed: code mints it from ``ontology_id``. A handle
    the catalog list shows means the document extends that ontology; any other
    value names a new one and must be a mintable id. Validated with the
    context key ``catalog_handles`` (the shown handles); without it, only a
    mintable id passes.
    """

    ontology_id: str = Field(
        description=(
            "The handle of a catalog ontology to extend it, or a new short "
            "lowercase id (2-32 chars, letters, digits, '_' or '-', starting "
            "with a letter), e.g. 'abc' for a hypothetical A... B... C... Ontology."
        )
    )
    title: str = Field(
        min_length=1,
        max_length=200,
        description="Ontology title (a short noun phrase).",
    )
    description: str = Field(
        min_length=1,
        max_length=1200,
        description="3-4 sentences: domain, purpose, scope, applicability.",
    )

    @field_validator("ontology_id")
    @classmethod
    def _catalog_handle_or_mintable(cls, value: str, info: ValidationInfo) -> str:
        cleaned = value.strip()
        handles = (info.context or {}).get("catalog_handles", ())
        if cleaned in handles:
            return cleaned
        return validate_minted_ontology_id(cleaned)


TermKind = Literal["class", "object_property", "datatype_property"]

_TERM_KIND_ALIASES: dict[str, str] = {
    "class": "class",
    "owl_class": "class",
    "object_property": "object_property",
    "objectproperty": "object_property",
    "owl_objectproperty": "object_property",
    "property": "object_property",
    "relation": "object_property",
    "datatype_property": "datatype_property",
    "datatypeproperty": "datatype_property",
    "owl_datatypeproperty": "datatype_property",
    "data_property": "datatype_property",
    "attribute": "datatype_property",
}

_LOCAL_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def _coerce_term_kind(value: object) -> object:
    if not isinstance(value, str):
        return value
    key = re.sub(r"[\s\-:]+", "_", value.strip().casefold())
    return _TERM_KIND_ALIASES.get(key, key)


def _coerce_local_name(value: object) -> object:
    """CamelCase a local name the model wrote with spaces or punctuation."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if _LOCAL_NAME_RE.match(text):
        return text
    parts = [part for part in re.split(r"[^A-Za-z0-9]+", text) if part]
    if not parts:
        return text
    joined = parts[0] + "".join(part[:1].upper() + part[1:] for part in parts[1:])
    return joined.lstrip("0123456789") or joined


def _blank_to_none(value: object) -> object:
    if isinstance(value, str) and not value.strip():
        return None
    return value


class OntologyTermProposal(BaseModel):
    """One term the model proposes a document adds to its domain."""

    kind: TermKind = Field(
        description="'class', 'object_property' or 'datatype_property'."
    )
    label: str = Field(min_length=1, max_length=120, description="rdfs:label.")
    local_name: str = Field(
        description=(
            "Local name in the home namespace: PascalCase for a class, "
            "camelCase for a property, letters and digits only."
        )
    )
    parent: str | None = Field(
        default=None,
        description=(
            "Superclass (class) or superproperty (property): a term listed in "
            "the catalog, a well-known vocabulary term, or another proposal's "
            "local name. Empty for none."
        ),
    )
    domain: str | None = Field(
        default=None,
        description=(
            "Property only: the most specific class every subject of the "
            "property belongs to (a catalog term, a well-known term or another "
            "proposal's local name). Thing, Concept or an Agent class only "
            "when nothing more specific fits. Empty for a class."
        ),
    )
    range: str | None = Field(
        default=None,
        description=(
            "Property only: the most specific class every value belongs to, "
            "or an XSD datatype for a datatype property. For values from a "
            "fixed list, a proposed class of those values under skos:Concept. "
            "Thing, Concept or an Agent class only when nothing more specific "
            "fits. Empty for a class."
        ),
    )
    unit: str | None = Field(
        default=None,
        description=(
            "Datatype property with a numeric range only: the unit its values "
            "are stated in, as the text writes it (e.g. 'metres per second'). "
            "Empty for a pure number: a count, a ratio, a score."
        ),
    )
    definition: str = Field(
        default="",
        max_length=600,
        description="One sentence: what any instance of the term is, domain-wide.",
    )
    reuse: str | None = Field(
        default=None,
        description=(
            "A listed catalog term or well-known term that already names this "
            "concept. Set it instead of minting; leave empty for a new term."
        ),
    )
    justification: str = Field(
        default="",
        max_length=400,
        description=(
            "Why a second document in the domain would use this term: not "
            "why this document mentions it."
        ),
    )

    _kind = field_validator("kind", mode="before")(_coerce_term_kind)
    _local = field_validator("local_name", mode="before")(_coerce_local_name)
    _parent = field_validator(
        "parent", "reuse", "domain", "range", "unit", mode="before"
    )(_blank_to_none)
    _free = field_validator("definition", "justification", mode="before")(
        _coerce_free_text
    )

    @field_validator("local_name")
    @classmethod
    def _valid_local_name(cls, value: str) -> str:
        if not _LOCAL_NAME_RE.match(value):
            raise ValueError(f"local_name {value!r} is not a letter-led identifier")
        return value


class OntologyPlanReport(BaseModel):
    """The model's proposal list for one document: the plan's wire form."""

    proposals: list[OntologyTermProposal] = Field(default_factory=list)


class OntologyPlanTerm(BaseModel):
    """One accepted plan entry, after the model-free catalog check."""

    kind: TermKind
    label: str
    local_name: str
    #: The term's IRI: the home namespace plus the local name for a minted
    #: term, the catalog or well-known IRI for a reused one.
    iri: str
    decision: Literal["mint", "reuse"]
    parent_iri: str | None = None
    #: A minted property's planned ``rdfs:domain`` / ``rdfs:range``: a known
    #: class or another plan entry.
    domain_iri: str | None = None
    range_iri: str | None = None
    definition: str = ""
    #: Catalog terms near this one by the vector index, ``(iri, label)``; shown
    #: to the renderer and to consolidation as reuse candidates.
    nearest: list[tuple[str, str]] = Field(default_factory=list)


class OntologyPlan(BaseModel):
    """A document's accepted plan: the terms its units may mint or must reuse."""

    terms: list[OntologyPlanTerm] = Field(default_factory=list)
    #: Proposals refused by the check, with the reason, for telemetry.
    rejected: list[tuple[str, str]] = Field(default_factory=list)
    #: Proposals turned into a reuse because their name matched a catalog term.
    resolved_to_catalog: int = 0
    #: Planned domains and ranges that name only a generic upper class; kept.
    generic_sides: int = 0
    #: Properties proposed as object properties over a datatype range, minted
    #: as datatype properties.
    datatype_kinds: int = 0
    #: Numeric datatype properties planned with a unit, minted instead as
    #: object properties whose values are quantity values.
    quantity_properties: int = 0
    #: The CURIE prefixes the plan was made under, prefix to namespace; the
    #: prompts that show the plan use them.
    prefixes: dict[str, str] = Field(default_factory=dict)

    def minted(self) -> list[OntologyPlanTerm]:
        """Terms the document may mint."""
        return [term for term in self.terms if term.decision == "mint"]

    def reused(self) -> list[OntologyPlanTerm]:
        """Terms the document must reuse instead of minting."""
        return [term for term in self.terms if term.decision == "reuse"]


TermActionKind = Literal[
    "keep", "merge_into", "generalise_to", "demote_to_property_value", "drop"
]

_TERM_ACTION_ALIASES: dict[str, str] = {
    "keep": "keep",
    "merge": "merge_into",
    "merge_into": "merge_into",
    "reuse": "merge_into",
    "generalise": "generalise_to",
    "generalize": "generalise_to",
    "generalise_to": "generalise_to",
    "generalize_to": "generalise_to",
    "demote": "demote_to_property_value",
    "demote_to_value": "demote_to_property_value",
    "demote_to_property_value": "demote_to_property_value",
    "drop": "drop",
    "remove": "drop",
    "delete": "drop",
}


def _coerce_term_action(value: object) -> object:
    if not isinstance(value, str):
        return value
    key = re.sub(r"[\s\-]+", "_", value.strip().casefold())
    return _TERM_ACTION_ALIASES.get(key, key)


class OntologyTermAction(BaseModel):
    """One decision about a minted term.

    ``keep`` leaves it; ``merge_into`` replaces it by ``target`` everywhere;
    ``generalise_to`` makes ``target`` its only parent; ``demote_to_property_value``
    turns a class into a SKOS concept (a value of some property); ``drop``
    removes it and every triple naming it.
    """

    term: str = Field(description="The term's IRI or CURIE, as listed.")
    action: TermActionKind = Field(
        description=(
            "'keep', 'merge_into', 'generalise_to', "
            "'demote_to_property_value' or 'drop'."
        )
    )
    target: str | None = Field(
        default=None,
        description=(
            "For merge_into and generalise_to: a listed term, catalog term or "
            "well-known term. Empty otherwise."
        ),
    )
    rationale: str = Field(default="", max_length=300)

    _action = field_validator("action", mode="before")(_coerce_term_action)
    _target = field_validator("target", mode="before")(_blank_to_none)
    _rationale = field_validator("rationale", mode="before")(_coerce_free_text)


class OntologyConsolidationReport(BaseModel):
    """Term actions for one batch of minted terms."""

    actions: list[OntologyTermAction] = Field(default_factory=list)


class FreshOntologyRenderReport(BaseModel):
    """A fresh ontology's terms, rendered under the document's home ontology."""

    graph: LLMGraphWire = Field(
        default_factory=RDFGraph,
        description=(
            "Classes, properties and axioms under the home ontology's namespace. "
            "No owl:Ontology header: identity and versioning are written by code."
        ),
    )
    external_evidence_request: ExternalEvidenceRequest = Field(
        default_factory=ExternalEvidenceRequest,
        description="Optional request to run web search before retrying.",
    )


class FactsUnitFindingKind(StrEnum):
    """Kinds of deterministic per-unit facts findings."""

    QUARANTINED_LITERAL = "quarantined_literal"
    UNKNOWN_TERM = "unknown_term"
    PROPERTY_ALIAS = "property_alias"
    CLOSED_RANGE_LITERAL = "closed_range_literal"
    LITERAL_TYPE_OBJECT = "literal_type_object"
    #: A compact IRI written as a plain string on an IRI-valued position,
    #: coerced back to the IRI. Repair-only: never raised as a finding.
    COMPACT_IRI_LITERAL = "compact_iri_literal"
    #: An ``rdf:type`` the ontology context entails through a predicate's
    #: ``rdfs:domain`` or ``rdfs:range``, materialised on the node.
    #: Repair-only: never raised as a finding.
    ENTAILED_TYPE = "entailed_type"
    #: A triple both of whose ends contradict its predicate's domain and
    #: range as written and fit them swapped, turned around.
    #: Repair-only: never raised as a finding.
    TRIPLE_REVERSED = "triple_reversed"
    #: A class that exists nowhere, written as an ``rdf:type`` object,
    #: rewritten to the one catalog class with exactly its local name.
    #: Repair-only: never raised as a finding.
    CLASS_ALIAS = "class_alias"
    #: A node written on a well-known datatype property, moved to the object
    #: property its vocabulary pairs with it (``sosa:hasSimpleResult`` ->
    #: ``sosa:hasResult``). Repair-only: never raised as a finding.
    PAIRED_OBJECT_PROPERTY = "paired_object_property"
    NUMERIC_COVERAGE = "numeric_coverage"
    LABEL_ONLY_NUMBER = "label_only_number"
    SCALAR_AS_BOUNDS = "scalar_as_bounds"
    #: A number of a value that neither the value's label nor the unit's
    #: text writes in digits.
    UNGROUNDED_NUMBER = "ungrounded_number"
    #: An individual of a value (on a property whose range is a closed class)
    #: that a catalog cue written next to the value's number contradicts.
    CONTRADICTED_INDIVIDUAL = "contradicted_individual"
    DOMAIN_VIOLATION = "domain_violation"
    #: A fact-namespace instance with no ``rdf:type`` naming a concrete class
    #: outside the fact namespaces (a metaclass or ``owl:Thing`` is no type).
    UNTYPED_INSTANCE = "untyped_instance"
    #: A statement that states a value without a role its class requires
    #: (its subject, its property, or a link a catalog restriction requires),
    #: or a value linked to no other instance. ``facet`` names the role.
    MISSING_ROLE = "missing_role"
    #: A link playing a statement role (subject, property, result, context)
    #: whose statement end is a node its declared side admits none of the
    #: types of: a value, subject or property held by what is not a
    #: statement. ``facet`` names the role; ``subject``, ``predicate`` and
    #: ``value`` the link.
    ROLE_OUTSIDE_STATEMENT = "role_outside_statement"
    #: A value node that states nothing: no triple but its types and
    #: annotations.
    EMPTY_VALUE = "empty_value"
    #: Results reported for one property node, or by one statement, in
    #: measurement units of different dimensions, where the catalog declares
    #: what the property measures (a quantity kind or an applicable unit).
    #: ``suggestions`` names the statements whose results disagree with it.
    DIMENSION_CONFLICT = "dimension_conflict"
    #: The render used no term from the ontology it was given. Not a
    #: property of any single triple, so no other kind can express it.
    DOMAIN_ADHERENCE = "domain_adherence"
    #: Not machine-found: a fix the LLM critic proposed, carried through the
    #: same patch pipeline as the deterministic findings.
    CRITIC_FIX = "critic_fix"


FindingKindT = TypeVar("FindingKindT", bound=StrEnum)


class UnitFinding(BaseModel, Generic[FindingKindT]):
    """One deterministic, machine-found issue in a rendered unit graph.

    Base shape shared by the facts and ontology validators; the subclasses
    pin ``kind`` to their own enum. Mandatory findings are violations the
    renderer must fix; non-mandatory findings list candidates the renderer
    adjudicates item by item.
    """

    #: Each subclass binds this to its own ``StrEnum``, so no kind from one
    #: phase satisfies the other's annotation; code serving both phases -- the
    #: acceptance policy, the findings prompt block -- reads it as a string.
    kind: FindingKindT
    mandatory: bool = True
    message: str
    subject: str = ""
    predicate: str = ""
    value: str = ""
    suggestions: list[str] = Field(default_factory=list)
    facet: str = Field(
        default="",
        description=(
            "Variant within ``kind`` for findings that come in more than one: "
            "numeric coverage is split into 'measurements' (a number written "
            "with its unit) and 'unclassified' (a bare number)."
        ),
    )


class FactsUnitFinding(UnitFinding[FactsUnitFindingKind]):
    """One deterministic, machine-found issue in a rendered facts graph."""

    position: Literal["", "predicate", "type", "object"] = Field(
        default="",
        description=(
            "For a finding about a term: where the facts use it -- as a "
            "predicate, as an ``rdf:type`` object, or as another object. "
            "Removing the term at exit removes only those uses."
        ),
    )


class OntologyUnitFindingKind(StrEnum):
    """Kinds of deterministic per-unit ontology findings.

    Computed against the unit's net insert/delete *delta*, never the whole
    working graph — validating snapshot+delta would attribute every
    pre-existing catalog defect to this unit, and the facts ``UNKNOWN_TERM``
    rule is semantically inverted here (minting new terms is the ontology
    renderer's job).
    """

    #: Term minted under a namespace no ontology in the unit's context
    #: declares terms under — the reduce-time partition will drop it as
    #: unattributed, so this predicts silent triple loss.
    FOREIGN_NAMESPACE = "foreign_namespace"
    #: ``owl:Restriction`` blank node with fewer than two meaningful
    #: predicates: it constrains nothing and its subClassOf edge points at
    #: noise.
    DEGENERATE_RESTRICTION = "degenerate_restriction"
    #: Newly declared class/property without ``rdfs:label``/``skos:prefLabel``.
    MISSING_LABEL = "missing_label"
    #: The unit's ``rdfs:subClassOf`` insert closes a cycle through the
    #: snapshot-plus-delta hierarchy.
    SUBCLASS_CYCLE = "subclass_cycle"
    #: A term the catalog knows as a class used as a property, or vice versa.
    ROLE_CONFUSION = "role_confusion"
    #: New term whose label duplicates an existing catalog term's surface
    #: form — likely a re-mint of a concept that should be reused.
    LABEL_COLLISION = "label_collision"
    #: Max-cardinality-1 / functional declaration contradicted by a
    #: min-cardinality >= 2 on the same property.
    CARDINALITY_CONTRADICTION = "cardinality_contradiction"
    #: The unit deletes catalog content whose subject it does not redeclare —
    #: ontology deletes propagate onto shared, versioned catalog terminals
    #: cross-document, so an unowned delete is destructive beyond this unit.
    FOREIGN_DELETE = "foreign_delete"
    #: A minted class sits more named-superclass steps below its root than
    #: ``ONTOLOGY_MAX_CLASS_DEPTH`` allows.
    HIERARCHY_TOO_DEEP = "hierarchy_too_deep"
    #: Three or more minted sibling classes whose labels differ in one word
    #: and that carry no structure of their own: a value set modelled as
    #: subclasses.
    VALUE_SET_SIBLINGS = "value_set_siblings"
    #: A minted leaf class, used by no property, whose label carries a
    #: number or four or more words: likely one
    #: document's case rather than a reusable kind. Advisory.
    SPECIFIC_LABEL_LEAF = "specific_label_leaf"
    #: A minted term whose label or local name names a term elsewhere in the
    #: catalog -- one the unit's context did not show.
    CATALOG_DUPLICATE = "catalog_duplicate"


class OntologyUnitFinding(UnitFinding[OntologyUnitFindingKind]):
    """One deterministic, machine-found issue in a unit's ontology delta."""


def format_findings_for_prompt(
    findings: Sequence[UnitFinding],
    *,
    advisory_heading: str = "## Verify numeric coverage",
) -> str:
    """Render findings as MANDATORY-fixes + advisory blocks for a prompt.

    The default advisory heading is the facts loop's (its only advisory kind
    is numeric coverage) and is part of prompts already in the LLM cache —
    callers with different advisory content pass their own heading rather
    than changing the default.
    """
    mandatory = [finding for finding in findings if finding.mandatory]
    advisory = [finding for finding in findings if not finding.mandatory]
    sections: list[str] = []
    if mandatory:
        lines = [
            "## MANDATORY fixes (deterministic validation — apply every item)",
            "Fix each item by REWRITING the offending term or value in place. "
            "Never resolve a finding by deleting the statement or dropping "
            "extracted data — a response that only removes triples is wrong; "
            "the corrected statement must survive with its subject and value "
            "intact.",
        ]
        for index, finding in enumerate(mandatory, 1):
            line = f"{index}. {finding.message}"
            if finding.suggestions:
                line += " Candidates: " + ", ".join(
                    f"<{suggestion}>" for suggestion in finding.suggestions
                )
            lines.append(line)
        sections.append("\n".join(lines))
    if advisory:
        lines = [advisory_heading]
        lines.extend(finding.message for finding in advisory)
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


class FactsGateRepairKind(StrEnum):
    """Kinds of machine-applied repair at the post-aggregation gate.

    Distinct from :class:`FactsUnitFindingKind`: these are shape-driven and
    apply to the merged graph, where the SHACL report is available.
    """

    SHACL_RETYPE = "shacl_retype"
    SHACL_CODE_RESOLVED = "shacl_code_resolved"
    SHACL_PRUNE = "shacl_prune"
    CODE_RESOLVED = "code_resolved"
    LITERAL_VARIANT_PRUNED = "literal_variant_pruned"
    #: A fact-namespace instance still untyped after aggregation, removed
    #: with every triple that mentions it.
    UNTYPED_DROPPED = "untyped_dropped"
    #: A fact-namespace instance that states nothing (no link, no value),
    #: removed with its names.
    UNLINKED_DROPPED = "unlinked_dropped"
    #: A node standing for a date, given the typed ISO 8601 value its label
    #: names.
    DATE_VALUE_ADDED = "date_value_added"
    #: A literal set aside for not being a value of its datatype, put back on
    #: its subject as ``rdfs:comment`` when the unit left its loop.
    QUARANTINE_AS_COMMENT = "quarantine_as_comment"
    #: A rendered triple naming an IRI no SPARQL ``IRIREF`` can hold (a
    #: space, a quote, a brace), dropped at parse time; one record per IRI.
    MALFORMED_IRI_DROPPED = "malformed_iri_dropped"
    #: A statement whose subject's type contradicts its property's declared
    #: domain after the unit's domain repair, removed when the unit left its
    #: loop.
    DOMAIN_VIOLATION_DROPPED = "domain_violation_dropped"
    #: A statement linking a node to itself through a property not declared
    #: reflexive, removed after aggregation.
    SELF_LOOP_DROPPED = "self_loop_dropped"
    #: A statement using a term a vocabulary check rejects with error
    #: severity, removed when the unit left its loop.
    UNKNOWN_TERM_DROPPED = "unknown_term_dropped"
    #: A number of a value that neither its label nor the text states,
    #: removed when the unit left its loop; the label stays.
    UNGROUNDED_NUMBER_DROPPED = "ungrounded_number_dropped"
    #: A calendar value (date, date-time, year-month, year) whose year the
    #: unit's text does not state, removed at parse time; the label stays.
    UNSTATED_YEAR_DROPPED = "unstated_year_dropped"
    #: A value whose numbers were all removed as ungrounded, removed with the
    #: link to it; its carrier stays.
    VALUE_WITHOUT_NUMBER_DROPPED = "value_without_number_dropped"
    #: A statement's role link held by a node that is not a statement,
    #: removed when the unit left its loop, with a blank node only it reached.
    ROLE_OUTSIDE_STATEMENT_DROPPED = "role_outside_statement_dropped"
    #: A value node stating nothing, removed with the links to it when the
    #: unit left its loop; its carrier stays.
    EMPTY_VALUE_DROPPED = "empty_value_dropped"
    #: An individual of a value that a catalog cue in the text contradicts,
    #: removed when the unit left its loop.
    CONTRADICTED_INDIVIDUAL_DROPPED = "contradicted_individual_dropped"


class GraphRepairRecord(BaseModel):
    """One machine-applied deterministic rewrite on a rendered graph.

    LLM-free by construction: every repair either rewrites a term the catalog
    already declares, removes a node that asserts nothing, or states what a
    term's own name already says (a label derived from its local name).
    Records what the repair passes changed (near-miss predicate rewrites,
    literal ``rdf:type`` coercions, shape-driven retyping/pruning, derived
    labels) so downstream consumers can distinguish machine-altered triples
    from what the LLM asserted. ``kind`` is the finding the repair resolves.
    """

    kind: FactsUnitFindingKind | FactsGateRepairKind | OntologyUnitFindingKind
    source: str
    target: str
    triple_count: int = 1
    #: Terms the finding behind a removal suggested in place of ``source``;
    #: reported, never applied.
    suggestions: list[str] = Field(default_factory=list)


class UnitFailure(BaseModel):
    """One content unit that produced no usable output.

    Carried to the document level so a caller can tell "nothing to extract"
    from "every unit failed" -- previously both produced an empty result with
    ``status: success``.
    """

    unit_index: int
    phase: Literal["ontology", "facts", "summarize"]
    stage: str | None = None
    reason: str | None = None


class RolledBackFix(BaseModel):
    """One critic fix applied and undone on its own for leaving the unit worse.

    Carried on the ``critic_patch`` attempt that rolled it back, so a dump
    shows *which* correction was refused and why -- previously the whole
    pass was undone and the record said only that it had been.
    """

    triple_ids: list[int] = Field(default_factory=list)
    correct_value: str = ""
    #: ``delete_only`` (removed and wrote nothing), ``no_progress`` (shrank the
    #: product without resolving anything), ``new_mandatory`` (raised the
    #: mandatory finding count), or ``refused`` (the phase rejected the patch).
    reason: str = ""
    #: Mandatory findings after minus before the fix; positive means it
    #: manufactured defects.
    mandatory_delta: int = 0


class LoopAttempt(BaseModel):
    """Telemetry record for one attempt inside a per-unit render/critic loop.

        Shared by the facts and the ontology loop — the fields are phase-neutral
        and a record's home (``UnitFactsState.attempt_log`` vs
        ``UnitOntologyState.attempt_log``) says which loop produced it.

        ``n_deterministic_findings`` / ``n_mandatory_findings`` count findings
        against the graph as of this record: for ``llm_repair`` records that is the
        residual *after* the repair render, so summing the last repair record per
        unit yields the true document-level residual.

    ``kind="critic_patch"`` is the LLM-free application of a critique: it costs
        nothing and is recorded separately from the ``critic`` call that produced
        the fixes, so "what the critique cost" and "what it changed" stay
        distinguishable. ``kind="llm_repair"`` is retained for artifacts written by
        earlier releases, when a separate finding-driven repair render existed.

    ``kind="critic_skipped"`` records a pass the loop decided not to spend --
        no call was made -- with the reason in ``accept_reason``
        (``empty_render``, ``citation_metadata``). A ``critic`` record whose
        ``accept_reason`` is ``critic_unavailable`` is a call made that
        produced no critique; the unit leaves the loop unreviewed.
        ``kind="completion"`` is the insert-only completion pass;
        ``kind="domain_repair"`` the call that gives a statement violating a
        declared domain a property that fits its subject.
    """

    render_attempt: int = 0
    critic_attempt: int = 0
    kind: Literal[
        "render",
        "critic",
        "critic_patch",
        "critic_skipped",
        "completion",
        "domain_repair",
        "llm_repair",
    ] = "render"
    score: float | None = None
    success: bool | None = None
    n_actionable_fixes: int = 0
    #: Why this attempt was accepted or rejected: ``clean``,
    #: ``mandatory_findings``, or ``critic_critical``. The score gate this
    #: replaced produced no recordable reason at all.
    accept_reason: str = ""
    #: Proposed ``TripleFix`` severities for a critic attempt. Recorded because
    #: the materiality gate reads ``critical``, and a severity label produced
    #: from a field description with no rubric is exactly the kind of signal
    #: that has to be watched rather than assumed.
    severity_counts: dict[str, int] = Field(default_factory=dict)
    action_severity_counts: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Proposed fixes keyed 'ACTION:severity'. Severity alone cannot be "
            "read: a REMOVE never blocks acceptance whatever its severity, so "
            "'critical' counts mix fixes that gate a render with fixes that "
            "cannot. Splitting by action is what makes the two distinguishable "
            "from the artifacts."
        ),
    )
    #: What a ``critic_patch`` attempt actually did.
    n_fixes_applied: int = 0
    n_fixes_noop: int = Field(
        default=0,
        description=(
            "Fixes whose delete set and insert set were the same statements. "
            "Counted because a critique made mostly of these is a critic "
            "producing motion rather than corrections."
        ),
    )
    n_triples_deleted: int = 0
    n_triples_inserted: int = 0
    patch_rolled_back: bool = Field(
        default=False,
        description=(
            "At least one fix of the pass was undone for leaving the unit "
            "worse. Fixes are applied and judged one at a time, so the rest "
            "of the pass stands; ``n_fixes_rolled_back`` says how many went."
        ),
    )
    n_fixes_rolled_back: int = 0
    rolled_back_fixes: list[RolledBackFix] = Field(
        default_factory=list,
        description="The undone fixes, each with the reason it was refused.",
    )
    n_fixes_junk_refused: int = Field(
        default=0,
        description=(
            "Inserts refused at compile time for minting a placeholder: a "
            "subject named for an ignored token or artifact, or a new node "
            "carrying only annotations and no type."
        ),
    )
    n_fixes_unresolved_prefix: int = Field(
        default=0,
        description=(
            "Fixes whose payload named a prefix nothing declared, so the "
            "statement it meant could not be identified."
        ),
    )
    n_measurements_recovered: int = Field(
        default=0,
        description=(
            "Completion pass only: missed measurements the numeric inventory "
            "no longer lists after the inserts that stayed."
        ),
    )
    n_roles_filled: int = Field(
        default=0,
        description=(
            "Completion pass only: missing_role findings that no longer hold "
            "after the inserts that stayed."
        ),
    )
    n_fixes_refused_by_reason: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Completion pass only: proposed fixes the gap mandate refused "
            "before compilation, by reason (``value_not_listed``: a number "
            "the request did not list; ``outside_mandate``: any other "
            "statement the request did not ask for)."
        ),
    )
    n_detached_linked: int = Field(
        default=0,
        description=(
            "Completion pass only: instances linked to nothing before the "
            "pass that are linked after the inserts that stayed."
        ),
    )
    patch_delete_capped: bool = Field(
        default=False,
        description=(
            "The delete-share cap fired: the pass kept its inserts and dropped "
            "its deletes."
        ),
    )
    incumbent_accepted: bool | None = Field(
        default=None,
        description=(
            "What the retired score gate would have decided for this critic "
            "attempt, recorded so the switch to a findings-based gate can be "
            "judged against a distribution rather than an argument."
        ),
    )
    n_deterministic_findings: int = 0
    n_mandatory_findings: int = 0
    repair_failed: bool = False
    #: Why the repair render failed. The unit stays SUCCESS -- the pre-repair
    #: graph is intact and usable -- but clearing the failure used to erase the
    #: diagnosis with it, leaving ``repair_failed=True`` and no way to tell a
    #: provider timeout from an unparseable response.
    failure_stage: str | None = None
    failure_reason: str | None = None
    #: The repair render answered the findings prompt by deleting triples
    #: without resolving a mandatory finding, and was rolled back. Counted
    #: document-level so a prompt or validator change that starts provoking
    #: delete-only responses is visible as a number rather than a log line.
    repair_delete_only: bool = False
    triple_count: int = 0
    #: Ontology critic only: triples in this unit's net insert delta at the
    #: time of the record. The unit's own product is the delta, not the
    #: snapshot+delta working graph that ``triple_count`` measures there.
    delta_triple_count: int | None = None
    #: Ontology critic only: proposed fixes whose ``incorrect_value`` names a
    #: term the snapshot declares and this unit's delta does not touch — the
    #: critic litigating pre-existing catalog content the renderer cannot own.
    #: A substring heuristic, so a lower bound.
    n_fixes_targeting_snapshot: int = 0


class FactsValidationFindingKind(StrEnum):
    """Kinds of deterministic post-aggregation facts findings."""

    FUNCTIONAL_VIOLATION = "functional_violation"
    SUSPECT_MULTI_VALUE = "suspect_multi_value"
    DEGENERATE_COREFERENCE = "degenerate_coreference"
    SHACL = "shacl"
    NON_CATALOG_VOCABULARY = "non_catalog_vocabulary"
    #: A term a closed vocabulary does not have: a well-known vocabulary's
    #: term list, or a closed range of a value's property.
    UNKNOWN_TERM = "unknown_term"
    DANGLING_REFERENCE = "dangling_reference"
    MIXED_OBJECT_KINDS = "mixed_object_kinds"
    STATEMENT_CONFLICT = "statement_conflict"
    #: Results served under one property node, or by one statement, in
    #: measurement units of different dimensions.
    DIMENSION_CONFLICT = "dimension_conflict"


class MergeProvenance(BaseModel):
    """Facts of the merged graph that only a merge brought together.

    A source subject is a subject as one unit wrote it.

    Attributes:
        joined_values: Canonical (subject, predicate) pairs whose distinct
            values no single source subject asserted.
        joined_links: Canonical (subject, object) pairs whose linking
            predicates no single source subject wrote to one source object.
    """

    joined_values: list[tuple[str, str]] = Field(default_factory=list)
    joined_links: list[tuple[str, str]] = Field(default_factory=list)


class FactsValidationFinding(BaseModel):
    """One invariant violation detected in the aggregated facts graph.

    Error-severity findings of the merge-signature kinds
    (``FUNCTIONAL_VIOLATION``, ``SUSPECT_MULTI_VALUE``,
    ``DEGENERATE_COREFERENCE``) on subjects that resulted from an identity
    merge drive the deterministic un-merge repair (full-cluster pair vetoes
    plus re-aggregation). SHACL findings never drive it — a constraint
    violation says a node is under-specified, not that two entities were
    wrongly identified. Warning findings are telemetry only.
    """

    kind: FactsValidationFindingKind
    severity: Literal["error", "warning"] = "error"
    message: str
    subject: str = ""
    predicate: str = ""
    values: list[str] = Field(default_factory=list)
    component: str = Field(
        default="",
        description=(
            "SHACL constraint component IRI (sh:MinCountConstraintComponent, "
            "…) for SHACL findings; empty otherwise. Grouping by it is what "
            "turns a list of violations into a diagnosis."
        ),
    )
    source_shape: str = Field(
        default="",
        description="SHACL shape that reported the violation; empty otherwise.",
    )
    suggestions: list[str] = Field(
        default_factory=list,
        description=(
            "Terms that exist and are spelled like an unknown term; never "
            "applied. Empty for other kinds."
        ),
    )


class Suggestions(BaseModel):
    """Report from knowledge graph critique process.

    Attributes:
        systemic_critique_summary: A compilation of general improvement suggestions.
        actionable_fixes: An itemized list of concrete suggestions for improvement.
    """

    actionable_fixes: list[TripleFix] = Field(
        default_factory=list,
        description="An itemized list of concrete suggestions for improvement.",
    )

    systemic_critique_summary: str = Field(
        default="", description="A general improvement suggestion."
    )

    @field_validator("systemic_critique_summary", mode="before")
    @classmethod
    def coerce_systemic_critique_summary(cls, v: object) -> str:
        return _coerce_free_text(v)

    @classmethod
    def from_critique_report(
        cls, critique: OntologyCritiqueReport | FactsCritiqueReport
    ) -> "Suggestions":
        """Create Suggestions from any critique report.

        Args:
            critique: Either an OntologyCritiqueReport or FactsCritiqueReport to convert.

        Returns:
            Suggestions object with actionable fixes and systemic critique summary.
        """
        fixes = getattr(critique, "actionable_triple_fixes", None)
        if fixes is None:
            fixes = getattr(critique, "actionable_ontology_fixes", None)
        if fixes is None:
            raise ValueError(f"Unsupported critique report type: {type(critique)}")
        actionable_fixes = fixes

        return cls(
            actionable_fixes=actionable_fixes,
            systemic_critique_summary=critique.systemic_critique_summary,
        )

    def to_markdown(self) -> str:
        """Convert actionable fixes and systemic critique summary to a unified markdown block.

        Returns:
            Markdown formatted string with both actionable fixes and systemic critique summary.
        """
        result = ""

        # Add systemic critique summary if available
        if self.systemic_critique_summary:
            result += "## Systemic Critique Summary\n\n"
            result += self.systemic_critique_summary + "\n\n"

        # Add actionable fixes if available
        if self.actionable_fixes:
            result += "## Actionable Fixes\n\n"

            for i, fix in enumerate(self.actionable_fixes, 1):
                result += f"{i}. {fix.to_markdown()}"
                if i < len(self.actionable_fixes):
                    result += "\n\n"

        return result
