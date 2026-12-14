"""Structured requests, attributed assessments and research session records."""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

if TYPE_CHECKING:
    from .research_documents import ProcessedDocument
    from .research_intent import ResearchConstraint


SourceType = Literal["scientific", "official_docs", "government", "primary", "news", "secondary", "forum", "unknown"]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
ResearchQuery = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=180)]
Ref = Annotated[str, StringConstraints(pattern=r"^[AGES][1-9][0-9]{0,5}$")]


class ResearchStructured(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class ResearchNeed(ResearchStructured):
    claim: ShortText
    claim_id: Ref | None = None
    query: ResearchQuery
    purpose: ShortText
    priority: Annotated[int, Field(ge=1, le=3)]
    preferred_source: SourceType
    supports: ShortText
    contradicts: ShortText


class Relation(StrEnum):
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    PARTIALLY_SUPPORTS = "PARTIALLY_SUPPORTS"
    INCONCLUSIVE = "INCONCLUSIVE"
    NOT_VERIFIED = "NOT_VERIFIED"


class EvidenceReview(ResearchStructured):
    evidence_id: Ref
    claim_id: Ref
    relation: Relation
    reasoning: ShortText
    limitations: ShortText
    credibility: ShortText | None = None


class SourceCitation(ResearchStructured):
    source_id: Ref
    evidence_id: Ref
    claim_id: Ref
    quote: ShortText | None = None
    assertion: ShortText | None = None


@dataclass(frozen=True)
class ResearchLimits:
    max_rounds: int = 3
    max_searches: int = 6
    max_documents: int = 12
    hits_per_search: int = 3
    usd: Decimal = Decimal("0.05")
    timeout: float = 6.0
    snapshot_bytes: int = 6000
    max_document_bytes: int = 1_000_000
    max_total_document_bytes: int = 4_000_000
    max_link_documents: int = 3
    max_link_depth: int = 1
    max_research_seconds: float = 90.0

    def __post_init__(self):
        bounds = ((self.max_rounds, 20), (self.max_searches, 50), (self.max_documents, 100),
                  (self.hits_per_search, 10), (self.snapshot_bytes, 32000),
                  (self.max_document_bytes, 1_000_000), (self.max_total_document_bytes, 20_000_000))
        if any(type(value) is not int or not 1 <= value <= maximum for value, maximum in bounds):
            raise ValueError("Forskningsgränser utanför tillåtet intervall.")
        if not isinstance(self.usd, Decimal) or not self.usd.is_finite() or self.usd < 0:
            raise ValueError("Forskningsbudgeten måste vara ändlig och minst noll.")
        if type(self.timeout) not in (int, float) or not 0 < self.timeout <= 60:
            raise ValueError("Forskningsanrop måste ha en tidsgräns mellan 0 och 60 sekunder.")
        if (type(self.max_link_depth) is not int or not 0 <= self.max_link_depth <= 2
                or type(self.max_link_documents) is not int or not 0 <= self.max_link_documents <= 12):
            raise ValueError("Gränser för länknavigering utanför tillåtet intervall.")
        if type(self.max_research_seconds) not in (int, float) or not 0 < self.max_research_seconds <= 600:
            raise ValueError("Total forskningstid måste ligga mellan 0 och 600 sekunder.")


@dataclass(frozen=True)
class ResearchRequest:
    id: str
    agent_id: str
    round_id: int
    claim_id: str
    need: ResearchNeed


@dataclass(frozen=True)
class ResearchSource:
    id: str
    title: str | None
    url: str
    author: str | None
    published_at: str | None
    fetched_at: datetime | None
    source_type: SourceType
    query: str
    status: str
    text: str | None = None
    claim_ids: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    original_url: str | None = None
    document: "ProcessedDocument | None" = None
    discovered_from: str | None = None
    discovery_anchor: str | None = None
    link_depth: int = 0


@dataclass(frozen=True)
class Evidence:
    id: str
    source_id: str
    claim_id: str
    claim: str
    excerpt: str
    relevance: int
    relation: Relation = Relation.NOT_VERIFIED
    limitations: tuple[str, ...] = ()
    source_relevance: str = "UNVERIFIED"
    claim_support: str = "UNVERIFIED"
    passage_start: int | None = None
    passage_end: int | None = None
    headings: tuple[str, ...] = ()
    anchor: str | None = None
    scope_confirmed: bool = False


@dataclass(frozen=True)
class PassageAudit:
    source_id: str
    claim_id: str
    start: int
    end: int
    status: str
    score: float
    selected: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class EvidenceGap:
    claim_id: str
    claim: str
    status: str
    evidence_ids: tuple[str, ...]
    central_subquestion: bool = False


@dataclass(frozen=True)
class CitationResolution:
    source_id: str
    evidence_id: str
    claim_id: str
    status: str
    reference_only: bool
    original_text: str | None = None
    visible_text: str | None = None
    claim_support: str | None = None


@dataclass(frozen=True)
class SourceAssessmentRecord:
    source_id: str
    claim_id: str
    status: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class QueryDecision:
    request_id: str
    claim_id: str
    original_query: str
    query: str
    focus: str
    corrective: bool
    action: str
    reasons: tuple[str, ...]
    round_id: int


@dataclass(frozen=True)
class CitationAudit:
    central_claims: tuple[str, ...]
    linked_claims: tuple[str, ...]
    missing_claims: tuple[str, ...]
    unaddressed_claims: tuple[str, ...]
    limitations: tuple[str, ...]
    citation_matches: tuple[CitationResolution, ...] = ()

    @property
    def preliminary(self) -> bool:
        return bool(self.limitations)


@dataclass(frozen=True)
class AttributedReview:
    agent_id: str
    round_id: int
    review: EvidenceReview


@dataclass(frozen=True)
class ResearchCharge:
    operation: str
    reserved_usd: Decimal
    actual_usd: Decimal | None
    status: str
    category: str = "complete"
    http_status: int | None = None


@dataclass(frozen=True)
class ResearchResult:
    requests: tuple[ResearchRequest, ...] = ()
    sources: tuple[ResearchSource, ...] = ()
    evidence: tuple[Evidence, ...] = ()
    reviews: tuple[AttributedReview, ...] = ()
    charges: tuple[ResearchCharge, ...] = ()
    limitations: tuple[str, ...] = ()
    rounds: int = 0
    searches: int = 0
    documents: int = 0
    constraints: tuple["ResearchConstraint", ...] = ()
    queries: tuple[QueryDecision, ...] = ()
    source_assessments: tuple[SourceAssessmentRecord, ...] = ()
    passage_audit: tuple[PassageAudit, ...] = ()
    evidence_gaps: tuple[EvidenceGap, ...] = ()
    document_bytes_accounted: int = 0
    linked_documents: int = 0

    @property
    def spent_usd(self) -> Decimal:
        return sum((item.actual_usd or Decimal(0) for item in self.charges), Decimal(0))

    @property
    def reserved_usd(self) -> Decimal:
        return sum((item.reserved_usd for item in self.charges if item.actual_usd is None), Decimal(0))

    @property
    def committed_usd(self) -> Decimal:
        return self.spent_usd + self.reserved_usd
