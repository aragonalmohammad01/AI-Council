"""Validated messages and configuration for autonomous debate."""

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from math import isfinite
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .council_models import Message, Settings
from .research_models import EvidenceReview, ResearchNeed, SourceCitation

MAX_ROUNDS = 20
MAX_DISCUSSION_CALLS = 60
MAX_SYNTHESIS_CALLS = 1


class StopReason(StrEnum):
    CONVERGED = "CONVERGED"
    NO_NEW_INFORMATION = "NO_NEW_INFORMATION"
    UNRESOLVED_DISAGREEMENT = "UNRESOLVED_DISAGREEMENT"
    MAX_ROUNDS_REACHED = "MAX_ROUNDS_REACHED"
    BUDGET_LIMIT_REACHED = "BUDGET_LIMIT_REACHED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    TIME_LIMIT_REACHED = "TIME_LIMIT_REACHED"
    CANCELLED = "CANCELLED"
    ERROR = "ERROR"
    TOKEN_LIMIT_REACHED = "TOKEN_LIMIT_REACHED"
    CONTEXT_LIMIT_REACHED = "CONTEXT_LIMIT_REACHED"


@dataclass(frozen=True)
class DebateSettings(Settings):
    rounds: int = 3
    context_bytes: int = 24000
    total_tokens: int = 1_000_000
    seconds: float = 600.0
    synthesis_context_bytes: int = 16000

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.rounds) is not int or not 1 <= self.rounds <= MAX_ROUNDS:
            raise ValueError("Ange ett heltal mellan 1 och 20 rundor.")
        if type(self.context_bytes) is not int or self.context_bytes < 512:
            raise ValueError("Kontextgränsen måste vara minst 512 byte.")
        if type(self.synthesis_context_bytes) is not int or self.synthesis_context_bytes < 512:
            raise ValueError("Syntesens kontextgräns måste vara minst 512 byte.")
        if type(self.total_tokens) is not int or self.total_tokens <= 0:
            raise ValueError("Sessionens tokengräns måste vara ett positivt heltal.")
        if type(self.seconds) not in (int, float) or not isfinite(self.seconds) or self.seconds <= 0:
            raise ValueError("Sessionens tidsgräns måste vara positiv och ändlig.")


DEBATE_PROFILES = {
    "quick": DebateSettings(
        rounds=2, output_tokens=512, budget_usd=Decimal("0.10"), context_bytes=12000,
        synthesis_context_bytes=10000,
    ),
    "standard": DebateSettings(),
    "advanced": DebateSettings(
        rounds=5, output_tokens=2000, budget_usd=Decimal("0.50"), context_bytes=48000,
        synthesis_context_bytes=20000,
    ),
    "expert": DebateSettings(
        rounds=10, output_tokens=3000, budget_usd=Decimal("1.00"), context_bytes=96000,
        synthesis_context_bytes=32000,
    ),
    "deep": DebateSettings(
        rounds=20, output_tokens=3000, budget_usd=Decimal("2.00"), context_bytes=128000,
        synthesis_context_bytes=48000,
    ),
}

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
Statements = Annotated[tuple[Text, ...], Field(max_length=8)]


class Structured(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class Question(Structured):
    to: Identifier
    text: Text


class Answer(Structured):
    question_id: Identifier
    text: Text


class ArgumentStatus(StrEnum):
    ACTIVE = "ACTIVE"
    CHALLENGED = "CHALLENGED"
    REVISED = "REVISED"
    RESOLVED = "RESOLVED"
    WITHDRAWN = "WITHDRAWN"
    NEEDS_EVIDENCE = "NEEDS_EVIDENCE"


class ArgumentUpdate(Structured):
    argument_id: Identifier
    status: ArgumentStatus
    text: Text | None = None
    revised_conclusion: Text | None = None


class DebatePayload(Structured):
    conclusion: Text
    claims: Annotated[tuple[Text, ...], Field(max_length=12)] = ()
    counterarguments: Statements = ()
    questions: Annotated[tuple[Question, ...], Field(max_length=8)] = ()
    answers: Annotated[tuple[Answer, ...], Field(max_length=8)] = ()
    unresolved: Statements = ()
    evidence_needs: Statements = ()
    uncertainties: Statements = ()
    resolved: Statements = ()
    message_refs: Annotated[tuple[UUID, ...], Field(max_length=8)] = ()
    argument_refs: Annotated[tuple[Identifier, ...], Field(max_length=8)] = ()
    argument_updates: Annotated[tuple[ArgumentUpdate, ...], Field(max_length=8)] = ()
    research_requests: Annotated[tuple[ResearchNeed, ...], Field(max_length=4)] = ()
    evidence_reviews: Annotated[tuple[EvidenceReview, ...], Field(max_length=8)] = ()


class DebateTurn(Structured):
    # Metadata is assigned by the engine, never accepted from model output.
    record: Message
    recipients: tuple[str, ...]
    payload: DebatePayload | None = None
    ignored_fields: tuple[str, ...] = ()
    validation_errors: tuple[str, ...] = ()
    normalizations: tuple[str, ...] = ()


class Synthesis(Structured):
    direct_answer: Text
    strongest_arguments: Statements
    shared_conclusions: Statements
    disagreements: Statements
    alternatives: Statements
    uncertainties: Statements
    verification_needed: Statements
    argument_refs: Annotated[tuple[Identifier, ...], Field(max_length=256)] = ()
    source_citations: Annotated[tuple[SourceCitation, ...], Field(max_length=16)] = ()
    conflicting_evidence: Statements = ()
    research_limitations: Statements = ()


@dataclass(frozen=True)
class RoundDecision:
    reason: StopReason | None
    detail: str


@dataclass(frozen=True)
class ArgumentVersion:
    message_id: UUID
    description: str
    status: ArgumentStatus
    revised_conclusion: str | None = None
    counterargument_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Argument:
    id: str
    agent_id: str
    message_id: UUID
    kind: str
    description: str
    status: ArgumentStatus
    counterargument_ids: tuple[str, ...]
    revised_conclusion: str | None
    versions: tuple[ArgumentVersion, ...]


@dataclass(frozen=True)
class OpenQuestion:
    id: str
    author_id: str
    to: str
    text: str
    message_id: UUID
    round_id: int


def question_id(turn: DebateTurn, index: int) -> str:
    """Assign a stable, session-unique reference to a model's question."""
    return f"{turn.record.id}:{index}"
