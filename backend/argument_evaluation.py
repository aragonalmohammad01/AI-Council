"""Pure, evidence-aware argument assessment for phase 6."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Mapping


class EvaluationOrigin(StrEnum):
    DETERMINISTIC = "DETERMINISTIC"
    MODEL_BASED = "MODEL_BASED"


@dataclass(frozen=True)
class ArgumentAssessment:
    argument_id: str
    agent_id: str
    claim: str
    origin: EvaluationOrigin
    correctness: float | None
    reasoning: float | None
    relevance: float
    source_support: float
    completeness: float
    assumptions: tuple[str, ...]
    contradictions: tuple[str, ...]
    uncertainty: tuple[str, ...]
    correction_signal: float | None
    peer_agreements: int
    model_scores: tuple[tuple[str, float], ...] = ()

    @property
    def evidence_score(self) -> float:
        return (self.source_support + (self.correctness or 0.0)) / 2


def _clamp(value: float | int | None) -> float | None:
    if value is None:
        return None
    return max(0.0, min(1.0, float(value)))


def evaluate_argument(
    *, argument_id: str, agent_id: str, claim: str,
    evidence_relations: tuple[str, ...] = (), peer_agreements: int = 0,
    assumptions: tuple[str, ...] = (), unresolved: tuple[str, ...] = (),
    model_judgment: Mapping[str, float] | None = None,
) -> ArgumentAssessment:
    """Evaluate only observable structure; model scores remain advisory metadata."""
    relations = {value.upper() for value in evidence_relations}
    contradictions = ("Evidence contradicts this claim.",) if "CONTRADICTS" in relations else ()
    supports = 1.0 if "SUPPORTS" in relations else 0.5 if "PARTIALLY_SUPPORTS" in relations else 0.0
    correctness = 0.0 if "CONTRADICTS" in relations else 1.0 if "SUPPORTS" in relations else None
    uncertainty = tuple(unresolved)
    if not relations:
        uncertainty = (*uncertainty, "No linked evidence was supplied.")
    model = model_judgment or {}
    model_scores = tuple((key, score) for key, value in model.items()
                         if (score := _clamp(value)) is not None)
    return ArgumentAssessment(
        argument_id, agent_id, claim, EvaluationOrigin.DETERMINISTIC,
        correctness, _clamp(model.get("reasoning")), 1.0 if claim.strip() else 0.0,
        supports, 1.0 if claim.strip() and not uncertainty else 0.5,
        tuple(assumptions), contradictions, uncertainty,
        _clamp(model.get("correction_signal")), max(0, peer_agreements), model_scores,
    )
