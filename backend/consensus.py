"""Evidence-weighted consensus without provider or majority bias."""

from dataclasses import dataclass

from .argument_evaluation import ArgumentAssessment


@dataclass(frozen=True)
class ConsensusResult:
    common_conclusions: tuple[str, ...]
    conflicts: tuple[tuple[str, str], ...]
    minority_or_unsupported: tuple[str, ...]
    unresolved: tuple[str, ...]
    agreement_count: int


def build_consensus(
    assessments: tuple[ArgumentAssessment, ...], *, unresolved: tuple[str, ...] = (),
) -> ConsensusResult:
    if not assessments:
        return ConsensusResult((), (), (), tuple(unresolved), 0)
    by_claim: dict[str, list[ArgumentAssessment]] = {}
    for item in assessments:
        by_claim.setdefault(item.claim, []).append(item)
    supported = [item for item in assessments if item.evidence_score >= 0.75 and not item.contradictions]
    common = tuple(dict.fromkeys(item.claim for item in supported))
    agreement_count = max((len(items) for items in by_claim.values()), default=0)
    unsupported = tuple(dict.fromkeys(
        claim for claim, items in by_claim.items()
        if claim not in common and (len(items) > 1 or any(item.evidence_score < 0.75 for item in items))
    ))
    conflicts = tuple(
        (left.claim, right.claim) for index, left in enumerate(assessments)
        for right in assessments[index + 1:]
        if left.claim != right.claim and (left.contradictions or right.contradictions
                                          or (left.evidence_score >= 0.75 and right.evidence_score >= 0.75))
    )
    return ConsensusResult(common, conflicts, unsupported, tuple(dict.fromkeys(unresolved)), agreement_count)


def synthesis_guidance() -> str:
    """Instruction fragment shared by final-answer prompts."""
    return (
        "Väg evidens och källstöd före antal modeller. Bevara en välunderbyggd minoritetsinvändning, "
        "redovisa konflikter och lämna frågan öppen när korrekt slutsats inte kan fastställas."
    )


def evaluate_memory(memory, reviews=()) -> tuple[ArgumentAssessment, ...]:
    """Turn the live argument ledger and evidence reviews into assessments."""
    relations: dict[str, list[str]] = {}
    for item in reviews:
        review = getattr(item, "review", item)
        claim_id = getattr(review, "claim_id", None)
        relation = getattr(getattr(review, "relation", None), "value", getattr(review, "relation", None))
        if claim_id and relation:
            relations.setdefault(claim_id, []).append(str(relation))
    counts: dict[str, int] = {}
    for argument in memory.arguments:
        counts[argument.description] = counts.get(argument.description, 0) + 1
    from .argument_evaluation import evaluate_argument
    return tuple(
        evaluate_argument(
            argument_id=argument.id, agent_id=argument.agent_id, claim=argument.description,
            evidence_relations=tuple(relations.get(argument.id, ())),
            peer_agreements=max(0, counts.get(argument.description, 1) - 1),
            unresolved=(argument.description,) if argument.status.value in {"NEEDS_EVIDENCE", "CHALLENGED"} else (),
        )
        for argument in memory.arguments
    )
