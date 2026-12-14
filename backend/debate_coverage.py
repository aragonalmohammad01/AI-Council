"""Audit synthesis citations against the live issues sent in its brief."""

import re
from dataclasses import dataclass
from uuid import UUID

from .debate_memory import DebateMemory
from .debate_models import ArgumentStatus, Synthesis
from .debate_working import WorkingContext


_REFERENCE_ID = r"(?:A[0-9]+|[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}:[0-9]+)"
_INLINE_REFERENCE = re.compile(rf"\[\s*({_REFERENCE_ID}(?:\s*,\s*{_REFERENCE_ID})*)\s*\]")
_COVERAGE_SECTIONS = {
    "counterarguments": {"disagreements", "alternatives"},
    "unresolved": {"disagreements", "alternatives"},
    "evidence_needs": {"verification_needed"},
    "uncertainties": {"uncertainties"},
    "questions": {"disagreements", "uncertainties", "verification_needed"},
}
_STATUS_KIND = {
    ArgumentStatus.CHALLENGED: "unresolved",
    ArgumentStatus.NEEDS_EVIDENCE: "evidence_needs",
}
_SYNTHESIS_SECTIONS = (
    "strongest_arguments", "shared_conclusions", "disagreements", "alternatives",
    "uncertainties", "verification_needed",
)


@dataclass(frozen=True)
class CoverageIssue:
    id: str
    kind: str
    text: str
    source_message_id: UUID
    agent_id: str


@dataclass(frozen=True)
class SynthesisCoverage:
    """Track visible IDs and structural placement independently of semantic review."""

    important: tuple[CoverageIssue, ...]
    covered: tuple[CoverageIssue, ...]
    missing: tuple[CoverageIssue, ...]
    not_transmitted: tuple[CoverageIssue, ...]
    invalid_references: tuple[str, ...]
    valid_references: tuple[str, ...] = ()


def assess_synthesis_coverage(
    memory: DebateMemory, synthesis: Synthesis, context: WorkingContext,
) -> SynthesisCoverage:
    """Count eligible inline citations in prose and audit references across the synthesis.

    Coverage measures citation placement. The cited prose's meaning and factual
    accuracy require independent review.
    """
    important = []
    for argument in memory.arguments:
        if argument.status in (ArgumentStatus.RESOLVED, ArgumentStatus.WITHDRAWN):
            continue
        kind = argument.kind if argument.kind in _COVERAGE_SECTIONS else _STATUS_KIND.get(argument.status)
        if kind is not None:
            important.append(CoverageIssue(
                argument.id, kind, argument.description, argument.message_id, argument.agent_id,
            ))
    important.extend(
        CoverageIssue(question.id, "questions", question.text, question.message_id, question.author_id)
        for question in memory.open_questions
    )

    transmitted = context.argument_owners.keys() | context.visible_question_recipients.keys()
    referenced = {}
    prose_sections: dict[str, set[str]] = {}
    sections = (("direct_answer", (synthesis.direct_answer,)), *(
        (section, getattr(synthesis, section)) for section in _SYNTHESIS_SECTIONS
    ))
    for section, statements in sections:
        for statement in statements:
            refs = [ref.strip() for group in _INLINE_REFERENCE.findall(statement) for ref in group.split(",")]
            referenced.update(dict.fromkeys(refs))
            if refs and any(character.isalpha() for character in _INLINE_REFERENCE.sub("", statement)):
                for ref in refs:
                    prose_sections.setdefault(ref, set()).add(section)
    referenced.update(dict.fromkeys(synthesis.argument_refs))

    covered = []
    missing = []
    not_transmitted = []
    for issue in important:
        if issue.id not in transmitted:
            not_transmitted.append(issue)
        elif _COVERAGE_SECTIONS[issue.kind].intersection(prose_sections.get(issue.id, ())):
            covered.append(issue)
        else:
            missing.append(issue)

    return SynthesisCoverage(
        important=tuple(important),
        covered=tuple(covered),
        missing=tuple(missing),
        not_transmitted=tuple(not_transmitted),
        invalid_references=tuple(ref for ref in referenced if ref not in transmitted),
        valid_references=tuple(ref for ref in referenced if ref in transmitted),
    )
