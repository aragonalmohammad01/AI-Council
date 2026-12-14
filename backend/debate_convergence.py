"""Deterministic stop decisions for completed debate rounds."""

from collections.abc import Iterable
from unicodedata import normalize

from .council_models import MessageStatus
from .debate_models import Argument, ArgumentStatus, DebatePayload, DebateTurn, RoundDecision, StopReason, question_id


_INCOMPLETE_FINISH_REASONS = {"length", "max_tokens", "max_output_tokens", "content_filter", "error"}


def _normalized(text: str) -> str:
    # Preserve numbers, internal punctuation and negations. Paraphrases count as new.
    return " ".join(normalize("NFC", text).casefold().split()).rstrip(".!?…").rstrip()


def _statements(items: Iterable[str]) -> set[str]:
    return {text for item in items if (text := _normalized(item))}


def _usable_payload(turn: DebateTurn) -> DebatePayload | None:
    finish_reason = (turn.record.finish_reason or "").casefold()
    if turn.record.status not in (MessageStatus.COMPLETE, MessageStatus.PARTIAL) or finish_reason in _INCOMPLETE_FINISH_REASONS:
        return None
    return turn.payload


def _arguments(payloads: Iterable[DebatePayload]) -> set[tuple[str, str]]:
    return {
        (kind, statement)
        for payload in payloads
        for kind in ("claims", "counterarguments")
        for statement in _statements(getattr(payload, kind))
    }


def _blockers(windows: Iterable[dict[str, DebatePayload]]) -> tuple[set[str], set[str], set[str]]:
    fields = ("evidence_needs", "unresolved", "uncertainties")
    open_by_agent: dict[str, dict[str, set[str]]] = {}
    for window in windows:
        for agent, payload in window.items():
            opened = open_by_agent.setdefault(agent, {field: set() for field in fields})
            resolved = _statements(payload.resolved)
            for field in fields:
                opened[field].difference_update(resolved)
                opened[field].update(_statements(getattr(payload, field)))
    evidence, disputes, uncertainty = [
        set().union(*(opened[field] for opened in open_by_agent.values())) for field in fields
    ]
    return evidence, disputes, uncertainty


def _questions(
    rounds: tuple[tuple[DebateTurn, ...], ...], agents: set[str]
) -> tuple[bool, bool, bool]:
    """Track progress, open questions and prior answers using engine-assigned IDs."""
    references: dict[str, tuple[str, str, str]] = {}
    seen_questions: set[tuple[str, str, str]] = set()
    answers: dict[tuple[str, str, str], set[str]] = {}
    answered_ids: set[str] = set()
    for turns in rounds:
        new_question_ids = {}
        progress = False
        for turn in turns:
            payload = _usable_payload(turn)
            if payload is None:
                continue
            agent = turn.record.agent_id
            for answer in payload.answers:
                question = references.get(answer.question_id)
                response = _normalized(answer.text)
                if question is None or question[1] != agent or not response:
                    continue
                if answer.question_id not in answered_ids:
                    progress = True
                    answered_ids.add(answer.question_id)
                known_responses = answers.setdefault(question, set())
                if response not in known_responses:
                    known_responses.add(response)
                    progress = True
            for index, question in enumerate(payload.questions):
                statement = _normalized(question.text)
                if question.to == agent or question.to not in agents or not statement:
                    continue
                key = (agent, question.to, statement)
                new_question_ids[question_id(turn, index)] = key
                if key not in seen_questions:
                    seen_questions.add(key)
                    progress = True
        # A question becomes answerable only after its whole round has completed.
        references.update(new_question_ids)
    return progress, bool(references.keys() - answered_ids), bool(answers)


def outstanding_issues(
    rounds: tuple[tuple[DebateTurn, ...], ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return original evidence and disagreement text still open in the debate ledger."""
    windows = tuple({
        turn.record.agent_id: payload for turn in turns if (payload := _usable_payload(turn)) is not None
    } for turns in rounds)
    evidence, unresolved, _ = _blockers(windows)
    evidence_text: dict[str, str] = {}
    unresolved_text: dict[str, str] = {}
    for window in windows:
        for payload in window.values():
            for entry in payload.evidence_needs:
                if _normalized(entry) in evidence:
                    evidence_text.setdefault(_normalized(entry), entry)
            for entry in payload.unresolved:
                if _normalized(entry) in unresolved:
                    unresolved_text.setdefault(_normalized(entry), entry)
    return tuple(evidence_text.values()), tuple(unresolved_text.values())


def assess_round(
    rounds: tuple[tuple[DebateTurn, ...], ...], max_rounds: int, *,
    registry: tuple[Argument, ...] | None = None,
    previous_registry: tuple[Argument, ...] | None = None,
) -> RoundDecision:
    """Consider early stops only after two full rounds with the same participants.

    Compare literal normalized arguments across history and conclusions by agent.
    Validate answers against peer questions from earlier rounds. Allow time for
    new material and for changed blockers. Stalled evidence requests and disputes
    take precedence over convergence. Convergence requires a stable, supported
    conclusion and a completed question exchange. This tests debate progress,
    not the accuracy of the conclusion or its supporting claims.
    """
    if not rounds:
        return RoundDecision(None, "Väntar på den första rundan.")

    agents = {turn.record.agent_id for turns in rounds for turn in turns}
    payloads = tuple(
        {
            turn.record.agent_id: payload
            for turn in turns
            if (payload := _usable_payload(turn)) is not None
        }
        for turns in rounds
    )
    if not payloads[-1]:
        return RoundDecision(StopReason.ERROR, "Rundan gav inga användbara strukturerade bidrag.")

    if len(rounds) >= 2 and all(
        set(window) == agents and len(turns) == len(agents)
        and all(turn.record.status is MessageStatus.COMPLETE for turn in turns)
        for window, turns in zip(payloads[-2:], rounds[-2:])
    ):
        latest, previous = payloads[-1], payloads[-2]
        arguments = _arguments(latest.values())
        earlier_arguments = _arguments(
            payload for window in payloads[:-1] for payload in window.values()
        )
        conclusions = {agent: _normalized(payload.conclusion) for agent, payload in latest.items()}
        revised = any(
            conclusion != _normalized(previous[agent].conclusion)
            for agent, conclusion in conclusions.items()
        )
        question_progress, has_open_questions, has_prior_answer = _questions(rounds, agents)
        blockers = _blockers(payloads) if registry is None else _registered_blockers(registry)
        previous_blockers = (
            _blockers(payloads[:-1]) if previous_registry is None else _registered_blockers(previous_registry)
        )
        current_updates = {
            (update.argument_id, update.status, update.text, update.revised_conclusion)
            for payload in latest.values() for update in payload.argument_updates
        }
        earlier_updates = {
            (update.argument_id, update.status, update.text, update.revised_conclusion)
            for window in payloads[:-1] for payload in window.values() for update in payload.argument_updates
        }
        if not (
            arguments - earlier_arguments
            or revised
            or question_progress
            or blockers != previous_blockers
            or current_updates - earlier_updates
        ):
            evidence, disputes, uncertainties = blockers
            if evidence:
                return RoundDecision(
                    StopReason.INSUFFICIENT_EVIDENCE, "Rådet behöver underlag utifrån för att gå vidare."
                )
            if disputes:
                return RoundDecision(
                    StopReason.UNRESOLVED_DISAGREEMENT, "Samma uttryckliga oenighet kvarstår efter rundan."
                )
            shared_conclusion = len(set(conclusions.values())) == 1 and all(conclusions.values())
            if (
                shared_conclusion
                and has_prior_answer
                and not has_open_questions
                and not uncertainties
                and all(_statements(payload.claims) for payload in latest.values())
            ):
                return RoundDecision(
                    StopReason.CONVERGED,
                    "Rådet har besvarat sina frågor och den underbyggda slutsatsen är stabil.",
                )
            if arguments:
                detail = "Rundan tillförde inga nya argument, svar eller ändrade slutsatser."
                if has_open_questions:
                    detail += " Det finns fortfarande obesvarade frågor."
                return RoundDecision(StopReason.NO_NEW_INFORMATION, detail)

    if len(rounds) >= max_rounds:
        return RoundDecision(StopReason.MAX_ROUNDS_REACHED, "Det inställda antalet rundor har genomförts.")
    return RoundDecision(None, "Diskussionen fortsätter för att pröva kvarvarande frågor och argument.")


def _registered_blockers(arguments: tuple[Argument, ...]) -> tuple[set[str], set[str], set[str]]:
    active = tuple(
        argument for argument in arguments
        if argument.status not in (ArgumentStatus.RESOLVED, ArgumentStatus.WITHDRAWN)
    )
    return (
        _statements(item.description for item in active if item.status is ArgumentStatus.NEEDS_EVIDENCE),
        _statements(item.description for item in active
                    if item.kind == "unresolved" or item.status is ArgumentStatus.CHALLENGED),
        _statements(item.description for item in active if item.kind == "uncertainties"),
    )
