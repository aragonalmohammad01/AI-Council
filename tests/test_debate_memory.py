from datetime import datetime, timezone
from decimal import Decimal
from uuid import uuid4

from backend.council_models import Message, MessageStatus, MessageType, Usage
from backend.debate_models import (
    Answer,
    ArgumentStatus,
    ArgumentUpdate,
    DebatePayload,
    DebateTurn,
    Question,
    question_id,
)


def memory(*turns):
    from backend.debate_memory import DebateMemory

    return DebateMemory(turns)


def turn(agent, round_id, *, valid=True, raw=None, **fields):
    return DebateTurn(
        record=Message(
            id=uuid4(),
            session_id=uuid4(),
            agent_id=agent,
            round_id=round_id,
            type=MessageType.DEBATE,
            references=(),
            timestamp=datetime.now(timezone.utc),
            status=MessageStatus.COMPLETE,
            content=raw,
            usage=Usage(prompt_tokens=132, completion_tokens=21, cost_usd=Decimal("0.001")),
        ),
        recipients=("agency",),
        payload=DebatePayload(**({"conclusion": "Consider Saturday."} | fields)) if valid else None,
        ignored_fields=("model_id",) if valid else (),
        validation_errors=() if valid else ("invalid JSON",),
    )


def test_invalid_turn_remains_exactly_in_history_without_superseding_latest():
    first = turn("a", 1, claims=("First claim.",))
    invalid = turn("a", 2, valid=False, raw=" \ninvalid output \n")
    ledger = memory(first)
    earlier = ledger.turns

    ledger.remember(invalid)

    assert earlier == (first,)
    assert ledger.turns == (first, invalid)
    assert ledger.turns[-1] is invalid
    assert ledger.latest == (first,)
    assert [argument.description for argument in ledger.arguments] == ["First claim."]


def test_registry_ids_are_stable_across_replay_and_normalized_duplicate_claims():
    first = turn(
        "a", 1, claims=("First claim.",), counterarguments=("Published data may be biased.",),
        unresolved=("Who will staff it?",), evidence_needs=("Check the lease.",),
        uncertainties=("Demand is uncertain.",),
    )
    repeat = turn("a", 2, claims=(" FIRST   claim! ",))
    peer = turn("b", 2, claims=("First claim.",))
    ledger = memory(first)
    initial = ledger.arguments[0]
    ledger.remember(repeat)
    ledger.remember(peer)

    assert ledger.arguments == memory(first, repeat, peer).arguments
    assert [argument.kind for argument in ledger.arguments] == [
        "claims", "counterarguments", "unresolved", "evidence_needs", "uncertainties", "claims",
    ]
    assert len({argument.id for argument in ledger.arguments}) == 6
    claim = ledger.arguments[0]
    assert claim.id == initial.id
    assert claim.message_id == first.record.id
    assert [version.message_id for version in claim.versions] == [first.record.id, repeat.record.id]
    assert len(initial.versions) == 1
    assert ledger.latest == (repeat, peer)


def test_challenge_adds_linked_counterargument_and_author_can_revise():
    source = turn("a", 1, claims=("Demand is high.",))
    ledger = memory(source)
    claim_id = ledger.arguments[0].id
    challenge = turn(
        "b", 2, counterarguments=("Only seven members replied.",), argument_refs=(claim_id,),
        argument_updates=(
            ArgumentUpdate(argument_id=claim_id, status=ArgumentStatus.CHALLENGED,
                           text="Only seven members replied."),
        ),
    )
    ledger.remember(challenge)
    claim, counter = ledger.arguments
    assert claim.status is ArgumentStatus.CHALLENGED
    assert claim.counterargument_ids == (counter.id,)
    assert claim.versions[-1].counterargument_ids == (counter.id,)
    assert counter.agent_id == "b"
    assert counter.kind == "counterarguments"
    assert counter.description == "Only seven members replied."

    revision = turn(
        "a", 3, argument_updates=(
            ArgumentUpdate(argument_id=claim_id, status=ArgumentStatus.REVISED,
                           text="Seven members expressed interest.", revised_conclusion="Run a pilot."),
        ),
    )
    ledger.remember(revision)
    claim = ledger.arguments[0]
    assert claim.id == claim_id
    assert claim.status is ArgumentStatus.REVISED
    assert claim.description == "Seven members expressed interest."
    assert claim.revised_conclusion == "Run a pilot."
    assert claim.counterargument_ids == (counter.id,)
    assert [(version.message_id, version.status) for version in claim.versions] == [
        (source.record.id, ArgumentStatus.ACTIVE),
        (challenge.record.id, ArgumentStatus.CHALLENGED),
        (revision.record.id, ArgumentStatus.REVISED),
    ]


def test_revised_description_repeated_in_claims_keeps_the_existing_id():
    source = turn("a", 1, claims=("Demand is high.",))
    ledger = memory(source)
    claim_id = ledger.arguments[0].id
    revision = turn(
        "a", 2, claims=("Seven members expressed interest.",), argument_updates=(
            ArgumentUpdate(argument_id=claim_id, status=ArgumentStatus.REVISED,
                           text="Seven members expressed interest."),
        ),
    )

    ledger.remember(revision)

    claim, = ledger.arguments
    assert claim.id == claim_id
    assert claim.description == "Seven members expressed interest."
    assert [version.message_id for version in claim.versions] == [source.record.id, revision.record.id]


def test_peer_cannot_close_revise_or_reopen_an_owned_argument():
    source = turn("a", 1, evidence_needs=("Check the lease.",))
    ledger = memory(source)
    gap = ledger.arguments[0]
    assert gap.status is ArgumentStatus.NEEDS_EVIDENCE
    unauthorized = turn(
        "b", 2, resolved=("Check the lease.",), argument_updates=(
            ArgumentUpdate(argument_id=gap.id, status=ArgumentStatus.RESOLVED),
            ArgumentUpdate(argument_id=gap.id, status=ArgumentStatus.WITHDRAWN),
            ArgumentUpdate(argument_id=gap.id, status=ArgumentStatus.REVISED, text="Different text."),
            ArgumentUpdate(argument_id=gap.id, status=ArgumentStatus.ACTIVE),
        ),
    )
    ledger.remember(unauthorized)
    assert ledger.arguments == (gap,)

    closed = turn("a", 2, resolved=("CHECK  the lease!",))
    ledger.remember(closed)
    assert ledger.arguments[0].status is ArgumentStatus.RESOLVED

    reopening = turn(
        "b", 3, argument_updates=(
            ArgumentUpdate(argument_id=gap.id, status=ArgumentStatus.NEEDS_EVIDENCE),
            ArgumentUpdate(argument_id=gap.id, status=ArgumentStatus.CHALLENGED, text="Look again."),
        ),
    )
    ledger.remember(reopening)
    assert ledger.arguments[0].status is ArgumentStatus.RESOLVED
    assert [version.message_id for version in ledger.arguments[0].versions] == [
        source.record.id, closed.record.id,
    ]


def test_questions_close_after_an_answer_from_the_target_in_a_later_round():
    source = turn("a", 1, questions=(Question(to="b", text="What does the lease allow?"),))
    ledger = memory(source)
    ref = question_id(source, 0)
    question, = ledger.open_questions
    assert (question.id, question.to, question.message_id, question.round_id) == (
        ref, "b", source.record.id, 1,
    )

    answer = Answer(question_id=ref, text="Weekdays only.")
    ledger.remember(turn("b", 1, answers=(answer,)))
    ledger.remember(turn("c", 2, answers=(answer,)))
    assert ledger.open_questions == (question,)

    ledger.remember(turn("b", 2, answers=(answer,)))
    assert ledger.open_questions == ()


def test_common_positions_require_latest_agreement_from_all_valid_participants():
    ledger = memory(turn("a", 1, conclusion="Open on Saturday.", claims=("Test a pilot.",)))
    assert ledger.common_positions == ()

    ledger.remember(turn("b", 1, conclusion=" TEST a pilot! ", claims=("open on  Saturday!",)))
    assert set(ledger.common_positions) == {"Open on Saturday.", "Test a pilot."}

    ledger.remember(turn("c", 1, conclusion="Test a pilot.", claims=("Open on Sunday.",)))
    assert ledger.common_positions == ("Test a pilot.",)

    ledger.remember(turn("a", 2, conclusion="Undecided.", claims=("Open on Sunday.",)))
    assert ledger.common_positions == ()
