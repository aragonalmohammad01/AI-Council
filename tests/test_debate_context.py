import json
from datetime import datetime, timezone
from uuid import UUID

import pytest

from backend.council_models import Message, MessageStatus, MessageType, Round
from backend.debate_context import ContextOverflow, build_context
from backend.debate_models import Answer, DebatePayload, DebateTurn, Question, StopReason


def turn(
    index: int, agent: str, round_id: Round, conclusion: str, **fields: object
) -> DebateTurn:
    record = Message(
        id=UUID(int=index),
        session_id=UUID(int=100),
        agent_id=agent,
        round_id=round_id,
        type=MessageType.ANALYSIS if round_id is Round.ANALYSIS else MessageType.REVIEW,
        references=(),
        timestamp=datetime(2026, 12, 4, tzinfo=timezone.utc),
        status=MessageStatus.COMPLETE,
    )
    return DebateTurn(
        record=record, recipients=(), payload=DebatePayload(conclusion=conclusion, **fields)
    )


def test_compression_preserves_old_objection_latest_conclusions_and_audit():
    old = turn(
        1, "chatgpt", Round.ANALYSIS, "The original conclusion is too optimistic.",
        claims=("A critical assumption must hold.", "historical elaboration " * 160),
        counterarguments=("The control group excluded the highest-risk population.",),
        evidence_needs=("Independent replication in the missing population.",),
    )
    repetitive = turn(
        2, "claude", Round.ANALYSIS, "Provisional conclusion. " * 160,
        counterarguments=("The control group excluded the highest-risk population.",),
    )
    current_chatgpt = turn(
        3, "chatgpt", Round.REVIEW, "I revised my claim after reviewing the data.",
        unresolved=("The external validity objection remains open.",),
    )
    current_claude = turn(4, "claude", Round.REVIEW, "No adoption before replication.")
    turns = (old, repetitive, current_chatgpt, current_claude)
    result = build_context("Should we adopt it?", turns, 850)
    snapshot = json.loads(result.content)
    transmitted = {row["id"]: row for row in snapshot["turns"]}

    assert len(result.content.encode("utf-8")) <= 850
    assert snapshot["original_question"] == "Should we adopt it?"
    assert snapshot["history_compacted"] is True
    assert "The control group excluded the highest-risk population." in transmitted[str(old.record.id)]["counterarguments"]
    assert transmitted[str(old.record.id)]["evidence_needs"] == ["Independent replication in the missing population."]
    assert transmitted[str(current_chatgpt.record.id)]["unresolved"] == ["The external validity objection remains open."]
    assert transmitted[str(current_chatgpt.record.id)]["conclusion"] == "I revised my claim after reviewing the data."
    assert transmitted[str(current_claude.record.id)]["conclusion"] == "No adoption before replication."
    assert result.references == (old.record.id, current_chatgpt.record.id, current_claude.record.id)
    assert result.omitted == (repetitive.record.id,)
    assert result.summarized == (old.record.id,)
    assert build_context("Should we adopt it?", turns, 850) == result
    assert old.payload is not None
    assert old.payload.claims[1] == ("historical elaboration " * 160).rstrip()


def test_only_transmitted_unanswered_questions_are_addressable():
    source = turn(
        1, "chatgpt", Round.ANALYSIS, "Two points need checking.",
        questions=(
            Question(to="claude", text="What supports the second estimate?"),
            Question(to="gemini", text="Why does the current proof apply here?"),
        ),
    )
    first_id = f"{source.record.id}:0"
    second_id = f"{source.record.id}:1"
    other = turn(
        2, "claude", Round.REVIEW, "The first estimate is independently measured.",
        answers=(
            Answer(question_id=first_id, text="An independent measurement."),
            Answer(question_id=second_id, text="An answer from the wrong agent."),
        ),
    )
    result = build_context("Check the analysis.", (source, other), 2000)
    questions = json.loads(result.content)["turns"][0]["questions"]

    assert result.question_recipients == {second_id: "gemini"}
    assert questions[0]["id"] == first_id
    assert questions[0]["answered"] is True
    assert questions[1]["id"] == second_id
    assert questions[1]["answered"] is False


def test_protected_question_overflow_is_explicit():
    source = turn(
        1, "chatgpt", Round.ANALYSIS, "A short conclusion.",
        questions=(Question(to="claude", text="Essential question detail. " * 100),),
    )

    with pytest.raises(ContextOverflow):
        build_context("Help?", (source,), 512)


def test_context_uses_valid_utf8_json_and_carries_synthesis_stop_reason():
    question = "Unicode \U0001f600, an isolated \ud800, and a quoted \"string\"."
    result = build_context(question, (), 256, stop_reason=StopReason.CONVERGED)

    assert result.content.encode("utf-8").decode("utf-8") == result.content
    assert json.loads(result.content)["original_question"] == question
    assert json.loads(result.content)["stop_reason"] == "CONVERGED"
    assert result.references == result.omitted == result.summarized == ()
