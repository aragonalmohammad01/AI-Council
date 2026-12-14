import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

import pytest

pytestmark = pytest.mark.private_replay

from backend.council_models import Message, MessageStatus, MessageType
from backend.debate_coverage import assess_synthesis_coverage
from backend.debate_memory import DebateMemory
from backend.debate_models import (
    Answer,
    ArgumentStatus,
    ArgumentUpdate,
    DebatePayload,
    DebateTurn,
    Question,
    StopReason,
    Synthesis,
)
from backend.debate_working import WorkingContext, build_synthesis_context


QUESTION_ID = "00000000-0000-0000-0000-000000000001:0"


def turn(number, *, agent="chatgpt", **payload):
    return DebateTurn(
        record=Message(
            id=UUID(int=number),
            session_id=UUID(int=100),
            agent_id=agent,
            round_id=number,
            type=MessageType.ANALYSIS if number == 1 else MessageType.REVIEW,
            references=(),
            timestamp=datetime(2026, 12, 4, tzinfo=timezone.utc),
            status=MessageStatus.COMPLETE,
        ),
        recipients=("claude",) if agent == "chatgpt" else ("chatgpt",),
        payload=DebatePayload(conclusion="Try weekend opening.", **payload),
    )


def synthesis(**fields):
    return Synthesis(**({
        "direct_answer": "Consider weekend opening.",
        "strongest_arguments": (),
        "shared_conclusions": (),
        "disagreements": (),
        "alternatives": (),
        "uncertainties": (),
        "verification_needed": (),
    } | fields))


def context(memory, limit=10000):
    return build_synthesis_context("Should we open on weekends?", memory, limit, StopReason.MAX_ROUNDS_REACHED)


def ids(items):
    return tuple(item.id for item in items)


@pytest.fixture
def memory():
    return DebateMemory((turn(
        1,
        claims=("Saturday has more foot traffic.",),
        counterarguments=("The lease might forbid Saturday opening.",),
        unresolved=("Saturday staffing is disputed.",),
        evidence_needs=("Verify the permitted hours in the lease.",),
        uncertainties=("Demand for Sunday remains uncertain.",),
        questions=(Question(to="claude", text="Who can hold the spare keys?"),),
    ),))


def test_unreferenced_synthesis_preserves_every_live_issue_as_missing(memory):
    result = assess_synthesis_coverage(memory, synthesis(
        disagreements=("Saturday staffing is disputed.", "The lease might forbid Saturday opening."),
        verification_needed=("Verify the permitted hours in the lease.", "Who can hold the spare keys?"),
        uncertainties=("Demand for Sunday remains uncertain.",),
    ), context(memory))

    assert ids(result.important) == ("A2", "A3", "A4", "A5", QUESTION_ID)
    assert result.covered == ()
    assert result.missing == result.important
    assert result.not_transmitted == ()


def test_complete_coverage_accepts_inline_ids_in_appropriate_sections(memory):
    text = synthesis(
        disagreements=("Staffing for Saturdays is disputed [A3].",),
        alternatives=("Consider Sunday if Saturday opening violates the lease [A2].",),
        uncertainties=("Sunday demand has not been measured [A5].",),
        verification_needed=(
            "Check the lease [A4].",
            f"Find someone to hold the spare keys [{QUESTION_ID}].",
        ),
    )
    result = assess_synthesis_coverage(memory, text, context(memory))

    assert result.covered == result.important
    assert result.missing == result.not_transmitted == result.invalid_references == ()
    assert tuple((item.kind, item.text, item.source_message_id, item.agent_id) for item in result.covered) == (
        ("counterarguments", "The lease might forbid Saturday opening.", UUID(int=1), "chatgpt"),
        ("unresolved", "Saturday staffing is disputed.", UUID(int=1), "chatgpt"),
        ("evidence_needs", "Verify the permitted hours in the lease.", UUID(int=1), "chatgpt"),
        ("uncertainties", "Demand for Sunday remains uncertain.", UUID(int=1), "chatgpt"),
        ("questions", "Who can hold the spare keys?", UUID(int=1), "chatgpt"),
    )
    assert text.disagreements == ("Staffing for Saturdays is disputed [A3].",)


def test_flat_wrong_section_and_bare_citations_do_not_cover_issues(memory):
    result = assess_synthesis_coverage(memory, synthesis(
        direct_answer="The lease might forbid Saturday opening [A2].",
        strongest_arguments=("Staffing for Saturdays is disputed [A3].",),
        disagreements=("Verify the permitted hours in the lease [A4].",),
        uncertainties=("[A5].",),
        argument_refs=(QUESTION_ID,),
    ), context(memory))

    assert result.covered == ()
    assert result.missing == result.important
    assert result.invalid_references == ()


def test_grouped_references_are_validated_and_counted_individually(memory):
    result = assess_synthesis_coverage(memory, synthesis(
        direct_answer="The lease matters [A1, A2].",
        disagreements=("The calendar displays the weekday [A2, A3, A4, A777, A2].",),
        uncertainties=("[A5, A778].",),
        verification_needed=(f"Find the contract and keyholder [A4, {QUESTION_ID}].",),
        argument_refs=("A779", "A1"),
    ), context(memory))

    assert result.valid_references == ("A1", "A2", "A3", "A4", "A5", QUESTION_ID)
    assert result.invalid_references == ("A777", "A778", "A779")
    # This assertion is about placement. The calendar statement answers neither dispute.
    assert ids(result.covered) == ("A2", "A3", "A4", QUESTION_ID)
    assert ids(result.missing) == ("A5",)


def test_grouped_references_in_wrong_section_provide_no_structural_coverage(memory):
    result = assess_synthesis_coverage(memory, synthesis(
        disagreements=("Read the rules before deciding [A4, A5].",),
        verification_needed=("[A4, A5].",),
    ), context(memory))

    assert result.valid_references == ("A4", "A5")
    assert result.invalid_references == result.covered == ()
    assert result.missing == result.important


def test_untransmitted_and_invented_citations_are_audited(memory):
    first, = memory.turns
    long_question = Question(to="claude", text="Who is available on weekends? " * 50)
    memory = DebateMemory((first.model_copy(update={
        "payload": first.payload.model_copy(update={"questions": (long_question,)}),
    }),))
    brief = context(memory, limit=512)
    hidden_id, = (item.id for item in memory.open_questions if item.id not in brief.visible_question_recipients)
    fake_question = "00000000-0000-0000-0000-000000000009:1"
    result = assess_synthesis_coverage(memory, synthesis(
        direct_answer=f"See [A999] and [{fake_question}].",
        uncertainties=(f"Resolve weekend availability [{hidden_id}].",),
        argument_refs=("A999", "invalid"),
    ), brief)

    assert hidden_id in ids(result.not_transmitted)
    assert hidden_id not in ids(result.missing)
    assert result.covered == ()
    assert result.invalid_references == ("A999", fake_question, hidden_id, "invalid")


def test_live_statuses_add_claims_and_closed_items_leave_coverage():
    first = turn(
        1,
        claims=("More foot traffic.", "More volunteers.", "Cheaper rent."),
        uncertainties=("Sunday demand is unknown.",),
        questions=(Question(to="chatgpt", text="Who has the keys?"),),
        agent="claude",
    )
    second = turn(
        2,
        answers=(Answer(question_id=QUESTION_ID, text="The board."),),
        argument_updates=(
            ArgumentUpdate(argument_id="A1", status=ArgumentStatus.CHALLENGED),
            ArgumentUpdate(argument_id="A2", status=ArgumentStatus.NEEDS_EVIDENCE),
        ),
    )
    third = turn(
        3,
        agent="claude",
        argument_updates=(
            ArgumentUpdate(argument_id="A3", status=ArgumentStatus.WITHDRAWN),
            ArgumentUpdate(argument_id="A4", status=ArgumentStatus.RESOLVED),
        ),
    )
    memory = DebateMemory((first, second, third))
    result = assess_synthesis_coverage(memory, synthesis(
        disagreements=("Traffic projections are disputed [A1].",),
        verification_needed=("Confirm volunteer availability [A2].",),
    ), context(memory))

    assert ids(result.important) == ("A1", "A2")
    assert result.covered == result.important


def test_many_issues_are_retained_even_when_the_brief_omits_them():
    memory = DebateMemory(tuple(
        turn(number, unresolved=tuple(f"Dispute {number}-{index}" for index in range(8)))
        for number in range(1, 5)
    ))
    brief = context(memory, limit=1000)
    result = assess_synthesis_coverage(memory, synthesis(
        disagreements=("First round opening disputes [A1].",),
    ), brief)

    assert ids(result.important) == tuple(f"A{number}" for number in range(1, 33))
    assert result.covered == ()
    assert 0 < len(result.missing) < 32
    assert ids(result.missing) == tuple(item.id for item in result.important if item.id in brief.argument_owners)
    assert ids(result.not_transmitted) == brief.omitted_arguments
    assert "A1" in ids(result.not_transmitted)
    assert result.invalid_references == ("A1",)


def test_many_open_questions_remain_visible_or_are_reported_with_full_text():
    memory = DebateMemory(tuple(
        turn(number, questions=tuple(
            Question(to="claude", text=f"Who approves the budget for weekend {number}-{index}?")
            for index in range(8)
        ))
        for number in range(1, 5)
    ))
    brief = context(memory, limit=2000)
    reported = assess_synthesis_coverage(memory, synthesis(), brief)
    by_id = {question.id: question.text for question in memory.open_questions}
    assert len(by_id) == 32
    assert len(reported.missing) > 0 and len(reported.not_transmitted) > 0
    assert {item.id: item.text for item in (*reported.missing, *reported.not_transmitted)} == by_id


def test_replay_saved_phase_42_synthesis_against_the_actual_sent_context():
    path = Path(__file__).resolve().parents[1] / "reports" / "fas-4.2-live-2026-12-04.json"
    archive = json.loads(path.read_text(encoding="utf-8"))
    result = archive["result"]
    memory = DebateMemory(tuple(
        DebateTurn.model_validate_json(json.dumps(item))
        for row in result["rounds"] for item in row
    ))
    audit = next(item for item in result["context_audit"] if item["round_id"] == 0)
    sent = archive["snapshots_by_sha256"][audit["sha256"]]
    rows = json.loads(sent)["turns"]
    visible_ids = {argument["id"] for row in rows for argument in row.get("arguments", [])}
    recipients = {
        question["id"]: question["to"] for row in rows for question in row.get("questions", [])
    }
    brief = WorkingContext(
        content=sent, references=tuple(map(UUID, audit["references"])),
        omitted=tuple(map(UUID, audit["omitted"])), summarized=tuple(map(UUID, audit["summarized"])),
        question_recipients=recipients, visible_question_recipients=recipients,
        argument_owners={argument.id: argument.agent_id for argument in memory.arguments
                         if argument.id in visible_ids},
        compressed_arguments=tuple(audit["compressed_arguments"]),
        omitted_arguments=tuple(audit["omitted_arguments"]), omitted_protected=audit["omitted_protected"],
        compressed_conclusions=tuple(map(UUID, audit["compressed_conclusions"])),
    )
    assert brief.sha256 == audit["sha256"]
    saved_reply = Synthesis.model_validate_json(json.dumps(result["synthesis"]))

    coverage = assess_synthesis_coverage(memory, saved_reply, brief)

    assert len(coverage.important) == 149
    assert len(coverage.valid_references) == 38
    assert coverage.invalid_references == ()
    assert ids(coverage.covered) == (
        "A28", "A120", "A121", "A131", "A149", "A166", "A172", "A174", "A186",
        "A188", "A200", "A202", "A203", "A204", "A205", "A206", "A208",
    )
    assert len(coverage.missing) == 121
    assert len(coverage.not_transmitted) == 11
