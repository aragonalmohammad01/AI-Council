from datetime import datetime, timezone
from uuid import UUID, uuid4

import pytest

from backend.council_models import Message, MessageStatus, MessageType
from backend.debate_convergence import assess_round
from backend.debate_models import Answer, DebatePayload, DebateTurn, Question, StopReason


AGENTS = ("chatgpt", "claude", "gemini")
SESSION_ID = UUID(int=1)
CONCLUSION = "Öppna lokalen på lördagar."
CLAIM = "Fler medlemmar är lediga på lördagar."


def turn(
    agent,
    round_id,
    *,
    structured=True,
    status=MessageStatus.COMPLETE,
    finish_reason="stop",
    **fields,
):
    payload_fields = {"conclusion": CONCLUSION, "claims": (CLAIM,)} | fields
    return DebateTurn(
        record=Message(
            id=uuid4(),
            session_id=SESSION_ID,
            agent_id=agent,
            round_id=round_id,
            type=MessageType.ANALYSIS if round_id == 1 else MessageType.REVIEW,
            references=(),
            timestamp=datetime.now(timezone.utc),
            status=status,
            finish_reason=finish_reason,
        ),
        recipients=tuple(peer for peer in AGENTS if peer != agent),
        payload=DebatePayload(**payload_fields) if structured else None,
    )


def snapshot(round_id, **agent_fields):
    return tuple(turn(agent, round_id, **agent_fields.get(agent, {})) for agent in AGENTS)


def test_normalized_repetition_stops_with_no_new_information():
    first = snapshot(1)
    repeat = {"claims": (" FLER medlemmar är lediga  på lördagar! ",)}
    second = snapshot(2, **dict.fromkeys(AGENTS, repeat))

    assert assess_round((first, second), 5).reason is StopReason.NO_NEW_INFORMATION


@pytest.mark.parametrize(
    "fields",
    [
        {"claims": (CLAIM, "Medlemsenkäten omfattar 32 svar.")},
        {"counterarguments": ("Hyresavtalet tillåter enbart användning på vardagar.",)},
        {"conclusion": "Öppna lokalen på söndagar."},
        {"claims": ("Färre medlemmar är lediga på lördagar.",)},
    ],
)
def test_new_argument_or_revised_conclusion_keeps_debate_open(fields):
    first = snapshot(1)
    second = snapshot(2, claude=fields)

    assert assess_round((first, second), 5).reason is None


def test_persistent_explicit_disagreement_stops_a_stalled_debate():
    issues = ("Föreningen är oenig om vem som kan bemanna lokalen.",)
    first = snapshot(1, claude={"unresolved": issues})
    second = snapshot(2, claude={"unresolved": issues})

    assert assess_round((first, second), 5).reason is StopReason.UNRESOLVED_DISAGREEMENT


def test_persistent_evidence_need_stops_a_stalled_debate():
    needs = ("Kontrollera hyresavtalets tillåtna öppettider.",)
    first = snapshot(1, claude={"evidence_needs": needs})
    second = snapshot(2, gemini={"evidence_needs": needs})

    assert assess_round((first, second), 5).reason is StopReason.INSUFFICIENT_EVIDENCE


def test_omitting_an_older_evidence_gap_does_not_close_it():
    gap = "Kontrollera hyresavtalets tillåtna öppettider."
    first = snapshot(1, claude={"evidence_needs": (gap,)})
    second = snapshot(2)
    assert assess_round((first, second), 5).reason is StopReason.INSUFFICIENT_EVIDENCE


def test_reporter_can_mark_an_older_evidence_gap_as_resolved():
    gap = "Kontrollera hyresavtalets tillåtna öppettider."
    first = snapshot(1, claude={"evidence_needs": (gap,)})
    second = snapshot(2, claude={"resolved": (gap,)})
    assert assess_round((first, second), 5).reason is None
    assert assess_round((first, second, snapshot(3)), 5).reason is StopReason.NO_NEW_INFORMATION


def test_new_evidence_need_is_a_reason_to_continue():
    first = snapshot(1)
    second = snapshot(2, claude={"evidence_needs": ("Begär den senaste medlemsenkäten.",)})

    assert assess_round((first, second), 5).reason is None


def test_agreement_without_arguments_does_not_stop_early():
    bare = {"conclusion": "Vi håller med.", "claims": ()}
    rounds = tuple(snapshot(i, **dict.fromkeys(AGENTS, bare)) for i in (1, 2))

    assert assess_round(rounds, 5).reason is None
    assert assess_round(rounds, 2).reason is StopReason.MAX_ROUNDS_REACHED


def test_new_addressed_question_keeps_a_repeating_debate_open():
    first = snapshot(1)
    question = Question(to="claude", text="Hur många medlemmar deltog i enkäten?")
    second = snapshot(2, chatgpt={"questions": (question,)})

    assert assess_round((first, second), 5).reason is None


def test_converges_after_a_valid_answer_and_a_stable_supported_conclusion():
    question = Question(to="claude", text="Hur många medlemmar deltog i enkäten?")
    first = snapshot(1, chatgpt={"questions": (question,)})
    answer = Answer(question_id=f"{first[0].record.id}:0", text="32 av 50 medlemmar svarade.")
    second = snapshot(2, claude={"answers": (answer,)})
    third = snapshot(3)

    assert assess_round((first, second), 5).reason is None
    assert assess_round((first, second, third), 5).reason is StopReason.CONVERGED


def test_another_open_question_blocks_convergence_after_a_valid_answer():
    questions = (
        Question(to="claude", text="Hur många medlemmar deltog i enkäten?"),
        Question(to="gemini", text="Finns det en ansvarig med nyckel varje lördag?"),
    )
    first = snapshot(1, chatgpt={"questions": questions})
    answer = Answer(question_id=f"{first[0].record.id}:0", text="32 av 50 medlemmar svarade.")
    second = snapshot(2, claude={"answers": (answer,)})

    assert assess_round((first, second, snapshot(3)), 5).reason is StopReason.NO_NEW_INFORMATION


@pytest.mark.parametrize("agent, index", [("gemini", 0), ("claude", 1)])
def test_wrong_answer_author_or_question_id_never_counts_as_progress(agent, index):
    question = Question(to="claude", text="Hur många medlemmar deltog i enkäten?")
    first = snapshot(1, chatgpt={"questions": (question,)})
    answer = Answer(question_id=f"{first[0].record.id}:{index}", text="32 medlemmar svarade.")
    second = snapshot(2, **{agent: {"answers": (answer,)}})

    assert assess_round((first, second), 5).reason is StopReason.NO_NEW_INFORMATION


def test_same_round_answer_does_not_resolve_a_question_in_the_snapshot():
    question = Question(to="claude", text="Hur många medlemmar deltog i enkäten?")
    asking_turn = turn("chatgpt", 1, questions=(question,))
    answer = Answer(question_id=f"{asking_turn.record.id}:0", text="32 medlemmar svarade.")
    first = (asking_turn, turn("claude", 1, answers=(answer,)), turn("gemini", 1))

    assert assess_round((first, snapshot(2)), 5).reason is StopReason.NO_NEW_INFORMATION


@pytest.mark.parametrize(
    "invalid_turn",
    [
        {"structured": False},
        {"status": MessageStatus.PARTIAL},
        {"finish_reason": "length"},
    ],
)
def test_incomplete_windows_never_stop_early(invalid_turn):
    clean = snapshot(1)
    incomplete = snapshot(2, gemini=invalid_turn)
    later = snapshot(3)

    assert assess_round((clean, incomplete), 5).reason is None
    assert assess_round((clean, incomplete, later), 5).reason is None
    assert assess_round((clean, incomplete), 2).reason is StopReason.MAX_ROUNDS_REACHED


def test_missing_council_member_in_latest_round_prevents_early_stop():
    assert assess_round((snapshot(1), snapshot(2)[:-1]), 5).reason is None


def test_no_usable_contributions_is_an_error():
    unusable = snapshot(1, **dict.fromkeys(AGENTS, {"structured": False}))

    assert assess_round((unusable,), 5).reason is StopReason.ERROR


def test_new_information_at_the_round_cap_returns_max_rounds():
    first = snapshot(1)
    second = snapshot(2, gemini={"conclusion": "Prova en lördag per månad."})

    assert assess_round((first, second), 2).reason is StopReason.MAX_ROUNDS_REACHED


def test_specific_stop_reason_takes_precedence_at_the_round_cap():
    needs = {"evidence_needs": ("Begär den senaste medlemsenkäten.",)}
    first = snapshot(1, claude=needs)
    second = snapshot(2, claude=needs)

    assert assess_round((first, second), 2).reason is StopReason.INSUFFICIENT_EVIDENCE
