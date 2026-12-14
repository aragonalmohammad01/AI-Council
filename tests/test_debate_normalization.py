import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pytest

pytestmark = pytest.mark.private_replay
from pydantic import TypeAdapter

from backend.council_models import Message, MessageStatus, MessageType
from backend.debate_validation import json_text, parse_turn


ROSTER = {"chatgpt", "claude", "gemini"}


def message(fields):
    return Message(
        id=uuid4(),
        session_id=uuid4(),
        agent_id="chatgpt",
        round_id=1,
        type=MessageType.DEBATE,
        references=(),
        timestamp=datetime.fromisoformat("2026-12-04T10:00:00+00:00"),
        status=MessageStatus.COMPLETE,
        content=json.dumps(fields),
        finish_reason="stop",
    )


def test_archived_round_one_preserves_all_nine_claims_and_original_record():
    report_path = Path(__file__).resolve().parents[1] / "reports" / "fas-4.1-live-2026-12-04-699fa52b.json"
    archived = json.loads(report_path.read_text(encoding="utf-8"))["turns_as_received"]
    archived_record = next(turn["record"] for turn in archived if
                           turn["record"]["agent_id"] == "chatgpt" and turn["record"]["round_id"] == 1)
    record = TypeAdapter(Message).validate_json(json.dumps(archived_record))
    raw_claims = json.loads(json_text(record.content))["claims"]

    turn = parse_turn(record, ROSTER, {})

    assert len(raw_claims) == 9
    assert turn.payload is not None
    assert turn.payload.claims == tuple(raw_claims)
    assert turn.record == record
    assert turn.validation_errors == ()
    assert any("claims" in note and "9" in note for note in turn.normalizations)


@pytest.mark.parametrize("field, limit, surplus", [
    ("claims", 12, 4),
    ("counterarguments", 8, 1),
    ("unresolved", 8, 2),
    ("evidence_needs", 8, 3),
    ("uncertainties", 8, 4),
    ("resolved", 8, 1),
])
def test_minor_surplus_keeps_first_items_and_audits_each_omission(field, limit, surplus):
    retained = [f"Statement {index}" for index in range(limit)]
    omitted = [f"Omitted ({index})\nwith detail" for index in range(surplus)]
    record = message({"conclusion": "Measure participation.", field: retained + omitted})

    turn = parse_turn(record, ROSTER, {})

    assert turn.payload is not None
    assert getattr(turn.payload, field) == tuple(retained)
    assert turn.record == record
    assert turn.validation_errors == ()
    note, = turn.normalizations
    assert note.startswith(f"{field}:")
    assert f"{limit + surplus}" in note
    assert f"{limit}" in note
    assert json.dumps(omitted) in note


@pytest.mark.parametrize("bad_item, error", [
    (1, "string_type"),
    (False, "string_type"),
    ({"text": "Nested"}, "string_type"),
    (" \t", "string_too_short"),
    ("a" * 4001, "string_too_long"),
])
def test_invalid_tail_items_reject_the_payload_with_their_path(bad_item, error):
    record = message({"conclusion": "Measure participation.", "claims": ["Claim"] * 12 + [bad_item]})

    turn = parse_turn(record, ROSTER, {})

    assert turn.payload is None
    assert turn.record.content == record.content
    assert turn.record.status == MessageStatus.PARTIAL
    assert f"claims.12: {error}" in turn.validation_errors
    assert turn.normalizations == ()


@pytest.mark.parametrize("fields, expected_error", [
    ({"claims": ["Claim"] * 17}, "claims: too_long"),
    ({"counterarguments": ["Objection"] * 13}, "counterarguments: too_long"),
    ({"claims": ["Claim"] * 13, "conclusion": True}, "conclusion: string_type"),
    ({"claims": ["Claim"] * 13, "argument_refs": ["hidden"]}, "argument_refs.0: invalid_reference"),
    ({"claims": ["Claim"] * 13, "argument_refs": ["known"] * 8 + ["hidden"]}, "argument_refs: too_long"),
])
def test_normalization_keeps_hard_limits_and_other_validation(fields, expected_error):
    record = message({"conclusion": "Measure participation.", **fields})

    turn = parse_turn(record, ROSTER, {}, arguments={"known": "claude"})

    assert turn.payload is None
    assert turn.record.content == record.content
    assert expected_error in turn.validation_errors
    assert turn.normalizations == ()
