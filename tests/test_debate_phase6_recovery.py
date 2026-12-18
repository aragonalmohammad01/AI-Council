import json
from dataclasses import replace

from datetime import datetime, timezone
from uuid import UUID

from backend.council_models import Message, MessageStatus, MessageType, Round, Usage
from backend.debate_validation import parse_turn


def test_recovery_keeps_valid_claims_when_one_list_item_is_malformed():
    record = Message(
        id=UUID("00000000-0000-0000-0000-000000000001"), session_id=UUID(int=2), agent_id="claude",
        round_id=Round.ANALYSIS, type=MessageType.ANALYSIS, references=(), timestamp=datetime.now(timezone.utc),
        content=json.dumps({"conclusion": "Keep the valid conclusion.", "claims": ["valid", 7]}),
        status=MessageStatus.COMPLETE, finish_reason="stop", usage=Usage(1, 1, 2, 0), elapsed_seconds=0.1,
    )
    turn = parse_turn(record, {"claude", "chatgpt", "gemini"}, {}, drop_invalid_refs=True)
    assert turn.payload is not None
    assert turn.payload.conclusion == "Keep the valid conclusion."
    assert turn.payload.claims == ("valid",)
    assert turn.record.content == record.content
