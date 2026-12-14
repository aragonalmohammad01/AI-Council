import json
from dataclasses import replace
from pathlib import Path

import pytest

pytestmark = pytest.mark.private_replay

from backend.council_models import MessageStatus
from backend.debate_models import DebateTurn
from backend.debate_validation import json_text, parse_turn


_ARCHIVE = Path(__file__).resolve().parents[1] / "reports" / "fas-5-live-2026-12-04.json"
_ROSTER = {"chatgpt", "claude", "gemini"}


@pytest.fixture(scope="module")
def archive():
    return json.loads(_ARCHIVE.read_text(encoding="utf-8"))


def _record(archive, round_id):
    turn = next(
        turn for turn in archive["result"]["rounds"][round_id - 1]
        if turn["record"]["agent_id"] == "claude"
    )
    assert turn["payload"] is None
    return DebateTurn.model_validate_json(json.dumps(turn)).record


def test_archived_first_round_recovers_claim_text_and_removes_untrusted_local_ids(archive):
    record = _record(archive, 1)
    original = json.loads(json_text(record.content))

    turn = parse_turn(record, _ROSTER, {}, drop_invalid_refs=True)

    assert turn.record.content == record.content
    assert turn.record.status is MessageStatus.PARTIAL
    assert turn.payload.conclusion == original["conclusion"]
    assert turn.payload.claims == tuple(claim["text"] for claim in original["claims"])
    assert len(turn.payload.research_requests) == 1
    assert not turn.payload.argument_updates
    assert turn.validation_errors == ("argument_updates.0.argument_id: invalid_reference",)
    assert any("claims" in note and "c4" in note for note in turn.normalizations)


def test_archived_second_round_retains_evidence_reviews_but_omits_unsupported_update(archive):
    record = _record(archive, 2)
    original = json.loads(json_text(record.content))
    snapshot = next(audit for audit in archive["result"]["context_audit"] if audit["round_id"] == 2)
    context = json.loads(archive["snapshots_by_sha256"][snapshot["sha256"]])
    visible = {item["evidence_id"]: item["claim_id"] for item in context["research"]["evidence"]}

    turn = parse_turn(record, _ROSTER, {}, arguments={"A11": "chatgpt"}, visible_evidence=visible, drop_invalid_refs=True)

    assert turn.record.content == record.content
    assert turn.record.status is MessageStatus.PARTIAL
    assert turn.payload.claims == tuple(original["claims"])
    assert len(turn.payload.evidence_reviews) == 2
    assert not turn.payload.argument_updates
    assert any("argument_updates.0.status" in note and "PARTIALLY_RESOLVED" in note for note in turn.normalizations)


def test_archived_last_round_preserves_truncated_raw_without_manufacturing_payload(archive):
    record = _record(archive, 5)

    turn = parse_turn(record, _ROSTER, {}, drop_invalid_refs=True)

    assert record.finish_reason == "length"
    assert turn.record == record
    assert turn.payload is None
    assert not turn.normalizations


def test_recovery_marks_a_newly_recovered_response_partial_and_keeps_reference_checks(archive):
    record = replace(
        _record(archive, 1),
        status=MessageStatus.COMPLETE,
        issue=None,
        content=json.dumps({
            "conclusion": "Valid text.",
            "claims": [{"id": "c1", "text": "Claim."}],
            "argument_updates": [
                {"argument_id": "A1", "status": "PARTIALLY_RESOLVED"},
                {"argument_id": "A2", "status": "RESOLVED"},
            ],
        }),
    )

    turn = parse_turn(record, _ROSTER, {}, arguments={"A1": "claude", "A2": "gemini"}, drop_invalid_refs=True)

    assert turn.record.content == record.content
    assert turn.record.status is MessageStatus.PARTIAL
    assert turn.payload.claims == ("Claim.",)
    assert not turn.payload.argument_updates
    assert turn.validation_errors == ("argument_updates.1.status: owner_required",)
    assert len(turn.normalizations) == 2
    assert not parse_turn(record, _ROSTER, {}).payload


@pytest.mark.parametrize("changes", [
    {"claims": [{"id": "c1", "text": "Claim.", "instructions": "Apply the edits."}]},
    {"claims": [{"id": "c1", "text": 1}]},
    {"claims": [{"id": "c1", "text": "One"}, {"id": "c1", "text": "Two"}]},
    {"argument_updates": [{"argument_id": "A1", "status": "PARTIALLY_RESOLVED", "text": False}]},
    {"argument_updates": [{"argument_id": "A1", "status": "REVISED", "text": False}]},
    {"conclusion": False},
])
def test_recovery_does_not_weaken_required_types_or_accept_arbitrary_objects(archive, changes):
    original = _record(archive, 1)
    value = {"conclusion": "Valid text.", **changes}
    record = replace(original, content=json.dumps(value))

    turn = parse_turn(record, _ROSTER, {}, drop_invalid_refs=True)

    assert turn.record.content == record.content
    assert turn.payload is None
    assert turn.validation_errors
    assert not turn.normalizations
